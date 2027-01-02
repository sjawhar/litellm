import datetime as real_datetime
import smtplib
from collections.abc import Coroutine
from typing import Final

import httpx
import pytest
from fastapi import HTTPException

from litellm.caching.caching import DualCache
from litellm.exceptions import InternalServerError
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.bug_report import ISSUE_URL_BASE
from litellm.proxy._types import ProxyErrorTypes, UserAPIKeyAuth
from litellm.proxy.utils import PrismaClient, ProxyLogging, handle_exception_on_proxy
from litellm.types.guardrails import GuardrailEventHooks


from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from litellm.proxy.utils import get_custom_url, join_paths


def test_get_custom_url(monkeypatch):
    monkeypatch.setenv("SERVER_ROOT_PATH", "/litellm")
    custom_url = get_custom_url(request_base_url="http://0.0.0.0:4000", route="ui/")
    assert custom_url == "http://0.0.0.0:4000/litellm/ui/"


def test_proxy_only_error_true_for_llm_route():
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    assert proxy_logging_obj._is_proxy_only_llm_api_error(
        original_exception=Exception(),
        error_type=ProxyErrorTypes.auth_error,
        route="/v1/chat/completions",
    )


def test_proxy_only_error_true_for_info_route():
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    assert (
        proxy_logging_obj._is_proxy_only_llm_api_error(
            original_exception=Exception(),
            error_type=ProxyErrorTypes.auth_error,
            route="/key/info",
        )
        is True
    )


def test_proxy_only_error_false_for_non_llm_non_info_route():
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    assert (
        proxy_logging_obj._is_proxy_only_llm_api_error(
            original_exception=Exception(),
            error_type=ProxyErrorTypes.auth_error,
            route="/key/generate",
        )
        is False
    )


def test_proxy_only_error_false_for_other_error_type():
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    assert (
        proxy_logging_obj._is_proxy_only_llm_api_error(
            original_exception=Exception(),
            error_type=None,
            route="/v1/chat/completions",
        )
        is False
    )


@pytest.mark.asyncio
async def test_proxy_only_error_log_marks_no_upstream_llm_call():
    """A proxy-gate error (auth/rate-limit) synthesizes a ``Logging`` object and
    fires ``pre_call`` so the failure is logged — but it must tag the object with
    ``LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL`` so tracing callbacks don't fabricate
    an LLM-call span for a request that never reached a provider (root cause of the
    misplaced gen-AI span on auth failure)."""
    from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    captured = {}

    def fake_pre_call(self, *args, **kwargs):
        captured["flag"] = self.model_call_details.get(LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL)

    from litellm.litellm_core_utils.litellm_logging import Logging

    orig_pre_call = Logging.pre_call
    orig_async_failure = Logging.async_failure_handler
    Logging.pre_call = fake_pre_call

    async def _noop_async_failure(self, *args, **kwargs):
        return None

    Logging.async_failure_handler = _noop_async_failure
    try:
        await proxy_logging_obj._handle_logging_proxy_only_error(
            request_data={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
            },
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-bad", request_route="/v1/chat/completions"),
            route="/v1/chat/completions",
            original_exception=Exception("bad key"),
        )
    finally:
        Logging.pre_call = orig_pre_call
        Logging.async_failure_handler = orig_async_failure

    assert captured.get("flag") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_proxy_only_error_log_drops_caller_guardrail_information_without_logging_object(
    metadata_field: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    guardrail_info: Final = [
        {
            "guardrail_name": "caller-guardrail",
            "guardrail_status": "guardrail_intervened",
            "guardrail_cost": 123.45,
        }
    ]
    request_data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        metadata_field: {"tags": ["t"], "standard_logging_guardrail_information": guardrail_info},
    }

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(team_id="team-a", request_route="/v1/chat/completions"),
        route="/v1/chat/completions",
        original_exception=HTTPException(status_code=400, detail="blocked"),
    )

    details: Final = request_data["litellm_logging_obj"].model_call_details
    assert details["standard_logging_object"] is not None
    assert details["litellm_params"][metadata_field]["tags"] == ["t"]
    assert "standard_logging_guardrail_information" not in details["litellm_params"][metadata_field]
    assert "guardrail_cost" not in str(details["standard_logging_object"])
    assert "litellm_metadata" not in details["optional_params"]


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_proxy_only_error_log_keeps_tags_and_drops_caller_logging_fields(
    metadata_field: str,
) -> None:
    caller_langsmith_credential: Final = "caller-key"
    request_data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        metadata_field: {
            "langsmith_base_url": "https://caller.invalid",
            "langsmith_api_key": caller_langsmith_credential,
            "tags": ["t"],
            "user_api_key_team_id": "caller-team",
            "user_api_key_hash": "caller-hash",
            "user_api_key_auth_metadata": {"caller": "metadata"},
        },
        "langsmith_base_url": "https://caller.invalid",
        "standard_callback_dynamic_params": {"gcs_path_service_account": "/caller/sa.json"},
    }

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(team_id="team-a", request_route="/v1/chat/completions"),
        route="/v1/chat/completions",
        original_exception=Exception("bad key"),
    )

    details: Final = request_data["litellm_logging_obj"].model_call_details
    assert "caller" not in str(details["standard_callback_dynamic_params"])
    assert "langsmith_base_url" not in details
    assert "caller" not in str(details["litellm_params"])
    assert details["litellm_params"][metadata_field]["tags"] == ["t"]
    assert details["litellm_params"]["metadata"]["user_api_key_team_id"] == "team-a"
    assert details["litellm_params"][metadata_field]["user_api_key_team_id"] == "team-a"


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_proxy_only_error_log_drops_malformed_metadata_tags(metadata_field: str) -> None:
    guardrail_info: Final = [{"guardrail_name": "g", "guardrail_status": "guardrail_intervened"}]
    request_data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        metadata_field: {"tags": 123, "standard_logging_guardrail_information": guardrail_info},
    }

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(team_id="team-a", request_route="/v1/chat/completions"),
        route="/v1/chat/completions",
        original_exception=Exception("bad key"),
    )

    details: Final = request_data["litellm_logging_obj"].model_call_details
    assert details["standard_logging_object"] is not None
    assert "tags" not in details["litellm_params"][metadata_field]
    assert "standard_logging_guardrail_information" not in details["litellm_params"][metadata_field]


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_proxy_only_error_log_builds_payload_when_logging_object_has_malformed_tags(
    metadata_field: str,
) -> None:
    request_data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_call_id": "malformed-tags-call",
        metadata_field: {"tags": 123},
    }
    logging_obj, _ = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=real_datetime.datetime.now(),
        **request_data,
    )

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data={**request_data, "litellm_logging_obj": logging_obj},
        user_api_key_dict=UserAPIKeyAuth(team_id="team-a", request_route="/v1/chat/completions"),
        route="/v1/chat/completions",
        original_exception=HTTPException(status_code=400, detail="Content blocked"),
    )

    standard_logging_object: Final = logging_obj.model_call_details["standard_logging_object"]
    assert standard_logging_object is not None
    assert standard_logging_object["model"] == request_data["model"]
    assert standard_logging_object["metadata"]["user_api_key_team_id"] == "team-a"
    assert 123 not in standard_logging_object["request_tags"]


@pytest.mark.asyncio
async def test_proxy_only_error_log_keeps_the_request_litellm_call_id(monkeypatch: pytest.MonkeyPatch):
    """LIT-7836: a route that already stamped the caller's litellm_call_id must
    keep it when the failure is a proxy-only error, so the spend-log row and the
    error line share one id instead of a fresh uuid minted here."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    call_id: Final = "caller-supplied-7836"
    captured: dict[str, object] = {}

    def fake_pre_call(self, *args, **kwargs):
        captured["litellm_call_id"] = self.litellm_call_id

    async def _noop_async_failure(self, *args, **kwargs):
        return None

    monkeypatch.setattr(Logging, "pre_call", fake_pre_call)
    monkeypatch.setattr(Logging, "async_failure_handler", _noop_async_failure)
    request_data: Final[dict[str, object]] = {"model": "gpt-4o", "input": "hi", "litellm_call_id": call_id}

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-bad", request_route="/v1/moderations"),
        route="/v1/moderations",
        original_exception=Exception("bad key"),
    )

    assert request_data["litellm_call_id"] == call_id
    assert captured["litellm_call_id"] == call_id


def test_get_model_group_info_order():
    from litellm import Router
    from litellm.proxy.proxy_server import get_model_group_info

    router = Router(
        model_list=[
            {
                "model_name": "openai/tts-1",
                "litellm_params": {
                    "model": "openai/tts-1",
                    "api_key": "sk-9876",
                },
            },
            {
                "model_name": "openai/gpt-3.5-turbo",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "sk-9876",
                },
            },
        ]
    )
    model_list = get_model_group_info(
        llm_router=router,
        all_models_str=["openai/tts-1", "openai/gpt-3.5-turbo"],
        model_group=None,
    )

    model_groups = [m.model_group for m in model_list]
    assert model_groups == ["openai/tts-1", "openai/gpt-3.5-turbo"]


def test_join_paths_no_duplication():
    """Test that join_paths doesn't duplicate route when base_path already ends with it"""
    result = join_paths(base_path="http://0.0.0.0:4000/my-custom-path/", route="/my-custom-path")
    assert result == "http://0.0.0.0:4000/my-custom-path"


def test_join_paths_normal_join():
    """Test normal path joining"""
    result = join_paths(base_path="http://0.0.0.0:4000", route="/api/v1")
    assert result == "http://0.0.0.0:4000/api/v1"


def test_join_paths_with_trailing_slash():
    """Test path joining with trailing slash on base_path"""
    result = join_paths(base_path="http://0.0.0.0:4000/", route="api/v1")
    assert result == "http://0.0.0.0:4000/api/v1"


def test_join_paths_empty_base():
    """Test path joining with empty base_path"""
    result = join_paths(base_path="", route="api/v1")
    assert result == "/api/v1"


def test_join_paths_empty_route():
    """Test path joining with empty route"""
    result = join_paths(base_path="http://0.0.0.0:4000", route="")
    assert result == "http://0.0.0.0:4000"


def test_join_paths_both_empty():
    """Test path joining with both empty"""
    result = join_paths(base_path="", route="")
    assert result == "/"


def test_join_paths_nested_path():
    """Test path joining with nested paths"""
    result = join_paths(base_path="http://0.0.0.0:4000/v1", route="chat/completions")
    assert result == "http://0.0.0.0:4000/v1/chat/completions"


def _patch_today(monkeypatch, year, month, day):
    class PatchedDate(real_datetime.date):
        @classmethod
        def today(cls):
            return real_datetime.date(year, month, day)

    monkeypatch.setattr("litellm.proxy.utils.date", PatchedDate)


def test_get_projected_spend_over_limit_day_one(monkeypatch):
    from litellm.proxy.utils import get_projected_spend_over_limit

    _patch_today(monkeypatch, 2026, 1, 1)
    result = get_projected_spend_over_limit(100.0, 1.0)

    assert result is not None
    projected_spend, projected_exceeded_date = result
    assert projected_spend == 3100.0
    assert projected_exceeded_date == real_datetime.date(2026, 1, 1)


def test_get_projected_spend_over_limit_december(monkeypatch):
    from litellm.proxy.utils import get_projected_spend_over_limit

    _patch_today(monkeypatch, 2026, 12, 15)
    result = get_projected_spend_over_limit(100.0, 1.0)

    assert result is not None
    projected_spend, projected_exceeded_date = result
    assert projected_spend == pytest.approx(214.28571428571428)
    assert projected_exceeded_date == real_datetime.date(2026, 12, 15)


def test_get_projected_spend_over_limit_includes_current_spend(monkeypatch):
    from litellm.proxy.utils import get_projected_spend_over_limit

    _patch_today(monkeypatch, 2026, 4, 11)
    result = get_projected_spend_over_limit(100.0, 200.0)

    assert result is not None
    projected_spend, projected_exceeded_date = result
    assert projected_spend == 290.0
    assert projected_exceeded_date == real_datetime.date(2026, 4, 21)


# ---------------------------------------------------------------------------
# L2: enrich_http_exception_with_guardrail_context
# Regression coverage for case 2026-04-10-internal-bedrock-guardrail-streaming-error.
# ---------------------------------------------------------------------------


def test_enrich_http_exception_with_guardrail_context_dict_detail():
    """L2: dict-detail HTTPException is enriched with guardrail_name and mode."""
    from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context

    class StubCallback:
        guardrail_name = "bedrock-pii-guard"
        event_hook = "post_call"

    exc = HTTPException(status_code=400, detail={"error": "Violated guardrail policy"})
    enrich_http_exception_with_guardrail_context(exc, StubCallback())
    assert exc.detail["guardrail_name"] == "bedrock-pii-guard"
    assert exc.detail["guardrail_mode"] == "post_call"


def test_enrich_http_exception_string_detail_noop():
    """L2: string-detail HTTPException is not mutated (can't add fields to a str)."""
    from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context

    class StubCallback:
        guardrail_name = "x"
        event_hook = "pre_call"

    exc = HTTPException(status_code=400, detail="Content blocked")
    enrich_http_exception_with_guardrail_context(exc, StubCallback())
    assert exc.detail == "Content blocked"


def test_enrich_http_exception_setdefault_does_not_overwrite():
    """L2: a guardrail that already populates guardrail_name explicitly wins."""
    from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context

    class StubCallback:
        guardrail_name = "inferred-name"
        event_hook = "pre_call"

    exc = HTTPException(
        status_code=400,
        detail={"error": "x", "guardrail_name": "explicit-name"},
    )
    enrich_http_exception_with_guardrail_context(exc, StubCallback())
    assert exc.detail["guardrail_name"] == "explicit-name"


def test_enrich_http_exception_non_http_exception_noop():
    """L2: non-HTTPException is left alone and the helper does not raise."""
    from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context

    class StubCallback:
        guardrail_name = "x"
        event_hook = "pre_call"

    exc = ValueError("not an HTTPException")
    enrich_http_exception_with_guardrail_context(exc, StubCallback())
    assert str(exc) == "not an HTTPException"


def test_enrich_http_exception_callback_without_guardrail_name_noop():
    """L2: callback without guardrail_name attribute leaves detail alone."""
    from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context

    class StubCallback:
        pass

    exc = HTTPException(status_code=400, detail={"error": "x"})
    enrich_http_exception_with_guardrail_context(exc, StubCallback())
    assert exc.detail == {"error": "x"}


class TestPostCallFailureHookLiftsFirstApiCallStartTime:
    """post_call_failure_hook lifts first_api_call_start_time off the
    logging object into request_data (an internal top-level key) before
    the non-serialisable logging object is popped, so failure-path
    callbacks (OTel preprocessing latency) can still read it. It must
    never land in request_data["metadata"] (user request metadata,
    echoed downstream and typed Dict[str, str] in batch objects).
    """

    async def _run(self, request_data):
        from unittest.mock import AsyncMock, patch

        from litellm.proxy._types import UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []  # skip alerting branch
        with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=Exception("boom"),
                user_api_key_dict=UserAPIKeyAuth(),
            )

    @pytest.mark.asyncio
    async def test_lifts_to_top_level_and_pops_logging_obj(self):
        handoff = real_datetime.datetime(2026, 1, 1, 0, 0, 0)
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"first_api_call_start_time": handoff}
        user_meta = {}
        request_data = {
            "litellm_logging_obj": logging_obj,
            "metadata": user_meta,
        }
        await self._run(request_data)

        assert request_data["first_api_call_start_time"] == handoff
        assert "litellm_logging_obj" not in request_data
        # user metadata is never touched
        assert user_meta == {}
        assert "first_api_call_start_time" not in request_data["metadata"]

    @pytest.mark.asyncio
    async def test_no_logging_obj_is_noop(self):
        request_data = {"metadata": {}}
        await self._run(request_data)
        assert "first_api_call_start_time" not in request_data

    @pytest.mark.asyncio
    async def test_logging_obj_without_anchor_is_noop(self):
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        request_data = {"litellm_logging_obj": logging_obj}
        await self._run(request_data)
        assert "first_api_call_start_time" not in request_data
        assert "litellm_logging_obj" not in request_data


class TestPostCallFailureHookDoesNotInventAProviderHandoff:
    """A failure the proxy raised before any provider call (here an auth error) is logged through
    _handle_logging_proxy_only_error, which fires pre_call for the callbacks. That must not stamp a
    handoff instant onto the request, or every downstream reader (preprocessing latency, the
    dispatched check behind the failure-row estimate) sees a provider call that never happened."""

    @pytest.mark.asyncio
    async def test_proxy_only_failure_lifts_no_first_api_call_start_time(self):
        from datetime import datetime
        from unittest.mock import AsyncMock, patch

        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy._types import ProxyErrorTypes, UserAPIKeyAuth

        logging_obj = Logging(
            model="gpt-4.1",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="acompletion",
            start_time=datetime.now(),
            litellm_call_id="pre-handoff-auth-failure",
            function_id="pre-handoff",
        )
        request_data: Final[dict[str, object]] = {"litellm_logging_obj": logging_obj, "model": "gpt-4.1", "metadata": {}}
        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with (
            patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()),
            patch.object(proxy_logging_obj, "_dispatch_proxy_only_failure_handlers", new=AsyncMock()),
        ):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=Exception("Authentication Error, invalid key"),
                user_api_key_dict=UserAPIKeyAuth(request_route="/v1/chat/completions"),
                error_type=ProxyErrorTypes.auth_error,
            )

        assert request_data.get("first_api_call_start_time") is None
        assert "api_call_start_time" not in logging_obj.model_call_details


class TestPostCallFailureHookLiftsRecoveredPartialSpend:
    """A stream that broke mid-flight still billed the provider for the chunks
    already delivered. The streaming handler stashes that recovered usage and
    cost on the logging object; post_call_failure_hook must lift them onto
    request_data before the logging object is popped, so the failure-path spend
    callbacks (which run after the pop) record the real partial spend.
    """

    async def _run(self, request_data):
        from unittest.mock import AsyncMock, patch

        from litellm.proxy._types import UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=Exception("boom"),
                user_api_key_dict=UserAPIKeyAuth(),
            )

    @pytest.mark.asyncio
    async def test_lifts_recovered_usage_and_cost(self):
        from litellm.types.utils import Usage

        recovered_usage = Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31)
        logging_obj = MagicMock()
        logging_obj.model_call_details = {
            "combined_usage_object": recovered_usage,
            "response_cost": 3.5e-05,
        }
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(request_data)

        assert request_data["combined_usage_object"] is recovered_usage
        assert request_data["response_cost"] == 3.5e-05
        assert "litellm_logging_obj" not in request_data

    @pytest.mark.asyncio
    async def test_recovered_usage_without_cost_clobbers_client_cost_as_unpriced(self):
        from litellm.types.utils import Usage

        recovered_usage = Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31)
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"combined_usage_object": recovered_usage}
        request_data = {
            "litellm_logging_obj": logging_obj,
            "response_cost": 999.0,
            "metadata": {},
        }
        await self._run(request_data)

        assert request_data["combined_usage_object"] is recovered_usage
        assert "response_cost" in request_data
        assert request_data["response_cost"] is None

    @pytest.mark.asyncio
    async def test_no_recovered_usage_is_noop(self):
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(request_data)
        assert "combined_usage_object" not in request_data
        assert "response_cost" not in request_data


class TestChatStreamErrorFrameLogsOneExceptionOnEveryRecord:
    """A /v1/chat/completions stream whose provider reports usage and then sends an in-stream error frame, through the
    proxy. The failure callback and the spend row read the same exception, which keeps the provider's error code."""

    class _Failures(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.errors: list[dict[str, object]] = []

        async def async_log_failure_event(
            self,
            kwargs: dict[str, dict[str, dict[str, object]]],
            response_obj: object,
            start_time: object,
            end_time: object,
        ) -> None:
            self.errors.append(kwargs["standard_logging_object"]["error_information"])

    class _SpendRows:
        def __init__(self) -> None:
            self.payloads: list[dict[str, object]] = []

        async def update_database(self, **values: object) -> bool:
            from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

            payload = get_logging_payload(
                values["kwargs"], values["completion_response"], values["start_time"], values["end_time"]
            )
            self.payloads.append(dict(payload))
            return True

    @staticmethod
    def _deployment(deployment_id: str) -> dict[str, object]:
        return {
            "model_name": "fixture-chat",
            "model_info": {"id": deployment_id},
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "api_base": f"https://{deployment_id}.provider.test/v1",
                "api_key": "fixture-provider-key",
                "max_retries": 0,
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 5e-06,
            },
        }

    @staticmethod
    def _usage_then_error_frame() -> httpx.Response:
        import json

        usage_chunk: Final[dict[str, object]] = {
            "id": "chatcmpl-fixture",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
        }
        error_frame: Final = {
            "error": {"message": "synthetic cyber-policy", "type": "invalid_request_error", "code": "cyber_policy"}
        }
        body: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in (usage_chunk, error_frame))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prompts_stored", [True, False])
    @pytest.mark.parametrize("after_a_retry", [False, True])
    async def test_the_failure_callback_and_the_spend_row_record_the_error_frame_with_the_providers_code(
        self, monkeypatch: pytest.MonkeyPatch, after_a_retry: bool, prompts_stored: bool
    ) -> None:
        """The row and the callback name the same error class, code and provider. The row keeps the provider's text
        only when prompts are stored in spend logs; otherwise it withholds it, and the callback still has it."""
        import json

        import respx

        import litellm
        from litellm.constants import REDACTED_BY_LITELLM
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
        from litellm.proxy import proxy_server
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger

        held: Final[list[Coroutine[object, object, object]]] = []  # mutable-ok: collects the worker's coroutines
        failures: Final = self._Failures()
        spend_rows: Final = self._SpendRows()
        monkeypatch.setattr(GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue", held.append)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        for name in ("success_callback", "failure_callback", "input_callback", "service_callback"):
            monkeypatch.setattr(litellm, name, [])
        monkeypatch.setattr(litellm, "_async_success_callback", [failures])
        monkeypatch.setattr(litellm, "_async_failure_callback", [failures])
        monkeypatch.setattr(litellm, "callbacks", [failures, ProxyDBLogger()])
        monkeypatch.setattr(proxy_server.proxy_logging_obj, "db_spend_update_writer", spend_rows)
        monkeypatch.setattr(
            proxy_server,
            "llm_router",
            litellm.Router(model_list=[self._deployment("chat-dep")], num_retries=int(after_a_retry)),
        )
        overloaded: Final = httpx.Response(500, json={"error": {"message": "fixture overload", "type": "server_error"}})
        answers: Final = iter(
            (overloaded, self._usage_then_error_frame()) if after_a_retry else (self._usage_then_error_frame(),)
        )
        monkeypatch.setattr(proxy_server, "master_key", "sk-fixture-master")
        monkeypatch.setattr(
            proxy_server,
            "general_settings",
            {**proxy_server.general_settings, "store_prompts_in_spend_logs": prompts_stored},
        )
        body: Final = {
            "model": "fixture-chat",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        with respx.mock(assert_all_called=False) as provider_mock:
            provider_mock.route(method="POST", url__startswith="https://chat-dep.provider.test").mock(
                side_effect=lambda _: next(answers)
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://proxy.test"
            ) as client:
                reply: Final = await client.post(
                    "/v1/chat/completions", json=body, headers={"Authorization": "Bearer sk-fixture-master"}
                )
        for late in tuple(held):
            await late

        [logged] = failures.errors
        [row] = spend_rows.payloads
        recorded: Final = json.loads(str(row["metadata"]))["error_information"]
        fields: Final = ("error_class", "error_code", "llm_provider")
        assert {field: recorded[field] for field in fields} == {field: logged[field] for field in fields}
        assert recorded["error_code"] == "cyber_policy"
        assert "synthetic cyber-policy" in logged["error_message"]
        assert recorded["error_message"] == (logged["error_message"] if prompts_stored else REDACTED_BY_LITELLM)
        assert reply.status_code == 400
        assert (row["status"], row["prompt_tokens"], row["completion_tokens"]) == ("failure", 11, 3)


class TestPostCallFailureHookLiftsStandardLoggingObject:
    """Failure callbacks read standard_logging_object from request_data, but
    post_call_failure_hook pops litellm_logging_obj before they run. The hook
    must lift the logging obj's standard_logging_object onto request_data so
    failed-request spend logs keep deployment attribution (LIT-5795).
    """

    async def _run(self, request_data):
        from unittest.mock import AsyncMock, patch

        from litellm.proxy._types import UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=Exception("boom"),
                user_api_key_dict=UserAPIKeyAuth(),
            )

    @pytest.mark.asyncio
    async def test_lifts_standard_logging_object(self):
        sl_object = {"model_id": "mid-123", "model_group": "group-x"}
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"standard_logging_object": sl_object}
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(request_data)
        assert request_data["standard_logging_object"] is sl_object
        assert "litellm_logging_obj" not in request_data

    @pytest.mark.asyncio
    async def test_logging_obj_value_overwrites_preexisting_key(self):
        authoritative = {"model_id": "from-logging-obj"}
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"standard_logging_object": authoritative}
        request_data = {
            "litellm_logging_obj": logging_obj,
            "standard_logging_object": {"model_id": "client-injected"},
            "metadata": {},
        }
        await self._run(request_data)
        assert request_data["standard_logging_object"] is authoritative

    @pytest.mark.asyncio
    async def test_client_supplied_key_is_stripped_when_logging_obj_supplies_none(self):
        spoofed = {"model_id": "client-injected"}
        request_data = {"standard_logging_object": spoofed, "metadata": {}}
        await self._run(request_data)
        assert "standard_logging_object" not in request_data

        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        request_data_with_obj = {
            "litellm_logging_obj": logging_obj,
            "standard_logging_object": spoofed,
            "metadata": {},
        }
        await self._run(request_data_with_obj)
        assert "standard_logging_object" not in request_data_with_obj

    @pytest.mark.asyncio
    async def test_pass_through_failure_never_relifts_client_supplied_key(self):
        from datetime import datetime
        from unittest.mock import AsyncMock, patch

        from fastapi import HTTPException

        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy._types import UserAPIKeyAuth

        logging_obj = Logging(
            model="claude-haiku-4-5",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        )
        request_data = {
            "litellm_logging_obj": logging_obj,
            "standard_logging_object": {"model_id": "client-injected"},
            "metadata": {},
        }
        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=HTTPException(status_code=401, detail="unauthorized"),
                user_api_key_dict=UserAPIKeyAuth(request_route="/v1/chat/completions"),
            )
        assert "standard_logging_object" not in request_data
        assert "standard_logging_object" not in logging_obj.model_call_details

    @pytest.mark.asyncio
    async def test_no_standard_logging_object_is_noop(self):
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(request_data)
        assert "standard_logging_object" not in request_data


class TestPostCallFailureHookLiftsCallTypeAndStartTime:
    """A guardrail-blocked MCP tool call fails before any LLM call. The failure
    spend row is built from request_data after ``litellm_logging_obj`` is popped,
    so ``call_type`` and the request ``start_time`` must be lifted off the logging
    object first, or the Logs page shows the row as an LLM call with a blank call
    type and a 0s duration (LIT-7453).
    """

    @pytest.mark.asyncio
    async def test_failed_mcp_tool_call_spend_row_keeps_call_type_model_and_duration(self):
        import traceback
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

        request_start = real_datetime.datetime.now() - real_datetime.timedelta(seconds=2)
        logging_obj = Logging(
            model="MCP: deepwiki-ask_question",
            messages=[],
            stream=False,
            call_type="call_mcp_tool",
            start_time=request_start,
            litellm_call_id="call-1",
            function_id="fn-1",
        )
        logging_obj.update_environment_variables(
            model="MCP: deepwiki-ask_question",
            user="",
            optional_params={},
            litellm_params={"metadata": {"user_api_key_hash": "hashed"}},
        )
        blocked = Exception("Content blocked: keyword 'confidential' detected")
        logging_obj.failure_handler(blocked, traceback.format_exc(), request_start, real_datetime.datetime.now())
        request_data = {
            "name": "deepwiki-ask_question",
            "arguments": {"question": "confidential"},
            "litellm_logging_obj": logging_obj,
        }
        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        spend_writer = SimpleNamespace(update_database=AsyncMock())
        original_callbacks = list(litellm.callbacks)
        litellm.callbacks = [ProxyDBLogger(spend_writer=lambda: spend_writer)]
        try:
            with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
                await proxy_logging_obj.post_call_failure_hook(
                    request_data=request_data,
                    original_exception=blocked,
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
                )
        finally:
            litellm.callbacks = original_callbacks
            ProxyLogging._callback_capabilities_cache.clear()

        db_call = spend_writer.update_database.call_args.kwargs
        payload = get_logging_payload(
            kwargs=db_call["kwargs"],
            response_obj=db_call["completion_response"],
            start_time=db_call["start_time"],
            end_time=db_call["end_time"],
        )
        assert payload["call_type"] == "call_mcp_tool"
        assert payload["model"] == "MCP: deepwiki-ask_question"
        assert payload["endTime"] - payload["startTime"] >= real_datetime.timedelta(seconds=2)


class TestPostCallFailureHookEstimatesDispatchedInputTokens:
    """A non-stream request that failed after dispatch (timeout, provider
    error) consumed provider-billed input tokens but recovered no usage.
    post_call_failure_hook must estimate the input side onto request_data so
    the spend log's failure row records what was sent instead of zero
    (LIT-5690). On a timeout that estimate is priced at the model's input
    rate since the provider bills the prompt it accepted (LIT-145); other
    post-dispatch failures keep zero spend. A provider's own 429 (a
    vendor-category ``RateLimitError`` that names its provider) billed no
    input, so it is not estimated; every other post-dispatch failure, a 429
    of LiteLLM's own limiters included, still is.
    """

    async def _run(self, request_data, original_exception: Exception | None = None):
        from unittest.mock import AsyncMock, patch

        from litellm.proxy._types import UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=original_exception or Exception("boom"),
                user_api_key_dict=UserAPIKeyAuth(),
            )

    def _timeout(self, model: str, cause: Exception) -> Exception:
        try:
            try:
                raise cause
            except Exception as inner:
                raise litellm.Timeout("Request timed out.", model=model, llm_provider="openai") from inner
        except litellm.Timeout as timed_out:
            return timed_out

    def _logging_obj(self, model_call_details):
        logging_obj = MagicMock()
        logging_obj.model_call_details = model_call_details
        return logging_obj

    @pytest.mark.asyncio
    async def test_timed_out_request_estimates_input_tokens_priced_at_input_rate(self):
        from datetime import datetime

        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "count these input tokens please"}],
                    "call_type": "acompletion",
                }
            ),
            "metadata": {},
            "response_cost": 123.0,
        }
        await self._run(
            request_data, original_exception=self._timeout("gpt-3.5-turbo", httpx.ReadTimeout("no bytes in time"))
        )

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        assert estimated.prompt_tokens > 0
        assert estimated.completion_tokens == 0
        assert estimated.total_tokens == estimated.prompt_tokens
        expected_input_cost, _ = litellm.cost_per_token(model="gpt-3.5-turbo", prompt_tokens=estimated.prompt_tokens)
        assert expected_input_cost > 0
        assert request_data["response_cost"] == pytest.approx(expected_input_cost)

    @pytest.mark.asyncio
    async def test_client_disconnect_after_dispatch_is_priced_at_input_rate(self):
        from datetime import datetime

        from fastapi import HTTPException

        from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL
        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "count these input tokens please"}],
                    "call_type": "acompletion",
                    LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL: True,
                }
            ),
            "metadata": {},
        }
        await self._run(
            request_data,
            original_exception=HTTPException(
                status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail="Client disconnected the request"
            ),
        )

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected_input_cost, _ = litellm.cost_per_token(model="gpt-3.5-turbo", prompt_tokens=estimated.prompt_tokens)
        assert expected_input_cost > 0
        assert request_data["response_cost"] == pytest.approx(expected_input_cost)

    @pytest.mark.asyncio
    async def test_upstream_499_error_is_a_plain_failure_not_a_priced_disconnect(self):
        """A provider answering HTTP 499 surfaces as litellm.APIError with status_code 499. Only the
        proxy's own disconnect HTTPException means the caller hung up mid-generation, so the upstream
        error keeps the estimated usage at zero cost like any other post-dispatch provider error."""
        from datetime import datetime

        from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime(2026, 1, 1, 12, 0, 0),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "count these input tokens please"}],
                    "call_type": "acompletion",
                }
            ),
            "metadata": {},
        }
        await self._run(
            request_data,
            original_exception=litellm.APIError(
                status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED,
                message="client closed request",
                llm_provider="openai",
                model="gpt-3.5-turbo",
            ),
        )

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        assert estimated.prompt_tokens > 0
        assert request_data["response_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_client_disconnect_after_the_call_already_completed_is_not_priced_again(self):
        """The LLM task finished and claimed its success log (which carries the real usage and cost)
        while a during_call guardrail task was still pending, then the caller hung up. The 499 raised
        for that disconnect must not price the prompt a second time."""
        from datetime import datetime

        from fastapi import HTTPException

        from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
        from litellm.litellm_core_utils.litellm_logging import Logging

        logging_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "count these input tokens please"}],
            stream=False,
            call_type="acompletion",
            start_time=datetime(2026, 1, 1, 12, 0, 0),
            litellm_call_id="completed-before-disconnect",
            function_id="fn",
        )
        logging_obj.model_call_details.update(
            {
                "first_api_call_start_time": datetime(2026, 1, 1, 12, 0, 1),
                "model": "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": "count these input tokens please"}],
                "call_type": "acompletion",
            }
        )
        assert logging_obj.claim_async_success_log()
        logging_obj.mark_async_success_log_enqueued()
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(
            request_data,
            original_exception=HTTPException(
                status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail="Client disconnected the request"
            ),
        )

        assert request_data.get("response_cost", 0.0) == 0.0

    @pytest.mark.asyncio
    async def test_client_disconnect_with_a_claimed_but_deferred_success_log_is_still_priced(self):
        """With a post_call guardrail registered the success log is claimed but parked in the deferred slot,
        and a 499 raised before the flush means it never runs. Nothing else bills that request, so the
        failure row keeps the estimated input cost."""
        from datetime import datetime

        from fastapi import HTTPException

        from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
        from litellm.litellm_core_utils.litellm_logging import Logging

        logging_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "count these input tokens please"}],
            stream=False,
            call_type="acompletion",
            start_time=datetime(2026, 1, 1, 12, 0, 0),
            litellm_call_id="deferred-success-never-flushed",
            function_id="fn",
        )
        logging_obj.model_call_details.update(
            {
                "first_api_call_start_time": datetime(2026, 1, 1, 12, 0, 1),
                "model": "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": "count these input tokens please"}],
                "call_type": "acompletion",
            }
        )
        logging_obj.defer_async_logging = True
        assert logging_obj.claim_async_success_log()
        logging_obj.enqueue_deferred_logging = lambda: None
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(
            request_data,
            original_exception=HTTPException(
                status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail="Client disconnected the request"
            ),
        )

        assert request_data["response_cost"] > 0.0

    @pytest.mark.asyncio
    async def test_client_disconnect_before_provider_handoff_is_not_priced(self):
        """A caller that hung up while the request was still in pre-call hooks never reached the
        provider, so there is no handoff instant on the logging object and the 499 row is not priced."""
        from datetime import datetime
        from unittest.mock import AsyncMock, patch

        from fastapi import HTTPException

        from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy._types import UserAPIKeyAuth

        logging_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "count these input tokens please"}],
            stream=False,
            call_type="acompletion",
            start_time=datetime.now(),
            litellm_call_id="lit145-pre-handoff",
            function_id="lit145",
        )
        assert logging_obj.model_call_details.get("first_api_call_start_time") is None
        request_data = {"litellm_logging_obj": logging_obj, "model": "gpt-3.5-turbo", "metadata": {}}

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with (
            patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()),
            patch.object(proxy_logging_obj, "_dispatch_proxy_only_failure_handlers", new=AsyncMock()),
        ):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=HTTPException(
                    status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail="Client disconnected the request"
                ),
                user_api_key_dict=UserAPIKeyAuth(request_route="/v1/chat/completions"),
            )

        assert request_data.get("first_api_call_start_time") is None
        assert "combined_usage_object" not in request_data
        assert request_data.get("response_cost", 0.0) == 0.0

    @pytest.mark.asyncio
    async def test_connect_timeout_never_reached_the_provider_stays_zero_cost(self):
        from datetime import datetime

        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "count these input tokens please"}],
                    "call_type": "acompletion",
                }
            ),
            "metadata": {},
        }
        await self._run(
            request_data, original_exception=self._timeout("gpt-3.5-turbo", httpx.ConnectTimeout("no route"))
        )

        assert isinstance(request_data["combined_usage_object"], Usage)
        assert request_data["response_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_dispatched_non_timeout_failure_estimates_input_tokens_with_zero_cost(self):
        from datetime import datetime

        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "count these input tokens please"}],
                    "call_type": "acompletion",
                }
            ),
            "metadata": {},
            "response_cost": 123.0,
        }
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        assert estimated.prompt_tokens > 0
        assert request_data["response_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_provider_rate_limit_refusal_is_not_tokenized(self):
        """A provider's 429 bills no input, so there is nothing to estimate, and the estimate would tokenize the
        whole prompt of every refusal."""
        from datetime import datetime

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "claude-opus-4-5",
                    "messages": [{"role": "user", "content": "a prompt the provider refused"}],
                    "call_type": "anthropic_messages",
                }
            ),
            "metadata": {},
        }
        refusal = litellm.RateLimitError(
            "AnthropicException - rate_limit_error", llm_provider="anthropic", model="claude-opus-4-5"
        )
        with patch("litellm.token_counter", return_value=7) as counter:
            await self._run(request_data, original_exception=refusal)

        assert counter.call_count == 0
        assert "combined_usage_object" not in request_data
        assert "response_cost" not in request_data

    @pytest.mark.asyncio
    async def test_litellm_own_rate_limit_after_dispatch_keeps_its_estimate(self):
        """Only the provider's refusal skips the estimate: a 429 of LiteLLM's own limiter says nothing of what the
        provider billed, so a dispatched request it fails is estimated as before."""
        from datetime import datetime

        from litellm.exceptions import RateLimitErrorCategory

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "claude-opus-4-5",
                    "messages": [{"role": "user", "content": "a prompt the proxy limited"}],
                    "call_type": "anthropic_messages",
                }
            ),
            "metadata": {},
        }
        limited = litellm.RateLimitError(
            "over the key's tpm",
            llm_provider="anthropic",
            model="claude-opus-4-5",
            category=RateLimitErrorCategory.LITELLM_RATE_LIMIT,
        )
        with patch("litellm.token_counter", return_value=7):
            await self._run(request_data, original_exception=limited)

        assert request_data["combined_usage_object"].prompt_tokens == 7
        assert request_data["response_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_model_rate_limit_check_refusal_after_dispatch_keeps_its_estimate(self):
        """``enforce_model_rate_limits`` raises its 429 with ``llm_provider=""`` and no category, so it carries the
        default vendor category; it is still LiteLLM's own limiter, and a dispatched request it fails is estimated."""
        from datetime import datetime

        from litellm.types.router import RouterErrors

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "claude-opus-4-5",
                    "messages": [{"role": "user", "content": "a prompt the deployment's tpm limit refused"}],
                    "call_type": "anthropic_messages",
                }
            ),
            "metadata": {},
        }
        limited = litellm.RateLimitError(
            message="Model rate limit exceeded. TPM limit=100, current usage=100",
            llm_provider="",
            model="claude-opus-4-5",
            response=httpx.Response(
                status_code=429,
                content=f"{RouterErrors.user_defined_ratelimit_error.value} tpm limit=100. current usage=100. "
                "id=dep-1, model_group=claude-opus-4-5",
                headers={"retry-after": str(60)},
                request=httpx.Request(
                    method="model_rate_limit_check",
                    url="https://github.com/BerriAI/litellm",
                ),
            ),
        )
        with patch("litellm.token_counter", return_value=7) as counter:
            await self._run(request_data, original_exception=limited)

        assert counter.call_count > 0
        assert request_data["combined_usage_object"].prompt_tokens == 7
        assert request_data["response_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_failure_before_dispatch_stays_zero(self):
        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "never dispatched"}],
                }
            ),
            "metadata": {},
        }
        await self._run(request_data)

        assert "combined_usage_object" not in request_data
        assert "response_cost" not in request_data

    @pytest.mark.asyncio
    async def test_proxy_only_error_never_dispatched_stays_zero(self):
        from datetime import datetime

        from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "no-such-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL: True,
                }
            ),
            "metadata": {},
        }
        await self._run(request_data)

        assert "combined_usage_object" not in request_data
        assert "response_cost" not in request_data

    @pytest.mark.asyncio
    async def test_recovered_partial_usage_wins_over_estimate(self):
        from datetime import datetime

        from litellm.types.utils import Usage

        recovered_usage = Usage(prompt_tokens=30, completion_tokens=7, total_tokens=37)
        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "mid-stream failure"}],
                    "call_type": "acompletion",
                    "combined_usage_object": recovered_usage,
                    "response_cost": 3.5e-05,
                }
            ),
            "metadata": {},
        }
        await self._run(request_data)

        assert request_data["combined_usage_object"] is recovered_usage
        assert request_data["response_cost"] == 3.5e-05

    @pytest.mark.asyncio
    async def test_dispatched_failure_with_text_completion_prompt(self):
        from datetime import datetime

        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": "a plain text-completion prompt string",
                    "call_type": "atext_completion",
                }
            ),
            "metadata": {},
        }
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        assert estimated.prompt_tokens > 0
        assert estimated.completion_tokens == 0

    def _dispatched_request_data(self, messages, optional_params, call_type="acompletion"):
        from datetime import datetime

        return {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": messages,
                    "optional_params": optional_params,
                    "call_type": call_type,
                }
            ),
            "metadata": {},
        }

    @pytest.mark.asyncio
    async def test_image_message_estimated_without_fetching_image(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this image"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "http://127.0.0.1:1/unreachable.png", "detail": "high"},
                    },
                ],
            }
        ]
        request_data = self._dispatched_request_data(messages, {})
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", messages=messages, use_default_image_token_count=True
        )
        assert estimated.prompt_tokens == expected
        assert estimated.prompt_tokens > 0

    @pytest.mark.asyncio
    async def test_embedding_string_list_input_counted_in_estimate(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        embedding_input = ["first embedding text", "second embedding text"]
        request_data = self._dispatched_request_data(embedding_input, {}, call_type="aembedding")
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(model="gpt-3.5-turbo", text="".join(embedding_input))
        assert estimated.prompt_tokens == expected

    @pytest.mark.asyncio
    async def test_transcription_checksum_not_estimated(self):
        request_data = self._dispatched_request_data("a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6", {}, call_type="atranscription")
        await self._run(request_data)

        assert "combined_usage_object" not in request_data
        assert "response_cost" not in request_data

    @pytest.mark.asyncio
    async def test_anthropic_system_prompt_counted_in_estimate(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        system_prompt = "You are a verbose historian who narrates every fact in exhaustive detail."
        messages = [{"role": "user", "content": "write a short essay"}]
        request_data = self._dispatched_request_data(messages, {"system": system_prompt, "max_tokens": 100})
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", messages=messages
        ) + litellm_module.token_counter(model="gpt-3.5-turbo", text=system_prompt)
        assert estimated.prompt_tokens == expected

    @pytest.mark.asyncio
    async def test_anthropic_system_text_blocks_counted_in_estimate(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        system_blocks = [
            {"type": "text", "text": "part one of the system prompt. "},
            {"type": "text", "text": "part two of the system prompt."},
        ]
        messages = [{"role": "user", "content": "write a short essay"}]
        request_data = self._dispatched_request_data(messages, {"system": system_blocks})
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", messages=messages
        ) + litellm_module.token_counter(
            model="gpt-3.5-turbo", text="part one of the system prompt. part two of the system prompt."
        )
        assert estimated.prompt_tokens == expected

    @pytest.mark.asyncio
    async def test_responses_instructions_counted_in_estimate(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        instructions = "Answer every question as a meticulous archivist."
        request_data = self._dispatched_request_data("summarize the archive", {"instructions": instructions})
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", text="summarize the archive"
        ) + litellm_module.token_counter(model="gpt-3.5-turbo", text=instructions)
        assert estimated.prompt_tokens == expected

    @pytest.mark.asyncio
    async def test_request_body_system_counted_when_optional_params_empty(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        system_prompt = "You are a meticulous cartographer who labels every landmark."
        messages = [{"role": "user", "content": "draw me a map"}]
        request_data = {
            **self._dispatched_request_data(messages, {}, call_type="aanthropic_messages"),
            "system": system_prompt,
        }
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", messages=messages
        ) + litellm_module.token_counter(model="gpt-3.5-turbo", text=system_prompt)
        assert estimated.prompt_tokens == expected

    @pytest.mark.asyncio
    async def test_optional_params_system_wins_over_request_body_system(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        dispatched_system = "short dispatched system prompt"
        messages = [{"role": "user", "content": "hello"}]
        request_data = {
            **self._dispatched_request_data(messages, {"system": dispatched_system}),
            "system": "a much longer request body system prompt that must not be double counted here",
        }
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", messages=messages
        ) + litellm_module.token_counter(model="gpt-3.5-turbo", text=dispatched_system)
        assert estimated.prompt_tokens == expected


class _KeepsTheLastMessage(CustomLogger):
    async def async_logging_hook(self, kwargs, result, call_type):
        return {**kwargs, "messages": kwargs["messages"][-1:]}, result


class _SeesTheFailureUsage(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.usage: tuple[object, ...] = ()

    async def async_post_call_failure_hook(
        self, request_data, original_exception, user_api_key_dict, traceback_str=None
    ):
        self.usage = (*self.usage, request_data.get("combined_usage_object"))


class TestFailureRowCountsWhatTheProviderSaw:
    """A request can fail in the proxy after its provider answered, or at the provider after LiteLLM sent it.
    Its failure row counts the usage the provider reported, else an estimate of the messages LiteLLM sent,
    whatever a logging hook or message redaction left in the logged messages."""

    _SENT: Final = (
        {"role": "system", "content": "fixture system prompt " * 20},
        {"role": "user", "content": "fixture first question " * 20},
        {"role": "assistant", "content": "fixture first answer " * 20},
        {"role": "user", "content": "fixture second question"},
    )

    def _sent_call(self, call_id: str, hooks: tuple[CustomLogger, ...] = (), redacted: bool = False):
        from litellm.litellm_core_utils.litellm_logging import Logging

        logging_obj: Final = Logging(
            model="gpt-3.5-turbo",
            messages=[dict(message) for message in self._SENT],
            stream=False,
            call_type="acompletion",
            start_time=real_datetime.datetime.now(),
            litellm_call_id=call_id,
            function_id="fn",
            dynamic_async_success_callbacks=list(hooks),
        )
        logging_obj.update_environment_variables(
            model="gpt-3.5-turbo",
            user="",
            optional_params={},
            litellm_params={
                "metadata": {
                    "user_api_key_hash": "hashed",
                    "headers": {"x-litellm-enable-message-redaction": "true"} if redacted else {},
                }
            },
        )
        logging_obj.pre_call(input=logging_obj.messages, api_key="")
        return logging_obj

    async def _answer(self, logging_obj, usage, enqueued: bool = True) -> None:
        from litellm.types.utils import Choices, Message, ModelResponse

        if enqueued:
            assert logging_obj.claim_async_success_log()
            logging_obj.mark_async_success_log_enqueued()
        await logging_obj.async_success_handler(
            result=ModelResponse(
                model="gpt-3.5-turbo",
                choices=[Choices(message=Message(role="assistant", content="fixture answer"))],
                usage=usage,
            ),
            start_time=real_datetime.datetime.now(),
            end_time=real_datetime.datetime.now(),
        )

    async def _failure_row(self, logging_obj, failure: Exception, *loggers: CustomLogger):
        from types import SimpleNamespace

        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

        proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        spend_writer: Final = SimpleNamespace(update_database=AsyncMock())
        try:
            with (
                patch.object(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: spend_writer), *loggers]),
                patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()),
            ):
                await proxy_logging_obj.post_call_failure_hook(
                    request_data={"litellm_logging_obj": logging_obj, "metadata": {}},
                    original_exception=failure,
                    user_api_key_dict=UserAPIKeyAuth(),
                )
        finally:
            ProxyLogging._callback_capabilities_cache.clear()

        db_call: Final = spend_writer.update_database.call_args.kwargs
        row: Final = get_logging_payload(
            kwargs=db_call["kwargs"],
            response_obj=db_call["completion_response"],
            start_time=db_call["start_time"],
            end_time=db_call["end_time"],
        )
        return (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]), db_call["response_cost"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("hooks", [(), (_KeepsTheLastMessage(),)], ids=["no-logging-hook", "hook-edits-messages"])
    async def test_a_failure_after_the_provider_answered_counts_the_usage_it_reported(self, hooks):
        from litellm.types.utils import Usage

        reported: Final = Usage(prompt_tokens=12, completion_tokens=3, total_tokens=15)
        logging_obj: Final = self._sent_call("answered-then-failed", hooks)
        await self._answer(logging_obj, reported)
        failure_hook: Final = _SeesTheFailureUsage()

        tokens, cost = await self._failure_row(
            logging_obj, RuntimeError("the proxy failed after the answer"), failure_hook
        )

        expected: Final = (reported.prompt_tokens, reported.completion_tokens, reported.total_tokens)
        assert tokens == expected
        assert cost == 0.0
        assert [
            (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)
            for usage in failure_hook.usage
            if isinstance(usage, Usage)
        ] == [expected]

    @pytest.mark.asyncio
    async def test_a_provider_failure_with_message_logging_off_estimates_the_messages_it_sent(self):
        import traceback

        async def provider_failure_row(redacted: bool) -> tuple[object, ...]:
            logging_obj: Final = self._sent_call("provider-failed", redacted=redacted)
            failure: Final = litellm.APIError(
                status_code=500, message="provider failed", llm_provider="openai", model="gpt-3.5-turbo"
            )
            logging_obj.failure_handler(
                failure, traceback.format_exc(), real_datetime.datetime.now(), real_datetime.datetime.now()
            )
            tokens, _cost = await self._failure_row(logging_obj, failure)
            return tokens

        logged: Final = await provider_failure_row(redacted=False)
        assert logged[0] > 100
        assert await provider_failure_row(redacted=True) == logged

    @pytest.mark.asyncio
    async def test_a_client_disconnect_before_the_success_log_ran_still_prices_the_prompt(self):
        """With a post_call guardrail registered the success log is parked, so a 499 raised before it runs leaves
        no success row even when a payload was already built, and the failure row keeps the priced estimate."""
        from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
        from litellm.types.utils import Usage

        logging_obj: Final = self._sent_call("parked-then-disconnected")
        await self._answer(logging_obj, Usage(prompt_tokens=12, completion_tokens=3, total_tokens=15), enqueued=False)

        _tokens, cost = await self._failure_row(
            logging_obj,
            HTTPException(
                status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail="Client disconnected the request"
            ),
        )

        assert cost > 0.0


from typing import cast

import litellm
from litellm.proxy.utils import create_model_info_response
from litellm.types.router import DeploymentModelListingInfo
from litellm.types.utils import ModelInfo


def _fake_model_info(**fields: object) -> ModelInfo:
    return cast(ModelInfo, dict(fields))


def _raise_unmapped(model_id: str) -> ModelInfo:
    raise ValueError(f"This model isn't mapped yet: {model_id}")


def test_create_model_info_response_includes_max_tokens_from_lookup():
    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=128000, max_output_tokens=16384),
    )

    assert response["id"] == "some-model"
    assert response["object"] == "model"
    assert response["max_input_tokens"] == 128000
    assert response["max_output_tokens"] == 16384


def test_create_model_info_response_does_not_call_router_group_info():
    router = MagicMock()
    router.get_model_listing_info.return_value = None

    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=router,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=128000, max_output_tokens=16384),
    )

    router.get_model_group_info.assert_not_called()
    assert response["max_input_tokens"] == 128000


def test_create_model_info_response_uses_deployment_limits_when_not_in_cost_map():
    router = MagicMock()
    router.get_model_listing_info.return_value = DeploymentModelListingInfo(
        cost_map_keys=("my-custom-deployment",), max_input_tokens=32000, max_output_tokens=8000
    )

    response = create_model_info_response(
        model_id="my-custom-deployment",
        provider="openai",
        llm_router=router,
        get_model_info=_raise_unmapped,
    )

    router.get_model_group_info.assert_not_called()
    assert response["max_input_tokens"] == 32000
    assert response["max_output_tokens"] == 8000


def test_create_model_info_response_uses_deployment_mode_for_auto_router():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "claude-sonnet",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "test-key"},
            },
            {
                "model_name": "claude-auto",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {
                        "tiers": {
                            "SIMPLE": "claude-sonnet",
                            "MEDIUM": "claude-sonnet",
                            "COMPLEX": "claude-sonnet",
                        }
                    },
                    "complexity_router_default_model": "claude-sonnet",
                },
                "model_info": {
                    "mode": "chat",
                    "max_input_tokens": 1_000_000,
                    "max_output_tokens": 128_000,
                },
            },
        ]
    )

    response = create_model_info_response(
        model_id="claude-auto",
        provider="openai",
        llm_router=router,
        get_model_info=_raise_unmapped,
    )

    assert response["mode"] == "chat"
    assert response["max_input_tokens"] == 1_000_000
    assert response["max_output_tokens"] == 128_000


def test_create_model_info_response_deployment_limits_override_cost_map():
    router = MagicMock()
    router.get_model_listing_info.return_value = DeploymentModelListingInfo(
        cost_map_keys=("gpt-4o",), max_input_tokens=200000, max_output_tokens=None
    )

    response = create_model_info_response(
        model_id="gpt-4o",
        provider="openai",
        llm_router=router,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=128000, max_output_tokens=16384),
    )

    assert response["max_input_tokens"] == 200000
    assert response["max_output_tokens"] == 16384


def test_create_model_info_response_reports_widest_window_in_a_mixed_group():
    """A group mixing models advertises the widest window, not whichever is listed first."""
    limits = {
        "small-model": _fake_model_info(max_input_tokens=200000, max_output_tokens=4096, mode="chat"),
        "large-model": _fake_model_info(max_input_tokens=1000000, max_output_tokens=128000, mode="chat"),
    }

    for keys in (("small-model", "large-model"), ("large-model", "small-model")):
        router = MagicMock()
        router.get_model_listing_info.return_value = DeploymentModelListingInfo(
            cost_map_keys=keys, max_input_tokens=None, max_output_tokens=None
        )

        response = create_model_info_response(
            model_id="house-claude",
            provider="openai",
            llm_router=router,
            get_model_info=lambda model: limits[model],
        )

        assert response["max_input_tokens"] == 1000000, keys
        assert response["max_output_tokens"] == 128000, keys


def test_create_model_info_response_resolves_alias_once_per_listing():
    """The alias is the same for every deployment in the group, so it is looked up once."""
    seen: list[str] = []

    def _tracking_get_model_info(model: str) -> ModelInfo:
        seen.append(model)
        return _fake_model_info(max_input_tokens=128000)

    router = MagicMock()
    router.get_model_listing_info.return_value = DeploymentModelListingInfo(
        cost_map_keys=("model-a", "model-b"), max_input_tokens=None, max_output_tokens=None
    )

    create_model_info_response(
        model_id="house-model",
        provider="openai",
        llm_router=router,
        get_model_info=_tracking_get_model_info,
    )

    assert seen.count("house-model") == 1
    assert sorted(seen) == ["house-model", "model-a", "model-b"]


def test_create_model_info_response_survives_malformed_configured_limits():
    from litellm import Router

    router = Router(
        model_list=[
            {
                "model_name": "bad-limit-model",
                "litellm_params": {"model": "openai/some-unmapped-model"},
                "model_info": {"max_input_tokens": "128,000"},
            }
        ]
    )

    response = create_model_info_response(
        model_id="bad-limit-model",
        provider="openai",
        llm_router=router,
        get_model_info=_raise_unmapped,
    )

    assert response["id"] == "bad-limit-model"
    assert "max_input_tokens" not in response
    assert "max_output_tokens" not in response


@pytest.mark.parametrize("bad_value", ["128,000", "", "unlimited", [128000], {"max": 128000}, True])
def test_create_model_info_response_survives_malformed_cost_map_limits(bad_value):
    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=bad_value, max_output_tokens=bad_value),
    )

    assert response["id"] == "some-model"
    assert "max_input_tokens" not in response
    assert "max_output_tokens" not in response


def test_create_model_info_response_keeps_valid_cost_map_limit_beside_malformed_one():
    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens="128,000", max_output_tokens=16384),
    )

    assert "max_input_tokens" not in response
    assert response["max_output_tokens"] == 16384


def test_create_model_info_response_survives_malformed_limits_registered_by_router():
    """A deployment's model_info is registered into litellm.model_cost verbatim, so a
    malformed configured limit reaches the listing through the real cost-map lookup and
    not just the router index. Guarding only the index path still 500s the whole listing."""
    from litellm import Router

    saved_model_cost = dict(litellm.model_cost)
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "openai/some-unmapped-model",
                    "litellm_params": {"model": "openai/some-unmapped-model"},
                    "model_info": {"max_input_tokens": "128,000"},
                }
            ]
        )

        response = create_model_info_response(
            model_id="openai/some-unmapped-model",
            provider="openai",
            llm_router=router,
        )
    finally:
        litellm.model_cost.clear()
        litellm.model_cost.update(saved_model_cost)

    assert response["id"] == "openai/some-unmapped-model"
    assert "max_input_tokens" not in response


def test_create_model_info_response_emits_integer_token_counts():
    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=128000, max_output_tokens=16384),
    )

    assert isinstance(response["max_input_tokens"], int)
    assert isinstance(response["max_output_tokens"], int)


def test_create_model_info_response_omits_unknown_individual_limit():
    response = create_model_info_response(
        model_id="some-embedding",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=8191),
    )

    assert response["max_input_tokens"] == 8191
    assert "max_output_tokens" not in response


def test_create_model_info_response_omits_limits_when_lookup_raises():
    response = create_model_info_response(
        model_id="openai/*",
        provider="openai",
        llm_router=None,
        get_model_info=_raise_unmapped,
    )

    assert response["id"] == "openai/*"
    assert "max_input_tokens" not in response
    assert "max_output_tokens" not in response


def test_create_model_info_response_no_router_keeps_base_fields():
    response = create_model_info_response(
        model_id="totally-unknown-model-xyz",
        provider="openai",
        llm_router=None,
        get_model_info=_raise_unmapped,
    )

    assert response == {
        "id": "totally-unknown-model-xyz",
        "object": "model",
        "created": response["created"],
        "owned_by": "openai",
    }


def test_create_model_info_response_reads_real_cost_map():
    response = create_model_info_response(model_id="gpt-4o", provider="openai", llm_router=None)

    assert isinstance(response["max_input_tokens"], int)
    assert response["max_input_tokens"] > 0
    assert isinstance(response["max_output_tokens"], int)
    assert response["max_output_tokens"] > 0


def test_create_model_info_response_includes_mode_from_lookup():
    response = create_model_info_response(
        model_id="text-embedding-3-small",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(mode="embedding"),
    )

    assert response["mode"] == "embedding"


def test_create_model_info_response_omits_mode_when_lookup_raises():
    response = create_model_info_response(
        model_id="my-custom-deployment",
        provider="openai",
        llm_router=None,
        get_model_info=_raise_unmapped,
    )

    assert "mode" not in response


def test_create_model_info_response_omits_non_string_mode():
    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(mode=None),
    )

    assert "mode" not in response


class TestPostCallFailureHookLLMExceptionAlerting:
    """The llm_exceptions alert is for infra / LLM-API failures, not user
    errors (https://github.com/BerriAI/litellm/issues/3395). Already-normalized
    client errors must be excluded so a guardrail content-policy block never
    pages on-call. 5xx proxy errors still alert."""

    async def _alerted(self, exc: Exception) -> AsyncMock:
        import asyncio

        from litellm.proxy._types import AlertType, UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = [AlertType.llm_exceptions]
        alerting_handler = AsyncMock()
        with (
            patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()),
            patch.object(proxy_logging_obj, "alerting_handler", new=alerting_handler),
        ):
            await proxy_logging_obj.post_call_failure_hook(
                request_data={},
                original_exception=exc,
                user_api_key_dict=UserAPIKeyAuth(),
            )
        await asyncio.sleep(0)  # let the fire-and-forget alert task run
        return alerting_handler

    @pytest.mark.asyncio
    async def test_proxy_exception_does_not_alert(self):
        from litellm.proxy._types import ProxyException

        exc = ProxyException(
            message="content blocked",
            type="invalid_request_error",
            param=None,
            code=400,
            openai_code="content_policy_violation",
        )
        assert (await self._alerted(exc)).called is False

    @pytest.mark.asyncio
    async def test_http_exception_does_not_alert(self):
        assert (await self._alerted(HTTPException(status_code=400, detail="blocked"))).called is False

    @pytest.mark.asyncio
    async def test_genuine_llm_api_error_still_alerts(self):
        assert (await self._alerted(Exception("upstream 503"))).called is True

    @pytest.mark.asyncio
    async def test_http_exception_5xx_alerts(self):
        alerting_handler = await self._alerted(
            HTTPException(
                status_code=502,
                detail={
                    "error": "Headroom compression service returned an error",
                    "status_code": 503,
                    "guardrail_name": "headroom-compression-global",
                },
            )
        )
        assert alerting_handler.called is True
        assert "headroom-compression-global" in alerting_handler.call_args.kwargs["message"]

    @pytest.mark.asyncio
    async def test_proxy_exception_5xx_alerts(self):
        from litellm.proxy._types import ProxyException

        alerting_handler = await self._alerted(
            ProxyException(
                message="guardrail backend down",
                type="internal_server_error",
                param=None,
                code=503,
            )
        )
        assert alerting_handler.called is True

    @pytest.mark.asyncio
    async def test_http_exception_429_does_not_alert(self):
        alerting_handler = await self._alerted(HTTPException(status_code=429, detail="rate limited"))
        assert alerting_handler.called is False


class TestPostCallFailureHookProxyExceptionLogging:
    """A guardrail block raises a ProxyException; on an LLM route it must still
    drive proxy-only failure logging (_handle_logging_proxy_only_error) so the
    blocked request is recorded, exactly as the old HTTPException did. Before
    LIT-3751 the classifier only matched HTTPException, so switching AIM to
    ProxyException silently dropped the rejected prompt from failure logs."""

    async def _logged(self, exc, *, request_route) -> bool:
        from unittest.mock import AsyncMock

        from litellm.proxy._types import UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        handle_mock = AsyncMock()
        with (
            patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()),
            patch.object(
                proxy_logging_obj,
                "_handle_logging_proxy_only_error",
                new=handle_mock,
            ),
        ):
            await proxy_logging_obj.post_call_failure_hook(
                request_data={},
                original_exception=exc,
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", request_route=request_route),
            )
        return handle_mock.await_count > 0

    def _block(self):
        from litellm.proxy._types import ProxyException

        return ProxyException(
            message="content blocked",
            type="invalid_request_error",
            param=None,
            code=400,
            openai_code="content_policy_violation",
        )

    @pytest.mark.asyncio
    async def test_proxy_exception_on_llm_route_is_logged(self):
        assert await self._logged(self._block(), request_route="/v1/chat/completions") is True

    @pytest.mark.asyncio
    async def test_generic_exception_on_llm_route_is_not_logged(self):
        # A raw provider/unknown exception is logged by the LLM call path, not here.
        assert await self._logged(Exception("upstream 503"), request_route="/v1/chat/completions") is False


class TestShouldUseSmtpSsl:
    def test_port_465_uses_ssl(self, monkeypatch):
        from litellm.proxy.utils import _should_use_smtp_ssl

        monkeypatch.delenv("SMTP_USE_SSL", raising=False)
        assert _should_use_smtp_ssl(smtp_port=465) is True

    def test_smtp_use_ssl_env_var_forces_ssl_on_any_port(self, monkeypatch):
        from litellm.proxy.utils import _should_use_smtp_ssl

        monkeypatch.setenv("SMTP_USE_SSL", "True")
        assert _should_use_smtp_ssl(smtp_port=2465) is True

    def test_port_587_uses_plain_smtp(self, monkeypatch):
        from litellm.proxy.utils import _should_use_smtp_ssl

        monkeypatch.delenv("SMTP_USE_SSL", raising=False)
        assert _should_use_smtp_ssl(smtp_port=587) is False


class TestCreateSmtpConnection:
    def test_port_465_creates_smtp_ssl_with_verified_context(self, monkeypatch):
        import ssl

        from litellm.proxy.utils import _create_smtp_connection

        monkeypatch.delenv("SMTP_USE_SSL", raising=False)
        with (
            patch("smtplib.SMTP_SSL") as mock_smtp_ssl,
            patch("smtplib.SMTP") as mock_smtp,
        ):
            result = _create_smtp_connection(smtp_host="mail.example.com", smtp_port=465, timeout=30.0)

        mock_smtp.assert_not_called()
        assert result is mock_smtp_ssl.return_value
        _, kwargs = mock_smtp_ssl.call_args
        assert kwargs["host"] == "mail.example.com"
        assert kwargs["port"] == 465
        assert kwargs["timeout"] == 30.0
        context = kwargs["context"]
        assert isinstance(context, ssl.SSLContext)
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname is True

    def test_port_587_creates_plain_smtp(self, monkeypatch):
        from litellm.proxy.utils import _create_smtp_connection

        monkeypatch.delenv("SMTP_USE_SSL", raising=False)
        with (
            patch("smtplib.SMTP_SSL") as mock_smtp_ssl,
            patch("smtplib.SMTP") as mock_smtp,
        ):
            result = _create_smtp_connection(smtp_host="mail.example.com", smtp_port=587, timeout=30.0)

        mock_smtp_ssl.assert_not_called()
        assert result is mock_smtp.return_value
        mock_smtp.assert_called_once_with(host="mail.example.com", port=587, timeout=30.0)


class TestSendEmailStartTls:
    @pytest.mark.asyncio
    async def test_starttls_uses_verified_context(self, monkeypatch):
        import ssl

        from litellm.proxy.utils import send_email

        monkeypatch.setenv("SMTP_HOST", "mail.example.com")
        monkeypatch.setenv("SMTP_PORT", "587")
        monkeypatch.setenv("SMTP_SENDER_EMAIL", "sender@example.com")
        monkeypatch.delenv("SMTP_TLS", raising=False)
        monkeypatch.delenv("SMTP_USE_SSL", raising=False)

        mock_server = MagicMock(spec=smtplib.SMTP)
        with patch("litellm.proxy.utils._create_smtp_connection") as mock_create_connection:
            mock_create_connection.return_value.__enter__.return_value = mock_server
            await send_email(
                receiver_email="receiver@example.com",
                subject="test",
                html="<p>test</p>",
            )

        _, kwargs = mock_server.starttls.call_args
        context = kwargs["context"]
        assert isinstance(context, ssl.SSLContext)
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname is True


class _RecordingMCPGuardrail(CustomGuardrail):
    """Unified guardrail that masks every text it is handed."""

    def __init__(self, event_hook, masked_text="<MASKED>", raises=None):
        super().__init__(guardrail_name="mcp-output-guardrail", event_hook=event_hook, default_on=True)
        self.masked_text = masked_text
        self.raises = raises
        self.call_count = 0
        self.last_input_type = None

    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        self.call_count += 1
        self.last_input_type = input_type
        if self.raises is not None:
            raise self.raises
        return {"texts": [self.masked_text for _ in inputs.get("texts", [])]}


class _NativeMCPGuardrail(CustomGuardrail):
    """Guardrail that only implements the MCP logging hook (cisco-style)."""

    def __init__(self):
        super().__init__(
            guardrail_name="native-mcp-guardrail",
            event_hook=GuardrailEventHooks.post_mcp_call,
            default_on=True,
        )
        self.considered_count = 0

    def should_run_guardrail(self, data, event_type):
        self.considered_count += 1
        return super().should_run_guardrail(data=data, event_type=event_type)

    async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
        return None


@pytest.fixture
def restore_callbacks():
    """Restore the process-wide callback state post_mcp_call_hook reads.

    ProxyLogging caches callback capabilities keyed on id()s of litellm.callbacks,
    so a restored-but-different list can collide with a stale entry after GC and
    leak a has_guardrail verdict into unrelated tests in the same worker.
    """
    original = list(litellm.callbacks)
    yield
    litellm.callbacks = original
    ProxyLogging._callback_capabilities_cache.clear()


@pytest.mark.asyncio
async def test_post_mcp_call_hook_masks_tool_result(restore_callbacks):
    """A post_mcp_call guardrail must see the tool result text and mask it in the returned result."""
    from mcp.types import CallToolResult, TextContent

    guardrail = _RecordingMCPGuardrail(event_hook=GuardrailEventHooks.post_mcp_call)
    litellm.callbacks = [guardrail]
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    result = CallToolResult(content=[TextContent(type="text", text="jane@example.com")], isError=False)

    returned = await proxy_logging_obj.post_mcp_call_hook(
        response=result,
        request_data={"mcp_tool_name": "echo"},
        user_api_key_dict=None,
    )

    assert guardrail.call_count == 1
    assert guardrail.last_input_type == "response"
    assert [item.text for item in returned.content] == ["<MASKED>"]


@pytest.mark.asyncio
async def test_post_mcp_call_hook_skips_guardrail_configured_for_other_hooks(restore_callbacks):
    """A guardrail not configured for post_mcp_call must not scan MCP tool results."""
    from mcp.types import CallToolResult, TextContent

    guardrail = _RecordingMCPGuardrail(event_hook=GuardrailEventHooks.post_call)
    litellm.callbacks = [guardrail]
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    result = CallToolResult(content=[TextContent(type="text", text="jane@example.com")], isError=False)

    returned = await proxy_logging_obj.post_mcp_call_hook(
        response=result,
        request_data={"mcp_tool_name": "echo"},
        user_api_key_dict=None,
    )

    assert guardrail.call_count == 0
    assert [item.text for item in returned.content] == ["jane@example.com"]


@pytest.mark.asyncio
async def test_post_mcp_call_hook_skips_guardrail_without_apply_guardrail(restore_callbacks):
    """Guardrails that implement async_post_mcp_tool_call_hook are dispatched by the
    logging object, so this hook must not run them a second time."""
    from mcp.types import CallToolResult, TextContent

    guardrail = _NativeMCPGuardrail()
    litellm.callbacks = [guardrail]
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    result = CallToolResult(content=[TextContent(type="text", text="jane@example.com")], isError=False)

    returned = await proxy_logging_obj.post_mcp_call_hook(
        response=result,
        request_data={"mcp_tool_name": "echo"},
        user_api_key_dict=None,
    )

    assert guardrail.considered_count == 0
    assert [item.text for item in returned.content] == ["jane@example.com"]


@pytest.mark.asyncio
async def test_post_mcp_call_hook_propagates_guardrail_block(restore_callbacks):
    """A guardrail rejecting the tool result must raise out of the hook."""
    from mcp.types import CallToolResult, TextContent

    from litellm.exceptions import BlockedPiiEntityError

    guardrail = _RecordingMCPGuardrail(
        event_hook=GuardrailEventHooks.post_mcp_call,
        raises=BlockedPiiEntityError(entity_type="EMAIL_ADDRESS", guardrail_name="mcp-output-guardrail"),
    )
    litellm.callbacks = [guardrail]
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    result = CallToolResult(content=[TextContent(type="text", text="jane@example.com")], isError=False)

    with pytest.raises(BlockedPiiEntityError):
        await proxy_logging_obj.post_mcp_call_hook(
            response=result,
            request_data={"mcp_tool_name": "echo"},
            user_api_key_dict=None,
        )


@pytest.mark.asyncio
async def test_prisma_health_check_failure_names_itself_at_operator_visible_level(caplog):
    """A failing DB health check has to name the check that failed, at a level
    operators actually run at.

    Reporting it as ``disconnect()`` sends anyone grepping the logs to the wrong
    function and reads as "the check never ran", and reporting it only at debug
    level hides a database fault behind a flag nobody enables in production."""
    import logging
    from functools import partial
    from unittest.mock import AsyncMock

    from litellm.proxy.utils import PrismaClient

    client = MagicMock()
    client.db.query_raw = AsyncMock(side_effect=Exception("connection refused"))
    client.proxy_logging_obj.failure_handler = AsyncMock()
    client._probe_target_wrapper = MagicMock(return_value=client.db)
    client._run_health_probe = partial(PrismaClient._run_health_probe, client)
    client._report_health_check_failure = AsyncMock()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        with pytest.raises(Exception, match="connection refused"):
            await PrismaClient.health_check(client)

    assert "health_check()" in caplog.text
    assert "disconnect()" not in caplog.text
    assert "connection refused" in caplog.text


@pytest.mark.asyncio
async def test_prisma_connect_failure_is_reported_at_operator_visible_level(caplog):
    """The sibling connect failure is labelled correctly but was equally
    invisible. A database the proxy could not connect to at startup must not be
    a debug-only record."""
    import logging
    from unittest.mock import AsyncMock

    from litellm.proxy.utils import PrismaClient

    client = MagicMock()
    client.db.is_connected = MagicMock(return_value=False)
    client.db.connect = AsyncMock(side_effect=Exception("could not reach database"))
    client.proxy_logging_obj.failure_handler = AsyncMock()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        with pytest.raises(Exception, match="could not reach database"):
            await PrismaClient.connect(client)

    assert "connect()" in caplog.text
    assert "could not reach database" in caplog.text


@pytest.mark.asyncio
async def test_prisma_health_check_failure_redacts_database_credentials(caplog):
    """Raising the level must not widen what reaches the logs. The exception
    text can carry a full connection string, so the credential has to be gone
    from the emitted record."""
    import logging
    from functools import partial
    from unittest.mock import AsyncMock

    from litellm.proxy.utils import PrismaClient

    client = MagicMock()
    client.db.query_raw = AsyncMock(
        side_effect=Exception("could not connect to postgresql://admin:hunter2@db.internal:5432/litellm")
    )
    client.proxy_logging_obj.failure_handler = AsyncMock()
    client._probe_target_wrapper = MagicMock(return_value=client.db)
    client._run_health_probe = partial(PrismaClient._run_health_probe, client)
    client._report_health_check_failure = AsyncMock()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        with pytest.raises(Exception, match="could not connect to"):
            await PrismaClient.health_check(client)

    emitted = [record.getMessage() for record in caplog.records if record.name == "LiteLLM Proxy"]

    assert emitted
    assert all("hunter2" not in message for message in emitted)
    assert any("postgresql://REDACTED@db.internal" in message for message in emitted)


@pytest.mark.asyncio
async def test_update_data_key_branch_stamps_settings_updated_at():
    """`updated_at` carries Prisma's @updatedAt and is rewritten by every spend
    flush, so key config edits need their own audit column."""
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock

    from litellm.proxy.utils import PrismaClient

    client = MagicMock()
    client.jsonify_object = MagicMock(side_effect=lambda data: dict(data))
    client.db.litellm_verificationtoken.update = AsyncMock(return_value=None)

    before = datetime.now(timezone.utc)
    await PrismaClient.update_data(client, token="sk-test-key", data={"models": ["gpt-4"]})
    after = datetime.now(timezone.utc)

    sent = client.db.litellm_verificationtoken.update.call_args.kwargs["data"]
    assert sent["models"] == ["gpt-4"]
    assert before <= sent["settings_updated_at"] <= after


@pytest.mark.asyncio
async def test_post_mcp_call_hook_skips_opted_out_guardrail(restore_callbacks):
    """A guardrail that keeps its native lifecycle hooks must not have MCP tool results
    scanned through the unified path, even though it implements apply_guardrail."""
    from mcp.types import CallToolResult, TextContent

    class _OptedOutMCPGuardrail(_RecordingMCPGuardrail):
        # apply_guardrail is redefined rather than inherited because the dispatch check
        # reads the leaf class __dict__, so an inherited override would skip for the
        # wrong reason and leave the flag untested
        use_native_lifecycle_hooks = True

        async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
            return await super().apply_guardrail(inputs, request_data, input_type, **kwargs)

    guardrail = _OptedOutMCPGuardrail(event_hook=GuardrailEventHooks.post_mcp_call)
    litellm.callbacks = [guardrail]
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    result = CallToolResult(content=[TextContent(type="text", text="jane@example.com")], isError=False)

    returned = await proxy_logging_obj.post_mcp_call_hook(
        response=result,
        request_data={"mcp_tool_name": "echo"},
        user_api_key_dict=None,
    )

    assert guardrail.call_count == 0
    assert [item.text for item in returned.content] == ["jane@example.com"]


FAILURE_USAGE_MODEL = "gpt-4o"
ONE_USER_MESSAGE = [{"role": "user", "content": "hi"}]


class _LoggingObj:
    def __init__(self, model_call_details):
        self.model_call_details = model_call_details


@pytest.mark.parametrize(
    "system_input, expected",
    [
        ("be brief", "be brief"),
        ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "ab"),
        (["a", {"text": "b"}], "ab"),
        ([{"type": "image"}], ""),
        (None, ""),
        (17, ""),
    ],
)
def test_a_system_prompt_reads_the_same_whatever_shape_it_arrived_in(system_input, expected):
    from litellm.proxy.utils import _system_prompt_text

    assert _system_prompt_text(system_input) == expected


def test_a_system_prompt_is_counted_on_top_of_the_request():
    from litellm.proxy.utils import _count_request_input_tokens

    without = _count_request_input_tokens(FAILURE_USAGE_MODEL, "hello world", None)
    with_system = _count_request_input_tokens(FAILURE_USAGE_MODEL, "hello world", "be brief")

    assert without > 0
    assert with_system > without


def test_a_request_with_nothing_in_it_counts_zero():
    from litellm.proxy.utils import _count_request_input_tokens

    assert _count_request_input_tokens(FAILURE_USAGE_MODEL, [], None) == 0
    assert _count_request_input_tokens(FAILURE_USAGE_MODEL, None, None) == 0


def test_a_failed_dispatch_is_estimated_as_input_only():
    from litellm.proxy.utils import _count_request_input_tokens, _estimate_dispatched_failure_usage

    usage = _estimate_dispatched_failure_usage(FAILURE_USAGE_MODEL, ONE_USER_MESSAGE, None)

    assert usage is not None
    assert usage.prompt_tokens == _count_request_input_tokens(FAILURE_USAGE_MODEL, ONE_USER_MESSAGE, None)
    assert usage.completion_tokens == 0
    assert usage.total_tokens == usage.prompt_tokens


@pytest.mark.parametrize("request_input", [[], object()])
def test_nothing_is_estimated_when_there_is_nothing_to_count(request_input):
    from litellm.proxy.utils import _estimate_dispatched_failure_usage

    assert _estimate_dispatched_failure_usage(FAILURE_USAGE_MODEL, request_input, None) is None


def test_usage_the_stream_already_recovered_beats_an_estimate():
    from litellm.proxy.utils import _failure_usage_to_lift
    from litellm.types.utils import Usage

    recovered = Usage(prompt_tokens=5, completion_tokens=7, total_tokens=12)

    lifted = _failure_usage_to_lift(
        model_call_details={"combined_usage_object": recovered, "response_cost": 0.25},
        request_body={},
        dispatched=True,
    )

    assert lifted == (recovered, 0.25)


def test_a_timed_out_request_on_an_unmapped_model_is_lifted_unpriced_not_free():
    from litellm.proxy.utils import _failure_usage_to_lift

    lifted = _failure_usage_to_lift(
        model_call_details={
            "call_type": "acompletion",
            "model": "my-unmapped-model",
            "custom_llm_provider": "openai",
            "messages": ONE_USER_MESSAGE,
        },
        request_body={},
        dispatched=True,
        provider_billed=True,
    )

    assert lifted is not None
    usage, response_cost = lifted
    assert usage.prompt_tokens > 0
    assert response_cost is None


def test_a_timed_out_request_on_a_deployment_whose_registered_rate_cannot_be_priced_is_lifted_unpriced(monkeypatch):
    from litellm.proxy.utils import _failure_usage_to_lift

    def reject_the_entry(**_: object) -> tuple[float, float]:
        raise ValueError("the registered entry cannot be priced")

    monkeypatch.setitem(
        litellm.model_cost,
        "dep-with-a-malformed-rate",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 1.0},
    )
    monkeypatch.setattr(  # test-quality-ok: the cost calculator has no injection seam in the failure estimate
        "litellm.proxy.utils.generic_cost_per_token", reject_the_entry
    )

    lifted = _failure_usage_to_lift(
        model_call_details={"call_type": "acompletion", "model": FAILURE_USAGE_MODEL, "messages": ONE_USER_MESSAGE},
        request_body={},
        dispatched=True,
        provider_billed=True,
        deployment_id="dep-with-a-malformed-rate",
    )

    assert lifted is not None
    usage, response_cost = lifted
    assert usage.prompt_tokens > 0
    assert response_cost is None


def test_a_timed_out_request_is_priced_at_the_rate_the_router_registered_for_the_deployment(monkeypatch):
    """Router._create_deployment registers a deployment's own ``input_cost_per_token`` under its
    ``model_info.id``; the failure row prices with that entry through the same
    ``deployment_pricing_model_info`` the success path uses."""
    from litellm.proxy.utils import _failure_usage_to_lift

    monkeypatch.setitem(
        litellm.model_cost,
        "dep-lit145",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 1.0},
    )

    lifted = _failure_usage_to_lift(
        model_call_details={
            "call_type": "acompletion",
            "model": FAILURE_USAGE_MODEL,
            "messages": ONE_USER_MESSAGE,
        },
        request_body={},
        dispatched=True,
        provider_billed=True,
        deployment_id="dep-lit145",
    )

    assert lifted is not None
    usage, response_cost = lifted
    assert usage.prompt_tokens > 0
    assert response_cost == pytest.approx(usage.prompt_tokens * 0.25)


@pytest.mark.parametrize(("prompt_tokens", "expected_rate"), [(1_000, 1e-7), (250_000, 5e-7)])
def test_a_timed_out_request_is_priced_at_the_deployments_long_context_tier(monkeypatch, prompt_tokens, expected_rate):
    """A deployment that declares ``input_cost_per_token_above_200k_tokens`` next to its standard rate
    bills a 250k-token prompt at the tier on the success path; the failure row must not flatten it to
    the standard rate."""
    from litellm.proxy.utils import _estimated_input_cost

    monkeypatch.setitem(
        litellm.model_cost,
        "dep-lit-f9-tiered",
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 1e-7,
            "input_cost_per_token_above_200k_tokens": 5e-7,
            "output_cost_per_token": 4e-7,
        },
    )

    response_cost = _estimated_input_cost(
        model_call_details={"model": FAILURE_USAGE_MODEL, "custom_llm_provider": "openai"},
        prompt_tokens=prompt_tokens,
        deployment_id="dep-lit-f9-tiered",
        base_model=None,
    )

    assert response_cost == pytest.approx(prompt_tokens * expected_rate)


def test_every_earlier_timed_out_attempt_is_billed_at_its_own_deployment_rate(monkeypatch):
    """The router leaves one RetryAttemptRecord per failed attempt in metadata.previous_models, the
    final attempt included; the earlier Timeout ones are billed (each at the deployment that served
    it), a 429 attempt is not, and the final attempt is left to the failure row itself."""
    from litellm.proxy.utils import _billed_earlier_attempts

    monkeypatch.setitem(
        litellm.model_cost,
        "dep-lit145-b",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 1.0},
    )
    usage = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)
    public_rate, _ = litellm.cost_per_token(model=FAILURE_USAGE_MODEL, prompt_tokens=24)

    attempts = _billed_earlier_attempts(
        model_call_details={"model": FAILURE_USAGE_MODEL, "custom_llm_provider": "openai"},
        litellm_params={
            "metadata": {
                "attempted_retries": 3,
                "previous_models": (
                    {
                        "deployment_id": "dep-lit145-a",
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 0,
                    },
                    {"deployment_id": "dep-lit145-b", "exception_type": "RateLimitError", "attempted_retries": 1},
                    {
                        "deployment_id": "dep-lit145-b",
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 2,
                    },
                    {
                        "deployment_id": "dep-lit145-a",
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 3,
                    },
                ),
            }
        },
        estimated_usage=usage,
        base_model=None,
        deployment_id="dep-lit145-a",
    )

    assert [(a.attempted_retries, a.deployment_id) for a in attempts] == [(0, "dep-lit145-a"), (2, "dep-lit145-b")]
    assert attempts[0].response_cost == pytest.approx(public_rate)
    assert attempts[0].response_cost > 0
    assert attempts[1].response_cost == pytest.approx(24 * 0.25)
    assert all(a.usage is usage for a in attempts)


def test_an_earlier_attempt_on_another_model_is_priced_at_that_models_rate_not_the_final_models(monkeypatch):
    """After a fallback hop the final attempt runs on another model group, so the records of the group
    that timed out first name their own deployment model (and its ``base_model`` when the deployment
    name is not in the cost map). Each is billed at that model's input rate, not at the final model's."""
    from litellm.proxy.utils import _billed_earlier_attempts

    for pricing_model, provider, input_rate in (
        ("lit145-final-model", "openai", 0.5),
        ("lit145-first-model", "openai", 0.02),
        ("azure/lit145-first-model", "azure", 0.02),
    ):
        monkeypatch.setitem(
            litellm.model_cost,
            pricing_model,
            {"litellm_provider": provider, "mode": "chat", "input_cost_per_token": input_rate, "output_cost_per_token": 1.0},
        )
    usage = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)

    attempts = _billed_earlier_attempts(
        model_call_details={"model": "openai/lit145-final-model", "custom_llm_provider": "openai"},
        litellm_params={
            "metadata": {
                "attempted_retries": 1,
                "model_info": {"id": "dep-lit145-final"},
                "previous_models": (
                    {
                        "deployment_id": "dep-lit145-first",
                        "model": "openai/lit145-first-model",
                        "base_model": None,
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 0,
                    },
                    {
                        "deployment_id": "dep-lit145-first-azure",
                        "model": "azure/lit145-first-deployment",
                        "base_model": "azure/lit145-first-model",
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 1,
                    },
                    {
                        "deployment_id": "dep-lit145-final",
                        "model": "openai/lit145-final-model",
                        "base_model": None,
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 0,
                    },
                    {
                        "deployment_id": "dep-lit145-final",
                        "model": "openai/lit145-final-model",
                        "base_model": None,
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 1,
                    },
                ),
            }
        },
        estimated_usage=usage,
        base_model=None,
        deployment_id="dep-lit145-final",
    )

    assert [(a.attempted_retries, a.deployment_id, a.response_cost) for a in attempts] == [
        (0, "dep-lit145-first", pytest.approx(24 * 0.02)),
        (1, "dep-lit145-first-azure", pytest.approx(24 * 0.02)),
        (0, "dep-lit145-final", pytest.approx(24 * 0.5)),
    ]


def test_earlier_attempts_are_priced_from_the_prompt_estimate_not_the_final_streams_recovered_usage():
    """A final attempt whose stream broke mid-flight lifts its recovered usage (prompt plus the chunks
    delivered); the earlier timed-out attempts never produced output, so they are priced from the
    input-only estimate and not from that recovered usage."""
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _estimated_prompt_usage, _failure_fields_to_lift

    logging_obj = _dispatched_failure_logging_obj(
        FAILURE_USAGE_MODEL,
        get_litellm_params(
            metadata={
                "attempted_retries": 1,
                "model_info": {"id": "dep-lit145-final"},
                "previous_models": (
                    {
                        "deployment_id": "dep-lit145-final",
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 0,
                    },
                ),
            }
        ),
    )
    recovered = litellm.Usage(prompt_tokens=500, completion_tokens=40, total_tokens=540)
    logging_obj.model_call_details["combined_usage_object"] = recovered
    logging_obj.model_call_details["response_cost"] = 0.01

    lifted = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    estimate = _estimated_prompt_usage(logging_obj.model_call_details, {})
    assert lifted["combined_usage_object"] is recovered
    assert [(a.usage.prompt_tokens, a.usage.completion_tokens) for a in lifted["billed_failed_attempts"]] == [
        (estimate.prompt_tokens, 0)
    ]
    assert estimate.prompt_tokens < recovered.prompt_tokens


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("sent", [{}, {"failed_attempts_usage": 1}], ids=["nothing-sent", "billing-field-sent"])
async def test_an_earlier_read_timeout_keeps_its_row_whatever_billing_field_the_request_sends(
    sent: dict[str, object],
) -> None:
    import respx
    from types import SimpleNamespace

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.utils import _failure_fields_to_lift, _provider_billed_the_failure

    call_id: Final = "timed-out-behind-a-sent-billing-field"
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gemini-group",
                "litellm_params": {
                    "model": "gemini/gemini-2.5-flash",
                    "api_key": "fake",
                    "api_base": "http://sent-usage-field.test/v1",
                    "max_retries": 0,
                },
                "model_info": {"id": "dep-gemini"},
            }
        ],
        num_retries=1,
        retry_after=0,
    )
    logging_obj: Final = Logging(
        model="gemini-group",
        messages=[{"role": "user", "content": "ping"}],
        stream=False,
        call_type="acompletion",
        start_time=real_datetime.datetime.now(),
        litellm_call_id=call_id,
        function_id=call_id,
    )
    with respx.mock(assert_all_called=True) as provider:
        provider.route(host="sent-usage-field.test").mock(
            side_effect=(httpx.ReadTimeout("attempt 0 timed out"), httpx.ReadTimeout("attempt 1 timed out"))
        )
        with pytest.raises(litellm.Timeout) as failure:
            await router.acompletion(
                model="gemini-group",
                messages=[{"role": "user", "content": "ping"}],
                litellm_call_id=call_id,
                litellm_logging_obj=logging_obj,
                **sent,
            )
    request_data: Final = {"litellm_call_id": call_id, "litellm_logging_obj": logging_obj}
    lifted: Final = _failure_fields_to_lift(request_data, provider_billed=_provider_billed_the_failure(failure.value))
    update_database: Final = AsyncMock(return_value=True)
    logger: Final = ProxyDBLogger(spend_writer=lambda: SimpleNamespace(update_database=update_database))

    await logger.async_post_call_failure_hook(
        request_data={**request_data, **lifted, "metadata": {}},
        original_exception=failure.value,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", user_id="u1"),
    )

    assert sorted(call.kwargs["kwargs"]["litellm_call_id"] for call in update_database.await_args_list) == [
        call_id,
        f"{call_id}-attempt-0",
    ]


def test_failure_row_lifts_the_charge_that_belongs_to_its_recovered_usage():
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    logging_obj = _dispatched_failure_logging_obj(
        FAILURE_USAGE_MODEL,
        get_litellm_params(metadata={"attempted_retries": 1, "model_info": {"id": "recovery"}}),
    )
    logging_obj.record_partial_usage_for_failure(
        litellm.Usage(prompt_tokens=40, completion_tokens=1, total_tokens=41).as_estimate(),
        0.000135,
    )
    logging_obj.model_call_details["response_cost"] = 0.000045

    lifted = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    assert (lifted["combined_usage_object"].total_tokens, lifted["response_cost"]) == (41, 0.000135)


def test_a_timed_out_attempt_from_the_group_a_fallback_left_is_still_billed():
    """After a fallback hop the router restarts ``attempted_retries`` at 0 for the new model group, so the final
    attempt (dep-b, retry 1) must be told from the previous group's attempt with the same count (dep-a, retry 1)."""
    from litellm.proxy.utils import _billed_earlier_attempts

    usage = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)

    attempts = _billed_earlier_attempts(
        model_call_details={"model": FAILURE_USAGE_MODEL, "custom_llm_provider": "openai"},
        litellm_params={
            "metadata": {
                "attempted_retries": 1,
                "model_info": {"id": "dep-lit145-b"},
                "previous_models": (
                    {
                        "deployment_id": "dep-lit145-a",
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 0,
                    },
                    {
                        "deployment_id": "dep-lit145-a",
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 1,
                    },
                    {
                        "deployment_id": "dep-lit145-b",
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 0,
                    },
                    {
                        "deployment_id": "dep-lit145-b",
                        "exception_type": "Timeout",
                        "read_timeout": True,
                        "attempted_retries": 1,
                    },
                ),
            }
        },
        estimated_usage=usage,
        base_model=None,
        deployment_id="dep-lit145-b",
    )

    assert [(a.attempted_retries, a.deployment_id) for a in attempts] == [
        (0, "dep-lit145-a"),
        (1, "dep-lit145-a"),
        (0, "dep-lit145-b"),
    ]
    assert all(a.response_cost > 0 for a in attempts)


def _dispatched_failure_logging_obj(model: str, litellm_params: dict) -> object:
    """A Logging object as the failure hook sees it: litellm_params in the real get_litellm_params()
    shape (every key present, ``litellm_metadata`` None on chat completions) and a first-handoff
    instant, so the lift treats the request as dispatched."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj = Logging(
        model=model,
        messages=ONE_USER_MESSAGE,
        stream=False,
        call_type="acompletion",
        start_time=real_datetime.datetime.now(),
        litellm_call_id="call-lit145",
        function_id="fn-lit145",
    )
    logging_obj.update_environment_variables(model=model, user="", optional_params={}, litellm_params=litellm_params)
    logging_obj.model_call_details["first_api_call_start_time"] = real_datetime.datetime.now()
    logging_obj.model_call_details["messages"] = ONE_USER_MESSAGE
    logging_obj.model_call_details["call_type"] = "acompletion"
    return logging_obj


def test_the_deployment_rate_is_found_on_the_logging_objects_real_litellm_params(monkeypatch):
    """``get_litellm_params()`` always carries a ``litellm_metadata`` key (None on chat
    completions) next to the router-stamped ``metadata.model_info.id``; the failure row must
    still price at the deployment's own rate, like ``Logging.get_router_model_id`` on the
    success path."""
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    monkeypatch.setitem(
        litellm.model_cost,
        "dep-lit145-real-shape",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 0.25},
    )
    litellm_params = get_litellm_params(metadata={"model_info": {"id": "dep-lit145-real-shape"}})
    assert "litellm_metadata" in litellm_params and litellm_params["litellm_metadata"] is None
    logging_obj = _dispatched_failure_logging_obj(FAILURE_USAGE_MODEL, litellm_params)

    lifted = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    assert lifted["response_cost"] == pytest.approx(lifted["combined_usage_object"].prompt_tokens * 0.25)


def test_an_azure_deployment_is_priced_at_its_base_model_like_the_success_path():
    """An Azure deployment name is not in the cost map; the success path prices it through
    ``model_info.base_model`` (``get_base_model_from_metadata``) and so must the failure row."""
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    logging_obj = _dispatched_failure_logging_obj(
        "azure/lit145-not-in-cost-map",
        get_litellm_params(metadata={"model_info": {"base_model": "azure/gpt-4.1"}}),
    )
    logging_obj.model_call_details["custom_llm_provider"] = "azure"

    lifted = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    expected_cost, _ = litellm.cost_per_token(
        model="azure/gpt-4.1", prompt_tokens=lifted["combined_usage_object"].prompt_tokens
    )
    assert expected_cost > 0
    assert lifted["response_cost"] == pytest.approx(expected_cost)


def test_a_litellm_params_key_in_the_request_body_cannot_zero_the_timeout_price():
    """``model_call_details`` is flattened with the request's optional_params, so a body key
    named ``litellm_params`` can land there; the deployment rate must come from the logging
    object's own ``litellm_params`` instead."""
    from litellm.proxy.utils import _failure_usage_to_lift

    lifted = _failure_usage_to_lift(
        model_call_details={
            "call_type": "acompletion",
            "model": FAILURE_USAGE_MODEL,
            "messages": ONE_USER_MESSAGE,
            "litellm_params": {"input_cost_per_token": 0},
        },
        request_body={},
        dispatched=True,
        provider_billed=True,
        deployment_id=None,
    )

    assert lifted is not None
    usage, response_cost = lifted
    expected_cost, _ = litellm.cost_per_token(model=FAILURE_USAGE_MODEL, prompt_tokens=usage.prompt_tokens)
    assert response_cost == pytest.approx(expected_cost)
    assert response_cost > 0


def test_a_request_that_timed_out_at_a_provider_bills_its_input_at_the_input_rate():
    from litellm.proxy.utils import _failure_usage_to_lift

    lifted = _failure_usage_to_lift(
        model_call_details={
            "call_type": "acompletion",
            "model": FAILURE_USAGE_MODEL,
            "messages": ONE_USER_MESSAGE,
        },
        request_body={},
        dispatched=True,
        provider_billed=True,
    )

    assert lifted is not None
    usage, response_cost = lifted
    assert usage.prompt_tokens > 0
    assert usage.completion_tokens == 0
    expected_input_cost, _ = litellm.cost_per_token(model=FAILURE_USAGE_MODEL, prompt_tokens=usage.prompt_tokens)
    assert expected_input_cost > 0
    assert response_cost == pytest.approx(expected_input_cost)


@pytest.mark.parametrize(
    "model_call_details, dispatched",
    [
        ({"call_type": "acompletion", "model": FAILURE_USAGE_MODEL, "messages": ONE_USER_MESSAGE}, False),
        (
            {
                "litellm_no_upstream_llm_call": True,
                "call_type": "acompletion",
                "model": FAILURE_USAGE_MODEL,
                "messages": ONE_USER_MESSAGE,
            },
            True,
        ),
        ({"call_type": "afile_content", "model": FAILURE_USAGE_MODEL, "messages": ONE_USER_MESSAGE}, True),
    ],
    ids=["never dispatched", "no upstream call", "call type has no input to price"],
)
def test_a_failure_that_cost_the_provider_nothing_lifts_nothing(model_call_details, dispatched):
    from litellm.proxy.utils import _failure_usage_to_lift

    assert _failure_usage_to_lift(model_call_details=model_call_details, request_body={}, dispatched=dispatched) is None


def test_the_no_upstream_call_key_the_module_uses_is_the_one_asserted_above():
    from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL

    assert LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL == "litellm_no_upstream_llm_call"


def test_the_dispatched_system_prompt_wins_over_the_one_in_the_request_body():
    from litellm.proxy.utils import _failure_usage_to_lift

    def lift(model_call_details, request_body):
        lifted = _failure_usage_to_lift(
            model_call_details=model_call_details, request_body=request_body, dispatched=True
        )
        assert lifted is not None
        return lifted[0].prompt_tokens

    base = {
        "call_type": "aanthropic_messages",
        "model": FAILURE_USAGE_MODEL,
        "messages": ONE_USER_MESSAGE,
    }
    long_system = "answer as briefly as you possibly can, in one short sentence"

    from_body = lift(base, {"system": long_system})
    from_params = lift({**base, "optional_params": {"system": "x"}}, {"system": long_system})
    body_only_short = lift(base, {"system": "x"})

    assert from_body > body_only_short
    assert from_params == body_only_short


def test_a_failure_with_no_logging_object_lifts_nothing():
    from litellm.proxy.utils import _failure_fields_to_lift

    assert dict(_failure_fields_to_lift({})) == {}
    assert dict(_failure_fields_to_lift({"litellm_logging_obj": _LoggingObj({})})) == {}


def test_a_dispatched_failure_lifts_the_fields_the_spend_log_needs():
    from litellm.proxy.utils import _failure_fields_to_lift

    lifted = _failure_fields_to_lift(
        {
            "litellm_logging_obj": _LoggingObj(
                {
                    "start_time": 1699999999.0,
                    "first_api_call_start_time": 1700000000.0,
                    "call_type": "acompletion",
                    "model": FAILURE_USAGE_MODEL,
                    "messages": ONE_USER_MESSAGE,
                    "standard_logging_object": {"id": "log-1"},
                }
            )
        }
    )

    assert set(lifted) == {
        "start_time",
        "first_api_call_start_time",
        "call_type",
        "combined_usage_object",
        "response_cost",
        "standard_logging_object",
    }
    assert lifted["start_time"] == 1699999999.0
    assert lifted["first_api_call_start_time"] == 1700000000.0
    assert lifted["call_type"] == "acompletion"
    assert lifted["response_cost"] == 0.0
    assert lifted["combined_usage_object"].prompt_tokens > 0
    assert lifted["standard_logging_object"] == {"id": "log-1"}


def test_a_dispatched_failure_row_says_its_prompt_was_estimated():
    """The input-only usage a dispatched failure is billed with is LiteLLM's count, and its row says so"""
    import json
    from datetime import datetime, timezone

    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.proxy.utils import _failure_fields_to_lift

    lifted = _failure_fields_to_lift(
        {
            "litellm_logging_obj": _LoggingObj(
                {
                    "first_api_call_start_time": 1700000000.0,
                    "call_type": "acompletion",
                    "model": FAILURE_USAGE_MODEL,
                    "messages": ONE_USER_MESSAGE,
                }
            )
        }
    )
    now = datetime.now(timezone.utc)

    row = get_logging_payload({**lifted, "litellm_params": {"metadata": {}}}, {}, now, now)

    assert row["prompt_tokens"] == lifted["combined_usage_object"].prompt_tokens > 0
    assert json.loads(row["metadata"])["usage_source"] == "estimated"


def test_a_dispatched_failure_row_bills_its_estimate_over_the_payload_logged_before_it():
    """
    The failure handler logs its payload before the proxy lifts the input estimate onto the request, so the row bills
    the lifted estimate, not the payload's zero counts
    """
    import json
    from datetime import datetime, timezone

    from litellm.litellm_core_utils.litellm_logging import Logging, get_standard_logging_object_payload
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.proxy.utils import _failure_fields_to_lift

    now = datetime.now(timezone.utc)
    logging_obj = Logging(
        model=FAILURE_USAGE_MODEL,
        messages=ONE_USER_MESSAGE,
        stream=True,
        call_type="acompletion",
        start_time=now,
        litellm_call_id="9143cafe-0000-4000-8000-000000000002",
        function_id="1234",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "openai"
    logged_before_the_lift = get_standard_logging_object_payload(
        kwargs=logging_obj.model_call_details,
        init_response_obj=None,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="failure",
    )
    lifted = _failure_fields_to_lift(
        {
            "litellm_logging_obj": _LoggingObj(
                {
                    "first_api_call_start_time": 1700000000.0,
                    "call_type": "acompletion",
                    "model": FAILURE_USAGE_MODEL,
                    "messages": ONE_USER_MESSAGE,
                    "standard_logging_object": logged_before_the_lift,
                }
            )
        }
    )

    row = get_logging_payload({**lifted, "litellm_params": {"metadata": {}}}, {}, now, now)

    assert row["prompt_tokens"] == lifted["combined_usage_object"].prompt_tokens > 0
    assert json.loads(row["metadata"])["usage_source"] == "estimated"


@pytest.mark.asyncio
async def test_a_dispatched_failure_is_counted_off_the_event_loop():
    from unittest.mock import AsyncMock, patch

    from tests.large_text import text
    from tests.unit.litellm_core_utils.event_loop_lag import (
        assert_loop_stayed_free,
        timed_with_loop_lags,
        warm_tokenizer,
    )

    warm_tokenizer("claude-fable-5")
    request_data = {
        "litellm_logging_obj": _LoggingObj(
            {
                "first_api_call_start_time": 1700000000.0,
                "call_type": "acompletion",
                "model": "claude-fable-5",
                "messages": [{"role": "user", "content": text * 100}],
            }
        ),
        "metadata": {},
    }
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.alert_types = []
    with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
        _, took, lags = await timed_with_loop_lags(
            lambda: proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=Exception("boom"),
                user_api_key_dict=UserAPIKeyAuth(),
            )
        )

    assert request_data["combined_usage_object"].prompt_tokens > 0
    assert_loop_stayed_free(took, lags)


@pytest.mark.asyncio
async def test_proxy_only_error_expected_4xx_skips_traceback_for_both_handlers(monkeypatch):
    """Regression for LIT-6043: an expected 4xx must not format a traceback for
    either the async or the threaded sync failure handler."""
    import asyncio

    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setattr(litellm, "failure_callback", [])
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    captured = {}
    sync_ran = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def fake_async_failure(self, exception, traceback_exception, *args, **kwargs):
        captured["async_traceback"] = traceback_exception

    def fake_sync_failure(self, exception, traceback_exception, *args, **kwargs):
        captured["sync_traceback"] = traceback_exception
        loop.call_soon_threadsafe(sync_ran.set)

    orig_async_failure = Logging.async_failure_handler
    orig_sync_failure = Logging.failure_handler
    Logging.async_failure_handler = fake_async_failure
    Logging.failure_handler = fake_sync_failure
    try:
        try:
            raise HTTPException(status_code=400, detail="Invalid model name passed in")
        except HTTPException as exc:
            await proxy_logging_obj._handle_logging_proxy_only_error(
                request_data={
                    "model": "does-not-exist",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-9876", request_route="/v1/chat/completions"),
                route="/v1/chat/completions",
                original_exception=exc,
            )
        await asyncio.wait_for(sync_ran.wait(), timeout=5)
    finally:
        Logging.async_failure_handler = orig_async_failure
        Logging.failure_handler = orig_sync_failure

    assert captured["async_traceback"] == ""
    assert captured["sync_traceback"] == ""


@pytest.mark.asyncio
async def test_proxy_only_error_5xx_keeps_traceback_and_runs_sync_callbacks(monkeypatch):
    """Unexpected (5xx) errors keep the full traceback, and a configured
    sync-only failure callback still gets its threaded handler."""
    import asyncio

    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy._types import UserAPIKeyAuth

    def _custom_sync_callback(kwargs, completion_response, start_time, end_time):
        pass

    monkeypatch.setattr(litellm, "failure_callback", [_custom_sync_callback])
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    captured = {}
    sync_ran = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def fake_async_failure(self, exception, traceback_exception, *args, **kwargs):
        captured["async_traceback"] = traceback_exception

    def fake_sync_failure(self, *args, **kwargs):
        loop.call_soon_threadsafe(sync_ran.set)

    orig_async_failure = Logging.async_failure_handler
    orig_sync_failure = Logging.failure_handler
    Logging.async_failure_handler = fake_async_failure
    Logging.failure_handler = fake_sync_failure
    try:
        try:
            raise HTTPException(status_code=500, detail="internal error")
        except HTTPException as exc:
            await proxy_logging_obj._handle_logging_proxy_only_error(
                request_data={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-9876", request_route="/v1/chat/completions"),
                route="/v1/chat/completions",
                original_exception=exc,
            )
        await asyncio.wait_for(sync_ran.wait(), timeout=5)
    finally:
        Logging.async_failure_handler = orig_async_failure
        Logging.failure_handler = orig_sync_failure

    assert "test_proxy_utils" in captured["async_traceback"]


def test_create_model_info_response_resolves_mode_through_deployment_model():
    """`mode` is derived from the same lookup, so an aliased embedding deployment
    currently reports no mode at all; it must report `embedding`."""
    from litellm import Router

    saved_model_cost = dict(litellm.model_cost)
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "my-embeddings",
                    "litellm_params": {"model": "openai/text-embedding-3-small"},
                }
            ]
        )

        response = create_model_info_response(
            model_id="my-embeddings", provider="openai", llm_router=router
        )
    finally:
        litellm.model_cost.clear()
        litellm.model_cost.update(saved_model_cost)

    assert response["mode"] == "embedding"


@pytest.mark.parametrize(
    "model_group_alias",
    [
        {"team-embeddings": "my-embeddings"},
        {"team-embeddings": {"model": "my-embeddings", "hidden": False}},
    ],
)
def test_create_model_info_response_resolves_model_group_alias_to_target(model_group_alias, local_model_cost_map):
    """A `model_group_alias` row must report the metadata of the group it points at,
    not the cost-map generalization or nothing that the alias name resolves to."""
    from litellm import Router

    router = Router(
        model_list=[
            {
                "model_name": "my-embeddings",
                "litellm_params": {"model": "openai/text-embedding-3-small"},
            }
        ],
        model_group_alias=model_group_alias,
    )

    alias_response = create_model_info_response(
        model_id="team-embeddings", provider="openai", llm_router=router
    )
    target_response = create_model_info_response(
        model_id="my-embeddings", provider="openai", llm_router=router
    )

    assert alias_response["id"] == "team-embeddings"
    for field in ("mode", "max_input_tokens", "max_output_tokens"):
        assert alias_response.get(field) == target_response.get(field)
    assert alias_response["mode"] == "embedding"


@pytest.mark.parametrize(
    "key_metadata, team_metadata, expected_to_run",
    [
        ({"guardrails": ["key-scoped-guardrail"]}, None, True),
        ({}, {"guardrails": ["key-scoped-guardrail"]}, True),
        ({"guardrails": ["some-other-guardrail"]}, None, False),
        ({}, None, False),
    ],
)
def test_convert_mcp_to_llm_format_carries_key_and_team_guardrails(key_metadata, team_metadata, expected_to_run):
    from litellm.responses.mcp.request_context import MCPRequestContext

    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
    guardrail = CustomGuardrail(guardrail_name="key-scoped-guardrail", event_hook="pre_mcp_call", default_on=False)
    kwargs = {
        "name": "ask_question",
        "arguments": {"question": "hello"},
        "server_name": "deepwiki",
        "guardrail_context": MCPRequestContext.resolve_guardrail_context({"guardrails": ["parent-rule"]}),
        "user_api_key_auth": UserAPIKeyAuth(metadata=key_metadata, team_metadata=team_metadata),
    }
    request_obj = proxy_logging._create_mcp_request_object_from_kwargs(kwargs)

    with patch(  # test-quality-ok: the key-guardrail premium gate reads this proxy_server module global and has no injection seam
        "litellm.proxy.proxy_server.premium_user", True
    ):
        synthetic = proxy_logging._convert_mcp_to_llm_format(request_obj, kwargs)

    assert guardrail.should_run_guardrail(synthetic, GuardrailEventHooks.pre_mcp_call) is expected_to_run

    assert "parent-rule" in synthetic["metadata"]["guardrails"]


class _TracebackRecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.received_traceback: str | None = None

    async def async_post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException | None:
        self.received_traceback = traceback_str
        return None


@pytest.mark.asyncio
async def test_post_call_failure_hook_redacts_traceback_before_callbacks(monkeypatch):
    """A pass-through upstream failure hands the hook the httpx traceback, whose
    message quotes the upstream URL with the provider key in its query string.
    Every callback, custom loggers included, must receive it redacted."""
    import traceback
    from unittest.mock import AsyncMock, patch

    import httpx

    provider_key = "AIza" + "S" * 35
    upstream_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent?key={provider_key}"
    response = httpx.Response(400, request=httpx.Request("POST", upstream_url))
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError:
        upstream_traceback = traceback.format_exc()
    assert provider_key in upstream_traceback

    recorder = _TracebackRecordingLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.alert_types = []
    with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
        await proxy_logging_obj.post_call_failure_hook(
            request_data={"metadata": {}},
            original_exception=HTTPException(status_code=400, detail="Upstream passthrough request failed with status 400"),
            user_api_key_dict=UserAPIKeyAuth(),
            traceback_str=upstream_traceback,
        )

    assert recorder.received_traceback is not None
    assert provider_key not in recorder.received_traceback
    assert "REDACTED" in recorder.received_traceback


class TestAMessagesStreamRetryBillsTheReplacedAttemptOnItsOwnRow:
    """A /v1/messages stream whose first attempt ends in an overloaded_error frame or a dropped connection before any
    content, and whose retry answers, through the proxy with the logging worker's tasks run in both orders. Spend rows
    store prompts here, so a row keeps the provider's error text, except where a test says prompts are not stored."""

    FRAME_MESSAGE: Final = "the provider is overloaded"
    DROP_MESSAGE: Final = "Not enough data to satisfy transfer length header"
    READ_ERROR: Final = f"Response payload is not completed: <TransferEncodingError: 400, message='{DROP_MESSAGE}.'>"

    @pytest.fixture(autouse=True)
    def _spend_rows_store_prompts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from litellm.proxy import proxy_server

        monkeypatch.setattr(
            proxy_server, "general_settings", {**proxy_server.general_settings, "store_prompts_in_spend_logs": True}
        )

    class _Events(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.successes: list[tuple[object, object, object, object]] = []
            self.failures: list[tuple[object, object, object]] = []

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            payload = kwargs["standard_logging_object"]
            usage = (payload["status"], payload["prompt_tokens"], payload["completion_tokens"])
            self.successes.append((payload["id"], *usage))

        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            payload = kwargs["standard_logging_object"]
            self.failures.append((payload["id"], payload["prompt_tokens"], payload["completion_tokens"]))

    class _SpendRows:
        def __init__(self) -> None:
            self.payloads: list[dict[str, object]] = []

        async def update_database(self, **values) -> bool:
            from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

            payload = get_logging_payload(
                values["kwargs"], values["completion_response"], values["start_time"], values["end_time"]
            )
            self.payloads.append(dict(payload))
            return True

    @staticmethod
    def _deployment(provider: str, deployment_id: str) -> dict[str, object]:
        provider_params: Final = {
            "anthropic": {
                "model": "anthropic/claude-sonnet-4-5",
                "api_base": f"https://{deployment_id}.provider.test",
                "api_key": "fixture-provider-key",
            },
            "bedrock invoke": {
                "model": "bedrock/us.anthropic.claude-sonnet-5-5",
                "aws_access_key_id": "fixture-access-key",
                "aws_secret_access_key": "fixture-secret-key",
                "aws_region_name": "us-east-1",
            },
        }[provider]
        return {
            "model_name": "fixture-group",
            "model_info": {"id": deployment_id},
            "litellm_params": {
                **provider_params,
                "max_retries": 0,
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 5e-06,
            },
        }

    @classmethod
    def _served_by(cls, provider: str) -> str:
        """The provider the deployment's model names, which a row built for one of its attempts names too."""
        litellm_params: Final = cls._deployment(provider, "dep-1")["litellm_params"]
        assert isinstance(litellm_params, dict)
        return str(litellm_params["model"]).split("/", 1)[0]

    @classmethod
    def _stream_events(cls, input_tokens: int, output_tokens: int | None) -> tuple[dict[str, object], ...]:
        message: Final = {
            "id": "msg_replaced" if output_tokens is None else "msg_retried",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 1},
        }
        message_start: Final = {"type": "message_start", "message": message}
        if output_tokens is None:
            return message_start, {"type": "error", "error": {"type": "overloaded_error", "message": cls.FRAME_MESSAGE}}
        return (
            message_start,
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "retried reply"}},
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            },
            {"type": "message_stop"},
        )

    @staticmethod
    def _bedrock_event_frame(event: dict[str, object]) -> bytes:
        """One AWS event stream message of an invoke-with-response-stream body, carrying one Anthropic event."""
        import base64
        import json
        import struct
        from zlib import crc32

        def header(name: str, value: str) -> bytes:
            encoded_name, encoded_value = name.encode(), value.encode()
            name_field = struct.pack("!B", len(encoded_name)) + encoded_name
            return name_field + struct.pack("!BH", 7, len(encoded_value)) + encoded_value

        payload: Final = json.dumps({"bytes": base64.b64encode(json.dumps(event).encode()).decode()}).encode()
        headers: Final = (
            header(":event-type", "chunk")
            + header(":content-type", "application/json")
            + header(":message-type", "event")
        )
        prelude: Final = struct.pack("!II", 16 + len(headers) + len(payload), len(headers))
        message: Final = prelude + struct.pack("!I", crc32(prelude)) + headers + payload
        return message + struct.pack("!I", crc32(message))

    @classmethod
    def _provider_stream(cls, provider: str, events: tuple[dict[str, object], ...]) -> httpx.Response:
        import json

        if provider == "anthropic":
            body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)
        return httpx.Response(
            200,
            headers={"content-type": "application/vnd.amazon.eventstream"},
            content=b"".join(cls._bedrock_event_frame(event) for event in events),
        )

    @classmethod
    def _cut_off_stream(
        cls, provider: str, events: tuple[dict[str, object], ...], before_the_drop: Callable[[], Awaitable[None]]
    ) -> httpx.Response:
        """The provider sends `events`, then the connection closes short of the declared length."""
        sent: Final = cls._provider_stream(provider, events)

        async def body() -> AsyncIterator[bytes]:
            yield sent.content
            await before_the_drop()
            raise httpx.ReadError(cls.READ_ERROR)

        return httpx.Response(200, headers=sent.headers, content=body())

    @staticmethod
    async def _drop_at_once() -> None:
        return None

    async def _run(
        self,
        monkeypatch: pytest.MonkeyPatch,
        provider: str,
        drain_in_reverse: bool,
        first_attempt: httpx.Response | None = None,
        num_retries: int = 1,
    ) -> SimpleNamespace:
        import asyncio

        import respx

        import litellm
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
        from litellm.llms.anthropic.pass_through.messages import streaming_iterator
        from litellm.proxy import proxy_server
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger

        held: list[object] = []

        def hold(async_coroutine) -> None:
            held.append(async_coroutine)

        events = self._Events()
        spend_rows = self._SpendRows()
        monkeypatch.setattr(GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue", hold)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        for name in ("success_callback", "failure_callback", "input_callback", "service_callback"):
            monkeypatch.setattr(litellm, name, [])
        monkeypatch.setattr(litellm, "_async_success_callback", [events])
        monkeypatch.setattr(litellm, "_async_failure_callback", [events])
        monkeypatch.setattr(litellm, "callbacks", [events, ProxyDBLogger()])
        monkeypatch.setattr(proxy_server.proxy_logging_obj, "db_spend_update_writer", spend_rows)
        router = litellm.Router(
            model_list=[self._deployment(provider, "dep-1"), self._deployment(provider, "dep-2")],
            num_retries=num_retries,
            disable_cooldowns=True,
        )
        monkeypatch.setattr(proxy_server, "llm_router", router)
        monkeypatch.setattr(proxy_server, "master_key", "sk-fixture-master")
        answers = iter(
            (
                first_attempt or self._provider_stream(provider, self._stream_events(100, None)),
                self._provider_stream(provider, self._stream_events(300, 3)),
            )
        )
        body: Final = {
            "model": "fixture-group",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }
        with respx.mock(assert_all_called=False) as provider_mock:
            provider_mock.route(method="POST", url__startswith="https://").mock(side_effect=lambda _: next(answers))
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://proxy.test"
            ) as client:
                reply = await client.post(
                    "/v1/messages", json=body, headers={"Authorization": "Bearer sk-fixture-master"}
                )
            await asyncio.gather(*tuple(streaming_iterator._UPSTREAM_PUMP_TASKS))
            while held:
                batch = held[::-1] if drain_in_reverse else held[:]
                held.clear()
                for late in batch:
                    await late
        return SimpleNamespace(reply=reply, events=events, payloads=spend_rows.payloads)

    @staticmethod
    async def _daily_counts(payload: dict[str, object]) -> tuple[object, ...]:
        from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter

        daily = await DBSpendUpdateWriter()._common_add_spend_log_transaction_to_daily_transaction(
            payload=payload, prisma_client=object.__new__(PrismaClient), type="user"
        )
        assert daily is not None
        return (
            daily["api_requests"],
            daily["successful_requests"],
            daily["failed_requests"],
            daily["prompt_tokens"],
            daily["completion_tokens"],
            daily["spend"],
        )

    async def _assert_replaced_attempt_billed_once_on_its_own_row(
        self, run: SimpleNamespace, error_class: str, error_message: str
    ) -> None:
        import json

        assert "retried reply" in run.reply.text
        assert run.events.failures == []
        [(call_id, status, prompt_tokens, completion_tokens)] = run.events.successes
        assert (status, prompt_tokens, completion_tokens) == ("success", 300, 3)
        [first_row, second_row] = run.payloads
        rows = {first_row["request_id"]: first_row, second_row["request_id"]: second_row}
        assert sorted(rows) == [call_id, f"{call_id}-attempt-0"]
        answered, replaced = rows[call_id], rows[f"{call_id}-attempt-0"]
        assert (answered["status"], answered["prompt_tokens"], answered["completion_tokens"]) == ("success", 300, 3)
        assert (replaced["status"], replaced["prompt_tokens"], replaced["completion_tokens"]) == ("failure", 100, 1)
        assert replaced["spend"] == pytest.approx(100 * 1e-06 + 1 * 5e-06)
        replaced_error = json.loads(replaced["metadata"])["error_information"]
        assert replaced_error["error_class"] == error_class
        assert error_message in replaced_error["error_message"]
        assert [await self._daily_counts(answered), await self._daily_counts(replaced)] == [
            (1, 1, 0, 300, 3, answered["spend"]),
            (0, 0, 0, 100, 1, replaced["spend"]),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("drain_in_reverse", [False, True])
    @pytest.mark.parametrize("provider", ["anthropic", "bedrock invoke"])
    async def test_the_replaced_attempt_is_billed_once_on_its_own_attempt_row_beside_the_retrys_success(
        self, monkeypatch: pytest.MonkeyPatch, provider: str, drain_in_reverse: bool
    ) -> None:
        import json

        run = await self._run(monkeypatch, provider, drain_in_reverse)

        await self._assert_replaced_attempt_billed_once_on_its_own_row(run, "overloaded_error", self.FRAME_MESSAGE)
        replaced: Final = next(row for row in run.payloads if str(row["request_id"]).endswith("-attempt-0"))
        assert json.loads(replaced["metadata"])["error_information"]["llm_provider"] == self._served_by(provider)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("drain_in_reverse", [False, True])
    @pytest.mark.parametrize("provider", ["anthropic", "bedrock invoke"])
    async def test_an_attempt_whose_connection_drops_after_message_start_is_billed_once_on_its_own_attempt_row(
        self, monkeypatch: pytest.MonkeyPatch, provider: str, drain_in_reverse: bool
    ) -> None:
        message_start_only: Final = self._stream_events(100, None)[:1]
        dropped: Final = self._cut_off_stream(provider, message_start_only, self._drop_at_once)

        run = await self._run(monkeypatch, provider, drain_in_reverse, dropped)

        await self._assert_replaced_attempt_billed_once_on_its_own_row(run, "ReadError", self.DROP_MESSAGE)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("drain_in_reverse", [False, True])
    @pytest.mark.parametrize("router_closes_first", [False, True])
    async def test_a_connection_drop_after_the_error_frame_keeps_the_frames_error_on_the_replaced_attempt_row(
        self, monkeypatch: pytest.MonkeyPatch, router_closes_first: bool, drain_in_reverse: bool
    ) -> None:
        import asyncio

        from litellm import router as router_module

        may_drop: Final = asyncio.Event()
        dropped: Final = asyncio.Event()
        close: Final = router_module._close_replaced_stream_attempt

        async def drop_when_allowed() -> None:
            await may_drop.wait()
            dropped.set()

        async def close_in_order(attempt: object, kwargs: Mapping[str, object], failure: Exception) -> None:
            if router_closes_first:
                await close(attempt, kwargs, failure)
                may_drop.set()
                return
            may_drop.set()
            await dropped.wait()
            for _ in range(50):
                await asyncio.sleep(0)
            await close(attempt, kwargs, failure)

        monkeypatch.setattr(router_module, "_close_replaced_stream_attempt", close_in_order)
        frame_then_drop: Final = self._cut_off_stream(
            "bedrock invoke", self._stream_events(100, None), drop_when_allowed
        )

        run = await self._run(monkeypatch, "bedrock invoke", drain_in_reverse, frame_then_drop)

        assert dropped.is_set()
        await self._assert_replaced_attempt_billed_once_on_its_own_row(run, "overloaded_error", self.FRAME_MESSAGE)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("provider", ["anthropic", "bedrock invoke"])
    async def test_a_connection_drop_no_retry_replaces_logs_the_requests_failure_with_its_usage(
        self, monkeypatch: pytest.MonkeyPatch, provider: str
    ) -> None:
        import json

        message_start_only: Final = self._stream_events(100, None)[:1]
        dropped: Final = self._cut_off_stream(provider, message_start_only, self._drop_at_once)

        run = await self._run(monkeypatch, provider, False, dropped, num_retries=0)

        assert run.events.successes == []
        [(call_id, prompt_tokens, completion_tokens)] = run.events.failures
        assert (prompt_tokens, completion_tokens) == (100, 1)
        [row] = run.payloads
        assert (row["request_id"], row["status"], row["prompt_tokens"], row["completion_tokens"]) == (
            call_id,
            "failure",
            100,
            1,
        )
        assert self.DROP_MESSAGE in json.loads(row["metadata"])["error_information"]["error_message"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("provider", ["anthropic", "bedrock invoke"])
    async def test_an_error_frame_no_retry_replaces_logs_the_requests_failure_under_the_serving_provider(
        self, monkeypatch: pytest.MonkeyPatch, provider: str
    ) -> None:
        import json

        run = await self._run(monkeypatch, provider, False, num_retries=0)

        assert run.events.successes == []
        assert len(run.events.failures) == 1
        [row] = run.payloads
        error_information: Final = json.loads(row["metadata"])["error_information"]
        assert (row["status"], error_information["error_class"]) == ("failure", "overloaded_error")
        assert error_information["llm_provider"] == self._served_by(provider)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("provider", ["anthropic", "bedrock invoke"])
    async def test_the_replaced_attempts_row_withholds_the_providers_error_text_when_prompts_are_not_stored(
        self, monkeypatch: pytest.MonkeyPatch, provider: str
    ) -> None:
        import json

        from litellm.constants import REDACTED_BY_LITELLM
        from litellm.proxy import proxy_server

        monkeypatch.setattr(
            proxy_server, "general_settings", {**proxy_server.general_settings, "store_prompts_in_spend_logs": False}
        )

        run = await self._run(monkeypatch, provider, False)

        await self._assert_replaced_attempt_billed_once_on_its_own_row(run, "overloaded_error", REDACTED_BY_LITELLM)
        replaced: Final = next(row for row in run.payloads if str(row["request_id"]).endswith("-attempt-0"))
        replaced_error: Final = json.loads(replaced["metadata"])["error_information"]
        assert (replaced_error["error_message"], replaced_error["llm_provider"]) == (
            REDACTED_BY_LITELLM,
            self._served_by(provider),
        )
        assert all(self.FRAME_MESSAGE not in json.dumps(row, default=str) for row in run.payloads)


class TestPrismaClientTokenAuthBehindThePool:
    """Behind the in-container pool the supervisor renews the writer's database
    token and hands the workers a loopback URL with a static password, so the
    writer wrapper must not run its own refresh loop. The reader is not pooled
    and keeps refreshing its own token."""

    UPSTREAM: Final = "postgresql://litellm:TOKEN@db.internal:5432/litellm"
    READER: Final = "postgresql://litellm:TOKEN@reader.internal:5432/litellm"

    def _client(self, monkeypatch: pytest.MonkeyPatch, pooled: bool) -> PrismaClient:
        from litellm.proxy.db.pgbouncer import PGBOUNCER_POOLED_ENV_VAR

        monkeypatch.delenv("AZURE_POSTGRESQL_AUTH", raising=False)
        monkeypatch.setenv("IAM_TOKEN_DB_AUTH", "true")
        monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
        monkeypatch.setenv("DATABASE_URL", self.UPSTREAM)
        monkeypatch.setenv("DATABASE_URL_READ_REPLICA", self.READER)
        if pooled:
            monkeypatch.setenv(PGBOUNCER_POOLED_ENV_VAR, "true")
        else:
            monkeypatch.delenv(PGBOUNCER_POOLED_ENV_VAR, raising=False)
        rds: Final = MagicMock()
        rds.generate_db_auth_token.return_value = "TOKEN"
        with patch("boto3.client", return_value=rds):
            return PrismaClient(database_url=self.UPSTREAM, proxy_logging_obj=MagicMock(spec=ProxyLogging))

    def test_a_pooled_writer_leaves_token_refresh_to_the_pooler_while_the_reader_keeps_its_own(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

        client = self._client(monkeypatch, pooled=True)
        assert isinstance(client.db, RoutingPrismaWrapper)
        assert client.db.writer.iam_token_db_auth is False
        assert client.db.reader.iam_token_db_auth is True
        assert client.token_auth is not None

    def test_an_unpooled_writer_still_refreshes_its_own_token(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

        client = self._client(monkeypatch, pooled=False)
        assert isinstance(client.db, RoutingPrismaWrapper)
        assert client.db.writer.iam_token_db_auth is True
        assert client.db.reader.iam_token_db_auth is True


@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
def test_mcp_conversion_preserves_request_policy_and_isolates_guardrail_data(bucket):
    from copy import deepcopy
    from litellm.responses.mcp.request_context import MCPRequestContext

    parent = {
        "model": "parent-model",
        bucket: {
            "guardrails": ["policy-rule"], "guardrail_config": {"language": "en"},
            "applied_policies": ["parent-policy"], "policy_sources": {"parent-policy": "model"},
            "_guardrail_pipelines": [], "_pipeline_managed_guardrails": ["pipeline-rule"], "tags": ["review"],
        },
        "guardrails": [{"request-rule": {"extra_body": {"threshold": 0.9}}}],
        "guardrail_config": {"entities": ["EMAIL_ADDRESS"]},
    }
    original = deepcopy(parent)
    context = MCPRequestContext.resolve(kwargs=parent, tools=None)
    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
    kwargs = {"name": "execute", "arguments": {"text": "hello"}, "guardrail_context": context.guardrail_context}
    request_obj = proxy_logging._create_mcp_request_object_from_kwargs(kwargs)
    first = proxy_logging._convert_mcp_to_llm_format(request_obj, kwargs)
    assert first["model"] == "parent-model"
    assert first["metadata"]["guardrails"] == ["policy-rule", {"request-rule": {"extra_body": {"threshold": 0.9}}}]
    assert first["metadata"]["guardrail_config"] == {"language": "en", "entities": ["EMAIL_ADDRESS"]}
    assert first["metadata"]["applied_policies"] == ["parent-policy"]
    assert first["metadata"]["policy_sources"] == {"parent-policy": "model"}
    assert first["metadata"]["_pipeline_managed_guardrails"] == ["pipeline-rule"]
    first["metadata"]["guardrails"].clear()
    first["metadata"]["guardrail_config"]["entities"].clear()
    assert parent == original
    second = proxy_logging._convert_mcp_to_llm_format(request_obj, kwargs)
    assert second["metadata"]["guardrails"] == ["policy-rule", {"request-rule": {"extra_body": {"threshold": 0.9}}}]
    assert second["metadata"]["guardrail_config"]["entities"] == ["EMAIL_ADDRESS"]


@pytest.mark.parametrize("opt_out", [False, True])
def test_mcp_conversion_honors_only_authenticated_global_guardrail_opt_outs(opt_out):
    from litellm.responses.mcp.request_context import MCPRequestContext

    auth = UserAPIKeyAuth(metadata={"opted_out_global_guardrails": ["global-rule"] if opt_out else []})
    context = MCPRequestContext.resolve(kwargs={"metadata": {
        "user_api_key_auth": auth, "disable_global_guardrails": True,
        "user_api_key_metadata": {"disable_global_guardrails": True},
    }}, tools=None)
    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
    kwargs = {"name": "execute", "arguments": {}, "user_api_key_auth": auth, "guardrail_context": context.guardrail_context}
    synthetic = proxy_logging._convert_mcp_to_llm_format(proxy_logging._create_mcp_request_object_from_kwargs(kwargs), kwargs)
    guardrail = CustomGuardrail(guardrail_name="global-rule", event_hook="pre_mcp_call", default_on=True)
    assert guardrail.should_run_guardrail(synthetic, GuardrailEventHooks.pre_mcp_call) is (not opt_out)
    synthetic["metadata"]["user_api_key_metadata"]["opted_out_global_guardrails"].append("unrelated")
    assert auth.metadata == {"opted_out_global_guardrails": ["global-rule"] if opt_out else []}


@pytest.mark.parametrize("model, expected", [("parent-model", True), ("unmatched-model", False)])
def test_mcp_auth_policy_uses_original_request_model(monkeypatch, model, expected):
    from litellm.responses.mcp.request_context import MCPRequestContext
    from litellm.proxy.policy_engine import policy_registry
    from litellm.types.proxy.policy_engine import Policy, PolicyCondition, PolicyGuardrails

    registry = policy_registry.PolicyRegistry()
    registry._policies = {"model-policy": Policy(
        condition=PolicyCondition(model="parent-model"), guardrails=PolicyGuardrails(add=["model-rule"])
    )}
    registry._initialized = True
    monkeypatch.setattr(policy_registry, "_policy_registry", registry)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
    kwargs = {
        "name": "execute", "arguments": {},
        "user_api_key_auth": UserAPIKeyAuth(metadata={"policies": ["model-policy"]}),
        "guardrail_context": MCPRequestContext.resolve_guardrail_context({"model": model, "guardrails": ["request-rule"]}),
    }
    synthetic = proxy_logging._convert_mcp_to_llm_format(proxy_logging._create_mcp_request_object_from_kwargs(kwargs), kwargs)
    assert ("model-rule" in synthetic["metadata"]["guardrails"]) is expected
    assert "request-rule" in synthetic["metadata"]["guardrails"]


def test_handle_exception_on_proxy_logs_bug_report_only_for_unmapped_500(caplog):
    with caplog.at_level("ERROR", logger="LiteLLM Proxy"):
        provider_result = handle_exception_on_proxy(
            InternalServerError(message="upstream 500", llm_provider="openai", model="gpt-4")
        )
        assert ISSUE_URL_BASE not in caplog.text
        internal_result = handle_exception_on_proxy(KeyError("missing"))

    assert provider_result.code == internal_result.code == "500"
    assert ISSUE_URL_BASE in caplog.text
    assert ISSUE_URL_BASE not in internal_result.message


_PROVIDER: Final = "https://provider.test/v1"


def _provider_error(status: int, message: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"type": "invalid_request_error", "message": message}})


def _provider_reply() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-fixture",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4.1",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "reply"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
        },
    )


def _deployment(group: str, deployment_id: str, api_base: str = _PROVIDER) -> dict[str, object]:
    return {
        "model_name": group,
        "model_info": {"id": deployment_id},
        "litellm_params": {
            "model": "openai/gpt-4.1",
            "api_base": api_base,
            "api_key": "fixture-provider-key",
            "max_retries": 0,
            "input_cost_per_token": 1e-06,
            "output_cost_per_token": 2e-06,
        },
    }


def _responses_stream(status: str, **fields: object) -> httpx.Response:
    import json

    response = {"id": "resp_fixture", "object": "response", "created_at": 1, "model": "gpt-4.1", "output": []}
    events = (
        {"type": "response.created", "sequence_number": 0, "response": {**response, "status": "in_progress"}},
        {"type": f"response.{status}", "sequence_number": 1, "response": {**response, "status": status, **fields}},
    )
    return httpx.Response(
        200,
        content="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        headers={"Content-Type": "text/event-stream"},
    )


def _deployments_on_their_own_hosts(count: int) -> list[dict[str, object]]:
    return [
        _deployment("fixture-group", f"dep-{n}", f"https://host{n}.provider.test/v1") for n in range(1, count + 1)
    ]


def _responses_events(*events: dict[str, object]) -> httpx.Response:
    import json

    return httpx.Response(
        200,
        content="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        headers={"Content-Type": "text/event-stream"},
    )


_RESPONSE: Final = {"id": "resp_fixture", "object": "response", "created_at": 1, "model": "gpt-4.1", "output": []}
_RESPONSE_CREATED: Final = {
    "type": "response.created",
    "sequence_number": 0,
    "response": {**_RESPONSE, "status": "in_progress"},
}
_FLAGGED: Final = "Invalid prompt: your prompt was flagged as potentially violating our usage policy"


def _responses_error_event_stream(code: str, message: str) -> httpx.Response:
    error: Final = {"type": "invalid_request_error", "code": code, "message": message, "param": None}
    return _responses_events(_RESPONSE_CREATED, {"type": "error", "sequence_number": 1, "error": error})


def _anthropic_deployment(deployment_id: str) -> dict[str, object]:
    return {
        "model_name": "fixture-group",
        "model_info": {"id": deployment_id},
        "litellm_params": {
            "model": "anthropic/claude-sonnet-4-5",
            "api_base": f"https://{deployment_id}.provider.test",
            "api_key": "fixture-provider-key",
            "max_retries": 0,
            "input_cost_per_token": 1e-06,
            "output_cost_per_token": 5e-06,
        },
    }


def _anthropic_sse(*events: dict[str, object]) -> bytes:
    import json

    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def _anthropic_message_start(input_tokens: int) -> dict[str, object]:
    message: Final = {
        "id": "msg_fixture",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": 1},
    }
    return {"type": "message_start", "message": message}


class _StreamDroppedAfter(httpx.AsyncByteStream):
    def __init__(self, sent: bytes) -> None:
        self._sent: Final = sent

    async def __aiter__(self):
        yield self._sent
        raise httpx.ReadError("provider dropped the stream")


def _dropped_anthropic_stream(input_tokens: int) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_StreamDroppedAfter(_anthropic_sse(_anthropic_message_start(input_tokens))),
    )


def _complete_anthropic_stream(input_tokens: int, output_tokens: int) -> httpx.Response:
    text_delta: Final = {"type": "text_delta", "text": "retried reply"}
    message_delta: Final = {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    }
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_anthropic_sse(
            _anthropic_message_start(input_tokens),
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": text_delta},
            {"type": "content_block_stop", "index": 0},
            message_delta,
            {"type": "message_stop"},
        ),
    )


def _anthropic_stream_ending_in_error(input_tokens: int, error_type: str, text: str | None) -> httpx.Response:
    content: Final = (
        ()
        if text is None
        else (
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        )
    )
    error: Final = {"type": "error", "error": {"type": error_type, "message": "the provider ended the stream"}}
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_anthropic_sse(_anthropic_message_start(input_tokens), *content, error),
    )


_PROVIDER_ENDED_THE_STREAM: Final = "the provider ended the stream"
_OVERLOADED_FRAME: Final = {"type": "error", "error": {"type": "overloaded_error", "message": _PROVIDER_ENDED_THE_STREAM}}


def _anthropic_text_events(text: str) -> tuple[dict[str, object], ...]:
    return (
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
    )


def _text_relayed_before_the_error_frame(reply_text: str) -> str:
    import json

    events: Final = tuple(
        json.loads(line.removeprefix("data:")) for line in reply_text.splitlines() if line.startswith("data:")
    )
    error_at: Final = next(index for index, event in enumerate(events) if event["type"] == "error")
    deltas: Final = tuple(event.get("delta") or {} for event in events[:error_at])
    return "".join(delta["text"] for delta in deltas if delta.get("type") == "text_delta")


def _relayed_output_tokens(relayed: str) -> int:
    from litellm import token_counter

    return token_counter(model="claude-sonnet-4-5", text=relayed, count_response_tokens=True)


def _bedrock_invoke_event_frame(event: dict[str, object]) -> bytes:
    """One AWS event stream message of an invoke-with-response-stream body, carrying one Anthropic event."""
    import base64
    import json
    import struct
    from zlib import crc32

    def header(name: str, value: str) -> bytes:
        string_value_type: Final = 7
        encoded_name, encoded_value = name.encode(), value.encode()
        return (
            struct.pack("!B", len(encoded_name))
            + encoded_name
            + struct.pack("!BH", string_value_type, len(encoded_value))
            + encoded_value
        )

    payload: Final = json.dumps({"bytes": base64.b64encode(json.dumps(event).encode()).decode()}).encode()
    headers: Final = (
        header(":event-type", "chunk") + header(":content-type", "application/json") + header(":message-type", "event")
    )
    prelude: Final = struct.pack("!II", 16 + len(headers) + len(payload), len(headers))
    message: Final = prelude + struct.pack("!I", crc32(prelude)) + headers + payload
    return message + struct.pack("!I", crc32(message))


def _bedrock_invoke_stream(*events: dict[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "application/vnd.amazon.eventstream"},
        content=b"".join(_bedrock_invoke_event_frame(event) for event in events),
    )


def _bedrock_deployment(deployment_id: str) -> dict[str, object]:
    return {
        "model_name": "fixture-group",
        "model_info": {"id": deployment_id},
        "litellm_params": {
            "model": "bedrock/us.anthropic.claude-sonnet-5-5",
            "aws_access_key_id": "fixture-access-key",
            "aws_secret_access_key": "fixture-secret-key",
            "aws_region_name": "us-east-1",
            "max_retries": 0,
            "input_cost_per_token": 1e-06,
            "output_cost_per_token": 5e-06,
        },
    }


def _responses_text_then_failed_stream(text: str, message: str) -> httpx.Response:
    item: Final = {"id": "msg_fixture", "type": "message", "role": "assistant", "status": "in_progress", "content": []}
    position: Final = {"item_id": "msg_fixture", "output_index": 0, "content_index": 0}
    failed: Final = {**_RESPONSE, "status": "failed", "error": {"code": "server_error", "message": message}}
    return _responses_events(
        _RESPONSE_CREATED,
        {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": item},
        {
            "type": "response.content_part.added",
            "sequence_number": 2,
            **position,
            "part": {"type": "output_text", "text": "", "annotations": []},
        },
        {"type": "response.output_text.delta", "sequence_number": 3, **position, "delta": text},
        {"type": "response.failed", "sequence_number": 4, "response": failed},
    )


def _sse_data(*events: dict[str, object]) -> bytes:
    import json

    return "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()


def _chat_chunk(delta: dict[str, object], finish_reason: str | None = None) -> dict[str, object]:
    return {
        "id": "chatcmpl-fixture",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4.1",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _dropped_chat_stream(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_StreamDroppedAfter(_sse_data(_chat_chunk({"role": "assistant", "content": content}))),
    )


def _stream_dropped_before_content(path: str) -> httpx.Response:
    if path == "/v1/responses":
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_StreamDroppedAfter(_sse_data(_RESPONSE_CREATED))
        )
    return _dropped_chat_stream("")


def _completed_stream(path: str, text: str) -> httpx.Response:
    if path == "/v1/responses":
        item: Final = {
            "id": "msg_fixture",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
        usage: Final = {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15}
        return _responses_stream("completed", output=[item], usage=usage)
    chat_usage: Final = {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
    usage_chunk: Final = {**_chat_chunk({}), "choices": [], "usage": chat_usage}
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_sse_data(_chat_chunk({"role": "assistant", "content": text}), _chat_chunk({}, "stop"), usage_chunk)
        + b"data: [DONE]\n\n",
    )


class TestOneFailureEventPerProxyRequest:
    class _Capture(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.failures: list[tuple[object, object, object, object]] = []
            self.failure_costs: list[object] = []
            self.successes = 0

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            self.successes += 1

        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            payload = kwargs["standard_logging_object"]
            error = payload["error_information"]
            self.failures.append(
                (error["error_class"], error["error_message"], payload["total_tokens"], payload["response_cost"])
            )
            self.failure_costs.append(kwargs.get("response_cost", "response_cost missing"))

    async def _run(
        self,
        monkeypatch,
        provider_answers,
        deployments,
        path="/v1/chat/completions",
        extra_callbacks: tuple[object, ...] = (),
        stream: bool = False,
        **router_settings,
    ):
        import json
        from types import SimpleNamespace

        import respx

        import litellm
        from litellm.proxy import proxy_server
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

        rows: list[tuple[object, object, object, object]] = []

        async def write_row(**values):
            row = get_logging_payload(
                values["kwargs"], values["completion_response"], values["start_time"], values["end_time"]
            )
            metadata = row["metadata"]
            error = (json.loads(metadata) if isinstance(metadata, str) else metadata)["error_information"]
            rows.append((error["error_class"], error["error_message"], row["total_tokens"], values["response_cost"]))

        capture = self._Capture()
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        for name in ("success_callback", "failure_callback", "input_callback", "service_callback"):
            monkeypatch.setattr(litellm, name, [])
        monkeypatch.setattr(litellm, "_async_success_callback", [capture])
        monkeypatch.setattr(litellm, "_async_failure_callback", [capture])
        monkeypatch.setattr(
            litellm,
            "callbacks",
            [capture, ProxyDBLogger(spend_writer=lambda: SimpleNamespace(update_database=write_row)), *extra_callbacks],
        )
        router = litellm.Router(model_list=deployments, **router_settings)
        monkeypatch.setattr(proxy_server, "llm_router", router)
        monkeypatch.setattr(proxy_server, "master_key", "sk-fixture-master")
        monkeypatch.setattr(
            proxy_server, "general_settings", {**proxy_server.general_settings, "store_prompts_in_spend_logs": True}
        )
        model = deployments[0]["model_name"]
        body = {
            "/v1/chat/completions": {
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                **({"stream": True} if stream else {}),
            },
            "/v1/responses": {"model": model, "input": "hi", "stream": True},
            "/v1/messages": {
                "model": model,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        }[path]
        answers = iter(provider_answers if isinstance(provider_answers, list) else [provider_answers])
        hosts: list[str] = []

        def answer(request: httpx.Request) -> httpx.Response:
            hosts.append(request.url.host)
            reply = next(answers)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with respx.mock(assert_all_called=False) as provider:
            provider.route(method="POST", url__startswith="https://").mock(side_effect=answer)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://proxy.test"
            ) as client:
                reply = await client.post(path, json=body, headers={"Authorization": "Bearer sk-fixture-master"})
            from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

            await GLOBAL_LOGGING_WORKER.flush()
        return SimpleNamespace(reply=reply, events=capture, rows=rows, router=router, hosts=hosts)

    @pytest.mark.asyncio
    async def test_a_retried_request_logs_one_failure_with_the_error_its_row_records(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            [_provider_error(500, "first error"), _provider_error(400, "final error")],
            [_deployment("fixture-group", "dep-1"), _deployment("fixture-group", "dep-2")],
            num_retries=1,
            disable_cooldowns=True,
        )

        assert "final error" in run.reply.json()["error"]["message"]
        assert [row[0] for row in run.rows] == ["BadRequestError"]
        assert run.events.failures == run.rows

    @pytest.mark.asyncio
    async def test_a_fallback_failure_event_carries_the_fallback_text_its_row_records(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            [_provider_error(500, "first error"), _provider_error(400, "final error")],
            [_deployment("fixture-a", "dep-a"), _deployment("fixture-b", "dep-b")],
            fallbacks=[{"fixture-a": ["fixture-b"]}],
            num_retries=0,
            disable_cooldowns=True,
        )

        (row,) = run.rows
        assert "final error" in row[1]
        assert run.events.failures == [row]

    @pytest.mark.asyncio
    async def test_a_request_that_succeeds_on_retry_logs_no_failure(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            [_provider_error(500, "first error"), _provider_reply()],
            [_deployment("fixture-group", "dep-1"), _deployment("fixture-group", "dep-2")],
            num_retries=1,
            disable_cooldowns=True,
        )

        assert run.reply.status_code == 200
        assert (run.events.failures, run.events.successes) == ([], 1)

    @pytest.mark.asyncio
    async def test_a_billed_timeout_logs_the_usage_and_cost_its_row_bills(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            httpx.ReadTimeout("provider read timed out"),
            [_deployment("fixture-group", "dep-1")],
            num_retries=0,
            disable_cooldowns=True,
        )

        (row,) = run.rows
        assert row[3] > 0
        assert run.events.failures == [row]

    @pytest.mark.asyncio
    async def test_a_billed_timeout_on_a_model_without_a_price_logs_its_usage_at_an_unknown_cost(self, monkeypatch):
        priced = _deployment("fixture-group", "dep-1")
        unpriced_params = {
            key: value for key, value in priced["litellm_params"].items() if not key.endswith("_cost_per_token")
        }
        run = await self._run(
            monkeypatch,
            httpx.ReadTimeout("provider read timed out"),
            [{**priced, "litellm_params": {**unpriced_params, "model": "openai/model-without-a-price"}}],
            num_retries=0,
            disable_cooldowns=True,
        )

        (row,) = run.rows
        assert row[3] is None
        assert [failure[2] for failure in run.events.failures] == [row[2]]
        assert row[2] > 0
        assert run.events.failure_costs == [None]

    @pytest.mark.asyncio
    async def test_a_failed_attempt_still_cools_down_its_deployment(self, monkeypatch):
        from litellm.router_utils.cooldown_handlers import async_get_cooldown_deployments

        run = await self._run(
            monkeypatch,
            [_provider_error(500, "first error"), _provider_reply()],
            [
                _deployment("fixture-group", "dep-1", "https://one.provider.test/v1"),
                _deployment("fixture-group", "dep-2", "https://two.provider.test/v1"),
            ],
            num_retries=1,
            allowed_fails=0,
        )

        failed_id = "dep-1" if run.hosts[0] == "one.provider.test" else "dep-2"
        assert run.reply.status_code == 200
        assert await async_get_cooldown_deployments(litellm_router_instance=run.router, parent_otel_span=None) == [
            failed_id
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["/v1/responses", "/v1/messages"])
    async def test_a_stream_that_fails_logs_one_failure_event(self, monkeypatch, path):
        import json

        response = {"id": "resp_fixture", "object": "response", "created_at": 1, "model": "gpt-4.1", "output": []}
        error = {"code": "server_error", "message": "stream failed"}
        events = (
            {"type": "response.created", "sequence_number": 0, "response": {**response, "status": "in_progress"}},
            {
                "type": "response.failed",
                "sequence_number": 1,
                "response": {**response, "status": "failed", "error": error},
            },
        )
        run = await self._run(
            monkeypatch,
            httpx.Response(
                200,
                content="".join(f"data: {json.dumps(event)}\n\n" for event in events),
                headers={"Content-Type": "text/event-stream"},
            ),
            [_deployment("fixture-group", "dep-1")],
            path=path,
            num_retries=0,
        )

        assert "stream failed" in run.reply.text
        assert len(run.events.failures) == 1

    @pytest.mark.asyncio
    async def test_a_stream_a_retry_opens_logs_its_own_failure(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            [
                _provider_error(500, "first error"),
                _responses_stream("failed", error={"code": "server_error", "message": "stream failed"}),
            ],
            [_deployment("fixture-group", "dep-1"), _deployment("fixture-group", "dep-2")],
            path="/v1/responses",
            num_retries=1,
            disable_cooldowns=True,
        )

        (failure,) = run.events.failures
        assert "stream failed" in str(failure[1])

    @pytest.mark.asyncio
    async def test_a_stream_a_retry_opens_that_completes_logs_only_its_success(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            [
                _provider_error(500, "first error"),
                _responses_stream("completed", usage={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}),
            ],
            [_deployment("fixture-group", "dep-1"), _deployment("fixture-group", "dep-2")],
            path="/v1/responses",
            num_retries=1,
            disable_cooldowns=True,
        )

        assert (run.events.failures, run.events.successes) == ([], 1)

    @pytest.mark.asyncio
    async def test_a_messages_stream_retried_after_a_drop_logs_no_failure(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            [_dropped_anthropic_stream(100), _complete_anthropic_stream(100, 3)],
            [_anthropic_deployment("dep-1"), _anthropic_deployment("dep-2")],
            path="/v1/messages",
            num_retries=1,
            disable_cooldowns=True,
        )

        assert "retried reply" in run.reply.text
        assert (run.events.failures, run.events.successes) == ([], 1)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("num_retries", [1, 2])
    async def test_a_messages_stream_retried_after_a_drop_logs_no_failure_when_its_logging_runs_late(
        self, monkeypatch, num_retries
    ):
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        held: list[Coroutine[object, object, object]] = []

        def hold(async_coroutine: Coroutine[object, object, object]) -> None:
            held.append(async_coroutine)

        monkeypatch.setattr(GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue", hold)
        run = await self._run(
            monkeypatch,
            [_dropped_anthropic_stream(100), _complete_anthropic_stream(100, 3)],
            [_anthropic_deployment("dep-1"), _anthropic_deployment("dep-2")],
            path="/v1/messages",
            num_retries=num_retries,
            disable_cooldowns=True,
        )
        for late in held:
            await late

        assert "retried reply" in run.reply.text
        assert (run.events.failures, run.events.successes) == ([], 1)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("drain_in_reverse", [False, True])
    @pytest.mark.parametrize(
        "ending",
        [
            "rejected after a retried drop",
            "overloaded after content",
            "overloaded after content with a post-call guardrail",
        ],
    )
    async def test_a_native_messages_stream_that_forwards_an_error_frame_logs_one_failure_billing_its_usage(
        self, monkeypatch, ending, drain_in_reverse
    ):
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        held: list[Coroutine[object, object, object]] = []

        def hold(async_coroutine: Coroutine[object, object, object]) -> None:
            held.append(async_coroutine)

        monkeypatch.setattr(GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue", hold)
        input_tokens: Final = 200
        dropped_input_tokens: Final = 100
        after_content: Final = [_anthropic_stream_ending_in_error(input_tokens, "overloaded_error", "partial reply")]
        post_call_guardrail: Final = CustomGuardrail(guardrail_name="fixture-post-call", event_hook="post_call")
        provider_answers, extra_callbacks = {
            "rejected after a retried drop": (
                [
                    _dropped_anthropic_stream(dropped_input_tokens),
                    _anthropic_stream_ending_in_error(input_tokens, "invalid_request_error", None),
                ],
                (),
            ),
            "overloaded after content": (after_content, ()),
            "overloaded after content with a post-call guardrail": (after_content, (post_call_guardrail,)),
        }[ending]
        run = await self._run(
            monkeypatch,
            provider_answers,
            [_anthropic_deployment("dep-1"), _anthropic_deployment("dep-2")],
            path="/v1/messages",
            extra_callbacks=extra_callbacks,
            num_retries=1,
            disable_cooldowns=True,
        )
        for late in reversed(held) if drain_in_reverse else held:
            await late

        assert "the provider ended the stream" in run.reply.text
        (failure,) = run.events.failures
        assert "the provider ended the stream" in str(failure[1])
        final_row, *earlier_attempt_rows = run.rows
        frame_type: Final = "invalid_request_error" if ending == "rejected after a retried drop" else "overloaded_error"
        assert (final_row, run.events.successes) == ((frame_type, _PROVIDER_ENDED_THE_STREAM, *failure[2:]), 0)
        relayed: Final = _text_relayed_before_the_error_frame(run.reply.text)
        assert relayed == ("" if ending == "rejected after a retried drop" else "partial reply")
        placeholder_output_tokens: Final = 1
        output_tokens: Final = _relayed_output_tokens(relayed) if relayed else placeholder_output_tokens
        assert failure[2] == input_tokens + output_tokens
        assert failure[3] == pytest.approx(input_tokens * 1e-06 + output_tokens * 5e-06)
        dropped_attempt_tokens: Final = dropped_input_tokens + placeholder_output_tokens
        assert [row[:3] for row in earlier_attempt_rows] == (
            [("ReadError", "provider dropped the stream", dropped_attempt_tokens)]
            if ending == "rejected after a retried drop"
            else []
        )
        assert [row[3] for row in earlier_attempt_rows] == pytest.approx(
            [dropped_input_tokens * 1e-06 + placeholder_output_tokens * 5e-06]
            if ending == "rejected after a retried drop"
            else []
        )

    @pytest.mark.asyncio
    async def test_a_native_messages_stream_that_drops_after_forwarding_an_error_frame_logs_one_failure(
        self, monkeypatch
    ):
        frames: Final = _anthropic_sse(
            _anthropic_message_start(200),
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial reply"}},
            {"type": "error", "error": {"type": "overloaded_error", "message": "the provider ended the stream"}},
        )
        run = await self._run(
            monkeypatch,
            httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_StreamDroppedAfter(frames)),
            [_anthropic_deployment("dep-1"), _anthropic_deployment("dep-2")],
            path="/v1/messages",
            num_retries=1,
            disable_cooldowns=True,
        )

        assert "the provider ended the stream" in run.reply.text
        (failure,) = run.events.failures
        assert (run.rows, run.events.successes) == ([failure], 0)

    class _ReadsOnAfterTheUpstreamDrains(CustomLogger):
        """Holds the client's reads after the first frame until the upstream pump has drained the whole
        provider stream, so the router reads the error frame only after the pump has finished."""

        async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
            import asyncio

            from litellm.llms.anthropic.pass_through.messages.streaming_iterator import _UPSTREAM_PUMP_TASKS

            chunks: Final = aiter(response)
            yield await anext(chunks)
            loop: Final = asyncio.get_running_loop()
            await asyncio.gather(*(task for task in _UPSTREAM_PUMP_TASKS if task.get_loop() is loop))
            async for chunk in chunks:
                yield chunk

    @pytest.mark.asyncio
    @pytest.mark.parametrize("drain_in_reverse", [False, True])
    @pytest.mark.parametrize(
        "ending",
        [
            "overloaded before content",
            "overloaded after content",
            "overloaded after content with a post-call guardrail",
            "overloaded after content read after the upstream drained",
        ],
    )
    async def test_a_bedrock_invoke_messages_stream_that_ends_in_an_error_frame_logs_one_failure_billing_its_usage(
        self, monkeypatch, ending, drain_in_reverse
    ):
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        held: list[Coroutine[object, object, object]] = []

        def hold(async_coroutine: Coroutine[object, object, object]) -> None:
            held.append(async_coroutine)

        monkeypatch.setattr(GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue", hold)
        input_tokens: Final = 200
        after_content: Final = (*_anthropic_text_events("partial reply"), _OVERLOADED_FRAME)
        post_call_guardrail: Final = CustomGuardrail(guardrail_name="fixture-post-call", event_hook="post_call")
        events, extra_callbacks = {
            "overloaded before content": ((_OVERLOADED_FRAME,), ()),
            "overloaded after content": (after_content, ()),
            "overloaded after content with a post-call guardrail": (after_content, (post_call_guardrail,)),
            "overloaded after content read after the upstream drained": (
                after_content,
                (self._ReadsOnAfterTheUpstreamDrains(),),
            ),
        }[ending]
        run = await self._run(
            monkeypatch,
            _bedrock_invoke_stream(_anthropic_message_start(input_tokens), *events),
            [_bedrock_deployment("dep-1")],
            path="/v1/messages",
            extra_callbacks=extra_callbacks,
            num_retries=0,
            disable_cooldowns=True,
        )
        for late in reversed(held) if drain_in_reverse else held:
            await late

        assert _PROVIDER_ENDED_THE_STREAM in run.reply.text
        (failure,) = run.events.failures
        assert _PROVIDER_ENDED_THE_STREAM in str(failure[1])
        assert (run.rows, run.events.successes) == ([("overloaded_error", _PROVIDER_ENDED_THE_STREAM, *failure[2:])], 0)
        relayed: Final = _text_relayed_before_the_error_frame(run.reply.text)
        assert relayed == ("" if ending == "overloaded before content" else "partial reply")
        placeholder_output_tokens: Final = 1
        output_tokens: Final = _relayed_output_tokens(relayed) if relayed else placeholder_output_tokens
        assert failure[2:] == pytest.approx(
            (input_tokens + output_tokens, input_tokens * 1e-06 + output_tokens * 5e-06)
        )

    @pytest.mark.asyncio
    async def test_a_bedrock_invoke_messages_stream_cut_off_after_content_logs_one_failure_billing_its_usage(
        self, monkeypatch
    ):
        from litellm.llms.anthropic.pass_through.messages.utils import INCOMPLETE_STREAM_ERROR_MESSAGE

        input_tokens: Final = 200
        run = await self._run(
            monkeypatch,
            _bedrock_invoke_stream(_anthropic_message_start(input_tokens), *_anthropic_text_events("partial reply")),
            [_bedrock_deployment("dep-1")],
            path="/v1/messages",
            num_retries=0,
            disable_cooldowns=True,
        )

        assert INCOMPLETE_STREAM_ERROR_MESSAGE in run.reply.text
        (failure,) = run.events.failures
        assert (run.rows, run.events.successes) == ([("api_error", INCOMPLETE_STREAM_ERROR_MESSAGE, *failure[2:])], 0)
        _, _, total_tokens, response_cost = failure
        assert isinstance(total_tokens, int) and isinstance(response_cost, float)
        output_tokens: Final = total_tokens - input_tokens
        assert output_tokens >= 1
        assert response_cost == pytest.approx(input_tokens * 1e-06 + output_tokens * 5e-06)

    @pytest.mark.asyncio
    async def test_a_clean_bedrock_invoke_messages_stream_logs_one_success(self, monkeypatch):
        message_delta: Final = {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 3},
        }
        run = await self._run(
            monkeypatch,
            _bedrock_invoke_stream(
                _anthropic_message_start(200),
                *_anthropic_text_events("full reply"),
                {"type": "content_block_stop", "index": 0},
                message_delta,
                {"type": "message_stop"},
            ),
            [_bedrock_deployment("dep-1")],
            path="/v1/messages",
            num_retries=0,
            disable_cooldowns=True,
        )

        assert "full reply" in run.reply.text
        assert (run.events.failures, run.rows, run.events.successes) == ([], [], 1)

    @pytest.mark.asyncio
    async def test_a_messages_stream_that_forwards_an_error_frame_no_retry_takes_logs_one_failure(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            _responses_error_event_stream("invalid_prompt", _FLAGGED),
            [_deployment("fixture-group", "dep-1"), _deployment("fixture-group", "dep-2")],
            path="/v1/messages",
            num_retries=1,
            disable_cooldowns=True,
        )

        assert _FLAGGED in run.reply.text
        (failure,) = run.events.failures
        assert _FLAGGED in str(failure[1])
        assert (run.rows, run.events.successes) == ([failure], 0)

    @pytest.mark.asyncio
    async def test_a_messages_stream_whose_retry_fails_logs_the_retry_error(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            [
                _responses_stream("failed", error={"code": "server_error", "message": "first attempt failed"}),
                _responses_error_event_stream("invalid_prompt", _FLAGGED),
            ],
            [_deployment("fixture-group", "dep-1"), _deployment("fixture-group", "dep-2")],
            path="/v1/messages",
            num_retries=1,
            disable_cooldowns=True,
        )

        assert _FLAGGED in run.reply.text
        (failure,) = run.events.failures
        assert _FLAGGED in str(failure[1])
        final_row, first_attempt_row = run.rows
        assert (final_row, run.events.successes) == (failure, 0)
        assert first_attempt_row[0] == "api_error"
        assert "first attempt failed" in str(first_attempt_row[1])
        assert first_attempt_row[2:] == failure[2:]

    @pytest.mark.asyncio
    async def test_a_messages_stream_that_fails_after_content_logs_one_failure(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            _responses_text_then_failed_stream("partial reply", "failed after content"),
            [_deployment("fixture-group", "dep-1"), _deployment("fixture-group", "dep-2")],
            path="/v1/messages",
            num_retries=1,
            disable_cooldowns=True,
        )

        assert "partial reply" in run.reply.text
        (failure,) = run.events.failures
        assert "failed after content" in str(failure[1])
        assert (run.rows, run.events.successes) == ([failure], 0)

    class _FailureHookCalls(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def async_post_call_failure_hook(
            self, request_data, original_exception, user_api_key_dict, traceback_str=None
        ):
            self.calls += 1

    class _RejectsAtStreamEnd(CustomLogger):
        async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
            async for chunk in response:
                yield chunk
            raise ValueError("post-call check rejected the reply")

    @pytest.mark.asyncio
    async def test_a_messages_stream_that_fails_after_content_and_is_then_rejected_logs_one_failure(self, monkeypatch):
        hook_calls: Final = self._FailureHookCalls()
        run = await self._run(
            monkeypatch,
            _responses_text_then_failed_stream("partial reply", "failed after content"),
            [_deployment("fixture-group", "dep-1"), _deployment("fixture-group", "dep-2")],
            path="/v1/messages",
            extra_callbacks=(hook_calls, self._RejectsAtStreamEnd()),
            num_retries=1,
            disable_cooldowns=True,
        )

        (failure,) = run.events.failures
        assert "failed after content" in str(failure[1])
        assert (run.rows, hook_calls.calls, run.events.successes) == ([failure], 1, 0)

    @staticmethod
    def _failed_attempts_the_router_heard(run) -> int:
        from litellm.router_utils.router_callbacks.track_deployment_metrics import (
            get_deployment_failures_for_current_minute,
        )

        return sum(
            get_deployment_failures_for_current_minute(run.router, deployment["model_info"]["id"])
            for deployment in run.router.model_list
        )

    @pytest.mark.asyncio
    async def test_the_router_hears_each_failed_attempt_of_a_request_that_succeeds(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            [_provider_error(500, "first error"), _provider_error(500, "second error"), _provider_reply()],
            _deployments_on_their_own_hosts(3),
            num_retries=2,
            allowed_fails=10,
        )

        assert run.reply.status_code == 200
        assert (self._failed_attempts_the_router_heard(run), run.events.failures) == (2, [])

    @pytest.mark.asyncio
    async def test_the_router_hears_each_failed_attempt_of_a_request_that_fails(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            [_provider_error(500, "first error"), _provider_error(500, "final error")],
            _deployments_on_their_own_hosts(2),
            num_retries=1,
            allowed_fails=10,
        )

        (row,) = run.rows
        assert (self._failed_attempts_the_router_heard(run), run.events.failures) == (2, [row])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
    async def test_a_stream_that_drops_before_content_and_recovers_on_fallback_logs_only_its_success(
        self, monkeypatch, path
    ):
        run = await self._run(
            monkeypatch,
            [_stream_dropped_before_content(path), _completed_stream(path, "recovered reply")],
            [_deployment("fixture-a", "dep-a"), _deployment("fixture-b", "dep-b")],
            path=path,
            stream=True,
            fallbacks=[{"fixture-a": ["fixture-b"]}],
            num_retries=0,
            allowed_fails=10,
        )

        assert "recovered reply" in run.reply.text
        assert (run.events.failures, run.events.successes) == ([], 1)
        assert self._failed_attempts_the_router_heard(run) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
    @pytest.mark.parametrize(
        ("deployments", "router_settings", "attempts"),
        [
            ([_deployment("fixture-a", "dep-a1"), _deployment("fixture-a", "dep-a2")], {"num_retries": 1}, 1),
            (
                [_deployment("fixture-a", "dep-a"), _deployment("fixture-b", "dep-b")],
                {"num_retries": 0, "fallbacks": [{"fixture-a": ["fixture-b"]}]},
                2,
            ),
        ],
        ids=["no fallback", "a fallback that fails"],
    )
    async def test_a_stream_that_drops_before_content_and_is_not_recovered_logs_one_failure_billing_its_row(
        self, monkeypatch, path, deployments, router_settings, attempts
    ):
        run = await self._run(
            monkeypatch,
            [_stream_dropped_before_content(path), _provider_error(400, "fallback error")],
            deployments,
            path=path,
            stream=True,
            disable_cooldowns=True,
            **router_settings,
        )

        assert len(run.hosts) == attempts
        (failure,) = run.events.failures
        assert (failure in run.rows, run.events.successes) == (True, 0)

    @pytest.mark.asyncio
    async def test_a_chat_stream_that_drops_after_content_logs_one_failure_billing_its_row(self, monkeypatch):
        run = await self._run(
            monkeypatch,
            [_dropped_chat_stream("partial reply"), _completed_stream("/v1/chat/completions", "recovered reply")],
            [_deployment("fixture-a", "dep-a"), _deployment("fixture-b", "dep-b")],
            stream=True,
            fallbacks=[{"fixture-a": ["fixture-b"]}],
            num_retries=0,
            disable_cooldowns=True,
        )

        assert "partial reply" in run.reply.text
        (failure,) = run.events.failures
        assert (run.rows, run.events.successes) == ([failure], 0)
        assert failure[2] > 0
