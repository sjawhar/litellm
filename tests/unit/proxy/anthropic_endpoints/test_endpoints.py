"""
Test for anthropic_endpoints/endpoints.py, focusing on handling dictionary objects in streaming responses
"""

import json
import logging
import unittest
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from litellm import Router
from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy import proxy_server
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.anthropic_endpoints.endpoints import router as messages_router
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from tests.integration._support.wire import Reply, wire_server
from tests.unit.proxy.auth.signed_in import signed_in_override


@pytest.mark.parametrize(
    ("path", "local_estimate", "anthropic"),
    [
        ("/v1/messages", False, True),
        ("/v1/messages/count_tokens", False, True),
        ("/v1/messages/count_tokens", True, True),
        ("/v1/messages", False, False),
    ],
)
@pytest.mark.parametrize(
    ("delay", "expected", "tag_refusal"),
    [("0027", "27", False), ("3601", None, False), ("2, 3", None, False), (None, None, False), ("27", None, True)],
)
def test_messages_preserves_a_bounded_retry_delay(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    local_estimate: bool,
    anthropic: bool,
    delay: str | None,
    expected: str | None,
    tag_refusal: bool,
) -> None:
    import litellm

    monkeypatch.setattr(litellm, "disable_token_counter", not local_estimate)
    message: Final = "Not allowed to access model due to tags configuration" if tag_refusal else "Try again later"
    model: Final = "anthropic/claude-sonnet-4-5" if anthropic else "openai/gpt-4o"
    upstream_path: Final = path if anthropic else "/responses"
    reply: Final = Reply(
        status=429,
        headers={"Retry-After": delay} if delay is not None else {},
        body=json.dumps({"type": "error", "error": {"type": "rate_limit_error", "message": message}}).encode(),
    )
    app: Final = FastAPI()
    app.include_router(messages_router)
    app.dependency_overrides[user_api_key_auth] = signed_in_override(UserAPIKeyAuth())
    with wire_server(lambda _: reply) as provider, TestClient(app) as client:
        monkeypatch.setattr(
            proxy_server,
            "llm_router",
            Router(
                model_list=[
                    {
                        "model_name": "test-messages",
                        "litellm_params": {
                            "model": model,
                            "api_key": "<API_KEY>",
                            "api_base": provider.url,
                        },
                    }
                ],
                num_retries=0,
            ),
        )
        response: Final = client.post(
            path,
            json={"model": "test-messages", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 8},
        )
        received: Final = provider.drain()

    assert [(request.method, request.target) for request in received] == [("POST", upstream_path)]
    if local_estimate:
        assert (response.status_code, response.headers.get("retry-after")) == (200, None)
        assert response.json()["input_tokens"] > 0
    elif tag_refusal:
        assert (response.status_code, response.headers.get("retry-after")) == (401, None)
    else:
        assert (response.status_code, response.headers.get("retry-after")) == (429, expected if anthropic else None)
        assert response.json()["error"]["type"] == "rate_limit_error"


_REFUSAL_MESSAGE: Final = "This content was flagged for possible cybersecurity risk."
_REFUSAL_CODE: Final = "cyber_policy"
_FORBIDDEN_MESSAGE: Final = "This key may not use the model."
_OPENAI_MODEL: Final = "openai/gpt-4o"
_ANTHROPIC_MODEL: Final = "anthropic/claude-sonnet-4-5"


class _CodedRefusal(ProxyException, HTTPException):
    def __init__(self) -> None:
        Exception.__init__(self, _REFUSAL_MESSAGE)
        self.message = _REFUSAL_MESSAGE
        self.type = "invalid_request_error"
        self.param = None
        self.code = "400"
        self.openai_code = _REFUSAL_CODE
        self.headers = {}
        self.provider_specific_fields = None
        self.status_code = 400
        self.detail = _REFUSAL_MESSAGE

    def to_dict(self) -> dict[str, str | None]:
        return {"message": self.message, "type": self.type, "param": self.param, "code": _REFUSAL_CODE}


class _FailureAnswer(CustomLogger):
    def __init__(self, answer: Literal["returns", "raises", "forbids", "none"]) -> None:
        super().__init__()
        self.answer: Final = answer

    async def async_post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException | None:
        match self.answer:
            case "returns":
                return _CodedRefusal()
            case "raises":
                raise _CodedRefusal()
            case "forbids":
                return HTTPException(status_code=403, detail=_FORBIDDEN_MESSAGE)
            case "none":
                return None


def _provider_error(model: str, status: int) -> Reply:
    if model == _ANTHROPIC_MODEL:
        error: Final = {"type": "invalid_request_error", "message": "prompt is too long"}
        return Reply(status=status, body=json.dumps({"type": "error", "error": error}).encode())
    return Reply(
        status=status,
        body=json.dumps(
            {"error": {"message": _REFUSAL_MESSAGE, "type": "invalid_request_error", "param": None, "code": _REFUSAL_CODE}}
            if status == 400
            else {"error": {"message": "upstream failed", "type": "server_error", "param": None, "code": "server_error"}}
        ).encode(),
    )


def _messages_call(
    monkeypatch: pytest.MonkeyPatch, model: str, status: int, stream: bool, hooks: list[CustomLogger]
) -> tuple[int, object]:
    import litellm

    monkeypatch.setattr(litellm, "callbacks", hooks)
    app: Final = FastAPI()
    app.include_router(messages_router)
    app.dependency_overrides[user_api_key_auth] = signed_in_override(UserAPIKeyAuth())
    with wire_server(lambda _: _provider_error(model, status)) as provider, TestClient(app) as client:
        monkeypatch.setattr(
            proxy_server,
            "llm_router",
            Router(
                model_list=[
                    {
                        "model_name": "test-messages",
                        "litellm_params": {"model": model, "api_key": "<API_KEY>", "api_base": provider.url},
                    }
                ],
                num_retries=0,
            ),
        )
        response: Final = client.post(
            "/v1/messages",
            json={
                "model": "test-messages",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 8,
                "stream": stream,
            },
        )
        assert len(provider.drain()) == 1
    return response.status_code, response.json()


_REFUSAL_ENVELOPE: Final = (
    400,
    {"type": "error", "error": {"type": "invalid_request_error", "message": _REFUSAL_MESSAGE}},
)
_FORBIDDEN_ENVELOPE: Final = (403, {"type": "error", "error": {"type": "permission_error", "message": _FORBIDDEN_MESSAGE}})


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("provider_status", [400, 500])
@pytest.mark.parametrize(
    ("answer", "expected"),
    [("returns", _REFUSAL_ENVELOPE), ("raises", _REFUSAL_ENVELOPE), ("forbids", _FORBIDDEN_ENVELOPE)],
)
def test_messages_answers_with_the_failure_hooks_replacement(
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    provider_status: int,
    answer: Literal["returns", "raises", "forbids"],
    expected: tuple[int, object],
) -> None:
    assert _messages_call(monkeypatch, _OPENAI_MODEL, provider_status, stream, [_FailureAnswer(answer)]) == expected


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("model", [_OPENAI_MODEL, _ANTHROPIC_MODEL])
def test_messages_keeps_the_original_error_when_the_hook_gives_no_answer(
    monkeypatch: pytest.MonkeyPatch, stream: bool, model: str
) -> None:
    without_hook: Final = _messages_call(monkeypatch, model, 400, stream, [])
    with_silent_hook: Final = _messages_call(monkeypatch, model, 400, stream, [_FailureAnswer("none")])

    assert with_silent_hook == without_hook
    status, body = without_hook
    assert status == 400
    assert isinstance(body, dict)
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"
    assert set(body["error"]) == {"type", "message"}


class TestAnthropicEndpoints(unittest.TestCase):
    @patch("litellm.litellm_core_utils.safe_json_dumps.safe_dumps")
    @pytest.mark.asyncio
    async def test_async_data_generator_anthropic_dict_handling(self, mock_safe_dumps):
        """Test async_data_generator_anthropic handles dictionary chunks properly"""
        # Setup
        mock_response = AsyncMock()
        mock_response.__aiter__.return_value = [
            {"type": "message_start", "message": {"id": "msg_123"}},
            "text chunk data",
            {"type": "content_block_delta", "delta": {"text": "more data"}},
            "text chunk data again",
        ]

        mock_user_api_key_dict = MagicMock()
        mock_request_data = {}
        mock_proxy_logging_obj = MagicMock()
        mock_proxy_logging_obj.async_post_call_streaming_hook = AsyncMock(
            side_effect=lambda **kwargs: kwargs["response"]
        )

        # Configure safe_dumps to return a properly formatted JSON string
        mock_safe_dumps.side_effect = lambda chunk: json.dumps(chunk)

        # Execute
        result = [
            chunk
            async for chunk in ProxyBaseLLMRequestProcessing.async_sse_data_generator(
                response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
                request_data=mock_request_data,
                proxy_logging_obj=mock_proxy_logging_obj,
            )
        ]

        # Verify
        expected_result = [
            'data: {"type": "message_start", "message": {"id": "msg_123"}}\n\n',
            "text chunk data",
            'data: {"type": "content_block_delta", "delta": {"text": "more data"}}\n\n',
            "text chunk data again",
        ]

        self.assertEqual(result, expected_result)

        # Assert safe_dumps was called for dictionary objects
        mock_safe_dumps.assert_any_call({"type": "message_start", "message": {"id": "msg_123"}})
        mock_safe_dumps.assert_any_call({"type": "content_block_delta", "delta": {"text": "more data"}})
        assert mock_safe_dumps.call_count == 2  # Called twice, once for each dict object


class TestBlockedResponseUsage:
    """Blocked responses report the blocked LLM response's real usage."""

    def test_uses_original_response_usage(self):
        from litellm.proxy.anthropic_endpoints.endpoints import _blocked_response_usage

        # original_response is the AnthropicMessagesResponse the LLM produced
        # before the guardrail blocked it; its usage is real.
        original = {"usage": {"input_tokens": 31, "output_tokens": 9}}
        assert _blocked_response_usage(original) == {
            "input_tokens": 31,
            "output_tokens": 9,
        }

    def test_zero_usage_when_no_original_response(self):
        from litellm.proxy.anthropic_endpoints.endpoints import _blocked_response_usage

        # Pre-call blocks never invoked the LLM -> nothing consumed.
        assert _blocked_response_usage(None) == {
            "input_tokens": 0,
            "output_tokens": 0,
        }

    @pytest.mark.asyncio
    async def test_blocked_endpoint_response_carries_original_usage(self):
        """The /v1/messages block handler reports the blocked response's real
        usage, carried on ModifyResponseException.original_response."""
        from unittest.mock import AsyncMock, MagicMock

        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.integrations.custom_guardrail import ModifyResponseException

        exc = ModifyResponseException(
            message="blocked by guardrail",
            model="claude-3-5-sonnet-20240620",
            request_data={"messages": [{"role": "user", "content": "hi"}]},
            guardrail_name="rubrik",
            original_response={"usage": {"input_tokens": 12, "output_tokens": 5}},
        )

        with (
            patch.object(ep, "read_request_body", new=AsyncMock(return_value={})),
            patch.object(
                ep.ProxyBaseLLMRequestProcessing,
                "base_process_llm_request",
                new=AsyncMock(side_effect=exc),
            ),
            patch.object(proxy_server, "proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock(return_value=None)
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=MagicMock(),
                user_api_key_dict=MagicMock(),
            )

        assert response["content"][0]["text"] == "blocked by guardrail"
        assert response["usage"] == {"input_tokens": 12, "output_tokens": 5}
        mock_logging.post_call_failure_hook.assert_awaited_once()


class TestProxyExceptionAnthropicEnvelope:
    @pytest.mark.asyncio
    async def test_anthropic_response_maps_proxy_exception_to_anthropic_envelope(self):
        """LIT-6468: a 400 ProxyException from request validation must surface as
        Anthropic's documented {"type": "error", "error": {...}} envelope with the
        original status and message, not the OpenAI {"error": {...}} envelope."""
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import ProxyErrorTypes, ProxyException

        exc = ProxyException(
            message="Invalid type for 'metadata': expected an object, but got a string instead.",
            type=ProxyErrorTypes.bad_request_error,
            param="metadata",
            code=400,
        )
        request = MagicMock()
        request.headers = {"x-request-id": "req_test_6468"}

        with (
            patch.object(ep, "read_request_body", new=AsyncMock(return_value={})),
            patch.object(
                ep.ProxyBaseLLMRequestProcessing,
                "base_process_llm_request",
                new=AsyncMock(side_effect=exc),
            ),
            patch.object(proxy_server, "proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock(return_value=None)
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=MagicMock(),
            )

        assert response.status_code == 400
        body = json.loads(response.body)
        assert body == {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "Invalid type for 'metadata': expected an object, but got a string instead.",
            },
            "request_id": "req_test_6468",
        }
        mock_logging.post_call_failure_hook.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_anthropic_response_maps_429_to_rate_limit_error(self):
        """The Anthropic error type follows the status code (429 -> rate_limit_error),
        and a code-less exception falls back to 500 api_error."""
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        from litellm.proxy._types import ProxyException

        request = MagicMock()
        request.headers = {}

        response = ep._anthropic_error_json_response(
            ProxyException(message="Rate limit exceeded", type="rate_limit_error", param=None, code=429),
            request,
        )
        assert response.status_code == 429
        assert json.loads(response.body)["error"]["type"] == "rate_limit_error"

        fallback = ep._anthropic_error_json_response(
            ProxyException(message="boom", type="None", param=None, code=None),
            request,
        )
        assert fallback.status_code == 500
        assert json.loads(fallback.body)["error"]["type"] == "api_error"

    @staticmethod
    def _call_id_error_response(general_settings, provider_specific_fields=None):
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        from litellm.proxy._types import ProxyException

        request = MagicMock()
        request.headers = {}
        exc = ProxyException(
            message="Rate limit exceeded",
            type="rate_limit_error",
            param=None,
            code=429,
            headers={"x-litellm-call-id": "call-8302"},
            provider_specific_fields=provider_specific_fields,
        )
        with patch("litellm.proxy.proxy_server.general_settings", general_settings):
            return ep._anthropic_error_json_response(exc, request)

    def test_anthropic_error_copies_the_call_id_into_the_error_when_opted_in(self):
        """With include_call_id_in_error_body on, error.litellm_call_id is byte-identical to
        the x-litellm-call-id header and lives inside the error object, which is what the
        Anthropic SDK keeps as e.body."""
        response = self._call_id_error_response({"include_call_id_in_error_body": True})

        assert response.headers["x-litellm-call-id"] == "call-8302"
        assert json.loads(response.body) == {
            "type": "error",
            "error": {
                "type": "rate_limit_error",
                "message": "Rate limit exceeded",
                "litellm_call_id": "call-8302",
            },
        }

    def test_anthropic_error_keeps_provider_specific_fields_next_to_the_call_id(self):
        response = self._call_id_error_response(
            {"include_call_id_in_error_body": True},
            provider_specific_fields={"guardrail": "keyword-block"},
        )

        assert json.loads(response.body)["error"] == {
            "type": "rate_limit_error",
            "message": "Rate limit exceeded",
            "provider_specific_fields": {"guardrail": "keyword-block"},
            "litellm_call_id": "call-8302",
        }

    def test_anthropic_error_leaves_the_envelope_alone_when_opted_out(self):
        response = self._call_id_error_response({})

        assert response.headers["x-litellm-call-id"] == "call-8302"
        assert json.loads(response.body) == {
            "type": "error",
            "error": {"type": "rate_limit_error", "message": "Rate limit exceeded"},
        }


class TestHttpExceptionDictDetail:
    @pytest.mark.asyncio
    async def test_anthropic_response_serializes_dict_detail_http_exception(self):
        """LIT-6466 + LIT-6468: a post_call guardrail's HTTPException(detail=<dict>)
        must surface as Anthropic's {"type": "error", "error": {...}} envelope with
        the guardrail's clean message plus provider_specific_fields, not the str()
        of the exception and not the OpenAI envelope."""
        from fastapi import HTTPException

        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth

        detail = {
            "error": "Content blocked: keyword 'kumquat' detected",
            "keyword": "kumquat",
            "guardrail": "keyword-block",
        }
        exc = HTTPException(status_code=400, detail=detail)
        request = MagicMock()
        request.headers = {}

        with (
            patch.object(
                ep, "read_request_body", new=AsyncMock(return_value={})
            ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
            patch.object(  # test-quality-ok: the guardrail raise happens deep inside this call; the test targets the endpoint's except block
                ep.ProxyBaseLLMRequestProcessing,
                "base_process_llm_request",
                new=AsyncMock(side_effect=exc),
            ),
            patch.object(
                proxy_server, "proxy_logging_obj"
            ) as mock_logging,  # test-quality-ok: module global imported at call time; no injection seam
        ):
            mock_logging.post_call_failure_hook = AsyncMock(return_value=None)
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert response.status_code == 400
        body = json.loads(response.body)
        assert body["type"] == "error"
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["message"] == "Content blocked: keyword 'kumquat' detected"
        assert "{'error'" not in body["error"]["message"]
        assert body["error"]["provider_specific_fields"] == detail
        mock_logging.post_call_failure_hook.assert_awaited_once()


class TestRateLimitErrorHeaders:
    @pytest.mark.asyncio
    async def test_messages_rate_limit_refusal_keeps_its_retry_after_and_limit_headers(self):
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        refusal = ProxyRateLimitError(
            detail={"error": "Priority-based rate limit exceeded"},
            headers={
                "retry-after": 60,
                "rate_limit_type": "requests",
                "x-litellm-priority": "default_pool",
                "x-litellm-saturation": "0.9",
            },
        )
        request = MagicMock()
        request.headers = {}

        with (
            patch.object(ep, "read_request_body", new=AsyncMock(return_value={})),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
            patch.object(  # test-quality-ok: the limiter raise happens deep inside this call; the test targets the endpoint's except block
                ep.ProxyBaseLLMRequestProcessing,
                "base_process_llm_request",
                new=AsyncMock(side_effect=refusal),
            ),
            patch.object(
                proxy_server, "proxy_logging_obj"
            ) as mock_logging,  # test-quality-ok: module global imported at call time; no injection seam
        ):
            mock_logging.post_call_failure_hook = AsyncMock(return_value=None)
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert response.status_code == 429
        assert json.loads(response.body)["error"]["type"] == "rate_limit_error"
        assert response.headers["retry-after"] == "60"
        assert response.headers["rate_limit_type"] == "requests"
        assert response.headers["x-litellm-priority"] == "default_pool"
        assert response.headers["x-litellm-saturation"] == "0.9"


class TestFailureHookRequestData:
    @pytest.mark.asyncio
    async def test_failure_hook_gets_post_setup_data_with_logging_obj(self):
        """Request setup replaces the processor's data dict (adding the logging
        object the failure hook needs to lift token usage from); the exception
        handler must pass that replaced dict, not the raw request body dict."""
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth

        captured = {}

        async def fake_process(self, **kwargs):
            self.data = {**self.data, "litellm_logging_obj": "logging-obj-sentinel"}
            captured["processor_data"] = self.data
            raise RuntimeError("provider timeout")

        request = MagicMock()
        request.headers = {}

        with (
            patch.object(ep, "read_request_body", new=AsyncMock(return_value={"model": "claude-sonnet"})),
            patch.object(ep.ProxyBaseLLMRequestProcessing, "base_process_llm_request", new=fake_process),
            patch.object(proxy_server, "proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock(return_value=None)
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert response.status_code == 500
        assert json.loads(response.body)["error"]["message"] == "provider timeout"

        hook_request_data = mock_logging.post_call_failure_hook.await_args.kwargs["request_data"]
        assert hook_request_data is captured["processor_data"]
        assert hook_request_data["litellm_logging_obj"] == "logging-obj-sentinel"


class TestErrorLogCarriesCallId:
    """LIT-7836: the /v1/messages and /v1/messages/count_tokens error lines must carry
    the request's litellm_call_id, rendered in the message and as a structured field."""

    @pytest.fixture(autouse=True)
    def propagating_proxy_logger(self):
        verbose_proxy_logger.propagate = True
        try:
            yield
        finally:
            verbose_proxy_logger.propagate = False

    @staticmethod
    def _error_record(caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
        return next(r for r in caplog.records if "Exception occured" in r.getMessage())

    @pytest.mark.asyncio
    async def test_messages_failure_log_carries_call_id(self, caplog: pytest.LogCaptureFixture):
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth

        call_id = "messages-call-7836"

        async def fake_process(self, **kwargs):
            self.data = {**self.data, "litellm_call_id": call_id}
            raise RuntimeError("provider timeout")

        request = MagicMock()
        request.headers = {}

        with (
            patch.object(
                ep, "read_request_body", new=AsyncMock(return_value={"model": "claude-sonnet"})
            ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
            patch.object(
                ep.ProxyBaseLLMRequestProcessing, "base_process_llm_request", new=fake_process
            ),  # test-quality-ok: the provider failure happens inside this call; the test targets the endpoint's except block
            patch.object(
                proxy_server, "proxy_logging_obj"
            ) as mock_logging,  # test-quality-ok: module global imported at call time; no injection seam
            caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"),
        ):
            mock_logging.post_call_failure_hook = AsyncMock(return_value=None)
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert response.status_code == 500
        record = self._error_record(caplog)
        assert record.litellm_call_id == call_id
        assert call_id in record.getMessage()

    @pytest.mark.asyncio
    async def test_messages_already_shaped_failure_answers_with_the_call_id(self):
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth

        call_id = "messages-call-7836-shaped"

        async def fake_process(self, **kwargs):
            self.data = {**self.data, "litellm_call_id": call_id}
            raise ProxyException(message="budget exceeded", type=ProxyErrorTypes.budget_exceeded, param="key", code=402)

        request = MagicMock()
        request.headers = {}

        with (
            patch.object(
                ep, "read_request_body", new=AsyncMock(return_value={"model": "claude-sonnet"})
            ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
            patch.object(
                ep.ProxyBaseLLMRequestProcessing, "base_process_llm_request", new=fake_process
            ),  # test-quality-ok: the proxy shaped failure happens inside this call; the test targets the endpoint's except block
            patch.object(
                proxy_server, "proxy_logging_obj"
            ) as mock_logging,  # test-quality-ok: module global imported at call time; no injection seam
        ):
            mock_logging.post_call_failure_hook = AsyncMock(return_value=None)
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert response.status_code == 402
        assert response.headers["x-litellm-call-id"] == call_id

    @pytest.mark.asyncio
    async def test_count_tokens_failure_log_carries_callers_call_id(self, caplog: pytest.LogCaptureFixture):
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth
        from tests.unit.proxy.auth.signed_in import signed_in

        call_id = "count-tokens-call-7836"
        request = MagicMock()
        request.headers = {"x-litellm-call-id": call_id}

        with (
            patch.object(  # test-quality-ok: endpoint reads the body via a module function; no injection seam
                ep,
                "read_request_body",
                new=AsyncMock(return_value={"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            patch.object(
                proxy_server, "count_request_tokens", new=AsyncMock(side_effect=RuntimeError("tokenizer down"))
            ),  # test-quality-ok: module global imported at call time; the test targets the endpoint's except block
            caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"),
        ):
            response = await ep.count_tokens(
                request=request,
                user_api_key_dict=await signed_in(UserAPIKeyAuth(), route="/v1/messages/count_tokens"),
            )

        assert response.status_code == 500
        record = self._error_record(caplog)
        assert record.litellm_call_id == call_id
        assert call_id in record.getMessage()


class TestEventLoggingBatchEndpoint:
    """Test the stubbed event logging batch endpoint"""

    def test_event_logging_batch_endpoint_exists(self):
        """Test that the event_logging_batch endpoint exists and returns 200"""
        from fastapi import FastAPI

        from litellm.proxy.anthropic_endpoints.endpoints import router

        app = FastAPI()
        app.include_router(router)

        client = TestClient(app)
        response = client.post("/api/event_logging/batch", json={"events": []})

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestStripTotalTokens(unittest.TestCase):
    """Cover ``_strip_total_tokens_from_anthropic_response``.

    The Anthropic /v1/messages spec does not define ``usage.total_tokens``.
    LiteLLM injects it internally; the helper must remove it from the wire
    response so the non-streaming path matches the streaming SSE shape and
    direct Anthropic API responses.
    """

    def test_strips_total_tokens_when_present(self):
        from litellm.proxy.anthropic_endpoints.endpoints import (
            _strip_total_tokens_from_anthropic_response,
        )

        response = {
            "id": "msg_123",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
        }
        _strip_total_tokens_from_anthropic_response(response)
        assert "total_tokens" not in response["usage"]
        assert response["usage"]["input_tokens"] == 100
        assert response["usage"]["output_tokens"] == 50
        assert response["usage"]["cache_read_input_tokens"] == 0

    def test_no_op_when_total_tokens_absent(self):
        from litellm.proxy.anthropic_endpoints.endpoints import (
            _strip_total_tokens_from_anthropic_response,
        )

        response = {"usage": {"input_tokens": 100, "output_tokens": 50}}
        _strip_total_tokens_from_anthropic_response(response)
        assert response["usage"] == {"input_tokens": 100, "output_tokens": 50}

    def test_no_op_when_usage_missing(self):
        from litellm.proxy.anthropic_endpoints.endpoints import (
            _strip_total_tokens_from_anthropic_response,
        )

        response = {"id": "msg_123"}
        _strip_total_tokens_from_anthropic_response(response)
        assert response == {"id": "msg_123"}

    def test_no_op_on_non_dict_response(self):
        from litellm.proxy.anthropic_endpoints.endpoints import (
            _strip_total_tokens_from_anthropic_response,
        )

        # Streaming responses (StreamingResponse, async iterators) are not dicts.
        # The helper must not raise or attempt to mutate them.
        for value in (None, "stream", 42, [{"usage": {"total_tokens": 1}}]):
            _strip_total_tokens_from_anthropic_response(value)  # no raise

    def test_strips_total_tokens_on_pydantic_model_with_dict_usage(self):
        """Greptile P1 on #30382: helper must not silently no-op when the
        response is a Pydantic-shaped object whose `usage` attribute is a
        plain dict (the common case for objects wrapping raw upstream JSON).
        """
        from types import SimpleNamespace

        from litellm.proxy.anthropic_endpoints.endpoints import (
            _strip_total_tokens_from_anthropic_response,
        )

        # SimpleNamespace mimics the .usage attribute access pattern; the
        # helper's contract: if .usage is dict-shaped, strip total_tokens.
        response = SimpleNamespace(usage={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150})
        _strip_total_tokens_from_anthropic_response(response)
        assert "total_tokens" not in response.usage
        assert response.usage == {"input_tokens": 100, "output_tokens": 50}


class TestStripTotalTokensFeatureFlag(unittest.TestCase):
    """The strip is gated behind `litellm.strip_anthropic_total_tokens`.

    Default off (backward compat). Greptile P1 on #30382 required a
    user-controlled flag so existing clients reading the LiteLLM-shaped
    `usage.total_tokens` continue to work after this PR lands.
    """

    def test_flag_defaults_off(self):
        import litellm

        assert litellm.strip_anthropic_total_tokens is False


class TestAuthEntriesHeaderOnResponsesBuiltOutsideTheMainPath:
    """A guardrail-blocked or context-management response of /v1/messages carries the call headers, the
    x-litellm-auth-entries mark included, like the responses base_process_llm_request builds."""

    @staticmethod
    def _served_from_last_good():
        from litellm.proxy._types import UserAPIKeyAuth

        user_api_key_dict = UserAPIKeyAuth(token="hashed-token")
        user_api_key_dict.auth_entries = "last_good"
        return user_api_key_dict

    @staticmethod
    def _blocked():
        from litellm.integrations.custom_guardrail import ModifyResponseException

        return ModifyResponseException(
            message="blocked by guardrail",
            model="claude-sonnet-5",
            request_data={"messages": [{"role": "user", "content": "hi"}]},
            guardrail_name="content-filter",
        )

    @pytest.mark.asyncio
    async def test_a_blocked_response_carries_the_mark(self):
        from fastapi import Response

        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server

        fastapi_response = Response()
        with (
            patch.object(ep, "read_request_body", new=AsyncMock(return_value={})),
            patch.object(
                ep.ProxyBaseLLMRequestProcessing, "base_process_llm_request", new=AsyncMock(side_effect=self._blocked())
            ),
            patch.object(proxy_server, "proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock(return_value=None)
            response = await ep.anthropic_response(
                fastapi_response=fastapi_response,
                request=MagicMock(),
                user_api_key_dict=self._served_from_last_good(),
            )

        assert response["content"][0]["text"] == "blocked by guardrail"
        assert fastapi_response.headers["x-litellm-auth-entries"] == "last_good"

    @pytest.mark.asyncio
    async def test_a_blocked_streaming_response_carries_the_mark(self):
        from fastapi import Response

        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server

        async def blocked_stream(**_kwargs):
            yield "data: blocked\n\n"

        with (
            patch.object(ep, "read_request_body", new=AsyncMock(return_value={"stream": True})),
            patch.object(
                ep.ProxyBaseLLMRequestProcessing, "base_process_llm_request", new=AsyncMock(side_effect=self._blocked())
            ),
            patch.object(ep.ProxyBaseLLMRequestProcessing, "async_sse_data_generator", new=blocked_stream),
            patch.object(proxy_server, "proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock(return_value=None)
            response = await ep.anthropic_response(
                fastapi_response=Response(),
                request=MagicMock(),
                user_api_key_dict=self._served_from_last_good(),
            )

        assert response.headers["x-litellm-auth-entries"] == "last_good"

    @pytest.mark.asyncio
    async def test_a_context_management_error_response_carries_the_mark(self):
        from fastapi import Response

        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.llms.anthropic.pass_through.context_management import AnthropicContextManagementError

        request = MagicMock()
        request.headers = {}
        with (
            patch.object(ep, "read_request_body", new=AsyncMock(return_value={})),
            patch.object(
                ep.ProxyBaseLLMRequestProcessing,
                "base_process_llm_request",
                new=AsyncMock(side_effect=AnthropicContextManagementError(status_code=400, message="bad edit")),
            ),
            patch.object(proxy_server, "proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock(return_value=None)
            response = await ep.anthropic_response(
                fastapi_response=Response(),
                request=request,
                user_api_key_dict=self._served_from_last_good(),
            )

        assert (response.status_code, response.headers["x-litellm-auth-entries"]) == (400, "last_good")
