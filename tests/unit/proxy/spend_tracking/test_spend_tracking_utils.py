import asyncio
import datetime
import json
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from datetime import timezone
from types import MappingProxyType
from typing import Any, Final, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import TypeAdapter
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
import litellm.constants as litellm_constants
import litellm.proxy.spend_tracking.spend_tracking_utils as spend_tracking_utils
from litellm.constants import LITELLM_TRUNCATED_PAYLOAD_FIELD, LITELLM_TRUNCATION_DB_SAFEGUARD_NOTE, LITTELM_CLI_SERVICE_ACCOUNT_NAME, LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME, MAX_SPEND_LOG_MODEL_NAME_LENGTH, REDACTED_BY_LITELLM, REDACTED_BY_LITELM_STRING, SESSION_ID_OMITTED_METADATA_KEY, UNKNOWN_MODEL_SPEND_LOG_MODEL
from litellm.litellm_core_utils.litellm_logging import Logging, StandardLoggingPayloadSetup
from litellm.llms.base_llm.ocr.transformation import OCRResponse, OCRUsageInfo
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy._types import (
    ProxyErrorTypes,
    ProxyException,
    SpendLogsMetadataFields,
    SpendLogsPayload,
    UserAPIKeyAuth,
)
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.proxy.route_llm_request import ProxyModelNotFoundError
from litellm.proxy.spend_tracking.spend_tracking_utils import (
    _extract_usage_for_ocr_call,
    _get_messages_for_spend_logs_payload,
    _get_proxy_server_request_for_spend_logs_payload,
    _get_request_duration_ms,
    _get_response_for_spend_logs_payload,
    _get_session_id_for_spend_log,
    _get_spend_logs_metadata,
    _get_vector_store_request_for_spend_logs_payload,
    is_master_key,
    _redact_logged_api_key,
    _redact_prompt_leaks_in_error_string,
    sanitize_error_information_for_spend_logs,
    _sanitize_guardrail_information_for_spend_logs,
    _sanitize_request_body_for_spend_logs_payload,
    _scrub_raw_model_from_error_information,
    configured_spend_logs_metadata_fields,
    get_logging_payload,
    get_spend_logs_id,
    should_store_prompts_and_responses_in_spend_logs,
    spend_log_row_with_retained_metadata,
)
from litellm.proxy.utils import hash_token
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    StandardLoggingHiddenParams,
    StandardLoggingMetadata,
    StandardLoggingModelInformation,
    StandardLoggingPayload,
    StandardLoggingPayloadErrorInformation,
    reports_a_usage_count,
)


def _get_additional_usage_values_for_usage(usage: litellm.Usage) -> dict:
    payload = get_logging_payload(
        kwargs={
            "model": "gpt-4o-mini",
            "litellm_params": {"metadata": {"user_api_key": "test-key"}},
        },
        response_obj=litellm.ModelResponse(
            id="chatcmpl-test",
            choices=[],
            usage=usage,
        ),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    return metadata["additional_usage_values"]


@pytest.mark.parametrize("store_prompts,redact", [(True, False), (False, False), (True, True)])
def test_classifier_audit_spend_storage_obeys_privacy_and_truncation(monkeypatch, store_prompts, redact):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": store_prompts})
    audit: Final = {
        "classifier_input": {"system": "rubric" * 1000, "messages": [{"role": "user", "content": "ask"}]},
        "originating_request_masked": {"input": "source-only", "api_key": "REDACTED"},
    }
    stored: Final = json.loads(
        _get_proxy_server_request_for_spend_logs_payload(
            metadata={},
            litellm_params={"proxy_server_request": {"body": {"model": "classifier"}}},
            kwargs={
                "standard_logging_object": audit,
                "standard_callback_dynamic_params": {"turn_off_message_logging": redact},
            },
        )
    )
    if not store_prompts or redact:
        assert "classifier_input" not in stored
        assert "originating_request_masked" not in stored
    else:
        assert stored["classifier_input"]["messages"] == audit["classifier_input"]["messages"]
        assert LITELLM_TRUNCATED_PAYLOAD_FIELD in json.dumps(stored["classifier_input"])
        assert stored["originating_request_masked"]["input"] == "source-only"
        assert stored["model"] == "classifier"
        assert audit["classifier_input"]["system"] == "rubric" * 1000


def test_get_logging_payload_maps_openai_cached_tokens_to_cache_read_input_tokens():
    additional_usage_values = _get_additional_usage_values_for_usage(
        litellm.Usage(
            prompt_tokens=10,
            completion_tokens=2,
            total_tokens=12,
            prompt_tokens_details={"cached_tokens": 123},
        )
    )

    assert additional_usage_values["cache_read_input_tokens"] == 123
    assert additional_usage_values["prompt_tokens_details"]["cached_tokens"] == 123


class _HashingCache(litellm.Cache):
    def __init__(self) -> None:
        pass

    def get_cache_key(self, **kwargs) -> str:
        raise AssertionError("a preset cache key must be reused instead of hashing the request")


def _cache_key_in_spend_log(monkeypatch: pytest.MonkeyPatch, cache: litellm.Cache | None, preset: str | None) -> str:
    monkeypatch.setattr(litellm, "cache", cache)
    payload: Final = get_logging_payload(
        kwargs={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "x" * 10_000}],
            "litellm_params": {"metadata": {"user_api_key": "test-key"}, "preset_cache_key": preset},
        },
        response_obj=litellm.ModelResponse(id="chatcmpl-test", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    return payload["cache_key"]


def test_get_logging_payload_reuses_the_preset_cache_key_instead_of_hashing_the_body(monkeypatch):
    assert _cache_key_in_spend_log(monkeypatch, _HashingCache(), "preset-key") == "preset-key"


def test_get_logging_payload_records_cache_off_without_hashing(monkeypatch):
    assert _cache_key_in_spend_log(monkeypatch, None, None) == "Cache OFF"


def test_get_logging_payload_still_hashes_when_caching_is_on_and_no_preset_key_exists(monkeypatch):
    class _RecordingCache(litellm.Cache):
        def __init__(self) -> None:
            pass

        def get_cache_key(self, **kwargs) -> str:
            return "hashed-from-" + kwargs["model"]

    assert _cache_key_in_spend_log(monkeypatch, _RecordingCache(), None) == "hashed-from-gpt-4o-mini"


_TRACE_ONLY_STANDARD_LOGGING: Final = cast(
    StandardLoggingPayload,
    {
        "trace_id": "trace-abc",
        "session_id": "trace-abc",
        "metadata": {},
        "model_map_information": None,
        "request_tags": [],
    },
)


def _trace_only_session_id(omit_when_missing: bool) -> str | None:
    """get_litellm_params copies metadata.trace_id into litellm_session_id, so every field echoes the trace id."""
    return _get_session_id_for_spend_log(
        kwargs={"litellm_trace_id": "trace-abc", "litellm_session_id": "trace-abc"},
        metadata={"trace_id": "trace-abc"},
        standard_logging_payload=_TRACE_ONLY_STANDARD_LOGGING,
        omit_when_missing=omit_when_missing,
    )


def test_omit_leaves_session_id_none_when_only_a_trace_id_exists():
    assert _trace_only_session_id(omit_when_missing=True) is None


def test_omit_leaves_session_id_none_without_any_ids():
    assert (
        _get_session_id_for_spend_log(kwargs={}, metadata=None, standard_logging_payload=None, omit_when_missing=True)
        is None
    )


def test_omit_records_metadata_session_id():
    session_id: Final = _get_session_id_for_spend_log(
        kwargs={"litellm_session_id": "chain-1"},
        metadata={"trace_id": "chain-1", "session_id": "chain-1"},
        standard_logging_payload=_TRACE_ONLY_STANDARD_LOGGING,
        omit_when_missing=True,
    )
    assert session_id == "chain-1"


def test_legacy_policy_keeps_trace_id_fallback():
    assert _trace_only_session_id(omit_when_missing=False) == "trace-abc"
    generated: Final = _get_session_id_for_spend_log(
        kwargs={}, metadata=None, standard_logging_payload=None, omit_when_missing=False
    )
    assert len(str(generated)) == 36


def test_batch_lifecycle_rows_derive_the_same_session_from_the_batch_id():
    """The create call's request id IS the batch id and the poller's cost row appends
    _batch_cost to it, so deriving the session from the request id lands both rows in one
    trace on the logs UI even though the poller builds a fresh logging context per cycle."""
    from litellm.proxy.spend_tracking.spend_tracking_utils import _get_batch_trace_session_id

    create_session: Final = _get_batch_trace_session_id(call_type="acreate_batch", request_id="batch-uid-1")
    cost_session: Final = _get_batch_trace_session_id(call_type="aretrieve_batch", request_id="batch-uid-1_batch_cost")
    assert create_session == cost_session == "batch-uid-1"


def test_non_batch_call_types_derive_no_batch_session():
    from litellm.proxy.spend_tracking.spend_tracking_utils import _get_batch_trace_session_id

    assert _get_batch_trace_session_id(call_type="acompletion", request_id="chatcmpl-1") is None


def test_batch_session_outranks_the_per_request_trace_id():
    """Each batch lifecycle call carries its own auto-generated trace id, so letting the
    trace id win would scatter the rows across sessions again."""
    session_id: Final = _get_session_id_for_spend_log(
        kwargs={"litellm_trace_id": "trace-abc"},
        metadata={"trace_id": "trace-abc"},
        standard_logging_payload=_TRACE_ONLY_STANDARD_LOGGING,
        omit_when_missing=False,
        batch_trace_session_id="batch-uid-1",
    )
    assert session_id == "batch-uid-1"


def test_omit_policy_still_suppresses_batch_sessions():
    session_id: Final = _get_session_id_for_spend_log(
        kwargs={},
        metadata=None,
        standard_logging_payload=None,
        omit_when_missing=True,
        batch_trace_session_id="batch-uid-1",
    )
    assert session_id is None


def test_get_logging_payload_groups_batch_create_and_cost_rows_in_one_session():
    def _payload(call_type: str) -> SpendLogsPayload:
        return get_logging_payload(
            kwargs={
                "call_type": call_type,
                "model": "gpt-4o-mini",
                "litellm_params": {"metadata": {"user_api_key": "test-key"}},
            },
            response_obj=litellm.ModelResponse(id="batch-uid-1", choices=[], usage=litellm.Usage()),
            start_time=datetime.datetime.now(timezone.utc),
            end_time=datetime.datetime.now(timezone.utc),
        )

    create_payload: Final = _payload("acreate_batch")
    cost_payload: Final = _payload("aretrieve_batch")
    assert cost_payload["request_id"] == "batch-uid-1_batch_cost"
    assert create_payload["session_id"] == cost_payload["session_id"] == "batch-uid-1"


@pytest.mark.parametrize(
    ("request_metadata", "expected"),
    [
        ({"trace_id": "trace-abc"}, "trace-abc"),
        ({"trace_id": "trace-abc", SESSION_ID_OMITTED_METADATA_KEY: True}, None),
        ({"trace_id": "trace-abc", "session_id": "chain-1", SESSION_ID_OMITTED_METADATA_KEY: True}, "chain-1"),
    ],
)
def test_get_logging_payload_reads_omit_decision_stamped_on_request(
    request_metadata: dict[str, object], expected: str | None
):
    """The pre-call stamp, not the live general_settings, decides the policy, so a config reload between
    pre-call and spend logging cannot fabricate a session for a request accepted under `omit`."""
    with patch(  # test-quality-ok: proves log time ignores proxy config; general_settings is yaml, not an HTTP boundary
        "litellm.proxy.proxy_server.general_settings", {"missing_session_id": "generate"}
    ):
        payload: SpendLogsPayload = get_logging_payload(
            kwargs={
                "model": "gpt-4o-mini",
                "litellm_trace_id": "trace-abc",
                "litellm_params": {"litellm_session_id": "trace-abc", "metadata": request_metadata},
                "standard_logging_object": _TRACE_ONLY_STANDARD_LOGGING,
            },
            response_obj=litellm.ModelResponse(id="chatcmpl-test", choices=[]),
            start_time=datetime.datetime.now(timezone.utc),
            end_time=datetime.datetime.now(timezone.utc),
        )
    assert payload["session_id"] == expected


@pytest.mark.parametrize("policy", ["omit", "generate", None])
def test_get_logging_payload_applies_omit_to_requests_that_carry_no_stamp(policy: str | None):
    """Router-model passthrough calls `allm_passthrough_route` directly and never reaches the pre-call helper that
    stamps the omit decision, so an unstamped request falls back to the configured policy. Without that fallback
    `missing_session_id: omit` would fabricate a uuid session id on every passthrough spend log while its Langfuse
    trace has none, which is the divergence the policy exists to remove."""
    with patch(  # test-quality-ok: general_settings is proxy config, loaded from yaml, not an HTTP boundary
        "litellm.proxy.proxy_server.general_settings", {} if policy is None else {"missing_session_id": policy}
    ):
        payload: SpendLogsPayload = get_logging_payload(
            kwargs={
                "model": "claude-opus-4",
                "litellm_trace_id": "trace-abc",
                "litellm_params": {"litellm_session_id": "trace-abc", "metadata": {"trace_id": "trace-abc"}},
                "standard_logging_object": _TRACE_ONLY_STANDARD_LOGGING,
            },
            response_obj=litellm.ModelResponse(id="chatcmpl-test", choices=[]),
            start_time=datetime.datetime.now(timezone.utc),
            end_time=datetime.datetime.now(timezone.utc),
        )
    assert payload["session_id"] == (None if policy == "omit" else "trace-abc")


def test_get_logging_payload_preserves_anthropic_cache_read_input_tokens():
    additional_usage_values = _get_additional_usage_values_for_usage(
        litellm.Usage(
            prompt_tokens=10,
            completion_tokens=2,
            total_tokens=12,
            prompt_tokens_details={"cached_tokens": 123},
            cache_read_input_tokens=456,
        )
    )

    assert additional_usage_values["cache_read_input_tokens"] == 456


@pytest.mark.parametrize(
    "prompt_tokens_details",
    [None, {"cached_tokens": 0}],
)
def test_get_logging_payload_does_not_map_missing_or_zero_cached_tokens(prompt_tokens_details):
    additional_usage_values = _get_additional_usage_values_for_usage(
        litellm.Usage(
            prompt_tokens=10,
            completion_tokens=2,
            total_tokens=12,
            prompt_tokens_details=prompt_tokens_details,
        )
    )

    assert "cache_read_input_tokens" not in additional_usage_values


def test_get_logging_payload_maps_openai_cache_write_tokens_to_cache_creation_input_tokens():
    additional_usage_values = _get_additional_usage_values_for_usage(
        litellm.Usage(
            prompt_tokens=1000,
            completion_tokens=2,
            total_tokens=1002,
            prompt_tokens_details={"cached_tokens": 0, "cache_write_tokens": 800},
        )
    )

    assert additional_usage_values["cache_creation_input_tokens"] == 800
    assert additional_usage_values["prompt_tokens_details"]["cache_write_tokens"] == 800


def test_get_logging_payload_maps_nested_cache_creation_input_tokens():
    """
    Regression (LIT-5757): DashScope nests cache_creation_input_tokens inside
    prompt_tokens_details; SpendLogs must record it as cache_creation_input_tokens.
    """
    additional_usage_values: Final = _get_additional_usage_values_for_usage(
        litellm.Usage(
            prompt_tokens=2059,
            completion_tokens=31,
            total_tokens=2090,
            prompt_tokens_details={
                "cached_tokens": 0,
                "text_tokens": 2059,
                "cache_type": "ephemeral",
                "cache_creation_input_tokens": 2048,
                "cache_creation": {"ephemeral_5m_input_tokens": 2048},
            },
        )
    )

    assert additional_usage_values["cache_creation_input_tokens"] == 2048
    assert additional_usage_values["prompt_tokens_details"]["cache_write_tokens"] == 2048


def test_get_logging_payload_preserves_anthropic_cache_creation_input_tokens():
    additional_usage_values = _get_additional_usage_values_for_usage(
        litellm.Usage(
            prompt_tokens=1000,
            completion_tokens=2,
            total_tokens=1002,
            cache_creation_input_tokens=300,
        )
    )

    assert additional_usage_values["cache_creation_input_tokens"] == 300


@pytest.mark.parametrize(
    "prompt_tokens_details",
    [None, {"cached_tokens": 100}, {"cached_tokens": 100, "cache_write_tokens": 0}],
)
def test_get_logging_payload_does_not_map_missing_or_zero_cache_write_tokens(prompt_tokens_details):
    additional_usage_values = _get_additional_usage_values_for_usage(
        litellm.Usage(
            prompt_tokens=10,
            completion_tokens=2,
            total_tokens=12,
            prompt_tokens_details=prompt_tokens_details,
        )
    )

    assert "cache_creation_input_tokens" not in additional_usage_values


def _make_standard_logging_payload_with_usage_object(usage_object: dict) -> StandardLoggingPayload:
    return StandardLoggingPayload(
        id="test-id-responses",
        call_type="responses",
        stream=False,
        response_cost=0.02,
        status="success",
        total_tokens=1010,
        prompt_tokens=1000,
        completion_tokens=10,
        startTime=1234567890.0,
        endTime=1234567891.0,
        completionStartTime=None,
        model_map_information=StandardLoggingModelInformation(model_map_key="gpt-5.6", model_map_value=None),
        model="gpt-5.6",
        model_id="model-123",
        model_group="openai",
        custom_llm_provider="openai",
        api_base="https://api.openai.com",
        metadata=StandardLoggingMetadata(
            user_api_key_hash="test_hash",
            user_api_key_alias=None,
            user_api_key_team_id=None,
            user_api_key_org_id=None,
            user_api_key_user_id=None,
            user_api_key_team_alias=None,
            spend_logs_metadata=None,
            requester_ip_address=None,
            requester_metadata=None,
            user_api_key_end_user_id=None,
            usage_object=usage_object,
        ),
        cache_hit=False,
        cache_key=None,
        saved_cache_cost=0.0,
        request_tags=[],
        end_user=None,
        requester_ip_address=None,
        messages=[],
        response={},
        error_str=None,
        model_parameters={},
        hidden_params=StandardLoggingHiddenParams(
            model_id="model-123",
            cache_key=None,
            api_base="https://api.openai.com",
            response_cost="0.02",
            litellm_overhead_time_ms=None,
            additional_headers=None,
            batch_models=None,
            litellm_model_name=None,
            usage_object=None,
        ),
    )


def test_get_logging_payload_maps_responses_api_cache_write_tokens_from_usage_object():
    """Responses API (/v1/responses) usage is not chat-Usage-shaped, so
    additional_usage_values can't derive cache tokens from response_obj.usage.
    The Admin UI Logs "Cache Creation Tokens" row reads
    additional_usage_values.cache_creation_input_tokens, so it must be filled
    from the normalized standard_logging usage_object (LIT-4633)."""
    standard_logging_payload = _make_standard_logging_payload_with_usage_object(
        usage_object={
            "prompt_tokens": 1000,
            "completion_tokens": 10,
            "total_tokens": 1010,
            "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 800, "cache_creation_tokens": 800},
        }
    )
    payload = get_logging_payload(
        kwargs={
            "model": "gpt-5.6",
            "call_type": "responses",
            "litellm_params": {"metadata": {"user_api_key": "test-key"}},
            "standard_logging_object": standard_logging_payload,
        },
        response_obj={
            "id": "resp-test",
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 10,
                "total_tokens": 1010,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 800},
            },
        },
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    additional_usage_values = json.loads(payload["metadata"])["additional_usage_values"]
    assert additional_usage_values["cache_creation_input_tokens"] == 800


def test_sanitize_request_body_for_spend_logs_payload_basic():
    request_body = {
        "messages": [{"role": "user", "content": "Hello, how are you?"}],
    }
    assert _sanitize_request_body_for_spend_logs_payload(request_body) == request_body


def test_large_request_no_truncation_threshold():
    """
    Test that MAX_STRING_LENGTH_PROMPT_IN_DB constant is used for request body sanitization
    and that the new truncation logic keeps beginning (35%) and end (65%) of the string
    """
    from litellm.constants import (
        MAX_STRING_LENGTH_PROMPT_IN_DB,
        LITELLM_TRUNCATED_PAYLOAD_FIELD,
    )

    # Create a large string that exceeds the threshold
    # Use a pattern that allows us to verify beginning and end are preserved
    start_pattern = "START" * 250  # 1250 chars
    middle_pattern = "MIDDLE" * 200  # 1200 chars
    end_pattern = "END" * 250  # 750 chars
    large_content = start_pattern + middle_pattern + end_pattern

    request_body = {
        "messages": [{"role": "user", "content": large_content}],
        "model": "gpt-5.5",
    }

    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)

    # Verify the content was truncated
    truncated_content = sanitized["messages"][0]["content"]

    # Calculate expected character counts (35% start, 65% end)
    expected_start_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.35)
    expected_end_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.65)

    # Should keep first 35% of MAX_STRING_LENGTH_PROMPT_IN_DB chars
    assert truncated_content.startswith(large_content[:expected_start_chars])

    # Should keep last 65% of MAX_STRING_LENGTH_PROMPT_IN_DB chars
    assert truncated_content.endswith(large_content[-expected_end_chars:])

    # Should have truncation marker
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in truncated_content
    assert "skipped" in truncated_content


def test_small_request_no_truncation():
    """
    Test that small strings are not truncated by MAX_STRING_LENGTH_PROMPT_IN_DB
    """
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    # Create a small string that's under the threshold
    small_content = "x" * (MAX_STRING_LENGTH_PROMPT_IN_DB - 100)

    request_body = {
        "messages": [{"role": "user", "content": small_content}],
        "model": "gpt-5.5",
    }

    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)

    # Verify the content was NOT truncated
    assert sanitized["messages"][0]["content"] == small_content
    assert (
        len(sanitized["messages"][0]["content"]) == MAX_STRING_LENGTH_PROMPT_IN_DB - 100
    )


def test_configurable_string_length_env_var(monkeypatch):
    """
    Test that MAX_STRING_LENGTH_PROMPT_IN_DB can be configured via environment variable
    """
    # Set environment variable to a custom value
    monkeypatch.setenv("MAX_STRING_LENGTH_PROMPT_IN_DB", "1000")

    # Import after setting env var to ensure it picks up the new value
    import importlib
    import litellm.constants
    import litellm.proxy.spend_tracking.spend_tracking_utils

    importlib.reload(litellm.constants)
    importlib.reload(litellm.proxy.spend_tracking.spend_tracking_utils)

    from litellm.constants import (
        MAX_STRING_LENGTH_PROMPT_IN_DB,
        LITELLM_TRUNCATED_PAYLOAD_FIELD,
    )
    from litellm.proxy.spend_tracking.spend_tracking_utils import (
        _sanitize_request_body_for_spend_logs_payload,
    )

    # Verify the constant was set to the env var value
    assert MAX_STRING_LENGTH_PROMPT_IN_DB == 1000

    # Test truncation with the custom value
    large_content = "A" * 500 + "B" * 800 + "C" * 500  # 1800 chars total

    request_body = {
        "messages": [{"role": "user", "content": large_content}],
        "model": "gpt-5.5",
    }

    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)

    # Verify truncation occurred with 35% beginning and 65% end preserved
    truncated_content = sanitized["messages"][0]["content"]
    expected_start = int(1000 * 0.35)  # 350 chars from beginning
    expected_end = int(1000 * 0.65)  # 650 chars from end

    assert truncated_content.startswith(large_content[:expected_start])
    assert truncated_content.endswith(large_content[-expected_end:])
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in truncated_content
    assert "skipped" in truncated_content
    assert "800" in truncated_content  # Should mention skipped 800 chars


def test_truncation_preserves_beginning_and_end():
    """
    Test that truncation preserves the beginning (35%) and end (65%) of content for better debugging
    """
    from litellm.constants import (
        MAX_STRING_LENGTH_PROMPT_IN_DB,
        LITELLM_TRUNCATED_PAYLOAD_FIELD,
    )

    # Create content with distinct beginning, middle, and end
    beginning = "BEGIN_" * 200  # 1200 chars
    middle = "MIDDLE_" * 300  # 2100 chars
    end = "_END" * 300  # 1200 chars
    large_content = beginning + middle + end

    request_body = {
        "messages": [{"role": "user", "content": large_content}],
        "model": "gpt-5.5",
    }

    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)
    truncated_content = sanitized["messages"][0]["content"]

    # Calculate expected splits (35% beginning, 65% end)
    expected_start_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.35)
    expected_end_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.65)

    # Check that beginning is preserved
    expected_beginning = large_content[:expected_start_chars]
    assert truncated_content.startswith(expected_beginning)

    # Check that end is preserved
    expected_end = large_content[-expected_end_chars:]
    assert truncated_content.endswith(expected_end)

    # Check truncation marker is present
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in truncated_content
    assert "skipped" in truncated_content

    # Calculate expected skipped chars
    total_chars = len(large_content)
    kept_chars = expected_start_chars + expected_end_chars
    expected_skipped = total_chars - kept_chars
    assert str(expected_skipped) in truncated_content


def test_sanitize_request_body_for_spend_logs_payload_long_string():
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    # Create a string longer than MAX_STRING_LENGTH_PROMPT_IN_DB (2048)
    long_string = "a" * 3000  # Create a string longer than MAX_STRING_LENGTH_PROMPT_IN_DB
    request_body = {"text": long_string, "normal_text": "short text"}
    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)

    # Calculate expected lengths: 35% start + 65% end + truncation message
    start_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.35)
    end_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.65)
    total_keep = start_chars + end_chars
    if total_keep > MAX_STRING_LENGTH_PROMPT_IN_DB:
        end_chars = MAX_STRING_LENGTH_PROMPT_IN_DB - start_chars

    skipped_chars = len(long_string) - (start_chars + end_chars)
    expected_truncation_message = f"... ({LITELLM_TRUNCATED_PAYLOAD_FIELD} skipped {skipped_chars} chars. {LITELLM_TRUNCATION_DB_SAFEGUARD_NOTE}) ..."
    expected_length = start_chars + len(expected_truncation_message) + end_chars

    assert len(sanitized["text"]) == expected_length
    assert sanitized["text"].startswith("a" * start_chars)
    assert sanitized["text"].endswith("a" * end_chars)
    assert expected_truncation_message in sanitized["text"]
    assert sanitized["normal_text"] == "short text"


def test_sanitize_request_body_for_spend_logs_payload_nested_dict():
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    # Create a string longer than MAX_STRING_LENGTH_PROMPT_IN_DB
    long_string = "a" * (MAX_STRING_LENGTH_PROMPT_IN_DB + 500)
    request_body = {"outer": {"inner": {"text": long_string, "normal": "short"}}}
    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)

    # Calculate expected lengths based on actual MAX_STRING_LENGTH_PROMPT_IN_DB
    start_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.35)
    end_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.65)
    total_keep = start_chars + end_chars
    if total_keep > MAX_STRING_LENGTH_PROMPT_IN_DB:
        end_chars = MAX_STRING_LENGTH_PROMPT_IN_DB - start_chars

    skipped_chars = len(long_string) - total_keep
    expected_truncation_message = f"... ({LITELLM_TRUNCATED_PAYLOAD_FIELD} skipped {skipped_chars} chars. {LITELLM_TRUNCATION_DB_SAFEGUARD_NOTE}) ..."
    expected_length = start_chars + len(expected_truncation_message) + end_chars

    assert len(sanitized["outer"]["inner"]["text"]) == expected_length
    assert sanitized["outer"]["inner"]["normal"] == "short"


def test_sanitize_request_body_for_spend_logs_payload_nested_list():
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    # Create a string longer than MAX_STRING_LENGTH_PROMPT_IN_DB
    long_string = "a" * (MAX_STRING_LENGTH_PROMPT_IN_DB + 500)
    request_body = {"items": [{"text": long_string}, {"text": "short"}, [{"text": long_string}]]}
    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)

    # Calculate expected lengths based on actual MAX_STRING_LENGTH_PROMPT_IN_DB
    start_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.35)
    end_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.65)
    total_keep = start_chars + end_chars
    if total_keep > MAX_STRING_LENGTH_PROMPT_IN_DB:
        end_chars = MAX_STRING_LENGTH_PROMPT_IN_DB - start_chars

    skipped_chars = len(long_string) - total_keep
    expected_truncation_message = f"... ({LITELLM_TRUNCATED_PAYLOAD_FIELD} skipped {skipped_chars} chars. {LITELLM_TRUNCATION_DB_SAFEGUARD_NOTE}) ..."
    expected_length = start_chars + len(expected_truncation_message) + end_chars

    assert len(sanitized["items"][0]["text"]) == expected_length
    assert sanitized["items"][1]["text"] == "short"
    assert len(sanitized["items"][2][0]["text"]) == expected_length


def test_sanitize_request_body_for_spend_logs_payload_non_string_values():
    request_body = {"number": 42, "boolean": True, "none": None, "float": 3.14}
    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)
    assert sanitized == request_body


def test_sanitize_request_body_for_spend_logs_payload_empty():
    request_body: dict[str, Any] = {}
    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)
    assert sanitized == request_body


def test_sanitize_request_body_for_spend_logs_payload_mixed_types():
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    # Create a string longer than MAX_STRING_LENGTH_PROMPT_IN_DB
    long_string = "a" * (MAX_STRING_LENGTH_PROMPT_IN_DB + 500)
    request_body = {
        "text": long_string,
        "number": 42,
        "nested": {"list": ["short", long_string], "dict": {"value": long_string}},
    }
    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)

    # Calculate expected lengths based on actual MAX_STRING_LENGTH_PROMPT_IN_DB
    start_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.35)
    end_chars = int(MAX_STRING_LENGTH_PROMPT_IN_DB * 0.65)
    total_keep = start_chars + end_chars
    if total_keep > MAX_STRING_LENGTH_PROMPT_IN_DB:
        end_chars = MAX_STRING_LENGTH_PROMPT_IN_DB - start_chars

    skipped_chars = len(long_string) - total_keep
    expected_truncation_message = f"... ({LITELLM_TRUNCATED_PAYLOAD_FIELD} skipped {skipped_chars} chars. {LITELLM_TRUNCATION_DB_SAFEGUARD_NOTE}) ..."
    expected_length = start_chars + len(expected_truncation_message) + end_chars

    assert len(sanitized["text"]) == expected_length
    assert sanitized["number"] == 42
    assert sanitized["nested"]["list"][0] == "short"
    assert len(sanitized["nested"]["list"][1]) == expected_length
    assert len(sanitized["nested"]["dict"]["value"]) == expected_length


def test_sanitize_request_body_for_spend_logs_payload_uses_runtime_env_override(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    override_max = max(MAX_STRING_LENGTH_PROMPT_IN_DB + 1000, 6000)
    test_string = "a" * (MAX_STRING_LENGTH_PROMPT_IN_DB + 500)

    # Simulate config-loaded env var being set after module import.
    monkeypatch.setenv("MAX_STRING_LENGTH_PROMPT_IN_DB", str(override_max))

    sanitized = _sanitize_request_body_for_spend_logs_payload({"text": test_string})
    assert sanitized["text"] == test_string


def test_sanitize_request_body_for_spend_logs_payload_circular_reference():
    # Create a circular reference
    a: dict[str, Any] = {}
    b: dict[str, Any] = {"a": a}
    a["b"] = b

    # Test that it handles circular reference without infinite recursion
    sanitized = _sanitize_request_body_for_spend_logs_payload(a)
    assert sanitized == {"b": {"a": {}}}  # Should return empty dict for circular reference


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_get_vector_store_request_for_spend_logs_payload_store_prompts_true(
    mock_should_store,
):
    # When should_store_prompts_and_responses_in_spend_logs returns True
    mock_should_store.return_value = True

    # Sample vector store request metadata
    vector_store_request = [
        {"vector_store_search_response": {"data": [{"content": [{"text": "sensitive information", "type": "text"}]}]}}
    ]

    # When store_prompts is True, the original data should be returned unchanged
    result = _get_vector_store_request_for_spend_logs_payload(vector_store_request)
    assert result == vector_store_request
    assert result[0]["vector_store_search_response"]["data"][0]["content"][0]["text"] == "sensitive information"


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_get_vector_store_request_for_spend_logs_payload_store_prompts_false(
    mock_should_store,
):
    # When should_store_prompts_and_responses_in_spend_logs returns False
    mock_should_store.return_value = False

    # Sample vector store request metadata
    vector_store_request = [
        {"vector_store_search_response": {"data": [{"content": [{"text": "sensitive information", "type": "text"}]}]}}
    ]

    # When store_prompts is False, text should be redacted
    result = _get_vector_store_request_for_spend_logs_payload(vector_store_request)
    assert result is not None
    assert result[0]["vector_store_search_response"]["data"][0]["content"][0]["text"] == REDACTED_BY_LITELM_STRING
    # Ensure other fields are unchanged
    assert result[0]["vector_store_search_response"]["data"][0]["content"][0]["type"] == "text"


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_get_vector_store_request_for_spend_logs_payload_null_input(mock_should_store):
    # When input is None
    mock_should_store.return_value = False
    result = _get_vector_store_request_for_spend_logs_payload(None)
    assert result is None


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_get_messages_for_spend_logs_realtime_returns_messages(mock_should_store):
    """
    Test that _get_messages_for_spend_logs_payload returns messages
    for realtime calls when store_prompts_in_spend_logs is True.
    """
    mock_should_store.return_value = True
    realtime_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the weather today?"},
    ]
    payload = cast(
        StandardLoggingPayload,
        {
            "call_type": "_arealtime",
            "messages": realtime_messages,
        },
    )
    result = _get_messages_for_spend_logs_payload(payload)
    parsed = json.loads(result)
    assert len(parsed) == 2
    assert parsed[0]["role"] == "system"
    assert parsed[0]["content"] == "You are a helpful assistant."
    assert parsed[1]["role"] == "user"
    assert parsed[1]["content"] == "What is the weather today?"


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_get_messages_for_spend_logs_strips_null_bytes(mock_should_store):
    """Regression for PostgreSQL 22P05: NUL bytes must be stripped from messages."""
    mock_should_store.return_value = True
    payload = cast(
        StandardLoggingPayload,
        {
            "call_type": "_arealtime",
            "messages": [{"role": "user", "content": "hello\x00world"}],
        },
    )
    result = _get_messages_for_spend_logs_payload(payload)
    assert "\\u0000" not in result
    parsed = json.loads(result)
    assert parsed[0]["content"] == "helloworld"


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_get_messages_for_spend_logs_realtime_empty_when_disabled(mock_should_store):
    """
    Test that _get_messages_for_spend_logs_payload returns '{}' for realtime calls
    when store_prompts_in_spend_logs is False.
    """
    mock_should_store.return_value = False
    payload = cast(
        StandardLoggingPayload,
        {
            "call_type": "_arealtime",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    result = _get_messages_for_spend_logs_payload(payload)
    assert result == "{}"


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_get_messages_for_spend_logs_non_realtime_returns_empty(mock_should_store):
    """
    Test that _get_messages_for_spend_logs_payload returns '{}' for non-realtime
    calls even when store_prompts_in_spend_logs is True.
    """
    mock_should_store.return_value = True
    payload = cast(
        StandardLoggingPayload,
        {
            "call_type": "acompletion",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    result = _get_messages_for_spend_logs_payload(payload)
    assert result == "{}"


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_get_response_for_spend_logs_payload_truncates_large_base64(mock_should_store):
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    mock_should_store.return_value = True
    large_text = "A" * (MAX_STRING_LENGTH_PROMPT_IN_DB + 500)
    payload = cast(
        StandardLoggingPayload,
        {
            "response": {
                "data": [
                    {
                        "b64_json": large_text,
                        "other_field": "value",
                    }
                ]
            }
        },
    )

    response_json = _get_response_for_spend_logs_payload(payload)
    parsed = json.loads(response_json)
    truncated_value = parsed["data"][0]["b64_json"]
    assert len(truncated_value) < len(large_text)
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in truncated_value
    assert parsed["data"][0]["other_field"] == "value"


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_get_response_for_spend_logs_payload_strips_null_bytes(mock_should_store):
    """Regression for PostgreSQL 22P05: NUL bytes must be stripped from response."""
    mock_should_store.return_value = True
    payload = cast(
        StandardLoggingPayload,
        {"response": {"content": "answer\x00here"}},
    )
    response_json = _get_response_for_spend_logs_payload(payload)
    assert "\\u0000" not in response_json
    assert json.loads(response_json)["content"] == "answerhere"


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_get_response_for_spend_logs_payload_truncates_large_embedding(
    mock_should_store,
):
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    mock_should_store.return_value = True
    embedding_values = [round(i * 0.0001, 6) for i in range(MAX_STRING_LENGTH_PROMPT_IN_DB + 500)]
    large_embedding = json.dumps(embedding_values)
    payload = cast(
        StandardLoggingPayload,
        {
            "response": {
                "data": [
                    {
                        "embedding": large_embedding,
                        "other_field": "value",
                    }
                ]
            }
        },
    )

    response_json = _get_response_for_spend_logs_payload(payload)
    parsed = json.loads(response_json)
    truncated_value = parsed["data"][0]["embedding"]

    assert isinstance(truncated_value, str)
    assert len(truncated_value) < len(large_embedding)
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in truncated_value
    assert parsed["data"][0]["other_field"] == "value"


def test_truncation_includes_db_safeguard_note():
    """
    Test that truncated content includes the DB safeguard note explaining
    that full data is available in OTEL/other logging integrations.
    """
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    large_error = "Error: " + "x" * (MAX_STRING_LENGTH_PROMPT_IN_DB + 1000)
    request_body = {"error_trace": large_error}
    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)

    truncated = sanitized["error_trace"]
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in truncated
    assert LITELLM_TRUNCATION_DB_SAFEGUARD_NOTE in truncated
    assert "DB storage safeguard" in truncated
    assert (
        "logging callbacks" in truncated.lower()
        or "logging integrations" in truncated.lower()
        or "logging callbacks" in truncated
    )


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_response_truncation_logs_info_message(mock_should_store):
    """
    Test that when response is truncated before DB storage, an info log is emitted
    noting that full data is available in OTEL/other integrations.
    """
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    mock_should_store.return_value = True
    large_text = "B" * (MAX_STRING_LENGTH_PROMPT_IN_DB + 500)
    payload = cast(
        StandardLoggingPayload,
        {"response": {"data": [{"content": large_text}]}},
    )

    with patch("litellm.proxy.spend_tracking.spend_tracking_utils.verbose_proxy_logger") as mock_logger:
        _get_response_for_spend_logs_payload(payload)
        mock_logger.info.assert_called_once()
        log_msg = mock_logger.info.call_args[0][0]
        assert "response was truncated" in log_msg


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_request_body_truncation_logs_info_message(mock_should_store):
    """
    Test that when request body is truncated before DB storage, an info log is emitted.
    """
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    mock_should_store.return_value = True
    large_prompt = "C" * (MAX_STRING_LENGTH_PROMPT_IN_DB + 500)
    litellm_params = {"proxy_server_request": {"body": {"messages": [{"role": "user", "content": large_prompt}]}}}

    with patch("litellm.proxy.spend_tracking.spend_tracking_utils.verbose_proxy_logger") as mock_logger:
        _get_proxy_server_request_for_spend_logs_payload(metadata={}, litellm_params=litellm_params, kwargs={})
        mock_logger.info.assert_called_once()
        log_msg = mock_logger.info.call_args[0][0]
        assert "request body was truncated" in log_msg


def test_safe_dumps_handles_circular_references():
    """Test that safe_dumps can handle circular references without raising exceptions"""

    # Create a circular reference
    obj1 = {"name": "obj1"}
    obj2 = {"name": "obj2", "ref": obj1}
    obj1["ref"] = obj2  # This creates a circular reference

    # This should not raise an exception
    result = safe_dumps(obj1)

    # Should be a valid JSON string
    assert isinstance(result, str)

    # Should contain placeholder for circular reference
    assert "CircularReference Detected" in result

    # Should be parseable as JSON
    parsed = json.loads(result)
    assert parsed["name"] == "obj1"
    assert parsed["ref"]["name"] == "obj2"


def test_safe_dumps_normal_objects():
    """Test that safe_dumps works correctly with normal objects"""

    normal_obj = {
        "string": "test",
        "number": 42,
        "boolean": True,
        "null": None,
        "list": [1, 2, 3],
        "nested": {"key": "value"},
    }

    result = safe_dumps(normal_obj)

    # Should be a valid JSON string that can be parsed
    assert isinstance(result, str)
    parsed = json.loads(result)
    assert parsed == normal_obj


def test_safe_dumps_complex_metadata_like_object():
    """Test with a complex metadata-like object similar to what caused the issue"""

    # Simulate a complex metadata object
    metadata = {
        "user_api_key": "test-key",
        "model": "gpt-4",
        "usage": {"total_tokens": 100},
        "mcp_tool_call_metadata": {
            "name": "test_tool",
            "arguments": {"param": "value"},
        },
    }

    # Add a potential circular reference
    usage_detail = {"parent_metadata": metadata}
    metadata["usage"]["detail"] = usage_detail

    # This should not raise an exception
    result = safe_dumps(metadata)

    # Should be a valid JSON string
    assert isinstance(result, str)

    # Should be parseable as JSON
    parsed = json.loads(result)
    assert parsed["user_api_key"] == "test-key"
    assert parsed["model"] == "gpt-4"


_RAW_MODEL_WITH_PROMPT: Final = "opus-4.6 Please summarize my medical records\nPatient has diabetes"


_BEDROCK_INFERENCE_PROFILE_ARN: Final = (
    "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/claude-sonnet-4-5"
)
_OVERLONG_MODEL: Final = "m" * (MAX_SPEND_LOG_MODEL_NAME_LENGTH + 1)


@pytest.mark.parametrize(
    ("requested_model", "failure", "expected_model"),
    [
        (
            _RAW_MODEL_WITH_PROMPT,
            ProxyModelNotFoundError(route="acompletion", model_name=_RAW_MODEL_WITH_PROMPT),
            UNKNOWN_MODEL_SPEND_LOG_MODEL,
        ),
        (
            _RAW_MODEL_WITH_PROMPT,
            ValueError("Upstream passthrough request failed with status 404"),
            UNKNOWN_MODEL_SPEND_LOG_MODEL,
        ),
        (_OVERLONG_MODEL, ValueError("provider timed out"), UNKNOWN_MODEL_SPEND_LOG_MODEL),
        (
            "gpt-5.2",
            ProxyModelNotFoundError(route="acompletion", model_name="gpt-5.2"),
            UNKNOWN_MODEL_SPEND_LOG_MODEL,
        ),
        ("gpt-5.2", ValueError("provider timed out"), "gpt-5.2"),
        (_BEDROCK_INFERENCE_PROFILE_ARN, ValueError("provider timed out"), _BEDROCK_INFERENCE_PROFILE_ARN),
        (
            "MCP: deepwiki-ask_question",
            ValueError("Content blocked: keyword 'confidential' detected"),
            "MCP: deepwiki-ask_question",
        ),
    ],
)
def test_get_logging_payload_replaces_rejected_or_prompt_shaped_models_with_the_placeholder(
    requested_model: str, failure: Exception, expected_model: str
):
    kwargs: Final = {
        "model": requested_model,
        "messages": [{"role": "user", "content": "hi"}],
        "call_type": "acompletion",
        "litellm_params": {"metadata": {"user_api_key": "sk-test", "status": "failure"}},
    }

    payload: Final = get_logging_payload(
        kwargs=kwargs,
        response_obj=failure,
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert payload["model"] == expected_model


@pytest.mark.parametrize("requested_model", [{"bad": "value"}, ["gpt-5.2"], 1])
def test_get_logging_payload_replaces_a_non_string_model_with_the_placeholder(
    requested_model: dict[str, str] | list[str] | int,
):
    kwargs: Final = {
        "model": requested_model,
        "messages": [{"role": "user", "content": "hi"}],
        "call_type": "acompletion",
        "litellm_params": {"metadata": {"user_api_key": "sk-test", "status": "failure"}},
    }

    payload: Final = get_logging_payload(
        kwargs=kwargs,
        response_obj=ValueError("model must be a string"),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert payload["model"] == UNKNOWN_MODEL_SPEND_LOG_MODEL


@pytest.mark.parametrize(
    ("metadata", "response_obj"),
    [
        ({"user_api_key": "sk-test"}, litellm.ModelResponse(id="chatcmpl-test", choices=[])),
        (
            {
                "user_api_key": "sk-test",
                "model_group": "team alias",
                "model_info": {"id": "team-alias-deployment"},
                "status": "failure",
            },
            ValueError("provider timed out"),
        ),
    ],
)
def test_get_logging_payload_keeps_a_whitespace_model_name_on_success_or_a_routed_failure(
    metadata: dict[str, object], response_obj: litellm.ModelResponse | Exception
):
    kwargs: Final = {
        "model": _RAW_MODEL_WITH_PROMPT,
        "messages": [{"role": "user", "content": "hi"}],
        "call_type": "acompletion",
        "litellm_params": {"metadata": metadata},
    }

    payload: Final = get_logging_payload(
        kwargs=kwargs,
        response_obj=response_obj,
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert payload["model"] == _RAW_MODEL_WITH_PROMPT


@pytest.mark.parametrize("redact_messages", [False, True])
@pytest.mark.parametrize(
    ("metadata", "expected_stored_model"),
    [
        ({"user_api_key": "sk-test", "status": "failure"}, UNKNOWN_MODEL_SPEND_LOG_MODEL),
        (
            {"user_api_key": "sk-test", "status": "failure", "model_info": {"id": "routed-deployment"}},
            _RAW_MODEL_WITH_PROMPT,
        ),
    ],
)
def test_get_logging_payload_placeholders_the_stored_request_body_model_only_when_the_row_is_placeholdered(
    monkeypatch: pytest.MonkeyPatch,
    metadata: dict[str, object],
    expected_stored_model: str,
    redact_messages: bool,
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": True})
    kwargs: Final = {
        "model": _RAW_MODEL_WITH_PROMPT,
        "call_type": "amoderation",
        "standard_callback_dynamic_params": {"turn_off_message_logging": redact_messages},
        "litellm_params": {
            "metadata": metadata,
            "proxy_server_request": {
                "url": "http://localhost:4000/v1/moderations",
                "body": {"input": "hi", "model": _RAW_MODEL_WITH_PROMPT},
            },
        },
    }

    payload: Final = get_logging_payload(
        kwargs=kwargs,
        response_obj=ValueError("Invalid value for 'model'"),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    stored_request_body: Final = json.loads(payload["proxy_server_request"])
    assert stored_request_body["model"] == expected_stored_model


@pytest.mark.parametrize(
    ("deployment_info", "expected_stored_model_group", "expected_stored_error_message"),
    [
        ({}, "", f"Invalid value for 'model' = {UNKNOWN_MODEL_SPEND_LOG_MODEL}"),
        (
            {"model_info": {"id": "routed-deployment"}},
            _RAW_MODEL_WITH_PROMPT,
            f"Invalid value for 'model' = {_RAW_MODEL_WITH_PROMPT}",
        ),
    ],
)
def test_get_logging_payload_placeholders_the_metadata_copied_into_the_stored_request_body(
    monkeypatch: pytest.MonkeyPatch,
    deployment_info: dict[str, object],
    expected_stored_model_group: str,
    expected_stored_error_message: str,
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": True})
    metadata: Final = {
        "user_api_key": "sk-test",
        "status": "failure",
        "model_group": _RAW_MODEL_WITH_PROMPT,
        "error_information": {
            "error_code": "400",
            "error_class": "BadRequestError",
            "llm_provider": "openai",
            "error_message": f"Invalid value for 'model' = {_RAW_MODEL_WITH_PROMPT}",
            "traceback": "",
        },
        **deployment_info,
    }
    kwargs: Final = {
        "model": _RAW_MODEL_WITH_PROMPT,
        "call_type": "amoderation",
        "litellm_params": {
            "metadata": metadata,
            "proxy_server_request": {
                "url": "http://localhost:4000/v1/moderations",
                "body": {"input": "hi", "model": _RAW_MODEL_WITH_PROMPT, "metadata": metadata},
            },
        },
    }

    payload: Final = get_logging_payload(
        kwargs=kwargs,
        response_obj=ValueError("Invalid value for 'model'"),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    stored_request_body: Final = json.loads(payload["proxy_server_request"])
    assert stored_request_body["metadata"]["model_group"] == expected_stored_model_group
    assert stored_request_body["metadata"]["error_information"]["error_message"] == expected_stored_error_message
    assert stored_request_body["metadata"]["user_api_key"] == REDACTED_BY_LITELM_STRING
    assert ("medical records" in payload["proxy_server_request"]) == bool(deployment_info)


_WHITESPACE_MODEL_GROUP: Final = "Broken GPT Mini"
_WHITESPACE_MODEL_GROUP_ALIAS: Final = "Broken GPT Alias"
_COOLDOWN_ERROR_MESSAGE: Final = (
    f"No deployments available for selected model. Passed model={_WHITESPACE_MODEL_GROUP}. Try again in 300 seconds"
)


def _router_serving_the_whitespace_model_group() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": _WHITESPACE_MODEL_GROUP,
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "sk-test"},
            }
        ],
        model_group_alias={_WHITESPACE_MODEL_GROUP_ALIAS: _WHITESPACE_MODEL_GROUP},
    )


def _router_serving_only_a_wildcard() -> litellm.Router:
    return litellm.Router(
        model_list=[{"model_name": "*", "litellm_params": {"model": "openai/*", "api_key": "sk-test"}}]
    )


@pytest.mark.parametrize(
    ("requested_model", "llm_router", "expected_model", "expected_model_group", "expected_error_message"),
    [
        (
            _WHITESPACE_MODEL_GROUP,
            _router_serving_the_whitespace_model_group(),
            _WHITESPACE_MODEL_GROUP,
            _WHITESPACE_MODEL_GROUP,
            _COOLDOWN_ERROR_MESSAGE,
        ),
        (
            _WHITESPACE_MODEL_GROUP_ALIAS,
            _router_serving_the_whitespace_model_group(),
            _WHITESPACE_MODEL_GROUP_ALIAS,
            _WHITESPACE_MODEL_GROUP_ALIAS,
            _COOLDOWN_ERROR_MESSAGE,
        ),
        (
            _WHITESPACE_MODEL_GROUP,
            _router_serving_only_a_wildcard(),
            UNKNOWN_MODEL_SPEND_LOG_MODEL,
            "",
            _COOLDOWN_ERROR_MESSAGE.replace(_WHITESPACE_MODEL_GROUP, UNKNOWN_MODEL_SPEND_LOG_MODEL),
        ),
        (
            _WHITESPACE_MODEL_GROUP,
            None,
            UNKNOWN_MODEL_SPEND_LOG_MODEL,
            "",
            _COOLDOWN_ERROR_MESSAGE.replace(_WHITESPACE_MODEL_GROUP, UNKNOWN_MODEL_SPEND_LOG_MODEL),
        ),
    ],
)
def test_get_logging_payload_keeps_a_configured_whitespace_model_group_that_failed_before_a_deployment_was_picked(
    requested_model: str,
    llm_router: litellm.Router | None,
    expected_model: str,
    expected_model_group: str,
    expected_error_message: str,
):
    kwargs: Final = {
        "model": requested_model,
        "messages": [{"role": "user", "content": "hi"}],
        "call_type": "acompletion",
        "litellm_params": {
            "metadata": {
                "user_api_key": "sk-test",
                "model_group": requested_model,
                "status": "failure",
                "error_information": {"error_message": _COOLDOWN_ERROR_MESSAGE, "error_class": "RateLimitError"},
            }
        },
    }

    payload: Final = get_logging_payload(
        kwargs=kwargs,
        response_obj=litellm.RateLimitError(message=_COOLDOWN_ERROR_MESSAGE, model=requested_model, llm_provider=""),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
        llm_router=llm_router,
    )

    persisted_error: Final = json.loads(payload["metadata"])["error_information"]
    assert (payload["model"], payload["model_group"], persisted_error["error_message"]) == (
        expected_model,
        expected_model_group,
        expected_error_message,
    )


def _openai_invalid_model_error_message(model: str) -> str:
    body: Final = {
        "error": {
            "message": f"Invalid value for 'model' = {model}. Please check the OpenAI documentation and try again.",
            "type": "invalid_request_error",
            "param": "model",
            "code": None,
        }
    }
    return f"Error code: 400 - {body}"


@pytest.mark.parametrize("store_prompts", [True, False], ids=["prompts-stored", "prompts-not-stored"])
def test_get_logging_payload_persists_no_raw_model_for_a_prompt_shaped_moderation_rejected_by_the_provider(
    monkeypatch: pytest.MonkeyPatch, store_prompts: bool
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": store_prompts})
    provider_rejection: Final = litellm.BadRequestError(
        message=_openai_invalid_model_error_message(_RAW_MODEL_WITH_PROMPT),
        model=_RAW_MODEL_WITH_PROMPT,
        llm_provider="openai",
    )
    error_information: Final = sanitize_error_information_for_spend_logs(
        StandardLoggingPayloadSetup.get_error_information(
            original_exception=provider_rejection,
            traceback_str=(
                f"Traceback (most recent call last):\n  ...\nlitellm.exceptions.BadRequestError: {provider_rejection}"
            ),
        ),
        original_exception=provider_rejection,
    )
    kwargs: Final = {
        "model": _RAW_MODEL_WITH_PROMPT,
        "input": "hi",
        "call_type": "",
        "litellm_params": {
            "metadata": {
                "user_api_key": "sk-test",
                "model_group": _RAW_MODEL_WITH_PROMPT,
                "status": "failure",
                "error_information": error_information,
            }
        },
    }

    payload: Final = get_logging_payload(
        kwargs=kwargs,
        response_obj=provider_rejection,
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    persisted_error: Final = json.loads(payload["metadata"])["error_information"]
    scrubbed_message: Final = (
        f"litellm.BadRequestError: {_openai_invalid_model_error_message(UNKNOWN_MODEL_SPEND_LOG_MODEL)}"
    )
    assert (payload["model"], payload["model_group"]) == (UNKNOWN_MODEL_SPEND_LOG_MODEL, "")
    assert persisted_error["error_message"] == (scrubbed_message if store_prompts else REDACTED_BY_LITELLM)
    assert (scrubbed_message in persisted_error["traceback"]) == store_prompts
    assert "medical records" not in payload["metadata"]


_TRUNCATION_MARKER_TEXT: Final = (
    f"... ({LITELLM_TRUNCATED_PAYLOAD_FIELD} skipped 10 chars. {LITELLM_TRUNCATION_DB_SAFEGUARD_NOTE}) ..."
)


@pytest.mark.parametrize(
    ("error_text", "expected"),
    [
        (f"Invalid model {_RAW_MODEL_WITH_PROMPT}", f"Invalid model {UNKNOWN_MODEL_SPEND_LOG_MODEL}"),
        (
            f"OpenAIException - {{'message': {_RAW_MODEL_WITH_PROMPT!r}}}",
            f"OpenAIException - {{'message': '{UNKNOWN_MODEL_SPEND_LOG_MODEL}'}}",
        ),
        (
            (
                f"Invalid model {_RAW_MODEL_WITH_PROMPT[:20]}{_TRUNCATION_MARKER_TEXT}"
                f"{_RAW_MODEL_WITH_PROMPT[30:]} rejected"
            ),
            (
                f"Invalid model {UNKNOWN_MODEL_SPEND_LOG_MODEL}{_TRUNCATION_MARKER_TEXT}"
                f"{UNKNOWN_MODEL_SPEND_LOG_MODEL} rejected"
            ),
        ),
    ],
)
def test_scrub_raw_model_from_error_information_covers_literal_escaped_and_truncation_split_spellings(
    error_text: str, expected: str
):
    scrubbed: Final = _scrub_raw_model_from_error_information(
        cast(
            StandardLoggingPayloadErrorInformation,
            {"error_message": error_text, "traceback": error_text, "error_class": "BadRequestError"},
        ),
        _RAW_MODEL_WITH_PROMPT,
    )

    assert scrubbed == {"error_message": expected, "traceback": expected, "error_class": "BadRequestError"}


@patch("litellm.proxy.proxy_server.master_key", None)
@patch("litellm.proxy.proxy_server.general_settings", {})
def test_get_logging_payload_api_key_preserved_when_standard_logging_payload_is_none():
    """
    Critical - Product incident was caused by this bug.

    Test that api_key is NOT set to empty string when standard_logging_payload is None.

    This is a regression test for a bug where:
    - On failed requests (bad request errors), standard_logging_payload is None
    - The else block was incorrectly setting api_key = ""
    - This caused empty api_key in DailyUserSpend table despite SpendLogs having the correct key

    Expected behavior:
    - api_key from metadata should be extracted and hashed
    - Even when standard_logging_payload is None, the api_key should be preserved
    - The returned payload should have the hashed api_key, not empty string
    """
    # Setup: Simulate a failed request scenario
    test_api_key = "sk-WLi4iRn4JmbVlTaYw12IOA"

    # Create kwargs similar to what's passed during a bad request error
    kwargs = {
        "model": "openai/gpt-4.1",
        "messages": [{"role": "user", "content": "Hello"}],
        "call_type": "acompletion",
        "litellm_params": {
            "metadata": {
                "user_api_key": test_api_key,  # This is the key that should be preserved
                "user_api_key_user_id": "test_user",
                "user_api_key_team_id": "test_team",
            }
        },
        # Note: No 'standard_logging_object' in kwargs - simulating failure case
    }

    # Create a mock error response (bad request)
    response_obj = Exception("BadRequestError: Invalid parameter 'usersss'")

    # Create timestamps
    start_time = datetime.datetime.now(timezone.utc)
    end_time = datetime.datetime.now(timezone.utc)

    # Call get_logging_payload
    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=response_obj,
        start_time=start_time,
        end_time=end_time,
    )

    # CRITICAL ASSERTION: api_key should NOT be empty string
    assert payload["api_key"] != "", (
        "BUG: api_key is empty! When standard_logging_payload is None, "
        "the api_key from metadata should be preserved and hashed."
    )

    # The api_key should be hashed (not the raw key)
    assert payload["api_key"] != test_api_key, "api_key should be hashed, not the raw key"

    # The api_key should be a valid hash (64 character hex string for SHA256)
    assert len(payload["api_key"]) == 64, f"Expected 64 character hash, got {len(payload['api_key'])} characters"

    # Verify other fields are set correctly
    assert payload["model"] == "openai/gpt-4.1"
    assert payload["user"] == "test_user"


@pytest.mark.asyncio
@patch("litellm.proxy.proxy_server.master_key", "sk-master-key")
@patch("litellm.proxy.proxy_server.general_settings", {})
async def test_api_key_preserved_through_failure_hook_to_database():
    """
    CRITICAL E2E TEST: Validates the COMPLETE code path from failure hook to database.

    This is THE comprehensive test that protects against the production incident.
    It tests the EXACT flow that caused the bug:

    1. async_post_call_failure_hook is called with api_key in UserAPIKeyAuth
    2. Failure hook calls update_database with the token parameter
    3. update_database calls get_logging_payload to create payload
    4. BUG WAS HERE: get_logging_payload set api_key = "" when standard_logging_payload was None
    5. Empty api_key was written to DailyUserSpend table

    This test validates the ENTIRE flow to ensure the bug cannot regress.
    If this test fails in CI/CD, the build MUST fail.
    """
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.utils import hash_token

    # Setup
    test_api_key = "sk-test-critical-e2e-key"
    hashed_key = hash_token(test_api_key)

    # Track what payload gets created
    captured_payloads = []

    async def mock_update_database(
        token,
        response_cost,
        user_id,
        end_user_id,
        team_id,
        kwargs,
        completion_response,
        start_time,
        end_time,
        org_id,
        project_id=None,
    ):
        """Mock update_database and capture the payload it creates"""
        from litellm.proxy.spend_tracking.spend_tracking_utils import (
            get_logging_payload,
        )

        # Call get_logging_payload EXACTLY as update_database does
        payload = get_logging_payload(
            kwargs=kwargs,
            response_obj=completion_response,
            start_time=start_time,
            end_time=end_time,
        )

        captured_payloads.append(
            {
                "token": token,
                "payload": payload,
            }
        )

    # Mock dependencies
    mock_db_writer = MagicMock()
    mock_db_writer.update_database = AsyncMock(side_effect=mock_update_database)

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.db_spend_update_writer = mock_db_writer

    # Create UserAPIKeyAuth (what the failure hook receives)
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hashed_key,
        user_id="test_user",
        team_id="test_team",
        max_budget=None,
        spend=0.0,
        key_alias="test-key",
        budget_reset_at=None,
        user_email=None,
        org_id="test_org",
        team_alias=None,
        end_user_id=None,
        request_route="/chat/completions",
        metadata={},
    )

    # Request data with bad parameter (triggers failure)
    request_data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "test"}],
        "invalid_param": "causes_400_error",  # BAD PARAMETER
        "litellm_params": {
            "metadata": {
                "user_api_key": hashed_key,
                "user_api_key_user_id": "test_user",
                "user_api_key_team_id": "test_team",
            }
        },
    }

    exception = Exception("BadRequestError: Invalid parameter 'invalid_param'")

    # Execute the ACTUAL failure hook code path
    logger = ProxyDBLogger()

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging_obj):
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=exception,
            user_api_key_dict=user_api_key_dict,
            traceback_str=None,
        )

        await asyncio.sleep(0.1)  # Wait for async operations

    # =========================================================================
    # CRITICAL ASSERTIONS - If ANY fail, the production bug has regressed!
    # =========================================================================

    assert len(captured_payloads) == 1, "update_database should be called once"

    data = captured_payloads[0]
    payload = data["payload"]
    payload_api_key = payload.get("api_key")

    # THE CRITICAL ASSERTION - This would fail with the original bug!
    assert payload_api_key != "", (
        "🚨 CRITICAL BUG: payload['api_key'] is empty! "
        "This is the EXACT production incident bug. "
        "get_logging_payload() is setting api_key = '' when "
        "standard_logging_payload is None (failure case)."
    )

    assert payload_api_key is not None, "🚨 CRITICAL: payload['api_key'] is None!"

    assert payload_api_key == hashed_key, f"🚨 CRITICAL: Expected api_key={hashed_key}, got {payload_api_key}"

    # Verify token parameter matches
    assert data["token"] == hashed_key, f"Token parameter should be {hashed_key}"

    # Verify other fields
    assert payload.get("model") == "gpt-3.5-turbo"
    assert payload.get("user") == "test_user"


@patch("litellm.proxy.proxy_server.master_key", None)
@patch("litellm.proxy.proxy_server.general_settings", {})
def test_get_logging_payload_includes_agent_id_from_kwargs():
    """
    Test that get_logging_payload extracts agent_id from kwargs and includes it in the payload.
    """
    test_agent_id = "agent-uuid-12345"

    kwargs = {
        "model": "a2a_agent/test-agent",
        "custom_llm_provider": "a2a_agent",
        "agent_id": test_agent_id,
        "litellm_params": {
            "metadata": {
                "user_api_key": "sk-test-key",
            }
        },
    }

    response_obj = {
        "id": "test-response-123",
        "jsonrpc": "2.0",
        "result": {"status": "completed"},
    }

    start_time = datetime.datetime.now(timezone.utc)
    end_time = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=response_obj,
        start_time=start_time,
        end_time=end_time,
    )

    assert payload["agent_id"] == test_agent_id, f"Expected agent_id '{test_agent_id}', got '{payload.get('agent_id')}'"


def test_get_logging_payload_populates_litellm_call_id_alongside_provider_request_id():
    """
    LIT-6302: request_id stays the provider response id, so clients holding the
    x-litellm-call-id header value could never find their row. The payload now
    also carries litellm_call_id as its own column for lookups by either id.
    """
    call_id = "b980eea9-5cd9-4099-93cd-8291e46c76fd"

    payload = get_logging_payload(
        kwargs={
            "model": "gpt-4o-mini",
            "litellm_call_id": call_id,
            "litellm_params": {"metadata": {"user_api_key": "test-key"}},
        },
        response_obj=litellm.ModelResponse(
            id="chatcmpl-provider-id",
            choices=[],
            usage=litellm.Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        ),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert payload["request_id"] == "chatcmpl-provider-id"
    assert payload["litellm_call_id"] == call_id


@patch("litellm.proxy.proxy_server.master_key", None)
@patch("litellm.proxy.proxy_server.general_settings", {})
def test_get_logging_payload_includes_overhead_in_spend_logs_metadata():
    """
    Test that get_logging_payload extracts litellm_overhead_time_ms from hidden_params
    and stores it in spend_logs_metadata within the metadata JSON.
    """
    test_overhead_ms = 123.45

    # Create StandardLoggingPayload with hidden_params containing overhead
    standard_logging_payload = StandardLoggingPayload(
        id="test-id-123",
        call_type="completion",
        stream=False,
        response_cost=0.001,
        status="success",
        total_tokens=100,
        prompt_tokens=50,
        completion_tokens=50,
        startTime=1234567890.0,
        endTime=1234567891.0,
        completionStartTime=None,
        model_map_information=StandardLoggingModelInformation(model_map_key="gpt-3.5-turbo", model_map_value=None),
        model="gpt-3.5-turbo",
        model_id="model-123",
        model_group="openai",
        custom_llm_provider="openai",
        api_base="https://api.openai.com",
        metadata=StandardLoggingMetadata(
            user_api_key_hash="test_hash",
            user_api_key_alias=None,
            user_api_key_team_id=None,
            user_api_key_org_id=None,
            user_api_key_user_id=None,
            user_api_key_team_alias=None,
            spend_logs_metadata=None,
            requester_ip_address=None,
            requester_metadata=None,
            user_api_key_end_user_id=None,
        ),
        cache_hit=False,
        cache_key=None,
        saved_cache_cost=0.0,
        request_tags=[],
        end_user=None,
        requester_ip_address=None,
        messages=[],
        response={},
        error_str=None,
        model_parameters={},
        hidden_params=StandardLoggingHiddenParams(
            model_id="model-123",
            cache_key=None,
            api_base="https://api.openai.com",
            response_cost="0.001",
            litellm_overhead_time_ms=test_overhead_ms,
            additional_headers=None,
            batch_models=None,
            litellm_model_name=None,
            usage_object=None,
        ),
    )

    kwargs = {
        "model": "gpt-3.5-turbo",
        "litellm_params": {
            "metadata": {
                "user_api_key": "sk-test-key",
            }
        },
        "standard_logging_object": standard_logging_payload,
    }

    response_obj = {
        "id": "test-response-123",
        "choices": [{"message": {"content": "Hello!"}}],
        "usage": {
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
        },
    }

    start_time = datetime.datetime.now(timezone.utc)
    end_time = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=response_obj,
        start_time=start_time,
        end_time=end_time,
    )

    # Parse the metadata JSON string
    metadata_json = payload.get("metadata")
    assert metadata_json is not None, "metadata should not be None"

    metadata = json.loads(metadata_json)

    # Verify overhead is stored directly in metadata
    assert metadata.get("litellm_overhead_time_ms") == test_overhead_ms, (
        f"Expected overhead '{test_overhead_ms}', got '{metadata.get('litellm_overhead_time_ms')}'"
    )


@patch("litellm.proxy.proxy_server.master_key", None)
@patch("litellm.proxy.proxy_server.general_settings", {})
def test_get_logging_payload_strips_null_bytes_from_request_tags():
    """Regression for PostgreSQL 22P05: NUL bytes must be stripped from request_tags."""
    kwargs = {
        "model": "gpt-3.5-turbo",
        "litellm_params": {
            "metadata": {
                "user_api_key": "sk-test-key",
                "tags": ["clean-tag", "bad\x00tag"],
            }
        },
    }

    start_time = datetime.datetime.now(timezone.utc)
    end_time = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj={},
        start_time=start_time,
        end_time=end_time,
    )

    request_tags = payload.get("request_tags")
    assert request_tags is not None
    assert "\\u0000" not in request_tags
    assert json.loads(request_tags) == ["clean-tag", "badtag"]


@patch("litellm.proxy.proxy_server.master_key", None)
@patch("litellm.proxy.proxy_server.general_settings", {})
def test_get_logging_payload_handles_missing_overhead_gracefully():
    """
    Test that get_logging_payload handles missing overhead gracefully
    (backward compatibility - when overhead is not present, it should not break).
    """
    # Create StandardLoggingPayload WITHOUT overhead in hidden_params
    standard_logging_payload = StandardLoggingPayload(
        id="test-id-456",
        call_type="completion",
        stream=False,
        response_cost=0.001,
        status="success",
        total_tokens=100,
        prompt_tokens=50,
        completion_tokens=50,
        startTime=1234567890.0,
        endTime=1234567891.0,
        completionStartTime=None,
        model_map_information=StandardLoggingModelInformation(model_map_key="gpt-3.5-turbo", model_map_value=None),
        model="gpt-3.5-turbo",
        model_id="model-123",
        model_group="openai",
        custom_llm_provider="openai",
        api_base="https://api.openai.com",
        metadata=StandardLoggingMetadata(
            user_api_key_hash="test_hash",
            user_api_key_alias=None,
            user_api_key_team_id=None,
            user_api_key_org_id=None,
            user_api_key_user_id=None,
            user_api_key_team_alias=None,
            spend_logs_metadata=None,
            requester_ip_address=None,
            requester_metadata=None,
            user_api_key_end_user_id=None,
        ),
        cache_hit=False,
        cache_key=None,
        saved_cache_cost=0.0,
        request_tags=[],
        end_user=None,
        requester_ip_address=None,
        messages=[],
        response={},
        error_str=None,
        model_parameters={},
        hidden_params=StandardLoggingHiddenParams(
            model_id="model-123",
            cache_key=None,
            api_base="https://api.openai.com",
            response_cost="0.001",
            litellm_overhead_time_ms=None,  # No overhead
            additional_headers=None,
            batch_models=None,
            litellm_model_name=None,
            usage_object=None,
        ),
    )

    kwargs = {
        "model": "gpt-3.5-turbo",
        "litellm_params": {
            "metadata": {
                "user_api_key": "sk-test-key",
            }
        },
        "standard_logging_object": standard_logging_payload,
    }

    response_obj = {
        "id": "test-response-456",
        "choices": [{"message": {"content": "Hello!"}}],
        "usage": {
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
        },
    }

    start_time = datetime.datetime.now(timezone.utc)
    end_time = datetime.datetime.now(timezone.utc)

    # Should not raise an exception
    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=response_obj,
        start_time=start_time,
        end_time=end_time,
    )

    # Parse the metadata JSON string
    metadata_json = payload.get("metadata")
    assert metadata_json is not None, "metadata should not be None"

    metadata = json.loads(metadata_json)

    # When overhead is None, litellm_overhead_time_ms should be None or not present
    assert metadata.get("litellm_overhead_time_ms") is None, (
        "litellm_overhead_time_ms should be None when overhead is not provided"
    )


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_spend_logs_redacts_request_and_response_when_turn_off_message_logging_enabled(
    mock_should_store,
):
    """
    Test that both request body and response are redacted when turn_off_message_logging is enabled.
    """
    mock_should_store.return_value = True

    # Test request redaction
    litellm_params = {
        "proxy_server_request": {
            "body": {
                "messages": [{"role": "user", "content": "secret message"}],
                "model": "gpt-4",
            }
        }
    }
    metadata = {}
    kwargs = {
        "litellm_params": litellm_params,
        "standard_callback_dynamic_params": {
            "turn_off_message_logging": True,
        },
    }

    request_result = _get_proxy_server_request_for_spend_logs_payload(
        metadata=metadata, litellm_params=litellm_params, kwargs=kwargs
    )

    parsed_request = json.loads(request_result)
    assert parsed_request["messages"] == [{"role": "user", "content": "redacted-by-litellm"}]
    assert parsed_request["model"] == "gpt-4"

    # Test response redaction - use dict response to verify redaction
    response_dict = {
        "id": "test-id",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "secret response"},
            }
        ],
        "model": "gpt-4",
    }
    payload = cast(
        StandardLoggingPayload,
        {"response": response_dict},
    )

    response_result = _get_response_for_spend_logs_payload(payload=payload, kwargs=kwargs)

    # When redaction is enabled and response is a dict (not ModelResponse),
    # perform_redaction redacts content in-place within the choices structure
    parsed_response = json.loads(response_result)
    assert parsed_response["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert parsed_response["choices"][0]["message"]["role"] == "assistant"


@patch("litellm.secret_managers.main.get_secret_bool")
def test_should_store_prompts_and_responses_in_spend_logs_case_insensitive_string(
    mock_get_secret_bool,
):
    """
    Test that should_store_prompts_and_responses_in_spend_logs handles
    case-insensitive string values for store_prompts_in_spend_logs in general_settings.
    """
    # Test case-insensitive string "true" variations
    for true_value in ["true", "TRUE", "True", "TrUe"]:
        with patch(
            "litellm.proxy.proxy_server.general_settings",
            {"store_prompts_in_spend_logs": true_value},
        ):
            mock_get_secret_bool.return_value = False  # Ensure env var is False
            result = should_store_prompts_and_responses_in_spend_logs()
            assert result is True, f"Expected True for '{true_value}', got {result}"

    # Test boolean True
    with patch(
        "litellm.proxy.proxy_server.general_settings",
        {"store_prompts_in_spend_logs": True},
    ):
        mock_get_secret_bool.return_value = False
        result = should_store_prompts_and_responses_in_spend_logs()
        assert result is True, f"Expected True for boolean True, got {result}"

    # Test that non-true values fall back to environment variable
    for false_value in [False, None, "false", "FALSE", "False", "anything"]:
        with patch(
            "litellm.proxy.proxy_server.general_settings",
            {"store_prompts_in_spend_logs": false_value},
        ):
            # When env var is True, should return True
            mock_get_secret_bool.return_value = True
            result = should_store_prompts_and_responses_in_spend_logs()
            assert result is True, f"Expected True (from env var) for '{false_value}', got {result}"

            # When env var is False, should return False
            mock_get_secret_bool.return_value = False
            result = should_store_prompts_and_responses_in_spend_logs()
            assert result is False, f"Expected False (from env var) for '{false_value}', got {result}"

    # Test when general_settings doesn't have the key at all
    with patch("litellm.proxy.proxy_server.general_settings", {}):
        mock_get_secret_bool.return_value = True
        result = should_store_prompts_and_responses_in_spend_logs()
        assert result is True, "Expected True (from env var) when key missing, got False"

        mock_get_secret_bool.return_value = False
        result = should_store_prompts_and_responses_in_spend_logs()
        assert result is False, "Expected False (from env var) when key missing, got True"


def test_get_spend_logs_metadata_guardrail_info_fallback_from_metadata():
    """
    When standard_logging_payload is None (e.g. guardrail blocks before LLM call),
    guardrail_information should fall back to reading from metadata's
    standard_logging_guardrail_information field.
    """
    guardrail_info = [
        {
            "guardrail_name": "content_filter",
            "guardrail_provider": "litellm",
            "guardrail_mode": "pre_call",
            "guardrail_status": "guardrail_intervened",
            "guardrail_response": "Content blocked",
        }
    ]
    metadata = {
        "user_api_key": "test-key",
        "standard_logging_guardrail_information": guardrail_info,
    }

    result = _get_spend_logs_metadata(
        metadata=metadata,
        guardrail_information=None,
    )
    # When guardrail_information param is None, should NOT fall back
    # (the caller is responsible for passing it)
    assert result["guardrail_information"] is None


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_guardrail_information_redacts_all_prompt_carrying_fields_when_flag_false(
    mock_should_store,
):
    """
    match_details and classification are declared as structured metadata but
    in-tree writers (litellm_content_filter, block_code_execution) inline
    raw prompt content into them, so they leak the same way
    guardrail_request/guardrail_response do. Redaction must cover all four.
    """
    mock_should_store.return_value = False
    guardrail_info = [
        {
            "guardrail_name": "demo-echo-guard",
            "guardrail_status": "success",
            "guardrail_request": {"messages": [{"role": "user", "content": "hi"}]},
            "guardrail_response": {"evaluated_input": "hi"},
            "match_details": [{"type": "pattern", "snippet": "hi", "action_taken": "log"}],
            "classification": {"intent": "x", "evidence": [{"match": "hi"}]},
            "guardrail_action": "NONE",
        }
    ]

    result = _sanitize_guardrail_information_for_spend_logs(guardrail_info)

    assert result is not None
    entry = result[0]
    assert entry["guardrail_request"] == REDACTED_BY_LITELM_STRING
    assert entry["guardrail_response"] == REDACTED_BY_LITELM_STRING
    assert entry["match_details"] == REDACTED_BY_LITELM_STRING
    assert entry["classification"] == REDACTED_BY_LITELM_STRING
    assert entry["guardrail_name"] == "demo-echo-guard"
    assert entry["guardrail_status"] == "success"
    assert entry["guardrail_action"] == "NONE"


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_guardrail_information_redacts_prompt_fields_when_flag_false(
    mock_should_store,
):
    """
    LIT-4314 Issue A regression: with store_prompts_in_spend_logs=False,
    guardrail_request and guardrail_response must be redacted before they
    land in LiteLLM_SpendLogs.metadata, while every other field on the
    entry is preserved bit-for-bit.
    """
    mock_should_store.return_value = False
    guardrail_info = [
        {
            "guardrail_name": "demo-echo-guard",
            "guardrail_provider": "custom",
            "guardrail_mode": "pre_call",
            "guardrail_status": "success",
            "guardrail_request": {
                "messages": [{"role": "user", "content": "Say hi in 3 words"}],
            },
            "guardrail_response": {
                "evaluated_input": "Say hi in 3 words",
                "verdict": "allow",
            },
            "start_time": 1_700_000_000.0,
            "end_time": 1_700_000_000.5,
            "duration": 0.5,
            "guardrail_id": "gd-42",
            "masked_entity_count": {"EMAIL": 1},
            "violation_categories": ["prompt_injection"],
            "risk_score": 3.5,
            "guardrail_action": "NONE",
        }
    ]

    result = _sanitize_guardrail_information_for_spend_logs(guardrail_info)

    assert result is not None
    assert len(result) == 1
    entry = result[0]
    assert entry["guardrail_request"] == REDACTED_BY_LITELM_STRING
    assert entry["guardrail_response"] == REDACTED_BY_LITELM_STRING
    assert entry["guardrail_name"] == "demo-echo-guard"
    assert entry["guardrail_provider"] == "custom"
    assert entry["guardrail_mode"] == "pre_call"
    assert entry["guardrail_status"] == "success"
    assert entry["start_time"] == 1_700_000_000.0
    assert entry["end_time"] == 1_700_000_000.5
    assert entry["duration"] == 0.5
    assert entry["guardrail_id"] == "gd-42"
    assert entry["masked_entity_count"] == {"EMAIL": 1}
    assert entry["violation_categories"] == ["prompt_injection"]
    assert entry["risk_score"] == 3.5
    assert entry["guardrail_action"] == "NONE"

    assert guardrail_info[0]["guardrail_request"] == {
        "messages": [{"role": "user", "content": "Say hi in 3 words"}],
    }
    assert guardrail_info[0]["guardrail_response"] == {
        "evaluated_input": "Say hi in 3 words",
        "verdict": "allow",
    }


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_guardrail_information_preserves_guardrail_usage_when_flag_false(
    mock_should_store,
):
    """
    LIT-5650 regression: provider-reported billable usage counters live in
    guardrail_usage, a sibling of guardrail_response, precisely so the
    default spend-log redaction cannot drop them. The response blob (which
    also embeds a usage copy) must still be redacted wholesale.
    """
    mock_should_store.return_value = False
    guardrail_info = [
        {
            "guardrail_name": "bedrock-guard",
            "guardrail_status": "guardrail_intervened",
            "guardrail_response": {
                "action": "GUARDRAIL_INTERVENED",
                "outputs": [{"text": "Sorry, the model cannot answer this question."}],
                "usage": {"topicPolicyUnits": 1, "contentPolicyUnits": 1},
            },
            "guardrail_usage": {"topicPolicyUnits": 1, "contentPolicyUnits": 1, "wordPolicyUnits": 0},
        }
    ]

    result = _sanitize_guardrail_information_for_spend_logs(guardrail_info)

    assert result is not None
    entry = result[0]
    assert entry["guardrail_response"] == REDACTED_BY_LITELM_STRING
    assert entry["guardrail_usage"] == {"topicPolicyUnits": 1, "contentPolicyUnits": 1, "wordPolicyUnits": 0}


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_guardrail_information_passthrough_when_flag_true(
    mock_should_store,
):
    """
    When store_prompts_in_spend_logs=True the sanitizer must be a no-op so
    operators who explicitly opted in still see full guardrail payloads.
    """
    mock_should_store.return_value = True
    guardrail_info = [
        {
            "guardrail_name": "content_filter",
            "guardrail_status": "success",
            "guardrail_request": {"messages": [{"role": "user", "content": "hi"}]},
            "guardrail_response": {"verdict": "allow"},
        }
    ]

    result = _sanitize_guardrail_information_for_spend_logs(guardrail_info)

    assert result == guardrail_info


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_guardrail_information_none_passthrough(mock_should_store):
    mock_should_store.return_value = False
    assert _sanitize_guardrail_information_for_spend_logs(None) is None


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_guardrail_information_normalizes_bare_dict_input(mock_should_store):
    """
    Regression: xecguard (xecguard.py:246) assigns a bare dict to
    standard_logging_object["guardrail_information"] even though the typed
    contract is Optional[List[...]]. Without defensive normalization here,
    the for-loop would iterate the dict's string keys and _redact...
    would TypeError on {**"guardrail_name"}, taking down the entire
    spend-log write via update_database's broad except.
    """
    mock_should_store.return_value = False
    bare_dict_entry = {
        "guardrail_name": "xecguard",
        "guardrail_status": "success",
        "guardrail_response": {"decision": "SAFE", "raw_prompt": "hi"},
        "start_time": 1.0,
        "end_time": 2.0,
        "duration": 1.0,
    }

    result = _sanitize_guardrail_information_for_spend_logs(bare_dict_entry)

    assert result is not None
    assert isinstance(result, list)
    assert len(result) == 1
    entry = result[0]
    assert entry["guardrail_response"] == REDACTED_BY_LITELM_STRING
    assert entry["guardrail_name"] == "xecguard"
    assert entry["guardrail_status"] == "success"
    assert entry["start_time"] == 1.0


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_guardrail_information_drops_non_dict_items_in_list(mock_should_store):
    """
    A stray non-dict item in the list (e.g. from a buggy caller that
    accidentally appends a string) should be silently skipped instead of
    crashing the spend-log write.
    """
    mock_should_store.return_value = False
    mixed_input = [
        {"guardrail_name": "x", "guardrail_response": {"leak": "hi"}},
        "not-a-dict",
        None,
    ]

    result = _sanitize_guardrail_information_for_spend_logs(mixed_input)

    assert result == [{"guardrail_name": "x", "guardrail_response": REDACTED_BY_LITELM_STRING}]


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_guardrail_information_preserves_absent_prompt_fields(mock_should_store):
    """
    Entries that never carried guardrail_request or guardrail_response must
    not gain those keys after sanitization; consumers keying on presence
    (`"guardrail_request" in entry`) would otherwise flip from absent to
    the sentinel string.
    """
    mock_should_store.return_value = False
    guardrail_info = [
        {
            "guardrail_name": "demo-echo-guard",
            "guardrail_status": "success",
            "guardrail_response": {"verdict": "allow", "evaluated_input": "hi"},
        }
    ]

    result = _sanitize_guardrail_information_for_spend_logs(guardrail_info)

    assert result is not None
    entry = result[0]
    assert "guardrail_request" not in entry
    assert entry["guardrail_response"] == REDACTED_BY_LITELM_STRING
    assert entry["guardrail_name"] == "demo-echo-guard"
    assert entry["guardrail_status"] == "success"


@patch("litellm.proxy.proxy_server.master_key", "sk-master")
@patch(
    "litellm.proxy.proxy_server.general_settings",
    {"store_prompts_in_spend_logs": False},
)
def test_get_logging_payload_redacts_guardrail_prompt_fields_when_flag_false():
    """
    End-to-end wire-in check: get_logging_payload -> _get_spend_logs_metadata
    -> sanitizer. Without the wire-in at line 139, the raw guardrail_response
    lands in payload["metadata"] verbatim.
    """
    guardrail_info = [
        {
            "guardrail_name": "demo-echo-guard",
            "guardrail_provider": "custom",
            "guardrail_status": "success",
            "guardrail_request": {"messages": [{"role": "user", "content": "secret"}]},
            "guardrail_response": {"evaluated_input": "secret"},
        }
    ]
    kwargs = {
        "model": "gpt-4o-mini",
        "litellm_call_id": "test-call-id",
        "litellm_params": {
            "metadata": {
                "user_api_key": "test-key",
                "standard_logging_guardrail_information": guardrail_info,
            },
            "proxy_server_request": {},
        },
    }

    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj={},
        start_time=datetime.datetime.now(tz=timezone.utc),
        end_time=datetime.datetime.now(tz=timezone.utc),
    )

    metadata_result = json.loads(payload["metadata"])
    stored = metadata_result["guardrail_information"][0]
    assert stored["guardrail_request"] == REDACTED_BY_LITELM_STRING
    assert stored["guardrail_response"] == REDACTED_BY_LITELM_STRING
    assert stored["guardrail_name"] == "demo-echo-guard"
    assert stored["guardrail_status"] == "success"


def test_get_logging_payload_guardrail_info_when_no_standard_logging_payload():
    """
    When a guardrail blocks a request before the LLM call, the standard_logging_object
    is not set on request_data. In this case, get_logging_payload should still include
    guardrail_information from the metadata.

    This is the bug fix for: guardrail failures not showing GuardrailViewer in the UI.
    """
    guardrail_info = [
        {
            "guardrail_name": "content_filter",
            "guardrail_provider": "litellm",
            "guardrail_mode": "pre_call",
            "guardrail_status": "guardrail_intervened",
            "guardrail_response": "Content blocked",
        }
    ]
    # Simulate request_data as it looks when a guardrail blocks before LLM call
    kwargs = {
        "model": "gpt-4",
        "litellm_call_id": "test-call-id",
        "litellm_params": {
            "metadata": {
                "user_api_key": "test-key",
                "standard_logging_guardrail_information": guardrail_info,
            },
            "proxy_server_request": {},
        },
        # No "standard_logging_object" key - this is the failure case
    }

    with patch("litellm.proxy.proxy_server.master_key", "sk-master"):
        with patch(
            "litellm.proxy.proxy_server.general_settings",
            {"store_prompts_in_spend_logs": True},
        ):
            payload = get_logging_payload(
                kwargs=kwargs,
                response_obj={},
                start_time=datetime.datetime.now(tz=timezone.utc),
                end_time=datetime.datetime.now(tz=timezone.utc),
            )

    metadata_result = json.loads(payload["metadata"])
    assert metadata_result["guardrail_information"] == guardrail_info


@patch("litellm.proxy.proxy_server.master_key", None)
@patch("litellm.proxy.proxy_server.general_settings", {})
def test_get_logging_payload_includes_retry_info_in_spend_logs_metadata():
    """
    Test that retry info (attempted_retries, max_retries) from metadata
    is included in the spend logs metadata JSON.
    """
    kwargs = {
        "model": "gpt-3.5-turbo",
        "litellm_params": {
            "metadata": {
                "user_api_key": "sk-test-key",
                "attempted_retries": 2,
                "max_retries": 3,
            }
        },
        "standard_logging_object": StandardLoggingPayload(
            id="test-retry-123",
            call_type="completion",
            stream=False,
            response_cost=0.001,
            status="success",
            total_tokens=100,
            prompt_tokens=50,
            completion_tokens=50,
            startTime=1234567890.0,
            endTime=1234567891.0,
            completionStartTime=None,
            model_map_information=StandardLoggingModelInformation(model_map_key="gpt-3.5-turbo", model_map_value=None),
            model="gpt-3.5-turbo",
            model_id="model-123",
            model_group="openai",
            custom_llm_provider="openai",
            api_base="https://api.openai.com",
            metadata=StandardLoggingMetadata(
                user_api_key_hash="test_hash",
                user_api_key_alias=None,
                user_api_key_team_id=None,
                user_api_key_org_id=None,
                user_api_key_user_id=None,
                user_api_key_team_alias=None,
                spend_logs_metadata=None,
                requester_ip_address=None,
                requester_metadata=None,
                user_api_key_end_user_id=None,
            ),
            cache_hit=False,
            cache_key=None,
            saved_cache_cost=0.0,
            request_tags=[],
            end_user=None,
            requester_ip_address=None,
            messages=[],
            response={},
            error_str=None,
            model_parameters={},
            hidden_params=StandardLoggingHiddenParams(
                model_id="model-123",
                cache_key=None,
                api_base="https://api.openai.com",
                response_cost="0.001",
                litellm_overhead_time_ms=None,
                additional_headers=None,
                batch_models=None,
                litellm_model_name=None,
                usage_object=None,
            ),
        ),
    }

    response_obj = {
        "id": "test-response-retry",
        "choices": [{"message": {"content": "Hello!"}}],
        "usage": {
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
        },
    }

    start_time = datetime.datetime.now(timezone.utc)
    end_time = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=response_obj,
        start_time=start_time,
        end_time=end_time,
    )

    metadata = json.loads(payload["metadata"])

    assert metadata.get("attempted_retries") == 2, (
        f"Expected attempted_retries=2, got {metadata.get('attempted_retries')}"
    )
    assert metadata.get("max_retries") == 3, f"Expected max_retries=3, got {metadata.get('max_retries')}"


@patch("litellm.proxy.proxy_server.master_key", None)
@patch("litellm.proxy.proxy_server.general_settings", {})
def test_get_logging_payload_handles_missing_retry_info_gracefully():
    """
    Test that retry fields are None when not present in metadata (backward compatibility).
    """
    kwargs = {
        "model": "gpt-3.5-turbo",
        "litellm_params": {
            "metadata": {
                "user_api_key": "sk-test-key",
            }
        },
        "standard_logging_object": StandardLoggingPayload(
            id="test-no-retry-456",
            call_type="completion",
            stream=False,
            response_cost=0.001,
            status="success",
            total_tokens=100,
            prompt_tokens=50,
            completion_tokens=50,
            startTime=1234567890.0,
            endTime=1234567891.0,
            completionStartTime=None,
            model_map_information=StandardLoggingModelInformation(model_map_key="gpt-3.5-turbo", model_map_value=None),
            model="gpt-3.5-turbo",
            model_id="model-123",
            model_group="openai",
            custom_llm_provider="openai",
            api_base="https://api.openai.com",
            metadata=StandardLoggingMetadata(
                user_api_key_hash="test_hash",
                user_api_key_alias=None,
                user_api_key_team_id=None,
                user_api_key_org_id=None,
                user_api_key_user_id=None,
                user_api_key_team_alias=None,
                spend_logs_metadata=None,
                requester_ip_address=None,
                requester_metadata=None,
                user_api_key_end_user_id=None,
            ),
            cache_hit=False,
            cache_key=None,
            saved_cache_cost=0.0,
            request_tags=[],
            end_user=None,
            requester_ip_address=None,
            messages=[],
            response={},
            error_str=None,
            model_parameters={},
            hidden_params=StandardLoggingHiddenParams(
                model_id="model-123",
                cache_key=None,
                api_base="https://api.openai.com",
                response_cost="0.001",
                litellm_overhead_time_ms=None,
                additional_headers=None,
                batch_models=None,
                litellm_model_name=None,
                usage_object=None,
            ),
        ),
    }

    response_obj = {
        "id": "test-response-no-retry",
        "choices": [{"message": {"content": "Hello!"}}],
        "usage": {
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
        },
    }

    start_time = datetime.datetime.now(timezone.utc)
    end_time = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=response_obj,
        start_time=start_time,
        end_time=end_time,
    )

    metadata = json.loads(payload["metadata"])

    assert metadata.get("attempted_retries") is None, "attempted_retries should be None when not provided"
    assert metadata.get("max_retries") is None, "max_retries should be None when not provided"


def test_get_request_duration_ms_normal():
    """Test that request duration is correctly computed in milliseconds."""
    start = datetime.datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime.datetime(2025, 1, 1, 0, 0, 2, 500000, tzinfo=timezone.utc)  # 2.5s later
    result = _get_request_duration_ms(start, end)
    assert result == 2500


def test_get_request_duration_ms_sub_millisecond():
    """Test that sub-millisecond durations are truncated to int."""
    start = datetime.datetime(2025, 1, 1, 0, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime.datetime(2025, 1, 1, 0, 0, 0, 500, tzinfo=timezone.utc)  # 0.5ms
    result = _get_request_duration_ms(start, end)
    assert result == 0


def test_get_request_duration_ms_zero():
    """Test that identical start and end times produce 0."""
    t = datetime.datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    result = _get_request_duration_ms(t, t)
    assert result == 0


def test_get_logging_payload_includes_request_duration_ms():
    """Test that get_logging_payload populates request_duration_ms."""
    start_time = datetime.datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    end_time = datetime.datetime(2025, 1, 1, 0, 0, 3, tzinfo=timezone.utc)  # 3s later

    kwargs = {
        "model": "gpt-4",
        "litellm_params": {"api_base": "https://api.openai.com"},
        "standard_logging_object": None,
    }
    response_obj = {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

    with (
        patch("litellm.proxy.proxy_server.master_key", None),
        patch("litellm.proxy.proxy_server.general_settings", {}),
    ):
        payload = get_logging_payload(
            kwargs=kwargs,
            response_obj=response_obj,
            start_time=start_time,
            end_time=end_time,
        )

    assert payload["request_duration_ms"] == 3000


class TestIsMasterKey:
    """Tests for _is_master_key handling None inputs without raising TypeError."""

    def test_none_api_key_returns_false(self):
        """Regression: _is_master_key(None, 'sk-master') should return False, not raise TypeError."""
        assert is_master_key(api_key=None, _master_key="sk-master-key") is False

    def test_none_master_key_returns_false(self):
        assert is_master_key(api_key="sk-some-key", _master_key=None) is False

    def test_both_none_returns_false(self):
        assert is_master_key(api_key=None, _master_key=None) is False

    def test_matching_key_returns_true(self):
        assert is_master_key(api_key="sk-master", _master_key="sk-master") is True

    def test_non_matching_key_returns_false(self):
        assert is_master_key(api_key="sk-other", _master_key="sk-master") is False

    def test_master_key_hash_is_rejected(self):
        """
        ``_is_master_key`` must not accept ``hash_token(master_key)`` as
        equivalent to the raw master key — only the raw value matches.
        """
        from litellm.proxy.utils import hash_token

        master = "sk-master-key-123"
        hashed = hash_token(master)
        assert is_master_key(api_key=hashed, _master_key=master) is False


def test_sanitize_request_body_strips_secret_fields():
    """
    secret_fields contains raw HTTP headers (including Authorization Bearer
    tokens). _sanitize_request_body_for_spend_logs_payload must strip it so
    that sensitive credentials are never persisted in the spend-logs DB.
    """
    request_body = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hi"}],
        "secret_fields": {
            "raw_headers": {
                "authorization": "Bearer sk-GjX--WwRQmiX2cvASbKf5Q",
                "content-type": "application/json",
                "host": "litellm.example.com",
            }
        },
    }
    sanitized = _sanitize_request_body_for_spend_logs_payload(request_body)

    assert "secret_fields" not in sanitized, "secret_fields must be stripped from the sanitized request body"
    assert sanitized["model"] == "gpt-4"
    assert sanitized["messages"] == [{"role": "user", "content": "hi"}]


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_proxy_server_request_payload_strips_nested_aws_credentials(mock_should_store: MagicMock) -> None:
    mock_should_store.return_value = True
    credentials: Final = {
        "aws_access_key_id": "AKIA-canary",
        "aws_secret_access_key": "secret-canary",
        "aws_session_token": "token-canary",
        "aws_web_identity_token": "wit-canary",
    }
    tool_parameters: Final = {"type": "object", "properties": {"aws_secret_access_key": {"type": "string"}}}
    litellm_params: Final = {
        "proxy_server_request": {
            "body": {
                "model": "bedrock-claude",
                "messages": [{"role": "user", "content": "hello"}],
                "fallbacks": [{"model": "bedrock-b", "aws_region_name": "us-west-2", **credentials}],
                "extra_body": {"aws_role_name": "arn:aws:iam::123456789012:role/r", **credentials},
                "tools": [{"type": "function", "function": {"name": "f", "parameters": tool_parameters}}],
                **credentials,
            }
        }
    }

    parsed: Final = json.loads(
        _get_proxy_server_request_for_spend_logs_payload(metadata={}, litellm_params=litellm_params, kwargs={})
    )

    assert "canary" not in json.dumps(parsed)
    masked: Final = dict.fromkeys(credentials, REDACTED_BY_LITELM_STRING)
    assert parsed["fallbacks"] == [{"model": "bedrock-b", "aws_region_name": "us-west-2", **masked}]
    assert parsed["extra_body"] == {"aws_role_name": "arn:aws:iam::123456789012:role/r", **masked}
    assert {name: parsed[name] for name in credentials} == masked
    assert parsed["tools"][0]["function"]["parameters"] == tool_parameters
    assert parsed["messages"] == [{"role": "user", "content": "hello"}]


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_proxy_server_request_payload_redacts_provider_credentials(mock_should_store: MagicMock) -> None:
    mock_should_store.return_value = True
    credentials: Final = {
        "azure_password": "canary-azure-password",
        "client_secret": "canary-client-secret",
        "azure_ad_token": "canary-azure-ad-token",
        "vertex_credentials": "canary-vertex-credentials",
        "s3_secret_access_key": "canary-s3-secret",
        "token": "canary-watsonx-token",
        "apikey": "canary-watsonx-apikey",
        "zen_api_key": "canary-zen-api-key",
        "gemini_api_key": "canary-gemini-api-key",
        "gigachat_access_token": "canary-gigachat-token",
        "oci_key": "canary-oci-key",
    }
    metadata: Final = {"user_api_key": "custom-auth-raw-key", "requester_ip_address": "10.0.0.1"}
    tool_parameters: Final = {"type": "object", "properties": {"client_secret": {"type": "string"}}}
    litellm_params: Final = {
        "proxy_server_request": {
            "body": {
                "model": "azure-gpt",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 10,
                "prompt_cache_key": "user-123-cache",
                "vertex_credentials": {"private_key": "canary-private-key", "client_email": "sa@example.com"},
                "extra_headers": {"Authorization": "Bearer canary-extra-header"},
                "tools": [
                    {"type": "function", "function": {"name": "f", "parameters": tool_parameters}},
                    {
                        "type": "mcp",
                        "server_url": "https://mcp.example.com",
                        "headers": {"Authorization": "canary-mcp"},
                    },
                ],
                "fallbacks": [{"model": "azure-b", **credentials}],
                "metadata": metadata,
                **credentials,
            }
        }
    }

    parsed: Final = json.loads(
        _get_proxy_server_request_for_spend_logs_payload(metadata={}, litellm_params=litellm_params, kwargs={})
    )

    assert "canary" not in json.dumps(parsed)
    assert {name: parsed[name] for name in credentials} == dict.fromkeys(credentials, REDACTED_BY_LITELM_STRING)
    assert parsed["vertex_credentials"] == REDACTED_BY_LITELM_STRING
    assert parsed["extra_headers"] == {"Authorization": REDACTED_BY_LITELM_STRING}
    assert parsed["tools"][0]["function"]["parameters"] == tool_parameters
    assert parsed["tools"][1]["server_url"] == "https://mcp.example.com"
    assert parsed["metadata"] == {"user_api_key": REDACTED_BY_LITELM_STRING, "requester_ip_address": "10.0.0.1"}
    assert parsed["max_tokens"] == 10
    assert parsed["prompt_cache_key"] == REDACTED_BY_LITELM_STRING
    assert parsed["messages"] == [{"role": "user", "content": "hello"}]


def test_sanitize_response_redacts_credential_named_fields() -> None:
    response: Final = {"access_token": "canary-oauth-token", "usage": {"prompt_tokens": 1}}

    assert _sanitize_request_body_for_spend_logs_payload({"response": response}) == {
        "response": {"access_token": REDACTED_BY_LITELM_STRING, "usage": {"prompt_tokens": 1}}
    }


def test_sanitize_response_keeps_logprob_tokens() -> None:
    response: Final = {
        "system_fingerprint": "fp_x",
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {
                            "token": "sort",
                            "logprob": -0.1,
                            "bytes": [115],
                            "top_logprobs": [{"token": "sort", "logprob": -0.1}],
                        }
                    ]
                }
            }
        ],
    }

    assert _sanitize_request_body_for_spend_logs_payload({"response": response}) == {
        "response": {
            "system_fingerprint": REDACTED_BY_LITELM_STRING,
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {
                                "token": "sort",
                                "logprob": -0.1,
                                "bytes": [115],
                                "top_logprobs": [{"token": "sort", "logprob": -0.1}],
                            }
                        ]
                    }
                }
            ],
        }
    }


def test_sanitize_request_body_keeps_key_named_tool_payload_fields() -> None:
    request_body: Final = {
        "model": "anthropic/claude",
        "aws_secret_access_key": "AKIAEXAMPLESECRET",
        "prompt_cache_key": "tenant-42-cache",
        "metadata": {"user_api_key_alias": "tenant-user"},
        "secret_fields": {"raw_headers": {"authorization": "Bearer secret"}},
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "input": {"key": "order-123", "sort_key": "created_at"}},
                ],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_order",
                            "arguments": {"key": "order-123", "sort_key": "created_at"},
                        },
                    }
                ],
            },
            {"role": "tool", "content": {"token_type": "bearer", "partition_key": "tenant_42"}},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": [{"token_type": "bearer", "partition_key": "tenant_42"}],
                    }
                ],
            },
        ],
        "input": [
            {"type": "function_call", "arguments": {"key": "tenant-42", "access_level": "admin"}},
            {
                "type": "function_call_output",
                "output": {"token_type": "bearer", "partition_key": "tenant_42"},
            },
        ],
    }

    assert _sanitize_request_body_for_spend_logs_payload(request_body) == {
        "model": "anthropic/claude",
        "aws_secret_access_key": REDACTED_BY_LITELM_STRING,
        "prompt_cache_key": REDACTED_BY_LITELM_STRING,
        "metadata": {"user_api_key_alias": REDACTED_BY_LITELM_STRING},
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "input": {"key": "order-123", "sort_key": "created_at"}},
                ],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_order",
                            "arguments": {"key": "order-123", "sort_key": "created_at"},
                        },
                    }
                ],
            },
            {"role": "tool", "content": {"token_type": "bearer", "partition_key": "tenant_42"}},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": [{"token_type": "bearer", "partition_key": "tenant_42"}],
                    }
                ],
            },
        ],
        "input": [
            {"type": "function_call", "arguments": {"key": "tenant-42", "access_level": "admin"}},
            {
                "type": "function_call_output",
                "output": {"token_type": "bearer", "partition_key": "tenant_42"},
            },
        ],
    }


def test_sanitize_request_body_masks_credentials_beside_tool_blocks() -> None:
    request_body: Final = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "api_key": "sk-live", "input": {"key": "order-123"}},
                    {"type": {"nested": 1}, "input": {"api_key": "x"}},
                ],
            }
        ]
    }

    assert _sanitize_request_body_for_spend_logs_payload(request_body) == {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "api_key": REDACTED_BY_LITELM_STRING,
                        "input": {"key": "order-123"},
                    },
                    {"type": {"nested": 1}, "input": {"api_key": REDACTED_BY_LITELM_STRING}},
                ],
            }
        ]
    }


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_proxy_server_request_payload_excludes_secret_fields(mock_should_store):
    """
    End-to-end test: when the proxy_server_request body contains
    secret_fields (as it did before the body-snapshot fix), the spend-log
    serialization must still strip them via the sanitizer fallback.
    """
    mock_should_store.return_value = True

    litellm_params = {
        "proxy_server_request": {
            "body": {
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "hello"}],
                "secret_fields": {
                    "raw_headers": {
                        "authorization": "Bearer sk-super-secret-token",
                        "host": "litellm.example.com",
                    }
                },
            }
        }
    }

    result = _get_proxy_server_request_for_spend_logs_payload(metadata={}, litellm_params=litellm_params, kwargs={})
    parsed = json.loads(result)

    assert "secret_fields" not in parsed, "secret_fields must never appear in the spend-log proxy_server_request column"
    assert parsed["model"] == "gpt-4"
    assert parsed["messages"] == [{"role": "user", "content": "hello"}]


# ---------------------------------------------------------------------------
# LIT-2992: error_information sanitization for spend logs
# ---------------------------------------------------------------------------


def test_redact_prompt_leaks_strips_input_value_python_repr():
    # OpenAI-style pydantic validation error: each entry carries its own
    # 'input': [...] field echoing the full conversation.
    error_text = (
        "OpenAIException - {'error': {'message': \"1 validation error:\\n  "
        "{'type': 'string_type', 'loc': ('body', 'input', 'str'), "
        "'msg': 'Input should be a valid string', "
        "'input': [{'role': 'user', 'content': 'super-secret-prompt'}]}"
        '"}}'
    )
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "super-secret-prompt" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted
    # Surrounding context (error class, msg, loc) is preserved.
    assert "string_type" in redacted
    assert "Input should be a valid string" in redacted


def test_redact_prompt_leaks_strips_input_value_json():
    error_text = '{"error":{"message":"validation failed","input":[{"role":"user","content":"top-secret-content"}]}}'
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "top-secret-content" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted


def test_redact_prompt_leaks_strips_messages_value():
    error_text = '{"error":{"messages":[{"role":"user","content":"leak"}]}}'
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "leak" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted


def test_redact_prompt_leaks_preserves_prose_mentions():
    # The word "input" / "messages" in prose (not as a key) must not be
    # redacted — only quoted-key matches.
    error_text = "Rate limit exceeded. Reduce input size and retry."
    assert _redact_prompt_leaks_in_error_string(error_text) == error_text


def test_redact_prompt_leaks_empty_string():
    assert _redact_prompt_leaks_in_error_string("") == ""


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_error_information_redacts_when_not_storing_prompts(
    mock_should_store,
):
    mock_should_store.return_value = False

    error_info = {
        "error_code": "429",
        "error_class": "RateLimitError",
        "llm_provider": "openai",
        "traceback": "Traceback (most recent call last):\n  File ...",
        "error_message": (
            'OpenAIException - {"error":{"message":"validation failed",'
            '"input":[{"role":"user","content":"leaked-prompt-content"}]}}'
        ),
    }

    sanitized = sanitize_error_information_for_spend_logs(error_info)

    assert sanitized is not None
    assert sanitized["error_message"] == REDACTED_BY_LITELLM
    # Non-leaking fields untouched.
    assert sanitized["error_code"] == "429"
    assert sanitized["error_class"] == "RateLimitError"
    assert sanitized["llm_provider"] == "openai"


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_error_information_skips_redaction_when_storing_prompts(
    mock_should_store,
):
    mock_should_store.return_value = True

    error_info = {
        "error_code": "429",
        "error_class": "RateLimitError",
        "llm_provider": "openai",
        "traceback": "",
        "error_message": ('OpenAIException - {"error":{"input":[{"role":"user","content":"kept"}]}}'),
    }

    sanitized = sanitize_error_information_for_spend_logs(error_info)

    assert sanitized is not None
    # User opted in via store_prompts_in_spend_logs — no key-level redaction.
    assert "kept" in sanitized["error_message"]
    assert REDACTED_BY_LITELM_STRING not in sanitized["error_message"]


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_error_information_caps_size_regardless_of_prompt_flag(
    mock_should_store,
):
    # The DB-storage cap must apply even when prompt storage is enabled, so a
    # provider error that echoes a multi-MB body can't blow up a single row.
    from litellm.constants import MAX_STRING_LENGTH_PROMPT_IN_DB

    mock_should_store.return_value = True

    huge_error = "x" * (MAX_STRING_LENGTH_PROMPT_IN_DB * 10)
    error_info = {
        "error_code": "500",
        "error_class": "InternalServerError",
        "llm_provider": "openai",
        "traceback": "x" * (MAX_STRING_LENGTH_PROMPT_IN_DB * 10),
        "error_message": huge_error,
    }

    sanitized = sanitize_error_information_for_spend_logs(error_info)

    assert sanitized is not None
    assert len(sanitized["error_message"]) < len(huge_error)
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in sanitized["error_message"]
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in sanitized["traceback"]


def test_sanitize_error_information_none_passthrough():
    assert sanitize_error_information_for_spend_logs(None) is None


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_error_information_reproduces_lit_2992(mock_should_store):
    # Mirrors the reproduced row body from LIT-2992 — a RateLimitError whose
    # message embeds 178 pydantic validation errors, each carrying a full
    # 'input': [...] echo of the conversation.
    mock_should_store.return_value = False

    huge_conversation_blob = "user-conversation-history-" * 5000
    validation_entries = []
    for _ in range(50):
        validation_entries.append(
            "{'type': 'string_type', 'loc': ('body', 'input', 'str'), "
            "'msg': 'Input should be a valid string', "
            f"'input': [{{'role': 'user', 'content': '{huge_conversation_blob}'}}]}}"
        )
    error_message = (
        "litellm.RateLimitError: RateLimitError: OpenAIException - "
        '{"error":{"message":"' + "\\n  ".join(validation_entries) + '"}}'
    )

    error_info = {
        "error_code": "429",
        "error_class": "RateLimitError",
        "llm_provider": "openai",
        "traceback": "",
        "error_message": error_message,
    }

    sanitized = sanitize_error_information_for_spend_logs(error_info)

    assert sanitized is not None
    assert huge_conversation_blob not in json.dumps(sanitized)
    assert sanitized["error_message"] == REDACTED_BY_LITELLM
    # The structural fields that aid debugging remain.
    assert sanitized["error_class"] == "RateLimitError"
    assert sanitized["error_code"] == "429"


def test_redact_prompt_leaks_handles_nested_multimodal_content():
    # Multi-modal payload: 'content' is itself a list. The depth-1 regex
    # would stop at the inner '['; the parser-based scanner must walk
    # through balanced nested brackets.
    error_text = '{"error":{"messages":[{"role":"user","content":[{"type":"text","text":"top-secret-multimodal"}]}]}}'
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "top-secret-multimodal" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted


def test_redact_prompt_leaks_handles_bracket_in_prompt_text():
    # Prompt text contains a literal '[' — the depth-1 regex would close
    # the outer ']' prematurely. The parser must respect string quoting.
    error_text = '{"error":{"input":[{"role":"user","content":"secret[123 still secret"}]}}'
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "secret[123" not in redacted
    assert "still secret" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted


def test_redact_prompt_leaks_handles_escaped_quote_in_prompt_text():
    # Prompt with an escaped quote inside a JSON string must not break
    # value scanning.
    error_text = '{"error":{"input":[{"role":"user","content":"she said \\"hi[\\""}]}}'
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "she said" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted


def test_redact_prompt_leaks_handles_nested_input_python_repr():
    # Python dict-repr with nested list inside 'input' — single quotes.
    error_text = (
        "validation error: {'input': [{'role': 'user', 'content': [{'type': 'text', 'text': 'leaked-nested-text'}]}]}"
    )
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "leaked-nested-text" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted


def test_redact_prompt_leaks_handles_unterminated_value():
    # If a value never closes (malformed error string), redact through to
    # the end rather than leaving the prompt content reachable.
    error_text = '{"input":[{"role":"user","content":"never-closes-leaked'
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "never-closes-leaked" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_error_information_redacts_traceback_when_not_storing_prompts(
    mock_should_store,
):
    # LiteLLM's own errors keep the caller's traceback text. If it chains an
    # exception with the request body embedded in its repr (e.g.
    # ValueError(f"bad request: {body}")), the traceback column would carry
    # the prompt unredacted. Verify the redaction covers the traceback field too.
    mock_should_store.return_value = False

    error_info = {
        "error_code": "401",
        "error_class": "ProxyException",
        "llm_provider": "",
        "traceback": (
            'Traceback (most recent call last):\n  File "x.py", line 1, in <module>\n'
            '    raise ValueError({"input":[{"role":"user","content":"tb-leaked-prompt"}]})\n'
            "ValueError: invalid request"
        ),
        "error_message": "Authentication Error, invalid request",
    }
    auth_error: Final = ProxyException(
        message="Authentication Error, invalid request", type=ProxyErrorTypes.auth_error, param=None, code=401
    )

    sanitized = sanitize_error_information_for_spend_logs(error_info, original_exception=auth_error)

    assert sanitized is not None
    assert "tb-leaked-prompt" not in sanitized["traceback"]
    assert REDACTED_BY_LITELM_STRING in sanitized["traceback"]
    # Surrounding traceback frames remain so the error stays debuggable.
    assert "Traceback (most recent call last):" in sanitized["traceback"]
    assert "ValueError: invalid request" in sanitized["traceback"]


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_error_information_skips_traceback_redaction_when_storing_prompts(
    mock_should_store,
):
    mock_should_store.return_value = True

    error_info = {
        "error_code": "500",
        "error_class": "ValueError",
        "llm_provider": "",
        "traceback": ('raise ValueError({"input":[{"role":"user","content":"tb-kept"}]})'),
        "error_message": "invalid request",
    }

    sanitized = sanitize_error_information_for_spend_logs(error_info)

    assert sanitized is not None
    assert "tb-kept" in sanitized["traceback"]
    assert REDACTED_BY_LITELM_STRING not in sanitized["traceback"]


def test_redact_prompt_leaks_strips_prompt_key_completions_payload():
    # /v1/completions echoes the user input under the top-level 'prompt' key
    # rather than 'messages'. Without 'prompt' coverage the body would survive
    # the redactor when store_prompts_in_spend_logs is False.
    error_text = '{"error":{"message":"validation failed","prompt":"super-secret-completion-text"}}'
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "super-secret-completion-text" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted


def test_redact_prompt_leaks_strips_prompt_key_python_repr():
    error_text = "{'model': 'gpt-3.5-turbo-instruct', 'prompt': 'leaked-completion-prompt-body'}"
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "leaked-completion-prompt-body" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted


def test_redact_prompt_leaks_preserves_prompt_substring_keys():
    # 'prompt_tokens' / 'prompt_token_count' / etc. are not the leak key —
    # the matcher requires a closing quote before ':' so substrings shouldn't
    # trigger redaction.
    error_text = '{"usage":{"prompt_tokens":42,"completion_tokens":7}}'
    assert _redact_prompt_leaks_in_error_string(error_text) == error_text


def test_redact_prompt_leaks_strips_pydantic_input_value_list():
    # Pydantic v2 validation error format — the offending value is rendered
    # as a Python repr after `input_value=`. The full repr can carry the
    # entire request body and must be redacted under the same gate as the
    # quoted-key form.
    error_text = (
        "1 validation error for ChatCompletionRequest\n"
        "messages\n"
        "  Input should be a valid list "
        "[type=list_type, input_value=['secret-pydantic-prompt'], input_type=str]"
    )
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "secret-pydantic-prompt" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted
    # Surrounding pydantic context is preserved so the error stays debuggable.
    assert "list_type" in redacted
    assert "input_type=str" in redacted


def test_redact_prompt_leaks_strips_pydantic_input_value_dict():
    error_text = "[type=dict_type, input_value={'role': 'user', 'content': 'leaked-dict-content'}, input_type=dict]"
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "leaked-dict-content" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted
    assert "input_type=dict" in redacted


def test_redact_prompt_leaks_strips_pydantic_input_value_quoted_string():
    error_text = "[type=string_type, input_value='leaked-string-value', input_type=str]"
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "leaked-string-value" not in redacted
    assert REDACTED_BY_LITELM_STRING in redacted


def test_redact_prompt_leaks_pydantic_input_value_scalar_left_intact():
    # Bare numeric / bool / None scalars in input_value are not prompt
    # carriers; leaving them untouched keeps the validation error readable.
    error_text = "[type=int_type, input_value=42, input_type=int]"
    assert _redact_prompt_leaks_in_error_string(error_text) == error_text


def test_redact_prompt_leaks_input_value_substring_does_not_match():
    # Word-boundary anchoring on `input_value` so similarly named keys (e.g.
    # `my_input_value=` from another stack frame) are not mis-redacted.
    error_text = "frame: my_input_value=42 elsewhere"
    assert _redact_prompt_leaks_in_error_string(error_text) == error_text


def test_redact_prompt_leaks_combined_quoted_key_and_pydantic_assignment():
    # A real OpenAI/pydantic error often carries BOTH forms in the same
    # string — quoted JSON 'input' echoed once, then pydantic 'input_value='
    # echoed per validation entry. Both must be redacted in one pass.
    error_text = (
        '{"error":{"input":[{"role":"user","content":"leak-via-json"}]}} '
        "[type=list_type, input_value=['leak-via-pydantic'], input_type=str]"
    )
    redacted = _redact_prompt_leaks_in_error_string(error_text)
    assert "leak-via-json" not in redacted
    assert "leak-via-pydantic" not in redacted
    assert redacted.count(REDACTED_BY_LITELM_STRING) >= 2


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_error_information_redacts_pydantic_assignment_form(
    mock_should_store,
):
    # End-to-end: a pydantic-style error that LiteLLM's auth wraps in its own
    # error text must be redacted under the spend-log path, not just the
    # regex-level helper.
    mock_should_store.return_value = False

    wrapped_message: Final = (
        "Authentication Error, 1 validation error for ChatCompletionRequest\n"
        "messages\n"
        "  Field required "
        "[type=missing, input_value={'prompt': 'leaked-via-pydantic-msg'}, "
        "input_type=dict]"
    )
    error_info = {
        "error_code": "401",
        "error_class": "ProxyException",
        "llm_provider": "",
        "traceback": "",
        "error_message": wrapped_message,
    }
    auth_error: Final = ProxyException(message=wrapped_message, type=ProxyErrorTypes.auth_error, param=None, code=401)

    sanitized = sanitize_error_information_for_spend_logs(error_info, original_exception=auth_error)

    assert sanitized is not None
    assert "leaked-via-pydantic-msg" not in sanitized["error_message"]
    assert REDACTED_BY_LITELM_STRING in sanitized["error_message"]


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_error_information_keeps_an_attempt_without_an_error_empty_when_not_storing_prompts(
    mock_should_store,
):
    mock_should_store.return_value = False

    sanitized: Final = sanitize_error_information_for_spend_logs(
        StandardLoggingPayloadSetup.get_error_information(original_exception=None)
    )

    assert sanitized is not None
    assert (sanitized["error_message"], sanitized["traceback"]) == ("", "")


# ── _redact_logged_api_key unit tests ──────────────────────────────────────


@pytest.mark.parametrize(
    ("original_exception", "expected_error_message"),
    [
        (
            ProxyModelNotFoundError(route="/chat/completions", model_name=_RAW_MODEL_WITH_PROMPT),
            "/chat/completions: Invalid model name passed in. Call `/v1/models` to view available models for your key.",
        ),
        (
            litellm.BudgetExceededError(current_cost=2.0, max_budget=1.0),
            "Budget has been exceeded! Current cost: 2.0, Max budget: 1.0",
        ),
    ],
)
def test_sanitize_error_information_persists_no_raw_model_for_an_unknown_model_rejection(
    original_exception: Exception, expected_error_message: str
):
    error_information: Final = StandardLoggingPayloadSetup.get_error_information(original_exception=original_exception)

    sanitized: Final = sanitize_error_information_for_spend_logs(
        error_information, original_exception=original_exception
    )

    assert sanitized is not None
    assert sanitized["error_message"] == expected_error_message
    assert "medical records" not in json.dumps(sanitized)
    assert sanitized["error_class"] == type(original_exception).__name__


def test_redact_logged_api_key_none_returns_none():
    assert _redact_logged_api_key(None) is None


def test_redact_logged_api_key_empty_string_returns_none():
    assert _redact_logged_api_key("") is None


def test_redact_logged_api_key_sk_key_is_hashed():
    raw = "sk-9876secret"
    result = _redact_logged_api_key(raw)
    assert result == hash_token(raw)
    assert result is not None
    assert not result.startswith("sk-")
    assert len(result) == 64


def test_redact_logged_api_key_bearer_sk_equals_sk_hash():
    raw = "sk-9876secret"
    result_plain = _redact_logged_api_key(raw)
    result_bearer = _redact_logged_api_key(f"Bearer {raw}")
    assert result_bearer == result_plain


def test_redact_logged_api_key_bearer_case_insensitive():
    raw = "sk-9876secret"
    result_lower = _redact_logged_api_key(f"bearer {raw}")
    result_upper = _redact_logged_api_key(f"BEARER {raw}")
    expected = hash_token(raw)
    assert result_lower == expected
    assert result_upper == expected


def test_redact_logged_api_key_non_sk_raw_key_is_hashed():
    raw = "anthropic-raw-key-xyz"
    result = _redact_logged_api_key(raw)
    assert result is not None
    assert result != raw
    assert len(result) == 64
    assert result == hash_token(raw)


def test_redact_logged_api_key_already_valid_sha256_passes_through_with_flag():
    already_hashed = hash_token("sk-some-key")
    assert len(already_hashed) == 64
    result = _redact_logged_api_key(already_hashed, already_redacted=True)
    assert result == already_hashed
    assert hash_token(already_hashed) != result  # no double-hash


def test_redact_logged_api_key_sha256_without_flag_is_hashed():
    already_hashed = hash_token("sk-some-key")
    assert len(already_hashed) == 64
    result = _redact_logged_api_key(already_hashed)
    assert result is not None
    assert result != already_hashed
    assert len(result) == 64
    assert result == hash_token(already_hashed)


def test_redact_logged_api_key_long_opaque_token_is_hashed():
    raw = "x1" * 450
    assert len(raw) == 900
    result = _redact_logged_api_key(raw)
    assert result is not None
    assert result != raw
    assert raw not in result
    assert len(result) == 64
    assert result == hash_token(raw)


def test_redact_logged_api_key_hashed_jwt_passes_through():
    jwt_hash = "hashed-jwt-" + "a" * 64
    result = _redact_logged_api_key(jwt_hash, already_redacted=True)
    assert result == jwt_hash


def test_redact_logged_api_key_hashed_jwt_shape_without_provenance_is_hashed():
    lookalike = "hashed-jwt-" + "a" * 64
    result = _redact_logged_api_key(lookalike)
    assert result == hash_token(lookalike)
    assert result != lookalike


def test_redact_logged_api_key_hashed_jwt_trailing_newline_is_hashed():
    trailing = "hashed-jwt-" + "a" * 64 + "\n"
    result = _redact_logged_api_key(trailing, already_redacted=True)
    assert result == hash_token(trailing)
    assert result != trailing


def test_redact_logged_api_key_hashed_jwt_short_suffix_is_hashed():
    short_jwt = "hashed-jwt-tooshort"
    result = _redact_logged_api_key(short_jwt)
    assert result is not None
    assert result != short_jwt
    assert len(result) == 64
    assert result == hash_token(short_jwt)


def test_redact_logged_api_key_master_key_alias_passes_through():
    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS

    result = _redact_logged_api_key(LITELLM_PROXY_MASTER_KEY_ALIAS, already_redacted=True)
    assert result == LITELLM_PROXY_MASTER_KEY_ALIAS


def test_redact_logged_api_key_master_key_alias_without_provenance_is_hashed():
    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS

    result = _redact_logged_api_key(LITELLM_PROXY_MASTER_KEY_ALIAS)
    assert result == hash_token(LITELLM_PROXY_MASTER_KEY_ALIAS)
    assert result != LITELLM_PROXY_MASTER_KEY_ALIAS


def test_get_spend_logs_metadata_keeps_master_key_alias_readable():
    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS

    meta = _get_spend_logs_metadata(
        {
            "user_api_key": LITELLM_PROXY_MASTER_KEY_ALIAS,
            "user_api_key_hash": LITELLM_PROXY_MASTER_KEY_ALIAS,
        }
    )
    assert meta["user_api_key"] == LITELLM_PROXY_MASTER_KEY_ALIAS


def test_get_spend_logs_metadata_keeps_user_agent():
    """`add_litellm_data_to_request` stamps the caller's User-Agent next to its IP, but
    the spend log metadata dropped it, so an abusive client could not be identified
    from the Logs page."""
    meta = _get_spend_logs_metadata({"requester_ip_address": "203.0.113.9", "user_agent": "abusive-client/9.9"})
    assert meta["requester_ip_address"] == "203.0.113.9"
    assert meta["user_agent"] == "abusive-client/9.9"
    assert _get_spend_logs_metadata(None)["user_agent"] is None


@pytest.mark.parametrize(
    "metadata,expected",
    (
        (None, False),
        ({}, False),
        ({"tags": ["litellm-roi-estimator"]}, False),
        ({"litellm_roi_estimator": None}, False),
        ({"litellm_roi_estimator": "true"}, False),
        ({"litellm_roi_estimator": False}, False),
        ({"litellm_roi_estimator": True}, True),
    ),
)
def test_new_spend_logs_always_have_an_explicit_roi_estimator_marker(
    metadata: dict[str, object] | None, expected: bool
) -> None:
    assert _get_spend_logs_metadata(metadata)["litellm_roi_estimator"] is expected


@pytest.mark.parametrize(
    "client_sent_oauth_token, custom_llm_provider, expected",
    [
        (True, "anthropic", True),
        (True, "bedrock", False),
        (True, "vertex_ai", False),
        (False, "anthropic", False),
        (None, "anthropic", None),
    ],
)
def test_get_logging_payload_records_used_client_oauth_token_for_the_selected_provider(
    client_sent_oauth_token: bool | None, custom_llm_provider: str, expected: bool | None
):
    """The client's OAuth bearer is only forwarded to an Anthropic deployment, so a request that
    the router sent to Bedrock or Vertex paid with the configured key and must not read true."""
    request_metadata = (
        {"user_agent": "claude-cli/2.1.0"}
        if client_sent_oauth_token is None
        else {"user_agent": "claude-cli/2.1.0", "used_client_oauth_token": client_sent_oauth_token}
    )
    payload = get_logging_payload(
        kwargs={
            "model": "claude-sonnet-5",
            "custom_llm_provider": custom_llm_provider,
            "litellm_params": {"metadata": request_metadata},
        },
        response_obj={},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    assert json.loads(payload["metadata"])["used_client_oauth_token"] is expected
    assert _get_spend_logs_metadata(None)["used_client_oauth_token"] is None


@pytest.mark.parametrize(
    "litellm_params, expected",
    [
        (
            {"metadata": {"used_client_oauth_token": True}, "litellm_metadata": {"user_api_key_hash": "guardrail"}},
            True,
        ),
        (
            {"metadata": {"used_client_oauth_token": True}, "litellm_metadata": {"used_client_oauth_token": False}},
            False,
        ),
    ],
)
def test_get_logging_payload_reads_used_client_oauth_token_from_the_bucket_the_proxy_stamped(
    litellm_params: dict, expected: bool
):
    payload = get_logging_payload(
        kwargs={"model": "claude-sonnet-5", "custom_llm_provider": "anthropic", "litellm_params": litellm_params},
        response_obj={},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    assert json.loads(payload["metadata"])["used_client_oauth_token"] is expected


def test_redact_logged_api_key_bearer_only_returns_none():
    # "bearer " with nothing after stripping is equivalent to no key
    assert _redact_logged_api_key("bearer ") is None
    assert _redact_logged_api_key("Bearer ") is None
    assert _redact_logged_api_key("BEARER ") is None


# ── _get_spend_logs_metadata key-hash invariant tests ─────────────────────


def test_get_spend_logs_metadata_sk_key_hashed():
    raw = "sk-9876secret"
    meta = _get_spend_logs_metadata({"user_api_key": raw})
    assert meta["user_api_key"] == hash_token(raw)
    assert meta["user_api_key"] is not None
    result = meta["user_api_key"]
    assert result is not None
    assert not result.startswith("sk-")
    assert len(result) == 64


def test_get_spend_logs_metadata_bearer_sk_key_hashed_same_as_plain():
    raw = "sk-9876secret"
    meta_plain = _get_spend_logs_metadata({"user_api_key": raw})
    meta_bearer = _get_spend_logs_metadata({"user_api_key": f"Bearer {raw}"})
    assert meta_bearer["user_api_key"] == meta_plain["user_api_key"]


def test_get_spend_logs_metadata_non_sk_raw_key_hashed():
    raw = "anthropic-raw-key-xyz"
    meta = _get_spend_logs_metadata({"user_api_key": raw})
    result = meta["user_api_key"]
    assert result is not None
    assert result != raw
    assert len(result) == 64


def test_get_spend_logs_metadata_already_hashed_unchanged_with_provenance():
    already_hashed = hash_token("sk-some-key")
    meta = _get_spend_logs_metadata({"user_api_key": already_hashed, "user_api_key_hash": already_hashed})
    assert meta["user_api_key"] == already_hashed
    assert hash_token(already_hashed) != meta["user_api_key"]  # no double-hash


def test_get_spend_logs_metadata_already_hashed_no_provenance_is_rehashed():
    already_hashed = hash_token("sk-some-key")
    meta = _get_spend_logs_metadata({"user_api_key": already_hashed})
    assert meta["user_api_key"] != already_hashed
    assert meta["user_api_key"] == hash_token(already_hashed)


def test_get_logging_payload_batch_attribution_keeps_verification_token_hash():
    """
    Batch cost rebuilds metadata with the managed object's already-hashed api_key.
    That hash must land in SpendLogs.api_key unchanged so Usage/CloudZero can join
    LiteLLM_VerificationToken for api_key_alias and user_email. Regression: without
    user_api_key_hash provenance, v1.99+ re-hashed the token and broke the join.
    """
    token_hash = hash_token("sk-batch-creator-key")
    kwargs = {
        "model": "gpt-4o",
        "call_type": "aretrieve_batch",
        "litellm_params": {
            "metadata": {
                "user_api_key": token_hash,
                "user_api_key_hash": token_hash,
                "user_api_key_alias": "batch-creator",
                "user_api_key_user_id": "alice",
                "user_api_key_team_id": "team-1",
            }
        },
    }
    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj={"id": "batch_123", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert payload["api_key"] == token_hash
    assert payload["api_key"] != hash_token(token_hash)
    parsed_meta = json.loads(payload["metadata"])
    assert parsed_meta["user_api_key"] == token_hash
    assert parsed_meta["user_api_key_alias"] == "batch-creator"


def test_get_spend_logs_metadata_provenance_bypass_requires_hash_match():
    already_hashed = hash_token("sk-some-key")
    different_hash = hash_token("sk-other-key")
    meta = _get_spend_logs_metadata({"user_api_key": already_hashed, "user_api_key_hash": different_hash})
    assert meta["user_api_key"] == hash_token(already_hashed)


def test_get_spend_logs_metadata_hashed_jwt_unchanged():
    jwt_hash = "hashed-jwt-" + "b" * 64
    meta = _get_spend_logs_metadata({"user_api_key": jwt_hash, "user_api_key_hash": jwt_hash})
    assert meta["user_api_key"] == jwt_hash


def test_get_spend_logs_metadata_hashed_jwt_shape_without_provenance_is_hashed():
    lookalike = "hashed-jwt-" + "b" * 64
    meta = _get_spend_logs_metadata({"user_api_key": lookalike})
    assert meta["user_api_key"] == hash_token(lookalike)
    assert meta["user_api_key"] != lookalike


def test_get_spend_logs_metadata_none_key_is_none():
    meta = _get_spend_logs_metadata({"user_api_key": None})
    assert meta["user_api_key"] is None


# ── get_logging_payload key-hash invariant tests ───────────────────────────


def test_get_logging_payload_uses_recovered_combined_usage_on_failure():
    """A request that fails mid-stream has no usable response_obj usage, but the
    streaming handler recovers the usage from the chunks already delivered and
    the failure hook surfaces it as ``combined_usage_object``. The spend-log
    payload must record those token counts instead of zero.
    """
    from litellm.types.utils import Usage

    kwargs = {
        "model": "anthropic/claude-haiku-4-5",
        "call_type": "acompletion",
        "litellm_params": {"metadata": {"user_api_key": "sk-test"}},
        "combined_usage_object": Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31),
    }
    response_obj = Exception("MidStreamFallbackError: read timeout")
    now = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(kwargs=kwargs, response_obj=response_obj, start_time=now, end_time=now)

    assert payload["prompt_tokens"] == 30
    assert payload["completion_tokens"] == 1
    assert payload["total_tokens"] == 31


def test_get_logging_payload_failure_without_recovered_usage_is_zero():
    """A failure with no recovered usage keeps zero token counts, so the
    combined-usage override never invents tokens for ordinary failures.
    """
    kwargs = {
        "model": "anthropic/claude-haiku-4-5",
        "call_type": "acompletion",
        "litellm_params": {"metadata": {"user_api_key": "sk-test"}},
    }
    response_obj = Exception("BadRequestError")
    now = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(kwargs=kwargs, response_obj=response_obj, start_time=now, end_time=now)

    assert payload["total_tokens"] == 0


def test_get_logging_payload_sets_litellm_call_id_for_correlation():
    """LIT-3868: a successful spend log must carry the x-litellm-call-id (the
    trace id) in its metadata, distinct from request_id, which stays the
    provider response id. Without this there is no way to correlate a DB row
    with its trace for a successful call.
    """
    provider_response_id = "chatcmpl-e6e6f3e9-c392-404e-9a71-5361c79d8470"
    trace_call_id = "c6a77556-19ce-4406-b287-53f5fb4b2b55"

    kwargs = {
        "model": "openai/gpt-4o-mini",
        "call_type": "acompletion",
        "litellm_call_id": trace_call_id,
        "litellm_params": {"metadata": {"user_api_key": "sk-test"}},
    }
    response_obj = {
        "id": provider_response_id,
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
    }
    now = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(kwargs=kwargs, response_obj=response_obj, start_time=now, end_time=now)
    metadata = json.loads(payload["metadata"])

    assert payload["request_id"] == provider_response_id
    assert metadata["litellm_call_id"] == trace_call_id
    assert metadata["litellm_call_id"] != payload["request_id"]


def test_get_logging_payload_litellm_call_id_falls_back_to_litellm_params():
    """litellm_call_id may only be present in litellm_params; it must still land
    in the spend log metadata so correlation works on that path too.
    """
    trace_call_id = "fallback-7a1c-42d9-9f0e-2b6c5d4e3f21"
    kwargs = {
        "model": "openai/gpt-4o-mini",
        "call_type": "acompletion",
        "litellm_params": {
            "litellm_call_id": trace_call_id,
            "metadata": {"user_api_key": "sk-test"},
        },
    }
    response_obj = {
        "id": "chatcmpl-abc123",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    now = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(kwargs=kwargs, response_obj=response_obj, start_time=now, end_time=now)

    assert json.loads(payload["metadata"])["litellm_call_id"] == trace_call_id


def test_get_logging_payload_litellm_call_id_when_response_has_no_id():
    """When the provider returns no id, request_id falls back to the call id, so
    request_id and the metadata call id hold the same value and correlation
    still resolves.
    """
    trace_call_id = "noid-5b2e-4c7a-9d10-3f8a1c2b4e6d"
    kwargs = {
        "model": "openai/gpt-4o-mini",
        "call_type": "acompletion",
        "litellm_call_id": trace_call_id,
        "litellm_params": {"metadata": {"user_api_key": "sk-test"}},
    }
    response_obj = {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    now = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(kwargs=kwargs, response_obj=response_obj, start_time=now, end_time=now)

    assert json.loads(payload["metadata"])["litellm_call_id"] == trace_call_id
    assert payload["request_id"] == trace_call_id


def test_get_logging_payload_cache_hit_keeps_raw_litellm_call_id():
    """On a cache hit request_id is suffixed to stay unique, but the metadata
    litellm_call_id stays the raw trace id so the row still points at its trace.
    """
    trace_call_id = "cache-9a1c-42d9-9f0e-2b6c5d4e3f21"
    kwargs = {
        "model": "openai/gpt-4o-mini",
        "call_type": "acompletion",
        "litellm_call_id": trace_call_id,
        "cache_hit": True,
        "litellm_params": {"metadata": {"user_api_key": "sk-test"}},
    }
    response_obj = {
        "id": "chatcmpl-cache-src",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    now = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(kwargs=kwargs, response_obj=response_obj, start_time=now, end_time=now)

    assert json.loads(payload["metadata"])["litellm_call_id"] == trace_call_id
    assert "_cache_hit" in payload["request_id"]
    assert json.loads(payload["metadata"])["litellm_call_id"] != payload["request_id"]


class TestSpendLogKeyRedaction:
    """Regression: plaintext API keys with Bearer prefix were stored in
    SpendLogs for failed requests (LIT-4121)"""

    def test_bearer_prefixed_sk_key_is_hashed(self):
        raw = "Bearer sk-WLi4iRn4JmbVlTaYw12IOA"
        result = _redact_logged_api_key(raw)
        assert result is not None
        assert not result.startswith("Bearer")
        assert not result.startswith("sk-")
        assert len(result) == 64

    def test_bare_sk_key_is_hashed(self):
        raw = "sk-WLi4iRn4JmbVlTaYw12IOA"
        result = _redact_logged_api_key(raw)
        assert result is not None
        assert not result.startswith("sk-")
        assert len(result) == 64

    def test_bearer_lowercase_is_handled(self):
        raw = "bearer sk-WLi4iRn4JmbVlTaYw12IOA"
        result = _redact_logged_api_key(raw)
        assert result is not None
        assert not result.startswith("bearer")
        assert not result.startswith("sk-")
        assert len(result) == 64

    def test_already_hashed_key_unchanged(self):
        hashed = "bcfe8173f5447f10be0e7fb37aaa8b97829d5c9e0498232152f9d123456789ab"
        assert _redact_logged_api_key(hashed, already_redacted=True) == hashed

    def test_bearer_prefixed_non_sk_key_is_hashed(self):
        raw = "Bearer some-other-token-format"
        result = _redact_logged_api_key(raw)
        assert result == hash_token("some-other-token-format")
        assert result is not None
        assert not result.startswith("Bearer")

    def test_bearer_and_bare_produce_same_hash(self):
        bare = "sk-WLi4iRn4JmbVlTaYw12IOA"
        bearer = "Bearer sk-WLi4iRn4JmbVlTaYw12IOA"
        assert _redact_logged_api_key(bare) == _redact_logged_api_key(bearer)


@patch("litellm.proxy.proxy_server.master_key", None)
@patch("litellm.proxy.proxy_server.general_settings", {})
def test_get_logging_payload_non_sk_raw_key_both_fields_hashed():
    raw = "anthropic-raw-key-xyz"
    kwargs = {
        "model": "openai/gpt-4.1",
        "messages": [{"role": "user", "content": "Hello"}],
        "call_type": "acompletion",
        "litellm_params": {
            "metadata": {
                "user_api_key": raw,
                "user_api_key_user_id": "test_user",
                "user_api_key_team_id": "test_team",
            }
        },
    }
    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=Exception("error"),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert payload["api_key"] != raw
    assert len(payload["api_key"]) == 64

    parsed_meta = json.loads(payload["metadata"])
    assert parsed_meta["user_api_key"] != raw
    assert parsed_meta["user_api_key"] is not None
    assert len(parsed_meta["user_api_key"]) == 64


def test_get_logging_payload_keeps_master_key_alias_readable():
    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS

    kwargs = {
        "model": "openai/gpt-4.1",
        "messages": [{"role": "user", "content": "Hello"}],
        "call_type": "acompletion",
        "litellm_params": {
            "metadata": {
                "user_api_key": LITELLM_PROXY_MASTER_KEY_ALIAS,
                "user_api_key_hash": LITELLM_PROXY_MASTER_KEY_ALIAS,
                "user_api_key_user_id": "test_user",
            }
        },
    }
    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=Exception("error"),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert payload["api_key"] == LITELLM_PROXY_MASTER_KEY_ALIAS
    parsed_meta = json.loads(payload["metadata"])
    assert parsed_meta["user_api_key"] == LITELLM_PROXY_MASTER_KEY_ALIAS


@pytest.mark.parametrize(
    "service_account",
    [LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME, LITTELM_CLI_SERVICE_ACCOUNT_NAME],
)
def test_get_logging_payload_keeps_internal_service_account_key_readable(service_account: str):
    data = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data={"metadata": {}},
        user_api_key_dict=UserAPIKeyAuth(
            api_key=service_account,
            team_id=service_account,
            key_alias=service_account,
            team_alias=service_account,
        ),
        _metadata_variable_name="metadata",
    )
    kwargs = {
        "model": "openai/gpt-4.1",
        "messages": [{"role": "user", "content": "Hello"}],
        "call_type": "acompletion",
        "litellm_params": {"metadata": data["metadata"]},
    }
    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=Exception("error"),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert payload["api_key"] == service_account
    parsed_meta = json.loads(payload["metadata"])
    assert parsed_meta["user_api_key"] == service_account
    assert parsed_meta["user_api_key_alias"] == service_account


def test_redact_logged_api_key_service_account_name_without_provenance_is_hashed():
    result = _redact_logged_api_key(LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME)
    assert result == hash_token(LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME)


@patch("litellm.proxy.proxy_server.master_key", None)
@patch("litellm.proxy.proxy_server.general_settings", {})
def test_get_logging_payload_hashes_bearer_prefixed_api_key():
    """Regression for LIT-4121: failed-request spend logs stored plaintext
    'Bearer sk-...' in both the api_key column and metadata.user_api_key"""
    raw_key = "Bearer sk-WLi4iRn4JmbVlTaYw12IOA"

    kwargs = {
        "model": "openai/gpt-4.1",
        "call_type": "acompletion",
        "litellm_params": {
            "metadata": {
                "user_api_key": raw_key,
                "user_api_key_user_id": "test_user",
                "user_api_key_team_id": "test_team",
                "status": "failure",
            }
        },
    }

    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=Exception("model error"),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert not payload["api_key"].startswith("Bearer"), (
        f"api_key column contains plaintext Bearer key: {payload['api_key']}"
    )
    assert not payload["api_key"].startswith("sk-"), f"api_key column contains unhashed key: {payload['api_key']}"

    metadata_dict = json.loads(payload["metadata"])
    assert not metadata_dict["user_api_key"].startswith("Bearer"), (
        f"metadata user_api_key contains plaintext Bearer key: {metadata_dict['user_api_key']}"
    )
    assert not metadata_dict["user_api_key"].startswith("sk-"), (
        f"metadata user_api_key contains unhashed key: {metadata_dict['user_api_key']}"
    )


@patch("litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs")
def test_sanitize_guardrail_information_preserves_headroom_compression_token_stats(
    mock_should_store,
):
    """
    Headroom's compression stats live in guardrail_response, which is redacted
    by default. Purely numeric token stats carry no prompt content and must
    survive so daily spend aggregation can count compression_saved_tokens;
    everything else in guardrail_response stays redacted.
    """
    mock_should_store.return_value = False
    guardrail_info = [
        {
            "guardrail_name": "headroom-compressor",
            "guardrail_provider": "headroom",
            "guardrail_status": "success",
            "guardrail_response": {
                "tokens_before": 1000,
                "tokens_after": 400,
                "tokens_saved": 600,
                "compression_ratio": 0.4,
                "transforms_applied": ["dedupe_messages"],
            },
        },
        {
            "guardrail_name": "echo-guard",
            "guardrail_status": "success",
            "guardrail_response": {
                "evaluated_input": "secret prompt",
                "tokens_saved": "prompt text hiding in a stat key",
            },
        },
    ]

    result = _sanitize_guardrail_information_for_spend_logs(guardrail_info)

    assert result is not None
    assert result[0]["guardrail_response"] == {
        "tokens_before": 1000,
        "tokens_after": 400,
        "tokens_saved": 600,
        "compression_ratio": 0.4,
    }
    assert result[1]["guardrail_response"] == REDACTED_BY_LITELM_STRING


@pytest.mark.asyncio
async def test_compression_savings_survive_to_spend_log_payload_metadata(monkeypatch):
    """
    End-to-end seam test for the native compression write path on
    /v1/messages: the pre-call deployment hook records savings into the call
    kwargs' litellm_metadata, the logging object captures it via
    update_from_kwargs (exactly as llm_http_handler does for
    anthropic_messages), and get_logging_payload lands it in
    SpendLogsPayload.metadata JSON under ``compression_savings``.
    """
    from litellm.integrations.compression_interception.handler import (
        CompressionInterceptionLogger,
    )
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.utils import CallTypes

    monkeypatch.setattr(
        "litellm.integrations.compression_interception.handler.compress",
        lambda **kwargs: {
            "messages": [{"role": "user", "content": "compressed"}],
            "original_tokens": 12000,
            "compressed_tokens": 5000,
            "cache": {"auth.py": "content"},
            "tools": [],
        },
    )
    logger = CompressionInterceptionLogger()

    call_kwargs = {
        "model": "claude-sonnet-5",
        "messages": [{"role": "user", "content": "big context"}],
        "max_tokens": 512,
        "litellm_call_id": "test-compression-call-id",
        "litellm_metadata": {
            "user_api_key": "bc46df66218d24bc910f7c95ef9d861c706d22a191f9e7378f8a51f54146474f",
            "user_api_key_user_id": "u1",
            "user_api_key_team_id": "t1",
        },
    }
    hooked = await logger.async_pre_call_deployment_hook(kwargs=call_kwargs, call_type=CallTypes.anthropic_messages)
    assert hooked is not None

    start_time = datetime.datetime.now(timezone.utc)
    logging_obj = Logging(
        model="claude-sonnet-5",
        messages=hooked["messages"],
        stream=False,
        call_type="anthropic_messages",
        start_time=start_time,
        litellm_call_id="test-compression-call-id",
        function_id="test",
    )
    logging_obj.update_from_kwargs(
        kwargs=hooked,
        model="claude-sonnet-5",
        optional_params={"max_tokens": 512},
        litellm_params={
            "preset_cache_key": None,
            "stream_response": {},
            "model_info": hooked.get("model_info"),
        },
        custom_llm_provider="anthropic",
    )

    end_time = datetime.datetime.now(timezone.utc)
    logging_obj.model_call_details["completion_start_time"] = end_time
    payload = get_logging_payload(
        kwargs=logging_obj.model_call_details,
        response_obj={
            "id": "msg_test",
            "usage": {"prompt_tokens": 5000, "completion_tokens": 10, "total_tokens": 5010},
        },
        start_time=start_time,
        end_time=end_time,
    )

    payload_metadata = json.loads(payload["metadata"])
    assert payload_metadata["compression_savings"] == {
        "tokens_before": 12000,
        "tokens_after": 5000,
        "tokens_saved": 7000,
        "source": "compression_interception",
    }


def test_no_routing_decision_key_defaults_to_none_in_spend_log_metadata():
    payload = get_logging_payload(
        kwargs={
            "model": "gpt-4o-mini",
            "litellm_params": {"metadata": {"user_api_key": "test-key"}},
        },
        response_obj=litellm.ModelResponse(id="chatcmpl-no-routing-decision", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["routing_decision"] is None


@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
def test_internal_call_origin_survives_into_spend_log_metadata(bucket):
    """The origin is only useful if it reaches the row the Logs UI reads.

    _get_spend_logs_metadata projects onto SpendLogsMetadata.__annotations__, so an
    undeclared key is dropped silently. Both buckets are covered because the resolver
    returns litellm_metadata when present and metadata otherwise, and the classifier
    sub-call populates whichever the parent route used.
    """
    payload = get_logging_payload(
        kwargs={
            "model": "gpt-4o-mini",
            "litellm_params": {
                bucket: {
                    "user_api_key": "test-key",
                    "internal_call_origin": "autorouter_classifier",
                }
            },
        },
        response_obj=litellm.ModelResponse(id="chatcmpl-classifier", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["internal_call_origin"] == "autorouter_classifier"


def test_user_traffic_carries_no_internal_call_origin():
    """The negative class the badge depends on: an ordinary request must be
    distinguishable from a classifier call, not merely unlabelled by accident."""
    payload = get_logging_payload(
        kwargs={
            "model": "gpt-4o-mini",
            "litellm_params": {"metadata": {"user_api_key": "test-key"}},
        },
        response_obj=litellm.ModelResponse(id="chatcmpl-user-traffic", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["internal_call_origin"] is None


def _spend_log_for_call_type(
    call_type: str, internal_call_origin: str | None = None, background: bool | None = None
) -> dict:
    from litellm.types.llms.openai import ResponsesAPIResponse

    return cast(
        dict,
        get_logging_payload(
            kwargs={
                "model": "gpt-4o",
                "call_type": call_type,
                "response_cost": 0.0,
                "litellm_params": {
                    "metadata": {
                        "user_api_key": "test-key",
                        "internal_call_origin": internal_call_origin,
                    }
                },
            },
            response_obj=ResponsesAPIResponse(
                id="resp_lit5602",
                created_at=1234567890,
                model="gpt-4o",
                output=[],
                usage={"input_tokens": 4000, "output_tokens": 2000, "total_tokens": 6000},
                background=background,
            ),
            start_time=datetime.datetime.now(timezone.utc),
            end_time=datetime.datetime.now(timezone.utc),
        ),
    )


def test_spend_log_for_response_retrieval_does_not_replay_the_created_responses_tokens():
    """A retrieved response carries the usage of the call that created it, so counting it again
    bills the same tokens twice. Regression test for LIT-5602."""
    payload = _spend_log_for_call_type("aget_responses")

    assert payload["prompt_tokens"] == 0
    assert payload["completion_tokens"] == 0
    assert payload["total_tokens"] == 0
    assert payload["spend"] == 0.0


def test_spend_log_for_background_response_cost_poll_counts_tokens():
    """The poller's read is where a background job's usage first shows up, so dropping it there
    leaves the job unbilled forever."""
    payload = _spend_log_for_call_type("aget_responses", internal_call_origin="background_response_cost_poll")

    assert payload["total_tokens"] == 6000


def test_spend_log_for_background_response_retrieval_counts_tokens():
    """A background create answers queued carrying no usage, so its retrieval is the first and only
    place the job's tokens are ever visible. Zeroing that read bills the whole job nothing on any
    proxy that is not running the enterprise cost poller."""
    payload = _spend_log_for_call_type("aget_responses", background=True)

    assert payload["total_tokens"] == 6000


def test_spend_log_for_foreground_response_retrieval_still_counts_nothing():
    """Guards the test above against a blanket exemption: an explicit background=false read was
    already billed by its create and must stay at zero."""
    payload = _spend_log_for_call_type("aget_responses", background=False)

    assert payload["total_tokens"] == 0


def test_spend_log_for_response_creation_still_counts_tokens():
    """Guards the test above: the same response object must still be counted on the create path."""
    payload = _spend_log_for_call_type("aresponses")

    assert payload["total_tokens"] == 6000


REDACTED_RESPONSE_PLACEHOLDER: Final = {"text": "redacted-by-litellm"}
CONSTANT_ID_FROM_HASHED_PLACEHOLDER: Final = "00fcbef15a3b0097e14b0ca016ed30a0"


@pytest.mark.parametrize("call_type", ["aretrieve_batch", "acreate_file"])
def test_get_spend_logs_id_stays_unique_when_the_response_is_a_redaction_placeholder(call_type):
    """request_id is the LiteLLM_SpendLogs primary key and the flush inserts with
    skip_duplicates, so two calls must never derive the same id from identical response
    content. Message redaction replaces every body it cannot redact with one fixed
    placeholder, which is what a batch and a file body both become, so hashing the
    response collapsed all of them onto a single id and silently dropped every row
    after the first."""
    suffix = "_batch_cost" if call_type == "aretrieve_batch" else ""
    first = get_spend_logs_id(call_type, dict(REDACTED_RESPONSE_PLACEHOLDER), {"litellm_call_id": "call-id-1"})
    second = get_spend_logs_id(call_type, dict(REDACTED_RESPONSE_PLACEHOLDER), {"litellm_call_id": "call-id-2"})

    assert first == f"call-id-1{suffix}"
    assert second == f"call-id-2{suffix}"
    assert first != second
    assert first != CONSTANT_ID_FROM_HASHED_PLACEHOLDER
    assert second != CONSTANT_ID_FROM_HASHED_PLACEHOLDER


@pytest.mark.parametrize("call_type", ["aretrieve_batch", "acreate_file"])
def test_get_spend_logs_id_prefers_the_response_id_for_batch_and_file_calls(call_type):
    """A batch or file response that survives redaction carries its own id, so the row
    keys off that rather than the per-call id."""
    expected = "batch_abc123_batch_cost" if call_type == "aretrieve_batch" else "batch_abc123"
    assert get_spend_logs_id(call_type, {"id": "batch_abc123"}, {"litellm_call_id": "call-id-1"}) == expected


def test_get_logging_payload_gives_redacted_batch_and_file_rows_distinct_request_ids():
    """End to end at the payload level: a batch retrieve and a file create whose bodies
    were both flattened to the same redaction placeholder must still produce two
    insertable rows, each carrying its own spend."""
    payloads = [
        get_logging_payload(
            kwargs={
                "call_type": call_type,
                "model": model,
                "litellm_call_id": call_id,
                "litellm_params": {"metadata": {"user_api_key": "test-key"}},
            },
            response_obj=dict(REDACTED_RESPONSE_PLACEHOLDER),
            start_time=datetime.datetime.now(timezone.utc),
            end_time=datetime.datetime.now(timezone.utc),
        )
        for call_type, model, call_id in (
            ("aretrieve_batch", "global.anthropic.claude-haiku-4-5-20251001-v1:0", "call-id-batch"),
            ("acreate_file", "vertex_ai/gemini-2.5-flash", "call-id-file"),
        )
    ]
    request_ids = [payload["request_id"] for payload in payloads]

    assert request_ids == ["call-id-batch_batch_cost", "call-id-file"]
    assert len(set(request_ids)) == len(request_ids)
    assert CONSTANT_ID_FROM_HASHED_PLACEHOLDER not in request_ids


@pytest.mark.parametrize("call_type", ["aretrieve_batch", "acreate_file"])
def test_get_spend_logs_id_keys_off_batch_identity_when_the_body_was_redacted(call_type):
    """Retrieving one batch twice must produce one row, not two. Redaction strips the id
    off the response body, so the identity has to come from the standard logging payload,
    which is built from the unredacted response and keeps it. Falling through to the
    per-call id here would write a second row carrying the same batch's full cost and
    overstate spend by a multiple of how often the caller polled."""
    standard_logging_object = {"id": "batch_abc123"}
    first = get_spend_logs_id(
        call_type,
        dict(REDACTED_RESPONSE_PLACEHOLDER),
        {"litellm_call_id": "call-id-1", "standard_logging_object": standard_logging_object},
    )
    second = get_spend_logs_id(
        call_type,
        dict(REDACTED_RESPONSE_PLACEHOLDER),
        {"litellm_call_id": "call-id-2", "standard_logging_object": standard_logging_object},
    )

    expected = "batch_abc123_batch_cost" if call_type == "aretrieve_batch" else "batch_abc123"
    assert first == second == expected
    assert first != CONSTANT_ID_FROM_HASHED_PLACEHOLDER


def test_get_spend_logs_id_separates_distinct_batches_whose_bodies_were_both_redacted():
    """The flip side of idempotency: two different batches must not share a row just
    because redaction flattened both bodies to the same placeholder."""
    ids = [
        get_spend_logs_id(
            "aretrieve_batch",
            dict(REDACTED_RESPONSE_PLACEHOLDER),
            {"litellm_call_id": f"call-id-{index}", "standard_logging_object": {"id": batch_id}},
        )
        for index, batch_id in enumerate(("batch_first", "batch_second"))
    ]

    assert ids == ["batch_first_batch_cost", "batch_second_batch_cost"]


def test_get_spend_logs_id_prefers_the_response_id_over_the_standard_logging_id():
    """An unredacted response keeps deciding its own row key, so cache-hit ids and every
    other call type behave exactly as they did before."""
    assert (
        get_spend_logs_id(
            "acompletion",
            {"id": "chatcmpl-from-response"},
            {"litellm_call_id": "call-id-1", "standard_logging_object": {"id": "id-from-standard-payload"}},
        )
        == "chatcmpl-from-response"
    )


@pytest.mark.asyncio
async def test_spend_log_request_id_is_the_message_id_a_bridged_streaming_caller_was_streamed():
    """A streaming /v1/messages call against a non-Anthropic model is served a msg_ id the
    adapter mints itself, and it is the only request id that call ever shows the caller, so
    GET /spend/logs?request_id=msg_... has to land on the row."""
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.anthropic.pass_through.responses_adapters.streaming_iterator import (
        AnthropicResponsesStreamWrapper,
    )
    from litellm.types.llms.openai import (
        ResponseAPIUsage,
        ResponseCompletedEvent,
        ResponsesAPIResponse,
    )

    logging_obj = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.datetime.now(timezone.utc),
        litellm_call_id="6825cafe-0000-4000-8000-000000000001",
        function_id="1234",
    )
    logging_obj.optional_params = {}

    completed_response = ResponsesAPIResponse(
        id="resp_01Lit6825Bridged",
        object="response",
        created_at=1767225600,
        model="gpt-5.6",
        status="completed",
        output=[
            {
                "id": "msg_bridged_output",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "epsilon", "annotations": []}],
            }
        ],
        usage=ResponseAPIUsage(input_tokens=12, output_tokens=5, total_tokens=17),
    )

    async def _responses_stream():
        yield {"type": "response.created"}
        yield {"type": "response.output_text.delta", "item_id": "msg_bridged_output", "delta": "epsilon"}
        yield ResponseCompletedEvent(type="response.completed", response=completed_response)

    wrapper = AnthropicResponsesStreamWrapper(
        responses_stream=_responses_stream(),
        model="gpt-5.6",
        litellm_logging_obj=logging_obj,
    )
    sse_frames = [frame.decode() async for frame in wrapper.async_anthropic_sse_wrapper()]

    message_start_frames = [f for f in sse_frames if f.startswith("event: message_start\n")]
    assert len(message_start_frames) == 1
    streamed_message_id = json.loads(message_start_frames[0].split("data: ", 1)[1])["message"]["id"]
    assert streamed_message_id.startswith("msg_")

    _, _, logged_response = logging_obj._success_handler_helper_fn(
        result=ResponseCompletedEvent(type="response.completed", response=completed_response),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert logged_response.id == streamed_message_id
    payload = get_logging_payload(
        kwargs={
            "call_type": "anthropic_messages",
            "model": "gpt-5.6",
            "litellm_call_id": "6825cafe-0000-4000-8000-000000000001",
            "litellm_params": {"metadata": {"user_api_key": "test-key"}},
        },
        response_obj=logged_response,
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    assert payload["request_id"] == streamed_message_id


@pytest.mark.asyncio
async def test_spend_log_request_id_is_untouched_when_no_message_id_was_streamed():
    """Only the bridged streaming adapter mints a msg_ id of its own, so every other
    /v1/messages call must keep the id its own response carried."""
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.llms.openai import (
        ResponseAPIUsage,
        ResponseCompletedEvent,
        ResponsesAPIResponse,
    )

    logging_obj = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime.datetime.now(timezone.utc),
        litellm_call_id="6825cafe-0000-4000-8000-000000000002",
        function_id="1234",
    )
    logging_obj.optional_params = {}

    completed_response = ResponsesAPIResponse(
        id="resp_01Lit6825Unbridged",
        object="response",
        created_at=1767225600,
        model="gpt-5.6",
        status="completed",
        output=[
            {
                "id": "msg_unbridged_output",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "epsilon", "annotations": []}],
            }
        ],
        usage=ResponseAPIUsage(input_tokens=12, output_tokens=5, total_tokens=17),
    )

    _, _, logged_response = logging_obj._success_handler_helper_fn(
        result=ResponseCompletedEvent(type="response.completed", response=completed_response),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert logged_response.id
    assert not logged_response.id.startswith("msg_")


def test_batch_cost_row_does_not_collide_with_the_batch_creation_row():
    """Creating a batch writes a row keyed by the batch's own id, so keying the cost row
    the same way makes the insert a duplicate of it. request_id is the primary key and the
    flush skips duplicates, so the cost row is dropped with no error and the batch is
    billed nothing. Observed against a live proxy: the poller computed and flushed the
    cost, and the only row carrying that id was the acreate_batch row written when the
    batch was submitted."""
    batch_id = "bGl0ZWxsbV9wcm94eTttb2RlbF9pZDphYmM7bGxtX2JhdGNoX2lkOnh5eg"

    creation_row_id = get_spend_logs_id("acreate_batch", {"id": batch_id}, {"litellm_call_id": "call-create"})
    cost_row_id = get_spend_logs_id(
        "aretrieve_batch",
        dict(REDACTED_RESPONSE_PLACEHOLDER),
        {"litellm_call_id": "call-poller", "standard_logging_object": {"id": batch_id}},
    )

    assert creation_row_id == batch_id
    assert cost_row_id != creation_row_id
    assert cost_row_id == f"{batch_id}_batch_cost"


def test_batch_cost_row_id_is_stable_across_repeated_accounting():
    """The cost row stays keyed to the batch, so accounting the same batch twice collapses
    to one row instead of billing it twice."""
    standard_logging_object = {"id": "batch_same"}
    ids = [
        get_spend_logs_id(
            "aretrieve_batch",
            dict(REDACTED_RESPONSE_PLACEHOLDER),
            {"litellm_call_id": f"call-{index}", "standard_logging_object": standard_logging_object},
        )
        for index in range(2)
    ]

    assert ids[0] == ids[1] == "batch_same_batch_cost"


def _make_failed_request_standard_logging_payload() -> StandardLoggingPayload:
    base: Final = _make_standard_logging_payload_with_usage_object(usage_object={})
    return cast(
        StandardLoggingPayload,
        {
            **base,
            "status": "failure",
            "call_type": "aresponses",
            "model_id": "mid-123",
            "model_group": "group-x",
            "api_base": "https://api.openai.com/v1/responses",
            "custom_llm_provider": "openai",
        },
    )


def test_get_logging_payload_failed_request_falls_back_to_standard_logging_payload():
    """Failed-request kwargs from the proxy failure hook carry no deployment info
    (LIT-5795), so the attribution columns must come from the failure-time
    standard_logging_object."""
    payload = get_logging_payload(
        kwargs={
            "model": "group-x",
            "litellm_params": {"metadata": {"user_api_key": "test-key", "status": "failure"}},
            "standard_logging_object": _make_failed_request_standard_logging_payload(),
        },
        response_obj={},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    assert payload["model_id"] == "mid-123"
    assert payload["model_group"] == "group-x"
    assert payload["api_base"] == "https://api.openai.com/v1/responses"
    assert payload["custom_llm_provider"] == "openai"


def test_get_logging_payload_request_kwargs_win_over_standard_logging_payload():
    payload = get_logging_payload(
        kwargs={
            "model": "group-y",
            "custom_llm_provider": "anthropic",
            "litellm_params": {
                "api_base": "https://kwargs.example.com",
                "metadata": {
                    "user_api_key": "test-key",
                    "model_group": "kwargs-group",
                    "model_info": {"id": "kwargs-mid"},
                },
            },
            "standard_logging_object": _make_failed_request_standard_logging_payload(),
        },
        response_obj={},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    assert payload["model_id"] == "kwargs-mid"
    assert payload["model_group"] == "kwargs-group"
    assert payload["api_base"] == "https://kwargs.example.com"
    assert payload["custom_llm_provider"] == "anthropic"


def test_get_logging_payload_failed_request_without_standard_logging_payload_leaves_fields_empty():
    payload = get_logging_payload(
        kwargs={
            "model": "group-x",
            "litellm_params": {"metadata": {"user_api_key": "test-key", "status": "failure"}},
        },
        response_obj={},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    assert payload["model_id"] == ""
    assert payload["model_group"] == ""
    assert payload["api_base"] == ""
    assert payload["custom_llm_provider"] == ""


def _router_rejected_failure_payload(model_group: str, llm_router: litellm.Router | None) -> SpendLogsPayload:
    return get_logging_payload(
        kwargs={
            "model": model_group,
            "litellm_params": {
                "metadata": {"user_api_key": "test-key", "model_group": model_group, "status": "failure"}
            },
        },
        response_obj={},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
        llm_router=llm_router,
    )


_ProviderResolution = tuple[str, str, str | None, str | None]


def _router_init_provider_stub(
    model: str,
    custom_llm_provider: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    litellm_params: GenericLiteLLMParams | None = None,
) -> _ProviderResolution:
    prefix, _, suffix = model.partition("/")
    return (suffix or model, custom_llm_provider or (prefix if suffix else "openai"), api_base, api_key)


def _oauth_tripwire(resolution_attempts: list[str]) -> Callable[..., _ProviderResolution]:
    def _trip(
        model: str,
        custom_llm_provider: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> _ProviderResolution:
        resolution_attempts.append(model)
        raise AssertionError("get_llm_provider would run the OAuth device flow")

    return _trip


def _openai_and_anthropic_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {"model_name": "openai-group", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-a"}},
            {"model_name": "openai-group", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-b"}},
            {"model_name": "mixed-group", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-a"}},
            {
                "model_name": "mixed-group",
                "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "sk-c"},
            },
        ]
    )


@pytest.mark.parametrize(
    "model_group,expected_provider",
    [("openai-group", "openai"), ("mixed-group", ""), ("not-in-router", "")],
)
def test_get_logging_payload_router_rejected_request_takes_provider_from_model_group(
    model_group: str, expected_provider: str
):
    payload = _router_rejected_failure_payload(model_group, _openai_and_anthropic_router())

    assert payload["model_group"] == model_group
    assert payload["custom_llm_provider"] == expected_provider


def test_get_logging_payload_router_rejected_request_without_router_leaves_provider_empty():
    assert _router_rejected_failure_payload("openai-group", None)["custom_llm_provider"] == ""


@pytest.mark.parametrize(
    "litellm_params,expected_provider",
    [
        ({"model": "github_copilot/gpt-4o"}, "github_copilot"),
        ({"model": "gpt-5", "custom_llm_provider": "chatgpt"}, "chatgpt"),
    ],
)
def test_get_logging_payload_inferred_provider_never_resolves_declared_authenticating_providers(
    monkeypatch: pytest.MonkeyPatch, litellm_params: dict[str, str], expected_provider: str
):
    resolution_attempts: list[str] = []

    monkeypatch.setattr(litellm, "get_llm_provider", _router_init_provider_stub)
    llm_router = litellm.Router(model_list=[{"model_name": "oauth-group", "litellm_params": litellm_params}])
    monkeypatch.setattr(litellm, "get_llm_provider", _oauth_tripwire(resolution_attempts))

    payload = _router_rejected_failure_payload("oauth-group", llm_router)

    assert payload["custom_llm_provider"] == expected_provider
    assert resolution_attempts == []


@pytest.mark.parametrize(
    "litellm_params",
    [
        {"model": "github_copilot/gpt-4o"},
        {"model": "gpt-5", "custom_llm_provider": "chatgpt"},
        {"model": "openai/gpt-4o-mini", "api_key": "sk-a"},
    ],
)
def test_get_logging_payload_inferred_provider_honours_global_litellm_proxy_override(
    monkeypatch: pytest.MonkeyPatch, litellm_params: dict[str, str]
):
    monkeypatch.setattr(litellm, "get_llm_provider", _router_init_provider_stub)
    llm_router = litellm.Router(model_list=[{"model_name": "proxied-group", "litellm_params": litellm_params}])
    monkeypatch.setattr(litellm, "get_llm_provider", _oauth_tripwire([]))
    monkeypatch.setattr(litellm, "use_litellm_proxy", True)

    payload = _router_rejected_failure_payload("proxied-group", llm_router)

    assert payload["custom_llm_provider"] == "litellm_proxy"


def test_get_logging_payload_router_rejected_request_for_unresolvable_deployment_leaves_provider_empty(
    monkeypatch: pytest.MonkeyPatch,
):
    with monkeypatch.context() as router_init:
        router_init.setattr(litellm, "get_llm_provider", _router_init_provider_stub)
        llm_router = litellm.Router(
            model_list=[{"model_name": "opaque-group", "litellm_params": {"model": "my-unprefixed-model"}}]
        )

    payload = _router_rejected_failure_payload("opaque-group", llm_router)

    assert payload["model_group"] == "opaque-group"
    assert payload["custom_llm_provider"] == ""


def test_get_logging_payload_inferred_provider_does_not_rewrite_spend_log_model():
    llm_router = litellm.Router(
        model_list=[
            {
                "model_name": "bedrock-group",
                "litellm_params": {
                    "model": "bedrock/anthropic.claude-3-5-haiku-20241022-v1:0",
                    "aws_region_name": "us-east-1",
                },
            },
            {
                "model_name": "bedrock-group",
                "litellm_params": {
                    "model": "bedrock/anthropic.claude-3-5-haiku-20241022-v1:0",
                    "aws_region_name": "us-west-2",
                },
            },
        ]
    )

    payload = _router_rejected_failure_payload("bedrock-group", llm_router)

    assert payload["custom_llm_provider"] == "bedrock"
    assert payload["model"] == "bedrock-group"


def test_get_logging_payload_logged_provider_wins_over_model_group_provider():
    payload = get_logging_payload(
        kwargs={
            "model": "openai-group",
            "litellm_params": {"metadata": {"user_api_key": "test-key", "model_group": "openai-group"}},
            "standard_logging_object": {
                **_make_failed_request_standard_logging_payload(),
                "model_group": "openai-group",
                "custom_llm_provider": "azure",
            },
        },
        response_obj={},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
        llm_router=_openai_and_anthropic_router(),
    )

    assert payload["custom_llm_provider"] == "azure"


class _ModelRouterSpendLogKwargs(TypedDict):
    model: ReadOnly[str]
    litellm_params: ReadOnly[dict[str, dict[str, str]]]
    standard_logging_object: ReadOnly[StandardLoggingPayload]


def _model_router_spend_log_kwargs(slp_model: str | None) -> _ModelRouterSpendLogKwargs:
    standard_logging_payload: Final = cast(
        StandardLoggingPayload,
        {
            "model": slp_model,
            "metadata": {},
            "model_map_information": StandardLoggingModelInformation(
                model_map_key="azure_ai/model_router", model_map_value=None
            ),
        },
    )
    return {
        "model": "azure_ai/model_router/model-router",
        "litellm_params": {"metadata": {"user_api_key": "sk-test-key"}},
        "standard_logging_object": standard_logging_payload,
    }


def test_get_logging_payload_uses_standard_logging_payload_model():
    payload = get_logging_payload(
        kwargs=_model_router_spend_log_kwargs(slp_model="azure_ai/gpt-5-mini"),
        response_obj={},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    assert payload["model"] == "azure_ai/gpt-5-mini"


def test_get_logging_payload_falls_back_to_kwargs_model_when_slp_model_missing():
    payload = get_logging_payload(
        kwargs=_model_router_spend_log_kwargs(slp_model=None),
        response_obj={},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    assert payload["model"] == "azure_ai/model_router/model-router"


@patch("litellm.proxy.proxy_server.master_key", None)
@patch("litellm.proxy.proxy_server.general_settings", {})
def test_get_logging_payload_empty_key_slp_none_is_empty_string_not_none_literal():
    kwargs = {
        "model": "openai/gpt-4.1",
        "messages": [{"role": "user", "content": "Hello"}],
        "call_type": "acompletion",
        "litellm_params": {
            "metadata": {
                "user_api_key_user_id": "test_user",
            }
        },
    }
    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=Exception("error"),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert payload["api_key"] == "", (
        f"Expected empty string but got {payload['api_key']!r}; "
        "dropping _redact_logged_api_key's 'or \"\"' guard would yield 'None' here"
    )


def test_get_spend_logs_metadata_sibling_fields_preserved():
    raw = "anthropic-raw-key-xyz"
    meta = _get_spend_logs_metadata(
        {
            "user_api_key": raw,
            "user_api_key_alias": "my-alias",
            "user_api_key_team_id": "team-123",
        }
    )
    assert meta["user_api_key"] == hash_token(raw)
    assert meta["user_api_key_alias"] == "my-alias"
    assert meta["user_api_key_team_id"] == "team-123"


def test_redact_logged_api_key_partial_sha256_is_hashed():
    partial_hex = "a" * 63
    result = _redact_logged_api_key(partial_hex)
    assert result is not None
    assert result != partial_hex
    assert len(result) == 64
    assert result == hash_token(partial_hex)


def test_redact_logged_api_key_bearer_already_hashed_passes_through_with_flag():
    already_hashed = hash_token("sk-some-key")
    assert len(already_hashed) == 64
    result = _redact_logged_api_key(f"Bearer {already_hashed}", already_redacted=True)
    assert result == already_hashed
    assert hash_token(already_hashed) != result


def test_redact_logged_api_key_bearer_sha256_without_flag_is_hashed():
    already_hashed = hash_token("sk-some-key")
    assert len(already_hashed) == 64
    result = _redact_logged_api_key(f"Bearer {already_hashed}")
    assert result is not None
    assert result != already_hashed
    assert result == hash_token(already_hashed)


def test_autorouter_savings_flow_from_logging_payload_into_spend_log_metadata():
    """The figure the logging path computed is what the spend writer reads back, so it
    is threaded from the StandardLoggingPayload like cost_breakdown, never re-derived."""
    payload = get_logging_payload(
        kwargs={
            "model": "gpt-4o-mini",
            "litellm_params": {"metadata": {"user_api_key": "test-key"}},
            "standard_logging_object": {"autorouter_savings": 0.42, "metadata": {}, "model_map_information": None},
        },
        response_obj=litellm.ModelResponse(id="chatcmpl-ar-savings", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["autorouter_savings"] == 0.42


@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
def test_caller_forged_autorouter_savings_is_discarded(bucket):
    """The raw request bucket is client-writable and _get_spend_logs_metadata projects
    every SpendLogsMetadata key from it, so the logging payload's value must overwrite
    unconditionally or a caller could report savings the router never produced."""
    payload = get_logging_payload(
        kwargs={
            "model": "gpt-4o-mini",
            "litellm_params": {bucket: {"user_api_key": "test-key", "autorouter_savings": 999.0}},
        },
        response_obj=litellm.ModelResponse(id="chatcmpl-forged-savings", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["autorouter_savings"] is None


def test_get_logging_payload_includes_fallback_info_in_spend_logs_metadata():
    """
    Test that fallback info (attempted_fallbacks, original_model_group) from metadata
    is included in the spend logs metadata JSON.
    """
    kwargs = {
        "model": "gpt-3.5-turbo",
        "litellm_params": {
            "metadata": {
                "user_api_key": "sk-test-key",
                "attempted_fallbacks": 2,
                "original_model_group": "azure-gpt-fallback",
            }
        },
        "standard_logging_object": StandardLoggingPayload(
            id="test-fallback-123",
            call_type="completion",
            stream=False,
            response_cost=0.001,
            status="success",
            total_tokens=100,
            prompt_tokens=50,
            completion_tokens=50,
            startTime=1234567890.0,
            endTime=1234567891.0,
            completionStartTime=None,
            model_map_information=StandardLoggingModelInformation(model_map_key="gpt-3.5-turbo", model_map_value=None),
            model="gpt-3.5-turbo",
            model_id="model-123",
            model_group="openai",
            custom_llm_provider="openai",
            api_base="https://api.openai.com",
            metadata=StandardLoggingMetadata(
                user_api_key_hash="test_hash",
                user_api_key_alias=None,
                user_api_key_team_id=None,
                user_api_key_org_id=None,
                user_api_key_user_id=None,
                user_api_key_team_alias=None,
                spend_logs_metadata=None,
                requester_ip_address=None,
                requester_metadata=None,
                user_api_key_end_user_id=None,
            ),
            cache_hit=False,
            cache_key=None,
            saved_cache_cost=0.0,
            request_tags=[],
            end_user=None,
            requester_ip_address=None,
            messages=[],
            response={},
            error_str=None,
            model_parameters={},
            hidden_params=StandardLoggingHiddenParams(
                model_id="model-123",
                cache_key=None,
                api_base="https://api.openai.com",
                response_cost="0.001",
                litellm_overhead_time_ms=None,
                additional_headers=None,
                batch_models=None,
                litellm_model_name=None,
                usage_object=None,
            ),
        ),
    }

    response_obj = {
        "id": "test-response-retry",
        "choices": [{"message": {"content": "Hello!"}}],
        "usage": {
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
        },
    }

    start_time = datetime.datetime.now(timezone.utc)
    end_time = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=response_obj,
        start_time=start_time,
        end_time=end_time,
    )

    metadata = json.loads(payload["metadata"])

    assert metadata.get("attempted_fallbacks") == 2, (
        f"Expected attempted_fallbacks=2, got {metadata.get('attempted_fallbacks')}"
    )
    assert metadata.get("original_model_group") == "azure-gpt-fallback", (
        f"Expected original_model_group=azure-gpt-fallback, got {metadata.get('original_model_group')}"
    )


def test_get_logging_payload_handles_missing_fallback_info_gracefully():
    """
    Test that fallback fields are None when not present in metadata (backward compatibility).
    """
    kwargs = {
        "model": "gpt-3.5-turbo",
        "litellm_params": {
            "metadata": {
                "user_api_key": "sk-test-key",
            }
        },
        "standard_logging_object": StandardLoggingPayload(
            id="test-no-fallback-456",
            call_type="completion",
            stream=False,
            response_cost=0.001,
            status="success",
            total_tokens=100,
            prompt_tokens=50,
            completion_tokens=50,
            startTime=1234567890.0,
            endTime=1234567891.0,
            completionStartTime=None,
            model_map_information=StandardLoggingModelInformation(model_map_key="gpt-3.5-turbo", model_map_value=None),
            model="gpt-3.5-turbo",
            model_id="model-123",
            model_group="openai",
            custom_llm_provider="openai",
            api_base="https://api.openai.com",
            metadata=StandardLoggingMetadata(
                user_api_key_hash="test_hash",
                user_api_key_alias=None,
                user_api_key_team_id=None,
                user_api_key_org_id=None,
                user_api_key_user_id=None,
                user_api_key_team_alias=None,
                spend_logs_metadata=None,
                requester_ip_address=None,
                requester_metadata=None,
                user_api_key_end_user_id=None,
            ),
            cache_hit=False,
            cache_key=None,
            saved_cache_cost=0.0,
            request_tags=[],
            end_user=None,
            requester_ip_address=None,
            messages=[],
            response={},
            error_str=None,
            model_parameters={},
            hidden_params=StandardLoggingHiddenParams(
                model_id="model-123",
                cache_key=None,
                api_base="https://api.openai.com",
                response_cost="0.001",
                litellm_overhead_time_ms=None,
                additional_headers=None,
                batch_models=None,
                litellm_model_name=None,
                usage_object=None,
            ),
        ),
    }

    response_obj = {
        "id": "test-response-no-fallback",
        "choices": [{"message": {"content": "Hello!"}}],
        "usage": {
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
        },
    }

    start_time = datetime.datetime.now(timezone.utc)
    end_time = datetime.datetime.now(timezone.utc)

    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=response_obj,
        start_time=start_time,
        end_time=end_time,
    )

    metadata = json.loads(payload["metadata"])

    assert metadata.get("attempted_fallbacks") is None, "attempted_fallbacks should be None when not provided"
    assert metadata.get("original_model_group") is None, "original_model_group should be None when not provided"


@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
def test_injected_cache_breakpoints_survive_into_spend_log_metadata(bucket):
    """The injection marker only gates savings if it reaches the spend-log row.

    _get_spend_logs_metadata projects onto SpendLogsMetadata.__annotations__, so an
    undeclared key is dropped silently. Both buckets are covered because chat routes
    stamp metadata while /v1/messages routes stamp litellm_metadata, and
    record_gateway_injection writes into whichever the request carries.
    """
    payload = get_logging_payload(
        kwargs={
            "model": "claude-sonnet-5",
            "litellm_params": {
                bucket: {
                    "user_api_key": "test-key",
                    "litellm_gateway_injected_cache": "dep-of-this-row",
                }
            },
        },
        response_obj=litellm.ModelResponse(id="chatcmpl-injected", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["litellm_gateway_injected_cache"] == "dep-of-this-row"


def test_passthrough_caching_carries_no_injection_marker():
    """The negative class the gate depends on: a request whose cache_control the client
    supplied must read as unmarked, not merely unlabelled by accident."""
    payload = get_logging_payload(
        kwargs={
            "model": "claude-sonnet-5",
            "litellm_params": {"metadata": {"user_api_key": "test-key"}},
        },
        response_obj=litellm.ModelResponse(id="chatcmpl-passthrough", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["litellm_gateway_injected_cache"] is None


def _routed_call_kwargs(model_info: Mapping[str, object]) -> dict[str, object]:
    return {
        "model": "claude-haiku-4-5",
        "custom_llm_provider": "azure_ai",
        "litellm_call_id": "router-corr-123",
        "litellm_params": {
            "metadata": {
                "user_api_key": "test-key",
                "model_group": "internal-router/gpt-5.4",
                "deployment": "azure_ai/claude-haiku-4-5",
                "model_info": model_info,
            }
        },
    }


def test_router_metadata_stamped_for_internal_router_model_deployment():
    """A deployment flagged model_info.internal_router_model gets a router_metadata
    block correlating the requested model group with the selected deployment."""
    payload = get_logging_payload(
        kwargs=_routed_call_kwargs({"id": "mi-1", "internal_router_model": True}),
        response_obj=litellm.ModelResponse(id="chatcmpl-router-meta", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["router_metadata"] == {
        "requested_model": "internal-router/gpt-5.4",
        "selected_model": "azure_ai/claude-haiku-4-5",
        "selected_provider": "azure_ai",
        "router_correlation_id": "router-corr-123",
    }


def test_router_metadata_absent_without_internal_router_model_flag():
    payload = get_logging_payload(
        kwargs=_routed_call_kwargs({"id": "mi-1"}),
        response_obj=litellm.ModelResponse(id="chatcmpl-unflagged", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["router_metadata"] is None


@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
def test_caller_forged_router_metadata_is_discarded(bucket):
    """The raw request bucket is client-writable and _get_spend_logs_metadata projects
    every SpendLogsMetadata key from it, so the server-derived value must overwrite
    unconditionally or a caller could plant router provenance the router never produced."""
    payload = get_logging_payload(
        kwargs={
            "model": "gpt-4o-mini",
            "litellm_params": {
                bucket: {
                    "user_api_key": "test-key",
                    "router_metadata": {"requested_model": "forged", "router_correlation_id": "forged-id"},
                }
            },
        },
        response_obj=litellm.ModelResponse(id="chatcmpl-forged-router-meta", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["router_metadata"] is None


ANTHROPIC_MESSAGES_RESPONSE: Final = {
    "id": "msg_01Lit6806NonStreaming",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-4-5",
    "content": [{"type": "text", "text": "epsilon"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 14, "output_tokens": 4},
}

ANTHROPIC_MESSAGES_SSE_CHUNKS: Final = (
    'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_01Lit6806Streaming",'
    '"type":"message","role":"assistant","model":"claude-haiku-4-5","content":[],'
    '"usage":{"input_tokens":14,"output_tokens":1}}}\n\n',
    'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
    '"content_block":{"type":"text","text":""}}\n\n',
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    '"delta":{"type":"text_delta","text":"epsilon"}}\n\n',
    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
    '"usage":{"output_tokens":4}}\n\n',
    'event: message_stop\ndata: {"type":"message_stop"}\n\n',
)


def _anthropic_messages_logging_obj(*, stream: bool) -> Any:
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj = Logging(
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        call_type="anthropic_messages",
        start_time=datetime.datetime.now(timezone.utc),
        litellm_call_id="6806cafe-0000-4000-8000-000000000001",
        function_id="1234",
    )
    logging_obj.optional_params = {}
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    return logging_obj


def _spend_log_request_id(response_obj: Any, kwargs: dict) -> str:
    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=response_obj,
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    return payload["request_id"]


def test_spend_log_request_id_is_the_message_id_a_non_streaming_messages_caller_received():
    """
    POST /v1/messages hands the caller `id: msg_...`, the only request id they ever see, so
    GET /spend/logs?request_id=msg_... has to find the row.
    """
    logging_obj = _anthropic_messages_logging_obj(stream=False)

    logged_response = logging_obj._handle_anthropic_messages_response_logging(result=ANTHROPIC_MESSAGES_RESPONSE)

    assert logged_response.id == "msg_01Lit6806NonStreaming"
    assert (
        _spend_log_request_id(
            response_obj=logged_response,
            kwargs={
                "call_type": "anthropic_messages",
                "model": "claude-haiku-4-5",
                "litellm_call_id": "6806cafe-0000-4000-8000-000000000001",
                "litellm_params": {"metadata": {"user_api_key": "test-key"}},
            },
        )
        == "msg_01Lit6806NonStreaming"
    )


def test_spend_log_request_id_is_the_message_id_a_streaming_messages_caller_received():
    """
    The streaming leg of /v1/messages logs through the Anthropic passthrough handler, which used
    to stamp litellm_call_id over the msg_ id carried by the message_start event.
    """
    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
        AnthropicPassthroughLoggingHandler,
    )
    from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType

    logging_obj = _anthropic_messages_logging_obj(stream=True)
    logging_obj.model_call_details["stream"] = True

    logged = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "claude-haiku-4-5"},
        endpoint_type=EndpointType.ANTHROPIC,
        start_time=datetime.datetime.now(timezone.utc),
        all_chunks=list(ANTHROPIC_MESSAGES_SSE_CHUNKS),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert logged["result"].id == "msg_01Lit6806Streaming"
    assert (
        _spend_log_request_id(
            response_obj=logged["result"],
            kwargs={
                **logged["kwargs"],
                "call_type": "anthropic_messages",
                "litellm_call_id": "6806cafe-0000-4000-8000-000000000001",
                "litellm_params": {"metadata": {"user_api_key": "test-key"}},
            },
        )
        == "msg_01Lit6806Streaming"
    )


def test_spend_log_request_id_still_falls_back_to_litellm_call_id_without_a_provider_id():
    """
    Anthropic-compatible upstreams that omit `id` must keep landing on litellm_call_id rather
    than on a fresh chatcmpl- uuid nobody can look up.
    """
    logging_obj = _anthropic_messages_logging_obj(stream=True)
    logging_obj.model_call_details["stream"] = True

    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
        AnthropicPassthroughLoggingHandler,
    )

    AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
        litellm_model_response=litellm.ModelResponse(id="chatcmpl-generated"),
        model="claude-haiku-4-5",
        kwargs={},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
        logging_obj=logging_obj,
    )
    assert logging_obj.model_call_details["complete_streaming_response"].id == ("6806cafe-0000-4000-8000-000000000001")


def test_spend_log_request_id_for_chat_completions_is_untouched():
    """
    /v1/chat/completions callers look their rows up by the chatcmpl- id in the response body.
    """
    assert (
        _spend_log_request_id(
            response_obj=litellm.ModelResponse(id="chatcmpl-EJvWIw3DAhuKYuwp3jJI4Pnhp2vjv", choices=[]),
            kwargs={
                "call_type": "acompletion",
                "model": "gpt-5.6",
                "litellm_call_id": "6806cafe-0000-4000-8000-000000000002",
                "litellm_params": {"metadata": {"user_api_key": "test-key"}},
            },
        )
        == "chatcmpl-EJvWIw3DAhuKYuwp3jJI4Pnhp2vjv"
    )


def test_spend_log_request_id_is_the_response_id_a_bridged_messages_caller_received():
    """
    /v1/messages against a non-Anthropic model answers with the Responses id the caller then
    looks their row up by, so the row must not fall back to a fresh chatcmpl- uuid.
    """
    from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse

    logging_obj = _anthropic_messages_logging_obj(stream=False)
    bridged_response = ResponsesAPIResponse(
        id="resp_01Lit6806Bridged",
        object="response",
        created_at=1767225600,
        model="gpt-5.6",
        status="completed",
        output=[
            {
                "id": "msg_bridged_output",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "delta", "annotations": []}],
            }
        ],
        usage=ResponseAPIUsage(input_tokens=13, output_tokens=5, total_tokens=18),
    )

    logged_response = logging_obj._handle_anthropic_messages_response_logging(result=bridged_response)

    assert logged_response.id == "resp_01Lit6806Bridged"
    assert (
        _spend_log_request_id(
            response_obj=logged_response,
            kwargs={
                "call_type": "anthropic_messages",
                "model": "gpt-5.6",
                "litellm_call_id": "6806cafe-0000-4000-8000-000000000003",
                "litellm_params": {"metadata": {"user_api_key": "test-key"}},
            },
        )
        == "resp_01Lit6806Bridged"
    )


def test_failed_agent_request_keeps_registered_display_name():
    agent_model: Final = "a2a_agent/Research Agent"
    payload: Final = get_logging_payload(
        kwargs={
            "model": agent_model,
            "call_type": "asend_message",
            "litellm_params": {
                "metadata": {"model_group": agent_model, "model_info": {"id": "registered-agent"}, "status": "failure"}
            },
        },
        response_obj=ValueError("Agent action denied"),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    assert payload["model"] == agent_model
    assert payload["status"] == "failure"
    assert payload["model_id"] == "registered-agent"


_CLI_SESSION_ALIAS: Final = "cli-session-alice"
_CLI_SESSION_TOKEN: Final = "cli-session-Qm7xJ2kP9sLw4vT1nR8yAa"


def _cli_session_request_metadata(logged_key: str) -> dict[str, str]:
    return {
        "user_api_key": logged_key,
        "user_api_key_hash": logged_key,
        "user_api_key_alias": _CLI_SESSION_ALIAS,
        "user_api_key_user_id": "alice",
    }


@pytest.mark.parametrize("call_type", ["acompletion", "anthropic_messages", "aresponses"])
def test_get_logging_payload_attributes_a_cli_session_to_its_alias(call_type: str):
    payload = get_logging_payload(
        kwargs={
            "call_type": call_type,
            "model": "gpt-5.4-nano",
            "response_cost": 0.00001,
            "litellm_params": {"metadata": _cli_session_request_metadata(_CLI_SESSION_ALIAS)},
        },
        response_obj=litellm.ModelResponse(id=f"{call_type}-1", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert payload["api_key"] == _CLI_SESSION_ALIAS
    assert json.loads(payload["metadata"])["user_api_key"] == _CLI_SESSION_ALIAS
    assert json.loads(payload["metadata"])["user_api_key_alias"] == _CLI_SESSION_ALIAS


@pytest.mark.parametrize("call_type", ["acompletion", "anthropic_messages", "aresponses"])
def test_get_logging_payload_never_lands_a_raw_cli_session_token(call_type: str):
    payload = get_logging_payload(
        kwargs={
            "call_type": call_type,
            "model": "gpt-5.4-nano",
            "litellm_params": {"metadata": _cli_session_request_metadata(_CLI_SESSION_TOKEN)},
        },
        response_obj=litellm.ModelResponse(id=f"{call_type}-2", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert payload["api_key"] == hash_token(_CLI_SESSION_TOKEN)
    assert json.loads(payload["metadata"])["user_api_key"] == hash_token(_CLI_SESSION_TOKEN)


def test_redact_logged_api_key_cli_session_alias_needs_alias_provenance():
    assert _redact_logged_api_key(_CLI_SESSION_ALIAS, already_redacted=True, key_alias=_CLI_SESSION_ALIAS) == (
        _CLI_SESSION_ALIAS
    )
    assert _redact_logged_api_key(_CLI_SESSION_ALIAS, already_redacted=True) == hash_token(_CLI_SESSION_ALIAS)
    assert _redact_logged_api_key(_CLI_SESSION_ALIAS, key_alias=_CLI_SESSION_ALIAS) == hash_token(_CLI_SESSION_ALIAS)
    assert _redact_logged_api_key("alice", already_redacted=True, key_alias="alice") == hash_token("alice")


def test_azure_spillover_stamped_from_response_headers():
    """Raw provider response headers on the logging kwargs mark the request as spilled."""
    kwargs: Final = {
        **_routed_call_kwargs({"id": "mi-1"}),
        "response_headers": {
            "x-ms-is-spilled-over": "true",
            "x-ms-spillover-from-deployment": "my-ptu",
        },
    }
    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=litellm.ModelResponse(id="chatcmpl-spill-raw", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["azure_spillover"] == {"from_deployment": "my-ptu"}


def test_azure_spillover_stamped_from_standard_logging_additional_headers():
    """Streaming requests carry the processed llm_provider- headers on the standard payload."""
    kwargs: Final = {
        **_routed_call_kwargs({"id": "mi-1"}),
        "standard_logging_object": {
            "hidden_params": {
                "additional_headers": {
                    "llm_provider-x-ms-is-spilled-over": "true",
                    "llm_provider-x-ms-spillover-from-deployment": "my-ptu",
                }
            },
            "metadata": {},
            "model_map_information": None,
        },
    }
    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj=litellm.ModelResponse(id="chatcmpl-spill-sl", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["azure_spillover"] == {"from_deployment": "my-ptu"}


def test_azure_spillover_absent_without_spillover_headers():
    payload = get_logging_payload(
        kwargs=_routed_call_kwargs({"id": "mi-1"}),
        response_obj=litellm.ModelResponse(id="chatcmpl-no-spill", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    metadata = json.loads(payload["metadata"])
    assert metadata["azure_spillover"] is None


@pytest.mark.parametrize("auth_entries", ["fresh", "last_good", None])
def test_auth_entries_reach_the_spend_log_row(auth_entries):
    user_api_key_dict: Final = UserAPIKeyAuth()
    user_api_key_dict.auth_entries = auth_entries
    payload = get_logging_payload(
        kwargs={
            "call_type": "acompletion",
            "model": "gpt-5.4-nano",
            "litellm_params": {
                "metadata": dict(LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict))
            },
        },
        response_obj=litellm.ModelResponse(id="chatcmpl-auth-entries", choices=[], usage=litellm.Usage()),
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )

    assert json.loads(payload["metadata"])["user_api_key_auth_entries"] == auth_entries


def test_baseline_estimate_metadata_comes_from_the_logging_stamp() -> None:
    supplied: Final = MappingProxyType({"version": 1, "status": "estimated", "reason": "caller_supplied"})
    recorded: Final = MappingProxyType({"version": 1, "status": "unknown", "reason": "history_unavailable"})
    result: Final = _get_spend_logs_metadata(
        {"autorouter_savings": 999.0, "autorouter_savings_estimate": supplied},
        autorouter_savings=None,
        autorouter_savings_estimate=recorded,
    )
    assert result["autorouter_savings"] is None
    assert result["autorouter_savings_estimate"] == recorded
    absent: Final = _get_spend_logs_metadata({"autorouter_savings_estimate": supplied})
    assert absent["autorouter_savings_estimate"] is None


@pytest.mark.parametrize("billing_agent", [None, "authenticated-agent"])
def test_untrusted_agent_label_cannot_replace_verified_billing_identity(billing_agent: str | None) -> None:
    kwargs = {
        "model": "gpt-4",
        "litellm_params": {
            "metadata": {
                "user_api_key": "test-key",
                "agent_id": "header-selected-agent",
                "billing_agent_id": billing_agent,
            }
        },
    }
    payload = get_logging_payload(
        kwargs=kwargs,
        response_obj={"id": "request"},
        start_time=datetime.datetime.now(timezone.utc),
        end_time=datetime.datetime.now(timezone.utc),
    )
    assert payload["agent_id"] == "header-selected-agent"
    assert payload["billing_agent_id"] == billing_agent


def _spend_log_row(metadata: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({"request_id": "req-1", "spend": 0.5, "metadata": json.dumps(dict(metadata))})


_STORED_METADATA: Final = MappingProxyType(
    {
        "status": "success",
        "cold_storage_object_key": "logs/req-1.json",
        "model_map_information": {"model_map_key": "gpt-4o", "model_map_value": {"max_tokens": 10}},
        "usage_object": {"prompt_tokens": 3},
        "user_api_key_alias": "alias",
    }
)


def test_spend_log_row_keeps_every_metadata_field_when_unconfigured() -> None:
    row: Final = _spend_log_row(_STORED_METADATA)

    assert spend_log_row_with_retained_metadata(row, None) is row


def test_spend_log_row_drops_excluded_metadata_fields_only() -> None:
    row: Final = _spend_log_row(_STORED_METADATA)

    stored: Final = spend_log_row_with_retained_metadata(
        row, SpendLogsMetadataFields(exclude=("model_map_information", "user_api_key_alias"))
    )

    assert json.loads(cast(str, stored["metadata"])) == {
        "status": "success",
        "cold_storage_object_key": "logs/req-1.json",
        "usage_object": {"prompt_tokens": 3},
    }
    assert {name: value for name, value in stored.items() if name != "metadata"} == {
        "request_id": "req-1",
        "spend": 0.5,
    }


def test_spend_log_row_include_keeps_listed_and_always_kept_fields() -> None:
    stored: Final = spend_log_row_with_retained_metadata(
        _spend_log_row(_STORED_METADATA), SpendLogsMetadataFields(include=("usage_object",))
    )

    assert json.loads(cast(str, stored["metadata"])) == {
        "status": "success",
        "cold_storage_object_key": "logs/req-1.json",
        "usage_object": {"prompt_tokens": 3},
    }


@pytest.mark.parametrize(
    "configured",
    [
        {"include": ["usage_object"], "exclude": ["model_map_information"]},
        {},
        {"exclude": ["model_map_informaton"]},
        {"include": ["usage_object", "not_a_field"]},
        {"exclude": ["status"]},
        {"exclude": ["cold_storage_object_key"]},
        {"exclude": ["model_map_information"], "drop": ["usage_object"]},
    ],
)
def test_spend_logs_metadata_fields_rejects_ambiguous_or_lossy_config(configured: dict[str, list[str]]) -> None:
    from pydantic import ValidationError

    from litellm.proxy._types import ConfigGeneralSettings

    with pytest.raises(ValidationError):
        ConfigGeneralSettings.model_validate({"spend_logs_metadata_fields": configured})


def test_configured_spend_logs_metadata_fields_ignores_invalid_runtime_value() -> None:
    with patch(
        "litellm.proxy.proxy_server.general_settings",
        {"spend_logs_metadata_fields": {"include": ["usage_object"], "exclude": ["status"]}},
    ):
        assert configured_spend_logs_metadata_fields() is None
    with patch(
        "litellm.proxy.proxy_server.general_settings",
        {"spend_logs_metadata_fields": {"exclude": ["model_map_information"]}},
    ):
        assert configured_spend_logs_metadata_fields() == SpendLogsMetadataFields(exclude=("model_map_information",))


class _OcrUsageInfoDict(TypedDict, total=False):
    pages_processed: ReadOnly[int]
    doc_size_bytes: ReadOnly[int]


class _OcrResponseDict(TypedDict):
    id: ReadOnly[str]
    object: ReadOnly[str]
    model: ReadOnly[str]
    usage_info: ReadOnly[NotRequired[_OcrUsageInfoDict]]


class _TokenUsageDict(TypedDict):
    prompt_tokens: ReadOnly[int]
    completion_tokens: ReadOnly[int]
    total_tokens: ReadOnly[int]


class _CompletionResponseDict(TypedDict):
    id: ReadOnly[str]
    object: ReadOnly[str]
    model: ReadOnly[str]
    usage: ReadOnly[_TokenUsageDict]


class _LoggingMetadata(TypedDict, total=False):
    user_api_key_user_id: ReadOnly[str]
    user_api_key_team_id: ReadOnly[str]


class _LoggingLitellmParams(TypedDict, total=False):
    metadata: ReadOnly[_LoggingMetadata]


class _LoggingKwargs(TypedDict):
    model: ReadOnly[str]
    call_type: ReadOnly[str]
    litellm_params: ReadOnly[_LoggingLitellmParams]
    response_cost: ReadOnly[float]


class _AdditionalUsageValues(TypedDict, total=False):
    pages_processed: ReadOnly[int | None]
    doc_size_bytes: ReadOnly[int | None]


class _SpendLogMetadata(TypedDict):
    additional_usage_values: ReadOnly[_AdditionalUsageValues]


_SPEND_LOG_METADATA: Final = TypeAdapter(_SpendLogMetadata)
_OCR_LOGGED_AT: Final = datetime.datetime(2026, 1, 1, tzinfo=timezone.utc)
_OCR_RESPONSE_COST: Final = 0.05


def _ocr_logging_kwargs(call_type: str = "ocr", metadata: _LoggingMetadata | None = None) -> _LoggingKwargs:
    return _LoggingKwargs(
        model="test-ocr-model",
        call_type=call_type,
        litellm_params=_LoggingLitellmParams() if metadata is None else _LoggingLitellmParams(metadata=metadata),
        response_cost=_OCR_RESPONSE_COST,
    )


def _ocr_payload(
    kwargs: _LoggingKwargs, response_obj: _OcrResponseDict | _CompletionResponseDict | OCRResponse
) -> SpendLogsPayload:
    return get_logging_payload(
        kwargs=dict(kwargs),
        response_obj=response_obj,
        start_time=_OCR_LOGGED_AT,
        end_time=_OCR_LOGGED_AT,
    )


def _additional_usage_values(payload: SpendLogsPayload) -> _AdditionalUsageValues:
    return _SPEND_LOG_METADATA.validate_json(payload["metadata"])["additional_usage_values"]


class TestExtractUsageForOCRCall:
    def test_extract_usage_from_dict(self) -> None:
        response_obj_dict: Final = {"usage_info": _OcrUsageInfoDict(pages_processed=5)}

        usage: Final = _extract_usage_for_ocr_call(response_obj_dict, response_obj_dict)

        assert usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "pages_processed": 5}

    def test_extract_usage_from_pydantic_model(self) -> None:
        response_obj: Final = OCRResponse(
            pages=[],
            model="test-ocr-model",
            usage_info=OCRUsageInfo(pages_processed=10, doc_size_bytes=1024),
        )

        usage: Final = _extract_usage_for_ocr_call(response_obj, response_obj.model_dump())

        assert usage["prompt_tokens"] == 0
        assert usage["completion_tokens"] == 0
        assert usage["total_tokens"] == 0
        assert usage["pages_processed"] == 10
        assert usage["doc_size_bytes"] == 1024

    def test_extract_usage_with_object_attributes(self) -> None:
        class _SimpleUsageInfo:
            def __init__(self, pages_processed: int) -> None:
                self.pages_processed = pages_processed

        class _SimpleOCRResponse:
            def __init__(self) -> None:
                self.usage_info = _SimpleUsageInfo(pages_processed=3)

        usage: Final = _extract_usage_for_ocr_call(_SimpleOCRResponse(), {})

        assert usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "pages_processed": 3}

    def test_extract_usage_missing_usage_info(self) -> None:
        assert _extract_usage_for_ocr_call({}, {}) == {}

    def test_extract_usage_empty_usage_info(self) -> None:
        usage: Final = _extract_usage_for_ocr_call({"usage_info": {}}, {"usage_info": {}})

        assert usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "pages_processed": 0}


class TestGetLoggingPayloadOCR:
    def test_ocr_call_with_dict_response(self) -> None:
        payload: Final = _ocr_payload(
            _ocr_logging_kwargs(),
            {
                "id": "ocr-test-123",
                "object": "ocr",
                "model": "test-ocr-model",
                "usage_info": {"pages_processed": 7, "doc_size_bytes": 2048},
            },
        )

        assert payload["call_type"] == "ocr"
        assert payload["request_id"] == "ocr-test-123"
        assert payload["prompt_tokens"] == 0
        assert payload["completion_tokens"] == 0
        assert payload["total_tokens"] == 0
        assert payload["spend"] == _OCR_RESPONSE_COST
        assert _additional_usage_values(payload)["pages_processed"] == 7
        assert _additional_usage_values(payload)["doc_size_bytes"] == 2048

    def test_aocr_call_with_pydantic_response(self) -> None:
        payload: Final = _ocr_payload(
            _ocr_logging_kwargs(call_type="aocr"),
            OCRResponse(pages=[], model="test-ocr-model", usage_info=OCRUsageInfo(pages_processed=12)),
        )

        assert payload["call_type"] == "aocr"
        assert payload["prompt_tokens"] == 0
        assert payload["completion_tokens"] == 0
        assert payload["total_tokens"] == 0
        assert payload["spend"] == _OCR_RESPONSE_COST
        assert _additional_usage_values(payload)["pages_processed"] == 12

    def test_ocr_call_missing_usage_info(self) -> None:
        payload: Final = _ocr_payload(
            _ocr_logging_kwargs(),
            {"id": "ocr-test-789", "object": "ocr", "model": "test-ocr-model"},
        )

        assert payload["call_type"] == "ocr"
        assert payload["prompt_tokens"] == 0
        assert payload["completion_tokens"] == 0
        assert payload["total_tokens"] == 0
        assert payload["spend"] == _OCR_RESPONSE_COST
        assert "pages_processed" not in _additional_usage_values(payload)

    def test_ocr_call_with_zero_pages(self) -> None:
        payload: Final = _ocr_payload(
            _ocr_logging_kwargs(),
            {
                "id": "ocr-test-000",
                "object": "ocr",
                "model": "test-ocr-model",
                "usage_info": {"pages_processed": 0},
            },
        )

        assert payload["call_type"] == "ocr"
        assert payload["prompt_tokens"] == 0
        assert payload["completion_tokens"] == 0
        assert payload["total_tokens"] == 0
        assert payload["spend"] == _OCR_RESPONSE_COST
        assert _additional_usage_values(payload)["pages_processed"] == 0

    def test_non_ocr_call_uses_token_based_usage(self) -> None:
        payload: Final = _ocr_payload(
            _LoggingKwargs(
                model="gpt-5.5", call_type="completion", litellm_params=_LoggingLitellmParams(), response_cost=0.02
            ),
            {
                "id": "completion-test-123",
                "object": "chat.completion",
                "model": "gpt-5.5",
                "usage": {"prompt_tokens": 50, "completion_tokens": 100, "total_tokens": 150},
            },
        )

        assert payload["call_type"] == "completion"
        assert payload["prompt_tokens"] == 50
        assert payload["completion_tokens"] == 100
        assert payload["total_tokens"] == 150
        assert payload["spend"] == 0.02
        assert "pages_processed" not in _additional_usage_values(payload)

    def test_ocr_with_metadata(self) -> None:
        payload: Final = _ocr_payload(
            _ocr_logging_kwargs(
                metadata=_LoggingMetadata(user_api_key_user_id="test-user", user_api_key_team_id="test-team")
            ),
            {
                "id": "ocr-metadata-test",
                "object": "ocr",
                "model": "test-ocr-model",
                "usage_info": {"pages_processed": 5, "doc_size_bytes": 1024},
            },
        )

        assert payload["call_type"] == "ocr"
        assert payload["user"] == "test-user"
        assert payload["team_id"] == "test-team"
        assert payload["prompt_tokens"] == 0
        assert payload["completion_tokens"] == 0
        assert payload["total_tokens"] == 0
        assert payload["spend"] == _OCR_RESPONSE_COST
        assert _additional_usage_values(payload)["pages_processed"] == 5
        assert _additional_usage_values(payload)["doc_size_bytes"] == 1024


_PROVENANCE_PROMPT: Final = ({"role": "user", "content": "count these input tokens please"},)
_PROVENANCE_REPLY: Final = "epsilon"
_INPUT_TOKENS: Final = 1234
_OUTPUT_TOKENS: Final = 56
_NO_USAGE_CASES: Final = ("null", "absent", "no-count")
_REASONING_TOKENS: Final = 30


class _DispatchedLogging(Logging):
    """A logging object that keeps what a stream dispatches to its success handlers"""

    dispatched: tuple[object, ...] = ()

    async def dispatch_success_handlers(self, result: object, *args: object, **kwargs: object) -> None:
        self.dispatched = (*self.dispatched, result)


def _provenance_logging_obj(call_type: str, model: str, provider: str, *, stream: bool) -> _DispatchedLogging:
    logging_obj: Final = _DispatchedLogging(
        model=model,
        messages=list(_PROVENANCE_PROMPT),
        stream=stream,
        call_type=call_type,
        start_time=datetime.datetime.now(timezone.utc),
        litellm_call_id="9143cafe-0000-4000-8000-000000000001",
        function_id="1234",
    )
    logging_obj.optional_params = {}
    logging_obj.model_call_details["custom_llm_provider"] = provider
    return logging_obj


def _counts(case: str, input_key: str, output_key: str, total_key: str | None) -> object:
    """A provider's usage object for `case`: None for null, "absent" for no usage key, else the counts it reports"""
    totals: Final = (lambda total: {} if total_key is None else {total_key: total})
    match case:
        case "null":
            return None
        case "absent":
            return "absent"
        case "empty":
            return {}
        case "no-count":
            return {input_key: None, output_key: None, **totals(None)}
        case "zeros":
            return {input_key: 0, output_key: 0, **totals(0)}
        case "partial-prompt":
            return {input_key: _INPUT_TOKENS}
        case "partial-completion":
            return {output_key: _OUTPUT_TOKENS}
        case "mixed-keys":
            return {
                input_key: _INPUT_TOKENS,
                output_key: _OUTPUT_TOKENS,
                **totals(_INPUT_TOKENS + _OUTPUT_TOKENS),
                "input_tokens": _INPUT_TOKENS,
            }
        case _:
            return {input_key: _INPUT_TOKENS, output_key: _OUTPUT_TOKENS, **totals(_INPUT_TOKENS + _OUTPUT_TOKENS)}


def _with_counts(body: Mapping[str, object], key: str, counts: object) -> dict[str, object]:
    without: Final = {field: value for field, value in body.items() if field != key}
    return without if counts == "absent" else {**without, key: counts}


def _whole_spend_row(logging_obj: Logging, result: object) -> SpendLogsPayload:
    now: Final = datetime.datetime.now(timezone.utc)
    _, _, logged = logging_obj._success_handler_helper_fn(result=result, start_time=now, end_time=now)
    return get_logging_payload(kwargs=logging_obj.model_call_details, response_obj=logged, start_time=now, end_time=now)


def _streamed_spend_row(logging_obj: Logging, assembled: object) -> SpendLogsPayload:
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    now: Final = datetime.datetime.now(timezone.utc)
    standard_logging_object: Final = get_standard_logging_object_payload(
        kwargs=logging_obj.model_call_details,
        init_response_obj=assembled,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="success",
    )
    logging_obj.model_call_details["standard_logging_object"] = standard_logging_object
    return get_logging_payload(
        kwargs=logging_obj.model_call_details,
        response_obj=assembled,
        start_time=now,
        end_time=now,
    )


def _row_tokens(row: SpendLogsPayload) -> tuple[object, object, object]:
    return row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]


def _logged_tokens(logging_obj: Logging) -> tuple[object, object, object]:
    """The counts the standard logging payload, which every callback receives, reported for the call"""
    logged: Final = logging_obj.model_call_details["standard_logging_object"]
    return logged["prompt_tokens"], logged["completion_tokens"], logged["total_tokens"]


def _row_usage_source(row: SpendLogsPayload) -> object:
    return json.loads(row["metadata"]).get("usage_source")


def _written_spend(logging_obj: Logging) -> object:
    """The spend the proxy writes to the row: its success callback reads the standard payload's response cost"""
    return logging_obj.model_call_details["standard_logging_object"]["response_cost"]


def _whole_chat(logging_obj: Logging, case: str) -> object:
    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
        convert_to_model_response_object,
    )

    body: Final = {
        "id": "chatcmpl-provenance",
        "object": "chat.completion",
        "created": 1767225600,
        "model": "gpt-4o-mini",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": _PROVENANCE_REPLY}, "finish_reason": "stop"}
        ],
    }
    return convert_to_model_response_object(
        response_object=_with_counts(
            body, "usage", _counts(case, "prompt_tokens", "completion_tokens", "total_tokens")
        ),
        model_response_object=litellm.ModelResponse(),
        hidden_params={"headers": {}},
    )


def _responses_body(usage: object) -> dict[str, object]:
    return _with_counts(
        {
            "id": "resp_provenance",
            "object": "response",
            "created_at": 1767225600,
            "model": "gpt-4o-mini",
            "status": "completed",
            "output": [
                {
                    "id": "msg_provenance",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": _PROVENANCE_REPLY, "annotations": []}],
                }
            ],
        },
        "usage",
        usage,
    )


def _responses_usage(case: str) -> object:
    match case:
        case "cached-null-total-zero":
            return {
                "input_tokens": _INPUT_TOKENS,
                "output_tokens": 84,
                "total_tokens": 0,
                "input_tokens_details": {"cached_tokens": None},
            }
        case "partial-total":
            return {"input_tokens": _INPUT_TOKENS, "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS}
        case "reasoning-only":
            return {"input_tokens": _INPUT_TOKENS, "output_tokens_details": {"reasoning_tokens": _REASONING_TOKENS}}
        case "null-side":
            return {"input_tokens": None, "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS}
        case "null-side-left-out":
            return {"total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS}
        case "no-side":
            return {"total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS, "input_tokens_details": {"cached_tokens": 0}}
        case "cached-left-out-total-zero":
            return {"input_tokens": _INPUT_TOKENS, "output_tokens": 84, "total_tokens": 0, "input_tokens_details": {}}
        case _:
            return _counts(case, "input_tokens", "output_tokens", "total_tokens")


def _whole_responses(logging_obj: Logging, case: str) -> object:
    import httpx

    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig

    return OpenAIResponsesAPIConfig().transform_response_api_response(
        model="gpt-4o-mini",
        raw_response=httpx.Response(200, json=_responses_body(_responses_usage(case))),
        logging_obj=logging_obj,
    )


def _anthropic_usage(case: str) -> object:
    if case == "iterations":
        return {
            "input_tokens": _INPUT_TOKENS,
            "iterations": [
                {"input_tokens": _INPUT_TOKENS, "output_tokens": 20},
                {"input_tokens": 0, "output_tokens": 25},
            ],
        }
    return _counts(case, "input_tokens", "output_tokens", None)


def _whole_messages(logging_obj: Logging, case: str) -> object:
    import httpx

    body: Final = _with_counts(ANTHROPIC_MESSAGES_RESPONSE, "usage", _anthropic_usage(case))
    logging_obj.model_call_details["httpx_response"] = httpx.Response(200, json=body)
    return body


def _whole_messages_parsed(logging_obj: Logging, case: str) -> object:
    return _with_counts(ANTHROPIC_MESSAGES_RESPONSE, "usage", _anthropic_usage(case))


def _gemini_body(case: str, text: str = _PROVENANCE_REPLY) -> dict[str, object]:
    body: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "index": 0, "finishReason": "STOP"}],
        "modelVersion": "gemini-2.5-flash",
        "responseId": "gemini-provenance",
    }
    usage: Final = _counts(case, "promptTokenCount", "candidatesTokenCount", "totalTokenCount")
    return _with_counts(body, "usageMetadata", usage)


def _whole_gemini(logging_obj: Logging, case: str) -> object:
    import httpx

    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    return VertexGeminiConfig().transform_response(
        model="gemini-2.5-flash",
        raw_response=httpx.Response(200, json=_gemini_body(case)),
        model_response=litellm.ModelResponse(),
        logging_obj=logging_obj,
        request_data={},
        messages=list(_PROVENANCE_PROMPT),
        optional_params={},
        litellm_params={},
        encoding=None,
    )


_WHOLE_ROUTES: Final = MappingProxyType(
    {
        "chat": ("acompletion", "gpt-4o-mini", "openai", _whole_chat),
        "responses": ("aresponses", "gpt-4o-mini", "openai", _whole_responses),
        "messages": ("anthropic_messages", "claude-haiku-4-5", "anthropic", _whole_messages),
        "messages_parsed_body": ("anthropic_messages", "claude-haiku-4-5", "anthropic", _whole_messages_parsed),
        "gemini": ("acompletion", "gemini-2.5-flash", "gemini", _whole_gemini),
    }
)


def _priced(model: str, provider: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates: Final = litellm.get_model_info(model, custom_llm_provider=provider)
    return prompt_tokens * rates["input_cost_per_token"] + completion_tokens * rates["output_cost_per_token"]


@pytest.mark.parametrize("case", ["full", "zeros", *_NO_USAGE_CASES])
@pytest.mark.parametrize("route", sorted(_WHOLE_ROUTES))
def test_whole_answer_spend_row_says_where_its_usage_came_from(route: str, case: str) -> None:
    """
    A served whole answer writes its row, and the row's usage_source tells the provider's explicit zeros apart from
    an answer that carried no count: LiteLLM counts no side of a whole answer, so that row is 0 tokens, $0 and `none`
    """
    call_type, model, provider, build = _WHOLE_ROUTES[route]
    logging_obj: Final = _provenance_logging_obj(call_type, model, provider, stream=False)

    row: Final = _whole_spend_row(logging_obj, build(logging_obj, case))

    sides: Final = (_INPUT_TOKENS, _OUTPUT_TOKENS) if case == "full" else (0, 0)
    assert _row_tokens(row) == (*sides, sum(sides))
    assert _row_usage_source(row) == ("none" if case in _NO_USAGE_CASES else "provider")
    assert _written_spend(logging_obj) == pytest.approx(_priced(model, provider, *sides))


@pytest.mark.parametrize(
    ("case", "sides"), [("partial-prompt", (_INPUT_TOKENS, 0)), ("partial-completion", (0, _OUTPUT_TOKENS))]
)
@pytest.mark.parametrize("route", ["chat", "gemini"])
def test_whole_answer_missing_a_side_keeps_the_missing_side_at_zero(
    route: str, case: str, sides: tuple[int, int]
) -> None:
    """
    A whole answer is never counted, so the side its usage left out stays 0 and the total stays the one the provider
    sent (none, so 0), the numbers v1.106.3 writes, with `provider`
    """
    call_type, model, provider, build = _WHOLE_ROUTES[route]
    logging_obj: Final = _provenance_logging_obj(call_type, model, provider, stream=False)

    row: Final = _whole_spend_row(logging_obj, build(logging_obj, case))

    assert _row_tokens(row) == (*sides, 0)
    assert _row_usage_source(row) == "provider"


@pytest.mark.parametrize("logged_as", ["response", "json-body"])
def test_chat_usage_with_one_responses_key_keeps_its_chat_counts(logged_as: str) -> None:
    """
    A Chat usage that also carries `input_tokens` is still a Chat usage: the row and the payload every callback
    receives keep its Chat counts, also where logging reads the usage from a raw JSON body rather than a Usage
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=False)
    answer: Final = _whole_chat(logging_obj, "mixed-keys")

    row: Final = (
        _whole_spend_row(logging_obj, answer)
        if logged_as == "response"
        else _streamed_spend_row(logging_obj, json.loads(answer.model_dump_json()))
    )

    assert _row_tokens(row) == (_INPUT_TOKENS, _OUTPUT_TOKENS, _INPUT_TOKENS + _OUTPUT_TOKENS)
    assert _logged_tokens(logging_obj) == _row_tokens(row)
    assert _row_usage_source(row) == "provider"


@pytest.mark.parametrize(
    ("case", "tokens"),
    [
        ("cached-null-total-zero", (_INPUT_TOKENS, 84, _INPUT_TOKENS + 84)),
        ("partial-total", (_INPUT_TOKENS, 0, _INPUT_TOKENS)),
    ],
)
def test_whole_responses_answer_totals_as_the_sum_of_its_sides(case: str, tokens: tuple[int, int, int]) -> None:
    """
    A Responses usage totals as the sum of its sides, whatever total it sent, as v1.106.3 totals it, and a null cached
    detail does not cost it its row; a side it leaves out is 0 and not counted
    """
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=False)

    row: Final = _whole_spend_row(logging_obj, _whole_responses(logging_obj, case))

    assert _row_tokens(row) == tokens
    assert _row_usage_source(row) == "provider"
    assert _written_spend(logging_obj) == pytest.approx(_priced("gpt-4o-mini", "openai", tokens[0], tokens[1]))


def _whole_responses_row_and_spend(case: str) -> tuple[SpendLogsPayload, object]:
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=False)
    row: Final = _whole_spend_row(logging_obj, _whole_responses(logging_obj, case))
    return row, _written_spend(logging_obj)


def test_whole_responses_answer_reads_a_null_side_as_left_out() -> None:
    """A side sent as null reports nothing, so the row is the row of the same answer with that side left out"""
    null_row, null_spend = _whole_responses_row_and_spend("null-side")
    left_out_row, left_out_spend = _whole_responses_row_and_spend("null-side-left-out")

    assert _row_tokens(null_row) == _row_tokens(left_out_row)
    assert _row_usage_source(null_row) == _row_usage_source(left_out_row)
    assert null_spend == pytest.approx(left_out_spend)


def test_whole_responses_answer_logs_a_usage_without_sides_as_logging_reads_it() -> None:
    """
    A usage that counts no side is no Responses usage, so its logged usage object is the one logging reads from any
    usage it does not convert, without sides filled in that the provider never sent
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=False)

    row: Final = _whole_spend_row(logging_obj, _whole_responses(logging_obj, "no-side"))

    read: Final = StandardLoggingPayloadSetup.get_usage_as_dict({"usage": _responses_usage("no-side")})
    assert json.loads(row["metadata"])["usage_object"] == read


@pytest.mark.parametrize("route", ["messages", "messages_parsed_body"])
def test_whole_messages_answer_keeps_output_reported_only_in_iterations(route: str) -> None:
    """An Anthropic usage whose output is reported only in its compaction iterations bills that output"""
    call_type, model, provider, build = _WHOLE_ROUTES[route]
    logging_obj: Final = _provenance_logging_obj(call_type, model, provider, stream=False)

    row: Final = _whole_spend_row(logging_obj, build(logging_obj, "iterations"))

    assert _row_tokens(row) == (_INPUT_TOKENS, 45, _INPUT_TOKENS + 45)
    assert _row_usage_source(row) == "provider"


def _counted(model: str) -> tuple[int, int]:
    """LiteLLM's own token counter on the prompt and on the reply a stream relayed, for a side no usage reported"""
    return (
        litellm.token_counter(model=model, messages=list(_PROVENANCE_PROMPT)),
        litellm.token_counter(model=model, text=_PROVENANCE_REPLY, count_response_tokens=True),
    )


def _wrapped_stream(logging_obj: Logging, chunks: Sequence[object], model: str, provider: str) -> object:
    """
    Parsed chunks through the wrapper every Chat stream goes through, assembled from the chunks it keeps as its
    logging assembles them. With include_usage the wrapper leaves its kept chunks as they streamed, where without it
    the end of the stream writes the assembled usage back into the last chunk it returned
    """
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(chunks),
        model=model,
        custom_llm_provider=provider,
        logging_obj=logging_obj,
        stream_options={"include_usage": True},
    )
    for _ in wrapper:
        pass
    return litellm.stream_chunk_builder(
        chunks=wrapper.chunks, messages=list(_PROVENANCE_PROMPT), logging_obj=logging_obj
    )


def _openai_compatible_stream(logging_obj: Logging, case: str) -> object:
    from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler

    base: Final = {
        "id": "chatcmpl-provenance",
        "object": "chat.completion.chunk",
        "created": 1767225600,
        "model": "gateway-probe-stream",
    }
    delta: Final = {"role": "assistant", "content": _PROVENANCE_REPLY}
    text: Final = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
    stop: Final = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    usage: Final = (
        {"prompt_tokens": _INPUT_TOKENS, "completion_tokens_details": {"reasoning_tokens": _REASONING_TOKENS}}
        if case == "reasoning-only"
        else _counts(case, "prompt_tokens", "completion_tokens", "total_tokens")
    )
    raw: Final = (
        [{**text, "usage": None}, {**stop, "usage": None}]
        if usage is None
        else [text, stop]
        if usage == "absent"
        else [text, stop, {**base, "choices": [], "usage": usage}]
    )
    parser: Final = OpenAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    parsed: Final = [parser.chunk_parser(chunk) for chunk in raw]
    return _wrapped_stream(logging_obj, parsed, "gateway-probe-stream", "hosted_vllm")


def _gemini_stream(logging_obj: Logging, case: str) -> object:
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import ModelResponseIterator

    first: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": _PROVENANCE_REPLY}]}, "index": 0}],
        "modelVersion": "gemini-2.5-flash",
        "responseId": "gemini-provenance",
        **({"usageMetadata": None} if case == "null" else {}),
    }
    parser: Final = ModelResponseIterator(streaming_response=None, sync_stream=True, logging_obj=logging_obj)
    parsed: Final = [parser.chunk_parser(chunk) for chunk in (first, _gemini_body(case, text=""))]
    return _wrapped_stream(logging_obj, parsed, "gemini-2.5-flash", "gemini")


def _anthropic_sse(event_type: str, data: Mapping[str, object]) -> str:
    return f"event: {event_type}\ndata: {json.dumps({'type': event_type, **data})}\n\n"


def _messages_stream_events(case: str) -> list[str]:
    usage: Final = _anthropic_usage(case)
    start_usage: Final = (
        {"input_tokens": _INPUT_TOKENS, "output_tokens": 1}
        if case == "placeholder-output"
        else {"input_tokens": usage.get("input_tokens", 0), "output_tokens": 0}
        if isinstance(usage, dict) and usage
        else usage
    )
    delta_usage: Final = (
        "absent"
        if case == "placeholder-output"
        else {field: count for field, count in usage.items() if field != "input_tokens"}
        if isinstance(usage, dict)
        else usage
    )
    message: Final = {"id": "msg_provenance", "type": "message", "role": "assistant", "model": "claude-haiku-4-5"}
    stop: Final = {"delta": {"stop_reason": "end_turn", "stop_sequence": None}}
    text: Final = {"type": "text_delta", "text": _PROVENANCE_REPLY}
    return [
        _anthropic_sse("message_start", {"message": _with_counts({**message, "content": []}, "usage", start_usage)}),
        _anthropic_sse("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        _anthropic_sse("content_block_delta", {"index": 0, "delta": text}),
        _anthropic_sse("content_block_stop", {"index": 0}),
        _anthropic_sse("message_delta", _with_counts(stop, "usage", delta_usage)),
        _anthropic_sse("message_stop", {}),
    ]


def _messages_stream(logging_obj: Logging, case: str, system: str | None = None) -> object:
    """The Messages stream of `case` relayed through the pass-through, for a request with `system` when it is a str"""
    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
        AnthropicPassthroughLoggingHandler,
    )
    from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType

    now: Final = datetime.datetime.now(timezone.utc)
    request: Final = {"model": "claude-haiku-4-5", "max_tokens": 16, "messages": list(_PROVENANCE_PROMPT)}
    logged: Final = AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={**request, **({} if system is None else {"system": system})},
        endpoint_type=EndpointType.ANTHROPIC,
        start_time=now,
        all_chunks=_messages_stream_events(case),
        end_time=now,
    )
    return logged["result"]


async def _billed_responses_stream(logging_obj: _DispatchedLogging, case: str) -> object:
    import httpx

    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

    text: Final = {"item_id": "msg_provenance", "output_index": 0, "content_index": 0, "delta": _PROVENANCE_REPLY}
    done: Final = _responses_body(_responses_usage(case))
    events: Final = (
        {"type": "response.output_text.delta", "sequence_number": 1, **text},
        {"type": "response.completed", "sequence_number": 2, "response": done},
    )
    sse: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    iterator: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode()),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"input": _PROVENANCE_PROMPT[0]["content"]},
    )
    async for _ in iterator:
        pass
    await asyncio.sleep(0)
    logged_event: Final = logging_obj.dispatched[-1]
    return logged_event.response


def _responses_stream(logging_obj: _DispatchedLogging, case: str) -> object:
    return asyncio.run(_billed_responses_stream(logging_obj, case))


_STREAMED_ROUTES: Final = MappingProxyType(
    {
        "chat_openai_compatible": ("acompletion", "gateway-probe-stream", "hosted_vllm", _openai_compatible_stream),
        "gemini": ("acompletion", "gemini-2.5-flash", "gemini", _gemini_stream),
        "messages": ("anthropic_messages", "claude-haiku-4-5", "anthropic", _messages_stream),
        "responses": ("aresponses", "gpt-4o-mini", "openai", _responses_stream),
    }
)


@pytest.mark.parametrize("case", ["full", "zeros", "null", "absent", "empty"])
@pytest.mark.parametrize("route", sorted(_STREAMED_ROUTES))
def test_streamed_answer_spend_row_says_where_its_usage_came_from(route: str, case: str) -> None:
    """
    A stream that reported no usage is billed with LiteLLM's own count of its prompt and of what it relayed, and the
    row says `estimated` rather than passing that count off as the provider's; a reported count, 0 included, is the
    provider's
    """
    call_type, model, provider, build = _STREAMED_ROUTES[route]
    logging_obj: Final = _provenance_logging_obj(call_type, model, provider, stream=True)

    row: Final = _streamed_spend_row(logging_obj, build(logging_obj, case))

    reported: Final = {"full": (_INPUT_TOKENS, _OUTPUT_TOKENS), "zeros": (0, 0)}
    sides: Final = reported.get(case) or _counted(model)
    assert _row_tokens(row) == (*sides, sum(sides))
    assert _row_usage_source(row) == ("provider" if case in reported else "estimated")


@pytest.mark.parametrize("system", ["", "Answer in one word."], ids=["empty-system", "system"])
@pytest.mark.parametrize("case", ["null", "absent", "empty"])
def test_streamed_messages_answer_counts_the_system_prompt_the_request_sent(case: str, system: str) -> None:
    """
    A Messages stream that reported no usage counts its prompt with the request's system field as the leading
    system message whenever the request carries one, an empty one included
    """
    model: Final = "claude-haiku-4-5"
    logging_obj: Final = _provenance_logging_obj("anthropic_messages", model, "anthropic", stream=True)

    row: Final = _streamed_spend_row(logging_obj, _messages_stream(logging_obj, case, system=system))

    prompt: Final = litellm.token_counter(
        model=model, messages=[{"role": "system", "content": system}, *_PROVENANCE_PROMPT]
    )
    reply: Final = litellm.token_counter(model=model, text=_PROVENANCE_REPLY, count_response_tokens=True)
    assert _row_tokens(row) == (prompt, reply, prompt + reply)
    assert _row_usage_source(row) == "estimated"


_XAI_ROW_COUNTS: Final = MappingProxyType(
    {
        "reasoning-apart": (14, 322, 336),
        "completion-left-out": (24, 312, 336),
        "short-total": (100, 50, 150),
        "total-left-out": (100, 50, 150),
    }
)


def _xai_usage(case: str) -> dict[str, object]:
    """
    xAI's usage for `case`: reasoning counted apart from completion_tokens, a total below its sides, or only the price
    xAI charged, in ticks of a dollar
    """
    match case:
        case "reasoning-apart":
            return {
                "prompt_tokens": 14,
                "completion_tokens": 10,
                "total_tokens": 336,
                "completion_tokens_details": {"reasoning_tokens": 312},
            }
        case "completion-left-out":
            return {"prompt_tokens": 24, "total_tokens": 336, "completion_tokens_details": {"reasoning_tokens": 312}}
        case "short-total":
            return {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 120}
        case "price-only":
            return {"cost_in_usd_ticks": 37756000}
        case _:
            return {"prompt_tokens": 100, "completion_tokens": 50}


def _whole_xai(case: str) -> litellm.ModelResponse:
    return _whole_xai_reporting(_xai_usage(case))


def _whole_xai_reporting(usage: Mapping[str, object]) -> litellm.ModelResponse:
    """A whole xAI answer carrying `usage` exactly as xAI sent it, through xAI's own response transformation"""
    import httpx

    from litellm.llms.xai.chat.transformation import XAIChatConfig

    body: Final = {
        "id": "chatcmpl-xai",
        "object": "chat.completion",
        "created": 1767225600,
        "model": "grok-4.20",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": _PROVENANCE_REPLY}, "finish_reason": "stop"}
        ],
        "usage": dict(usage),
    }
    return XAIChatConfig().transform_response(
        model="grok-4.20",
        raw_response=httpx.Response(200, json=body),
        model_response=litellm.ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=list(_PROVENANCE_PROMPT),
        optional_params={},
        litellm_params={},
        encoding=None,
    )


def _streamed_xai(logging_obj: Logging, case: str) -> object:
    return _streamed_xai_reporting(logging_obj, _xai_usage(case))


def _streamed_xai_reporting(logging_obj: Logging, usage: Mapping[str, object]) -> object:
    """A streamed xAI answer whose last chunk carries `usage` exactly as xAI sent it"""
    from litellm.llms.xai.chat.transformation import XAIChatCompletionStreamingHandler

    base: Final = {"id": "chatcmpl-xai", "object": "chat.completion.chunk", "created": 1767225600, "model": "grok-4.20"}
    delta: Final = {"role": "assistant", "content": _PROVENANCE_REPLY}
    raw: Final = (
        {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**base, "choices": [], "usage": dict(usage)},
    )
    parser: Final = XAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    return _wrapped_stream(logging_obj, [parser.chunk_parser(chunk) for chunk in raw], "grok-4.20", "xai")


@pytest.mark.parametrize("case", list(_XAI_ROW_COUNTS))
def test_whole_xai_answer_bills_its_normalized_counts_as_the_providers(case: str) -> None:
    """
    An xAI answer whose usage counts reasoning apart from completion_tokens, or reports a total below its sides, bills
    the counts v1.106.3 bills, after xAI's fold and total normalization, as the provider's report; each count those
    set reads as reported
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "grok-4.20", "xai", stream=False)
    answer: Final = _whole_xai(case)

    row: Final = _whole_spend_row(logging_obj, answer)

    assert _row_tokens(row) == _XAI_ROW_COUNTS[case]
    assert _row_usage_source(row) == "provider"
    usage: Final = answer.usage
    assert isinstance(usage, litellm.Usage)
    counts: Final = ("prompt_tokens", "completion_tokens", "total_tokens")
    assert [count for count in counts if usage.is_unreported(count)] == []


@pytest.mark.parametrize("case", list(_XAI_ROW_COUNTS))
def test_streamed_xai_answer_bills_its_normalized_counts_as_the_providers(case: str) -> None:
    """A streamed xAI answer bills the counts v1.106.3 bills after xAI's fold and total normalization, as reported"""
    logging_obj: Final = _provenance_logging_obj("acompletion", "grok-4.20", "xai", stream=True)

    row: Final = _streamed_spend_row(logging_obj, _streamed_xai(logging_obj, case))

    assert _row_tokens(row) == _XAI_ROW_COUNTS[case]
    assert _row_usage_source(row) == "provider"


def test_whole_xai_answer_whose_usage_holds_only_its_price_says_no_count_was_reported() -> None:
    """An xAI answer whose usage holds only the price xAI charged reported no count, so its row is 0/0, `none`"""
    logging_obj: Final = _provenance_logging_obj("acompletion", "grok-4.20", "xai", stream=False)

    row: Final = _whole_spend_row(logging_obj, _whole_xai("price-only"))

    assert _row_tokens(row) == (0, 0, 0)
    assert _row_usage_source(row) == "none"


def test_streamed_xai_answer_whose_usage_holds_only_its_price_is_counted_by_litellm() -> None:
    """A streamed xAI answer whose usage holds only the price xAI charged reported no count, so LiteLLM counts it"""
    logging_obj: Final = _provenance_logging_obj("acompletion", "grok-4.20", "xai", stream=True)

    row: Final = _streamed_spend_row(logging_obj, _streamed_xai(logging_obj, "price-only"))

    sides: Final = _counted("grok-4.20")
    assert _row_tokens(row) == (*sides, sum(sides))
    assert _row_usage_source(row) == "estimated"


class _InlineExecutor:
    """Runs the stream's synchronous success handler before the row is read, so the row's spend is the billed one"""

    def submit(self, fn: Callable[..., object], *args: object, **kwargs: object) -> None:
        fn(*args, **kwargs)


def test_streamed_xai_answer_with_a_malformed_price_bills_as_it_would_without_one() -> None:
    """
    A streamed xAI answer whose price in ticks is not a whole number streams to its end, and its row bills what the
    same answer without that price bills, as v1.106.3 ignores the price
    """
    from litellm.litellm_core_utils import streaming_handler

    counts: Final = MappingProxyType({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150})
    malformed_logging: Final = _provenance_logging_obj("acompletion", "grok-4.20", "xai", stream=True)
    plain_logging: Final = _provenance_logging_obj("acompletion", "grok-4.20", "xai", stream=True)

    with patch.object(streaming_handler, "executor", _InlineExecutor()):
        malformed: Final = _streamed_spend_row(
            malformed_logging, _streamed_xai_reporting(malformed_logging, {**counts, "cost_in_usd_ticks": 37756000.5})
        )
        plain: Final = _streamed_spend_row(plain_logging, _streamed_xai_reporting(plain_logging, counts))

    assert _row_tokens(malformed) == (100, 50, 150)
    assert isinstance(plain["spend"], float) and plain["spend"] > 0
    assert (_row_tokens(malformed), malformed["spend"], _row_usage_source(malformed)) == (
        _row_tokens(plain),
        plain["spend"],
        _row_usage_source(plain),
    )


_SERVER_TOOL_ONLY: Final = MappingProxyType(
    {
        "web-search-beside-null-prompt-total-and-cached": {
            "prompt_tokens": None,
            "total_tokens": None,
            "prompt_tokens_details": {"cached_tokens": None},
            "server_tool_use": {"web_search_requests": 3, "tool_search_requests": None},
        },
        "zero-web-search-beside-empty-prompt-details": {
            "prompt_tokens_details": {},
            "completion_tokens_details": None,
            "server_tool_use": {"web_search_requests": 0},
        },
        "tool-search-beside-null-token-counts": {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "completion_tokens_details": None,
            "server_tool_use": {"web_search_requests": None, "tool_search_requests": 3},
        },
    }
)
"""Usages whose only count is a server tool count, each token count null or left out, on a whole Chat answer"""


def _whole_chat_reporting(logging_obj: Logging, usage: object) -> object:
    """A whole Chat answer carrying `usage` exactly as the provider sent it"""
    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
        convert_to_model_response_object,
    )

    body: Final = {
        "id": "chatcmpl-server-tool",
        "object": "chat.completion",
        "created": 1767225600,
        "model": "gateway-probe",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": _PROVENANCE_REPLY}, "finish_reason": "stop"}
        ],
        "usage": usage,
    }
    return convert_to_model_response_object(
        response_object=body, model_response_object=litellm.ModelResponse(), hidden_params={"headers": {}}
    )


def _messages_whole_reporting(logging_obj: Logging, usage: object) -> object:
    import httpx

    body: Final = _with_counts(ANTHROPIC_MESSAGES_RESPONSE, "usage", usage)
    logging_obj.model_call_details["httpx_response"] = httpx.Response(200, json=body)
    return body


def _anthropic_chat_stream(logging_obj: Logging, events: Sequence[Mapping[str, object]]) -> object:
    """An Anthropic Chat stream of `events`, parsed and assembled as the wrapper and its logging assemble it"""
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    iterator: Final = ModelResponseIterator(None, sync_stream=True)
    parsed: Final = [iterator.chunk_parser(dict(event)) for event in events]
    return _wrapped_stream(logging_obj, parsed, "claude-haiku-4-5", "anthropic")


@pytest.mark.parametrize("case_id", list(_SERVER_TOOL_ONLY), ids=list(_SERVER_TOOL_ONLY))
def test_whole_answer_counting_only_its_server_tool_calls_says_the_provider_reported(case_id: str) -> None:
    """
    A whole answer whose usage counts only its server tool calls reported a count, so its row says `provider` and
    keeps the zeros v1.106.3 writes for the two sides
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=False)

    row: Final = _whole_spend_row(logging_obj, _whole_chat_reporting(logging_obj, _SERVER_TOOL_ONLY[case_id]))

    assert _row_tokens(row) == (0, 0, 0)
    assert _row_usage_source(row) == "provider"


def test_whole_messages_answer_counting_only_its_server_tool_calls_keeps_those_counts() -> None:
    """
    A Messages answer whose usage counts only its server tool calls reported a count, so its row says `provider` and
    keeps the counts the provider sent, where a usage that reports none is billed empty
    """
    usage: Final = {
        "output_tokens": None,
        "cache_creation_input_tokens": None,
        "server_tool_use": {"web_search_requests": 3, "tool_search_requests": 1},
    }
    logging_obj: Final = _provenance_logging_obj("anthropic_messages", "claude-haiku-4-5", "anthropic", stream=False)

    row: Final = _whole_spend_row(logging_obj, _messages_whole_reporting(logging_obj, usage))

    assert _row_tokens(row) == (0, 0, 0)
    assert _row_usage_source(row) == "provider"
    assert json.loads(row["metadata"])["usage_object"]["server_tool_use"] == {
        "web_search_requests": 3,
        "tool_search_requests": 1,
    }


def test_streamed_answer_counting_only_its_server_tool_calls_is_not_counted_by_litellm() -> None:
    """
    A Chat or text stream whose usage counts only its server tool calls reported a count, so LiteLLM bills the zeros
    that usage holds, never its own count of the request and the reply
    """
    from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler

    base: Final = {
        "id": "chatcmpl-server-tool",
        "object": "chat.completion.chunk",
        "created": 1767225600,
        "model": "gateway-probe-stream",
    }
    usage: Final = {"prompt_tokens": None, "server_tool_use": {"web_search_requests": 1, "tool_search_requests": None}}
    raw: Final = (
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": _PROVENANCE_REPLY}}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**base, "choices": [], "usage": usage},
    )
    parser: Final = OpenAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    logging_obj: Final = _provenance_logging_obj("acompletion", "gateway-probe-stream", "hosted_vllm", stream=True)

    chunks: Final = [parser.chunk_parser(chunk) for chunk in raw]
    row: Final = _streamed_spend_row(
        logging_obj, _wrapped_stream(logging_obj, chunks, "gateway-probe-stream", "hosted_vllm")
    )

    assert _row_tokens(row) == (0, 0, 0)
    assert _row_usage_source(row) == "provider"


def test_streamed_anthropic_answer_keeps_the_output_its_message_start_reported() -> None:
    """
    A stream whose message_start reported an output count and a server tool count keeps that output where every later
    message_delta reports 0, as v1.106.3 keeps it, and says `provider`
    """
    start_usage: Final = {
        "output_tokens": 4,
        "cache_creation_input_tokens": None,
        "cache_read_input_tokens": None,
        "server_tool_use": {"web_search_requests": None, "tool_search_requests": 4},
    }
    delta_usage: Final = {
        "output_tokens": 0,
        "input_tokens": 4201,
        "cache_creation_input_tokens": 472,
        "cache_read_input_tokens": 341,
    }
    events: Final = (
        {
            "type": "message_start",
            "message": {"id": "msg_server_tool", "model": "claude-haiku-4-5", "usage": start_usage},
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": _PROVENANCE_REPLY}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": delta_usage},
    )
    logging_obj: Final = _provenance_logging_obj("acompletion", "claude-haiku-4-5", "anthropic", stream=True)

    row: Final = _streamed_spend_row(logging_obj, _anthropic_chat_stream(logging_obj, events))

    prompt: Final = 4201 + 472 + 341
    assert _row_tokens(row) == (prompt, 4, prompt + 4)
    assert _row_usage_source(row) == "provider"


_ANTHROPIC_NO_COUNT_STARTS: Final[Mapping[str, tuple[Mapping[str, object], tuple[object, ...]]]] = MappingProxyType(
    {
        "null-caches": (
            {"output_tokens": 2, "cache_creation_input_tokens": None, "cache_read_input_tokens": None},
            (None, {}),
        ),
        "null-input-and-cache-write": (
            {"input_tokens": None, "output_tokens": 2, "cache_creation_input_tokens": None, "cache_creation": None},
            ({}, {"output_tokens": None}),
        ),
        "null-cache-creation": ({"output_tokens": 2, "cache_creation": None}, (None,)),
        "null-server-tool-use": (
            {"input_tokens": None, "output_tokens": 4, "cache_read_input_tokens": None, "server_tool_use": None},
            (None,),
        ),
        "null-input-and-cache-read": (
            {"input_tokens": None, "output_tokens": 2, "cache_read_input_tokens": None},
            (None,),
        ),
    }
)
"""message_start usages that report no count, their output a placeholder, each with its message_deltas' usages"""

_ANTHROPIC_NO_COUNT_DELTAS: Final[Mapping[str, tuple[object, ...]]] = MappingProxyType(
    {
        "null-counts": (
            {"input_tokens": None, "cache_creation_input_tokens": None, "cache_read_input_tokens": None},
            {"input_tokens": None, "cache_creation_input_tokens": None, "cache_read_input_tokens": None},
        ),
        "null-output-and-server-tool": (
            {"output_tokens": None, "server_tool_use": {"web_search_requests": None}},
            {"output_tokens": None},
        ),
        "null-output-then-nested-cache-write": (
            {"output_tokens": None},
            {"output_tokens": None, "cache_creation": {"ephemeral_1h_input_tokens": 1659}},
        ),
    }
)
"""message_delta usages after a message_start whose usage is null, the first of them reporting no count"""


def _anthropic_events(start_usage: object, delta_usages: Sequence[object]) -> tuple[Mapping[str, object], ...]:
    """An Anthropic stream relaying the provenance reply, a usage left out wherever it is `absent`"""
    message: Final = {"id": "msg_no_count", "model": "claude-haiku-4-5"}
    text: Final = {"type": "text_delta", "text": _PROVENANCE_REPLY}
    deltas: Final = tuple(
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}} if usage == "absent" else _message_delta(usage)
        for usage in delta_usages
    )
    return (
        {"type": "message_start", "message": message if start_usage == "absent" else {**message, "usage": start_usage}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": text},
        *deltas,
    )


def _message_delta(usage: object) -> Mapping[str, object]:
    return {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": usage}


def _counts_or_absent(usage: object) -> object:
    return usage if reports_a_usage_count(usage) else "absent"


async def _dispatched_anthropic_chat_stream(
    logging_obj: _DispatchedLogging, events: Sequence[Mapping[str, object]], *, include_usage: bool
) -> object:
    """The response an Anthropic Chat stream of `events` hands its success handlers, the one the proxy logs"""
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    parser: Final = ModelResponseIterator(streaming_response=None, sync_stream=False)

    async def upstream() -> AsyncIterator[object]:
        for event in events:
            yield parser.chunk_parser(dict(event))

    wrapper: Final = CustomStreamWrapper(
        completion_stream=upstream(),
        model="claude-haiku-4-5",
        custom_llm_provider="anthropic",
        logging_obj=logging_obj,
        stream_options={"include_usage": True} if include_usage else None,
    )
    async for _ in wrapper:
        pass
    await asyncio.sleep(0)
    return logging_obj.dispatched[-1]


def _anthropic_no_count_row(events: Sequence[Mapping[str, object]], *, include_usage: bool = True) -> SpendLogsPayload:
    """The spend row of the response the stream dispatched, priced as its success handler prices it"""
    logging_obj: Final = _provenance_logging_obj("acompletion", "claude-haiku-4-5", "anthropic", stream=True)
    logged: Final = asyncio.run(_dispatched_anthropic_chat_stream(logging_obj, events, include_usage=include_usage))
    logging_obj.model_call_details["response_cost"] = logging_obj.response_cost_calculator(result=logged)
    return _streamed_spend_row(logging_obj, logged)


def _counts_and_cache(row: SpendLogsPayload) -> tuple[object, ...]:
    usage_object: Final = json.loads(row["metadata"])["usage_object"]
    caches: Final = (usage_object.get("cache_creation_input_tokens"), usage_object.get("cache_read_input_tokens"))
    return (*_row_tokens(row), row["spend"], _row_usage_source(row), *caches)


@pytest.mark.parametrize("include_usage", [True, False], ids=["include-usage", "no-include-usage"])
@pytest.mark.parametrize("case", sorted(_ANTHROPIC_NO_COUNT_STARTS))
def test_streamed_anthropic_answer_reporting_no_count_bills_its_counted_sides_at_their_own_price(
    case: str, include_usage: bool
) -> None:
    """
    A stream whose message_start reports no count, its output a placeholder, and whose message_deltas report none,
    counts both sides as LiteLLM's estimate and bills the price of exactly those counts, with nothing the
    placeholder carried into the completion's breakdown, whether or not the client asked for the usage
    """
    start_usage, delta_usages = _ANTHROPIC_NO_COUNT_STARTS[case]

    row: Final = _anthropic_no_count_row(_anthropic_events(start_usage, delta_usages), include_usage=include_usage)

    prompt, completion = _counted("claude-haiku-4-5")
    assert (*_row_tokens(row), _row_usage_source(row)) == (prompt, completion, prompt + completion, "estimated")
    assert row["spend"] == pytest.approx(_priced("claude-haiku-4-5", "anthropic", prompt, completion))


@pytest.mark.parametrize("case", sorted(_ANTHROPIC_NO_COUNT_DELTAS))
def test_streamed_anthropic_answer_keeps_no_cache_count_from_a_usage_reporting_no_count(case: str) -> None:
    """
    A usage that reports no count is no usage: a stream whose message_start usage is null and whose message_deltas
    start with a usage reporting no count writes the row the same stream writes with each such usage left out,
    its cache counts included
    """
    delta_usages: Final = _ANTHROPIC_NO_COUNT_DELTAS[case]
    reported: Final = _anthropic_no_count_row(_anthropic_events(None, delta_usages))

    left_out: Final = _anthropic_no_count_row(_anthropic_events("absent", tuple(map(_counts_or_absent, delta_usages))))

    assert _counts_and_cache(reported) == _counts_and_cache(left_out), _counts_and_cache(reported)


_NULL_CHAT_SIDES: Final = MappingProxyType({"prompt_tokens": None, "completion_tokens": None, "total_tokens": None})

_PROVIDER_ONLY_COUNTS: Final[Mapping[str, tuple[str, Mapping[str, object]]]] = MappingProxyType(
    {
        "anthropic-web-fetch-requests": ("anthropic", {"server_tool_use": {"web_fetch_requests": 3}}),
        "xai-num-sources-used": ("xai", {"num_sources_used": 2}),
        "xai-num-server-side-tools-used": ("xai", {"num_server_side_tools_used": 2}),
        "perplexity-citation-tokens": ("perplexity", {"citation_tokens": 5}),
        "perplexity-num-search-queries": ("perplexity", {"num_search_queries": 1}),
        "perplexity-search-queries": ("perplexity", {"search_queries": 1}),
    }
)
"""Usages whose only count is one a provider adds to its usage, every token count null or left out, by provider"""

_PROVIDER_MODELS: Final = MappingProxyType({"anthropic": "claude-haiku-4-5", "xai": "grok-4.20", "perplexity": "sonar"})


def _streamed_provider_only_count(logging_obj: Logging, provider: str, counts: Mapping[str, object]) -> object:
    """A stream of `provider` whose last usage carries `counts` and no token count, as LiteLLM parses that provider"""
    from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler

    match provider:
        case "anthropic":
            message: Final = {"id": "msg_only", "model": "claude-haiku-4-5", "usage": counts}
            text: Final = {"type": "text_delta", "text": _PROVENANCE_REPLY}
            events: Final = (
                {"type": "message_start", "message": message},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": text},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": counts},
            )
            return _anthropic_chat_stream(logging_obj, events)
        case "xai":
            return _streamed_xai_reporting(logging_obj, {**_NULL_CHAT_SIDES, **counts})
        case _:
            base: Final = {"id": "chatcmpl-only", "object": "chat.completion.chunk", "created": 0, "model": "sonar"}
            raw: Final = (
                {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": _PROVENANCE_REPLY}}]},
                {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {**base, "choices": [], "usage": {**_NULL_CHAT_SIDES, **counts}},
            )
            parser: Final = OpenAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
            return _wrapped_stream(logging_obj, [parser.chunk_parser(chunk) for chunk in raw], "sonar", provider)


def _whole_provider_only_count(logging_obj: Logging, provider: str, counts: Mapping[str, object]) -> object:
    """A whole answer of `provider` whose usage carries `counts` and no token count"""
    match provider:
        case "anthropic":
            return _messages_whole_reporting(logging_obj, {"input_tokens": None, "output_tokens": None, **counts})
        case "xai":
            return _whole_xai_reporting({**_NULL_CHAT_SIDES, **counts})
        case "perplexity":
            return _whole_perplexity_reporting(logging_obj, {**_NULL_CHAT_SIDES, **counts})
        case _:
            return _whole_chat_reporting(logging_obj, {**_NULL_CHAT_SIDES, **counts})


def _whole_perplexity_reporting(
    logging_obj: Logging, usage: Mapping[str, object], citations: Sequence[str] = ()
) -> object:
    """A whole Perplexity answer through Perplexity's own transformation, carrying the usage and citations it sent"""
    import httpx

    from litellm.llms.perplexity.chat.transformation import PerplexityChatConfig

    answer: Final = {"role": "assistant", "content": _PROVENANCE_REPLY}
    body: Final = {
        "id": "chatcmpl-perplexity",
        "object": "chat.completion",
        "created": 1767225600,
        "model": "sonar",
        "choices": [{"index": 0, "message": answer, "finish_reason": "stop"}],
        "usage": dict(usage),
        "citations": list(citations),
    }
    return PerplexityChatConfig().transform_response(
        model="sonar",
        raw_response=httpx.Response(200, json=body),
        model_response=litellm.ModelResponse(),
        logging_obj=logging_obj,
        request_data={},
        messages=list(_PROVENANCE_PROMPT),
        optional_params={},
        litellm_params={},
        encoding=None,
    )


def _row_with_excluded_fields(
    logging_obj: Logging, result: object, excluded: tuple[str, ...], ledger: bool
) -> SpendLogsPayload:
    """
    The row a proxy writes when `litellm.standard_logging_payload_excluded_fields` names `excluded`, so the payload
    the spend logger receives carries none of those fields, through LiteLLM's own exclusion. Without the ledger the
    payload's metadata carries no usage_source, as a payload from a build that records none does
    """
    from litellm.integrations.custom_logger import CustomLogger

    now: Final = datetime.datetime.now(timezone.utc)
    _, _, logged = logging_obj._success_handler_helper_fn(result=result, start_time=now, end_time=now)
    with patch.object(litellm, "standard_logging_payload_excluded_fields", list(excluded)):
        received: Final = CustomLogger().redact_standard_logging_payload_from_model_call_details(
            logging_obj.model_call_details
        )
    payload: Final = received["standard_logging_object"]
    without_ledger: Final = {
        **payload,
        "metadata": {field: value for field, value in payload["metadata"].items() if field != "usage_source"},
    }
    return get_logging_payload(
        kwargs={**received, "standard_logging_object": payload if ledger else without_ledger},
        response_obj=logged,
        start_time=now,
        end_time=now,
    )


@pytest.mark.parametrize("ledger", [True, False], ids=["ledger-on", "ledger-off"])
@pytest.mark.parametrize("excluded", [(), ("prompt_tokens",), ("completion_tokens",), ("total_tokens",)])
def test_a_row_keeps_the_count_the_answer_reported_when_the_payload_excludes_that_field(
    excluded: tuple[str, ...], ledger: bool
) -> None:
    """
    A token field named in litellm.standard_logging_payload_excluded_fields never reaches the payload the spend
    logger receives, so the row takes that count from the answer, as v1.106.3 does, with or without the usage ledger
    """
    counts: Final = {"prompt_tokens": 1234, "completion_tokens": 56, "total_tokens": 1290}
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=False)
    answer: Final = _whole_chat_reporting(logging_obj, counts)

    row: Final = _row_with_excluded_fields(logging_obj, answer, excluded, ledger)

    assert _row_tokens(row) == (1234, 56, 1290)


def _whole_embedding_reporting(usage: Mapping[str, object]) -> object:
    """A whole embedding reply carrying `usage` as the provider sent it, through LiteLLM's own converter"""
    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
        convert_to_model_response_object,
    )

    body: Final = {
        "object": "list",
        "model": "text-embedding-3-small",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "usage": dict(usage),
    }
    return convert_to_model_response_object(
        response_object=body, model_response_object=litellm.EmbeddingResponse(), response_type="embedding"
    )


def _row_of(
    logging_obj: Logging, payload_answer: object, response_answer: object, excluded: tuple[str, ...] = ()
) -> SpendLogsPayload:
    """
    The row a proxy writes for `response_answer` when the payload its callbacks received was logged for
    `payload_answer`, which is how a count the response corrected later differs from the logged one
    """
    from litellm.integrations.custom_logger import CustomLogger

    now: Final = datetime.datetime.now(timezone.utc)
    logging_obj._success_handler_helper_fn(result=payload_answer, start_time=now, end_time=now)
    with patch.object(litellm, "standard_logging_payload_excluded_fields", list(excluded)):
        received: Final = CustomLogger().redact_standard_logging_payload_from_model_call_details(
            logging_obj.model_call_details
        )
    return get_logging_payload(kwargs=received, response_obj=response_answer, start_time=now, end_time=now)


@pytest.mark.parametrize("excluded", [(), ("prompt_tokens",)], ids=["nothing-excluded", "prompt-tokens-excluded"])
@pytest.mark.parametrize("prompt_tokens", [23.0, 23.5, True], ids=["whole-float", "fraction", "bool"])
def test_a_row_keeps_an_embedding_count_that_is_no_integer(prompt_tokens: object, excluded: tuple[str, ...]) -> None:
    """
    An embedding provider's count that is no integer reaches the row as the provider sent it, the number v1.106.3
    writes, whether or not the payload carries that field
    """
    logging_obj: Final = _provenance_logging_obj("aembedding", "text-embedding-3-small", "openai", stream=False)
    usage: Final = {"prompt_tokens": prompt_tokens, "completion_tokens": 0, "total_tokens": 23}
    answer: Final = _whole_embedding_reporting(usage)

    row: Final = _row_of(logging_obj, answer, answer, excluded)

    assert row["prompt_tokens"] == prompt_tokens
    assert (row["completion_tokens"], row["total_tokens"]) == (0, 23)


@pytest.mark.parametrize(
    ("logged", "reported"),
    (
        pytest.param((1000, 1, 1001), (512, 1, 513), id="a-prefix-hash-block-the-payload-overstated"),
        pytest.param((17, 56, 73), (23, 56, 79), id="a-count-the-response-corrected"),
        pytest.param((512, 1, 513), (512, 1, 513), id="the-two-agree"),
    ),
)
def test_a_row_takes_the_count_the_response_carries_over_the_logged_one(
    logged: tuple[int, int, int], reported: tuple[int, int, int]
) -> None:
    """
    Where the payload a callback received and the response disagree, the row takes the response's count, as
    v1.106.3 does, so a later correction of the count reaches the row
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=False)
    counts: Final = dict(zip(("prompt_tokens", "completion_tokens", "total_tokens"), logged, strict=True))
    corrected: Final = dict(zip(("prompt_tokens", "completion_tokens", "total_tokens"), reported, strict=True))

    row: Final = _row_of(
        logging_obj, _whole_chat_reporting(logging_obj, counts), _whole_chat_reporting(logging_obj, corrected)
    )

    assert _row_tokens(row) == reported


def test_a_row_takes_the_normalized_count_where_the_response_reports_a_null() -> None:
    """
    A null count the response carries takes the count logging normalized, where v1.106.3 stores the null: the one
    repair this member makes to v1.106.3's order
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=False)
    counts: Final = {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}
    answer: Final = _whole_chat_reporting(logging_obj, counts)

    row: Final = _row_of(logging_obj, answer, {"usage": {"prompt_tokens": None, "completion_tokens": 5}})

    assert _row_tokens(row) == (11, 5, 16)


def test_a_row_keeps_the_total_logging_computed_where_the_response_contradicts_its_own_sides() -> None:
    """
    A total that is not the sum of the sides the response reported, as a Responses stream's is, takes the total
    logging computed from those sides, where a total that sums them is the response's own
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=False)
    counts: Final = {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}
    answer: Final = _whole_chat_reporting(logging_obj, counts)

    row: Final = _row_of(logging_obj, answer, {"usage": {**counts, "total_tokens": 999}})

    assert _row_tokens(row) == (11, 5, 16)



@pytest.mark.parametrize("case", list(_PROVIDER_ONLY_COUNTS))
def test_whole_answer_whose_only_count_is_one_a_provider_adds_says_the_provider_reported(case: str) -> None:
    """
    A whole answer whose usage counts only what the provider adds (Anthropic's web fetches, xAI's sources and server
    side tools, Perplexity's citations and searches) reported a count, so its row keeps the zeros v1.106.3 writes and
    says `provider`
    """
    provider, counts = _PROVIDER_ONLY_COUNTS[case]
    call_type: Final = "anthropic_messages" if provider == "anthropic" else "acompletion"
    logging_obj: Final = _provenance_logging_obj(call_type, _PROVIDER_MODELS[provider], provider, stream=False)

    row: Final = _whole_spend_row(logging_obj, _whole_provider_only_count(logging_obj, provider, counts))

    assert (_row_tokens(row), _row_usage_source(row)) == ((0, 0, 0), "provider")


@pytest.mark.parametrize("case", list(_PROVIDER_ONLY_COUNTS))
def test_streamed_answer_whose_only_count_is_one_a_provider_adds_is_not_counted_by_litellm(case: str) -> None:
    """
    A stream whose usage counts only what the provider adds reported a count, so LiteLLM bills the zeros v1.106.3
    writes and says `provider`, never its own count of the request and the reply
    """
    provider, counts = _PROVIDER_ONLY_COUNTS[case]
    logging_obj: Final = _provenance_logging_obj("acompletion", _PROVIDER_MODELS[provider], provider, stream=True)

    row: Final = _streamed_spend_row(logging_obj, _streamed_provider_only_count(logging_obj, provider, counts))

    assert (_row_tokens(row), _row_usage_source(row)) == ((0, 0, 0), "provider")


@pytest.mark.parametrize("route", ["chat_openai_compatible", "gemini"])
@pytest.mark.parametrize("case", ["partial-prompt", "partial-completion"])
def test_streamed_answer_missing_a_side_keeps_the_missing_side_at_zero(route: str, case: str) -> None:
    """
    A stream whose usage left one side out is not estimated, so it keeps the side it reported and the 0 v1.106.3 writes
    for the missing one, totalled as v1.106.3 sums a stream's sides, with `provider`
    """
    call_type, model, provider, build = _STREAMED_ROUTES[route]
    logging_obj: Final = _provenance_logging_obj(call_type, model, provider, stream=True)

    row: Final = _streamed_spend_row(logging_obj, build(logging_obj, case))

    sides: Final = (_INPUT_TOKENS, 0) if case == "partial-prompt" else (0, _OUTPUT_TOKENS)
    assert _row_tokens(row) == (*sides, sum(sides))
    assert _row_usage_source(row) == "provider"


def test_streamed_responses_answer_keeps_the_input_it_reported() -> None:
    """A Responses stream whose usage reports input only keeps it, and its missing output stays 0, as in v1.106.3"""
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True)

    row: Final = _streamed_spend_row(logging_obj, _responses_stream(logging_obj, "partial-total"))

    assert _row_tokens(row) == (_INPUT_TOKENS, 0, _INPUT_TOKENS)
    assert _row_usage_source(row) == "provider"


def test_streamed_responses_answer_with_a_null_detail_totals_both_sides() -> None:
    """A streamed Responses usage of both sides, a total of 0 and a null cached count bills the sum of its sides"""
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True)

    row: Final = _streamed_spend_row(logging_obj, _responses_stream(logging_obj, "cached-null-total-zero"))

    assert _row_tokens(row) == (_INPUT_TOKENS, 84, _INPUT_TOKENS + 84)
    assert _row_usage_source(row) == "provider"


def _streamed_responses_stamped_cost(case: str) -> object:
    """The cost a Responses stream stamped on the usage it billed, as its row stores it"""
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True)
    row: Final = _streamed_spend_row(logging_obj, _responses_stream(logging_obj, case))
    return json.loads(row["metadata"])["additional_usage_values"].get("cost")


def test_streamed_responses_answer_with_a_null_cached_detail_stamps_its_cost_like_its_twin() -> None:
    """A null cached count reports nothing: the stream stamps its usage with the cost the same stream without it gets"""
    left_out: Final = _streamed_responses_stamped_cost("cached-left-out-total-zero")

    assert left_out is not None
    assert _streamed_responses_stamped_cost("cached-null-total-zero") == left_out


def test_streamed_messages_answer_keeps_output_reported_only_in_iterations() -> None:
    """
    A message_delta that reports the output only in compaction iterations reports it: message_start's output 0 is a
    placeholder, but the iterations' 20 and 25 are the provider's count, never replaced by an estimate
    """
    logging_obj: Final = _provenance_logging_obj("anthropic_messages", "claude-haiku-4-5", "anthropic", stream=True)

    row: Final = _streamed_spend_row(logging_obj, _messages_stream(logging_obj, "iterations"))

    assert _row_tokens(row) == (_INPUT_TOKENS, 45, _INPUT_TOKENS + 45)
    assert _row_usage_source(row) == "provider"


@pytest.mark.parametrize("model", ["gpt-4o-mini", "zz-usage-proof-unmapped"])
def test_whole_answer_with_full_usage_keeps_its_counts_and_bills_its_price_or_zero(model: str) -> None:
    """A fully reported answer keeps its counts; a priced model bills them, an unpriced one bills $0"""
    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
        convert_to_model_response_object,
    )

    logging_obj: Final = _provenance_logging_obj("acompletion", model, "openai", stream=False)
    answer: Final = convert_to_model_response_object(
        response_object={
            "id": "chatcmpl-provenance",
            "object": "chat.completion",
            "created": 1767225600,
            "model": model,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": _PROVENANCE_REPLY}, "finish_reason": "stop"}
            ],
            "usage": _counts("full", "prompt_tokens", "completion_tokens", "total_tokens"),
        },
        model_response_object=litellm.ModelResponse(),
        hidden_params={"headers": {}},
    )

    row: Final = _whole_spend_row(logging_obj, answer)

    assert _row_tokens(row) == (_INPUT_TOKENS, _OUTPUT_TOKENS, _INPUT_TOKENS + _OUTPUT_TOKENS)
    priced: Final = model in litellm.model_cost
    expected_spend: Final = _priced(model, "openai", _INPUT_TOKENS, _OUTPUT_TOKENS) if priced else 0.0
    assert _written_spend(logging_obj) == pytest.approx(expected_spend)


@pytest.mark.parametrize(
    "details",
    [
        {"completion_tokens_details": {"reasoning_tokens": _REASONING_TOKENS}},
        {"prompt_tokens_details": {"cached_tokens": None, "cache_creation_tokens": _REASONING_TOKENS}},
    ],
    ids=["reasoning", "cache-write"],
)
def test_whole_answer_reporting_a_count_only_in_its_details_says_the_provider_reported_it(
    details: Mapping[str, object],
) -> None:
    """A usage whose three counts are null but whose details carry a count is the provider's report, not no usage"""
    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
        convert_to_model_response_object,
    )

    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=False)
    answer: Final = convert_to_model_response_object(
        response_object={
            "id": "chatcmpl-provenance",
            "object": "chat.completion",
            "created": 1767225600,
            "model": "gpt-4o-mini",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": _PROVENANCE_REPLY}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None, **details},
        },
        model_response_object=litellm.ModelResponse(),
        hidden_params={"headers": {}},
    )

    row: Final = _whole_spend_row(logging_obj, answer)

    assert _row_usage_source(row) == "provider"


def _failure_spend_row(logging_obj: Logging) -> SpendLogsPayload:
    """The row a call that failed after its 200 writes, from what its failure path recorded"""
    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    now: Final = datetime.datetime.now(timezone.utc)
    standard_logging_object: Final = get_standard_logging_object_payload(
        kwargs=logging_obj.model_call_details,
        init_response_obj=None,
        start_time=now,
        end_time=now,
        logging_obj=logging_obj,
        status="failure",
    )
    return get_logging_payload(
        kwargs={**logging_obj.model_call_details, "standard_logging_object": standard_logging_object},
        response_obj=None,
        start_time=now,
        end_time=now,
    )


@pytest.mark.asyncio
async def test_stream_that_fails_after_its_200_bills_what_it_relayed_as_estimated() -> None:
    """
    A stream that broke after relaying text bills its prompt and that text, counted by LiteLLM, on its failure row,
    and the row says `estimated`
    """
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler

    logging_obj: Final = _provenance_logging_obj("acompletion", "gateway-probe-stream", "hosted_vllm", stream=True)
    parser: Final = OpenAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    text: Final = parser.chunk_parser(
        {
            "id": "chatcmpl-provenance",
            "object": "chat.completion.chunk",
            "created": 1767225600,
            "model": "gateway-probe-stream",
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": _PROVENANCE_REPLY}, "finish_reason": None}
            ],
        }
    )

    async def broken_stream() -> AsyncIterator[object]:
        yield text
        raise ValueError("the upstream sent an event that is not JSON")

    wrapper: Final = CustomStreamWrapper(
        completion_stream=broken_stream(),
        model="gateway-probe-stream",
        custom_llm_provider="hosted_vllm",
        logging_obj=logging_obj,
    )
    with pytest.raises(Exception, match="not JSON"):
        async for _ in wrapper:
            pass
    row: Final = _failure_spend_row(logging_obj)

    sides: Final = _counted("gateway-probe-stream")
    assert _row_tokens(row) == (*sides, sum(sides))
    assert _row_usage_source(row) == "estimated"


async def _cut_openai_stream(
    logging_obj: Logging, *usage_counts: Mapping[str, object], relayed: str = _PROVENANCE_REPLY
) -> None:
    """An OpenAI stream that relays `relayed`, reports each of `usage_counts` on an event of its own, then breaks"""
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler

    parser: Final = OpenAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    chunk: Final = {"id": "chatcmpl-provenance", "object": "chat.completion.chunk", "created": 1767225600}
    text: Final = parser.chunk_parser(
        {
            **chunk,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": relayed}, "finish_reason": None}],
        }
    )
    usages: Final = tuple(
        parser.chunk_parser({**chunk, "model": "gpt-4o-mini", "choices": [], "usage": counts})
        for counts in usage_counts
    )

    async def cut_stream() -> AsyncIterator[object]:
        yield text
        for usage in usages:
            yield usage
        raise ValueError("the upstream closed the connection")

    wrapper: Final = CustomStreamWrapper(
        completion_stream=cut_stream(),
        model="gpt-4o-mini",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
        stream_options={"include_usage": True},
    )
    with pytest.raises(Exception, match="closed the connection"):
        async for _ in wrapper:
            pass


@pytest.mark.asyncio
async def test_stream_cut_after_a_reported_completion_bills_that_completion() -> None:
    """
    A stream that broke after its 200 bills the completion an event reported before the break, its reasoning detail
    among it, as v1.106.3 does, beside the prompt that event reported, and the row says `provider`
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=True)
    reasoning: Final = 40

    await _cut_openai_stream(
        logging_obj,
        {
            "prompt_tokens": _INPUT_TOKENS,
            "completion_tokens": _OUTPUT_TOKENS,
            "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        },
    )
    row: Final = _failure_spend_row(logging_obj)

    assert _row_tokens(row) == (_INPUT_TOKENS, _OUTPUT_TOKENS, _INPUT_TOKENS + _OUTPUT_TOKENS)
    assert _row_usage_source(row) == "provider"
    assert json.loads(row["metadata"])["usage_object"]["completion_tokens_details"]["reasoning_tokens"] == reasoning


@pytest.mark.asyncio
async def test_stream_cut_after_a_completion_beside_no_prompt_counts_that_prompt_and_says_estimated() -> None:
    """
    A cut stream whose event reported a completion but no prompt bills that completion beside the prompt LiteLLM
    counts, and the row says `estimated`, since one side is LiteLLM's
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=True)

    await _cut_openai_stream(logging_obj, {"completion_tokens": _OUTPUT_TOKENS})
    row: Final = _failure_spend_row(logging_obj)

    counted: Final = _counted("gpt-4o-mini")[0]
    assert _row_tokens(row) == (counted, _OUTPUT_TOKENS, counted + _OUTPUT_TOKENS)
    assert _row_usage_source(row) == "estimated"


@pytest.mark.asyncio
async def test_stream_cut_after_a_reported_completion_bills_the_last_reasoning_detail_delivered() -> None:
    """
    A cut stream bills the completion as v1.106.3 reads it, the first one reported, beside the reasoning detail of
    the last event that carried a completion breakdown, though that event reported no completion
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=True)
    reported: Final = {
        "prompt_tokens": _INPUT_TOKENS,
        "completion_tokens": 1459,
        "total_tokens": _INPUT_TOKENS + 1459,
        "completion_tokens_details": {"reasoning_tokens": 25},
    }
    later: Final = {
        "completion_tokens": None,
        "total_tokens": None,
        "completion_tokens_details": {"reasoning_tokens": 411},
    }

    await _cut_openai_stream(logging_obj, reported, later)
    row: Final = _failure_spend_row(logging_obj)

    assert _row_tokens(row) == (_INPUT_TOKENS, 1459, _INPUT_TOKENS + 1459)
    assert json.loads(row["metadata"])["usage_object"]["completion_tokens_details"]["reasoning_tokens"] == 411
    assert _row_usage_source(row) == "provider"


@pytest.mark.asyncio
async def test_stream_cut_after_a_split_completion_breakdown_bills_it_as_the_ended_stream_would() -> None:
    """
    A cut stream whose completion total and its breakdown arrived on separate usage frames bills the breakdown the
    later frame sent, its audio count among it, and the spend of that usage, exactly as the same frames read as an
    ended stream, which is how v1.106.3 reads them whether or not the stream was cut
    """
    from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler

    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=True)
    counts: Final = {"prompt_tokens": 12, "completion_tokens": 37, "total_tokens": 49}
    breakdown: Final = {"completion_tokens_details": {"audio_tokens": 37}}
    parser: Final = OpenAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    frame: Final = {"id": "chatcmpl-provenance", "object": "chat.completion.chunk", "created": 1767225600}
    text: Final = {"index": 0, "delta": {"role": "assistant", "content": _PROVENANCE_REPLY}, "finish_reason": None}
    bodies: Final = (
        {**frame, "model": "gpt-4o-mini", "choices": [text]},
        *({**frame, "model": "gpt-4o-mini", "choices": [], "usage": usage} for usage in (counts, breakdown)),
    )

    await _cut_openai_stream(logging_obj, counts, breakdown)
    row: Final = _failure_spend_row(logging_obj)

    ended_response: Final = litellm.stream_chunk_builder(chunks=[parser.chunk_parser(body) for body in bodies])
    ended: Final = getattr(ended_response, "usage", None)
    assert isinstance(ended, litellm.Usage), ended_response
    expected_details: Final = ended.completion_tokens_details
    assert expected_details is not None
    billed_details: Final = json.loads(row["metadata"])["usage_object"]["completion_tokens_details"]
    assert billed_details == expected_details.model_dump(), billed_details
    assert _row_tokens(row) == (ended.prompt_tokens, ended.completion_tokens, ended.total_tokens)
    assert row["spend"] == pytest.approx(sum(litellm.cost_per_token(model="gpt-4o-mini", usage_object=ended)))


@pytest.mark.asyncio
async def test_stream_cut_after_output_whose_completion_is_counted_bills_the_reasoning_an_event_reported() -> None:
    """
    A cut stream whose events reported no completion total counts its reply and bills beside it the reasoning an event
    reported, which the provider charged as output: the completion holds both and its breakdown states the reasoning
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=True)

    await _cut_openai_stream(
        logging_obj, {"prompt_tokens": _INPUT_TOKENS, "completion_tokens_details": {"reasoning_tokens": 30}}
    )
    row: Final = _failure_spend_row(logging_obj)

    reply: Final = _counted("gpt-4o-mini")[1]
    assert _row_tokens(row) == (_INPUT_TOKENS, reply + 30, _INPUT_TOKENS + reply + 30)
    breakdown: Final = json.loads(row["metadata"])["usage_object"].get("completion_tokens_details") or {}
    assert breakdown.get("reasoning_tokens") == 30
    assert _row_usage_source(row) == "estimated"


@pytest.mark.asyncio
async def test_stream_cut_whose_usage_reports_no_count_is_counted_by_litellm() -> None:
    """
    A stream that relayed no billable output and broke after a usage event that reported no count is counted, its
    prompt from the request and its empty reply, and the row says `estimated`, never 0/0/0 as the provider's
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=True)
    no_count: Final = {"completion_tokens": None, "total_tokens": None, "completion_tokens_details": {}}

    await _cut_openai_stream(logging_obj, no_count, relayed="")
    row: Final = _failure_spend_row(logging_obj)

    prompt: Final = _counted("gpt-4o-mini")[0]
    reply: Final = litellm.token_counter(model="gpt-4o-mini", text="", count_response_tokens=True)
    assert _row_tokens(row) == (prompt, reply, prompt + reply)
    assert _row_usage_source(row) == "estimated"


@pytest.mark.asyncio
async def test_stream_cut_whose_usage_reports_a_completion_but_no_prompt_counts_the_prompt() -> None:
    """
    A stream that relayed no billable output and broke after a usage event that reported a completion and cache
    counts but no prompt bills that completion beside the prompt LiteLLM counts, priced as plain input, and the row
    says `estimated`. This is rule (i) of A4, declared against v1.106.3: an OpenAI cached-token count is part of
    the prompt, not a statement of it, so a frame with cache counts and no prompt_tokens reported no input
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=True)
    one_side: Final = {
        "completion_tokens": 2786,
        "prompt_tokens_details": {"cached_tokens": 1387},
        "cache_read_input_tokens": 73,
    }

    await _cut_openai_stream(logging_obj, one_side, relayed="")
    row: Final = _failure_spend_row(logging_obj)

    prompt: Final = _counted("gpt-4o-mini")[0]
    assert _row_tokens(row) == (prompt, 2786, prompt + 2786)
    assert row["spend"] == pytest.approx(_priced("gpt-4o-mini", "openai", prompt, 2786))
    assert _row_usage_source(row) == "estimated"


@pytest.mark.asyncio
async def test_gemini_stream_cut_after_its_thinking_usage_bills_the_completion_it_reported() -> None:
    """
    A Vertex Gemini stream cut after one chunk bills the completion its usageMetadata reported, the thoughts folded
    into it as the parser reads them, instead of counting the reply it relayed
    """
    import httpx

    from litellm.exceptions import MidStreamFallbackError
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import ModelResponseIterator

    logging_obj: Final = _provenance_logging_obj("acompletion", "gemini-2.5-flash", "gemini", stream=True)
    parser: Final = ModelResponseIterator(streaming_response=None, sync_stream=True, logging_obj=logging_obj)
    thinking: Final = {
        "promptTokenCount": 12,
        "candidatesTokenCount": 2,
        "thoughtsTokenCount": 400,
        "totalTokenCount": 414,
    }
    chunk: Final = parser.chunk_parser(_gemini_chunk("Hi", thinking, last=False))

    async def cut_stream() -> AsyncIterator[object]:
        yield chunk
        raise httpx.ReadError("the upstream closed the connection")

    wrapper: Final = CustomStreamWrapper(
        completion_stream=cut_stream(),
        model="gemini-2.5-flash",
        custom_llm_provider="gemini",
        logging_obj=logging_obj,
    )
    with pytest.raises(MidStreamFallbackError):
        async for _ in wrapper:
            pass
    row: Final = _failure_spend_row(logging_obj)

    assert _row_tokens(row) == (12, 402, 414)
    assert _row_usage_source(row) == "provider"


_RESPONSES_FAILURE_EXITS: Final = ("end-of-stream", "read-timeout", "error-event", "failed-event")
_PARTIAL_FAILED_USAGES: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "input-only": {"input_tokens": _INPUT_TOKENS},
        "output-only": {"output_tokens": _OUTPUT_TOKENS},
        "input-and-reasoning": {"input_tokens": _INPUT_TOKENS, "output_tokens_details": {"reasoning_tokens": 30}},
    }
)


async def _failed_responses_stream(
    logging_obj: Logging, exit_kind: str, relayed: str = "text", in_progress_usage: object = None
) -> None:
    """
    A Responses stream that relays text, only a reasoning summary when `relayed` is "reasoning", or nothing when it is
    "nothing", after its 200 and then fails the way `exit_kind` names; `in_progress_usage` is the usage its
    response.in_progress event reports, none when it is None
    """
    import httpx

    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

    created: Final = {**_responses_body(None), "status": "in_progress", "output": []}
    text: Final = {"item_id": "msg_provenance", "output_index": 0, "content_index": 0, "delta": _PROVENANCE_REPLY}
    summary: Final = {"item_id": "rs_provenance", "output_index": 0, "summary_index": 0, "delta": _PROVENANCE_REPLY}
    relayed_events: Final = {
        "reasoning": ({"type": "response.reasoning_summary_text.delta", "sequence_number": 1, **summary},),
        "nothing": (),
    }.get(relayed, ({"type": "response.output_text.delta", "sequence_number": 1, **text},))
    error: Final = {"code": "server_error", "message": "terminated"}
    failed: Final = {**created, "status": "failed", "error": error}
    terminal: Final[Mapping[str, Mapping[str, object]]] = {
        "error-event": {"type": "error", **error},
        "failed-event": {"type": "response.failed", "response": failed},
        "failed-event-with-usage": {
            "type": "response.failed",
            "response": {**failed, "usage": _counts("full", "input_tokens", "output_tokens", "total_tokens")},
        },
        **{
            f"failed-event-{name}": {"type": "response.failed", "response": {**failed, "usage": partial_usage}}
            for name, partial_usage in _PARTIAL_FAILED_USAGES.items()
        },
    }
    in_progress_response: Final = {**created, "usage": in_progress_usage}
    in_progress: Final = (
        ()
        if in_progress_usage is None
        else ({"type": "response.in_progress", "sequence_number": 0, "response": in_progress_response},)
    )
    events: Final = (
        {"type": "response.created", "sequence_number": 0, "response": created},
        *in_progress,
        *relayed_events,
        *((terminal[exit_kind],) if exit_kind in terminal else ()),
    )

    async def wire() -> AsyncIterator[bytes]:
        for event in events:
            yield f"data: {json.dumps(event)}\n\n".encode()
        if exit_kind == "read-timeout":
            raise httpx.ReadTimeout("the upstream stopped sending")

    iterator: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire()),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"input": _PROVENANCE_PROMPT[0]["content"]},
        custom_llm_provider="openai",
    )
    raised: Final = (
        "the upstream stopped sending" if exit_kind == "read-timeout" else "terminated|terminal event|in-stream error"
    )
    with pytest.raises(Exception, match=raised):
        async for _ in iterator:
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_kind", _RESPONSES_FAILURE_EXITS)
async def test_responses_stream_that_fails_after_relaying_text_bills_it_as_estimated(exit_kind: str) -> None:
    """
    Every way a Responses stream can fail after its 200 and some relayed text (the stream ending early, a read
    timeout, an `error` event, a `response.failed` without usage) bills the prompt and the relayed text, counted by
    LiteLLM, on its failure row, which says `estimated`
    """
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True)

    await _failed_responses_stream(logging_obj, exit_kind)
    row: Final = _failure_spend_row(logging_obj)

    sides: Final = _counted("gpt-4o-mini")
    assert _row_tokens(row) == (*sides, sum(sides))
    assert _row_usage_source(row) == "estimated"


@pytest.mark.asyncio
@pytest.mark.parametrize("relayed", ["reasoning", "nothing"])
async def test_failed_responses_stream_bills_its_prompt_and_any_relayed_summary(relayed: str) -> None:
    """
    A Responses stream that fails after its 200 having relayed only a reasoning summary, or nothing yet, bills its
    prompt and the summary it relayed, counted by LiteLLM and priced, on its failure row, which says `estimated`
    """
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True)

    await _failed_responses_stream(logging_obj, "end-of-stream", relayed=relayed)
    row: Final = _failure_spend_row(logging_obj)

    prompt, reply = _counted("gpt-4o-mini")
    completion: Final = reply if relayed == "reasoning" else 0
    assert _row_tokens(row) == (prompt, completion, prompt + completion)
    assert _row_usage_source(row) == "estimated"
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(
        _priced("gpt-4o-mini", "openai", prompt, completion)
    )


_HOP_USAGES: Final = MappingProxyType(
    {
        "primary-output-left-out": {"input_tokens": 11, "total_tokens": 11},
        "primary-complete": {"input_tokens": 11, "output_tokens": 0, "total_tokens": 11},
        "fallback-output-left-out": {"input_tokens": 5, "total_tokens": 5},
        "fallback-complete": {"input_tokens": 5, "output_tokens": 0, "total_tokens": 5},
    }
)


def _reporting_responses_stream(logging_obj: Logging, events: Sequence[Mapping[str, object]]) -> object:
    import httpx

    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

    sse: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return ResponsesAPIStreamingIterator(
        response=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode()),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"input": _PROVENANCE_PROMPT[0]["content"]},
        custom_llm_provider="openai",
    )


async def _received_until_error(stream: object) -> tuple[object, ...]:
    received: Final[list[object]] = []  # mutable-ok: collects what the client received before an error ended it
    try:
        async for event in cast(AsyncIterator[object], stream):
            received.append(event)
    except Exception as error:  # noqa: BLE001  # the error that ended the client's stream is the outcome under test
        received.append(error)
    return tuple(received)


async def _responses_hop(
    primary_usage: Mapping[str, object] | None, fallback_usage: Mapping[str, object]
) -> tuple[tuple[object, ...], SpendLogsPayload]:
    """
    A Responses stream through the Router whose primary relays text, then fails on a response.failed event carrying
    `primary_usage`, and whose fallback relays text and completes with `fallback_usage`: what the client received, the
    error that ended its stream last if one did, and the fallback's row
    """
    text: Final = {"item_id": "msg_provenance", "output_index": 0, "content_index": 0, "delta": _PROVENANCE_REPLY}
    error: Final = {"code": "server_error", "message": "The upstream had an error"}
    failed: Final = {**_responses_body(primary_usage), "status": "failed", "error": error}
    fallback_logging: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True)
    primary: Final = _reporting_responses_stream(
        _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True),
        (
            {"type": "response.output_text.delta", "sequence_number": 1, **text},
            {"type": "response.failed", "sequence_number": 2, "response": failed},
        ),
    )
    fallback: Final = _reporting_responses_stream(
        fallback_logging,
        (
            {"type": "response.output_text.delta", "sequence_number": 1, **text},
            {
                "type": "response.completed",
                "sequence_number": 2,
                "response": _responses_body(fallback_usage),
            },
        ),
    )
    router: Final = litellm.Router(
        model_list=[{"model_name": "gpt-4o-mini", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk"}}],
        fallbacks=[{"gpt-4o-mini": ["gpt-4o-mini"]}],
    )
    with patch.object(router, "async_function_with_fallbacks_common_utils", return_value=fallback):
        wrapped: Final = await router._aresponses_streaming_iterator(
            response=primary,
            initial_kwargs={"model": "gpt-4o-mini", "stream": True, "input": _PROVENANCE_PROMPT[0]["content"]},
        )
        received: Final = await _received_until_error(wrapped)
    await asyncio.sleep(0)
    return received, _streamed_spend_row(fallback_logging, fallback_logging.dispatched[-1].response)


def _usage_sides(event: object) -> tuple[object, object, object]:
    usage: Final = getattr(getattr(event, "response", None), "usage", None)
    return tuple(getattr(usage, side, None) for side in ("input_tokens", "output_tokens", "total_tokens"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary_usage", "fallback_usage"),
    [
        ("primary-complete", "fallback-output-left-out"),
        ("primary-output-left-out", "fallback-complete"),
        ("primary-output-left-out", "fallback-output-left-out"),
    ],
)
async def test_responses_fallback_stream_whose_usage_leaves_a_side_out_serves_and_bills_as_its_complete_twin(
    primary_usage: str, fallback_usage: str
) -> None:
    """
    A Responses stream that falls back mid-stream, where the primary's or the fallback's usage leaves its output out,
    serves to its end with the summed usage and bills the row the same request writes when each usage reports its
    output as 0. v1.106.3 reads each usage by attribute, so the dict a failed validation left ends the stream with an
    AttributeError
    """
    received, row = await _responses_hop(_HOP_USAGES[primary_usage], _HOP_USAGES[fallback_usage])
    twin_received, twin_row = await _responses_hop(_HOP_USAGES["primary-complete"], _HOP_USAGES["fallback-complete"])

    assert [type(event).__name__ for event in received if isinstance(event, Exception)] == []
    assert getattr(received[-1], "type", None) == getattr(twin_received[-1], "type", None) == "response.completed"
    assert _usage_sides(received[-1]) == _usage_sides(twin_received[-1]) == (16, 0, 16)
    twin_cost: Final = _row_stamped_cost(twin_row)
    assert isinstance(twin_cost, float) and twin_cost > 0
    assert _row_usage_values(row) == _row_usage_values(twin_row)


def _row_usage_values(row: SpendLogsPayload) -> tuple[object, ...]:
    """
    A row's counts, source, and the usage's additional values with the stamped cost among them. The test logging never
    prices the row, so its spend is 0 on every row and the stamped cost is the price these rows compare
    """
    additional: Final = json.loads(row["metadata"]).get("additional_usage_values")
    return (_row_tokens(row), _row_usage_source(row), additional)


def _row_stamped_cost(row: SpendLogsPayload) -> object:
    """The cost the stream stamped on the usage it billed, as the row stores it with the usage's additional values"""
    additional: Final = json.loads(row["metadata"]).get("additional_usage_values") or {}
    return additional.get("cost")


def _served_usage_cost(event: object) -> object:
    return getattr(getattr(getattr(event, "response", None), "usage", None), "cost", None)


_REFUSED_FALLBACK_USAGES: Final[Mapping[str, tuple[Mapping[str, object], Mapping[str, object], bool]]] = (
    MappingProxyType(
        {
            "output-left-out": (
                {"input_tokens": 5, "total_tokens": 5},
                {"input_tokens": 5, "output_tokens": 0, "total_tokens": 5},
                True,
            ),
            "output-null-beside-reasoning": (
                {"input_tokens": 1938, "output_tokens": None, "output_tokens_details": {"reasoning_tokens": 0}},
                {
                    "input_tokens": 1938,
                    "output_tokens": 0,
                    "total_tokens": 1938,
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
                True,
            ),
            "input-null": (
                {"input_tokens": None, "output_tokens": 50, "total_tokens": 50},
                {"input_tokens": 0, "output_tokens": 50, "total_tokens": 50},
                True,
            ),
            "total-null-beside-cached": (
                {
                    "input_tokens": 787,
                    "output_tokens": 1501,
                    "total_tokens": None,
                    "input_tokens_details": {"cached_tokens": 600},
                },
                {
                    "input_tokens": 787,
                    "output_tokens": 1501,
                    "total_tokens": 2288,
                    "input_tokens_details": {"cached_tokens": 600},
                },
                True,
            ),
            "cached-null": (
                {
                    "input_tokens": 5,
                    "output_tokens": 0,
                    "total_tokens": 5,
                    "input_tokens_details": {"cached_tokens": None},
                },
                {"input_tokens": 5, "output_tokens": 0, "total_tokens": 5, "input_tokens_details": {}},
                True,
            ),
            "no-side-a-total-and-cached": (
                {
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": 292,
                    "input_tokens_details": {"cached_tokens": 1459},
                    "output_tokens_details": {},
                },
                {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 292,
                    "input_tokens_details": {"cached_tokens": 1459},
                    "output_tokens_details": {},
                },
                True,
            ),
            "no-side-only-a-total": (
                {
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": 743,
                    "input_tokens_details": None,
                    "output_tokens_details": {"reasoning_tokens": None},
                },
                {"input_tokens": 0, "output_tokens": 0, "total_tokens": 743, "output_tokens_details": {}},
                False,
            ),
            "no-count-but-cached": (
                {
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                    "input_tokens_details": {"cached_tokens": 1433},
                },
                {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "input_tokens_details": {"cached_tokens": 1433},
                },
                True,
            ),
        }
    )
)
"""
Fallback usages ResponseAPIUsage refuses, a side or the total left out or null, a null cached detail, or no side at
all, each with its complete twin (every null dropped, a side left out 0, a total left out the sum of the sides) and
whether the twin bills a cost above 0
"""


@pytest.mark.asyncio
@pytest.mark.parametrize("primary_usage", ["primary-complete", "primary-output-left-out"])
@pytest.mark.parametrize("shape", list(_REFUSED_FALLBACK_USAGES))
async def test_responses_fallback_stream_whose_usage_is_refused_bills_and_stamps_as_its_complete_twin(
    shape: str, primary_usage: str
) -> None:
    """
    A Responses stream that falls back mid-stream, where the fallback's usage is one ResponseAPIUsage refuses, serves
    the usage and writes the row, with its stamped cost, that the same request writes when that usage is its complete
    twin
    """
    refused, twin, priced = _REFUSED_FALLBACK_USAGES[shape]

    received, row = await _responses_hop(_HOP_USAGES[primary_usage], refused)
    twin_received, twin_row = await _responses_hop(_HOP_USAGES[primary_usage], twin)

    twin_cost: Final = _row_stamped_cost(twin_row)
    assert (isinstance(twin_cost, float) and twin_cost > 0) is priced
    assert [type(event).__name__ for event in received if isinstance(event, Exception)] == []
    assert _row_usage_values(row) == _row_usage_values(twin_row)
    assert _usage_sides(received[-1]) == _usage_sides(twin_received[-1])
    assert _served_usage_cost(received[-1]) == _served_usage_cost(twin_received[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["output-left-out", "output-null-beside-reasoning"])
async def test_responses_stream_whose_usage_is_refused_stamps_no_cost_outside_a_fallback_hop(shape: str) -> None:
    """
    Outside a Router hop a Responses usage that ResponseAPIUsage refuses is not read as its complete twin, so the row
    stamps no cost, as v1.106.3 writes it
    """
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True)
    text: Final = {"item_id": "msg_provenance", "output_index": 0, "content_index": 0, "delta": _PROVENANCE_REPLY}
    completed: Final = _responses_body(_REFUSED_FALLBACK_USAGES[shape][0])
    stream: Final = _reporting_responses_stream(
        logging_obj,
        (
            {"type": "response.output_text.delta", "sequence_number": 1, **text},
            {"type": "response.completed", "sequence_number": 2, "response": completed},
        ),
    )

    received: Final = await _received_until_error(stream)
    await asyncio.sleep(0)
    row: Final = _streamed_spend_row(logging_obj, logging_obj.dispatched[-1].response)

    assert [type(event).__name__ for event in received if isinstance(event, Exception)] == []
    assert _row_stamped_cost(row) is None


@pytest.mark.asyncio
async def test_responses_fallback_after_a_stream_whose_usage_reports_no_count_serves_the_fallbacks_own_usage() -> None:
    """
    A replaced stream whose usage reports no count has no complete twin to sum, so the fallback serves and bills its
    own usage, stamped cost included, as the same request does when that stream sent a null usage
    """
    no_count: Final = {"input_tokens": None, "output_tokens": None, "total_tokens": None}

    received, row = await _responses_hop(no_count, _HOP_USAGES["fallback-complete"])
    twin_received, twin_row = await _responses_hop(None, _HOP_USAGES["fallback-complete"])

    assert [type(event).__name__ for event in received if isinstance(event, Exception)] == []
    assert _row_usage_values(row) == _row_usage_values(twin_row)
    assert _usage_sides(received[-1]) == _usage_sides(twin_received[-1]) == (5, 0, 5)
    assert _served_usage_cost(received[-1]) == _served_usage_cost(twin_received[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reported", "cached", "output"),
    [
        (_counts("full", "input_tokens", "output_tokens", "total_tokens"), None, _OUTPUT_TOKENS),
        ({"input_tokens": _INPUT_TOKENS}, None, None),
        ({"input_tokens": _INPUT_TOKENS, "output_tokens": None, "total_tokens": _INPUT_TOKENS}, None, None),
        ({"input_tokens": _INPUT_TOKENS, "input_tokens_details": {"cached_tokens": 1000}}, 1000, None),
    ],
    ids=["full", "input-only", "null-output", "input-only-with-details"],
)
async def test_responses_stream_cut_after_an_event_reported_its_input_bills_that_input(
    reported: object, cached: int | None, output: int | None
) -> None:
    """
    A Responses stream that breaks after its 200 bills the input, with its details, that an event reported before
    the break, never the prompt LiteLLM counts. It bills an output that event reported, and counts the text it
    relayed where no event reported one, which is where the row reads `estimated`
    """
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True)

    await _failed_responses_stream(logging_obj, "end-of-stream", in_progress_usage=reported)
    row: Final = _failure_spend_row(logging_obj)

    billed: Final = _counted("gpt-4o-mini")[1] if output is None else output
    billed_details: Final = logging_obj.model_call_details["combined_usage_object"].prompt_tokens_details
    assert _row_tokens(row) == (_INPUT_TOKENS, billed, _INPUT_TOKENS + billed)
    assert _row_usage_source(row) == ("estimated" if output is None else "provider")
    assert (None if billed_details is None else billed_details.cached_tokens) == cached


@pytest.mark.asyncio
async def test_responses_stream_failed_with_its_own_usage_bills_the_provider_count() -> None:
    """A `response.failed` that carries usage bills that usage as the provider's, never the relayed-text estimate"""
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True)

    await _failed_responses_stream(logging_obj, "failed-event-with-usage")
    row: Final = _failure_spend_row(logging_obj)

    assert _row_tokens(row) == (_INPUT_TOKENS, _OUTPUT_TOKENS, _INPUT_TOKENS + _OUTPUT_TOKENS)
    assert _row_usage_source(row) == "provider"


def _record_chat_stream_partial_usage(logging_obj: Logging) -> None:
    """A Chat stream that relayed one text chunk records its partial usage, as it does when the stream then breaks"""
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler

    parser: Final = OpenAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    delta: Final = {"role": "assistant", "content": _PROVENANCE_REPLY}
    text: Final = parser.chunk_parser(
        {
            "id": "chatcmpl-provenance",
            "object": "chat.completion.chunk",
            "created": 1767225600,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter((text, text)), model="gpt-4o-mini", custom_llm_provider="openai", logging_obj=logging_obj
    )
    next(wrapper)
    wrapper._record_partial_usage_for_failure()


def _record_logged_partial_usage(logging_obj: Logging) -> None:
    counted: Final = _counted("gpt-4o-mini")
    logging_obj.record_partial_usage_for_failure(
        litellm.Usage(prompt_tokens=counted[0], completion_tokens=counted[1], total_tokens=sum(counted)).as_estimate(),
        _priced("gpt-4o-mini", "openai", *counted),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("handler", ["async", "sync"])
@pytest.mark.parametrize(
    "record", [_record_logged_partial_usage, _record_chat_stream_partial_usage], ids=["logging", "chat-stream"]
)
async def test_a_failed_attempts_recovered_usage_reaches_its_failure_row_but_not_a_later_success(
    record: Callable[[Logging], None], handler: str
) -> None:
    """
    On the logging object a request's attempts share, the usage a failed stream recovered, by the logging object's
    recorder or by the Chat stream wrapper, bills that failure's row through either failure handler (the executor runs
    the sync one), and the next attempt's success row bills its own reported usage, never the dead attempt's estimate
    """
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True)
    counted: Final = _counted("gpt-4o-mini")
    record(logging_obj)
    error: Final = litellm.InternalServerError(message="overloaded", llm_provider="openai", model="gpt-4o-mini")

    if handler == "async":
        await logging_obj.async_failure_handler(exception=error, traceback_exception="")
    else:
        logging_obj.failure_handler(exception=error, traceback_exception="")
    now: Final = datetime.datetime.now(timezone.utc)
    failure_row: Final = get_logging_payload(
        kwargs=dict(logging_obj.model_call_details), response_obj=None, start_time=now, end_time=now
    )
    success_row: Final = _streamed_spend_row(logging_obj, await _billed_responses_stream(logging_obj, "full"))

    assert (*_row_tokens(failure_row), _row_usage_source(failure_row)) == (*counted, sum(counted), "estimated")
    assert (*_row_tokens(success_row), _row_usage_source(success_row)) == (
        _INPUT_TOKENS,
        _OUTPUT_TOKENS,
        _INPUT_TOKENS + _OUTPUT_TOKENS,
        "provider",
    )


async def _failed_chat_attempt(
    logging_obj: Logging, deployment: str, usage: Mapping[str, int], relayed: str | None
) -> None:
    """
    One attempt, on `deployment`, of a request whose attempts share `logging_obj`: a Chat stream that relays `relayed`
    when it is a str, nothing when it is None, reports `usage`, then breaks
    """
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler

    logging_obj.update_environment_variables(
        litellm_params={
            "metadata": {"model_group": f"group-{deployment}", "model_info": {"id": f"dep-{deployment}"}},
            "model_info": {"id": f"dep-{deployment}"},
        },
        optional_params={},
        model="gpt-4o-mini",
        custom_llm_provider="openai",
    )
    parser: Final = OpenAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    chunk: Final = {"id": "chatcmpl-attempt", "object": "chat.completion.chunk", "created": 1767225600}
    delta: Final = {"role": "assistant", "content": relayed}
    text: Final = (
        ()
        if relayed is None
        else (parser.chunk_parser({**chunk, "model": "gpt-4o-mini", "choices": [{"index": 0, "delta": delta}]}),)
    )
    reported: Final = parser.chunk_parser({**chunk, "model": "gpt-4o-mini", "choices": [], "usage": dict(usage)})

    async def cut_stream() -> AsyncIterator[object]:
        for streamed in (*text, reported):
            yield streamed
        raise ValueError("the upstream closed the connection")

    wrapper: Final = CustomStreamWrapper(
        completion_stream=cut_stream(),
        model="gpt-4o-mini",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
        stream_options={"include_usage": True},
    )
    with pytest.raises(Exception, match="closed the connection"):
        async for _ in wrapper:
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize("first_relays", [False, True], ids=["neither-relays", "first-relays"])
async def test_chat_request_whose_attempts_all_fail_bills_the_last_attempt_that_relayed_output_else_the_last(
    first_relays: bool,
) -> None:
    """
    On Chat, a request whose attempts share one logging object and all fail bills the last attempt that relayed
    output to the client, under that attempt's deployment, with the counts that attempt's event reported, and the
    last attempt, as the base does, when none relayed
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=True)
    first: Final = {"prompt_tokens": 77, "completion_tokens": 5, "total_tokens": 82}
    total: Final = _INPUT_TOKENS + _OUTPUT_TOKENS
    last: Final = {"prompt_tokens": _INPUT_TOKENS, "completion_tokens": _OUTPUT_TOKENS, "total_tokens": total}

    await _failed_chat_attempt(logging_obj, "a", first, _PROVENANCE_REPLY if first_relays else None)
    await _failed_chat_attempt(logging_obj, "b", last, None)
    row: Final = _failure_spend_row(logging_obj)

    assert (*_row_tokens(row), row["model_id"]) == (
        (77, 5, 82, "dep-a") if first_relays else (_INPUT_TOKENS, _OUTPUT_TOKENS, total, "dep-b")
    )


def test_streamed_messages_placeholder_output_keeps_the_placeholder() -> None:
    """
    A message_delta without an output count keeps v1.106.3's numbers, so a stream whose message_delta reports
    no output keeps the message_start output placeholder and the input it reported, with `provider`
    """
    logging_obj: Final = _provenance_logging_obj("anthropic_messages", "claude-haiku-4-5", "anthropic", stream=True)

    row: Final = _streamed_spend_row(logging_obj, _messages_stream(logging_obj, "placeholder-output"))

    assert _row_tokens(row) == (_INPUT_TOKENS, 1, _INPUT_TOKENS + 1)
    assert _row_usage_source(row) == "provider"


_GEMINI_THOUGHTS_SIGNATURE: Final = "c2lnbmF0dXJl"
_GEMINI_PROMPT_DETAILS: Final = ({"modality": "TEXT", "tokenCount": 16},)
_GEMINI_NO_COUNT_USAGE: Final = {"trafficType": "ON_DEMAND"}
_GEMINI_THOUGHTS_ONLY_USAGE: Final = {
    "promptTokenCount": 16,
    "totalTokenCount": 52,
    "trafficType": "ON_DEMAND",
    "promptTokensDetails": list(_GEMINI_PROMPT_DETAILS),
    "thoughtsTokenCount": 36,
}
_GEMINI_REPORTED_USAGE: Final = {
    "promptTokenCount": 16,
    "candidatesTokenCount": 22,
    "totalTokenCount": 612,
    "trafficType": "ON_DEMAND",
    "promptTokensDetails": list(_GEMINI_PROMPT_DETAILS),
    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 22}],
    "thoughtsTokenCount": 574,
}
_GEMINI_CAPTURED_TEXT: Final = (
    "Here are three prime numbers above 100, along with the",
    " mathematical explanation of why each is prime.",
)


def _gemini_chunk(text: str, usage: Mapping[str, object], *, last: bool) -> dict[str, object]:
    """A Vertex streamGenerateContent chunk in the shape captured from gemini-3.5-flash on 2026-12-18"""
    part: Final = {"text": text, "thoughtSignature": _GEMINI_THOUGHTS_SIGNATURE} if last else {"text": text}
    candidate: Final = {
        "content": {"role": "model", "parts": [part]},
        **({"finishReason": "MAX_TOKENS"} if last else {}),
    }
    return {"candidates": [candidate], "usageMetadata": dict(usage), "modelVersion": "gemini-3.5-flash"}


def _captured_gemini_stream(
    logging_obj: Logging, texts: Sequence[str], terminal_usage: Mapping[str, object]
) -> object:
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import ModelResponseIterator

    raw: Final = (
        *(_gemini_chunk(text, _GEMINI_NO_COUNT_USAGE, last=False) for text in texts),
        _gemini_chunk("", terminal_usage, last=True),
    )
    parser: Final = ModelResponseIterator(streaming_response=None, sync_stream=True, logging_obj=logging_obj)
    return _wrapped_stream(logging_obj, [parser.chunk_parser(chunk) for chunk in raw], "gemini-2.5-flash", "gemini")


def test_gemini_stream_with_a_completion_aggregate_bills_the_provider_count() -> None:
    """A captured stream whose last usageMetadata sends candidatesTokenCount bills it with the thoughts, as reported"""
    logging_obj: Final = _provenance_logging_obj("acompletion", "gemini-2.5-flash", "gemini", stream=True)

    row: Final = _streamed_spend_row(
        logging_obj, _captured_gemini_stream(logging_obj, _GEMINI_CAPTURED_TEXT, _GEMINI_REPORTED_USAGE)
    )

    assert _row_tokens(row) == (16, 22 + 574, 612)
    assert _row_usage_source(row) == "provider"


@pytest.mark.parametrize(
    ("usage", "tokens", "usage_source"),
    [(_GEMINI_THOUGHTS_ONLY_USAGE, (16, 36, 52), "provider"), (_GEMINI_NO_COUNT_USAGE, (0, 0, 0), "none")],
    ids=["thoughts-only", "no-count"],
)
def test_gemini_whole_answer_bills_what_its_usage_reported(
    usage: Mapping[str, object], tokens: tuple[int, int, int], usage_source: str
) -> None:
    """
    A whole Gemini answer is never counted: thoughts reported without a completion aggregate bill as the completion,
    and a usageMetadata with no count in it reports nothing
    """
    import httpx

    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    logging_obj: Final = _provenance_logging_obj("acompletion", "gemini-2.5-flash", "gemini", stream=False)
    answer: Final = VertexGeminiConfig().transform_response(
        model="gemini-2.5-flash",
        raw_response=httpx.Response(200, json=_gemini_chunk("", usage, last=True)),
        model_response=litellm.ModelResponse(),
        logging_obj=logging_obj,
        request_data={},
        messages=list(_PROVENANCE_PROMPT),
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    row: Final = _whole_spend_row(logging_obj, answer)

    assert _row_tokens(row) == tokens
    assert _row_usage_source(row) == usage_source


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["native", "bridged"])
async def test_responses_stream_billed_on_client_disconnect_says_estimated(route: str) -> None:
    """
    A Responses stream the client left after relayed text is billed at disconnect with LiteLLM's count of the prompt
    and of the text it relayed, and the row says `estimated`, also when the request was bridged to Chat Completions
    (the native stream is the control)
    """
    import httpx

    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.proxy.common_request_processing import _bill_partial_streamed_spend_on_disconnect
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=True)
    created: Final = {**_responses_body(None), "status": "in_progress", "output": []}
    text: Final = {"item_id": "msg_provenance", "output_index": 0, "content_index": 0, "delta": _PROVENANCE_REPLY}
    sse: Final = "".join(
        f"data: {json.dumps(event)}\n\n"
        for event in (
            {"type": "response.created", "sequence_number": 0, "response": created},
            {"type": "response.output_text.delta", "sequence_number": 1, **text},
        )
    )
    stream: Final = (
        ResponsesAPIStreamingIterator(
            response=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode()),
            model="gpt-4o-mini",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=logging_obj,
            request_data={"input": _PROVENANCE_PROMPT[0]["content"]},
            custom_llm_provider="openai",
        )
        if route == "native"
        else LiteLLMCompletionStreamingIterator(
            model="gpt-4o-mini",
            litellm_custom_stream_wrapper=await litellm.acompletion(
                model="gpt-4o-mini",
                messages=list(_PROVENANCE_PROMPT),
                mock_response=f"{_PROVENANCE_REPLY} and a long reply that the client never reads to its end",
                stream=True,
                api_key="test-key",
            ),
            request_input=_PROVENANCE_PROMPT[0]["content"],
            responses_api_request={},
            custom_llm_provider="openai",
        )
    )
    relayed: Final = []  # mutable-ok: the deltas the client read before it left
    async for event in stream:
        if event.type == "response.output_text.delta":
            relayed.append(event.delta)
            break

    assert await _bill_partial_streamed_spend_on_disconnect({"litellm_logging_obj": logging_obj}, stream)
    row: Final = _streamed_spend_row(logging_obj, logging_obj.dispatched[-1].response)

    prompt: Final = litellm.token_counter(model="gpt-4o-mini", messages=list(_PROVENANCE_PROMPT))
    completion: Final = litellm.token_counter(model="gpt-4o-mini", text="".join(relayed), count_response_tokens=True)
    assert completion > 0
    assert _row_tokens(row) == (prompt, completion, prompt + completion)
    assert _row_usage_source(row) == "estimated"


_BRIDGED_START_USAGES: Final[Mapping[str, Mapping[str, int] | None]] = MappingProxyType(
    {
        "reported": {"input_tokens": _INPUT_TOKENS, "output_tokens": 1},
        "reported-zero": {"input_tokens": 0, "output_tokens": 1},
        "cache-read-input-omitted": {"output_tokens": 1, "cache_read_input_tokens": 2961},
        "input-omitted": {"output_tokens": 1},
        "no-usage": None,
    }
)
_BRIDGED_REPORTED_INPUTS: Final = MappingProxyType(
    {"reported": _INPUT_TOKENS, "reported-zero": 0, "cache-read-input-omitted": 2961}
)


@pytest.mark.asyncio
@pytest.mark.parametrize("iteration", ["async", "sync"])
@pytest.mark.parametrize("start_usage", sorted(_BRIDGED_START_USAGES))
async def test_bridged_responses_disconnect_keeps_the_usage_the_provider_already_reported(
    start_usage: str, iteration: str
) -> None:
    """
    A Responses request bridged to an Anthropic Chat stream, read async or sync, which the client leaves after one
    relayed text delta and before message_delta, bills the input message_start reported as v1.106.3 reads it, 0
    included and a flat cache count included, and counts only what no event reported: the output, from the text the
    client was sent, and an input message_start left out
    """
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator
    from litellm.proxy.common_request_processing import _bill_partial_streamed_spend_on_disconnect
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )

    model: Final = "claude-haiku-4-5"
    logging_obj: Final = _provenance_logging_obj("aresponses", model, "anthropic", stream=True)
    usage: Final = _BRIDGED_START_USAGES[start_usage]
    message: Final = {"id": "msg_provenance", "type": "message", "role": "assistant", "model": model, "content": []}
    parser: Final = ModelResponseIterator(streaming_response=None, sync_stream=iteration == "sync")
    events: Final = (
        {"type": "message_start", "message": message if usage is None else {**message, "usage": dict(usage)}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": _PROVENANCE_REPLY}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " never sent on"}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}},
    )

    async def upstream() -> AsyncIterator[object]:
        for event in events:
            yield parser.chunk_parser(event)

    bridge: Final = LiteLLMCompletionStreamingIterator(
        model=model,
        litellm_custom_stream_wrapper=CustomStreamWrapper(
            completion_stream=upstream() if iteration == "async" else iter([parser.chunk_parser(e) for e in events]),
            model=model,
            custom_llm_provider="anthropic",
            logging_obj=logging_obj,
        ),
        request_input=_PROVENANCE_PROMPT[0]["content"],
        responses_api_request={},
        custom_llm_provider="anthropic",
    )
    relayed: Final = []  # mutable-ok: the deltas the client read before it left
    if iteration == "async":
        async for event in bridge:
            if event.type == "response.output_text.delta":
                relayed.append(event.delta)
                break
    else:
        for event in bridge:
            if event.type == "response.output_text.delta":
                relayed.append(event.delta)
                break

    assert await _bill_partial_streamed_spend_on_disconnect({"litellm_logging_obj": logging_obj}, bridge)
    row: Final = _streamed_spend_row(logging_obj, logging_obj.dispatched[-1].response)

    counted_prompt: Final = litellm.token_counter(model=model, messages=list(_PROVENANCE_PROMPT))
    completion: Final = litellm.token_counter(model=model, text="".join(relayed), count_response_tokens=True)
    prompt: Final = _BRIDGED_REPORTED_INPUTS.get(start_usage, counted_prompt)
    assert relayed == [_PROVENANCE_REPLY]
    assert _row_tokens(row) == (prompt, completion, prompt + completion)
    assert _row_usage_source(row) == "estimated"


@pytest.mark.asyncio
async def test_bridged_responses_cut_before_it_served_an_event_keeps_the_chat_rows_usage_object() -> None:
    """
    A Responses request bridged to an Anthropic Chat stream that breaks after a message_start reporting no count,
    before the stream handed the bridge any chunk, served no answer, so its caller got an error and the row is the
    one v1.106.3 writes: the same usage object, field for field, that the Chat route records for that message_start
    cut the same way, no prompt counted, and labelled `none`
    """
    import httpx

    from litellm.exceptions import MidStreamFallbackError
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )

    model: Final = "claude-haiku-4-5"
    usage: Final = {"input_tokens": None, "output_tokens": 0, "cache_creation_input_tokens": None}
    message: Final = {"id": "msg_provenance", "type": "message", "role": "assistant", "model": model, "content": []}

    def cut_wrapper(logging_obj: Logging) -> CustomStreamWrapper:
        parser: Final = ModelResponseIterator(streaming_response=None, sync_stream=False)

        async def upstream() -> AsyncIterator[object]:
            yield parser.chunk_parser({"type": "message_start", "message": {**message, "usage": usage}})
            raise httpx.ReadError("the upstream closed the connection")

        return CustomStreamWrapper(
            completion_stream=upstream(), model=model, custom_llm_provider="anthropic", logging_obj=logging_obj
        )

    bridged_logging: Final = _provenance_logging_obj("aresponses", model, "anthropic", stream=True)
    bridge: Final = LiteLLMCompletionStreamingIterator(
        model=model,
        litellm_custom_stream_wrapper=cut_wrapper(bridged_logging),
        request_input=_PROVENANCE_PROMPT[0]["content"],
        responses_api_request={},
        custom_llm_provider="anthropic",
    )
    with pytest.raises(MidStreamFallbackError):
        async for _ in bridge:
            pass
    chat_logging: Final = _provenance_logging_obj("acompletion", model, "anthropic", stream=True)
    with pytest.raises(MidStreamFallbackError):
        async for _ in cut_wrapper(chat_logging):
            pass
    row: Final = _failure_spend_row(bridged_logging)

    bridged: Final = bridged_logging.model_call_details["combined_usage_object"].model_dump()
    assert bridged == chat_logging.model_call_details["combined_usage_object"].model_dump(), bridged
    assert (_row_tokens(row), row["spend"], _row_usage_source(row)) == ((0, 0, 0), 0, "none")


_TEXT_COMPLETION_CASES: Final = ("full", "zeros", "partial-prompt", "partial-completion", "absent")


@pytest.mark.parametrize("case", _TEXT_COMPLETION_CASES)
def test_streamed_text_completion_keeps_the_sides_its_usage_reported(case: str) -> None:
    """
    A streamed /v1/completions answer keeps the sides its usage reported, 0 included, and counts nothing a reported
    usage left out, as v1.106.3 does; a stream that reported no usage is counted and `estimated`
    """
    from litellm.types.utils import TextCompletionResponse

    logging_obj: Final = _provenance_logging_obj("atext_completion", "gpt-4o-mini", "openai", stream=True)
    reported: Final = _counts(case, "prompt_tokens", "completion_tokens", "total_tokens")

    def chunk(finish_reason: str | None, usage: object) -> TextCompletionResponse:
        text: Final = _PROVENANCE_REPLY if finish_reason is None else ""
        choice: Final = {"text": text, "index": 0, "logprobs": None, "finish_reason": finish_reason}
        return TextCompletionResponse(
            id="cmpl-provenance",
            model="gpt-4o-mini",
            created=1767225600,
            choices=[choice],
            usage=litellm.Usage(**usage) if isinstance(usage, dict) else None,
        )

    assembled: Final = litellm.stream_chunk_builder(
        chunks=[chunk(None, "absent"), chunk("stop", reported)], messages=list(_PROVENANCE_PROMPT)
    )
    row: Final = _streamed_spend_row(logging_obj, assembled)

    counted_prompt, counted_completion = _counted("gpt-4o-mini")
    sides: Final = {
        "full": (_INPUT_TOKENS, _OUTPUT_TOKENS),
        "zeros": (0, 0),
        "partial-prompt": (_INPUT_TOKENS, 0),
        "partial-completion": (0, _OUTPUT_TOKENS),
        "absent": (counted_prompt, counted_completion),
    }[case]
    assert _row_tokens(row) == (*sides, sum(sides))
    assert _row_usage_source(row) == ("estimated" if case == "absent" else "provider")


def test_embedding_usage_set_count_by_count_is_the_providers() -> None:
    """
    An embedding answer whose usage the converter fills in count by count is the provider's usage, never `none`
    beside the counts it holds
    """
    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
        convert_to_model_response_object,
    )

    logging_obj: Final = _provenance_logging_obj("aembedding", "text-embedding-3-small", "openai", stream=False)
    answer: Final = convert_to_model_response_object(
        response_object={
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.25, 0.5]}],
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 5, "total_tokens": 5},
        },
        model_response_object=litellm.EmbeddingResponse(),
        response_type="embedding",
    )

    row: Final = _whole_spend_row(logging_obj, answer)

    assert _row_tokens(row) == (5, 0, 5)
    assert _row_usage_source(row) == "provider"


def test_spend_row_takes_its_counts_from_the_logged_payload_without_reparsing_raw_usage() -> None:
    """
    The row takes its counts and source from the payload logging already normalized: a raw usage the writer could
    not parse again does not cost the call its row
    """
    logging_obj: Final = _provenance_logging_obj("acompletion", "gpt-4o-mini", "openai", stream=False)
    now: Final = datetime.datetime.now(timezone.utc)
    logging_obj._success_handler_helper_fn(result=_whole_chat(logging_obj, "full"), start_time=now, end_time=now)

    row: Final = get_logging_payload(
        kwargs=logging_obj.model_call_details,
        response_obj={"id": "chatcmpl-provenance", "usage": {"prompt_tokens": "not a count"}},
        start_time=now,
        end_time=now,
    )

    assert _row_tokens(row) == (_INPUT_TOKENS, _OUTPUT_TOKENS, _INPUT_TOKENS + _OUTPUT_TOKENS)
    assert _row_usage_source(row) == "provider"


def test_spend_row_keeps_the_normalized_counts_a_raw_null_would_replace() -> None:
    """
    A raw usage whose counts are null or left out does not replace the counts logging normalized, so a Responses
    answer whose sent total is null still bills the total its sides sum to
    """
    logging_obj: Final = _provenance_logging_obj("aresponses", "gpt-4o-mini", "openai", stream=False)
    now: Final = datetime.datetime.now(timezone.utc)
    logging_obj._success_handler_helper_fn(
        result=_whole_responses(logging_obj, "cached-null-total-zero"), start_time=now, end_time=now
    )

    row: Final = get_logging_payload(
        kwargs=logging_obj.model_call_details,
        response_obj={"id": "resp_provenance", "usage": {"input_tokens": _INPUT_TOKENS, "total_tokens": None}},
        start_time=now,
        end_time=now,
    )

    assert _row_tokens(row) == (_INPUT_TOKENS, 84, _INPUT_TOKENS + 84)
    assert _row_usage_source(row) == "provider"
