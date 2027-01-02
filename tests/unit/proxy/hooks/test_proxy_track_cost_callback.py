import asyncio
import json
import logging
import traceback
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from fastapi import HTTPException
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import REDACTED_BY_LITELLM
from litellm.exceptions import RateLimitErrorCategory
from litellm.litellm_core_utils.internal_call_metadata import MODEL_ACCESS_GROUP_METADATA_KEY
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy._types import ProxyErrorTypes, ProxyException, SpendLogsPayload, UserAPIKeyAuth
from litellm.proxy.collector import SpendEventConsumer
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.db.model_usage_rollup import build_model_usage_transaction
from litellm.proxy.db.spend_log_tool_index import response_tool_call_names
from litellm.proxy.hooks.proxy_track_cost_callback import (
    _get_budget_reservation_from_metadata,
    ProxyDBLogger,
    _should_track_cost_callback,
    _update_database_and_spend_counters,
    run_spend_event,
)
from litellm.proxy.route_llm_request import ProxyModelNotFoundError
from litellm.proxy.utils import ProxyUpdateSpend, _failure_fields_to_lift
from litellm.proxy.spend_tracking.spend_event import SpendEventDecodeError, build_spend_event, decode_spend_event
from litellm.proxy.spend_tracking.spend_event_producer import SpendEventProducer, UnixAddress
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.router import Deployment, LiteLLM_Params, RouterRateLimitError
from litellm.types.utils import CallTypes, LiteLLMBatch, ModelResponse, PromptTokensDetailsWrapper, Usage


@pytest.mark.asyncio
async def test_async_post_call_failure_hook():
    # Setup
    logger = ProxyDBLogger()

    # Mock user_api_key_dict
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        key_alias="test_alias",
        user_email="test@example.com",
        user_id="test_user_id",
        team_id="test_team_id",
        org_id="test_org_id",
        team_alias="test_team_alias",
        end_user_id="test_end_user_id",
    )

    # Mock request data
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"original_key": "original_value"},
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    # Mock exception
    original_exception = Exception("Test exception")

    # Mock update_database function
    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        # Call the method
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=original_exception,
            user_api_key_dict=user_api_key_dict,
        )

        # Assertions
        mock_update_database.assert_called_once()

        # Check the arguments passed to update_database
        call_args = mock_update_database.call_args[1]
        assert call_args["token"] == "test_api_key"
        assert call_args["response_cost"] == 0.0
        assert call_args["user_id"] == "test_user_id"
        assert call_args["end_user_id"] == "test_end_user_id"
        assert call_args["team_id"] == "test_team_id"
        assert call_args["org_id"] == "test_org_id"
        assert call_args["completion_response"] == original_exception

        # Check that metadata was properly updated
        assert "litellm_params" in call_args["kwargs"]
        assert call_args["kwargs"]["litellm_params"]["proxy_server_request"] == {"request_id": "test_request_id"}
        metadata = call_args["kwargs"]["litellm_params"]["metadata"]
        assert metadata["user_api_key"] == "test_api_key"
        assert metadata["status"] == "failure"
        assert "error_information" in metadata
        assert metadata["original_key"] == "original_value"


@pytest.mark.asyncio
async def test_each_earlier_billed_attempt_gets_its_own_spend_row():
    """A timed-out request that the router retried writes one row per billed attempt: the final
    attempt under the request id, every earlier Timeout attempt under ``<id>-attempt-<n>`` with its
    own cost, attempt number and deployment."""
    from litellm.proxy.utils import BilledFailedAttempt

    logger = ProxyDBLogger()
    user_api_key_dict = UserAPIKeyAuth(api_key="test_api_key", user_id="u1", team_id="t1")
    usage = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)
    request_data = {
        "model": "gpt-4.1",
        "litellm_call_id": "call-1",
        "standard_logging_object": {"id": "call-1", "model_id": "dep-final"},
        "metadata": {
            "attempted_retries": 2,
            "model_info": {"id": "dep-final", "input_cost_per_token": 0.5},
            "previous_models": ({"exception_type": "Timeout"}, {"exception_type": "Timeout"}),
        },
        "combined_usage_object": usage,
        "response_cost": 0.5,
        "billed_failed_attempts": (
            BilledFailedAttempt(attempted_retries=0, deployment_id="dep-a", usage=usage, response_cost=0.25),
            BilledFailedAttempt(attempted_retries=0, deployment_id="dep-final", usage=usage, response_cost=0.5),
        ),
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=litellm.Timeout("Request timed out.", model="gpt-4.1", llm_provider="openai"),
            user_api_key_dict=user_api_key_dict,
        )

    rows = [call.kwargs for call in mock_update_database.call_args_list]
    assert [row["response_cost"] for row in rows] == [0.5, 0.25, 0.5]
    final_row, attempt_0, attempt_1 = (row["kwargs"] for row in rows)
    assert final_row["litellm_call_id"] == "call-1"
    assert final_row["litellm_params"]["metadata"]["attempted_retries"] == 2
    assert attempt_0["litellm_call_id"] == "call-1-attempt-0"
    assert attempt_0["standard_logging_object"]["id"] == "call-1-attempt-0"
    assert attempt_0["litellm_params"]["metadata"]["attempted_retries"] == 0
    assert attempt_0["litellm_params"]["metadata"]["model_info"]["id"] == "dep-a"
    assert "previous_models" not in attempt_0["litellm_params"]["metadata"]
    assert "billed_failed_attempts" not in attempt_0
    assert attempt_0["combined_usage_object"] is usage
    assert attempt_1["litellm_call_id"] == "call-1-attempt-1"
    assert attempt_1["litellm_params"]["metadata"]["attempted_retries"] == 0
    assert attempt_1["litellm_params"]["metadata"]["model_info"]["id"] == "dep-final"
    assert final_row["litellm_params"]["metadata"]["model_info"]["id"] == "dep-final"
    for row in rows:
        assert row["token"] == "test_api_key"
        assert row["user_id"] == "u1"
        assert row["team_id"] == "t1"


def _billing_deployment(model_name: str, model_id: str, model: str, api_base: str | None) -> Deployment:
    return Deployment(
        model_name=model_name,
        litellm_params=LiteLLM_Params(model=model, api_base=api_base),
        model_info={"id": model_id},
    )


_TIMED_OUT_AT: Final = datetime(2026, 10, 20, 21, 24, 48, tzinfo=timezone.utc)


def _fallback_deployments() -> dict[str, Deployment]:
    return {
        "dep-anthropic": _billing_deployment("essay", "dep-anthropic", "anthropic/claude-sonnet-4-6", None),
        "dep-openai": _billing_deployment("essay-fallback", "dep-openai", "openai/gpt-4.1", "https://api.openai.com/v1"),
    }


async def _spend_log_payloads_of_a_retried_timeout_across_a_fallback(
    logger: ProxyDBLogger | None = None,
) -> list[SpendLogsPayload]:
    """The spend-log payloads a timed-out request writes when attempt 0 and 1 ran on the anthropic
    deployment of group ``essay`` and the request then fell back to the openai deployment of group
    ``essay-fallback``: the final row first, then one row per earlier billed attempt. Without a
    ``logger`` the deployments reach the logger as an injected lookup."""
    from litellm.proxy.utils import BilledFailedAttempt

    deployments = _fallback_deployments()
    usage = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)
    request_data = {
        "model": "anthropic/claude-sonnet-4-6",
        "custom_llm_provider": "anthropic",
        "litellm_call_id": "call-1",
        "litellm_params": {"api_base": "https://api.anthropic.com/v1/messages"},
        "standard_logging_object": {
            "id": "call-1",
            "model": "anthropic/claude-sonnet-4-6",
            "custom_llm_provider": "anthropic",
            "api_base": "https://api.anthropic.com/v1/messages",
            "model_id": "dep-anthropic",
            "model_group": "essay",
            "metadata": {},
            "hidden_params": {},
            "model_map_information": {},
        },
        "metadata": {"attempted_retries": 1, "model_group": "essay", "model_info": {"id": "dep-anthropic"}},
        "combined_usage_object": usage,
        "response_cost": 7.2e-05,
        "billed_failed_attempts": (
            BilledFailedAttempt(attempted_retries=1, deployment_id="dep-anthropic", usage=usage, response_cost=7.2e-05),
            BilledFailedAttempt(attempted_retries=0, deployment_id="dep-openai", usage=usage, response_cost=4.8e-05),
        ),
    }
    exception = litellm.Timeout("Request timed out.", model="gpt-4.1", llm_provider="openai")
    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await (logger or ProxyDBLogger(deployment_lookup=deployments.get)).async_post_call_failure_hook(
            request_data=request_data,
            original_exception=exception,
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key", user_id="u1"),
        )
    return [
        get_logging_payload(
            kwargs=call.kwargs["kwargs"],
            response_obj=exception,
            start_time=_TIMED_OUT_AT,
            end_time=_TIMED_OUT_AT + timedelta(seconds=11),
        )
        for call in mock_update_database.call_args_list
    ]


@pytest.mark.asyncio
async def test_attempt_rows_are_attributed_to_the_deployment_that_billed_them():
    """Regression since #47416: an earlier attempt that ran on another deployment was written with the
    final row's model, provider and api_base. Each attempt row names the deployment it ran on."""
    final_row, attempt_0, attempt_1 = await _spend_log_payloads_of_a_retried_timeout_across_a_fallback()

    assert (final_row["model"], final_row["custom_llm_provider"], final_row["model_id"]) == (
        "anthropic/claude-sonnet-4-6",
        "anthropic",
        "dep-anthropic",
    )
    assert final_row["api_base"] == "https://api.anthropic.com/v1/messages"
    assert (attempt_0["model"], attempt_0["custom_llm_provider"], attempt_0["model_id"], attempt_0["model_group"]) == (
        "anthropic/claude-sonnet-4-6",
        "anthropic",
        "dep-anthropic",
        "essay",
    )
    assert (attempt_1["model"], attempt_1["custom_llm_provider"], attempt_1["model_id"], attempt_1["model_group"]) == (
        "openai/gpt-4.1",
        "openai",
        "dep-openai",
        "essay-fallback",
    )
    assert attempt_1["api_base"] == "https://api.openai.com/v1"
    assert attempt_1["request_id"] == "call-1-attempt-1"
    assert attempt_1["spend"] == 4.8e-05


@pytest.mark.asyncio
async def test_attempt_rows_add_spend_but_not_requests_to_daily_spend():
    """Regression since #47416: one caller request with N billed earlier attempts counted N+1 requests in
    the daily spend tables. The attempt rows keep their spend, tokens and model usage and count zero requests."""
    payloads = await _spend_log_payloads_of_a_retried_timeout_across_a_fallback()
    prisma = MagicMock()
    prisma.get_request_status = MagicMock(return_value="failure")

    daily = [
        await DBSpendUpdateWriter()._common_add_spend_log_transaction_to_daily_transaction(
            payload=payload, prisma_client=prisma, type="user"
        )
        for payload in payloads
    ]

    assert all(row is not None for row in daily)
    assert [row["api_requests"] for row in daily if row is not None] == [1, 0, 0]
    assert [row["failed_requests"] for row in daily if row is not None] == [1, 0, 0]
    assert [row["spend"] for row in daily if row is not None] == [7.2e-05, 7.2e-05, 4.8e-05]
    assert [row["prompt_tokens"] for row in daily if row is not None] == [24, 24, 24]
    model_usage = [build_model_usage_transaction(payload) for payload in payloads]
    assert all(usage is not None for usage in model_usage), "attempt spend must still reach daily model usage"
    assert [usage.spend for usage in model_usage if usage is not None] == [7.2e-05, 7.2e-05, 4.8e-05]


@pytest.mark.asyncio
async def test_attempt_rows_take_their_deployment_from_the_proxy_router():
    """The logger the proxy registers asks the proxy's own router for the deployment an earlier
    attempt ran on: the anthropic attempt of a request that fell back to openai keeps its own model,
    provider, api_base and model group, and its row is marked so the daily tables count no request."""
    router = litellm.Router(
        model_list=[deployment.model_dump(exclude_none=True) for deployment in _fallback_deployments().values()]
    )
    with patch("litellm.proxy.proxy_server.llm_router", router):
        final_row, attempt_0, attempt_1 = await _spend_log_payloads_of_a_retried_timeout_across_a_fallback(
            ProxyDBLogger()
        )

    assert (final_row["model"], final_row["custom_llm_provider"], final_row["model_id"]) == (
        "anthropic/claude-sonnet-4-6",
        "anthropic",
        "dep-anthropic",
    )
    assert (attempt_1["model"], attempt_1["custom_llm_provider"], attempt_1["model_id"], attempt_1["model_group"]) == (
        "openai/gpt-4.1",
        "openai",
        "dep-openai",
        "essay-fallback",
    )
    assert attempt_1["api_base"] == "https://api.openai.com/v1"
    assert [json.loads(row["metadata"]).get("billed_retry_attempt") for row in (final_row, attempt_0, attempt_1)] == [
        False,
        True,
        True,
    ]


_FINAL_ATTEMPT_METADATA: Final = {"attempted_retries": 1, "model_group": "essay", "model_info": {"id": "dep-anthropic"}}


def _metadata_maps(placement: str) -> dict[str, dict[str, object]]:
    """The final attempt's metadata maps as a route leaves them: chat completions keep the router's fields in
    ``metadata``, while /v1/messages and /v1/responses keep them in ``litellm_metadata`` and leave ``metadata`` to
    the caller's native metadata. ``get_logging_payload`` reads ``litellm_metadata`` first when it is there."""
    final_fields: Final = json.loads(json.dumps(_FINAL_ATTEMPT_METADATA))
    return {
        "metadata": {"metadata": final_fields},
        "both maps": {"metadata": final_fields, "litellm_metadata": json.loads(json.dumps(_FINAL_ATTEMPT_METADATA))},
        "litellm_metadata alone": {"metadata": {"user_id": "caller-native-metadata"}, "litellm_metadata": final_fields},
    }[placement]


def _final_standard_logging_object() -> dict[str, object]:
    return {
        "id": "call-1",
        "model": "anthropic/claude-sonnet-4-6",
        "custom_llm_provider": "anthropic",
        "api_base": "https://api.anthropic.com/v1/messages",
        "model_id": "dep-anthropic",
        "model_group": "essay",
        "metadata": {},
        "hidden_params": {},
        "model_map_information": {},
    }


async def _final_and_attempt_row_payloads(final_call: str, maps: dict[str, dict[str, object]]) -> list[SpendLogsPayload]:
    """The spend-log payloads of a request whose final call on the anthropic deployment failed or answered, with
    the final attempt's metadata in ``maps``: the final row, then the rows of its two billed earlier attempts (one
    on the anthropic deployment of ``essay``, one on the openai deployment of ``essay-fallback``). The final row of
    an answered request is built from the same kwargs after the attempt rows are written, as the success callback
    writes it."""
    from litellm.litellm_core_utils.litellm_logging import FAILED_ATTEMPTS_SPEND_KEY, FailedAttemptSpend
    from litellm.proxy.utils import BilledFailedAttempt

    logger: Final = ProxyDBLogger(deployment_lookup=_fallback_deployments().get)
    usage: Final = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)
    internal_map: Final = {"litellm_metadata": maps["litellm_metadata"]} if "litellm_metadata" in maps else {}
    final_row: Final = {
        "model": "anthropic/claude-sonnet-4-6",
        "custom_llm_provider": "anthropic",
        "litellm_call_id": "call-1",
        "standard_logging_object": _final_standard_logging_object(),
        "combined_usage_object": usage,
        "response_cost": 7.2e-05,
    }
    exception: Final = litellm.Timeout("Request timed out.", model="claude-sonnet-4-6", llm_provider="anthropic")
    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database", new_callable=AsyncMock
    ) as mock_update_database:
        if final_call == "failed":
            await logger.async_post_call_failure_hook(
                request_data={
                    **final_row,
                    "metadata": maps["metadata"],
                    "litellm_params": {"api_base": "https://api.anthropic.com/v1/messages", **internal_map},
                    "billed_failed_attempts": (
                        BilledFailedAttempt(1, "dep-anthropic", usage, 7.2e-05),
                        BilledFailedAttempt(0, "dep-openai", usage, 4.8e-05),
                    ),
                },
                original_exception=exception,
                user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key", user_id="u1"),
            )
        else:
            answered_kwargs: Final = {
                **final_row,
                "litellm_params": {
                    "api_base": "https://api.anthropic.com/v1/messages",
                    "metadata": maps["metadata"],
                    **internal_map,
                },
                FAILED_ATTEMPTS_SPEND_KEY: (
                    FailedAttemptSpend(usage, 7.2e-05, "dep-anthropic", exception),
                    FailedAttemptSpend(usage, 4.8e-05, "dep-openai", exception),
                ),
            }
            await logger._write_carried_attempt_rows(answered_kwargs, _TIMED_OUT_AT)
    written: Final = [
        get_logging_payload(
            kwargs=call.kwargs["kwargs"],
            response_obj=exception,
            start_time=_TIMED_OUT_AT,
            end_time=_TIMED_OUT_AT + timedelta(seconds=11),
        )
        for call in mock_update_database.call_args_list
    ]
    if final_call == "failed":
        return written
    answered: Final = get_logging_payload(
        kwargs=answered_kwargs,
        response_obj=ModelResponse(id="call-1"),
        start_time=_TIMED_OUT_AT,
        end_time=_TIMED_OUT_AT + timedelta(seconds=11),
    )
    return [answered, *written]


@pytest.mark.asyncio
@pytest.mark.parametrize("final_call", ["failed", "answered"])
@pytest.mark.parametrize("placement", ["metadata", "both maps", "litellm_metadata alone"])
async def test_attempt_rows_name_their_own_deployment_whichever_metadata_map_the_row_is_read_from(
    final_call: str, placement: str
):
    rows: Final = await _final_and_attempt_row_payloads(final_call, _metadata_maps(placement))

    assert [
        (row["request_id"], row["model_id"], row["model_group"], json.loads(row["metadata"])["billed_retry_attempt"])
        for row in rows
    ] == [
        ("call-1", "dep-anthropic", "essay", False),
        ("call-1-attempt-0", "dep-anthropic", "essay", True),
        ("call-1-attempt-1", "dep-openai", "essay-fallback", True),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("final_call", "final_failed_requests"), [("failed", 1), ("answered", 0)])
@pytest.mark.parametrize("placement", ["metadata", "both maps", "litellm_metadata alone"])
async def test_attempt_rows_count_no_request_in_daily_spend_whichever_metadata_map_the_row_is_read_from(
    final_call: str, final_failed_requests: int, placement: str
):
    rows: Final = await _final_and_attempt_row_payloads(final_call, _metadata_maps(placement))
    answered_request: Final = "call-1" if final_call == "answered" else None
    prisma: Final = MagicMock()
    prisma.get_request_status = MagicMock(
        side_effect=lambda payload: "success" if payload["request_id"] == answered_request else "failure"
    )

    daily: Final = [
        await DBSpendUpdateWriter()._common_add_spend_log_transaction_to_daily_transaction(
            payload=row, prisma_client=prisma, type="user"
        )
        for row in rows
    ]

    assert [None if row is None else (row["api_requests"], row["failed_requests"], row["spend"]) for row in daily] == [
        (1, final_failed_requests, 7.2e-05),
        (0, 0, 7.2e-05),
        (0, 0, 4.8e-05),
    ]


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_carries_guardrail_info_from_litellm_metadata():
    """
    LIT-5650 regression: on a pre_call guardrail block the unified guardrail
    layer seeds request_data["litellm_metadata"], so the guardrail hook writes
    standard_logging_guardrail_information there, while the failure spend log
    is serialized from request_data["metadata"]. Blocked invocations still
    consume provider usage units, so the info must be carried over or the
    failure row logs guardrail_information: null.
    """
    logger = ProxyDBLogger()
    guardrail_info = [
        {
            "guardrail_name": "bedrock-guard",
            "guardrail_status": "guardrail_intervened",
            "guardrail_usage": {"topicPolicyUnits": 1, "contentPolicyUnits": 1},
        }
    ]
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"original_key": "original_value"},
        "litellm_metadata": {"standard_logging_guardrail_information": guardrail_info},
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("Violated guardrail policy"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

        metadata = mock_update_database.call_args[1]["kwargs"]["litellm_params"]["metadata"]
        assert metadata["standard_logging_guardrail_information"] == guardrail_info
        assert metadata["original_key"] == "original_value"


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_does_not_clobber_guardrail_info_in_metadata():
    logger = ProxyDBLogger()
    metadata_bucket_info = [{"guardrail_name": "from-metadata-bucket"}]
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"standard_logging_guardrail_information": metadata_bucket_info},
        "litellm_metadata": {"standard_logging_guardrail_information": [{"guardrail_name": "from-litellm-bucket"}]},
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("Test exception"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

        metadata = mock_update_database.call_args[1]["kwargs"]["litellm_params"]["metadata"]
        assert metadata["standard_logging_guardrail_information"] == metadata_bucket_info


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "used_client_oauth_token, custom_llm_provider, expected",
    [(True, "anthropic", True), (True, "bedrock", False), (False, "anthropic", False)],
)
async def test_async_post_call_failure_hook_carries_used_client_oauth_token_from_litellm_metadata(
    used_client_oauth_token: bool, custom_llm_provider: str, expected: bool
):
    """
    /v1/messages and /v1/responses stamp the proxy's own fields into request_data["litellm_metadata"]
    and leave request_data["metadata"] to the caller's native metadata, so a failed request on those
    routes wrote a spend row whose used_client_oauth_token was null instead of the stamped value
    """
    logger = ProxyDBLogger()
    request_data = {
        "model": "claude-sonnet-5",
        "custom_llm_provider": custom_llm_provider,
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"user_id": "anthropic-native-metadata"},
        "litellm_metadata": {"used_client_oauth_token": used_client_oauth_token},
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("rate limited"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

    call_kwargs = mock_update_database.call_args[1]["kwargs"]
    assert call_kwargs["litellm_params"]["metadata"]["user_id"] == "anthropic-native-metadata"
    payload = get_logging_payload(
        kwargs=call_kwargs, response_obj={}, start_time=datetime.now(), end_time=datetime.now()
    )
    assert json.loads(payload["metadata"])["used_client_oauth_token"] is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_entries", ["fresh", "last_good"])
async def test_async_post_call_failure_hook_writes_the_auth_entries_mark_into_the_spend_row(auth_entries: str):
    logger = ProxyDBLogger()
    user_api_key_dict = UserAPIKeyAuth(token="hashed-token")
    user_api_key_dict.auth_entries = auth_entries
    request_data = {
        "model": "claude-sonnet-5",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("rate limited"),
            user_api_key_dict=user_api_key_dict,
        )

    payload = get_logging_payload(
        kwargs=mock_update_database.call_args[1]["kwargs"],
        response_obj={},
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert json.loads(payload["metadata"])["user_api_key_auth_entries"] == auth_entries


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata_buckets, expected",
    [
        ({"metadata": {"used_client_oauth_token": True}, "litellm_metadata": {"used_client_oauth_token": False}}, False),
        ({"metadata": {"used_client_oauth_token": True}, "litellm_metadata": {"user_id": "caller"}}, None),
        ({"metadata": {"used_client_oauth_token": "yes"}}, None),
    ],
)
async def test_async_post_call_failure_hook_never_lets_caller_metadata_set_used_client_oauth_token(
    metadata_buckets: dict, expected: bool | None
):
    """
    On /v1/messages and /v1/responses the request's own metadata field belongs to the caller, so a
    used_client_oauth_token they put there must never outrank the proxy's stamp or stand in for a missing one
    """
    logger = ProxyDBLogger()
    request_data = {
        "model": "claude-sonnet-5",
        "custom_llm_provider": "anthropic",
        "messages": [{"role": "user", "content": "Hello"}],
        "proxy_server_request": {"request_id": "test_request_id"},
        **metadata_buckets,
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("rate limited"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

    payload = get_logging_payload(
        kwargs=mock_update_database.call_args[1]["kwargs"],
        response_obj={},
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert json.loads(payload["metadata"])["used_client_oauth_token"] is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_route, metadata_buckets, expected",
    [
        (
            "/v1/chat/completions",
            {"metadata": {"used_client_oauth_token": True}, "litellm_metadata": {"user_api_key_hash": "guardrail"}},
            True,
        ),
        (
            "/v1/messages",
            {"metadata": {"used_client_oauth_token": True}, "litellm_metadata": {"user_api_key_hash": "proxy"}},
            None,
        ),
    ],
)
async def test_async_post_call_failure_hook_reads_used_client_oauth_token_from_the_routes_stamped_bucket(
    request_route: str, metadata_buckets: dict, expected: bool | None
):
    logger = ProxyDBLogger()
    request_data = {
        "model": "claude-sonnet-5",
        "custom_llm_provider": "anthropic",
        "messages": [{"role": "user", "content": "Hello"}],
        "proxy_server_request": {"request_id": "test_request_id"},
        **metadata_buckets,
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("rate limited"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key", request_route=request_route),
        )

    payload = get_logging_payload(
        kwargs=mock_update_database.call_args[1]["kwargs"],
        response_obj={},
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert json.loads(payload["metadata"])["used_client_oauth_token"] is expected


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_bills_guardrail_cost_on_blocked_request():
    """LIT-5651: a request blocked by a guardrail never reaches the LLM, but the
    guardrail invocation itself is billed by the provider. The failure row must
    charge that cost against the key instead of recording zero spend."""
    logger = ProxyDBLogger()
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {
            "standard_logging_guardrail_information": [
                {
                    "guardrail_name": "bedrock-guard",
                    "guardrail_status": "guardrail_intervened",
                    "guardrail_usage": {"topicPolicyUnits": 1, "contentPolicyUnits": 1},
                    "guardrail_cost": 0.0003,
                }
            ]
        },
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("Violated guardrail policy"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

        assert mock_update_database.call_args[1]["response_cost"] == pytest.approx(0.0003)


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_adds_guardrail_cost_to_recovered_stream_cost():
    logger = ProxyDBLogger()
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {
            "standard_logging_guardrail_information": [
                {"guardrail_name": "bedrock-guard", "guardrail_status": "success", "guardrail_cost": 0.0003}
            ]
        },
        "proxy_server_request": {"request_id": "test_request_id"},
        "combined_usage_object": Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        "response_cost": 0.001,
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("stream broke mid-flight"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

        assert mock_update_database.call_args[1]["response_cost"] == pytest.approx(0.0013)


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_non_llm_route():
    # Setup
    logger = ProxyDBLogger()

    # Mock user_api_key_dict with a non-LLM route
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        key_alias="test_alias",
        user_email="test@example.com",
        user_id="test_user_id",
        team_id="test_team_id",
        org_id="test_org_id",
        team_alias="test_team_alias",
        end_user_id="test_end_user_id",
        request_route="/custom/route",  # Non-LLM route
    )

    # Mock request data
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"original_key": "original_value"},
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    # Mock exception
    original_exception = Exception("Test exception")

    # Mock update_database function
    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        # Call the method
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=original_exception,
            user_api_key_dict=user_api_key_dict,
        )

        # Assert that update_database was NOT called for non-LLM routes
        mock_update_database.assert_not_called()


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_releases_budget_reservation_before_route_skip():
    logger = ProxyDBLogger()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        request_route="/custom/route",
        budget_reservation=budget_reservation,
    )

    with (
        patch(
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
            new_callable=AsyncMock,
        ) as mock_release_budget_reservation,
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
    ):
        await logger.async_post_call_failure_hook(
            request_data={},
            original_exception=Exception("Test exception"),
            user_api_key_dict=user_api_key_dict,
        )

        assert mock_release_budget_reservation.await_count == 1
        assert (
            mock_release_budget_reservation.await_args.kwargs["budget_reservation"]
            is user_api_key_dict.budget_reservation
        )
        mock_update_database.assert_not_called()


@pytest.mark.asyncio
async def test_should_continue_failure_tracking_when_budget_release_fails():
    logger = ProxyDBLogger()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        team_id="test_team_id",
        request_route="/chat/completions",
        budget_reservation=budget_reservation,
    )

    with (
        patch(
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
            new_callable=AsyncMock,
            side_effect=RuntimeError("redis unavailable"),
        ) as mock_release_budget_reservation,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback._invalidate_budget_reservation_counters",
            new_callable=AsyncMock,
        ) as mock_invalidate_budget_reservation_counters,
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.verbose_proxy_logger.exception",
        ) as mock_log_exception,
    ):
        await logger.async_post_call_failure_hook(
            request_data={
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "Hello"}],
            },
            original_exception=Exception("provider failed"),
            user_api_key_dict=user_api_key_dict,
        )

        assert mock_release_budget_reservation.await_count == 1
        assert (
            mock_release_budget_reservation.await_args.kwargs["budget_reservation"]
            is user_api_key_dict.budget_reservation
        )
        assert mock_invalidate_budget_reservation_counters.await_count == 1
        assert (
            mock_invalidate_budget_reservation_counters.await_args.kwargs["budget_reservation"]
            is user_api_key_dict.budget_reservation
        )
        assert user_api_key_dict.budget_reservation["finalized"] is True
        mock_log_exception.assert_called_once()
        mock_update_database.assert_called_once()


@pytest.mark.asyncio
async def test_track_cost_callback_releases_budget_reservation_when_spend_tracking_skips():
    logger = ProxyDBLogger()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}
    user_api_key_auth = UserAPIKeyAuth(budget_reservation=budget_reservation)

    kwargs = {
        "model": "gpt-4",
        "litellm_params": {
            "metadata": {
                "user_api_key_auth": user_api_key_auth,
            },
        },
        "standard_logging_object": {
            "response_cost": 0.1,
            "request_tags": None,
        },
        "stream": False,
    }

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
        new_callable=AsyncMock,
    ) as mock_release_budget_reservation:
        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        mock_release_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )


@pytest.mark.asyncio
async def test_track_cost_callback_releases_budget_reservation_when_response_cost_missing():
    logger = ProxyDBLogger()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}
    user_api_key_auth = UserAPIKeyAuth(budget_reservation=budget_reservation)

    kwargs = {
        "model": "gpt-4",
        "call_type": "acompletion",
        "litellm_params": {
            "metadata": {
                "user_api_key_auth": user_api_key_auth,
            },
        },
        "standard_logging_object": {
            "response_cost": None,
            "response_cost_failure_debug_info": "missing custom price",
            "request_tags": None,
        },
        "stream": False,
    }

    with (
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj",
        ) as mock_proxy_logging,
        patch(
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
            new_callable=AsyncMock,
        ) as mock_release_budget_reservation,
    ):
        mock_proxy_logging.failed_tracking_alert = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        mock_release_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )


def test_get_budget_reservation_from_metadata_handles_dict_auth_object():
    budget_reservation = {
        "reserved_cost": 0.5,
        "entries": [{"counter_key": "spend:key:test_api_key"}],
    }

    assert _get_budget_reservation_from_metadata(metadata={"user_api_key_auth": dict(UserAPIKeyAuth())}) is None
    assert (
        _get_budget_reservation_from_metadata(
            metadata={"user_api_key_auth": UserAPIKeyAuth(budget_reservation=budget_reservation)}
        )
        == budget_reservation
    )
    assert (
        _get_budget_reservation_from_metadata(
            metadata={"user_api_key_auth": dict(UserAPIKeyAuth(budget_reservation=budget_reservation))}
        )
        == budget_reservation
    )
    assert (
        _get_budget_reservation_from_metadata(metadata={"user_api_key_budget_reservation": budget_reservation})
        is budget_reservation
    )


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_releases_reservation_when_db_update_fails():
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock(side_effect=Exception("db unavailable"))
    increment_spend_counters = AsyncMock()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
        new_callable=AsyncMock,
    ) as mock_release_budget_reservation:
        with pytest.raises(Exception, match="db unavailable"):
            await _update_database_and_spend_counters(
                proxy_logging_obj=proxy_logging_obj,
                increment_spend_counters=increment_spend_counters,
                user_api_key="test_api_key",
                user_id="test_user_id",
                end_user_id=None,
                team_id="test_team_id",
                org_id="test_org_id",
                kwargs={},
                completion_response=None,
                start_time=datetime.now(),
                end_time=datetime.now(),
                response_cost=0.2,
                budget_reservation=budget_reservation,
            )

        mock_release_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )

    increment_spend_counters.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_preserves_db_exception_when_release_fails():
    proxy_logging_obj = MagicMock()
    db_exception = RuntimeError("db unavailable")
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock(side_effect=db_exception)
    increment_spend_counters = AsyncMock()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}

    with (
        patch(
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
            new_callable=AsyncMock,
            side_effect=RuntimeError("release unavailable"),
        ) as mock_release_budget_reservation,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.verbose_proxy_logger.exception",
        ) as mock_log_exception,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback._invalidate_budget_reservation_counters",
            new_callable=AsyncMock,
            side_effect=RuntimeError("invalidate unavailable"),
        ) as mock_invalidate_budget_reservation_counters,
    ):
        with pytest.raises(RuntimeError) as exc_info:
            await _update_database_and_spend_counters(
                proxy_logging_obj=proxy_logging_obj,
                increment_spend_counters=increment_spend_counters,
                user_api_key="test_api_key",
                user_id="test_user_id",
                end_user_id=None,
                team_id="test_team_id",
                org_id="test_org_id",
                kwargs={},
                completion_response=None,
                start_time=datetime.now(),
                end_time=datetime.now(),
                response_cost=0.2,
                budget_reservation=budget_reservation,
            )

        assert exc_info.value is db_exception
        mock_release_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )
        mock_invalidate_budget_reservation_counters.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )
        assert mock_log_exception.call_count == 2
        mock_log_exception.assert_any_call("Failed to release budget reservation after database update failed")
        mock_log_exception.assert_any_call("Failed to invalidate budget reservation counters after release failed")

    increment_spend_counters.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_updates_counters_after_db_update():
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock()
    increment_spend_counters = AsyncMock()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}
    start_time = datetime.now()

    await _update_database_and_spend_counters(
        proxy_logging_obj=proxy_logging_obj,
        increment_spend_counters=increment_spend_counters,
        user_api_key="test_api_key",
        user_id="test_user_id",
        end_user_id="test_end_user_id",
        team_id="test_team_id",
        org_id="test_org_id",
        kwargs={},
        completion_response=None,
        start_time=start_time,
        end_time=datetime.now(),
        response_cost=0.2,
        budget_reservation=budget_reservation,
        request_tags=["tag-a"],
        model_access_groups=("premium",),
    )

    proxy_logging_obj.db_spend_update_writer.update_database.assert_awaited_once()
    increment_spend_counters.assert_awaited_once_with(
        token="test_api_key",
        team_id="test_team_id",
        user_id="test_user_id",
        response_cost=0.2,
        org_id="test_org_id",
        budget_reservation=budget_reservation,
        end_user_id="test_end_user_id",
        tags=["tag-a"],
        request_started_at=start_time,
        model_access_groups=("premium",),
        project_id=None,
    )


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_invalidates_reservation_when_counter_update_fails():
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock()
    increment_spend_counters = AsyncMock(side_effect=Exception("counter unavailable"))
    budget_reservation = {
        "reserved_cost": 0.5,
        "entries": [{"counter_key": "spend:key:test_api_key"}],
    }

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.invalidate_budget_reservation_counters",
        new_callable=AsyncMock,
    ) as mock_invalidate_budget_reservation_counters:
        with pytest.raises(Exception, match="counter unavailable"):
            await _update_database_and_spend_counters(
                proxy_logging_obj=proxy_logging_obj,
                increment_spend_counters=increment_spend_counters,
                user_api_key="test_api_key",
                user_id="test_user_id",
                end_user_id=None,
                team_id="test_team_id",
                org_id="test_org_id",
                kwargs={},
                completion_response=None,
                start_time=datetime.now(),
                end_time=datetime.now(),
                response_cost=0.2,
                budget_reservation=budget_reservation,
            )

        mock_invalidate_budget_reservation_counters.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )
        assert budget_reservation["finalized"] is True

    proxy_logging_obj.db_spend_update_writer.update_database.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_preserves_counter_exception_when_invalidation_fails():
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock()
    counter_exception = RuntimeError("counter unavailable")
    increment_spend_counters = AsyncMock(side_effect=counter_exception)
    budget_reservation = {
        "reserved_cost": 0.5,
        "entries": [{"counter_key": "spend:key:test_api_key"}],
    }

    with (
        patch(
            "litellm.proxy.spend_tracking.budget_reservation.invalidate_budget_reservation_counters",
            new_callable=AsyncMock,
            side_effect=RuntimeError("invalidate unavailable"),
        ) as mock_invalidate_budget_reservation_counters,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.verbose_proxy_logger.exception",
        ) as mock_log_exception,
    ):
        with pytest.raises(RuntimeError) as exc_info:
            await _update_database_and_spend_counters(
                proxy_logging_obj=proxy_logging_obj,
                increment_spend_counters=increment_spend_counters,
                user_api_key="test_api_key",
                user_id="test_user_id",
                end_user_id=None,
                team_id="test_team_id",
                org_id="test_org_id",
                kwargs={},
                completion_response=None,
                start_time=datetime.now(),
                end_time=datetime.now(),
                response_cost=0.2,
                budget_reservation=budget_reservation,
            )

        assert exc_info.value is counter_exception
        mock_invalidate_budget_reservation_counters.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )
        mock_log_exception.assert_called_once_with(
            "Failed to invalidate budget reservation counters after spend counter update failed"
        )
        assert budget_reservation["finalized"] is True

    proxy_logging_obj.db_spend_update_writer.update_database.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_reconciles_reservation_before_db_update():
    call_order: list[str] = []
    proxy_logging_obj = MagicMock()

    async def _update_database(**kwargs):
        call_order.append("update_database")
        return True

    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock(side_effect=_update_database)
    increment_spend_counters = AsyncMock()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}

    async def _reconcile(**kwargs):
        call_order.append("reconcile")

    with patch(  # test-quality-ok: the helper imports reconcile_budget_reservation in its body, no injection seam
        "litellm.proxy.spend_tracking.budget_reservation.reconcile_budget_reservation",
        new_callable=AsyncMock,
        side_effect=_reconcile,
    ) as mock_reconcile_budget_reservation:
        charged = await _update_database_and_spend_counters(
            proxy_logging_obj=proxy_logging_obj,
            increment_spend_counters=increment_spend_counters,
            user_api_key="test_api_key",
            user_id="test_user_id",
            end_user_id=None,
            team_id="test_team_id",
            org_id="test_org_id",
            kwargs={},
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
            response_cost=0.2,
            budget_reservation=budget_reservation,
        )

    assert charged is True
    assert call_order == ["reconcile", "update_database"]
    mock_reconcile_budget_reservation.assert_awaited_once_with(
        budget_reservation=budget_reservation,
        actual_cost=0.2,
        finalize=False,
        apply_consistent=False,
    )
    increment_spend_counters.assert_awaited_once()
    assert increment_spend_counters.await_args.kwargs["budget_reservation"] is budget_reservation


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_releases_reservation_when_db_update_fails_after_early_reconcile():
    proxy_logging_obj = MagicMock()
    db_exception = RuntimeError("db unavailable")
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock(side_effect=db_exception)
    increment_spend_counters = AsyncMock()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}

    with (
        patch(  # test-quality-ok: the helper imports reconcile_budget_reservation in its body, no injection seam
            "litellm.proxy.spend_tracking.budget_reservation.reconcile_budget_reservation",
            new_callable=AsyncMock,
        ) as mock_reconcile_budget_reservation,
        patch(  # test-quality-ok: _release_budget_reservation imports the release in its body, no injection seam
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
            new_callable=AsyncMock,
        ) as mock_release_budget_reservation,
    ):
        with pytest.raises(RuntimeError) as exc_info:
            await _update_database_and_spend_counters(
                proxy_logging_obj=proxy_logging_obj,
                increment_spend_counters=increment_spend_counters,
                user_api_key="test_api_key",
                user_id="test_user_id",
                end_user_id=None,
                team_id="test_team_id",
                org_id="test_org_id",
                kwargs={},
                completion_response=None,
                start_time=datetime.now(),
                end_time=datetime.now(),
                response_cost=0.2,
                budget_reservation=budget_reservation,
            )

        assert exc_info.value is db_exception
        mock_reconcile_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
            actual_cost=0.2,
            finalize=False,
            apply_consistent=False,
        )
        mock_release_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )

    increment_spend_counters.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_invalidates_reservation_when_early_reconcile_fails():
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock(return_value=True)
    increment_spend_counters = AsyncMock()
    budget_reservation = {
        "reserved_cost": 0.5,
        "entries": [{"counter_key": "spend:key:test_api_key"}],
    }

    with (
        patch(  # test-quality-ok: the helper imports reconcile_budget_reservation in its body, no injection seam
            "litellm.proxy.spend_tracking.budget_reservation.reconcile_budget_reservation",
            new_callable=AsyncMock,
            side_effect=RuntimeError("redis unavailable"),
        ) as mock_reconcile_budget_reservation,
        patch(  # test-quality-ok: _invalidate_budget_reservation_counters imports it in its body, no injection seam
            "litellm.proxy.spend_tracking.budget_reservation.invalidate_budget_reservation_counters",
            new_callable=AsyncMock,
        ) as mock_invalidate_budget_reservation_counters,
    ):
        charged = await _update_database_and_spend_counters(
            proxy_logging_obj=proxy_logging_obj,
            increment_spend_counters=increment_spend_counters,
            user_api_key="test_api_key",
            user_id="test_user_id",
            end_user_id=None,
            team_id="test_team_id",
            org_id="test_org_id",
            kwargs={},
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
            response_cost=0.2,
            budget_reservation=budget_reservation,
        )

    assert charged is True
    mock_reconcile_budget_reservation.assert_awaited_once()
    mock_invalidate_budget_reservation_counters.assert_awaited_once_with(
        budget_reservation=budget_reservation,
    )
    assert budget_reservation["finalized"] is True
    proxy_logging_obj.db_spend_update_writer.update_database.assert_awaited_once()
    increment_spend_counters.assert_awaited_once()


@pytest.mark.asyncio
async def test_track_cost_callback_skips_when_no_standard_logging_object():
    """
    Reproduces the bug where _PROXY_track_cost_callback raises
    'Cost tracking failed for model=None' when kwargs has no
    standard_logging_object (e.g. call_type=afile_delete).

    File operations have no model and no standard_logging_object.
    The callback should skip gracefully instead of raising.
    """
    logger = ProxyDBLogger()

    kwargs = {
        "call_type": "afile_delete",
        "model": None,
        "litellm_call_id": "test-call-id",
        "litellm_params": {},
        "stream": False,
    }

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        # update_database should NOT be called — nothing to track
        mock_proxy_logging.db_spend_update_writer.update_database.assert_not_called()

        # failed_tracking_alert should NOT be called — this is not an error
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


@pytest.mark.asyncio
async def test_track_cost_callback_defers_in_progress_background_interaction():  # test-quality-ok: writing no spend row and raising no alert is the whole observable contract of the deferral path
    """
    A background=true interaction create returns in_progress with no usage
    block, so its success event has a model but no standard_logging_object.
    The callback must skip quietly (billing happens later via the background
    poll task) instead of raising 'Cost tracking failed' and alerting.
    """
    from litellm.types.interactions import InteractionsAPIResponse

    logger = ProxyDBLogger()

    kwargs = {
        "call_type": "acreate_interaction",
        "model": "gemini/gemini-3-flash-preview",
        "litellm_call_id": "test-call-id",
        "litellm_params": {},
        "stream": False,
    }
    in_progress_response = InteractionsAPIResponse(
        id="interactions/bg-abc",
        model="gemini-3-flash-preview",
        status="in_progress",
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=in_progress_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        mock_proxy_logging.db_spend_update_writer.update_database.assert_not_called()
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


def _batch_retrieve_kwargs(call_type: str, reservation: dict | None = None) -> dict:
    metadata = {
        "user_api_key": "hashed_key",
        "user_api_key_user_id": "user-1",
        "user_api_key_team_id": "team-1",
        **({"user_api_key_budget_reservation": reservation} if reservation is not None else {}),
    }
    return {
        "call_type": call_type,
        "model": "gpt-5.6-luna",
        "litellm_call_id": "test-call-id",
        "litellm_params": {"metadata": metadata},
        "standard_logging_object": {"response_cost": 0.0, "request_tags": None},
        "stream": False,
    }


def _retrieved_batch(status: str, output_file_id: str | None):
    from litellm.types.utils import LiteLLMBatch

    return LiteLLMBatch(
        id="batch_abc",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-in",
        object="batch",
        status=status,
        output_file_id=output_file_id,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "status", "output_file_id", "row_claimed", "spend_written", "charged"),
    [
        ("aretrieve_batch", "in_progress", None, True, False, False),
        ("aretrieve_batch", "completed", None, True, False, False),
        ("aretrieve_batch", "completed", "file-out", False, True, False),
        ("aretrieve_batch", "completed", "file-out", True, True, True),
        ("aretrieve_batch", "failed", None, True, True, True),
        ("acreate_batch", "validating", None, True, True, True),
    ],
    ids=[
        "retrieve_before_final",
        "retrieve_completed_without_output_yet",
        "retrieve_after_another_retrieve_charged",
        "retrieve_first_final",
        "retrieve_failed_batch",
        "create_before_final",
    ],
)
async def test_track_cost_callback_charges_a_batch_once_and_only_when_final(  # test-quality-ok: whether the spend writer runs, whether the counters move, and whether the poll's reservation is handed back is the whole observable contract of the gate
    call_type, status, output_file_id, row_claimed, spend_written, charged
):
    """
    A poll before the batch is final used to pin its shared spend row at $0, and every
    completed retrieve after the first charged the key again (LIT-7048). Only retrieves
    are gated, since creating a batch is its own billable request, and a retrieve that
    charges nothing hands its budget reservation back instead.
    """
    logger = ProxyDBLogger()
    budget_reservation = None if charged else {"reserved_cost": 0.5, "entries": []}
    kwargs = _batch_retrieve_kwargs(call_type, reservation=budget_reservation)

    with (
        patch(  # test-quality-ok: increment_spend_counters is a proxy_server global the callback reads lazily, no seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ) as mock_increment_spend_counters,
        patch(  # test-quality-ok: update_cache is a proxy_server global the callback reads lazily, no seam
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ) as mock_update_cache,
        patch(  # test-quality-ok: callback imports proxy_logging_obj off proxy_server in its body, no seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
        patch(  # test-quality-ok: the release is imported inside the callback's helper, no seam
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation", new_callable=AsyncMock
        ) as mock_release_budget_reservation,
    ):
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock(return_value=row_claimed)
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=_retrieved_batch(status, output_file_id),
            start_time=datetime.now(),
            end_time=datetime.now(),
        )
        await asyncio.sleep(0)

        mock_proxy_logging.failed_tracking_alert.assert_not_called()
        assert mock_proxy_logging.db_spend_update_writer.update_database.await_count == (1 if spend_written else 0)
        assert mock_increment_spend_counters.await_count == (1 if charged else 0)
        assert mock_update_cache.await_count == (1 if charged else 0)
        if charged:
            mock_release_budget_reservation.assert_not_awaited()
        else:
            mock_release_budget_reservation.assert_awaited_once_with(budget_reservation=budget_reservation)


def _in_progress_interaction_kwargs(reservation: dict) -> dict:
    return {
        "call_type": "acreate_interaction",
        "model": "gemini/gemini-3-flash-preview",
        "litellm_call_id": "test-call-id",
        "litellm_params": {"metadata": {"user_api_key_budget_reservation": reservation}},
        "stream": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["in_progress", "queued"])
async def test_track_cost_callback_keeps_reservation_open_for_in_progress_background_interaction(status):
    """
    The pre-call budget reservation must stay open while a background
    interaction is in flight, so concurrent creates cannot stack past the
    budget; the poll task's completion event reconciles it to the actual cost.

    ``queued`` is in flight for the same reason ``in_progress`` is: it has not
    reached a terminal status, so releasing its reservation here would drop the
    estimate off the spend counters while the interaction is still going to run
    and still going to cost money.
    """
    from litellm.types.interactions import InteractionsAPIResponse

    logger = ProxyDBLogger()
    reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
    in_progress_response = InteractionsAPIResponse(
        id="interactions/bg-abc",
        model="gemini-3-flash-preview",
        status=status,
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=_in_progress_interaction_kwargs(reservation),
            completion_response=in_progress_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert reservation["finalized"] is False
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


@pytest.mark.asyncio
async def test_track_cost_callback_releases_reservation_for_in_progress_interaction_when_polling_disabled(
    monkeypatch,
):
    """
    With the poll task kill switch off nothing will ever reconcile the
    reservation, so the callback must release it or the spend counters stay
    pinned at the estimated cost forever.
    """
    import litellm.proxy.hooks.proxy_track_cost_callback as callback_module
    from litellm.types.interactions import InteractionsAPIResponse

    monkeypatch.setattr(callback_module, "BACKGROUND_INTERACTION_COST_POLLING_ENABLED", False)

    logger = ProxyDBLogger()
    reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
    in_progress_response = InteractionsAPIResponse(
        id="interactions/bg-abc",
        model="gemini-3-flash-preview",
        status="in_progress",
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=_in_progress_interaction_kwargs(reservation),
            completion_response=in_progress_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert reservation["finalized"] is True
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    ["failed", "cancelled", "incomplete", "budget_exceeded"],
)
async def test_track_cost_callback_releases_reservation_for_unpollable_interaction(status):
    """
    Only an in-progress create gets a poll task, so a create that comes back
    terminal with no usage has nobody left to reconcile its reservation. The
    callback must release it there and then, or the pre-call estimate stays
    added to the key, user, team and org spend counters and starts refusing
    traffic against budget that was never actually spent.

    None of these statuses produced output, so their missing usage is a normal
    outcome rather than a cost-tracking failure, and the callback must not fire
    ``failed_tracking_alert``: doing so would flood operators with false alerts
    and mask real cost-tracking failures.
    """
    from litellm.types.interactions import InteractionsAPIResponse

    logger = ProxyDBLogger()
    reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
    terminal_response = InteractionsAPIResponse(
        id="interactions/bg-abc",
        model="gemini-3-flash-preview",
        status=status,
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=_in_progress_interaction_kwargs(reservation),
            completion_response=terminal_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert reservation["finalized"] is True
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["completed", "requires_action"])
async def test_track_cost_callback_alerts_when_an_interaction_that_produced_output_has_no_usage(status):
    """
    ``completed`` and ``requires_action`` both mean the model produced output,
    so a usage block is always expected with them. One arriving without it
    means the charge for real work was lost, which is exactly what the
    cost-tracking alert is for: silencing it here would let an operator's
    interactions bill nothing with no signal that anything went wrong.

    The reservation still has to be released, since suppressing the alert was
    never what freed it.
    """
    from litellm.types.interactions import InteractionsAPIResponse

    logger = ProxyDBLogger()
    reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
    usageless_response = InteractionsAPIResponse(
        id="interactions/bg-abc",
        model="gemini-3-flash-preview",
        status=status,
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=_in_progress_interaction_kwargs(reservation),
            completion_response=usageless_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert reservation["finalized"] is True
        mock_proxy_logging.failed_tracking_alert.assert_called_once()


@pytest.mark.asyncio
async def test_track_cost_callback_releases_reservation_for_interaction_without_an_id():
    """
    The scheduler also refuses a response with no id, since it has nothing to
    poll for, so the callback must not defer to a poll task that will never
    exist, and it must not fire ``failed_tracking_alert`` for what is a
    legitimate no-usage response rather than a cost-tracking failure.
    """
    from litellm.types.interactions import InteractionsAPIResponse

    logger = ProxyDBLogger()
    reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
    idless_response = InteractionsAPIResponse(
        id="",
        model="gemini-3-flash-preview",
        status="in_progress",
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=_in_progress_interaction_kwargs(reservation),
            completion_response=idless_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert reservation["finalized"] is True
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


@pytest.mark.asyncio
async def test_callback_handles_every_status_the_interactions_api_can_return():
    """
    Whatever status a usage-less create comes back with, exactly one of two
    things has to happen to its budget reservation: the callback holds it open
    for a poll task that will settle it, or it releases it on the spot. A
    status that falls through both leaves the pre-call estimate pinned to the
    key, user, team and org spend counters forever, refusing traffic against
    budget nobody spent.

    Driven off the generated spec enum so a status Google adds later fails here
    instead of quietly leaking reservations in production.
    """
    from litellm.types.interactions import InteractionsAPIResponse
    from litellm.types.interactions.generated import Status1

    deferred = set()
    released = set()

    for status in sorted(member.value for member in Status1):
        logger = ProxyDBLogger()
        reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
        response = InteractionsAPIResponse(
            id="interactions/bg-abc",
            model="gemini-3-flash-preview",
            status=status,
        )

        with patch(
            "litellm.proxy.proxy_server.proxy_logging_obj",
        ) as mock_proxy_logging:
            mock_proxy_logging.failed_tracking_alert = AsyncMock()
            mock_proxy_logging.db_spend_update_writer = MagicMock()
            mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

            await logger._PROXY_track_cost_callback(
                kwargs=_in_progress_interaction_kwargs(reservation),
                completion_response=response,
                start_time=datetime.now(),
                end_time=datetime.now(),
            )

        (deferred if reservation["finalized"] is False else released).add(status)

    assert deferred == {"in_progress", "queued"}
    assert released == {
        "completed",
        "requires_action",
        "failed",
        "cancelled",
        "incomplete",
        "budget_exceeded",
    }


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_propagates_trace_id_from_logging_obj():
    """
    When an LLM call fails, the proxy calls post_call_failure_hook with
    request_data that doesn't contain standard_logging_object. But the
    litellm_logging_obj (set by function_setup) is in request_data and
    holds the standard_logging_object with the correct trace_id.

    The failure hook should propagate this so the DB spend log's session_id
    matches the Langfuse trace_id.
    """
    logger = ProxyDBLogger()

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        team_id="test_team_id",
    )

    # Simulate a litellm_logging_obj with model_call_details containing
    # the standard_logging_object (as set by _failure_handler_helper_fn)
    mock_logging_obj = MagicMock()
    mock_logging_obj.litellm_trace_id = "trace-id-from-logging-obj"
    mock_logging_obj.model_call_details = {
        "standard_logging_object": {
            "trace_id": "trace-id-from-logging-obj",
            "error_str": "InternalServerError",
        }
    }

    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "litellm_params": {},
        "litellm_logging_obj": mock_logging_obj,
        # Note: no "standard_logging_object" and no "litellm_trace_id"
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("Provider error"),
            user_api_key_dict=user_api_key_dict,
        )

        mock_update_database.assert_called_once()
        call_kwargs = mock_update_database.call_args[1]["kwargs"]

        # standard_logging_object should have been propagated from logging obj
        assert call_kwargs.get("standard_logging_object") is not None
        assert call_kwargs["standard_logging_object"]["trace_id"] == "trace-id-from-logging-obj"
        # litellm_trace_id should also be propagated as a fallback
        assert call_kwargs.get("litellm_trace_id") == "trace-id-from-logging-obj"


@pytest.mark.asyncio
async def test_enrich_failure_metadata_with_team_alias():
    """
    When team_id is set but team_alias is missing (and key_alias is present),
    _enrich_failure_metadata_with_key_info should look up the team from cache
    and populate user_api_key_team_alias.
    """
    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "my-team-alias"

    with patch(
        "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
        new_callable=AsyncMock,
        return_value=mock_team_obj,
    ):
        metadata = {
            "user_api_key": "hashed_key",
            "user_api_key_alias": "my-key-alias",  # already set
            "user_api_key_team_id": "test_team_id",
            "user_api_key_team_alias": None,
        }
        result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(metadata)
        assert result["user_api_key_team_alias"] == "my-team-alias"


@pytest.mark.asyncio
async def test_enrich_failure_metadata_with_full_key_lookup():
    """
    When all key fields are null (auth error 401 scenario), _enrich_failure_metadata_with_key_info
    should look up the key object from cache/DB and populate alias, user_id, team_id,
    then look up the team to get team_alias.
    """
    mock_key_obj = MagicMock()
    mock_key_obj.key_alias = "fetched-key-alias"
    mock_key_obj.user_id = "fetched-user-id"
    mock_key_obj.team_id = "fetched-team-id"
    mock_key_obj.org_id = "fetched-org-id"
    mock_key_obj.project_id = "fetched-project-id"

    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "fetched-team-alias"

    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=mock_key_obj,
        ),
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team_obj,
        ),
    ):
        metadata = {
            "user_api_key": "hashed_key",
            "user_api_key_alias": None,  # all null - simulates auth error path
            "user_api_key_user_id": None,
            "user_api_key_team_id": None,
            "user_api_key_team_alias": None,
            "user_api_key_org_id": None,
            "user_api_key_project_id": None,
        }
        result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(metadata)
        assert result["user_api_key_alias"] == "fetched-key-alias"
        assert result["user_api_key_user_id"] == "fetched-user-id"
        assert result["user_api_key_team_id"] == "fetched-team-id"
        assert result["user_api_key_org_id"] == "fetched-org-id"
        assert result["user_api_key_project_id"] == "fetched-project-id"
        assert result["user_api_key_team_alias"] == "fetched-team-alias"


@pytest.mark.asyncio
async def test_enrich_failure_metadata_skips_when_team_alias_present():
    """
    When team_alias is already populated, _enrich_failure_metadata_with_key_info
    should not perform a team cache lookup.
    """
    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
        ) as mock_get_key,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
        ) as mock_get_team,
    ):
        metadata = {
            "user_api_key": "hashed_key",
            "user_api_key_alias": "existing-alias",
            "user_api_key_team_id": "test_team_id",
            "user_api_key_team_alias": "already-set",
        }
        result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(metadata)
        assert result["user_api_key_team_alias"] == "already-set"
        mock_get_key.assert_not_called()
        mock_get_team.assert_not_called()


@pytest.mark.asyncio
async def test_enrich_failure_metadata_skips_when_no_api_key():
    """
    When api_key hash is absent, _enrich_failure_metadata_with_key_info should
    not perform any lookups.
    """
    with patch(
        "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
        new_callable=AsyncMock,
    ) as mock_get_key:
        metadata = {
            "user_api_key": None,
            "user_api_key_alias": None,
            "user_api_key_team_id": None,
            "user_api_key_team_alias": None,
        }
        await ProxyDBLogger._enrich_failure_metadata_with_key_info(metadata)
        mock_get_key.assert_not_called()


@pytest.mark.asyncio
async def test_enrich_failure_metadata_keeps_captured_identity_when_not_resolving():
    """
    With resolve_missing_key_identity=False the key is not read, so a null user_id,
    team_id and org_id captured earlier stay null instead of being refilled from the
    key as it stands now. The team_alias lookup still runs off the captured team_id.
    """
    mock_key_obj = MagicMock()
    mock_key_obj.key_alias = "alias-assigned-later"
    mock_key_obj.user_id = "user-assigned-later"
    mock_key_obj.team_id = "team-assigned-later"
    mock_key_obj.org_id = "org-assigned-later"

    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "captured-team-alias"

    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=mock_key_obj,
        ) as mock_get_key,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team_obj,
        ),
    ):
        metadata = {
            "user_api_key": "hashed_key",
            "user_api_key_alias": None,
            "user_api_key_user_id": None,
            "user_api_key_team_id": "captured-team-id",
            "user_api_key_team_alias": None,
            "user_api_key_org_id": None,
        }
        result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(
            metadata, resolve_missing_key_identity=False
        )

        mock_get_key.assert_not_called()
        assert result["user_api_key_user_id"] is None
        assert result["user_api_key_team_id"] == "captured-team-id"
        assert result["user_api_key_org_id"] is None
        assert result["user_api_key_alias"] is None
        assert result["user_api_key_team_alias"] == "captured-team-alias"


@pytest.mark.asyncio
async def test_enrich_failure_metadata_ignores_flag_when_alias_present():
    """
    A captured alias already closes the key lookup, so resolve_missing_key_identity
    changes nothing for a key that has one; only the alias-less key depends on it.
    """
    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "captured-team-alias"

    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
        ) as mock_get_key,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team_obj,
        ),
    ):
        for resolve in (True, False):
            metadata = {
                "user_api_key": "hashed_key",
                "user_api_key_alias": "captured-alias",
                "user_api_key_user_id": None,
                "user_api_key_team_id": "captured-team-id",
                "user_api_key_team_alias": None,
                "user_api_key_org_id": None,
            }
            result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(
                metadata, resolve_missing_key_identity=resolve
            )
            mock_get_key.assert_not_called()
            assert result["user_api_key_user_id"] is None
            assert result["user_api_key_alias"] == "captured-alias"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type, expect_key_read",
    [
        (CallTypes.aretrieve_batch.value, False),
        (CallTypes.aretrieve_batch, False),
        (CallTypes.acompletion.value, True),
    ],
)
async def test_track_cost_callback_reads_key_only_for_in_request_logs(call_type, expect_key_read):
    """
    The batch cost row is logged long after the batch was created, so it keeps the
    identity persisted at create time. Every other call type still backfills from
    the key.
    """
    logger = ProxyDBLogger()

    mock_key_obj = MagicMock()
    mock_key_obj.key_alias = "alias-assigned-later"
    mock_key_obj.user_id = "user-assigned-later"
    mock_key_obj.team_id = "team-assigned-later"
    mock_key_obj.org_id = "org-assigned-later"

    kwargs = {
        "call_type": call_type,
        "model": None,
        "litellm_call_id": "test-call-id",
        "stream": False,
        "litellm_params": {
            "metadata": {
                "user_api_key": "hashed_key",
                "user_api_key_alias": None,
                "user_api_key_user_id": None,
                "user_api_key_team_id": None,
                "user_api_key_org_id": None,
            }
        },
    }

    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=mock_key_obj,
        ) as mock_get_key,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=MagicMock(team_alias=None),
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging,
    ):
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

    assert mock_get_key.called is expect_key_read

    written = kwargs["litellm_params"]["metadata"]
    if expect_key_read:
        assert written["user_api_key_user_id"] == "user-assigned-later"
        assert written["user_api_key_team_id"] == "team-assigned-later"
    else:
        assert written["user_api_key_user_id"] is None
        assert written["user_api_key_team_id"] is None
        assert written["user_api_key_org_id"] is None


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_enriches_auth_error_metadata():
    """
    Simulates a 401 ProxyException (e.g. can_key_call_model). In this case
    UserAPIKeyAuth is created with only api_key set. The failure hook should
    look up the key and team from cache/DB to populate all missing fields.
    """
    logger = ProxyDBLogger()

    # This is what auth_exception_handler creates for 401 errors
    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed_key",
        # key_alias, user_id, team_id, team_alias are all None
    )

    request_data = {
        "model": "claude-haiku-4-5",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "litellm_params": {},
    }

    mock_key_obj = MagicMock()
    mock_key_obj.key_alias = "my-key-alias"
    mock_key_obj.user_id = "my-user-id"
    mock_key_obj.team_id = "my-team-id"
    mock_key_obj.org_id = None

    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "my-team-alias"

    with (
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=mock_key_obj,
        ),
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team_obj,
        ),
    ):
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("401 - model not allowed"),
            user_api_key_dict=user_api_key_dict,
        )

        mock_update_database.assert_called_once()
        call_args = mock_update_database.call_args[1]
        metadata = call_args["kwargs"]["litellm_params"]["metadata"]
        assert metadata["user_api_key_alias"] == "my-key-alias"
        assert metadata["user_api_key_user_id"] == "my-user-id"
        assert metadata["user_api_key_team_id"] == "my-team-id"
        assert metadata["user_api_key_team_alias"] == "my-team-alias"


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_skips_the_key_lookup_when_the_failure_is_a_db_stall():
    logger = ProxyDBLogger()
    user_api_key_dict = UserAPIKeyAuth(api_key="hashed_key")
    request_data = {
        "model": "gpt-5.6",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "litellm_params": {},
    }

    with (
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
        ) as mock_get_key_object,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
        ) as mock_get_team_object,
    ):
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=DBLookupDeadlineExceeded("key", 10.0),
            user_api_key_dict=user_api_key_dict,
        )

    mock_get_key_object.assert_not_called()
    mock_get_team_object.assert_not_called()
    mock_update_database.assert_called_once()
    metadata = mock_update_database.call_args[1]["kwargs"]["litellm_params"]["metadata"]
    assert metadata["status"] == "failure"
    assert metadata["user_api_key"] == "hashed_key"
    assert metadata["user_api_key_alias"] is None


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_still_enriches_metadata_for_a_non_stall_failure():
    """Only a DBLookupDeadlineExceeded skips the key lookup; a transport error
    from the provider call must still resolve the key's alias for the failure row."""
    logger = ProxyDBLogger()
    user_api_key_dict = UserAPIKeyAuth(api_key="hashed_key")
    request_data = {
        "model": "gpt-5.6",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "litellm_params": {},
    }

    mock_key_obj = MagicMock()
    mock_key_obj.key_alias = "my-key-alias"
    mock_key_obj.user_id = "my-user-id"
    mock_key_obj.team_id = "my-team-id"
    mock_key_obj.org_id = None
    mock_key_obj.project_id = None

    with (
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=mock_key_obj,
        ) as mock_get_key_object,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
        ),
    ):
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=httpx.ConnectError("boom"),
            user_api_key_dict=user_api_key_dict,
        )

    mock_get_key_object.assert_called_once()
    metadata = mock_update_database.call_args[1]["kwargs"]["litellm_params"]["metadata"]
    assert metadata["user_api_key_alias"] == "my-key-alias"


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_enriches_missing_team_alias():
    """
    When user_api_key_dict has a team_id but no team_alias, async_post_call_failure_hook
    should look up the team from cache and populate user_api_key_team_alias in the
    spend log metadata written to the DB.
    """
    logger = ProxyDBLogger()

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        key_alias="test_alias",
        user_id="test_user_id",
        team_id="test_team_id",
        team_alias=None,  # Missing - simulates regular key auth where SQL view omits team_alias
    )

    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "litellm_params": {},
    }

    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "enriched-team-alias"

    with (
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team_obj,
        ),
    ):
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("Provider rate limit"),
            user_api_key_dict=user_api_key_dict,
        )

        mock_update_database.assert_called_once()
        call_args = mock_update_database.call_args[1]
        metadata = call_args["kwargs"]["litellm_params"]["metadata"]
        assert metadata["user_api_key_team_alias"] == "enriched-team-alias"
        assert metadata["user_api_key_team_id"] == "test_team_id"


@pytest.mark.asyncio
@pytest.mark.parametrize("model_value", [None, ""])
async def test_track_cost_callback_skips_for_falsy_model_and_no_slo(model_value):
    """
    Same bug as above but model can also be empty string (e.g. health check callbacks).
    The guard should catch all falsy model values when sl_object is missing.
    """
    logger = ProxyDBLogger()

    kwargs = {
        "call_type": "acompletion",
        "model": model_value,
        "litellm_params": {},
        "stream": False,
    }

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        mock_proxy_logging.failed_tracking_alert.assert_not_called()


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_uses_actual_start_time():
    """
    Verify that failed requests record the actual request start time
    instead of datetime.now(), so the spend log shows the real duration.

    Previously both start_time and end_time were set to datetime.now()
    at failure-logging time, resulting in duration=0 for all failures.
    """
    from datetime import timedelta

    logger = ProxyDBLogger()

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        team_id="test_team_id",
        org_id="test_org_id",
        end_user_id="test_end_user_id",
    )

    # Simulate a request that started 60 seconds ago
    simulated_start = datetime.now() - timedelta(seconds=60)

    mock_logging_obj = MagicMock()
    mock_logging_obj.start_time = simulated_start
    mock_logging_obj.model_call_details = {}
    mock_logging_obj.litellm_trace_id = None

    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "proxy_server_request": {},
        "litellm_logging_obj": mock_logging_obj,
    }

    original_exception = Exception("Timeout error")

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=original_exception,
            user_api_key_dict=user_api_key_dict,
        )

        mock_update_database.assert_called_once()
        call_args = mock_update_database.call_args[1]

        # start_time should be the simulated start, not datetime.now()
        assert call_args["start_time"] == simulated_start

        # end_time should be close to now (within a few seconds)
        time_diff = (datetime.now() - call_args["end_time"]).total_seconds()
        assert time_diff < 5, f"end_time should be close to now, was {time_diff}s ago"

        # Duration should be approximately 60 seconds, not 0
        duration = (call_args["end_time"] - call_args["start_time"]).total_seconds()
        assert duration >= 55, f"Duration should be ~60s, got {duration}s"


async def _invoke_failure_hook_with_raised_exception(monkeypatch: pytest.MonkeyPatch):
    """Run the failure hook with an exception that has a real ``__traceback__``.

    Returns the metadata dict that was forwarded to ``update_database`` so the
    caller can assert on its ``error_information`` payload.
    """
    from litellm.proxy import proxy_server

    monkeypatch.delenv("STORE_PROMPTS_IN_SPEND_LOGS", raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": True})
    logger = ProxyDBLogger()
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="u",
        team_id="t",
    )
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {},
        "proxy_server_request": {},
    }

    try:
        raise RuntimeError("boom-with-traceback")
    except RuntimeError as exc:
        original_exception = exc

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=original_exception,
            user_api_key_dict=user_api_key_dict,
        )
        call_args = mock_update_database.call_args[1]
        return call_args["kwargs"]["litellm_params"]["metadata"]


@pytest.mark.asyncio
async def test_failure_hook_keeps_error_information_traceback_by_default(monkeypatch):
    """Without the opt-in env var, the SpendLogs row carries the full traceback."""
    monkeypatch.delenv("LITELLM_SUPPRESS_SPEND_LOG_TRACEBACKS", raising=False)

    metadata = await _invoke_failure_hook_with_raised_exception(monkeypatch)

    error_information = metadata["error_information"]
    assert error_information["error_class"] == "RuntimeError"
    assert error_information["error_message"] == "boom-with-traceback"
    assert error_information["traceback"], "expected a non-empty traceback by default"


@pytest.mark.asyncio
async def test_failure_hook_drops_error_information_traceback_when_env_set(
    monkeypatch,
):
    """With the opt-in env var, the traceback key is omitted from the
    SpendLogs row entirely so the per-row Metadata pane in the UI (which
    renders ``error_information`` as a JSON blob) doesn't show a noisy empty
    ``"traceback": ""`` line. The other fields (error_class / error_message /
    error_code) are preserved."""
    import logging

    from litellm._logging import verbose_proxy_logger

    monkeypatch.setenv("LITELLM_SUPPRESS_SPEND_LOG_TRACEBACKS", "true")
    original_level = verbose_proxy_logger.level
    verbose_proxy_logger.setLevel(logging.INFO)
    try:
        metadata = await _invoke_failure_hook_with_raised_exception(monkeypatch)
    finally:
        verbose_proxy_logger.setLevel(original_level)

    error_information = metadata["error_information"]
    assert "traceback" not in error_information
    assert error_information["error_class"] == "RuntimeError"
    assert error_information["error_message"] == "boom-with-traceback"


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_records_recovered_partial_spend():
    """A stream that broke mid-flight still billed the provider. The failure
    hook lifts the recovered cost onto request_data as ``response_cost``; this
    hook must pass it through to update_database so the failure row records the
    real partial spend instead of the hardcoded zero.
    """
    from litellm.types.utils import Usage

    logger = ProxyDBLogger()
    user_api_key_dict = UserAPIKeyAuth(api_key="test_api_key", user_id="u", team_id="t")

    request_data = {
        "model": "anthropic/claude-haiku-4-5",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "proxy_server_request": {"request_id": "rid"},
        "response_cost": 3.5e-05,
        "combined_usage_object": Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31),
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("MidStreamFallbackError: read timeout"),
            user_api_key_dict=user_api_key_dict,
        )

        mock_update_database.assert_called_once()
        assert mock_update_database.call_args[1]["response_cost"] == 3.5e-05


@pytest.mark.asyncio
async def test_track_cost_callback_enriches_user_id_for_mcp_style_metadata():
    """MCP tool calls may only carry user_api_key; user/team rollups still need user_id."""
    from litellm.proxy._types import UserAPIKeyAuth

    logger = ProxyDBLogger()
    key_obj = UserAPIKeyAuth(
        api_key="hashed-key",
        user_id="mcp-user@example.com",
        team_id="team-123",
        org_id="org-456",
        key_alias="mcp-key",
    )

    kwargs = {
        "call_type": "call_mcp_tool",
        "model": "MCP: echo",
        "litellm_params": {
            "metadata": {
                "user_api_key": "hashed-key",
            }
        },
        "standard_logging_object": {
            "response_cost": 10.0,
            "request_tags": [],
            "metadata": {},
        },
    }

    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=key_obj,
        ),
        patch(
            "litellm.proxy.proxy_server.increment_spend_counters",
            new_callable=AsyncMock,
        ) as mock_increment,
        patch(
            "litellm.proxy.proxy_server.update_cache",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj",
        ) as mock_proxy_logging,
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response={"id": "mcp-call-1"},
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        mock_increment.assert_awaited_once()
        assert mock_increment.call_args.kwargs["user_id"] == "mcp-user@example.com"
        assert mock_increment.call_args.kwargs["team_id"] == "team-123"
        assert mock_increment.call_args.kwargs["org_id"] == "org-456"

        update_kwargs = mock_proxy_logging.db_spend_update_writer.update_database.await_args.kwargs
        assert update_kwargs["user_id"] == "mcp-user@example.com"
        assert update_kwargs["team_id"] == "team-123"
        assert kwargs["litellm_params"]["metadata"]["user_api_key_user_id"] == "mcp-user@example.com"


@pytest.mark.asyncio
async def test_track_cost_callback_keeps_guardrail_cost_on_cache_hit():
    """A cache hit skips the LLM, not the guardrail that screened the prompt, so the
    guardrail's provider charge must still reach spend logs and budgets. The payload
    already prices the LLM share at 0 on a cache hit, so its response_cost is the
    guardrail cost alone and the callback must pass it through untouched."""
    logger = ProxyDBLogger()
    kwargs = {
        "call_type": "acompletion",
        "model": "gpt-4o",
        "cache_hit": True,
        "response_cost": 0.0,
        "litellm_params": {
            "metadata": {
                "user_api_key": "hashed-key",
                "user_api_key_user_id": "user-1",
                "user_api_key_team_id": "team-1",
            }
        },
        "standard_logging_object": {
            "response_cost": 0.0003,
            "request_tags": [],
            "metadata": {},
            "cost_breakdown": {"guardrail_cost": 0.0003, "total_cost": 0.0003},
        },
    }

    with (
        patch(
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ) as mock_increment,  # test-quality-ok: the callback imports this from proxy_server inside its body, so there is no injection seam
        patch(
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ),  # test-quality-ok: same function-body import, no injection seam
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,  # test-quality-ok: same function-body import, no injection seam
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response={"id": "cached-call-1"},
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        update_kwargs = mock_proxy_logging.db_spend_update_writer.update_database.await_args.kwargs
        assert update_kwargs["response_cost"] == pytest.approx(0.0003)
        assert mock_increment.call_args.kwargs["response_cost"] == pytest.approx(0.0003)


@pytest.mark.parametrize(
    "call_type, expected",
    [
        ("pass_through_endpoint", True),
        ("llm_passthrough_route", True),
        ("allm_passthrough_route", True),
        ("aretrieve_batch", True),
        ("acompletion", False),
        ("call_mcp_tool", True),
        (None, False),
    ],
)
def test_should_track_cost_callback_pass_through_without_owner(call_type, expected):
    """Regression for LIT-3782: unauthenticated pass-through requests (auth=false)
    carry no key/user/team/end-user, yet must still be tracked so they land in
    LiteLLM_SpendLogs. Explicit MCP passthrough calls require the same handling.
    Other call types with no owner stay untracked.

    aretrieve_batch is included for the same reason: CheckBatchCost's synthetic
    logging_obj for a completed managed batch only ever carries
    user_api_key_user_id/user_api_key_team_id from LiteLLM_ManagedObjectTable,
    both of which are None for a batch created with the master key or a
    team-less key (the table never stores the raw key hash). Before this fix,
    such a batch's cost silently never reached LiteLLM_SpendLogs."""
    assert (
        _should_track_cost_callback(
            user_api_key=None,
            user_id=None,
            team_id=None,
            end_user_id=None,
            call_type=call_type,
        )
        is expected
    )


def test_should_track_cost_callback_respects_disabled_spend_updates(monkeypatch):
    monkeypatch.setattr(ProxyUpdateSpend, "disable_spend_updates", staticmethod(lambda: True))

    assert (
        _should_track_cost_callback(
            user_api_key="key",
            user_id="user",
            team_id="team",
            end_user_id="end-user",
            call_type="call_mcp_tool",
        )
        is False
    )


@pytest.mark.parametrize(
    "call_type, expect_spend_log",
    [
        ("pass_through_endpoint", True),
        ("call_mcp_tool", True),
        ("aretrieve_batch", True),
        ("acompletion", False),
        (None, False),
    ],
)
@pytest.mark.asyncio
async def test_track_cost_callback_logs_unauthenticated_pass_through_request(call_type, expect_spend_log):
    """Regression for LIT-3782: a pass-through request with auth=false reaches the
    cost callback with no key/user/team/end-user. Before the fix the spend-log
    write was skipped and the request never appeared in request/usage logs. It
    must now be written for pass-through and MCP tool call types while other
    unauthenticated calls remain skipped.

    aretrieve_batch is included because CheckBatchCost's completed-batch cost
    event reaches this same callback with no attributable key/user/team when
    the batch was created with the master key or a team-less key."""
    logger = ProxyDBLogger()

    kwargs = {
        "call_type": call_type,
        "model": "unknown",
        "litellm_params": {"metadata": {}},
        "standard_logging_object": {
            "response_cost": 0.0,
            "request_tags": None,
        },
        "stream": False,
    }

    with (
        patch(
            "litellm.proxy.proxy_server.increment_spend_counters",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.proxy_server.update_cache",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj",
        ) as mock_proxy_logging,
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert mock_proxy_logging.db_spend_update_writer.update_database.await_count == (1 if expect_spend_log else 0)


class _FakeDeploymentLookup:
    """Deployment lookup returning the access groups each deployment declares."""

    def __init__(self, deployments):
        self._deployments = deployments

    def get_model_info(self, id):
        if id not in self._deployments:
            return None
        return {"model_name": "premium-haiku", "model_info": {"id": id, "access_groups": list(self._deployments[id])}}


def _model_access_group_kwargs(granted, served_model_id=None):
    metadata = {"user_api_key": "hashed-key", "user_api_key_user_id": "user-1"}
    if granted is not None:
        metadata[MODEL_ACCESS_GROUP_METADATA_KEY] = list(granted)
    return {
        "call_type": "acompletion",
        "model": "premium-haiku",
        "litellm_call_id": "test-call-id",
        "litellm_params": {"metadata": metadata},
        "stream": False,
        "standard_logging_object": {"response_cost": 0.25, "request_tags": None, "model_id": served_model_id},
    }


async def _groups_charged_by_the_callback(kwargs, deployments=None):
    """The groups the callback hands the spend counters for one request.

    The callback resolves ``proxy_logging_obj`` and the router by importing them off
    ``proxy_server`` inside its own body, so there is no seam to inject either through.
    """
    logger = ProxyDBLogger()
    with (
        patch(  # test-quality-ok: callback imports proxy_logging_obj off proxy_server in its body, no seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
        patch(  # test-quality-ok: the arguments to this call are the boundary under test
            "litellm.proxy.hooks.proxy_track_cost_callback._update_database_and_spend_counters",
            new=AsyncMock(),
        ) as mock_update,
        patch(  # test-quality-ok: llm_router is a proxy_server global the callback reads lazily, no seam
            "litellm.proxy.proxy_server.llm_router", new=_FakeDeploymentLookup(deployments or {})
        ),
    ):
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

    return mock_update.await_args.kwargs["model_access_groups"]


@pytest.mark.asyncio
async def test_track_cost_callback_charges_the_model_access_groups_auth_stamped():
    """Auth stamps the matched groups onto request metadata; the callback has to carry them through.

    Without this hop nothing writes ``spend:model_access_group:*`` on the normal path, so with
    reservations disabled the budget check reads a counter no one maintains.
    """
    charged = await _groups_charged_by_the_callback(
        kwargs=_model_access_group_kwargs(granted=["premium", "starter"]),
    )

    assert charged == ("premium", "starter")


@pytest.mark.asyncio
async def test_track_cost_callback_charges_no_model_access_group_when_none_were_stamped():
    """A request no budgeted group authorized must not debit anything."""
    charged = await _groups_charged_by_the_callback(
        kwargs=_model_access_group_kwargs(granted=None),
    )

    assert charged == ()


@pytest.mark.asyncio
async def test_spend_counters_only_debit_the_group_the_served_deployment_belongs_to():
    """A caller granted two pools that both cover the model group only draws down the pool that served.

    The database writer already narrows by served deployment, so passing the unnarrowed set to the
    live counters let one request block a pool the persisted spend never debited.
    """
    charged = await _groups_charged_by_the_callback(
        kwargs=_model_access_group_kwargs(granted=["premium", "tier0"], served_model_id="deployment-premium"),
        deployments={"deployment-premium": ["premium"], "deployment-tier0": ["tier0"]},
    )

    assert charged == ("premium",)


@pytest.mark.asyncio
async def test_spend_counters_keep_every_granted_group_when_the_deployment_is_unknown():
    """An unidentifiable deployment leaves the auth-time set standing, so nothing silently stops billing."""
    charged = await _groups_charged_by_the_callback(
        kwargs=_model_access_group_kwargs(granted=["premium", "tier0"], served_model_id="deployment-gone"),
        deployments={"deployment-premium": ["premium"]},
    )

    assert charged == ("premium", "tier0")


def _offload_kwargs() -> dict:
    big_prompt = "x" * 10_000
    reservation = {"reserved_cost": 0.5, "entries": [{"counter_key": "key:hash-1", "reserved_cost": 0.5}]}
    return {
        "litellm_call_id": "call-1",
        "call_type": "acompletion",
        "model": "gpt-4o",
        "custom_llm_provider": "openai",
        "stream": False,
        "cache_hit": None,
        "response_cost": 0.0125,
        "completion_start_time": datetime(2026, 1, 1, 0, 0, 1),
        "messages": [{"role": "user", "content": big_prompt}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        "litellm_params": {
            "api_base": "https://api.openai.com",
            "preset_cache_key": None,
            "proxy_server_request": {"body": {"messages": [{"role": "user", "content": big_prompt}]}},
            "metadata": {
                "user_api_key": "hash-1",
                "user_api_key_hash": "hash-1",
                "user_api_key_alias": "alias-1",
                "user_api_key_user_id": "user-1",
                "user_api_key_team_id": "team-1",
                "user_api_key_org_id": "org-1",
                "user_api_key_end_user_id": "end-user-1",
                "user_api_key_auth": UserAPIKeyAuth(api_key="hash-1", budget_reservation=reservation),
                "model_group": "gpt-4o",
                "model_info": {"id": "deployment-1"},
                "tags": ["tag-a"],
            },
        },
        "standard_logging_object": {
            "id": "chatcmpl-1",
            "trace_id": "trace-1",
            "response_cost": 0.0125,
            "model": "gpt-4o-2024-08-06",
            "model_id": "deployment-1",
            "model_group": "gpt-4o",
            "api_base": "https://api.openai.com",
            "custom_llm_provider": "openai",
            "prompt_tokens": 5000,
            "completion_tokens": 4000,
            "total_tokens": 9000,
            "request_tags": ["tag-a"],
            "request_model_access_groups": ["premium"],
            "messages": [{"role": "user", "content": big_prompt}],
            "response": {"choices": [{"message": {"content": "y" * 10_000}}]},
            "model_parameters": {"temperature": 0.1},
            "metadata": {
                "user_api_key_hash": "hash-1",
                "user_api_key_end_user_id": "end-user-1",
                "usage_object": {"prompt_tokens": 5000, "completion_tokens": 4000, "total_tokens": 9000},
            },
            "hidden_params": {"litellm_overhead_time_ms": 3},
            "model_map_information": {},
            "cost_breakdown": {"input_cost": 0.0125, "output_cost": 0.0},
        },
    }


def _offload_response() -> ModelResponse:
    return ModelResponse(
        id="chatcmpl-1",
        model="gpt-4o-2024-08-06",
        choices=[
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call-1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        usage=Usage(prompt_tokens=5000, completion_tokens=4000, total_tokens=9000),
    )


class _RecordingHandler:
    def __init__(self) -> None:
        self.lines: list[bytes] = []  # mutable-ok: test double records the events the sidecar received

    async def __call__(self, line: bytes) -> None:
        self.lines.append(line)


async def _no_fallback(line: bytes) -> None:
    raise AssertionError("the sidecar was reachable, nothing should fall back")


@pytest.mark.asyncio
async def test_async_log_success_event_hands_the_sidecar_a_compact_event_and_skips_the_pipeline(tmp_path):
    handler = _RecordingHandler()
    consumer = SpendEventConsumer(handler)
    address = UnixAddress(path=str(tmp_path / "spend.sock"))
    server = await consumer.serve(address)
    producer = SpendEventProducer(
        address=address, on_unavailable="fallback", buffer_size=10, connect_timeout=1.0, fallback=_no_fallback
    )
    logger = ProxyDBLogger(producer)

    with (
        patch(  # test-quality-ok: the callback imports this from proxy_server inside its body, so there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ) as counters,
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()
        await logger.async_log_success_event(_offload_kwargs(), _offload_response(), datetime.now(), datetime.now())
        await producer.close(drain_timeout=5.0)
        server.close()
        assert await consumer.drain(timeout=5.0) == 0

    mock_proxy_logging.db_spend_update_writer.update_database.assert_not_awaited()
    counters.assert_not_awaited()
    assert producer.stats().sent == 1
    assert len(handler.lines) == 1
    assert len(handler.lines[0]) < 4_000
    event = decode_spend_event(handler.lines[0])
    assert not isinstance(event, SpendEventDecodeError)
    assert event.litellm_params["metadata"]["user_api_key_team_id"] == "team-1"
    assert event.response_cost == 0.0125


@pytest.mark.asyncio
async def test_async_log_success_event_keeps_batch_retrieves_in_process():
    producer = SpendEventProducer(
        address=UnixAddress(path="/nonexistent/spend.sock"),
        on_unavailable="drop",
        buffer_size=10,
        connect_timeout=1.0,
        fallback=_no_fallback,
    )
    logger = ProxyDBLogger(producer)
    kwargs = {**_offload_kwargs(), "call_type": CallTypes.aretrieve_batch.value}
    completed_batch = LiteLLMBatch(
        id="batch_abc",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-in",
        output_file_id="file-out",
        object="batch",
        status="completed",
    )

    with (
        patch(  # test-quality-ok: the callback imports this from proxy_server inside its body, so there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ),
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ),
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock(return_value=True)
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()
        await logger.async_log_success_event(kwargs, completed_batch, datetime.now(), datetime.now())

    mock_proxy_logging.db_spend_update_writer.update_database.assert_awaited_once()
    assert producer.stats().queued == 0


async def _spend_row_written_by(run) -> tuple[SpendLogsPayload, dict, tuple[str, ...]]:
    with (
        patch(  # test-quality-ok: the callback imports this from proxy_server inside its body, so there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ) as counters,
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ),
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock(return_value=True)
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()
        await run()
        mock_proxy_logging.db_spend_update_writer.update_database.assert_awaited_once()
        written = mock_proxy_logging.db_spend_update_writer.update_database.await_args.kwargs
        counters.assert_awaited_once()
        counted = dict(counters.await_args.kwargs)

    row = get_logging_payload(
        kwargs=written["kwargs"],
        response_obj=written["completion_response"],
        start_time=written["start_time"],
        end_time=written["end_time"],
    )
    return row, counted, response_tool_call_names(written["completion_response"])


@pytest.mark.asyncio
async def test_sidecar_writes_the_same_spend_row_and_counters_as_the_in_process_path():
    start_time = datetime(2026, 1, 1, 0, 0, 0)
    end_time = datetime(2026, 1, 1, 0, 0, 2)

    async def in_process() -> None:
        await ProxyDBLogger().async_log_success_event(_offload_kwargs(), _offload_response(), start_time, end_time)

    async def via_sidecar() -> None:
        line = build_spend_event(_offload_kwargs(), _offload_response(), start_time, end_time, store_bodies=False)
        assert isinstance(line, bytes)
        await run_spend_event(line)

    in_process_row, in_process_counters, in_process_tools = await _spend_row_written_by(in_process)
    sidecar_row, sidecar_counters, sidecar_tools = await _spend_row_written_by(via_sidecar)

    assert sidecar_row == in_process_row
    assert in_process_row["spend"] == 0.0125
    assert in_process_row["team_id"] == "team-1"
    assert in_process_row["end_user"] == "end-user-1"
    assert in_process_row["total_tokens"] == 9000
    assert in_process_row["model_id"] == "deployment-1"
    assert in_process_row["request_tags"] == '["tag-a"]'
    assert in_process_row["messages"] == "{}"
    assert in_process_row["response"] == "{}"
    assert sidecar_counters == in_process_counters
    assert in_process_counters["token"] == "hash-1"
    assert in_process_counters["response_cost"] == 0.0125
    assert in_process_counters["budget_reservation"]["reserved_cost"] == 0.5
    assert in_process_counters["model_access_groups"] == ("premium",)
    assert sidecar_tools == in_process_tools == ("get_weather",)


@pytest.mark.asyncio
async def test_sidecar_ignores_an_undecodable_event():  # test-quality-ok: a discarded event has no observable output other than the DB writer never being reached
    with (
        patch(  # test-quality-ok: the callback imports this from proxy_server inside its body, so there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()
        await run_spend_event(b"garbage\n")
    mock_proxy_logging.db_spend_update_writer.update_database.assert_not_awaited()


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_persists_no_raw_model_on_an_unknown_model_rejection():
    raw_model: Final = "opus-4.6 Please summarize my medical records\nPatient has diabetes"
    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock()
    logger: Final = ProxyDBLogger(spend_writer=lambda: writer)

    await logger.async_post_call_failure_hook(
        request_data={"model": raw_model, "messages": [{"role": "user", "content": "hi"}]},
        original_exception=ProxyModelNotFoundError(route="/chat/completions", model_name=raw_model),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    error_information: Final = writer.update_database.call_args.kwargs["kwargs"]["litellm_params"]["metadata"][
        "error_information"
    ]
    assert "medical records" not in json.dumps(error_information)
    assert (
        error_information["error_message"]
        == "/chat/completions: Invalid model name passed in. Call `/v1/models` to view available models for your key."
    )
    assert error_information["error_class"] == "ProxyModelNotFoundError"


_PROVIDER_REPLY_MARKER: Final = "SYNTH-PROVIDER-REPLY-5d1e"
_PROVIDER_REQUEST: Final = httpx.Request("POST", "https://provider.invalid/v1/chat/completions")


async def _failure_rows_error_information(
    monkeypatch: pytest.MonkeyPatch, store_prompts: bool, final_failure: Exception
) -> list[dict[str, object]]:
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import BilledFailedAttempt

    monkeypatch.delenv("STORE_PROMPTS_IN_SPEND_LOGS", raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": store_prompts})
    usage: Final = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)
    earlier_failure: Final = litellm.InternalServerError(
        message=f"OpenAIException - the provider quoted {_PROVIDER_REPLY_MARKER}",
        model="gpt-4.1",
        llm_provider="openai",
    )
    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock()
    await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
        request_data={
            "model": "gpt-4.1",
            "litellm_call_id": "call-1",
            "standard_logging_object": {"id": "call-1", "model_id": "dep-final"},
            "metadata": {"attempted_retries": 1, "model_info": {"id": "dep-final"}},
            "combined_usage_object": usage,
            "response_cost": 0.5,
            "billed_failed_attempts": (
                BilledFailedAttempt(
                    attempted_retries=0,
                    deployment_id="dep-a",
                    usage=usage,
                    response_cost=0.25,
                    exception=earlier_failure,
                ),
            ),
        },
        original_exception=final_failure,
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )
    return [
        call.kwargs["kwargs"]["litellm_params"]["metadata"]["error_information"]
        for call in writer.update_database.call_args_list
    ]


def _without_error_message(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{key: value for key, value in row.items() if key != "error_message"} for row in rows]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "final_failure",
    [
        pytest.param(
            litellm.BadRequestError(
                message=f"OpenAIException - the provider quoted {_PROVIDER_REPLY_MARKER}",
                model="gpt-4.1",
                llm_provider="openai",
            ),
            id="mapped-provider-error",
        ),
        pytest.param(
            AnthropicError(status_code=400, message=f"the provider quoted {_PROVIDER_REPLY_MARKER}"),
            id="raw-provider-error",
        ),
        pytest.param(
            HTTPException(
                status_code=400,
                detail=f"Upstream passthrough request failed with status 400: {_PROVIDER_REPLY_MARKER}",
            ),
            id="pass-through-upstream-error",
        ),
        pytest.param(
            litellm.InternalServerError(
                message=f"The model is repeating the same chunk = {_PROVIDER_REPLY_MARKER}.", model="", llm_provider=""
            ),
            id="repeated-chunk-error",
        ),
        pytest.param(
            litellm.JSONSchemaValidationError(
                model="", llm_provider="", raw_response=_PROVIDER_REPLY_MARKER, schema="{}"
            ),
            id="json-schema-validation-error",
        ),
        pytest.param(
            openai.BadRequestError(
                message=f"Error code: 400 - {_PROVIDER_REPLY_MARKER}",
                response=httpx.Response(400, request=_PROVIDER_REQUEST),
                body=None,
            ),
            id="raw-openai-sdk-error",
        ),
        pytest.param(
            httpx.HTTPStatusError(
                f"Client error '400 Bad Request' {_PROVIDER_REPLY_MARKER}",
                request=_PROVIDER_REQUEST,
                response=httpx.Response(400, request=_PROVIDER_REQUEST),
            ),
            id="raw-httpx-status-error",
        ),
        pytest.param(
            ProxyException(
                message=f"Internal Server Error, {_PROVIDER_REPLY_MARKER}",
                type=ProxyErrorTypes.internal_server_error,
                param=None,
                code=500,
            ),
            id="generic-proxy-exception",
        ),
        pytest.param(
            HTTPException(status_code=401, detail=f"Authentication Error, {_PROVIDER_REPLY_MARKER}"),
            id="http-exception",
        ),
    ],
)
async def test_spend_rows_keep_error_text_litellm_does_not_own_only_when_prompts_are_stored(
    monkeypatch: pytest.MonkeyPatch, final_failure: Exception
):
    stored: Final = await _failure_rows_error_information(monkeypatch, True, final_failure)
    withheld: Final = await _failure_rows_error_information(monkeypatch, False, final_failure)

    assert len(stored) == 2
    assert all(_PROVIDER_REPLY_MARKER in str(row["error_message"]) for row in stored)
    assert [row["error_message"] for row in withheld] == [REDACTED_BY_LITELLM, REDACTED_BY_LITELLM]
    assert _without_error_message(withheld) == _without_error_message(stored)
    assert _PROVIDER_REPLY_MARKER not in json.dumps(withheld)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "owned_failure",
    [
        pytest.param(
            litellm.BudgetExceededError(
                current_cost=2.0,
                max_budget=1.0,
                message=f"Budget has been exceeded! {_PROVIDER_REPLY_MARKER}",
                llm_provider="openai",
            ),
            id="budget-exceeded",
        ),
        pytest.param(
            litellm.RateLimitError(
                message=f"Crossed TPM / RPM / Max Parallel Request Limit {_PROVIDER_REPLY_MARKER}",
                llm_provider="openai",
                model="gpt-4.1",
                category=RateLimitErrorCategory.LITELLM_RATE_LIMIT,
            ),
            id="litellm-rate-limit",
        ),
        pytest.param(
            RouterRateLimitError(
                model=_PROVIDER_REPLY_MARKER, cooldown_time=5.0, enable_pre_call_checks=False, cooldown_list=[]
            ),
            id="router-no-deployments",
        ),
        pytest.param(
            ProxyException(
                message=f"Authentication Error - Expired Key. {_PROVIDER_REPLY_MARKER}",
                type=ProxyErrorTypes.expired_key,
                param=None,
                code=400,
            ),
            id="expired-key",
        ),
        pytest.param(
            ProxyException(
                message=f"Authentication Error, {_PROVIDER_REPLY_MARKER}",
                type=ProxyErrorTypes.token_not_found_in_db.value,
                param=None,
                code=401,
            ),
            id="key-not-found-with-a-plain-string-type",
        ),
    ],
)
async def test_spend_row_keeps_litellm_owned_error_text_when_prompts_are_not_stored(
    monkeypatch: pytest.MonkeyPatch, owned_failure: Exception
):
    final_row, attempt_row = await _failure_rows_error_information(monkeypatch, False, owned_failure)
    logged: Final = StandardLoggingPayloadSetup.get_error_information(owned_failure)

    assert final_row["error_message"] == logged["error_message"]
    assert _PROVIDER_REPLY_MARKER in str(final_row["error_message"])
    assert attempt_row["error_message"] == REDACTED_BY_LITELLM


def _raised_with_caller_traceback(failure: Exception) -> tuple[Exception, str]:
    try:
        raise failure
    except Exception:
        return failure, traceback.format_exc()


@pytest.mark.asyncio
@pytest.mark.parametrize("store_prompts", [True, False], ids=["prompts-stored", "prompts-not-stored"])
async def test_spend_row_traceback_carries_withheld_error_text_only_when_prompts_are_stored(
    monkeypatch: pytest.MonkeyPatch, store_prompts: bool
):
    from litellm.proxy import proxy_server

    monkeypatch.delenv("STORE_PROMPTS_IN_SPEND_LOGS", raising=False)
    monkeypatch.delenv("LITELLM_SUPPRESS_SPEND_LOG_TRACEBACKS", raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": store_prompts})
    failure, caller_traceback = _raised_with_caller_traceback(
        openai.InternalServerError(
            message=f"Error code: 500 - {_PROVIDER_REPLY_MARKER}",
            response=httpx.Response(500, request=_PROVIDER_REQUEST),
            body=None,
        )
    )
    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock()

    await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
        request_data={"model": "gpt-4.1", "messages": [{"role": "user", "content": "hi"}]},
        original_exception=failure,
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        traceback_str=caller_traceback,
    )

    error_information: Final = writer.update_database.call_args.kwargs["kwargs"]["litellm_params"]["metadata"][
        "error_information"
    ]
    assert _PROVIDER_REPLY_MARKER in caller_traceback
    assert (_PROVIDER_REPLY_MARKER in error_information["traceback"]) == store_prompts
    assert f"in {_raised_with_caller_traceback.__name__}" in error_information["traceback"]
    assert (error_information["error_message"] == REDACTED_BY_LITELLM) != store_prompts


class _NeverStringifiedMetadataValue:
    def __repr__(self) -> str:
        raise AssertionError("a request metadata value was stringified by the cost tracking failure path")

    __str__ = __repr__


def _spend_write_kwargs_with_metadata_value(metadata_value: object) -> dict:
    return {
        "call_type": "acompletion",
        "model": "gpt-5.4-mini",
        "litellm_call_id": "test-call-id",
        "stream": False,
        "response_cost": 4.725e-05,
        "litellm_params": {
            "metadata": {
                "user_api_key": "hashed-key",
                "user_api_key_user_id": "user-1",
                "user_context": metadata_value,
                "headers": {"user-agent": metadata_value},
            },
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("log_level", [logging.WARNING, logging.DEBUG])
async def test_track_cost_callback_failure_alert_never_carries_request_metadata_values(log_level):
    logger: Final = ProxyDBLogger()
    records: list[logging.LogRecord] = []
    handler: Final = logging.Handler()
    handler.emit = records.append
    previous_level: Final = verbose_proxy_logger.level
    verbose_proxy_logger.setLevel(log_level)
    verbose_proxy_logger.addHandler(handler)
    try:
        with patch(  # test-quality-ok: callback imports proxy_logging_obj off proxy_server in its body, no seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging:
            mock_proxy_logging.failed_tracking_alert = AsyncMock()
            mock_proxy_logging.db_spend_update_writer = MagicMock()
            mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock(
                side_effect=Exception("READONLY You can't write against a read only replica.")
            )

            await logger._PROXY_track_cost_callback(
                kwargs=_spend_write_kwargs_with_metadata_value(_NeverStringifiedMetadataValue()),
                completion_response=ModelResponse(),
                start_time=datetime.now(),
                end_time=datetime.now(),
            )
            await asyncio.sleep(0)
    finally:
        verbose_proxy_logger.removeHandler(handler)
        verbose_proxy_logger.setLevel(previous_level)

    mock_proxy_logging.failed_tracking_alert.assert_awaited_once()
    alert: Final = mock_proxy_logging.failed_tracking_alert.await_args.kwargs
    assert alert["failing_model"] == "gpt-5.4-mini"
    assert "READONLY You can't write against a read only replica." in alert["error_message"]
    assert "model: gpt-5.4-mini" in alert["error_message"]
    assert "call_type: acompletion" in alert["error_message"]

    failure_debug_lines: Final = [
        record.getMessage()
        for record in records
        if record.levelno == logging.DEBUG and "Cost tracking callback failed" in record.getMessage()
    ]
    if log_level == logging.DEBUG:
        assert len(failure_debug_lines) == 1
        assert "user_context" in failure_debug_lines[0]
        assert "headers" in failure_debug_lines[0]
    else:
        assert failure_debug_lines == []


@pytest.mark.asyncio
@pytest.mark.parametrize("identity_field", ["agent_id", "billing_agent_id"])
async def test_autonomous_llm_callback_persists_without_human_or_key(identity_field: str) -> None:  # test-quality-ok: verifies anonymous-agent charges reach the persistence boundary; no injection seam
    kwargs: Final = {
        "call_type": "acompletion",
        "model": "test-model",
        "response_cost": 0.01,
        "litellm_params": {"metadata": {identity_field: "autonomous-agent"}},
    }
    with patch(
        "litellm.proxy.hooks.proxy_track_cost_callback._update_database_and_spend_counters",
        new_callable=AsyncMock,
        return_value=False,
    ) as persist:
        await ProxyDBLogger()._PROXY_track_cost_callback(
            kwargs=kwargs, completion_response=ModelResponse(), start_time=datetime.now(), end_time=datetime.now()
        )
    persist.assert_awaited_once()
    assert persist.call_args.kwargs["response_cost"] == 0.01
    assert persist.call_args.kwargs["user_id"] is None
    assert persist.call_args.kwargs["user_api_key"] is None
    assert persist.call_args.kwargs["kwargs"]["litellm_params"]["metadata"][identity_field] == "autonomous-agent"


@pytest.mark.parametrize("agent_id,expected", [(None, False), ("autonomous-agent", True)])
def test_autonomous_agent_cost_tracking_needs_no_human_or_virtual_key(agent_id: str | None, expected: bool) -> None:
    assert _should_track_cost_callback(
        user_api_key=None, user_id=None, team_id=None, end_user_id=None, call_type="acompletion", agent_id=agent_id
    ) is expected


_CALL_START: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_track_cost_callback_enqueue_emits_no_service_span():  # test-quality-ok: no event is the behaviour
    """Spend tracking only enqueues into the in-memory spend queues here, no Postgres round
    trip happens, so neither a ``batch_write_to_db`` nor a ``postgres`` service event may be
    emitted; the flush that writes the queue emits its own table-named spans."""
    from litellm.proxy.proxy_server import proxy_logging_obj

    logger = ProxyDBLogger()
    kwargs = {
        "model": "gpt-4",
        "call_type": "acompletion",
        "litellm_params": {
            "metadata": {
                "user_api_key": "hashed-key",
                "user_api_key_user_id": "user-1",
                "litellm_parent_otel_span": MagicMock(name="server-span"),
            },
        },
        "standard_logging_object": {"response_cost": 0.1, "request_tags": None},
        "stream": False,
    }
    success_hook = AsyncMock()
    update_database = AsyncMock()
    with (
        patch.object(proxy_logging_obj.service_logging_obj, "async_service_success_hook", success_hook),
        patch.object(proxy_logging_obj.db_spend_update_writer, "update_database", update_database),
    ):
        await logger._PROXY_track_cost_callback(
            kwargs=kwargs, completion_response=None, start_time=_CALL_START, end_time=_CALL_START + timedelta(seconds=1)
        )
        await asyncio.sleep(0)

    assert update_database.await_count == 1, "the spend enqueue itself must still run"
    assert success_hook.await_count == 0, [call.kwargs for call in success_hook.await_args_list]


class _SharedCounter:
    def __init__(self) -> None:
        self.totals: dict[str, float] = {}

    async def async_increment(self, key: str, value: float, ttl: int | None = None) -> float:
        self.totals[key] = self.totals.get(key, 0) + value
        return self.totals[key]


def _grounded_gemini_kwargs(response_cost: float) -> dict:
    return {
        "model": "vertex_ai/gemini-test",
        "call_type": "acompletion",
        "response_cost": response_cost,
        "litellm_params": {"metadata": {"user_api_key": "sk-test", "user_api_key_user_id": "user-1"}},
        "standard_logging_object": {
            "response_cost": response_cost,
            "request_tags": None,
            "cache_hit": None,
            "custom_llm_provider": "vertex_ai",
            "cost_breakdown": {
                "input_cost": 0.0,
                "output_cost": 0.0,
                "tool_usage_cost": 0.5,
                "total_cost": response_cost,
            },
            "model_map_information": {
                "model_map_key": "vertex_ai/gemini-test",
                "model_map_value": {
                    "litellm_provider": "vertex_ai",
                    "mode": "chat",
                    "web_search_billing_unit": "per_query",
                    "search_context_cost_per_query": {"search_context_size_medium": 0.1},
                    "search_free_requests": {"count": 100, "period": "month", "shared_group": "test"},
                },
            },
        },
        "stream": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("opted_in", [True, False])
async def test_track_cost_callback_frees_grounding_under_the_allowance_only_when_opted_in(monkeypatch, opted_in):
    monkeypatch.setattr(litellm, "apply_search_free_tier", opted_in, raising=False)
    counter = _SharedCounter()
    kwargs = _grounded_gemini_kwargs(response_cost=1.0)
    response = ModelResponse(
        usage=Usage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=PromptTokensDetailsWrapper(web_search_requests=5),
        )
    )

    with (
        patch(  # test-quality-ok: increment_spend_counters is a proxy_server global the callback reads lazily, no seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ),
        patch(  # test-quality-ok: update_cache is a proxy_server global the callback reads lazily, no seam
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ),
        patch(  # test-quality-ok: callback imports proxy_logging_obj off proxy_server in its body, no seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
    ):
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock(return_value=True)
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()
        mock_proxy_logging.internal_usage_cache.dual_cache.redis_cache = counter

        await ProxyDBLogger()._PROXY_track_cost_callback(
            kwargs=kwargs, completion_response=response, start_time=datetime.now(), end_time=datetime.now()
        )
        await asyncio.sleep(0)

        mock_proxy_logging.failed_tracking_alert.assert_not_called()
        mock_proxy_logging.db_spend_update_writer.update_database.assert_awaited_once()

    breakdown = kwargs["standard_logging_object"]["cost_breakdown"]
    if opted_in:
        assert kwargs["response_cost"] == pytest.approx(1.0 - 5 * 0.1)
        assert breakdown["original_cost"] == 1.0 and breakdown["discount_amount"] == pytest.approx(5 * 0.1)
        assert sum(counter.totals.values()) == 5
    else:
        assert kwargs["response_cost"] == 1.0 and "discount_amount" not in breakdown
        assert counter.totals == {}


@pytest.mark.asyncio
async def test_batch_accounting_failures_stay_with_their_originating_call() -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import track_batch_accounting

    logger: Final = ProxyDBLogger()
    dependency: Final = SimpleNamespace(failed_tracking_alert=AsyncMock())

    async def fail_before_accounting(call_id: str) -> None:
        await logger.async_log_success_event(
            kwargs={
                "litellm_call_id": call_id,
                "call_type": "aretrieve_batch",
                "model": "batch-model",
                "stream": False,
                "response_cost": None,
            },
            response_obj=None,
            start_time=_CALL_START,
            end_time=_CALL_START,
        )

    async def independent_batch() -> bool:
        with track_batch_accounting("independent") as outcome:
            await fail_before_accounting("independent")
        return outcome.retryable_failure

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", dependency):
        with track_batch_accounting("outer") as outer:
            await fail_before_accounting("unrelated")
            assert outer.retryable_failure is False
            with track_batch_accounting("inner") as inner:
                await fail_before_accounting("inner")
            assert inner.retryable_failure is True
            assert outer.retryable_failure is False
            independent, _ = await asyncio.gather(independent_batch(), fail_before_accounting("outer"))
            assert independent is True
            assert outer.retryable_failure is True
            with pytest.raises(asyncio.CancelledError):
                with track_batch_accounting("cancelled") as cancelled:
                    raise asyncio.CancelledError
            await fail_before_accounting("cancelled")
            assert cancelled.retryable_failure is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("not_recorded", "reservation", "retryable"),
    [(True, None, True), (True, {"reserved_cost": 0.5, "entries": ()}, False), (False, None, False)],
    ids=["writer_recorded_nothing", "reservation_settled_before_the_write", "write_may_have_landed"],
)
async def test_batch_accounting_retries_a_batch_the_writer_recorded_nothing_for_unless_a_reservation_settled(
    not_recorded: bool, reservation: dict[str, object] | None, retryable: bool
) -> None:
    """A batch whose cost the writer neither wrote nor charged goes back to the poller, unless its budget reservation
    was already settled before the write or the write failed in a way that may have charged it"""
    from litellm.proxy.db.db_spend_update_writer import BatchCostNotRecorded
    from litellm.proxy.hooks.proxy_track_cost_callback import track_batch_accounting

    error: Final = (
        BatchCostNotRecorded("spend row r could not be taken over")
        if not_recorded
        else RuntimeError("spend write failed midway")
    )
    dependency: Final = MagicMock()
    dependency.failed_tracking_alert = AsyncMock()
    dependency.db_spend_update_writer.update_database = AsyncMock(side_effect=error)
    reservation_metadata: Final = {} if reservation is None else {"user_api_key_budget_reservation": reservation}
    with patch(  # test-quality-ok: callback imports proxy_logging_obj off proxy_server in its body, no seam
        "litellm.proxy.proxy_server.proxy_logging_obj", dependency
    ):
        with track_batch_accounting("not-recorded") as outcome:
            await ProxyDBLogger().async_log_success_event(
                kwargs={
                    "litellm_call_id": "not-recorded",
                    "call_type": "aretrieve_batch",
                    "model": "batch-model",
                    "stream": False,
                    "response_cost": 0.5,
                    "litellm_params": {
                        "metadata": {
                            "user_api_key": "sk-test",
                            "user_api_key_user_id": "user-1",
                            **reservation_metadata,
                        }
                    },
                },
                response_obj=None,
                start_time=_CALL_START,
                end_time=_CALL_START,
            )

    dependency.db_spend_update_writer.update_database.assert_awaited_once()
    assert outcome.retryable_failure is retryable


@pytest.mark.asyncio
async def test_batch_accounting_does_not_retry_after_settling_a_budget_reservation() -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import track_batch_accounting

    reservation: Final[dict[str, object]] = {"reserved_cost": 0.5, "entries": ()}
    dependency: Final = SimpleNamespace(failed_tracking_alert=AsyncMock())
    with patch("litellm.proxy.proxy_server.proxy_logging_obj", dependency):
        with track_batch_accounting("reserved") as outcome:
            await ProxyDBLogger().async_log_success_event(
                kwargs={
                    "litellm_call_id": "reserved",
                    "call_type": "aretrieve_batch",
                    "model": "batch-model",
                    "stream": False,
                    "response_cost": None,
                    "litellm_params": {"metadata": {"user_api_key_budget_reservation": reservation}},
                },
                response_obj=None,
                start_time=_CALL_START,
                end_time=_CALL_START,
            )
    assert reservation["finalized"] is True
    assert outcome.retryable_failure is False


def _answer_with_usage(status: str, total_tokens: int, error_code: str = "server_error") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": f"resp_{status}",
            "object": "response",
            "created_at": 1,
            "model": "gpt-4o-mini",
            "status": status,
            "error": {"code": error_code, "message": f"the provider failed with {error_code}"}
            if status == "failed"
            else None,
            "output": [],
            "usage": {"input_tokens": total_tokens - 4, "output_tokens": 4, "total_tokens": total_tokens},
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        },
    )


async def _answer_attempt(logging_obj: LiteLLMLoggingObj, answer: httpx.Response) -> object:
    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _request: answer))
    return await litellm.aresponses(
        model="openai/gpt-4o-mini", input="ping", api_key="fake-key", client=client, litellm_logging_obj=logging_obj
    )


@pytest.mark.asyncio
async def test_a_request_answered_after_failed_attempts_keeps_a_spend_row_for_every_billed_attempt():
    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[],
        stream=False,
        call_type="aresponses",
        start_time=datetime.now(),
        litellm_call_id="billed-attempts",
        function_id="billed-attempts",
    )
    raised: Final[list[Exception]] = []
    for error_code in ("server_error", "rate_limit_exceeded"):
        with pytest.raises(Exception) as failure:
            await _answer_attempt(logging_obj, _answer_with_usage("failed", 15, error_code))
        raised.append(failure.value)
    answer: Final = await _answer_attempt(logging_obj, _answer_with_usage("completed", 25))
    await asyncio.sleep(0)
    await GLOBAL_LOGGING_WORKER.flush()
    rows: Final[list[SpendLogsPayload]] = []

    async def write_spend(**values: object) -> bool:
        rows.append(
            get_logging_payload(values["kwargs"], values["completion_response"], datetime.now(), datetime.now())
        )
        return True

    logger: Final = ProxyDBLogger(spend_writer=lambda: SimpleNamespace(update_database=write_spend))
    with patch.object(logger, "_PROXY_track_cost_callback", AsyncMock()):
        await logger.async_log_success_event(logging_obj.model_call_details, answer, datetime.now(), datetime.now())

    assert [(row["status"], row["total_tokens"]) for row in rows] == [("failure", 15), ("failure", 15)]
    assert len({row["request_id"] for row in rows}) == 2
    assert [_error_information(row)["error_code"] for row in rows] == [
        StandardLoggingPayloadSetup.get_error_information(failure)["error_code"] for failure in raised
    ]
    assert logging_obj.model_call_details["standard_logging_object"]["total_tokens"] == 25


def _error_information(row: SpendLogsPayload) -> dict[str, object]:
    metadata: Final = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"]
    return metadata["error_information"]


async def _fail_every_attempt(
    attempts: tuple[tuple[str, int], ...],
) -> tuple[list[Exception], list[tuple[dict[str, object], str, int, float]]]:
    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[],
        stream=False,
        call_type="aresponses",
        start_time=datetime.now(),
        litellm_call_id="failed-attempts",
        function_id="failed-attempts",
    )
    raised: Final[list[Exception]] = []
    for error_code, total_tokens in attempts:
        with pytest.raises(Exception) as failure:
            await _answer_attempt(logging_obj, _answer_with_usage("failed", total_tokens, error_code))
        raised.append(failure.value)
    request_data: Final = {"litellm_call_id": "failed-attempts", "litellm_logging_obj": logging_obj, "metadata": {}}
    request_data.update(_failure_fields_to_lift(request_data))
    rows: Final[list[tuple[dict[str, object], str, int, float]]] = []

    async def write_spend(**values: object) -> bool:
        row: Final = get_logging_payload(
            values["kwargs"], values["completion_response"], datetime.now(), datetime.now()
        )
        rows.append((_error_information(row), row["request_id"], row["total_tokens"], values["response_cost"]))
        return True

    await ProxyDBLogger(spend_writer=lambda: SimpleNamespace(update_database=write_spend)).async_post_call_failure_hook(
        request_data=request_data, original_exception=raised[-1], user_api_key_dict=UserAPIKeyAuth(api_key="sk-key")
    )
    return raised, rows


@pytest.mark.asyncio
async def test_a_request_whose_every_attempt_failed_writes_each_billed_attempt_with_its_own_error():
    raised, rows = await _fail_every_attempt(
        (("server_error", 15), ("rate_limit_exceeded", 17), ("invalid_prompt", 19))
    )

    codes: Final = [StandardLoggingPayloadSetup.get_error_information(failure)["error_code"] for failure in raised]
    assert len(set(codes)) == 3
    assert [(info["error_code"], tokens) for info, _, tokens, _ in rows] == [
        (codes[2], 19),
        (codes[0], 15),
        (codes[1], 17),
    ]
    assert len({request_id for _, request_id, _, _ in rows}) == 3
    costs: Final = [cost for _, _, _, cost in rows]
    assert 0 < costs[1] < costs[2] < costs[0]


@pytest.mark.asyncio
async def test_no_billed_attempt_row_keeps_a_traceback_when_spend_log_tracebacks_are_suppressed(monkeypatch):
    monkeypatch.setenv("LITELLM_SUPPRESS_SPEND_LOG_TRACEBACKS", "true")
    original_level: Final = verbose_proxy_logger.level
    verbose_proxy_logger.setLevel(logging.INFO)
    try:
        _, rows = await _fail_every_attempt((("server_error", 15), ("invalid_prompt", 19)))
    finally:
        verbose_proxy_logger.setLevel(original_level)

    assert len(rows) == 2
    assert [info.get("traceback") for info, _, _, _ in rows] == [None, None]
    assert all("traceback" not in info for info, _, _, _ in rows)


@pytest.mark.asyncio
async def test_an_estimated_earlier_timeout_keeps_its_timeout_when_the_request_ends_in_another_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    from fastapi import HTTPException

    from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import _billed_earlier_attempts

    monkeypatch.delenv("STORE_PROMPTS_IN_SPEND_LOGS", raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": True})

    usage: Final = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)
    timeout: Final = litellm.Timeout("Request timed out.", model="gpt-4.1", llm_provider="openai")
    record: Final = {
        "deployment_id": "dep-a",
        "exception_type": "Timeout",
        "exception_string": str(timeout),
        "read_timeout": True,
    }
    attempts: Final = _billed_earlier_attempts(
        model_call_details={"model": "gpt-4.1", "custom_llm_provider": "openai"},
        litellm_params={
            "metadata": {
                "attempted_retries": 1,
                "previous_models": ({**record, "attempted_retries": 0}, {**record, "attempted_retries": 1}),
            }
        },
        estimated_usage=usage,
        base_model=None,
        deployment_id="dep-a",
    )
    final_failure: Final = HTTPException(status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail="client left")
    rows: Final[list[dict[str, object]]] = []

    async def write_spend(**values: object) -> bool:
        rows.append(values["kwargs"]["litellm_params"]["metadata"]["error_information"])
        return True

    await ProxyDBLogger(spend_writer=lambda: SimpleNamespace(update_database=write_spend)).async_post_call_failure_hook(
        request_data={
            "model": "gpt-4.1",
            "litellm_call_id": "call-1",
            "metadata": {},
            "combined_usage_object": usage,
            "response_cost": 0.5,
            "billed_failed_attempts": attempts,
        },
        original_exception=final_failure,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-key"),
    )

    expected: Final = [StandardLoggingPayloadSetup.get_error_information(e) for e in (final_failure, timeout)]
    assert expected[0]["error_code"] != expected[1]["error_code"]
    assert [(row["error_code"], row["error_class"], row["error_message"]) for row in rows] == [
        (info["error_code"], info["error_class"], info["error_message"]) for info in expected
    ]


_RETRIED_API_BASE: Final = "http://retried-after-a-timeout.test/v1"
_RETRIED_CALL_ID: Final = "retried-after-a-timeout"


def _chat_answer() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-retried",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4.1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
        },
    )


def _deployment(group: str, deployment_id: str) -> dict[str, object]:
    return {
        "model_name": group,
        "litellm_params": {"model": "openai/gpt-4.1", "api_key": "fake", "api_base": _RETRIED_API_BASE, "max_retries": 0},
        "model_info": {"id": deployment_id},
    }


def _retrying_router(num_retries: int) -> litellm.Router:
    return litellm.Router(model_list=[_deployment("retried", "dep-retried")], num_retries=num_retries, retry_after=0)


def _falling_back_router(num_retries: int) -> litellm.Router:
    return litellm.Router(
        model_list=[_deployment("retried", "dep-retried"), _deployment("backup", "dep-backup")],
        fallbacks=[{"retried": ["backup"]}],
        num_retries=num_retries,
        retry_after=0,
    )


async def _spend_rows(
    router: litellm.Router, provider_replies: tuple[httpx.Response | httpx.TimeoutException, ...]
) -> tuple[tuple[str, float], ...]:
    """The ``(request id, cost)`` of every spend row a proxy request writes when ``router`` serves it and the
    provider gives ``provider_replies`` to its attempts in order."""
    import respx

    from litellm.proxy.utils import _provider_billed_the_failure

    logging_obj: Final = LiteLLMLoggingObj(
        model="retried",
        messages=[{"role": "user", "content": "ping"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id=_RETRIED_CALL_ID,
        function_id=_RETRIED_CALL_ID,
    )
    with (
        patch(  # test-quality-ok: callback imports proxy_logging_obj off proxy_server in its body, no seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as proxy_logging,
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ),
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ),
        respx.mock(assert_all_called=True) as provider,
    ):
        proxy_logging.db_spend_update_writer.update_database = AsyncMock(return_value=True)
        proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()
        provider.post(f"{_RETRIED_API_BASE}/chat/completions").mock(side_effect=provider_replies)
        logger: Final = ProxyDBLogger(spend_writer=lambda: proxy_logging.db_spend_update_writer)
        metadata: Final = {"user_api_key": "hashed-key", "user_api_key_user_id": "u1"}
        try:
            answer: Final = await router.acompletion(
                model="retried",
                messages=[{"role": "user", "content": "ping"}],
                metadata=metadata,
                litellm_call_id=_RETRIED_CALL_ID,
                litellm_logging_obj=logging_obj,
            )
        except litellm.Timeout as failure:
            request_data: Final = {"litellm_call_id": _RETRIED_CALL_ID, "litellm_logging_obj": logging_obj}
            lifted: Final = _failure_fields_to_lift(request_data, provider_billed=_provider_billed_the_failure(failure))
            await logger.async_post_call_failure_hook(
                request_data={**request_data, **lifted, "metadata": dict(metadata)},
                original_exception=failure,
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", user_id="u1"),
            )
        else:
            await logger.async_log_success_event(logging_obj.model_call_details, answer, datetime.now(), datetime.now())
        return tuple(
            (call.kwargs["kwargs"]["litellm_call_id"], call.kwargs["response_cost"])
            for call in proxy_logging.db_spend_update_writer.update_database.await_args_list
        )


def _request_ids(rows: tuple[tuple[str, float], ...]) -> list[str]:
    return sorted(request_id for request_id, _ in rows)


def _attempt_rows(count: int) -> list[str]:
    return [f"{_RETRIED_CALL_ID}-attempt-{n}" for n in range(count)]


def _read_timeouts(group: str, count: int) -> tuple[httpx.ReadTimeout, ...]:
    return tuple(httpx.ReadTimeout(f"{group} attempt {n} timed out") for n in range(count))


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("earlier_timeouts", [1, 5], ids=["one-earlier-timeout", "more-than-the-breadcrumb-limit"])
async def test_each_earlier_timed_out_attempt_is_billed_the_same_whether_the_retry_answers_or_times_out(
    earlier_timeouts: int,
):
    """The router retried a call whose earlier attempts timed out reading the answer. The provider accepted
    each of those prompts either way, so their spend rows must not depend on how the last retry ended."""
    timeouts: Final = _read_timeouts("retried", earlier_timeouts)
    timed_out: Final = await _spend_rows(
        _retrying_router(earlier_timeouts), (*timeouts, httpx.ReadTimeout("the last retry timed out too"))
    )
    answered: Final = await _spend_rows(_retrying_router(earlier_timeouts), (*timeouts, _chat_answer()))

    earlier_attempts: Final = _attempt_rows(earlier_timeouts)
    assert _request_ids(timed_out) == sorted([_RETRIED_CALL_ID, *earlier_attempts])
    assert _request_ids(answered) == sorted([_RETRIED_CALL_ID, *earlier_attempts])
    timed_out_costs: Final = dict(timed_out)
    assert all(timed_out_costs[attempt] > 0 for attempt in earlier_attempts)
    assert [dict(answered)[attempt] for attempt in earlier_attempts] == pytest.approx(
        [timed_out_costs[attempt] for attempt in earlier_attempts]
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_an_earlier_attempt_that_never_connected_is_not_billed_when_the_retry_answers():
    rows: Final = await _spend_rows(
        _retrying_router(1), (httpx.ConnectTimeout("the first attempt never connected"), _chat_answer())
    )

    assert _request_ids(rows) == [_RETRIED_CALL_ID]


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_a_timed_out_attempt_stays_billed_after_more_failed_retries_than_the_breadcrumb_limit():
    never_connected: Final = tuple(httpx.ConnectTimeout(f"retry {n} never connected") for n in range(1, 5))
    rows: Final = await _spend_rows(
        _retrying_router(5), (httpx.ReadTimeout("the first attempt timed out"), *never_connected, _chat_answer())
    )

    assert _request_ids(rows) == [_RETRIED_CALL_ID, *_attempt_rows(1)]
    assert dict(rows)[f"{_RETRIED_CALL_ID}-attempt-0"] > 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_a_retry_that_never_connected_is_not_billed_when_a_fallback_answers():
    first_attempt: Final = httpx.ReadTimeout("the first attempt timed out")
    rows: Final = await _spend_rows(
        _falling_back_router(1), (first_attempt, httpx.ConnectTimeout("the retry never connected"), _chat_answer())
    )

    assert _request_ids(rows) == [_RETRIED_CALL_ID, *_attempt_rows(1)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("status", [408, 504, 500])
@pytest.mark.parametrize("hop", ["retry", "fallback"])
async def test_an_error_answer_between_read_timeouts_is_not_billed_as_a_read_timeout(status: int, hop: str) -> None:
    answer: Final = httpx.Response(status, json={"error": {"message": "the provider answered with an error"}})
    first: Final = httpx.ReadTimeout("the first attempt timed out")
    last: Final = httpx.ReadTimeout("the last attempt timed out")
    rows: Final = await (
        _spend_rows(_retrying_router(2), (first, answer, last))
        if hop == "retry"
        else _spend_rows(_falling_back_router(1), (first, httpx.ReadTimeout("the retry timed out"), answer, last))
    )

    timed_out_before_the_last: Final = 1 if hop == "retry" else 2
    assert _request_ids(rows) == sorted([_RETRIED_CALL_ID, *_attempt_rows(timed_out_before_the_last)])


def _chained_fallback_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            _deployment("retried", "dep-retried"),
            _deployment("backup", "dep-backup"),
            _deployment("third", "dep-third"),
        ],
        fallbacks=[{"retried": ["backup"]}, {"backup": ["third"]}],
        num_retries=0,
        retry_after=0,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("status", [408, 504, 500])
async def test_an_error_answer_from_a_fallback_is_not_billed_as_the_read_timeout_before_it(status: int) -> None:
    answer: Final = httpx.Response(status, json={"error": {"message": "the provider answered with an error"}})
    rows: Final = await _spend_rows(
        _chained_fallback_router(), (httpx.ReadTimeout("the first group timed out"), answer, _chat_answer())
    )

    assert _request_ids(rows) == sorted([_RETRIED_CALL_ID, *_attempt_rows(1)])


def _fallback_reply(kind: str) -> httpx.Response | httpx.TimeoutException:
    replies: Final = {
        "read timeout": httpx.ReadTimeout("the attempt timed out reading the answer"),
        "connect timeout": httpx.ConnectTimeout("the attempt never connected"),
        "408": httpx.Response(408, json={"error": {"message": "the provider answered 408"}}),
        "answer": _chat_answer(),
    }
    return replies[kind]


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(
    ("first", "last"), [("read timeout", "408"), ("408", "read timeout"), ("connect timeout", "408")]
)
async def test_a_fallback_without_retries_bills_its_final_attempt_by_its_own_error(first: str, last: str) -> None:
    rows: Final = await _spend_rows(_falling_back_router(0), (_fallback_reply(first), _fallback_reply(last)))

    assert _request_ids(rows) == sorted([_RETRIED_CALL_ID, *_attempt_rows(int(first == "read timeout"))])
    assert (dict(rows)[_RETRIED_CALL_ID] > 0) is (last == "read timeout")


def _same_deployment_fallback_router(num_retries: int, reached_by: str) -> litellm.Router:
    model_lists: Final = {
        "alias": [_deployment("retried", "dep-retried")],
        "shared id": [_deployment("retried", "dep-shared"), _deployment("backup", "dep-shared")],
    }
    return litellm.Router(
        model_list=model_lists[reached_by],
        model_group_alias={"backup": "retried"} if reached_by == "alias" else {},
        fallbacks=[{"retried": ["backup"]}],
        num_retries=num_retries,
        retry_after=0,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("reached_by", ["alias", "shared id"])
@pytest.mark.parametrize(
    ("num_retries", "replies"),
    [
        (1, ("read timeout", "408", "408", "read timeout")),
        (0, ("408", "read timeout")),
        (0, ("read timeout", "read timeout")),
        (0, ("read timeout", "408")),
    ],
)
async def test_a_fallback_to_the_same_deployment_bills_each_attempt_by_its_own_error(
    reached_by: str, num_retries: int, replies: tuple[str, ...]
) -> None:
    """A fallback group can reach the deployment the request just left, through an alias or a shared deployment
    id, so its attempts repeat the earlier group's deployment and retry counts. Every attempt that timed out
    reading the answer is still billed once, and the final row by the final attempt's own error."""
    rows: Final = await _spend_rows(
        _same_deployment_fallback_router(num_retries, reached_by), tuple(map(_fallback_reply, replies))
    )

    assert _request_ids(rows) == sorted([_RETRIED_CALL_ID, *_attempt_rows(replies[:-1].count("read timeout"))])
    assert (dict(rows)[_RETRIED_CALL_ID] > 0) is (replies[-1] == "read timeout")


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("reached_by", ["alias", "shared id"])
async def test_a_fallback_to_the_same_deployment_that_answers_bills_each_earlier_read_timeout(reached_by: str) -> None:
    replies: Final = ("read timeout", "408", "read timeout", "answer")
    rows: Final = await _spend_rows(
        _same_deployment_fallback_router(1, reached_by), tuple(map(_fallback_reply, replies))
    )

    assert _request_ids(rows) == sorted([_RETRIED_CALL_ID, *_attempt_rows(2)])


def _unpriced_router() -> litellm.Router:
    litellm_params: Final = {
        "model": "openai/model-without-a-price",
        "api_key": "fake",
        "api_base": _RETRIED_API_BASE,
        "max_retries": 0,
    }
    unpriced: Final = {**_deployment("retried", "dep-unpriced"), "litellm_params": litellm_params}
    return litellm.Router(model_list=[unpriced], num_retries=1, retry_after=0)


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_a_billed_failure_on_a_model_without_a_price_is_written_unpriced_not_free():
    """The provider billed both read-timed-out attempts of a request whose model has no price, so neither
    row may read as a free call."""
    rows: Final = await _spend_rows(
        _unpriced_router(),
        (httpx.ReadTimeout("the first attempt timed out"), httpx.ReadTimeout("the retry timed out")),
    )

    assert rows == ((_RETRIED_CALL_ID, None), (f"{_RETRIED_CALL_ID}-attempt-0", None))


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_an_earlier_timed_out_attempt_on_a_model_without_a_price_is_written_unpriced_when_the_retry_answers():
    rows: Final = await _spend_rows(
        _unpriced_router(), (httpx.ReadTimeout("the first attempt timed out"), _chat_answer())
    )

    assert dict(rows)[f"{_RETRIED_CALL_ID}-attempt-0"] is None


def _rated_router(deployment_id: str, model: str, rates: dict[str, float]) -> litellm.Router:
    litellm_params: Final = {
        "model": model,
        "api_key": "fake",
        "api_base": _RETRIED_API_BASE,
        "max_retries": 0,
        **rates,
    }
    rated: Final = {**_deployment("retried", deployment_id), "litellm_params": litellm_params}
    return litellm.Router(model_list=[rated], num_retries=1, retry_after=0)


_TWO_READ_TIMEOUTS: Final = (httpx.ReadTimeout("the first attempt timed out"), httpx.ReadTimeout("the retry timed out"))
_UNPRICED_ROWS: Final = ((_RETRIED_CALL_ID, None), (f"{_RETRIED_CALL_ID}-attempt-0", None))


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_a_billed_failure_on_a_deployment_that_prices_only_its_output_is_written_unpriced_not_free():
    rows: Final = await _spend_rows(
        _rated_router("dep-output-rate-only", "openai/model-without-a-price", {"output_cost_per_token": 2e-06}),
        _TWO_READ_TIMEOUTS,
    )

    assert rows == _UNPRICED_ROWS


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("input_rate", [0.0, 1e-06], ids=["explicit-zero-input", "explicit-input"])
async def test_a_billed_failure_on_a_deployment_that_registers_an_input_rate_is_priced_at_it(input_rate: float):
    rows: Final = await _spend_rows(
        _rated_router(
            f"dep-input-rate-{input_rate}",
            "openai/model-without-a-price",
            {"input_cost_per_token": input_rate, "output_cost_per_token": 2e-06},
        ),
        _TWO_READ_TIMEOUTS,
    )

    costs: Final = [cost for _, cost in rows]
    assert [request_id for request_id, _ in rows] == [_RETRIED_CALL_ID, f"{_RETRIED_CALL_ID}-attempt-0"]
    assert None not in costs
    assert costs[0] == costs[1]
    assert (costs[0] > 0) == (input_rate > 0)


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(
    "overrides",
    [{"output_cost_per_token": 2e-06}, {"input_cost_per_token_batches": 1e-06, "output_cost_per_token": 2e-06}],
    ids=["output-only", "batch-input-and-output"],
)
async def test_a_billed_failure_on_a_deployment_that_leaves_out_its_ordinary_input_rate_keeps_the_published_one(
    overrides: dict[str, float],
):
    published_input_rate: Final = litellm.model_cost["gpt-4.1"]["input_cost_per_token"]
    left_out: Final = await _spend_rows(
        _rated_router(f"dep-leaves-out-input-{len(overrides)}", "openai/gpt-4.1", overrides), _TWO_READ_TIMEOUTS
    )
    declared: Final = await _spend_rows(
        _rated_router(
            "dep-published-input-declared",
            "openai/model-without-a-price",
            {"input_cost_per_token": published_input_rate, "output_cost_per_token": 2e-06},
        ),
        _TWO_READ_TIMEOUTS,
    )

    assert [request_id for request_id, _ in left_out] == [request_id for request_id, _ in declared]
    assert all(cost is not None and cost > 0 for _, cost in left_out)
    assert [cost for _, cost in left_out] == pytest.approx([cost for _, cost in declared])


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize(
    "published_rates",
    [{"input_cost_per_token": 0.0, "output_cost_per_token": 1e-06}, {"output_cost_per_token": 1e-06}],
    ids=["published-zero-input", "no-published-input"],
)
async def test_a_batch_input_rate_leaves_a_billed_failure_priced_as_the_published_entry_prices_it(
    monkeypatch: pytest.MonkeyPatch, published_rates: dict[str, float]
):
    from litellm.utils import _invalidate_model_cost_lowercase_map

    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost})
    _invalidate_model_cost_lowercase_map()
    litellm.register_model(
        {"openai/catalog-priced-backend": {**published_rates, "litellm_provider": "openai", "mode": "chat"}}
    )
    try:
        batch_input_only: Final = await _spend_rows(
            _rated_router(
                "dep-catalog-batch-input-only",
                "openai/catalog-priced-backend",
                {"input_cost_per_token_batches": 1e-06, "output_cost_per_token": 2e-06},
            ),
            _TWO_READ_TIMEOUTS,
        )
        registers_nothing: Final = await _spend_rows(
            _rated_router("dep-catalog-registers-nothing", "openai/catalog-priced-backend", {}), _TWO_READ_TIMEOUTS
        )
    finally:
        _invalidate_model_cost_lowercase_map()

    expected_cost: Final = 0.0 if "input_cost_per_token" in published_rates else None
    assert [cost for _, cost in (*batch_input_only, *registers_nothing)] == [expected_cost] * 4
    assert batch_input_only == registers_nothing


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_a_failed_request_bills_each_attempt_that_timed_out_reading_and_no_attempt_that_never_connected():
    """A connect timeout never reached the provider and a read timeout did, whichever of the two attempts of a
    failed request each one ended."""
    earlier_attempt: Final = f"{_RETRIED_CALL_ID}-attempt-0"
    connect_then_read: Final = dict(
        await _spend_rows(
            _retrying_router(1),
            (httpx.ConnectTimeout("the first attempt never connected"), httpx.ReadTimeout("the retry timed out")),
        )
    )
    read_then_connect: Final = dict(
        await _spend_rows(
            _retrying_router(1),
            (httpx.ReadTimeout("the first attempt timed out"), httpx.ConnectTimeout("the retry never connected")),
        )
    )

    assert sorted(connect_then_read) == [_RETRIED_CALL_ID]
    assert connect_then_read[_RETRIED_CALL_ID] > 0
    assert sorted(read_then_connect) == [_RETRIED_CALL_ID, earlier_attempt]
    assert read_then_connect[_RETRIED_CALL_ID] == 0
    assert read_then_connect[earlier_attempt] == pytest.approx(connect_then_read[_RETRIED_CALL_ID])


def _failed_responses_answer(error_code: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_failed",
            "object": "response",
            "created_at": 1,
            "model": "gpt-4.1",
            "status": "failed",
            "error": {"code": error_code, "message": "the provider failed"},
            "output": [],
            "usage": {"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        },
    )


async def _failed_responses_request_rows(
    num_retries: int, provider_replies: tuple[httpx.Response | httpx.TimeoutException, ...]
) -> tuple[tuple[str, int | None], ...]:
    """The ``(request id, total tokens)`` of every spend row a proxy Responses request writes when the router
    retries it ``num_retries`` times, the provider gives ``provider_replies`` in order and the request fails."""
    import respx

    from litellm.proxy.utils import _provider_billed_the_failure

    router: Final = _retrying_router(num_retries)
    logging_obj: Final = LiteLLMLoggingObj(
        model="retried",
        messages="ping",
        stream=False,
        call_type="aresponses",
        start_time=datetime.now(),
        litellm_call_id=_RETRIED_CALL_ID,
        function_id=_RETRIED_CALL_ID,
    )
    with respx.mock(assert_all_called=True) as provider:
        provider.post(f"{_RETRIED_API_BASE}/responses").mock(side_effect=provider_replies)
        with pytest.raises(litellm.Timeout) as failure:
            await router.aresponses(
                model="retried", input="ping", litellm_call_id=_RETRIED_CALL_ID, litellm_logging_obj=logging_obj
            )
    request_data: Final = {
        "model": "retried",
        "input": "ping",
        "litellm_call_id": _RETRIED_CALL_ID,
        "litellm_logging_obj": logging_obj,
    }
    lifted: Final = _failure_fields_to_lift(request_data, provider_billed=_provider_billed_the_failure(failure.value))
    update_database: Final = AsyncMock(return_value=True)
    logger: Final = ProxyDBLogger(spend_writer=lambda: SimpleNamespace(update_database=update_database))
    await logger.async_post_call_failure_hook(
        request_data={**request_data, **lifted, "metadata": {}},
        original_exception=failure.value,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", user_id="u1"),
    )
    rows: Final = tuple(call.kwargs["kwargs"] for call in update_database.await_args_list)
    usages: Final = tuple(row.get("combined_usage_object") for row in rows)
    return tuple(
        (row["litellm_call_id"], usage.total_tokens if isinstance(usage, Usage) else None)
        for row, usage in zip(rows, usages, strict=True)
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
async def test_a_failed_answer_mapped_to_a_timeout_is_billed_once_from_its_own_usage():
    """A failed Responses answer whose error maps to litellm.Timeout already bills the usage the provider
    reported under its own row, so the failure path must not also bill it from a prompt estimate."""
    rows: Final = await _failed_responses_request_rows(
        1, (_failed_responses_answer("vector_store_timeout"), httpx.ReadTimeout("the retry timed out"))
    )

    assert [request_id for request_id, _ in rows] == [_RETRIED_CALL_ID, f"{_RETRIED_CALL_ID}-attempt-0"]
    assert rows[1][1] == 15


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("error_code", ["server_error", "vector_store_timeout"])
async def test_an_earlier_read_timeout_is_billed_next_to_another_attempts_reported_usage(error_code: str) -> None:
    rows: Final = await _failed_responses_request_rows(
        2,
        (
            httpx.ReadTimeout("the first attempt timed out"),
            _failed_responses_answer(error_code),
            httpx.ReadTimeout("the last attempt timed out"),
        ),
    )

    assert [request_id for request_id, _ in rows] == [
        _RETRIED_CALL_ID,
        f"{_RETRIED_CALL_ID}-attempt-0",
        f"{_RETRIED_CALL_ID}-attempt-1",
    ]
    assert rows[2][1] == 15


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.parametrize("num_retries", [0, 1])
async def test_each_attempt_that_timed_out_before_a_fallback_answered_is_billed_once(num_retries: int):
    timeouts: Final = _read_timeouts("retried", num_retries + 1)
    all_timed_out: Final = await _spend_rows(
        _falling_back_router(num_retries), (*timeouts, *_read_timeouts("backup", num_retries + 1))
    )
    answered: Final = await _spend_rows(_falling_back_router(num_retries), (*timeouts, _chat_answer()))

    earlier_attempts: Final = _attempt_rows(num_retries + 1)
    assert _request_ids(all_timed_out) == sorted([_RETRIED_CALL_ID, *_attempt_rows(2 * num_retries + 1)])
    assert _request_ids(answered) == sorted([_RETRIED_CALL_ID, *earlier_attempts])
    assert [dict(answered)[row] for row in earlier_attempts] == pytest.approx(
        [dict(all_timed_out)[row] for row in earlier_attempts]
    )


def test_an_earlier_timeout_on_another_provider_keeps_its_own_provider_and_status_after_a_fallback():
    from litellm.proxy.utils import _billed_earlier_attempts

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "claude",
                "litellm_params": {"model": "anthropic/claude-3-5-haiku-20241022", "api_key": "sk-fake"},
                "model_info": {"id": "dep-anthropic"},
            },
            {
                "model_name": "gpt",
                "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-fake"},
                "model_info": {"id": "dep-openai"},
            },
        ]
    )
    earlier_timeout: Final = litellm.Timeout(
        "Gateway timed out.", model="claude-3-5-haiku-20241022", llm_provider="anthropic", exception_status_code=504
    )
    earlier_timeout.__cause__ = httpx.ReadTimeout("the anthropic attempt timed out reading the answer")
    final_timeout: Final = litellm.Timeout("Request timed out.", model="gpt-4.1", llm_provider="openai")
    after_first_hop: Final = router.log_retry(
        kwargs={
            "model": "claude",
            "metadata": {
                "model_info": {"id": "dep-anthropic"},
                "deployment": "anthropic/claude-3-5-haiku-20241022",
                "attempted_retries": 0,
            },
        },
        e=earlier_timeout,
    )
    after_fallback: Final = router.log_retry(
        kwargs={
            "model": "gpt",
            "metadata": {
                **after_first_hop["metadata"],
                "model_info": {"id": "dep-openai"},
                "deployment": "openai/gpt-4.1",
                "attempted_retries": 0,
            },
        },
        e=final_timeout,
    )

    attempts: Final = _billed_earlier_attempts(
        model_call_details={"model": "gpt-4.1", "custom_llm_provider": "openai"},
        litellm_params={"metadata": after_fallback["metadata"]},
        estimated_usage=litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24),
        base_model=None,
        deployment_id="dep-openai",
    )

    def logged(failure: Exception) -> tuple[object, ...]:
        info: Final = StandardLoggingPayloadSetup.get_error_information(failure)
        return info["error_code"], info["error_class"], info["llm_provider"], info["error_message"]

    assert logged(earlier_timeout)[:3:2] != logged(final_timeout)[:3:2]
    assert [logged(attempt.exception) for attempt in attempts] == [logged(earlier_timeout)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "shared_id"),
    [
        pytest.param("proxy-logging", "msg_opening", id="proxy-logging-first-attempt-logged-last"),
        pytest.param("proxy-logging", "call-own", id="proxy-logging-failure-logged-last"),
        pytest.param("hook-with-lifted-payload", "msg_opening", id="hook-without-the-logging-object"),
        pytest.param("hook-with-logging-object", "msg_opening", id="hook-with-the-logging-object"),
    ],
)
async def test_a_router_failure_row_takes_its_own_call_id_whichever_attempt_logged_last(
    monkeypatch: pytest.MonkeyPatch, route: str, shared_id: str
) -> None:
    """
    The logging object a routed request's attempts share holds the payload of whichever attempt logged last. The
    router's failure row takes the request's own call id either way, so it never shares request_id, the spend log's
    primary key, with the first attempt's row, keyed by that attempt's response id. The proxy lifts that payload onto
    the request and pops the logging object before the failure hooks run, so the row is keyed where it is built
    """
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_spend_logs_id
    from litellm.proxy.utils import ProxyLogging

    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock()
    shared_payload: Final = {"id": shared_id, "metadata": {}}
    logging_obj: Final = MagicMock()
    logging_obj.model_call_details = {"standard_logging_object": shared_payload}
    logging_obj.litellm_call_id = "call-own"
    attached: Final = (
        {"standard_logging_object": shared_payload}
        if route == "hook-with-lifted-payload"
        else {"litellm_logging_obj": logging_obj}
    )
    request_data: Final = {
        "model": "claude",
        "litellm_call_id": "call-own",
        "metadata": {},
        "litellm_params": {},
        **attached,
    }
    db_logger: Final = ProxyDBLogger(spend_writer=lambda: writer)
    failure: Final = Exception("the fallback answered 401")
    user: Final = UserAPIKeyAuth(api_key="test_api_key")

    if route == "proxy-logging":
        monkeypatch.setattr(litellm, "callbacks", [db_logger])
        ProxyLogging._callback_capabilities_cache.clear()
        proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alert_types = []
        with patch.object(proxy_logging, "update_request_status", new=AsyncMock()):
            await proxy_logging.post_call_failure_hook(
                request_data=request_data, original_exception=failure, user_api_key_dict=user
            )
    else:
        await db_logger.async_post_call_failure_hook(
            request_data=request_data, original_exception=failure, user_api_key_dict=user
        )

    written: Final = writer.update_database.call_args.kwargs
    assert get_spend_logs_id("acompletion", {}, written["kwargs"]) == "call-own"
    assert shared_payload["id"] == shared_id


def _anthropic_sse(event: str, payload: dict[str, object]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode()


_ROUTED_OPENING: Final = _anthropic_sse(
    "message_start",
    {
        "type": "message_start",
        "message": {
            "id": "msg_opening",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 1},
        },
    },
) + _anthropic_sse("ping", {"type": "ping"})
_ROUTED_OVERLOADED: Final = _anthropic_sse(
    "error", {"type": "error", "error": {"type": "overloaded_error", "message": "the deployment is overloaded"}}
)


class _RoutedSpendRows:
    """Stands in for the spend writer of both the success path and the request failure hook: each row it was handed"""

    def __init__(self) -> None:
        self.rows: tuple[SpendLogsPayload, ...] = ()

    async def update_database(
        self,
        *,
        kwargs: dict[str, object],
        completion_response: object,
        start_time: datetime,
        end_time: datetime,
        **_: object,
    ) -> bool:
        row: Final = get_logging_payload(
            kwargs=kwargs, response_obj=completion_response, start_time=start_time, end_time=end_time
        )
        self.rows = (*self.rows, row)
        return True


async def _routed_messages_rows(
    monkeypatch: pytest.MonkeyPatch, fallback_status: int | None
) -> tuple[tuple[object, ...], ...]:
    """
    The spend rows of one streamed /v1/messages call routed to a deployment whose stream is message_start then an
    overloaded error frame, with Anthropic stood in at the HTTP transport, and, where `fallback_status` is set, a
    fallback model group whose deployment answers that status before any stream
    """
    from litellm.caching.dual_cache import DualCache
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.llms.custom_httpx import llm_http_handler
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy import proxy_server
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.hooks.proxy_track_cost_callback import _ProxyDBLogger
    from litellm.proxy.utils import ProxyLogging
    from litellm.router import Router

    def anthropic(request: httpx.Request) -> httpx.Response:
        if request.url.host.startswith("recovery") and fallback_status is not None:
            return httpx.Response(
                fallback_status,
                json={"type": "error", "error": {"type": "authentication_error", "message": "answered"}},
                request=request,
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_ROUTED_OPENING + _ROUTED_OVERLOADED,
            request=request,
        )

    def deployment(name: str, group: str) -> dict[str, object]:
        return {
            "model_name": group,
            "litellm_params": {
                "model": "anthropic/claude-sonnet-4-5",
                "api_key": "test-key",
                "api_base": f"http://{name}.anthropic.test",
            },
            "model_info": {"id": name},
        }

    rows: Final = _RoutedSpendRows()
    monkeypatch.setattr(litellm, "callbacks", [_ProxyDBLogger(spend_writer=lambda: rows)])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        vars(proxy_server.proxy_logging_obj.db_spend_update_writer), "update_database", rows.update_database
    )
    router: Final = Router(
        model_list=[
            deployment("hdo", "claude"),
            *((deployment("recovery", "claude-fallback"),) if fallback_status is not None else ()),
        ],
        num_retries=0,
        **({"fallbacks": [{"claude": ["claude-fallback"]}]} if fallback_status is not None else {}),
    )
    logging_obj, request_data = litellm.utils.function_setup(
        original_function="anthropic_messages",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="claude",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16,
        stream=True,
        litellm_call_id="call-routed",
        litellm_metadata={"user_api_key": "sk-test-routed", "user_api_key_user_id": "routed-user"},
    )
    request_data["litellm_logging_obj"] = logging_obj
    user: Final = UserAPIKeyAuth(api_key="sk-test-routed")
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    with patch.object(
        llm_http_handler,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
    ):
        try:
            stream: Final = await router.aanthropic_messages(**request_data)
        except Exception as failure:  # noqa: BLE001  # the proxy hands any routed failure to its failure hook
            await proxy_logging.post_call_failure_hook(
                request_data=request_data, original_exception=failure, user_api_key_dict=user
            )
        else:
            ProxyBaseLLMRequestProcessing(request_data)._arm_detached_stream_failure_hook(
                logging_obj=logging_obj, user_api_key_dict=user, proxy_logging_obj=proxy_logging
            )
            async for _ in ProxyBaseLLMRequestProcessing.async_sse_data_generator(
                response=stream, user_api_key_dict=user, request_data=request_data, proxy_logging_obj=proxy_logging
            ):
                pass
        await GLOBAL_LOGGING_WORKER.flush()
    return tuple(
        (row["request_id"], row["prompt_tokens"], row["completion_tokens"], row["total_tokens"], row["spend"])
        + (json.loads(row["metadata"]).get("usage_source"),)
        for row in rows.rows
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_status", [None, 401], ids=["no-fallback", "fallback-fails-before-its-stream"])
async def test_a_routed_messages_stream_that_served_no_content_reads_as_its_provider_reported(
    monkeypatch: pytest.MonkeyPatch, fallback_status: int | None
) -> None:
    """
    A routed /v1/messages stream whose message_start reported the input and which ended on an error frame before any
    content served no answer, so its row bills what the provider reported, labelled `provider`: 10/1/11 at that
    price. With no fallback that row is the request's one failure row, under its call id. A fallback that fails before
    its stream writes the router's own failure row under the call id, and the served attempt's row moves to its own
    -attempt-0 id beside it, so no two rows share a request_id
    """
    rows: Final = await _routed_messages_rows(monkeypatch, fallback_status)

    rates: Final = litellm.model_cost["claude-sonnet-4-5"]
    served_id: Final = "call-routed" if fallback_status is None else "call-routed-attempt-0"
    served: Final = next(row for row in rows if row[0] == served_id)
    assert served[1:4] == (10, 1, 11)
    assert served[4] == pytest.approx(10 * rates["input_cost_per_token"] + rates["output_cost_per_token"])
    assert served[5] == "provider"
    assert len({row[0] for row in rows}) == len(rows)
    router_failures: Final = tuple(row for row in rows if row[0] != served_id)
    assert [(row[0], row[2], row[4], row[5]) for row in router_failures] == (
        [] if fallback_status is None else [("call-routed", 0, 0, "estimated")]
    )


class _ProviderStopsAnswering(httpx.AsyncByteStream, httpx.SyncByteStream):
    """A provider stream that sends `frames` after its 200 and then fails with `failure`"""

    def __init__(self, frames: tuple[bytes, ...], failure: type[httpx.TransportError]) -> None:
        self._frames: Final = frames
        self._failure: Final = failure

    def __iter__(self) -> Iterator[bytes]:
        yield from self._frames
        raise self._failure("the provider sent nothing more")

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for frame in self._frames:
            yield frame
        raise self._failure("the provider sent nothing more")


def _chat_sse_chunk(choices: list[object], usage: dict[str, int] | None = None) -> bytes:
    chunk: Final = {"id": "chatcmpl-a", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4.1"}
    return f"data: {json.dumps({**chunk, 'choices': choices, **({'usage': usage} if usage else {})})}\n\n".encode()


_CHAT_PROMPT_ONLY: Final = _chat_sse_chunk([], {"prompt_tokens": 40, "completion_tokens": 0, "total_tokens": 40})
_CHAT_FALLBACK_ANSWER: Final = (
    _chat_sse_chunk([{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}])
    + _chat_sse_chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}])
    + _chat_sse_chunk([], {"prompt_tokens": 7, "completion_tokens": 1, "total_tokens": 8})
    + b"data: [DONE]\n\n"
)
_MESSAGES_FALLBACK_ANSWER: Final = (
    _anthropic_sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_fallback",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 7, "output_tokens": 1},
            },
        },
    )
    + _anthropic_sse(
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    )
    + _anthropic_sse(
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
    )
    + _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": 0})
    + _anthropic_sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 1},
        },
    )
    + _anthropic_sse("message_stop", {"type": "message_stop"})
)
_STREAM_PROMPT: Final = "say hello"
_SSE_HEADERS: Final = {"content-type": "text/event-stream"}


def _stream_router(
    model: str, provider_host: str, with_fallback: bool, backup_model: str | None = None
) -> litellm.Router:
    deployment_models: Final = {"primary": model, "backup": backup_model or model}
    return litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": deployment_model,
                    "api_key": "test-key",
                    "api_base": f"http://{name}.{provider_host}",
                },
                "model_info": {"id": f"dep-{name}"},
            }
            for name, deployment_model in deployment_models.items()
        ],
        num_retries=0,
        **({"fallbacks": [{"primary": ["backup"]}]} if with_fallback else {}),
    )


def _stream_request(call_type: str, call_id: str) -> dict[str, object]:
    owner: Final = {"user_api_key": "sk-test-stream", "user_api_key_user_id": "stream-user"}
    if call_type == "aresponses":
        return {
            "model": "primary",
            "stream": True,
            "input": _STREAM_PROMPT,
            "litellm_call_id": call_id,
            "litellm_metadata": owner,
        }
    return {
        "model": "primary",
        "stream": True,
        "messages": [{"role": "user", "content": _STREAM_PROMPT}],
        "litellm_call_id": call_id,
        "metadata": owner,
    }


@dataclass(frozen=True, slots=True)
class _StreamRequestRecords:
    rows: tuple[tuple[object, ...], ...]
    row_labels: tuple[tuple[object, object], ...]
    failed_attempts: tuple[object, ...]
    failed_attempt_models: tuple[object, ...]
    retry_count: object


_STR_KEYED: Final = TypeAdapter(dict[str, object])
_ATTEMPT_RECORDS: Final = TypeAdapter(tuple[dict[str, object], ...])


def _router_attempt_records(logging_obj: LiteLLMLoggingObj) -> tuple[tuple[dict[str, object], ...], object]:
    """The failed attempts the router recorded for the request and its count of retries and hops"""
    params: Final = _STR_KEYED.validate_python(logging_obj.model_call_details.get("litellm_params") or {})
    bucket_key: Final = next(
        (key for key in ("litellm_metadata", "metadata") if isinstance(params.get(key), dict)), None
    )
    bucket: Final = _STR_KEYED.validate_python(params[bucket_key]) if bucket_key is not None else {}
    records: Final = _ATTEMPT_RECORDS.validate_python(bucket.get("previous_models") or ())
    return records, bucket.get("request_retry_count")


def _router_attempt_history(logging_obj: LiteLLMLoggingObj) -> tuple[tuple[object, ...], object]:
    """The failed attempts the router recorded for the request, by deployment, and its count of retries and hops"""
    records, retry_count = _router_attempt_records(logging_obj)
    return tuple(record.get("deployment_id") for record in records), retry_count


async def _stream_fallback_rows(
    monkeypatch: pytest.MonkeyPatch,
    call_type: str,
    model: str,
    primary: _ProviderStopsAnswering,
    fallback_answer: bytes | None,
    backup_model: str | None = None,
) -> _StreamRequestRecords:
    """
    The spend rows of one streamed request whose primary deployment answers 200 and then the `primary` stream, with the
    provider stood in at the HTTP transport, and, where `fallback_answer` is set, a fallback model group that streams it
    from `backup_model` (the primary's model when unset), with the router's record of the request's failed attempts,
    by deployment and by model. Each row is (deployment, prompt tokens, completion tokens, spend, usage source), and
    `row_labels` has each row's (model, model group)
    """
    import respx

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.hooks.proxy_track_cost_callback import _ProxyDBLogger
    from litellm.proxy.utils import ProxyLogging
    from litellm.utils import Rules, function_setup

    rows: Final = _RoutedSpendRows()
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setattr(litellm, "callbacks", [_ProxyDBLogger(spend_writer=lambda: rows)])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        vars(proxy_server.proxy_logging_obj.db_spend_update_writer), "update_database", rows.update_database
    )
    provider_host: Final = "anthropic.test" if model.startswith("anthropic/") else "openai.test/v1"
    router: Final = _stream_router(model, provider_host, fallback_answer is not None, backup_model)

    def provider(request: httpx.Request) -> httpx.Response:
        if request.url.host.startswith("primary"):
            return httpx.Response(200, headers=_SSE_HEADERS, stream=primary, request=request)
        return httpx.Response(200, headers=_SSE_HEADERS, content=fallback_answer or b"", request=request)

    logging_obj, request_data = function_setup(
        original_function=call_type,
        rules_obj=Rules(),
        start_time=datetime.now(),
        **_stream_request(call_type, "call-stream"),
    )
    request_data["litellm_logging_obj"] = logging_obj
    user: Final = UserAPIKeyAuth(api_key="sk-test-stream")
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    with respx.mock(assert_all_called=False) as provider_api:
        provider_api.route().mock(side_effect=provider)
        entry: Final = router.aresponses if call_type == "aresponses" else router.acompletion
        try:
            async for _ in await entry(**request_data):
                pass
        except Exception as failure:  # noqa: BLE001  # the proxy hands any routed failure to its failure hook
            await proxy_logging.post_call_failure_hook(
                request_data=request_data, original_exception=failure, user_api_key_dict=user
            )
        await GLOBAL_LOGGING_WORKER.flush()
        for _ in range(40):
            if rows.rows:
                break
            await asyncio.sleep(0.05)
        await GLOBAL_LOGGING_WORKER.flush()
    attempt_records, retry_count = _router_attempt_records(logging_obj)
    return _StreamRequestRecords(
        rows=tuple(
            (
                row["model_id"],
                row["prompt_tokens"],
                row["completion_tokens"],
                row["spend"],
                json.loads(row["metadata"]).get("usage_source"),
            )
            for row in rows.rows
        ),
        row_labels=tuple((row["model"], row["model_group"]) for row in rows.rows),
        failed_attempts=tuple(record.get("deployment_id") for record in attempt_records),
        failed_attempt_models=tuple(record.get("model") for record in attempt_records),
        retry_count=retry_count,
    )


def _estimated_prompt(model: str, call_type: str) -> int:
    """LiteLLM's count of the request's prompt, which a failure with no usage of its own is billed at"""
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    messages: Final = (
        LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=_STREAM_PROMPT, responses_api_request={}
        )
        if call_type == "aresponses"
        else [{"role": "user", "content": _STREAM_PROMPT}]
    )
    return litellm.token_counter(model=model, messages=messages)


_STREAM_CASES: Final = {
    "chat-read-timeout-before-any-chunk": ("acompletion", "openai/gpt-4.1", (), httpx.ReadTimeout, None),
    "chat-read-timeout-after-the-provider-reported-the-prompt": (
        "acompletion",
        "openai/gpt-4.1",
        (_CHAT_PROMPT_ONLY,),
        httpx.ReadTimeout,
        40,
    ),
    "responses-bridge-read-timeout-before-any-event": (
        "aresponses",
        "anthropic/claude-sonnet-4-5",
        (),
        httpx.ReadTimeout,
        None,
    ),
    "responses-bridge-read-timeout-after-message-start": (
        "aresponses",
        "anthropic/claude-sonnet-4-5",
        (_ROUTED_OPENING,),
        httpx.ReadTimeout,
        10,
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_STREAM_CASES))
async def test_a_stream_that_times_out_reading_before_content_bills_its_prompt_once_beside_the_fallback(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """
    A chat or Responses stream that opens and then times out reading before any content had its prompt accepted, so
    the request bills it once beside the fallback that answered: at the count the stream reported when it reported one
    (the stream's own row), else at LiteLLM's estimate of the prompt at the deployment's input rate. The router keeps
    one record of the failed stream, beside its count of the one fallback hop
    """
    call_type, model, frames, failure, reported_prompt = _STREAM_CASES[case]
    fallback_answer: Final = _CHAT_FALLBACK_ANSWER if call_type == "acompletion" else _MESSAGES_FALLBACK_ANSWER

    records: Final = await _stream_fallback_rows(
        monkeypatch, call_type, model, _ProviderStopsAnswering(frames, failure), fallback_answer
    )
    rows: Final = records.rows

    rate: Final[float] = litellm.model_cost[model.split("/", 1)[1]]["input_cost_per_token"]
    prompt: Final = reported_prompt if reported_prompt is not None else _estimated_prompt(model, call_type)
    source: Final = "provider" if reported_prompt is not None else "estimated"
    fallback_rows: Final = [row for row in rows if row[1:3] == (7, 1)]
    assert [row[1:] for row in rows if row not in fallback_rows] == [(prompt, 0, pytest.approx(prompt * rate), source)]
    assert len(fallback_rows) == 1
    assert (records.failed_attempts, records.retry_count) == (("dep-primary",), 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "model", "backup_model"),
    [
        ("aresponses", "anthropic/claude-sonnet-4-5", "anthropic/claude-haiku-4-5"),
        ("acompletion", "openai/gpt-4.1", "openai/gpt-4.1-mini"),
    ],
)
async def test_a_stream_that_times_out_reading_before_content_is_priced_at_its_own_model_beside_another_model(
    monkeypatch: pytest.MonkeyPatch, call_type: str, model: str, backup_model: str
) -> None:
    """
    The failed stream's row names the primary's deployment, model and model group, and prices its prompt at the
    primary's input rate, when the fallback that answered runs another model. The router's record names the same
    """
    fallback_answer: Final = _CHAT_FALLBACK_ANSWER if call_type == "acompletion" else _MESSAGES_FALLBACK_ANSWER

    records: Final = await _stream_fallback_rows(
        monkeypatch, call_type, model, _ProviderStopsAnswering((), httpx.ReadTimeout), fallback_answer, backup_model
    )

    prompt: Final = _estimated_prompt(model, call_type)
    rate: Final[float] = litellm.model_cost[model.split("/", 1)[1]]["input_cost_per_token"]
    labelled_rows: Final = zip(records.rows, records.row_labels, strict=True)
    failed_rows: Final = [(row, labels) for row, labels in labelled_rows if row[1:3] != (7, 1)]
    assert failed_rows == [(("dep-primary", prompt, 0, pytest.approx(prompt * rate), "estimated"), (model, "primary"))]
    assert (records.failed_attempts, records.failed_attempt_models) == (("dep-primary",), (model,))


@pytest.mark.asyncio
async def test_a_wildcard_groups_timed_out_attempt_is_labelled_with_the_model_the_router_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A wildcard group's deployments carry the pattern as their model. When one of them times out reading and the retry
    answers, the failed attempt's row names the model and model group the router recorded for it, not the pattern, and
    keeps the api_base of the deployment that failed, with the proxy's router lookup in place
    """
    import itertools

    import respx

    from litellm.proxy import proxy_server
    from litellm.proxy.hooks.proxy_track_cost_callback import _ProxyDBLogger
    from litellm.proxy.utils import ProxyLogging
    from litellm.utils import Rules, function_setup

    rows: Final = _RoutedSpendRows()
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "k", "api_base": f"http://{name}.openai.test/v1"},
                "model_info": {"id": f"dep-{name}"},
            }
            for name in ("a", "b")
        ],
        num_retries=1,
        retry_after=0,
    )
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [_ProxyDBLogger(spend_writer=lambda: rows, deployment_lookup=lambda model_id: router.get_deployment(model_id))],
    )
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        vars(proxy_server.proxy_logging_obj.db_spend_update_writer), "update_database", rows.update_database
    )
    answered: Final = itertools.count()

    def provider(request: httpx.Request) -> httpx.Response:
        if next(answered) == 0:
            raise httpx.ReadTimeout("the provider never answered", request=request)
        return httpx.Response(200, headers=_SSE_HEADERS, content=_CHAT_FALLBACK_ANSWER, request=request)

    logging_obj, request_data = function_setup(
        original_function="acompletion",
        rules_obj=Rules(),
        start_time=datetime.now(timezone.utc),
        **{**_stream_request("acompletion", "call-wildcard"), "model": "openai/gpt-4.1"},
    )
    request_data["litellm_logging_obj"] = logging_obj
    with respx.mock(assert_all_called=False) as provider_api:
        provider_api.route().mock(side_effect=provider)
        async for _ in await router.acompletion(**request_data):
            pass
        await GLOBAL_LOGGING_WORKER.flush()
        for _ in range(40):
            if len(rows.rows) == 2:
                break
            await asyncio.sleep(0.05)
        await GLOBAL_LOGGING_WORKER.flush()

    records, _ = _router_attempt_records(logging_obj)
    record: Final = records[0]
    failed: Final = router.get_deployment(str(record["deployment_id"]))
    attempt_rows: Final = [row for row in rows.rows if str(row["request_id"]).endswith("-attempt-0")]
    assert len(records) == 1
    assert failed is not None
    assert record["model"] == "openai/gpt-4.1"
    assert [(row["model_id"], row["model"], row["model_group"], row["api_base"]) for row in attempt_rows] == [
        (record["deployment_id"], record["model"], record["model_group"], failed.litellm_params.api_base)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["acompletion", "aresponses"])
async def test_a_stream_whose_connection_drops_before_content_is_not_billed_beside_the_fallback(
    monkeypatch: pytest.MonkeyPatch, call_type: str
) -> None:
    """
    A stream that drops with a read error before content is not a read timeout, so only the fallback bills, and the
    router still keeps its record of the dropped stream
    """
    model: Final = "openai/gpt-4.1" if call_type == "acompletion" else "anthropic/claude-sonnet-4-5"
    fallback_answer: Final = _CHAT_FALLBACK_ANSWER if call_type == "acompletion" else _MESSAGES_FALLBACK_ANSWER

    records: Final = await _stream_fallback_rows(
        monkeypatch, call_type, model, _ProviderStopsAnswering((), httpx.ReadError), fallback_answer
    )

    assert [row[1:3] for row in records.rows] == [(7, 1)]
    assert (records.failed_attempts, records.retry_count) == (("dep-primary",), 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("failure", "billed"), [(httpx.ReadTimeout, True), (httpx.ReadError, False)])
async def test_a_chat_stream_that_fails_before_content_with_no_fallback_bills_its_prompt_only_on_a_read_timeout(
    monkeypatch: pytest.MonkeyPatch, failure: type[httpx.TransportError], billed: bool
) -> None:
    """
    The request's failure row, with no fallback to take over, estimates the prompt and prices it at the deployment's
    input rate when the stream timed out reading the answer, and keeps the estimate at no cost when it dropped
    """
    records: Final = await _stream_fallback_rows(
        monkeypatch, "acompletion", "openai/gpt-4.1", _ProviderStopsAnswering((), failure), None
    )

    prompt: Final = _estimated_prompt("openai/gpt-4.1", "acompletion")
    rate: Final = litellm.model_cost["gpt-4.1"]["input_cost_per_token"]
    assert records.rows == (("dep-primary", prompt, 0, pytest.approx(prompt * rate if billed else 0.0), "estimated"),)
    assert records.failed_attempts == ("dep-primary",)


def test_a_sync_chat_stream_that_times_out_reading_before_any_chunk_bills_its_prompt_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The SDK's sync stream falls back the same way, and the request's logging object bills the primary's prompt once,
    as LiteLLM's estimate of the prompt at the primary deployment
    """
    import respx

    from litellm.proxy.utils import carried_billed_attempts, earlier_read_timeouts
    from litellm.utils import Rules, function_setup

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    router: Final = _stream_router("openai/gpt-4.1", "openai.test/v1", with_fallback=True)

    def provider(request: httpx.Request) -> httpx.Response:
        if request.url.host.startswith("primary"):
            stream: Final = _ProviderStopsAnswering((), httpx.ReadTimeout)
            return httpx.Response(200, headers=_SSE_HEADERS, stream=stream, request=request)
        return httpx.Response(200, headers=_SSE_HEADERS, content=_CHAT_FALLBACK_ANSWER, request=request)

    logging_obj, request_data = function_setup(
        original_function="completion",
        rules_obj=Rules(),
        start_time=datetime.now(),
        **_stream_request("acompletion", "call-sync-stream"),
    )
    request_data["litellm_logging_obj"] = logging_obj
    with respx.mock(assert_all_called=False) as provider_api:
        provider_api.route().mock(side_effect=provider)
        for _ in router.completion(**request_data):
            pass

    details: Final = logging_obj.model_call_details
    estimated: Final = [(a.deployment_id, a.usage.prompt_tokens) for a in earlier_read_timeouts(details)]
    carried: Final = [(a.deployment_id, a.usage.prompt_tokens) for a in carried_billed_attempts(details)]
    assert (estimated, carried) == ([("dep-primary", _estimated_prompt("openai/gpt-4.1", "acompletion"))], [])
    assert _router_attempt_history(logging_obj) == (("dep-primary",), 1)


def test_a_sync_chat_stream_with_fallbacks_disabled_keeps_its_record_when_it_times_out_before_any_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    With fallbacks disabled the SDK's sync stream raises the provider's error, and the router still keeps its record
    of the failed stream, as the async stream does
    """
    import respx

    from litellm.utils import Rules, function_setup

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    router: Final = _stream_router("openai/gpt-4.1", "openai.test/v1", with_fallback=True)

    def provider(request: httpx.Request) -> httpx.Response:
        stream: Final = _ProviderStopsAnswering((), httpx.ReadTimeout)
        return httpx.Response(200, headers=_SSE_HEADERS, stream=stream, request=request)

    logging_obj, request_data = function_setup(
        original_function="completion",
        rules_obj=Rules(),
        start_time=datetime.now(),
        **_stream_request("acompletion", "call-sync-stream-no-fallback"),
        disable_fallbacks=True,
    )
    request_data["litellm_logging_obj"] = logging_obj
    with respx.mock(assert_all_called=False) as provider_api, pytest.raises(litellm.APIConnectionError):
        provider_api.route().mock(side_effect=provider)
        for _ in router.completion(**request_data):
            pass

    assert _router_attempt_history(logging_obj)[0] == ("dep-primary",)
