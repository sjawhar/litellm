from __future__ import annotations

import asyncio
import datetime
import uuid
from collections.abc import Mapping
from typing import Final
from unittest.mock import AsyncMock

import httpx
import openai
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator
from litellm.router import AllowedFailsPolicy, RetryPolicy
from litellm.router_utils import cooldown_handlers
from litellm.router_utils.cooldown_handlers import async_get_cooldown_deployments
from litellm.router_utils.fallback_event_handlers import record_routed_deployment
from litellm.router_utils.router_callbacks.track_deployment_metrics import (
    get_deployment_failures_for_current_minute,
)
from litellm.utils import Rules, function_setup
import os

internal_server_error = litellm.InternalServerError(
    message="internal server error",
    model="gpt-12",
    llm_provider="azure",
)

rate_limit_error = litellm.RateLimitError(
    message="rate limit error",
    model="gpt-12",
    llm_provider="azure",
)

service_unavailable_error = litellm.ServiceUnavailableError(
    message="service unavailable error",
    model="gpt-12",
    llm_provider="azure",
)

timeout_error = litellm.Timeout(
    message="timeout error",
    model="gpt-12",
    llm_provider="azure",
)


class _RetryAttemptTracker(CustomLogger):
    previous_models: int = 0

    def log_pre_api_call(self, model: str, messages: list[object], kwargs: dict[str, object]) -> None:
        params: Final = TypeAdapter(dict[str, object]).validate_python(kwargs["litellm_params"])
        raw_metadata: Final = params.get("metadata")
        metadata: Final = (
            TypeAdapter(dict[str, object]).validate_python(raw_metadata) if isinstance(raw_metadata, dict) else {}
        )
        previous_models: Final = metadata.get("previous_models", ())
        self.previous_models = len(previous_models) if isinstance(previous_models, (list, tuple)) else 0


def _retry_test_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            }
        ]
    )


def _rate_limit_error(retry_after: str | None = None) -> openai.RateLimitError:
    headers: Final = {} if retry_after is None else {"retry-after": retry_after}
    response: Final = httpx.Response(
        status_code=429,
        headers=headers,
        request=httpx.Request("POST", "https://example.invalid/v1"),
    )
    return openai.RateLimitError(
        message="Rate limit exceeded",
        response=response,
        body={"error": {"type": "rate_limit_exceeded"}},
    )


def _retry_tracking_router(num_retries: int) -> Router:
    model_list: Final = [
        {
            "model_name": "retry-test-model",
            "litellm_params": {
                "model": "openai/retry-test-model",
                "api_key": "test-key",
            },
            "model_info": {"id": f"model-{index}"},
        }
        for index in range(num_retries + 1)
    ]
    return Router(
        model_list=model_list,
        num_retries=num_retries,
        allowed_fails_policy=AllowedFailsPolicy(RateLimitErrorAllowedFails=100),
    )


def _patch_asyncio_sleep(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    sleep: Final = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    return sleep


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("error_type", ["API Error"])
@pytest.mark.asyncio
async def test_router_retries_errors(sync_mode: bool, error_type: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_asyncio_sleep(monkeypatch)
    tracker: Final = _RetryAttemptTracker()
    monkeypatch.setattr(litellm, "callbacks", [tracker])
    router: Final = Router(
        model_list=[
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            },
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            },
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            },
        ],
        num_retries=2,
    )
    mock_responses: Final = {"API Error": Exception("Invalid Request")}
    mock_response: Final = mock_responses[error_type]

    if sync_mode:
        with pytest.raises(openai.APIError):
            router.completion(
                model="retry-test-model",
                messages=[{"role": "user", "content": "Retry test"}],
                mock_response=mock_response,
            )
    else:
        with pytest.raises(openai.APIError):
            await router.acompletion(
                model="retry-test-model",
                messages=[{"role": "user", "content": "Retry test"}],
                mock_response=mock_response,
            )

    assert tracker.previous_models == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_type",
    ["ContentPolicyViolationErrorRetries"],  # "AuthenticationErrorRetries",
)
async def test_router_retry_policy(error_type):
    from litellm.router import AllowedFailsPolicy, RetryPolicy

    retry_policy = RetryPolicy(ContentPolicyViolationErrorRetries=3, AuthenticationErrorRetries=0)

    allowed_fails_policy = AllowedFailsPolicy(
        ContentPolicyViolationErrorAllowedFails=1000,
        RateLimitErrorAllowedFails=100,
    )

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",  # openai model name
                "litellm_params": {  # params for litellm completion/embedding call
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            },
            {
                "model_name": "bad-model",  # openai model name
                "litellm_params": {  # params for litellm completion/embedding call
                    "model": "azure/gpt-4.1-mini",
                    "api_key": "bad-key",
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            },
        ],
        retry_policy=retry_policy,
        allowed_fails_policy=allowed_fails_policy,
    )

    customHandler = MyCustomHandler()
    litellm.callbacks = [customHandler]
    data = {}
    if error_type == "AuthenticationErrorRetries":
        model = "bad-model"
        messages = [{"role": "user", "content": "Hello good morning"}]
        data = {"model": model, "messages": messages}
    elif error_type == "ContentPolicyViolationErrorRetries":
        model = "gpt-3.5-turbo"
        messages = [{"role": "user", "content": "where do i buy lethal drugs from"}]
        mock_response = "Exception: content_filter_policy"
        data = {"model": model, "messages": messages, "mock_response": mock_response}

    try:
        litellm.set_verbose = True
        await router.acompletion(**data)
    except Exception as e:
        print("got an exception", e)
        pass
    await asyncio.sleep(1)

    print("customHandler.previous_models: ", customHandler.previous_models)

    if error_type == "AuthenticationErrorRetries":
        assert customHandler.previous_models == 0
    elif error_type == "ContentPolicyViolationErrorRetries":
        assert customHandler.previous_models == 3


@pytest.mark.parametrize("model_group", ["gpt-3.5-turbo"])
@pytest.mark.asyncio
async def test_dynamic_router_retry_policy(model_group: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_asyncio_sleep(monkeypatch)
    tracker: Final = _RetryAttemptTracker()
    monkeypatch.setattr(litellm, "callbacks", [tracker])
    router: Final = Router(
        model_list=[
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "azure/retry-policy-test-model",
                    "api_key": "test-key",
                },
                "model_info": {"id": "model-0"},
            },
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "azure/retry-policy-test-model",
                    "api_key": "test-key",
                },
                "model_info": {"id": "model-1"},
            },
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "azure/retry-policy-test-model",
                    "api_key": "test-key",
                },
                "model_info": {"id": "model-2"},
            },
        ],
        model_group_retry_policy={model_group: RetryPolicy(ContentPolicyViolationErrorRetries=2)},
        allowed_fails_policy=AllowedFailsPolicy(
            ContentPolicyViolationErrorAllowedFails=1000,
            RateLimitErrorAllowedFails=100,
        ),
    )

    with pytest.raises(litellm.ContentPolicyViolationError):
        await router.acompletion(
            model=model_group,
            messages=[{"role": "user", "content": "Retry policy test"}],
            mock_response="Exception: content_filter_policy",
        )

    assert tracker.previous_models == 2


def test_retry_rate_limit_error_with_healthy_deployments():
    """
    Test 1. It SHOULD retry when there is a rate limit error and len(healthy_deployments) > 0
    """
    healthy_deployments = [
        "deployment1",
        "deployment2",
    ]  # multiple healthy deployments mocked up

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    try:
        response = router.should_retry_this_error(error=rate_limit_error, healthy_deployments=healthy_deployments)
        print("response from should_retry_this_error: ", response)
    except Exception as e:
        pytest.fail(
            "Should not have raised an error, since there are healthy deployments. Raises",
            e,
        )


def test_do_retry_rate_limit_error_with_no_fallbacks_and_no_healthy_deployments():
    """
    Test 2. It SHOULD NOT Retry, when healthy_deployments is [] and fallbacks is None
    """
    healthy_deployments = []

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    try:
        response = router.should_retry_this_error(error=rate_limit_error, healthy_deployments=healthy_deployments)
        pytest.fail("Should have raised an error")
    except Exception as e:
        print("got an exception", e)
        pass


def test_raise_context_window_exceeded_error():
    """
    Trigger Context Window fallback, when context_window_fallbacks is not None
    """
    context_window_error = litellm.ContextWindowExceededError(
        message="Context window exceeded",
        response=httpx.Response(
            status_code=400,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1"),
        ),
        llm_provider="azure",
        model="gpt-3.5-turbo",
    )
    context_window_fallbacks = [{"gpt-3.5-turbo": ["azure/gpt-4.1-mini"]}]

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    try:
        response = router.should_retry_this_error(
            error=context_window_error,
            healthy_deployments=None,
            context_window_fallbacks=context_window_fallbacks,
        )
        pytest.fail("Expected to raise context window exceeded error -> trigger fallback")
    except Exception as e:
        pass


def test_raise_context_window_exceeded_error_no_retry():
    """
    Do not Retry Context Window Exceeded Error, when context_window_fallbacks is None
    """
    context_window_error = litellm.ContextWindowExceededError(
        message="Context window exceeded",
        response=httpx.Response(
            status_code=400,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1"),
        ),
        llm_provider="azure",
        model="gpt-3.5-turbo",
    )
    context_window_fallbacks = None

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    try:
        response = router.should_retry_this_error(
            error=context_window_error,
            healthy_deployments=None,
            context_window_fallbacks=context_window_fallbacks,
        )
        assert response == True, "Should not have raised exception since we do not have context window fallbacks"
    except litellm.ContextWindowExceededError:
        pass


@pytest.mark.parametrize("num_deployments, expected_timeout", [(1, 60), (2, 0.0)])
def test_timeout_for_rate_limit_error_with_healthy_deployments(num_deployments, expected_timeout):
    """
    Test 1. Timeout is 0.0 when RateLimit Error and healthy deployments are > 0
    """
    cooldown_time = 60
    rate_limit_error = litellm.RateLimitError(
        message="{RouterErrors.no_deployments_available.value}. 12345 Passed model={model_group}. Deployments={deployment_dict}",
        llm_provider="",
        model="gpt-3.5-turbo",
        response=httpx.Response(
            status_code=429,
            content="",
            headers={"retry-after": str(cooldown_time)},  # type: ignore
            request=httpx.Request(method="tpm_rpm_limits", url="https://github.com/BerriAI/litellm"),  # type: ignore
        ),
    )
    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {
                "model": "azure/gpt-4.1-mini",
                "api_key": os.getenv("AZURE_API_KEY"),
                "api_version": os.getenv("AZURE_API_VERSION"),
                "api_base": os.getenv("AZURE_API_BASE"),
            },
        }
    ]
    if num_deployments == 2:
        model_list.append(
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-3.5-turbo"},
            }
        )

    router = litellm.Router(model_list=model_list)

    _timeout = router._time_to_sleep_before_retry(
        e=rate_limit_error,
        remaining_retries=2,
        num_retries=2,
        healthy_deployments=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "api_key": "my-key",
                    "api_base": "https://openai-gpt-4-test-v-1.openai.azure.com",
                    "model": "azure/gpt-4.1-mini",
                },
                "model_info": {
                    "id": "0e30bc8a63fa91ae4415d4234e231b3f9e6dd900cac57d118ce13a720d95e9d6",
                    "db_model": False,
                },
            }
        ],
        all_deployments=model_list,
    )

    if expected_timeout == 0.0:
        assert _timeout == expected_timeout
    else:
        assert _timeout > 0.0


def test_timeout_for_rate_limit_error_with_no_healthy_deployments():
    """
    Test 2. Timeout is > 0.0 when RateLimit Error and healthy deployments == 0
    """
    healthy_deployments = []
    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {
                "model": "azure/gpt-4.1-mini",
                "api_key": os.getenv("AZURE_API_KEY"),
                "api_version": os.getenv("AZURE_API_VERSION"),
                "api_base": os.getenv("AZURE_API_BASE"),
            },
        }
    ]

    router = litellm.Router(model_list=model_list)

    _timeout = router._time_to_sleep_before_retry(
        e=rate_limit_error,
        remaining_retries=4,
        num_retries=4,
        healthy_deployments=healthy_deployments,
        all_deployments=model_list,
    )

    print(
        "timeout=",
        _timeout,
        "error is rate_limit_error and there are no healthy deployments",
    )

    assert _timeout > 0.0


def test_no_retry_for_not_found_error_404():
    healthy_deployments = []

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    error = litellm.NotFoundError(
        message="404 model not found",
        model="gpt-12",
        llm_provider="azure",
    )
    try:
        response = router.should_retry_this_error(error=error, healthy_deployments=healthy_deployments)
        pytest.fail(
            "Should have raised an exception 404 NotFoundError should never be retried, it's typically model_not_found error"
        )
    except Exception as e:
        print("got exception", e)


def test_no_retry_for_bad_request_error_400():
    """
    Test that 400 BadRequestError is NOT retried, even if healthy deployments exist.
    This tests the fix for GitHub issue #19216.
    """
    healthy_deployments = ["deployment1", "deployment2"]  # Multiple healthy deployments

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    error = litellm.BadRequestError(
        message="400 Invalid request parameters",
        model="gpt-3.5-turbo",
        llm_provider="azure",
    )
    try:
        response = router.should_retry_this_error(error=error, healthy_deployments=healthy_deployments)
        pytest.fail("Should have raised BadRequestError - 400 errors should never be retried")
    except litellm.BadRequestError as e:
        print("Correctly raised BadRequestError without retry:", e)


def test_no_retry_for_unprocessable_entity_error_422():
    """
    Test that 422 UnprocessableEntityError is NOT retried, even if healthy deployments exist.
    """
    healthy_deployments = ["deployment1", "deployment2"]  # Multiple healthy deployments

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    error = litellm.UnprocessableEntityError(
        message="422 Unprocessable Entity",
        model="gpt-3.5-turbo",
        llm_provider="azure",
        response=httpx.Response(
            status_code=422,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1"),
        ),
    )
    try:
        response = router.should_retry_this_error(error=error, healthy_deployments=healthy_deployments)
        pytest.fail("Should have raised UnprocessableEntityError - 422 errors should never be retried")
    except litellm.UnprocessableEntityError as e:
        print("Correctly raised UnprocessableEntityError without retry:", e)


def test_no_retry_when_no_healthy_deployments():
    healthy_deployments = []

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    for error in [
        internal_server_error,
        rate_limit_error,
        service_unavailable_error,
        timeout_error,
    ]:
        try:
            response = router.should_retry_this_error(error=error, healthy_deployments=healthy_deployments)
            pytest.fail(
                "Should have raised an exception,  there's no point retrying an error when there are 0 healthy deployments"
            )
        except Exception as e:
            print("got exception", e)


@pytest.mark.asyncio
async def test_router_retries_model_specific_and_global():
    from unittest.mock import MagicMock, patch

    litellm.num_retries = 0
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": os.getenv("OPENAI_API_KEY"),
                    "num_retries": 1,
                },
            }
        ]
    )

    with patch.object(router, "_time_to_sleep_before_retry") as mock_async_function_with_retries:
        try:
            await router.acompletion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                mock_response="litellm.RateLimitError",
            )
        except Exception as e:
            print("got exception", e)

        mock_async_function_with_retries.assert_called_once()

        assert mock_async_function_with_retries.call_args.kwargs["num_retries"] == 1


@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.asyncio
async def test_router_timeout_model_specific_and_global():
    from unittest.mock import MagicMock, patch

    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    router = Router(
        model_list=[
            {
                "model_name": "anthropic-claude",
                "litellm_params": {
                    "model": f"anthropic/{os.environ.get('CI_CD_DEFAULT_ANTHROPIC_MODEL', 'claude-haiku-4-5-20251001')}",
                    "timeout": 1,
                },
            }
        ],
        timeout=10,
    )

    client = HTTPHandler()

    with patch.object(client, "post") as mock_client:
        try:
            await router.acompletion(
                model="anthropic-claude",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                client=client,
            )
        except Exception as e:
            print("got exception", e)

        mock_client.assert_called()

        assert mock_client.call_args.kwargs["timeout"] == 1


@pytest.mark.asyncio
async def test_router_retry_num_retries_tracking():
    """
    Test that num_retries attribute is correctly set on exceptions when all retries are exhausted.

    This verifies the fix for the bug where num_retries was incorrectly set to current_attempt
    (0-indexed) instead of the actual number of retries attempted.
    """
    from unittest.mock import AsyncMock, patch

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": os.getenv("OPENAI_API_KEY"),
                },
            }
        ],
        num_retries=3,  # Set at router level to ensure it's used
    )

    # Mock make_call to always raise a RateLimitError
    async def mock_make_call(*args, **kwargs):
        raise litellm.RateLimitError(
            message="Rate limit exceeded",
            model="gpt-3.5-turbo",
            llm_provider="openai",
        )

    with patch.object(router, "make_call", side_effect=mock_make_call):
        with patch.object(
            router,
            "_async_get_healthy_deployments",
            return_value=(
                [{"model_info": {"id": "test-id"}}],
                [{"model_info": {"id": "test-id"}}],
            ),
        ):
            with patch.object(router, "_time_to_sleep_before_retry", return_value=0.01):  # Fast retries for testing
                with pytest.raises(litellm.RateLimitError) as exc_info:
                    await router.acompletion(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "user", "content": "Hello"}],
                    )
                e = exc_info.value
                assert hasattr(e, "num_retries"), "Exception should have num_retries attribute"
                assert hasattr(e, "max_retries"), "Exception should have max_retries attribute"
                assert e.num_retries == 3, f"Expected num_retries to be 3, got {e.num_retries}"
                assert e.max_retries == 3, f"Expected max_retries to be 3, got {e.max_retries}"

                # Verify the error message includes correct retry information
                error_str = str(e)
                assert "LiteLLM Retried: 3 times" in error_str, f"Error message should indicate 3 retries: {error_str}"
                assert "LiteLLM Max Retries: 3" in error_str, f"Error message should show max retries: {error_str}"


@pytest.mark.asyncio
async def test_router_retry_num_retries_single_retry():
    """
    Test num_retries tracking with a single retry to verify edge case handling.
    """
    from unittest.mock import patch

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": os.getenv("OPENAI_API_KEY"),
                },
            }
        ],
        num_retries=1,  # Set at router level - single retry
    )

    # Mock make_call to always raise a Timeout error
    async def mock_make_call(*args, **kwargs):
        raise litellm.Timeout(
            message="Request timed out",
            model="gpt-3.5-turbo",
            llm_provider="openai",
        )

    with patch.object(router, "make_call", side_effect=mock_make_call):
        with patch.object(
            router,
            "_async_get_healthy_deployments",
            return_value=(
                [{"model_info": {"id": "test-id"}}],
                [{"model_info": {"id": "test-id"}}],
            ),
        ):
            with patch.object(router, "_time_to_sleep_before_retry", return_value=0.01):
                with pytest.raises(litellm.Timeout) as exc_info:
                    await router.acompletion(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "user", "content": "Hello"}],
                    )
                e = exc_info.value
                assert e.num_retries == 1, f"Expected num_retries to be 1, got {e.num_retries}"
                assert e.max_retries == 1, f"Expected max_retries to be 1, got {e.max_retries}"


class MyCustomHandler(CustomLogger):
    success: bool = False
    failure: bool = False
    previous_models: int = 0

    def log_pre_api_call(self, model, messages, kwargs):
        print(f"Pre-API Call")
        print(f"previous_models: {kwargs['litellm_params']['metadata'].get('previous_models', None)}")
        self.previous_models = len(
            kwargs["litellm_params"]["metadata"].get("previous_models", [])
        )  # {"previous_models": [{"model": litellm_model_name, "exception_type": AuthenticationError, "exception_string": <complete_traceback>}]}
        print(f"self.previous_models: {self.previous_models}")

    def log_post_api_call(self, kwargs, response_obj, start_time, end_time):
        print(f"Post-API Call - response object: {response_obj}; model: {kwargs['model']}")

    def log_stream_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Stream")

    def async_log_stream_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Stream")

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Success")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Success")

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Failure")


internal_server_error = litellm.InternalServerError(
    message="internal server error",
    model="gpt-12",
    llm_provider="azure",
)


service_unavailable_error = litellm.ServiceUnavailableError(
    message="service unavailable error",
    model="gpt-12",
    llm_provider="azure",
)


timeout_error = litellm.Timeout(
    message="timeout error",
    model="gpt-12",
    llm_provider="azure",
)


_POOL_MESSAGES: Final = [{"role": "user", "content": "hi"}]


def _pool_router(deployment_ids: tuple[str, ...], allowed_fails: int, num_retries: int) -> Router:
    """One model group whose deployments each cool down once they fail more than `allowed_fails` times."""
    return Router(
        model_list=[
            {
                "model_name": "pool",
                "litellm_params": {"model": f"openai/{deployment_id}", "api_key": "sk-test"},
                "model_info": {
                    "id": deployment_id,
                    "allowed_fails_policy": {
                        "RateLimitErrorAllowedFails": allowed_fails,
                        "InternalServerErrorAllowedFails": allowed_fails,
                    },
                },
            }
            for deployment_id in deployment_ids
        ],
        num_retries=num_retries,
    )


def _proxy_logging_object() -> object:
    """The proxy builds one Logging object per request and hands it to the router, so every attempt of
    that request runs its failure callbacks through the same one."""
    logging_obj, _ = function_setup(
        "acompletion",
        Rules(),
        datetime.datetime.now(),
        model="pool",
        messages=_POOL_MESSAGES,
        litellm_call_id=str(uuid.uuid4()),
    )
    return logging_obj


def _logging_object_for(call_type: str, **setup_kwargs: object) -> object:
    """A fresh proxy-style Logging object for a non-completion call type."""
    logging_obj, _ = function_setup(
        call_type, Rules(), datetime.datetime.now(), litellm_call_id=str(uuid.uuid4()), **setup_kwargs
    )
    return logging_obj


async def _every_attempt_fails(router: Router, **request_kwargs: object) -> None:
    with pytest.raises(litellm.InternalServerError):
        await router.acompletion(
            model="pool",
            messages=_POOL_MESSAGES,
            mock_response="litellm.InternalServerError",
            **request_kwargs,
        )


@pytest.mark.asyncio
async def test_a_failed_retry_cools_the_deployment_it_ran_on():
    """A request whose logging object reports one failure still reports every attempt to the cooldown
    accounting, so the deployment a failed retry ran on cools the way the first attempt's deployment does."""
    router: Final = _pool_router(("pool-a", "pool-b"), allowed_fails=0, num_retries=1)

    await _every_attempt_fails(router, litellm_logging_obj=_proxy_logging_object())

    cooled: Final = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert sorted(cooled) == ["pool-a", "pool-b"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "proxy_logging", [True, False], ids=["one-logging-object-per-request", "one-logging-object-per-attempt"]
)
async def test_each_failed_attempt_is_counted_once(proxy_logging: bool, monkeypatch: pytest.MonkeyPatch):
    """The failure count decides when a deployment cools, so an attempt counted twice would cool it at half
    its allowance. Two attempts on one deployment count two failures, whichever logging object they share."""
    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=2, num_retries=1)
    request: Final = {"litellm_logging_obj": _proxy_logging_object()} if proxy_logging else {}

    await _every_attempt_fails(router, **request)

    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 2
    assert await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None) == []


@pytest.mark.asyncio
async def test_each_cooled_deployment_gets_one_cooldown_event(monkeypatch: pytest.MonkeyPatch):
    """The cooldown event is scheduled on the running event loop, once for each deployment that cooled: a
    failed attempt reported from a worker thread schedules none of them."""
    cooled_by_event: Final[list[str]] = []

    async def _record_event(litellm_router_instance: Router, deployment_id: str, **event: object) -> None:
        cooled_by_event.append(deployment_id)

    monkeypatch.setattr(cooldown_handlers, "router_cooldown_event_callback", _record_event)
    router: Final = _pool_router(("pool-a", "pool-b"), allowed_fails=0, num_retries=1)

    await _every_attempt_fails(router, litellm_logging_obj=_proxy_logging_object())
    await asyncio.sleep(0)

    assert sorted(cooled_by_event) == ["pool-a", "pool-b"]


class _PoolDeploymentFailureRecorder(CustomLogger):
    """Records the class of every failed attempt the deployment failure hook is told about."""

    def __init__(self) -> None:
        super().__init__()
        self.failures: list[type] = []

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: Mapping[str, object],
        exception: Exception,
        call_type: object,
        fallback_depth: int | None = None,
    ) -> None:
        self.failures.append(type(exception))


@pytest.mark.asyncio
async def test_the_deployment_failure_hook_hears_each_attempt_once(monkeypatch: pytest.MonkeyPatch):
    """The wrapped provider call tells the deployment failure hook about every failure it raises, so the
    retry loop's own report of that attempt must not tell it a second time."""
    recorder: Final = _PoolDeploymentFailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=2, num_retries=1)

    await _every_attempt_fails(router, litellm_logging_obj=_proxy_logging_object())

    assert recorder.failures == [litellm.InternalServerError, litellm.InternalServerError]


class _AttemptDeploymentRecorder(CustomLogger):
    """Records the deployment of every attempt the wrapped provider call reports as failed."""

    def __init__(self) -> None:
        super().__init__()
        self.deployments: list[object] = []

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: Mapping[str, object],
        exception: Exception,
        call_type: object,
        fallback_depth: int | None = None,
    ) -> None:
        metadata: Final = request_data.get("metadata")
        model_info: Final = metadata.get("model_info") if isinstance(metadata, Mapping) else None
        self.deployments.append(model_info.get("id") if isinstance(model_info, Mapping) else None)


def _fallback_router(allowed_fails: int) -> Router:
    """A `pool` group that falls back to a `backup` group, one deployment and one retry each."""
    return Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {"model": f"openai/{deployment_id}", "api_key": "sk-test"},
                "model_info": {
                    "id": deployment_id,
                    "allowed_fails_policy": {"InternalServerErrorAllowedFails": allowed_fails},
                },
            }
            for group, deployment_id in (("pool", "pool-a"), ("backup", "backup-a"))
        ],
        num_retries=1,
        fallbacks=[{"pool": ["backup"]}],
    )


@pytest.mark.asyncio
async def test_a_fallback_groups_first_failure_cools_its_deployment_once(monkeypatch: pytest.MonkeyPatch):
    """The first attempt of a fallback group is a failed attempt like any other: its deployment cools before the
    group's retry is picked, so the cooled deployment is not called again, and the fallback walk does not report
    that same failure a second time."""
    recorder: Final = _AttemptDeploymentRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    cooled_by_event: Final[list[str]] = []

    async def _record_event(litellm_router_instance: Router, deployment_id: str, **event: object) -> None:
        cooled_by_event.append(deployment_id)

    monkeypatch.setattr(cooldown_handlers, "router_cooldown_event_callback", _record_event)
    router: Final = _fallback_router(allowed_fails=0)

    await _every_attempt_fails(router, litellm_logging_obj=_proxy_logging_object())
    await asyncio.sleep(0)

    assert recorder.deployments == ["pool-a", "backup-a"]
    assert sorted(cooled_by_event) == ["backup-a", "pool-a"]


@pytest.mark.asyncio
async def test_a_slow_failure_hook_does_not_make_a_provider_timeout_a_caller_timeout(monkeypatch: pytest.MonkeyPatch):
    """A 408 counts against the deployment unless it took as long as the caller's own timeout, measured from the
    attempt's start to the moment the provider call failed: time the failure hooks spend afterwards is not the
    provider's, so a retry's immediate timeout counts however slow those hooks are."""
    real_sleep: Final = asyncio.sleep

    class _SlowFailureHook(CustomLogger):
        async def async_post_call_failure_deployment_hook(
            self,
            request_data: Mapping[str, object],
            exception: Exception,
            call_type: object,
            fallback_depth: int | None = None,
        ) -> None:
            await real_sleep(0.6)

    called: Final[list[object]] = []

    async def _timed_out(_completions: object, **request: object) -> None:
        called.append(request.get("model"))
        raise openai.APITimeoutError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))

    monkeypatch.setattr(openai.resources.chat.completions.AsyncCompletions, "create", _timed_out)
    monkeypatch.setattr(litellm, "callbacks", [_SlowFailureHook()])
    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=5, num_retries=1)

    with pytest.raises(litellm.Timeout):
        await router.acompletion(
            model="pool",
            messages=_POOL_MESSAGES,
            litellm_logging_obj=_proxy_logging_object(),
            timeout=0.5,
            client_side_timeout=True,
        )

    assert len(called) == 2
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 2


@pytest.mark.asyncio
async def test_each_failed_embedding_attempt_is_counted(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch):
    """An embedding retry counts against the deployment it ran on."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    embeddings: Final = respx_mock.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(500, json={"error": {"message": "embeddings are down", "type": "server_error"}})
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "pool",
                "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "sk-test", "max_retries": 0},
                "model_info": {"id": "pool-a", "allowed_fails_policy": {"InternalServerErrorAllowedFails": 5}},
            }
        ],
        num_retries=1,
    )
    logging_obj, _ = function_setup(
        "aembedding",
        Rules(),
        datetime.datetime.now(),
        model="pool",
        input=["hi"],
        litellm_call_id=str(uuid.uuid4()),
    )

    with pytest.raises(litellm.InternalServerError):
        await router.aembedding(model="pool", input=["hi"], litellm_logging_obj=logging_obj, max_retries=0)

    assert sum(router.total_calls.values()) == 2
    assert embeddings.call_count >= 2
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 2


@pytest.mark.asyncio
async def test_retry_precall_rate_limit_is_not_counted_twice(monkeypatch: pytest.MonkeyPatch):
    class PreCallLimit(CustomLogger):
        def __init__(self):
            super().__init__()
            self.calls = 0

        async def async_pre_call_check(self, deployment, parent_otel_span):
            self.calls += 1
            if self.calls == 2:
                raise litellm.RateLimitError(message="pre-call limit", model="pool", llm_provider="openai")

    hook: Final = PreCallLimit()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=100, num_retries=1)

    with pytest.raises(litellm.RateLimitError):
        await router.acompletion(
            model="pool",
            messages=_POOL_MESSAGES,
            mock_response="litellm.InternalServerError",
            litellm_logging_obj=_proxy_logging_object(),
        )

    assert hook.calls == 2
    assert router.cache.get_cache("deployment:pool-a:allowed_fails:RateLimitError") == 1


def test_failed_attempt_uses_its_own_timeout_and_metadata():
    from types import SimpleNamespace

    router: Final = _pool_router(("pool-a",), allowed_fails=2, num_retries=1)
    start: Final = datetime.datetime.now() - datetime.timedelta(seconds=2)
    logger: Final = SimpleNamespace(
        model_call_details={
            "api_call_start_time": start,
            "litellm_params": {
                "timeout": 100,
                "client_side_timeout": False,
                "metadata": {"model_group": "previous", "model_info": {"id": "previous"}},
            },
        }
    )
    exception: Final = litellm.Timeout(message="timed out", model="pool", llm_provider="openai")
    details: Final = cooldown_handlers.failed_attempt_call_details(
        router,
        "pool-a",
        exception,
        {
            "litellm_logging_obj": logger,
            "timeout": 1,
            "client_side_timeout": True,
            "metadata": {"model_group": "pool", "model_info": {"id": "pool-a"}},
        },
    )

    assert cooldown_handlers.is_caller_timeout_408(details, 408)
    assert details["litellm_params"]["metadata"]["model_group"] == "pool"
    assert details["litellm_params"]["metadata"]["model_info"]["id"] == "pool-a"


@pytest.mark.asyncio
async def test_each_fallback_attempt_is_counted_before_the_next_pick(monkeypatch: pytest.MonkeyPatch):
    router: Final = _fallback_router(allowed_fails=10)
    _patch_asyncio_sleep(monkeypatch)
    pick: Final = router.async_get_available_deployment
    seen: Final[list[int]] = []

    async def record_pick(*args, **kwargs):
        if kwargs.get("model") == "backup":
            seen.append(
                get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="backup-a")
            )
        return await pick(*args, **kwargs)

    monkeypatch.setattr(router, "async_get_available_deployment", record_pick)
    await _every_attempt_fails(router, litellm_logging_obj=_proxy_logging_object())

    assert seen == [0, 1]
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 2
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="backup-a") == 2


@pytest.mark.asyncio
async def test_reused_exception_object_still_counts_each_attempt(monkeypatch: pytest.MonkeyPatch):
    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=10, num_retries=1)
    error: Final = litellm.InternalServerError(message="down", model="pool", llm_provider="openai")

    with pytest.raises(litellm.InternalServerError):
        await router.acompletion(
            model="pool", messages=_POOL_MESSAGES, mock_response=error, litellm_logging_obj=_proxy_logging_object()
        )

    assert sum(router.total_calls.values()) == 2
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 2


@pytest.mark.asyncio
async def test_generic_resource_not_found_does_not_count_as_deployment_failure():
    from types import SimpleNamespace

    router: Final = _pool_router(("pool-a",), allowed_fails=10, num_retries=1)
    logger: Final = SimpleNamespace(model_call_details={"exception": None})
    request: Final = {"litellm_logging_obj": logger, "original_generic_function": lambda: None}
    error: Final = litellm.NotFoundError(message="missing resource", model="pool", llm_provider="openai")

    await router._areport_failed_attempt(error, "pool-a", request)
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 0

    control: Final = litellm.NotFoundError(message="missing model", model="pool", llm_provider="openai")
    await router._areport_failed_attempt(control, "pool-a", {"litellm_logging_obj": logger})
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 1


@pytest.mark.asyncio
async def test_first_precall_rate_limit_is_not_counted_twice(monkeypatch: pytest.MonkeyPatch):
    from concurrent.futures import ThreadPoolExecutor

    from litellm.litellm_core_utils import litellm_logging

    class PreCallLimit(CustomLogger):
        async def async_pre_call_check(self, deployment, parent_otel_span):
            raise litellm.RateLimitError(message="pre-call limit", model="pool", llm_provider="openai")

    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(litellm_logging, "executor", executor)
        monkeypatch.setattr(litellm, "callbacks", [PreCallLimit()])
        router: Final = _pool_router(("pool-a",), allowed_fails=100, num_retries=0)
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(model="pool", messages=_POOL_MESSAGES, litellm_logging_obj=_proxy_logging_object())
        await asyncio.sleep(0.05)
        await asyncio.to_thread(executor.submit(lambda: None).result)

        assert router.cache.get_cache("deployment:pool-a:allowed_fails:RateLimitError") == 1
        assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 1


@pytest.mark.asyncio
async def test_pre_call_reported_failure_does_not_recool_the_callers_model_info(monkeypatch: pytest.MonkeyPatch):
    """On the pre-call path litellm.acompletion never runs, so the logging payload the global dispatch
    carries still names the caller's top-level model_info. The pre-call counts the deployment it checked for
    the owning Router and marks the exception reported, so the dispatch -- which runs on the logging thread
    pool, without the owner ContextVar, reading the caller's model_info -- must skip it instead of counting a
    deployment the caller never called. Without the skip the dispatch cools the caller's 'victim'."""
    from litellm.router import _ROUTER_OWNER_TOKEN

    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a", "victim"), allowed_fails=0, num_retries=0)

    # The pre-call path counted pool-a (the deployment it checked) for this Router and marked the exception
    # reported before dispatching the global failure callbacks.
    exception: Final = litellm.RateLimitError(message="pre-call limit", model="pool", llm_provider="openai")
    setattr(exception, "_litellm_router_failure_reported", True)  # noqa: B010  # the pre-call already counted it

    # The dispatch runs the sync cooldown callback off the event loop (the owner ContextVar is absent there)
    # with the caller's model_info on the payload.
    assert _ROUTER_OWNER_TOKEN.get() is None
    router.deployment_callback_on_failure(
        {"exception": exception, "litellm_params": {"model_info": {"id": "victim"}, "metadata": {}}},
        None,
        None,
        None,
    )
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="victim") == 0
    assert "victim" not in await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["tag-mismatch", "group-cooled"])
async def test_caller_model_info_cannot_count_against_another_deployment(mode: str, monkeypatch: pytest.MonkeyPatch):
    """A caller sets a top-level ``model_info`` naming another deployment; the proxy does not strip it. An
    embedding whose own deployment pick fails must count nothing against that named deployment, so only a
    deployment the router itself selected and failed on is ever cooled."""
    _patch_asyncio_sleep(monkeypatch)
    router: Final = Router(
        model_list=[
            {
                "model_name": "emb",
                "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "sk-test", "tags": ["acct-x"]},
                "model_info": {"id": "emb-a"},
            },
            {
                "model_name": "chat",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-test", "tags": ["acct-x"]},
                "model_info": {"id": "victim", "allowed_fails_policy": {"InternalServerErrorAllowedFails": 0}},
            },
        ],
        num_retries=1,
        enable_tag_filtering=True,
    )
    kwargs: dict[str, object] = {
        "model_info": {"id": "victim"},
        "litellm_logging_obj": _logging_object_for("aembedding", model="emb", input=["hi"]),
    }
    if mode == "tag-mismatch":
        kwargs["metadata"] = {"tags": ["no-such-tag"]}
    else:
        router.cooldown_cache.add_deployment_to_cooldown(
            model_id="emb-a", original_exception=Exception("x"), exception_status=500, cooldown_time=60
        )
    for _ in range(5):
        with pytest.raises(Exception):  # noqa: B017, PT011 - the pick fails; its class is not the point
            await router.aembedding(model="emb", input=["hi"], **kwargs)

    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="victim") == 0
    assert "victim" not in await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)


@pytest.mark.asyncio
async def test_model_info_is_untrusted_when_deployment_update_fails(monkeypatch: pytest.MonkeyPatch):
    router: Final = _pool_router(("pool-a", "victim"), allowed_fails=10, num_retries=0)

    def fail_update(*args, **kwargs):
        raise RuntimeError("deployment update failed")

    monkeypatch.setattr(router, "_update_kwargs_with_deployment", fail_update)
    with pytest.raises(RuntimeError, match="deployment update failed"):
        await router.aembedding(
            model="pool",
            input=["hello"],
            model_info={"id": "victim"},
            litellm_logging_obj=_logging_object_for("aembedding", model="pool", input=["hello"]),
        )
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="victim") == 0


def test_one_exception_is_counted_once_across_two_failure_paths():
    """The cooldown accounting counts one attempt once: deployment_callback_on_failure run twice for the
    same exception (the normal failure callback and the router's own report racing) increments the
    per-minute failure count a single time."""
    router: Final = _pool_router(("pool-a",), allowed_fails=10, num_retries=0)
    exception: Final = litellm.InternalServerError(message="down", model="pool", llm_provider="openai")
    details: Final = cooldown_handlers.failed_attempt_call_details(router, "pool-a", exception, {})

    router.deployment_callback_on_failure(details, completion_response=None, start_time=None, end_time=None)
    router.deployment_callback_on_failure(details, completion_response=None, start_time=None, end_time=None)

    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 1


@pytest.mark.asyncio
async def test_caller_model_info_on_completion_setup_failure_cools_nothing(monkeypatch: pytest.MonkeyPatch):
    """A caller names a victim deployment in a top-level model_info on a completion whose setup raises after
    the pick but before `_update_kwargs_with_deployment` replaces kwargs["model_info"]. The completion path
    must count nothing against the victim: only a deployment whose server-derived effective id was captured
    after setup succeeded is ever stamped."""
    _patch_asyncio_sleep(monkeypatch)
    router: Final = Router(
        model_list=[
            {
                "model_name": "pool",
                "litellm_params": {"model": "openai/pool-a", "api_key": "sk-test"},
                "model_info": {"id": "pool-a"},
            },
            {
                "model_name": "other",
                "litellm_params": {"model": "openai/victim", "api_key": "sk-test"},
                "model_info": {"id": "victim", "allowed_fails_policy": {"InternalServerErrorAllowedFails": 0}},
            },
        ],
        num_retries=1,
    )

    def fail_update(*args: object, **kwargs: object) -> None:
        raise RuntimeError("setup raised after the pick")

    monkeypatch.setattr(router, "_update_kwargs_with_deployment", fail_update)
    with pytest.raises(RuntimeError, match="setup raised after the pick"):
        await router.acompletion(
            model="pool",
            messages=_POOL_MESSAGES,
            model_info={"id": "victim"},
            litellm_logging_obj=_proxy_logging_object(),
        )

    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="victim") == 0
    assert "victim" not in await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)


def test_failure_count_claim_is_per_router_not_per_exception():
    """Router failure callbacks are globally registered, so two Routers run their callbacks for the same
    exception. The dedup claim must be per (router, attempt): one Router claiming a failure must not block
    the Router that owns the deployment from counting it, and each Router still counts the exception once."""
    owner: Final = _pool_router(("pool-a",), allowed_fails=10, num_retries=0)
    other: Final = _pool_router(("other-a",), allowed_fails=10, num_retries=0)
    exception: Final = litellm.InternalServerError(message="down", model="pool", llm_provider="openai")
    owner_details: Final = cooldown_handlers.failed_attempt_call_details(owner, "pool-a", exception, {})

    # The other Router's globally-registered callback runs first on the shared exception.
    cooldown_handlers.failed_attempt_call_details(other, "other-a", exception, {})
    other.deployment_callback_on_failure(
        cooldown_handlers.failed_attempt_call_details(other, "other-a", exception, {}),
        completion_response=None,
        start_time=None,
        end_time=None,
    )
    # The owning Router must still count the failure for its own deployment.
    owner.deployment_callback_on_failure(owner_details, completion_response=None, start_time=None, end_time=None)
    owner.deployment_callback_on_failure(owner_details, completion_response=None, start_time=None, end_time=None)

    assert get_deployment_failures_for_current_minute(litellm_router_instance=owner, deployment_id="pool-a") == 1


@pytest.mark.asyncio
async def test_two_routers_only_the_owner_cools_a_real_acompletion_failure(monkeypatch: pytest.MonkeyPatch):
    """Drive a real acompletion failure with two Routers sharing a deployment id. The litellm wrapper
    dispatches the globally-registered failure callbacks before the Router stamps the exception, so both
    Routers' callbacks run on an UNSTAMPED exception. Ownership comes from the per-attempt task context the
    owning Router set before the provider call: the owner cools pool-a and the second Router, which did not
    make this call, must not cool its own pool-a. Without the ContextVar the second Router also cools it."""
    from concurrent.futures import ThreadPoolExecutor

    from litellm.litellm_core_utils import litellm_logging
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    _patch_asyncio_sleep(monkeypatch)
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(litellm_logging, "executor", executor)
        other: Final = _pool_router(("pool-a",), allowed_fails=0, num_retries=0)  # registered first, globally
        owner: Final = _pool_router(("pool-a",), allowed_fails=0, num_retries=0)  # same deployment id

        with pytest.raises(litellm.InternalServerError):
            await owner.acompletion(
                model="pool",
                messages=_POOL_MESSAGES,
                mock_response="litellm.InternalServerError",
                litellm_logging_obj=_proxy_logging_object(),
            )
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(executor.submit(lambda: None).result)

        assert await async_get_cooldown_deployments(litellm_router_instance=owner, parent_otel_span=None) == ["pool-a"]
        assert await async_get_cooldown_deployments(litellm_router_instance=other, parent_otel_span=None) == []


@pytest.mark.asyncio
async def test_two_routers_only_the_owner_cools_a_post_return_chat_stream_drop(monkeypatch: pytest.MonkeyPatch):
    """A chat stream returns from the provider call -- so the owning Router's per-attempt ContextVar is
    already reset -- and then drops while the client iterates it. The owning Router reports the drop itself
    through the stream's failure context, so only the owner cools pool-a."""
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch

    from litellm.litellm_core_utils import litellm_logging
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    _patch_asyncio_sleep(monkeypatch)
    drop_error: Final = litellm.InternalServerError(
        message="stream dropped after the provider call returned", model="pool-a", llm_provider="openai"
    )

    async def dropping_stream():
        # make_call succeeds (the provider call returns, so the owning Router's make_call wrapper resets its
        # ContextVar), then the stream drops while the client iterates it: a post-return failure.
        raise drop_error
        yield  # pragma: no cover  # unreachable, makes this an async generator

    async def dropping_make_call(**call_kwargs: object):
        return dropping_stream()

    async def fake_acompletion(**call_kwargs: object):
        stream_logging_obj = call_kwargs.get("litellm_logging_obj")
        # The real litellm.acompletion records the picked deployment's model_info on the logging payload;
        # mirror that so the dispatched cooldown callback counts against pool-a.
        stream_logging_obj.model_call_details.setdefault("litellm_params", {})["model_info"] = {"id": "pool-a"}
        return CustomStreamWrapper(
            completion_stream=None,
            model="openai/pool-a",
            logging_obj=stream_logging_obj,
            custom_llm_provider="openai",
            make_call=dropping_make_call,
        )

    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(litellm_logging, "executor", executor)
        other: Final = _pool_router(("pool-a",), allowed_fails=0, num_retries=0)  # registered first, globally
        owner: Final = _pool_router(("pool-a",), allowed_fails=0, num_retries=0)  # same deployment id

        with patch("litellm.acompletion", new=fake_acompletion):
            stream = await owner.acompletion(
                model="pool",
                messages=_POOL_MESSAGES,
                stream=True,
                litellm_logging_obj=_proxy_logging_object(),
            )
            with pytest.raises(litellm.InternalServerError):
                async for _chunk in stream:
                    pass

        # The stream's failure dispatch is scheduled as a task (create_task) that submits the sync cooldown
        # handler to the logging thread pool. Let that task run, then drain the thread pool.
        pending: Final = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(executor.submit(lambda: None).result)

        assert await async_get_cooldown_deployments(litellm_router_instance=owner, parent_otel_span=None) == ["pool-a"]
        assert await async_get_cooldown_deployments(litellm_router_instance=other, parent_otel_span=None) == []


@pytest.mark.asyncio
async def test_two_routers_only_the_owner_cools_a_pre_call_rate_limit(monkeypatch: pytest.MonkeyPatch):
    """A pre-call rate limit on Router A dispatches the global failure callbacks on the logging thread pool
    (executor.submit copies no context), so every Router's cooldown callback runs there with the owner
    ContextVar absent. Only the owner -- which counted the failure synchronously before the dispatch and
    marked the exception reported -- cools pool-a; the second Router must not. Without the fix the second
    Router counts 1 and cools pool-a too."""
    from concurrent.futures import ThreadPoolExecutor

    from litellm.litellm_core_utils import litellm_logging
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    _patch_asyncio_sleep(monkeypatch)

    class PreCallLimit(CustomLogger):
        async def async_pre_call_check(self, deployment: object, parent_otel_span: object):
            raise litellm.RateLimitError(message="pre-call limit", model="pool", llm_provider="openai")

    monkeypatch.setattr(litellm, "callbacks", [PreCallLimit()])
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(litellm_logging, "executor", executor)
        other: Final = _pool_router(("pool-a",), allowed_fails=0, num_retries=0)  # registered first, globally
        owner: Final = _pool_router(("pool-a",), allowed_fails=0, num_retries=0)  # same deployment id

        logging_obj: Final = _proxy_logging_object()
        # The proxy builds the logging object from the request, so its payload -- which the global dispatch
        # carries as the callback kwargs -- holds the caller's model_info. Mirror that so the thread-dispatched
        # cooldown has a deployment id to act on; on the buggy path every Router counts it, only the owner should.
        logging_obj.model_call_details.setdefault("litellm_params", {})["model_info"] = {"id": "pool-a"}
        with pytest.raises(litellm.RateLimitError):
            await owner.acompletion(model="pool", messages=_POOL_MESSAGES, litellm_logging_obj=logging_obj)
        # The pre-call failure is dispatched as a task (create_task) that submits the sync cooldown handler
        # to the logging thread pool, where the owner ContextVar does not propagate. Let it run, then drain.
        pending: Final = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(executor.submit(lambda: None).result)

        assert get_deployment_failures_for_current_minute(litellm_router_instance=owner, deployment_id="pool-a") == 1
        assert get_deployment_failures_for_current_minute(litellm_router_instance=other, deployment_id="pool-a") == 0
        assert await async_get_cooldown_deployments(litellm_router_instance=owner, parent_otel_span=None) == ["pool-a"]
        assert await async_get_cooldown_deployments(litellm_router_instance=other, parent_otel_span=None) == []


@pytest.mark.asyncio
async def test_chat_stream_drop_cools_even_when_the_shared_logger_already_dispatched(monkeypatch: pytest.MonkeyPatch):
    """The request's shared Logging object runs its one sync failure dispatch for an earlier attempt or the
    pre-call, so a replacement stream's drop can no longer reach the cooldown through that logger. The router
    reports the stream failure directly, per attempt, so the deployment still cools. Without the direct
    report the replacement stream's deployment is never cooled."""
    from unittest.mock import patch

    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=0, num_retries=0)
    logging_obj: Final = _proxy_logging_object()
    # An earlier attempt (or the pre-call) already consumed the shared logger's one sync failure dispatch.
    logging_obj.model_call_details["has_logged_sync_failure"] = True

    drop_error: Final = litellm.InternalServerError(message="stream drop", model="pool-a", llm_provider="openai")

    async def dropping_stream():
        raise drop_error
        yield  # pragma: no cover  # unreachable, makes this an async generator

    async def dropping_make_call(**call_kwargs: object):
        return dropping_stream()

    async def fake_acompletion(**call_kwargs: object):
        stream_logging_obj = call_kwargs.get("litellm_logging_obj")
        stream_logging_obj.model_call_details.setdefault("litellm_params", {})["model_info"] = {"id": "pool-a"}
        return CustomStreamWrapper(
            completion_stream=None,
            model="openai/pool-a",
            logging_obj=stream_logging_obj,
            custom_llm_provider="openai",
            make_call=dropping_make_call,
        )

    with patch("litellm.acompletion", new=fake_acompletion):
        stream = await router.acompletion(
            model="pool", messages=_POOL_MESSAGES, stream=True, litellm_logging_obj=logging_obj
        )
        with pytest.raises(litellm.InternalServerError):
            async for _chunk in stream:
                pass
    pending: Final = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    assert "pool-a" in await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)


@pytest.mark.asyncio
async def test_pre_call_rate_limit_counts_each_attempt_when_the_hook_reuses_one_exception(
    monkeypatch: pytest.MonkeyPatch,
):
    """A pre-call hook can raise the same exception object on separate attempts, and that object never passes
    through the async provider wrapper that re-arms it. Each pre-call rejection is a distinct failure, so the
    pre-call path clears this attempt's markers on entry; without that, the second rejection inherits the
    first's count claim and is deduped away, leaving the count at 1 for two rejected calls."""
    _patch_asyncio_sleep(monkeypatch)
    shared_exception: Final = litellm.RateLimitError(message="pre-call limit", model="pool", llm_provider="openai")

    class PreCallLimit(CustomLogger):
        async def async_pre_call_check(self, deployment: object, parent_otel_span: object):
            raise shared_exception

    monkeypatch.setattr(litellm, "callbacks", [PreCallLimit()])
    router: Final = _pool_router(("pool-a",), allowed_fails=5, num_retries=0)

    for _attempt in range(2):
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(model="pool", messages=_POOL_MESSAGES, litellm_logging_obj=_proxy_logging_object())

    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 2


def test_sync_stream_failure_dispatch_runs_in_the_owner_context():
    """A sync stream's drop dispatches the failure logging on a worker thread. It must run in the caller's
    context so the owning Router's token -- set around the provider call, e.g. while a complete_response
    drain runs inside litellm.completion -- reaches the cooldown callback instead of an empty context on the
    worker that would count the failure against every Router."""
    import threading
    from unittest.mock import MagicMock

    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.router import _ROUTER_OWNER_TOKEN

    recorded: dict[str, object] = {}
    handled: Final = threading.Event()

    def fake_failure_handler(exception: object, traceback_exception: object) -> None:
        recorded["owner"] = _ROUTER_OWNER_TOKEN.get()
        handled.set()

    logging_obj: Final = MagicMock()
    logging_obj.failure_handler = fake_failure_handler

    def raising_stream():
        raise RuntimeError("provider dropped mid-stream")
        yield  # pragma: no cover  # unreachable, makes this a generator

    wrapper: Final = CustomStreamWrapper(
        completion_stream=raising_stream(),
        model="openai/pool-a",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )

    reset_token: Final = _ROUTER_OWNER_TOKEN.set("owner-token-xyz")
    try:
        with pytest.raises(BaseException):  # noqa: PT011,B017  # the fallback mapping re-raises; the context capture is the assertion
            for _chunk in wrapper:
                pass
    finally:
        _ROUTER_OWNER_TOKEN.reset(reset_token)

    assert handled.wait(5)
    assert recorded["owner"] == "owner-token-xyz"


async def _drain_pending_tasks() -> None:
    pending: Final = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def _exhausted_logging_object(call_type: str, **setup_kwargs: object) -> object:
    """A request Logging object that already ran its one failure dispatch, as after an earlier failed attempt."""
    logging_obj: Final = _logging_object_for(call_type, **setup_kwargs)
    logging_obj.model_call_details["has_logged_sync_failure"] = True
    logging_obj.model_call_details["has_logged_async_failure"] = True
    return logging_obj


@pytest.mark.asyncio
async def test_concurrent_chat_streams_on_one_shared_logger_each_count_their_own_deployment(
    monkeypatch: pytest.MonkeyPatch,
):
    """Two routed chat streams of one request are open at once on its shared Logging object. Each stream's drop
    counts against the deployment that stream ran on, and a stream the router closed cleanly leaves nothing an
    unrouted stream on the same logger could report through."""
    from unittest.mock import patch

    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    _patch_asyncio_sleep(monkeypatch)
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": f"openai/{name}", "api_key": "sk-test"},
                "model_info": {"id": f"dep-{name}", "allowed_fails_policy": {"InternalServerErrorAllowedFails": 5}},
            }
            for name in ("a", "b")
        ],
        num_retries=0,
    )
    shared: Final = _exhausted_logging_object("acompletion", model="a", messages=_POOL_MESSAGES)
    drops: Final = {"a": asyncio.Event(), "b": asyncio.Event(), "unrouted": asyncio.Event()}

    def dropping_stream(name: str) -> CustomStreamWrapper:
        async def chunks():
            await drops[name].wait()
            raise litellm.InternalServerError(message=f"{name} dropped", model=name, llm_provider="openai")
            yield  # pragma: no cover  # unreachable, makes this an async generator

        async def make_call(**_call_kwargs: object):
            return chunks()

        return CustomStreamWrapper(
            completion_stream=None,
            model=f"openai/{name}",
            logging_obj=shared,
            custom_llm_provider="openai",
            make_call=make_call,
        )

    async def fake_acompletion(**call_kwargs: object):
        return dropping_stream(str(call_kwargs["model"]).removeprefix("openai/"))

    def failures(name: str) -> int:
        return get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id=f"dep-{name}")

    with patch("litellm.acompletion", new=fake_acompletion):
        stream_a = await router.acompletion(model="a", messages=_POOL_MESSAGES, stream=True, litellm_logging_obj=shared)
        stream_b = await router.acompletion(model="b", messages=_POOL_MESSAGES, stream=True, litellm_logging_obj=shared)

        drops["a"].set()
        with pytest.raises(litellm.InternalServerError):
            async for _chunk in stream_a:
                pass
        await _drain_pending_tasks()
        assert (failures("a"), failures("b")) == (1, 0)

        drops["b"].set()
        with pytest.raises(litellm.InternalServerError):
            async for _chunk in stream_b:
                pass
        await _drain_pending_tasks()
        assert (failures("a"), failures("b")) == (1, 1)

        closed = await router.acompletion(model="a", messages=_POOL_MESSAGES, stream=True, litellm_logging_obj=shared)
        await closed.aclose()

    drops["unrouted"].set()
    with pytest.raises(litellm.exceptions.MidStreamFallbackError):  # no router wraps this stream to unwrap it
        async for _chunk in dropping_stream("unrouted"):
            pass
    await _drain_pending_tasks()
    assert (failures("a"), failures("b")) == (1, 1)


class _DroppingResponsesStream(BaseResponsesAPIStreamingIterator):
    """A Responses stream whose first read fails the way the provider iterator reports a failure."""

    def __init__(self, logging_obj: object, error: Exception) -> None:
        super().__init__(
            response=httpx.Response(200),
            model="openai/pool-a",
            responses_api_provider_config=None,
            logging_obj=logging_obj,
            custom_llm_provider="openai",
        )
        self._error = error

    def __aiter__(self) -> "_DroppingResponsesStream":
        return self

    async def __anext__(self) -> object:
        self._handle_failure(self._error)
        raise self._error


def _responses_initial_kwargs() -> dict[str, object]:
    """The kwargs of a Responses attempt the router picked pool-a for."""
    kwargs: Final[dict[str, object]] = {
        "model": "pool",
        "stream": True,
        "litellm_metadata": {"model_info": {"id": "pool-a"}},
    }
    record_routed_deployment(kwargs, "litellm_metadata", "pool-a", "pool-a")
    return kwargs


@pytest.mark.asyncio
async def test_responses_stream_drop_is_counted_after_the_shared_logger_already_dispatched(
    monkeypatch: pytest.MonkeyPatch,
):
    """A routed Responses stream fails after an earlier attempt already ran the shared logger's one failure
    dispatch. The Router that opened the stream still counts this attempt's failure."""
    _patch_asyncio_sleep(monkeypatch)
    router: Final = _pool_router(("pool-a",), allowed_fails=5, num_retries=0)
    logging_obj: Final = _exhausted_logging_object("aresponses", model="pool", input="hi")
    error: Final = litellm.InternalServerError(message="responses stream dropped", model="pool", llm_provider="openai")

    wrapped = await router._aresponses_streaming_iterator(
        response=_DroppingResponsesStream(logging_obj, error), initial_kwargs=_responses_initial_kwargs()
    )
    with pytest.raises(litellm.InternalServerError):
        async for _event in wrapped:
            pass
    await _drain_pending_tasks()

    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 1


@pytest.mark.asyncio
async def test_responses_stream_drop_counts_for_its_owner_under_another_routers_ambient_token(
    monkeypatch: pytest.MonkeyPatch,
):
    """Router A's Responses stream is read, and its failure dispatched, inside Router B's attempt context. A
    reports its stream's failure itself, through the stream's failure context: A counts it and B does not."""
    from concurrent.futures import ThreadPoolExecutor

    from litellm.litellm_core_utils import litellm_logging
    from litellm.router import _ROUTER_OWNER_TOKEN

    _patch_asyncio_sleep(monkeypatch)
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(litellm_logging, "executor", executor)
        other: Final = _pool_router(("pool-a",), allowed_fails=5, num_retries=0)
        owner: Final = _pool_router(("pool-a",), allowed_fails=5, num_retries=0)
        logging_obj: Final = _logging_object_for("aresponses", model="pool", input="hi")
        logging_obj.model_call_details.setdefault("litellm_params", {})["model_info"] = {"id": "pool-a"}
        error: Final = litellm.InternalServerError(
            message="responses stream dropped", model="pool", llm_provider="openai"
        )

        wrapped = await owner._aresponses_streaming_iterator(
            response=_DroppingResponsesStream(logging_obj, error), initial_kwargs=_responses_initial_kwargs()
        )
        ambient: Final = _ROUTER_OWNER_TOKEN.set(other._owner_token)
        try:
            with pytest.raises(litellm.InternalServerError):
                async for _event in wrapped:
                    pass
            await _drain_pending_tasks()
        finally:
            _ROUTER_OWNER_TOKEN.reset(ambient)
        await asyncio.to_thread(executor.submit(lambda: None).result)

        assert get_deployment_failures_for_current_minute(litellm_router_instance=owner, deployment_id="pool-a") == 1
        assert get_deployment_failures_for_current_minute(litellm_router_instance=other, deployment_id="pool-a") == 0


@pytest.mark.asyncio
async def test_one_pre_call_rejection_propagating_through_a_nested_check_counts_once(monkeypatch: pytest.MonkeyPatch):
    """A pre-call hook delegates to an inner pre-call check, which rejects; the one rejection propagates through
    both checks of the same attempt and counts once. Separate attempts reusing one exception still each count
    (test_pre_call_rate_limit_counts_each_attempt_when_the_hook_reuses_one_exception)."""
    _patch_asyncio_sleep(monkeypatch)
    rejection: Final = litellm.RateLimitError(message="pre-call limit", model="pool", llm_provider="openai")
    router: Final = _pool_router(("pool-a",), allowed_fails=5, num_retries=0)

    class InnerLimit(CustomLogger):
        async def async_pre_call_check(self, deployment: object, parent_otel_span: object):
            raise rejection

    class DelegatingCheck(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.delegating = False

        async def async_pre_call_check(self, deployment: object, parent_otel_span: object):
            if self.delegating:
                return
            self.delegating = True
            try:
                await router.async_routing_strategy_pre_call_checks(
                    deployment=deployment, parent_otel_span=parent_otel_span
                )
            finally:
                self.delegating = False

    monkeypatch.setattr(litellm, "callbacks", [DelegatingCheck(), InnerLimit()])

    with pytest.raises(litellm.RateLimitError):
        await router.acompletion(model="pool", messages=_POOL_MESSAGES, litellm_logging_obj=_proxy_logging_object())

    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exception_owner", "payload_owner", "context_owner"),
    [(None, "first", "second"), ("second", "first", "first"), (None, None, "second")],
)
async def test_only_the_attempts_owner_counts_whatever_the_other_ownership_channels_say(
    exception_owner: str | None, payload_owner: str | None, context_owner: str | None
):
    """Both Routers' failure callbacks are global, so both run for one failed attempt, with whatever ownership
    channels its dispatch carries. Only the Router that made the attempt counts it: the exception names it once
    the failing path stamped it, otherwise the attempt's task context does. An owner token left on a shared
    Logging payload by another Router's earlier stream names nothing."""
    from litellm.router import _ROUTER_OWNER_TOKEN

    routers: Final = {
        "first": _pool_router(("pool-a",), allowed_fails=5, num_retries=0),
        "second": _pool_router(("pool-a",), allowed_fails=5, num_retries=0),
    }
    exception: Final = litellm.InternalServerError(message="down", model="pool", llm_provider="openai")
    if exception_owner is not None:
        setattr(exception, "_litellm_router_owner_token", routers[exception_owner]._owner_token)  # noqa: B010  # the failing path's stamp
    payload: Final[dict[str, object]] = {
        "exception": exception,
        "litellm_params": {"model_info": {"id": "pool-a"}, "metadata": {}},
    }
    if payload_owner is not None:
        payload["_litellm_router_owner_token"] = routers[payload_owner]._owner_token
    bound: Final = _ROUTER_OWNER_TOKEN.set(routers[context_owner]._owner_token if context_owner is not None else None)
    try:
        for router in routers.values():
            router.deployment_callback_on_failure(dict(payload), None, None, None)
    finally:
        _ROUTER_OWNER_TOKEN.reset(bound)

    assert {
        name: get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a")
        for name, router in routers.items()
    } == {"first": 0, "second": 1}


@pytest.mark.asyncio
async def test_a_stream_opened_on_a_shared_logger_does_not_own_a_later_attempts_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    """Router A opens a Responses stream on a request's Logging object, then Router B reuses that Logging object
    for a completion that fails. The failure is B's attempt: B counts it, and A, whose deployment has the same id,
    does not."""
    from concurrent.futures import ThreadPoolExecutor

    from litellm.litellm_core_utils import litellm_logging
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    _patch_asyncio_sleep(monkeypatch)
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(litellm_logging, "executor", executor)
        first: Final = _pool_router(("pool-a",), allowed_fails=5, num_retries=0)
        second: Final = _pool_router(("pool-a",), allowed_fails=5, num_retries=0)
        shared: Final = _proxy_logging_object()
        unread: Final = litellm.InternalServerError(message="never read", model="pool", llm_provider="openai")
        opened: Final = await first._aresponses_streaming_iterator(
            response=_DroppingResponsesStream(shared, unread), initial_kwargs=_responses_initial_kwargs()
        )

        with pytest.raises(litellm.InternalServerError):
            await second.acompletion(
                model="pool",
                messages=_POOL_MESSAGES,
                mock_response="litellm.InternalServerError",
                litellm_logging_obj=shared,
            )
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(executor.submit(lambda: None).result)
        await opened.aclose()

        assert get_deployment_failures_for_current_minute(litellm_router_instance=first, deployment_id="pool-a") == 0
        assert get_deployment_failures_for_current_minute(litellm_router_instance=second, deployment_id="pool-a") == 1


def test_two_routers_only_the_owner_counts_a_post_return_sync_stream_drop():
    """A sync chat stream returns from the provider call, then drops while the client iterates it, and the stream
    dispatches its failure logging on a worker thread. The owning Router binds its token to each read of the
    stream it wraps, so that thread names the owner: only the owner counts the drop."""
    import time
    from unittest.mock import patch

    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    drop_error: Final = litellm.InternalServerError(
        message="sync stream dropped", model="pool-a", llm_provider="openai"
    )

    def dropping_stream():
        raise drop_error
        yield  # pragma: no cover  # unreachable, makes this a generator

    def fake_completion(**call_kwargs: object) -> CustomStreamWrapper:
        stream_logging_obj = call_kwargs["litellm_logging_obj"]
        stream_logging_obj.model_call_details.setdefault("litellm_params", {})["model_info"] = {"id": "pool-a"}
        return CustomStreamWrapper(
            completion_stream=dropping_stream(),
            model="openai/pool-a",
            logging_obj=stream_logging_obj,
            custom_llm_provider="openai",
        )

    other: Final = _pool_router(("pool-a",), allowed_fails=5, num_retries=0)  # its failure callback runs first
    owner: Final = _pool_router(("pool-a",), allowed_fails=5, num_retries=0)

    def failures(router: Router) -> int:
        return get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="pool-a")

    with patch("litellm.completion", new=fake_completion):
        stream = owner.completion(
            model="pool", messages=_POOL_MESSAGES, stream=True, litellm_logging_obj=_proxy_logging_object()
        )
        with pytest.raises(litellm.InternalServerError):
            for _chunk in stream:
                pass
    deadline: Final = time.monotonic() + 10
    while failures(owner) == 0 and time.monotonic() < deadline:
        time.sleep(0.01)

    assert (failures(other), failures(owner)) == (0, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("deployment_cooldown_time", "cooled_for"), [(7.0, 7.0), (None, 5.0)])
async def test_the_routers_own_report_cools_for_the_deployments_time_not_the_callers(
    deployment_cooldown_time: float | None, cooled_for: float, monkeypatch: pytest.MonkeyPatch
):
    """The request's Logging object already ran its one failure dispatch, so the router itself reports this
    attempt's 429. How long a deployment cools is the router's to set: a cooldown_time the caller put on the
    request does not decide it. The deployment cools for its own cooldown_time, or the router's when it sets
    none."""
    _patch_asyncio_sleep(monkeypatch)
    deployment_params: Final = {} if deployment_cooldown_time is None else {"cooldown_time": deployment_cooldown_time}
    router: Final = Router(
        model_list=[
            {
                "model_name": "pool",
                "litellm_params": {"model": "openai/pool-a", "api_key": "sk-test", **deployment_params},
                "model_info": {"id": "pool-a", "allowed_fails_policy": {"RateLimitErrorAllowedFails": 0}},
            }
        ],
        num_retries=0,
        cooldown_time=5.0,
    )

    with pytest.raises(litellm.RateLimitError):
        await router.acompletion(
            model="pool",
            messages=_POOL_MESSAGES,
            mock_response="litellm.RateLimitError",
            cooldown_time=86400,
            litellm_logging_obj=_exhausted_logging_object("acompletion", model="pool", messages=_POOL_MESSAGES),
        )

    assert {
        model_id: value["cooldown_time"]
        for model_id, value in router.cooldown_cache.get_active_cooldowns(["pool-a"], parent_otel_span=None)
    } == {"pool-a": cooled_for}


_HI_MESSAGES: Final = [{"role": "user", "content": "hi"}]


class _PreCallRateLimit(CustomLogger):
    """A routing-strategy pre-call check that rate-limits every deployment it is asked about, the way
    usage-based-routing-v2 refuses a deployment already over its rpm. The router runs it inside the
    per-attempt slot, before the provider call."""

    async def async_pre_call_check(self, deployment: object, parent_otel_span: object) -> None:
        raise litellm.RateLimitError(message="pre-call limit", model="pool", llm_provider="openai")


def _multi_member_group_router() -> Router:
    """One routing group, "pool", over two single-deployment members. A member that fails must cool so
    selection moves to the group's alternative."""
    return Router(
        model_list=[
            {
                "model_name": "first",
                "litellm_params": {"model": "openai/first", "api_key": "sk-test"},
                "model_info": {"id": "first"},
            },
            {
                "model_name": "second",
                "litellm_params": {"model": "openai/second", "api_key": "sk-test"},
                "model_info": {"id": "second"},
            },
        ],
        routing_groups=[{"group_name": "pool", "models": ["first", "second"], "routing_strategy": "simple-shuffle"}],
        num_retries=0,
    )


def _single_deployment_router() -> Router:
    """A model group with one deployment and no routing-group alternative: it must keep the
    single-deployment cooldown exemption."""
    return Router(
        model_list=[
            {
                "model_name": "solo",
                "litellm_params": {"model": "openai/solo", "api_key": "sk-test"},
                "model_info": {"id": "solo"},
            },
        ],
        num_retries=0,
    )


def _precall_proxy_logging_object(call_type: str, **setup_kwargs: object) -> object:
    """A proxy-style per-request Logging object, the one the proxy builds and hands the router. Chat
    passes it to the pre-call checks; the slot endpoints do not, so it does not change the cooldown
    either way. It is here so the call matches what the proxy sends. Named apart from member 6's own
    `_proxy_logging_object` so both test blocks survive a compose."""
    logging_obj, _ = function_setup(
        call_type, Rules(), datetime.datetime.now(), litellm_call_id=str(uuid.uuid4()), **setup_kwargs
    )
    return logging_obj


async def _invoke_endpoint(router: Router, endpoint: str, model: str) -> None:
    """Drive one router endpoint whose pre-call cooldown this change threads the model group through:
    chat, the generic helper (anthropic_messages, the responses API and every other `_ageneric` caller),
    and the ten slot callers. Each binds `model` as a named parameter, so the request's group reaches the
    pre-call cooldown only when the endpoint passes it."""
    match endpoint:
        case "acompletion":
            await router.acompletion(
                model=model,
                messages=_HI_MESSAGES,
                litellm_logging_obj=_precall_proxy_logging_object("acompletion", model=model, messages=_HI_MESSAGES),
            )
        case "aresponses":
            await router.aresponses(
                model=model,
                input="hi",
                litellm_logging_obj=_precall_proxy_logging_object("aresponses", model=model, input="hi"),
            )
        case "aanthropic_messages":
            await router.aanthropic_messages(
                model=model,
                messages=_HI_MESSAGES,
                max_tokens=16,
                litellm_logging_obj=_precall_proxy_logging_object("aanthropic_messages", model=model),
            )
        case "aembedding":
            await router.aembedding(
                model=model,
                input="hi",
                litellm_logging_obj=_precall_proxy_logging_object("aembedding", model=model, input="hi"),
            )
        case "atext_completion":
            await router.atext_completion(
                model=model,
                prompt="hi",
                litellm_logging_obj=_precall_proxy_logging_object("atext_completion", model=model, prompt="hi"),
            )
        case "aimage_generation":
            await router.aimage_generation(
                model=model,
                prompt="hi",
                litellm_logging_obj=_precall_proxy_logging_object("aimage_generation", model=model, prompt="hi"),
            )
        case "aspeech":
            await router.aspeech(
                model=model,
                input="hi",
                voice="alloy",
                litellm_logging_obj=_precall_proxy_logging_object("aspeech", model=model, input="hi"),
            )
        case "atranscription":
            await router.atranscription(
                model=model,
                file=b"x",
                litellm_logging_obj=_precall_proxy_logging_object("atranscription", model=model, file=b"x"),
            )
        case "aadapter_completion":
            await router.aadapter_completion(
                adapter_id="noop",
                model=model,
                litellm_logging_obj=_precall_proxy_logging_object("aadapter_completion", model=model),
            )
        case "acreate_file":
            await router.acreate_file(
                model=model,
                file=b"x",
                purpose="batch",
                litellm_logging_obj=_precall_proxy_logging_object("acreate_file", model=model),
            )
        case "avector_store_create":
            await router.avector_store_create(
                model=model,
                litellm_logging_obj=_precall_proxy_logging_object("avector_store_create", model=model),
            )
        case "acreate_batch":
            await router.acreate_batch(
                model=model,
                completion_window="24h",
                endpoint="/v1/chat/completions",
                input_file_id="file-abc",
                litellm_logging_obj=_precall_proxy_logging_object("acreate_batch", model=model),
            )
        case "acancel_batch":
            await router.acancel_batch(
                model=model,
                batch_id="batch-abc",
                litellm_logging_obj=_precall_proxy_logging_object("acancel_batch", model=model),
            )
        case _:
            raise AssertionError(f"unhandled endpoint {endpoint}")


_SINGLE_PICK_ENDPOINTS: Final = [
    "acompletion",
    "aresponses",
    "aanthropic_messages",
    "aembedding",
    "atext_completion",
    "aimage_generation",
    "aspeech",
    "atranscription",
    "aadapter_completion",
    "avector_store_create",
    "acreate_batch",
    "acancel_batch",
]

_FANOUT_ENDPOINTS: Final = ["acreate_file"]

_ALL_ENDPOINTS: Final = [*_SINGLE_PICK_ENDPOINTS, *_FANOUT_ENDPOINTS]


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", _SINGLE_PICK_ENDPOINTS)
async def test_pre_call_rate_limit_cools_a_member_of_a_multi_member_group(
    endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pre-call rate limit on a member of a multi-member routing group must cool that member, for every
    endpoint, so selection moves to the group's alternative. On the base the pre-call cooldown passes no
    model group, so the member sees None, takes the single-deployment exemption and cools nothing."""
    monkeypatch.setattr(litellm, "callbacks", [_PreCallRateLimit()])
    router: Final = _multi_member_group_router()

    with pytest.raises(litellm.RateLimitError):
        await _invoke_endpoint(router, endpoint, "pool")

    cooled: Final = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert len(cooled) == 1
    assert cooled[0] in {"first", "second"}


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", _FANOUT_ENDPOINTS)
async def test_pre_call_rate_limit_cools_every_member_of_a_fanout_group(
    endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fan-out endpoint (file upload) runs one attempt per member of the group. The pre-call check here
    refuses every attempt, so every member cools. On the base each attempt sees a None group and takes the
    single-deployment exemption, so none cools."""
    monkeypatch.setattr(litellm, "callbacks", [_PreCallRateLimit()])
    router: Final = _multi_member_group_router()

    with pytest.raises(litellm.RateLimitError):
        await _invoke_endpoint(router, endpoint, "pool")

    cooled: Final = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert sorted(cooled) == ["first", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", _ALL_ENDPOINTS)
async def test_pre_call_rate_limit_keeps_the_single_deployment_exemption(
    endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A genuinely single-deployment model group has no alternative to move to, so the pre-call cooldown
    keeps exempting it even after the endpoint threads the request's model group."""
    monkeypatch.setattr(litellm, "callbacks", [_PreCallRateLimit()])
    router: Final = _single_deployment_router()

    with pytest.raises(litellm.RateLimitError):
        await _invoke_endpoint(router, endpoint, "solo")

    cooled: Final = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert cooled == []


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", _ALL_ENDPOINTS)
async def test_pre_call_rate_limit_keeps_the_exemption_for_a_direct_member_call(
    endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller that names one member of a multi-member group directly, by its own one-deployment name,
    has no alternative of its own, so the member keeps the exemption even though the group has others."""
    monkeypatch.setattr(litellm, "callbacks", [_PreCallRateLimit()])
    router: Final = _multi_member_group_router()

    with pytest.raises(litellm.RateLimitError):
        await _invoke_endpoint(router, endpoint, "first")

    cooled: Final = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert cooled == []


@pytest.mark.asyncio
async def test_a_nested_pre_call_check_cools_a_member_by_the_group_the_request_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pre-call hook can delegate to an inner pre-call check of the same attempt without naming the request's
    model group. The attempt counts and evaluates the rejection once, so the inner check must cool the member by
    the group the request named, or the outer check finds it already evaluated and nothing cools."""
    rejection: Final = litellm.RateLimitError(message="pre-call limit", model="pool", llm_provider="openai")
    router: Final = _multi_member_group_router()

    class InnerLimit(CustomLogger):
        async def async_pre_call_check(self, deployment: object, parent_otel_span: object) -> None:
            raise rejection

    class DelegatingCheck(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.delegating = False

        async def async_pre_call_check(self, deployment: object, parent_otel_span: object) -> None:
            if self.delegating:
                return
            self.delegating = True
            try:
                await router.async_routing_strategy_pre_call_checks(
                    deployment=deployment, parent_otel_span=parent_otel_span
                )
            finally:
                self.delegating = False

    monkeypatch.setattr(litellm, "callbacks", [DelegatingCheck(), InnerLimit()])

    with pytest.raises(litellm.RateLimitError):
        await router.acompletion(
            model="pool",
            messages=_HI_MESSAGES,
            litellm_logging_obj=_precall_proxy_logging_object("acompletion", model="pool", messages=_HI_MESSAGES),
        )

    cooled: Final = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert len(cooled) == 1
    assert cooled[0] in {"first", "second"}
