"""
Tests for router retry backoff behavior.
"""

import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest

import litellm
from litellm import Router


@pytest.mark.asyncio
async def test_retry_backoff_uses_current_exception_headers():
    """
    Ensure retry backoff uses the current retry exception, not the initial one.
    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": "sk-test",
                },
            }
        ],
        num_retries=2,
    )

    first_error = litellm.RateLimitError(
        message="Rate limited on first attempt",
        model="gpt-3.5-turbo",
        llm_provider="openai",
    )
    first_error.litellm_response_headers = httpx.Headers({"retry-after": "1"})

    second_error = litellm.RateLimitError(
        message="Rate limited on second attempt",
        model="gpt-3.5-turbo",
        llm_provider="openai",
    )
    second_error.litellm_response_headers = httpx.Headers({"retry-after": "15"})

    third_error = litellm.RateLimitError(
        message="Rate limited on third attempt",
        model="gpt-3.5-turbo",
        llm_provider="openai",
    )
    third_error.litellm_response_headers = httpx.Headers({"retry-after": "30"})

    raised_errors = [first_error, second_error, third_error]
    captured_backoff_errors = []

    async def mock_make_call(*args, **kwargs):
        raise raised_errors.pop(0)

    def mock_time_to_sleep_before_retry(*args, **kwargs):
        captured_backoff_errors.append(kwargs["e"])
        return 0.01

    with patch.object(router, "make_call", side_effect=mock_make_call):
        with patch.object(
            router,
            "_async_get_healthy_deployments",
            return_value=(
                [{"model_info": {"id": "test-id"}}],
                [{"model_info": {"id": "test-id"}}],
            ),
        ):
            with patch.object(
                router,
                "_time_to_sleep_before_retry",
                side_effect=mock_time_to_sleep_before_retry,
            ):
                with pytest.raises(litellm.RateLimitError):
                    await router.acompletion(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "user", "content": "Hello"}],
                    )

    # Router computes backoff before each retry: once after the initial failure, then once per failed retry that
    # another retry follows. With num_retries=2 and all attempts failing, that's 2 invocations.
    assert captured_backoff_errors == [first_error, second_error]


@pytest.mark.asyncio
async def test_retry_loop_waits_only_before_a_retry():
    """The provider's retry-after is waited out before the retry, not after the last attempt: no retry follows it,
    so that wait would only hold back the error, or a fallback to another deployment, by the same time."""
    events: list[tuple[str, object]] = []

    async def provider(**kwargs):
        events.append(("call", kwargs["api_key"]))
        raise litellm.InternalServerError(
            message="overloaded",
            llm_provider="openai",
            model="gpt-4o",
            response=httpx.Response(
                500, headers={"retry-after": "30"}, request=httpx.Request("POST", "https://api.openai.com/v1")
            ),
        )

    class RouterAsyncio:
        """asyncio as litellm.router sees it, with each sleep recorded in place of being awaited."""

        def __getattr__(self, name: str) -> object:
            return getattr(asyncio, name)

        @staticmethod
        async def sleep(seconds: float) -> None:
            events.append(("wait", int(seconds)))

    router = Router(
        model_list=[{"model_name": "test-model", "litellm_params": {"model": "openai/gpt-4o", "api_key": "A"}}],
        num_retries=1,
        disable_cooldowns=True,
    )
    with (
        patch("litellm.acompletion", AsyncMock(side_effect=provider)),
        patch("litellm.router.asyncio", RouterAsyncio()),
    ):
        with pytest.raises(litellm.InternalServerError):
            await router.acompletion(model="test-model", messages=[{"role": "user", "content": "hi"}])

    assert events == [("call", "A"), ("wait", 30), ("call", "A")]
