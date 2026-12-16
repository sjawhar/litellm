"""
Tests for enforce_model_rate_limits feature.

This feature allows users to enforce TPM/RPM limits set on model deployments
regardless of the routing strategy being used.
"""

import asyncio
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import litellm
from litellm import Router
from litellm.caching.dual_cache import DualCache
from litellm.caching.redis_cache import RedisCircuitBreakerOpenError
from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import (
    ITPM_CACHE_KEY,
    ITPM_RESERVED_KEY,
    set_io_token_rate_limit_request_kwargs,
)
from litellm.router_utils.pre_call_checks.model_rate_limit_check import (
    ModelRateLimitingCheck,
)

TPM_DEPLOYMENT = {
    "tpm": 1000,
    "litellm_params": {"model": "gpt-4"},
    "model_info": {"id": "replica-test-id"},
    "model_name": "test-model",
}


def _dual_cache_with_local_tpm(local_tpm: int, redis_cache: MagicMock | None) -> DualCache:
    dual_cache = DualCache(redis_cache=redis_cache)
    check = ModelRateLimitingCheck(dual_cache=dual_cache)
    now = litellm.utils.get_utc_datetime()
    for minute in (now, now + timedelta(minutes=1)):
        tpm_key, _ = check._get_cache_keys(TPM_DEPLOYMENT, minute.strftime("%H-%M"))
        dual_cache.set_cache(key=tpm_key, value=local_tpm, local_only=True)
    return dual_cache


class TestModelRateLimitingCheck:
    """Test the ModelRateLimitingCheck class directly."""

    def test_get_deployment_limits_from_top_level(self):
        """Test extracting limits from top-level deployment config."""
        check = ModelRateLimitingCheck(dual_cache=MagicMock())

        deployment = {
            "tpm": 1000,
            "rpm": 10,
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
        }

        tpm, rpm = check._get_deployment_limits(deployment)
        assert tpm == 1000
        assert rpm == 10

    def test_get_deployment_limits_from_litellm_params(self):
        """Test extracting limits from litellm_params."""
        check = ModelRateLimitingCheck(dual_cache=MagicMock())

        deployment = {
            "litellm_params": {"model": "gpt-4", "tpm": 2000, "rpm": 20},
            "model_info": {"id": "test-id"},
        }

        tpm, rpm = check._get_deployment_limits(deployment)
        assert tpm == 2000
        assert rpm == 20

    def test_get_deployment_limits_from_model_info(self):
        """Test extracting limits from model_info."""
        check = ModelRateLimitingCheck(dual_cache=MagicMock())

        deployment = {
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id", "tpm": 3000, "rpm": 30},
        }

        tpm, rpm = check._get_deployment_limits(deployment)
        assert tpm == 3000
        assert rpm == 30

    def test_get_deployment_limits_none_when_not_set(self):
        """Test that None is returned when limits are not set."""
        check = ModelRateLimitingCheck(dual_cache=MagicMock())

        deployment = {
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
        }

        tpm, rpm = check._get_deployment_limits(deployment)
        assert tpm is None
        assert rpm is None

    def test_pre_call_check_allows_request_when_no_limits(self):
        """Test that requests are allowed when no limits are set."""
        check = ModelRateLimitingCheck(dual_cache=MagicMock())

        deployment = {
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
        }

        result = check.pre_call_check(deployment)
        assert result == deployment

    def test_pre_call_check_raises_rate_limit_error_when_over_rpm(self):
        """Test that RateLimitError is raised when RPM limit is exceeded."""
        mock_cache = MagicMock()
        mock_cache.increment_cache.return_value = 11  # Over limit after increment

        check = ModelRateLimitingCheck(dual_cache=mock_cache)

        deployment = {
            "rpm": 10,
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
            "model_name": "test-model",
        }

        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check(deployment)

        assert "RPM limit=10" in str(exc_info.value)
        assert "current usage=11" in str(exc_info.value)

    def test_pre_call_check_allows_request_under_limit(self):
        """Test that requests are allowed when under the limit."""
        mock_cache = MagicMock()
        mock_cache.increment_cache.return_value = 6

        check = ModelRateLimitingCheck(dual_cache=mock_cache)

        deployment = {
            "rpm": 10,
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
            "model_name": "test-model",
        }

        result = check.pre_call_check(deployment)
        assert result == deployment

    def test_pre_call_check_raises_rate_limit_error_when_over_tpm(self):
        """Test that RateLimitError is raised when TPM limit is exceeded."""
        mock_cache = MagicMock()
        mock_cache.get_cache.return_value = 1000  # Already at limit

        check = ModelRateLimitingCheck(dual_cache=mock_cache)

        deployment = {
            "tpm": 1000,
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
            "model_name": "test-model",
        }

        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check(deployment)

        assert "TPM limit=1000" in str(exc_info.value)
        assert "current usage=1000" in str(exc_info.value)

    def test_pre_call_check_rejects_when_shared_tpm_is_over_limit_but_local_is_under(self):
        redis_cache = MagicMock()
        redis_cache.get_cache.return_value = 1000
        check = ModelRateLimitingCheck(dual_cache=_dual_cache_with_local_tpm(5, redis_cache))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check(TPM_DEPLOYMENT)

        assert "current usage=1000" in str(exc_info.value)

    @pytest.mark.parametrize(
        "redis_get", [MagicMock(return_value=None), MagicMock(side_effect=RedisCircuitBreakerOpenError())]
    )
    def test_pre_call_check_keeps_rejecting_on_local_usage_when_redis_read_fails(self, redis_get):
        redis_cache = MagicMock()
        redis_cache.get_cache = redis_get
        check = ModelRateLimitingCheck(dual_cache=_dual_cache_with_local_tpm(1000, redis_cache))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check(TPM_DEPLOYMENT)

        assert "current usage=1000" in str(exc_info.value)

    def test_pre_call_check_falls_back_to_local_tpm_and_still_checks_rpm_when_redis_circuit_is_open(self):
        redis_cache = MagicMock()
        redis_cache.get_cache.side_effect = RedisCircuitBreakerOpenError()
        redis_cache.increment_cache.return_value = 2
        check = ModelRateLimitingCheck(dual_cache=_dual_cache_with_local_tpm(5, redis_cache))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check({**TPM_DEPLOYMENT, "rpm": 1})

        assert "RPM limit=1" in str(exc_info.value)

    def test_pre_call_check_without_redis_enforces_local_tpm_and_rpm(self):
        check = ModelRateLimitingCheck(dual_cache=_dual_cache_with_local_tpm(5, None))
        deployment = {**TPM_DEPLOYMENT, "rpm": 1}

        assert check.pre_call_check(deployment) == deployment
        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check(deployment)

        assert "RPM limit=1" in str(exc_info.value)

    def test_log_success_event_increments_cache(self):
        """Test that log_success_event correctly increments the cache."""
        mock_cache = MagicMock()
        check = ModelRateLimitingCheck(dual_cache=mock_cache)

        kwargs = {
            "standard_logging_object": {
                "model_id": "test-id",
                "total_tokens": 50,
                "hidden_params": {"litellm_model_name": "gpt-4"},
            }
        }

        check.log_success_event(kwargs, None, None, None)

        # Verify increment_cache was called
        mock_cache.increment_cache.assert_called_once()
        _, kwarg_params = mock_cache.increment_cache.call_args
        assert "test-id:gpt-4:tpm:" in kwarg_params["key"]
        assert kwarg_params["value"] == 50


class TestModelRateLimitingCheckAsync:
    """Test async methods of ModelRateLimitingCheck."""

    @pytest.mark.asyncio
    async def test_async_pre_call_check_allows_request_when_no_limits(self):
        """Test that requests are allowed when no limits are set (async)."""
        mock_cache = MagicMock()
        mock_cache.async_get_cache = AsyncMock(return_value=None)

        check = ModelRateLimitingCheck(dual_cache=mock_cache)

        deployment = {
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
        }

        result = await check.async_pre_call_check(deployment)
        assert result == deployment

    @pytest.mark.asyncio
    async def test_async_pre_call_check_raises_rate_limit_error_when_over_rpm(self):
        """Test that RateLimitError is raised when RPM limit is exceeded (async)."""
        mock_cache = MagicMock()
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_cache.async_increment_cache = AsyncMock(return_value=11)  # Over limit

        check = ModelRateLimitingCheck(dual_cache=mock_cache)

        deployment = {
            "rpm": 10,
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
            "model_name": "test-model",
        }

        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check(deployment)

        assert "RPM limit=10" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_async_pre_call_check_allows_request_under_limit(self):
        """Test that requests are allowed when under the limit (async)."""
        mock_cache = MagicMock()
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_cache.async_increment_cache = AsyncMock(return_value=6)

        check = ModelRateLimitingCheck(dual_cache=mock_cache)

        deployment = {
            "rpm": 10,
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
            "model_name": "test-model",
        }

        result = await check.async_pre_call_check(deployment)
        assert result == deployment

    @pytest.mark.asyncio
    async def test_async_pre_call_check_raises_rate_limit_error_when_over_tpm(self):
        """Test that RateLimitError is raised when TPM limit is exceeded (async)."""
        mock_cache = MagicMock()
        mock_cache.async_get_cache = AsyncMock(return_value=1000)  # Already at limit

        check = ModelRateLimitingCheck(dual_cache=mock_cache)

        deployment = {
            "tpm": 1000,
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
            "model_name": "test-model",
        }

        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check(deployment)

        assert "TPM limit=1000" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_async_pre_call_check_rejects_when_shared_tpm_is_over_limit_but_local_is_under(self):
        redis_cache = MagicMock()
        redis_cache.async_get_cache = AsyncMock(return_value=1000)
        check = ModelRateLimitingCheck(dual_cache=_dual_cache_with_local_tpm(5, redis_cache))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check(TPM_DEPLOYMENT)

        assert "current usage=1000" in str(exc_info.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "redis_get", [AsyncMock(return_value=None), AsyncMock(side_effect=RedisCircuitBreakerOpenError())]
    )
    async def test_async_pre_call_check_keeps_rejecting_on_local_usage_when_redis_read_fails(self, redis_get):
        redis_cache = MagicMock()
        redis_cache.async_get_cache = redis_get
        check = ModelRateLimitingCheck(dual_cache=_dual_cache_with_local_tpm(1000, redis_cache))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check(TPM_DEPLOYMENT)

        assert "current usage=1000" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_async_pre_call_check_falls_back_to_local_tpm_and_still_checks_rpm_when_redis_circuit_is_open(
        self,
    ):
        redis_cache = MagicMock()
        redis_cache.async_get_cache = AsyncMock(side_effect=RedisCircuitBreakerOpenError())
        redis_cache.async_increment = AsyncMock(return_value=2)
        check = ModelRateLimitingCheck(dual_cache=_dual_cache_with_local_tpm(5, redis_cache))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check({**TPM_DEPLOYMENT, "rpm": 1})

        assert "RPM limit=1" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_async_pre_call_check_without_redis_enforces_local_tpm_and_rpm(self):
        check = ModelRateLimitingCheck(dual_cache=_dual_cache_with_local_tpm(5, None))
        deployment = {**TPM_DEPLOYMENT, "rpm": 1}

        assert await check.async_pre_call_check(deployment) == deployment
        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check(deployment)

        assert "RPM limit=1" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_async_log_success_event_increments_cache(self):
        """Test that async_log_success_event correctly increments the cache."""
        mock_cache = MagicMock()
        mock_cache.async_increment_cache = AsyncMock()
        check = ModelRateLimitingCheck(dual_cache=mock_cache)

        kwargs = {
            "standard_logging_object": {
                "model_id": "test-id",
                "total_tokens": 50,
                "hidden_params": {"litellm_model_name": "gpt-4"},
            }
        }

        await check.async_log_success_event(kwargs, None, None, None)

        # Verify async_increment_cache was called
        mock_cache.async_increment_cache.assert_called_once()
        _, kwarg_params = mock_cache.async_increment_cache.call_args
        assert "test-id:gpt-4:tpm:" in kwarg_params["key"]
        assert kwarg_params["value"] == 50


class TestRouterWithEnforceModelRateLimits:
    """Test Router integration with enforce_model_rate_limits."""

    def test_router_initializes_with_enforce_model_rate_limits(self):
        """Test that Router properly initializes the ModelRateLimitingCheck."""
        model_list = [
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4", "api_key": "test"},
                "rpm": 10,
            }
        ]

        router = Router(
            model_list=model_list,
            optional_pre_call_checks=["enforce_model_rate_limits"],
        )

        # Check that the callback was added
        assert router.optional_callbacks is not None
        assert len(router.optional_callbacks) == 1
        assert isinstance(router.optional_callbacks[0], ModelRateLimitingCheck)

    def test_router_optional_callbacks_contains_model_rate_limiting(self):
        """Test that ModelRateLimitingCheck is in the callbacks list."""
        model_list = [
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4", "api_key": "test"},
                "rpm": 10,
            }
        ]

        Router(
            model_list=model_list,
            optional_pre_call_checks=["enforce_model_rate_limits"],
        )

        # Find the ModelRateLimitingCheck in litellm.callbacks
        found = False
        for callback in litellm.callbacks:
            if isinstance(callback, ModelRateLimitingCheck):
                found = True
                break

        assert found, "ModelRateLimitingCheck should be in litellm.callbacks"


class TestModelRateLimitConcurrency:
    """Test that RPM rate limiting is atomic under concurrent requests."""

    @pytest.mark.asyncio
    async def test_concurrent_requests_respect_rpm_limit(self):
        """
        Fire 4 concurrent async requests with RPM limit of 2.
        Exactly 2 should succeed and 2 should raise RateLimitError.

        This test validates the atomic increment-first pattern:
        the old check-then-increment pattern would let 3+ through
        due to a race condition on the local cache read.
        """
        dual_cache = DualCache()
        check = ModelRateLimitingCheck(dual_cache=dual_cache)

        deployment = {
            "rpm": 2,
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "concurrent-test-id"},
            "model_name": "test-model",
        }

        async def attempt_request():
            return await check.async_pre_call_check(deployment)

        results = await asyncio.gather(
            *[attempt_request() for _ in range(4)],
            return_exceptions=True,
        )

        successes = [r for r in results if not isinstance(r, Exception)]
        failures = [r for r in results if isinstance(r, litellm.RateLimitError)]

        assert len(successes) == 2, f"Expected 2 successes, got {len(successes)}"
        assert len(failures) == 2, f"Expected 2 rate limit errors, got {len(failures)}"


class TestModelRateLimitingCheckPreCallRelease:
    """A charge this check made for an attempt that a later hook refuses comes back."""

    RPM_DEPLOYMENT = {
        "rpm": 1,
        "litellm_params": {"model": "gpt-4"},
        "model_info": {"id": "release-test-id"},
        "model_name": "test-model",
    }

    @staticmethod
    async def _attempt(check: ModelRateLimitingCheck, deployment: dict, release: bool) -> None:
        """One request: the check admits it, and a later hook's refusal releases the charge, or nothing does."""
        await check.async_pre_call_check(deployment)
        if release:
            await check.async_pre_call_release(deployment, None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("released", [True, False])
    async def test_the_next_request_gets_the_slot_only_once_the_refused_one_releases_it(self, released: bool):
        """Each request runs as its own task, as the router runs it. The slot the first request charged frees up
        for the second only when a refusal released it; otherwise it stays taken for the minute."""
        check = ModelRateLimitingCheck(dual_cache=DualCache())

        await asyncio.create_task(self._attempt(check, self.RPM_DEPLOYMENT, release=released))
        second = asyncio.create_task(check.async_pre_call_check(self.RPM_DEPLOYMENT))

        if not released:
            with pytest.raises(litellm.RateLimitError):
                await second
        else:
            assert await second == self.RPM_DEPLOYMENT

    @pytest.mark.asyncio
    async def test_release_gives_the_charge_back_to_the_minute_it_was_made_in(self):
        """A release that lands after the minute rolls must not take a request off the new minute's budget."""
        dual_cache = DualCache()
        check = ModelRateLimitingCheck(dual_cache=dual_cache)
        charged_minute = litellm.utils.get_utc_datetime()
        _, charged_key = check._get_cache_keys(self.RPM_DEPLOYMENT, charged_minute.strftime("%H-%M"))
        next_minute = charged_minute + timedelta(minutes=1)
        _, next_key = check._get_cache_keys(self.RPM_DEPLOYMENT, next_minute.strftime("%H-%M"))

        await check.async_pre_call_check(self.RPM_DEPLOYMENT)
        with patch(
            "litellm.router_utils.pre_call_checks.model_rate_limit_check.get_utc_datetime", return_value=next_minute
        ):
            await check.async_pre_call_release(self.RPM_DEPLOYMENT, None)

        assert (await dual_cache.async_get_cache(key=charged_key), await dual_cache.async_get_cache(key=next_key)) == (
            0,
            None,
        )

    @pytest.mark.asyncio
    async def test_release_changes_nothing_when_this_check_charged_nothing(self):
        """A deployment with no limits is never charged, so a refusal elsewhere must not credit it one."""
        dual_cache = MagicMock()
        dual_cache.async_increment_cache = AsyncMock()
        check = ModelRateLimitingCheck(dual_cache=dual_cache)
        unlimited = {"litellm_params": {"model": "gpt-4"}, "model_info": {"id": "no-limits"}}

        await check.async_pre_call_check(unlimited)
        await check.async_pre_call_release(unlimited, None)

        dual_cache.async_increment_cache.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_release_refunds_the_io_token_reservation_it_made(self):
        dual_cache = DualCache()
        check = ModelRateLimitingCheck(dual_cache=dual_cache)
        io_deployment = {
            "litellm_params": {"model": "gpt-4", "itpm": 1000},
            "model_info": {"id": "io-release-id"},
            "model_name": "test-model",
        }
        request_kwargs = {"messages": [{"role": "user", "content": "ping"}], "metadata": {}}
        set_io_token_rate_limit_request_kwargs(request_kwargs, store_in_context=True)
        itpm_key = f"global_router:io-release-id:gpt-4:itpm:{litellm.utils.get_utc_datetime().strftime('%H-%M')}"

        await check.async_pre_call_check(io_deployment)
        reserved_during_the_attempt = await dual_cache.async_get_cache(key=itpm_key)
        await check.async_pre_call_release(io_deployment, None)

        assert (reserved_during_the_attempt, await dual_cache.async_get_cache(key=itpm_key)) == (
            request_kwargs["metadata"].get(ITPM_RESERVED_KEY, reserved_during_the_attempt),
            0,
        )

    @pytest.mark.asyncio
    async def test_an_in_flight_admission_still_counts_and_a_release_gives_back_exactly_one(self):
        """The charge is taken before the call and held for as long as the request runs, so a concurrent request
        is refused while two are in flight. A release returns one request's worth of quota, no more."""
        dual_cache = DualCache()
        check = ModelRateLimitingCheck(dual_cache=dual_cache)
        deployment = {**self.RPM_DEPLOYMENT, "rpm": 2}
        _, rpm_key = check._get_cache_keys(deployment, litellm.utils.get_utc_datetime().strftime("%H-%M"))
        admitted = asyncio.Event()
        finish = asyncio.Event()

        async def _in_flight(release: bool) -> None:
            await check.async_pre_call_check(deployment)
            admitted.set()
            await finish.wait()
            if release:
                await check.async_pre_call_release(deployment, None)

        first = asyncio.create_task(_in_flight(release=True))
        await admitted.wait()
        admitted.clear()
        second = asyncio.create_task(_in_flight(release=False))
        await admitted.wait()

        with pytest.raises(litellm.RateLimitError):
            await check.async_pre_call_check(deployment)
        charged_while_in_flight = await dual_cache.async_get_cache(key=rpm_key)

        finish.set()
        await asyncio.gather(first, second)

        assert (charged_while_in_flight, await dual_cache.async_get_cache(key=rpm_key)) == (3, 2)

    @pytest.mark.asyncio
    async def test_release_refunds_no_reservation_this_check_never_made(self):
        """A request that gets re-routed can attempt an io-limited deployment and then one with no io limits. The
        second attempt reserved no tokens, so its release must leave the first attempt's reservation alone."""
        dual_cache = DualCache()
        check = ModelRateLimitingCheck(dual_cache=dual_cache)
        io_deployment = {
            "litellm_params": {"model": "gpt-4", "itpm": 1000},
            "model_info": {"id": "io-held-id"},
            "model_name": "test-model",
        }
        itpm_key = f"global_router:io-held-id:gpt-4:itpm:{litellm.utils.get_utc_datetime().strftime('%H-%M')}"
        set_io_token_rate_limit_request_kwargs(
            {"messages": [{"role": "user", "content": "ping"}], "metadata": {}}, store_in_context=True
        )

        await check.async_pre_call_check(io_deployment)
        reserved_by_the_io_attempt = await dual_cache.async_get_cache(key=itpm_key)
        await check.async_pre_call_check(self.RPM_DEPLOYMENT)
        await check.async_pre_call_release(self.RPM_DEPLOYMENT, None)

        assert (bool(reserved_by_the_io_attempt), await dual_cache.async_get_cache(key=itpm_key)) == (
            True,
            reserved_by_the_io_attempt,
        )

    @pytest.mark.asyncio
    async def test_a_second_release_gives_nothing_further_back(self):
        """One attempt, one charge: a release that runs twice must not credit the deployment a request it never
        made, which would let the minute's budget grow past its limit."""
        dual_cache = DualCache()
        check = ModelRateLimitingCheck(dual_cache=dual_cache)
        _, rpm_key = check._get_cache_keys(self.RPM_DEPLOYMENT, litellm.utils.get_utc_datetime().strftime("%H-%M"))

        await check.async_pre_call_check(self.RPM_DEPLOYMENT)
        await check.async_pre_call_release(self.RPM_DEPLOYMENT, None)
        await check.async_pre_call_release(self.RPM_DEPLOYMENT, None)

        assert await dual_cache.async_get_cache(key=rpm_key) == 0

    @pytest.mark.asyncio
    async def test_an_attempt_that_charged_nothing_releases_an_earlier_attempts_charge_to_no_one(self):
        """A request re-routed from a limited deployment to one with no limits must not, when it is refused
        there, hand back the quota the first attempt is still holding."""
        dual_cache = DualCache()
        check = ModelRateLimitingCheck(dual_cache=dual_cache)
        _, rpm_key = check._get_cache_keys(self.RPM_DEPLOYMENT, litellm.utils.get_utc_datetime().strftime("%H-%M"))
        unlimited = {"litellm_params": {"model": "gpt-4"}, "model_info": {"id": "no-limits"}}

        await check.async_pre_call_check(self.RPM_DEPLOYMENT)
        await check.async_pre_call_check(unlimited)
        await check.async_pre_call_release(unlimited, None)

        assert await dual_cache.async_get_cache(key=rpm_key) == 1

    @pytest.mark.asyncio
    async def test_an_attempt_admitted_through_a_cache_failure_releases_an_earlier_attempts_charge_to_no_one(self):
        """This check admits a request whose limit lookup failed, rather than failing it. That attempt charged
        nothing, so a refusal on it must leave the quota an earlier attempt still holds exactly where it is."""

        class _CacheThatFailsForOneDeployment(DualCache):
            def __init__(self, failing_model_id: str) -> None:
                super().__init__()
                self.failing_model_id = failing_model_id

            async def async_increment_cache(self, key, value, **kwargs):
                if key.startswith(self.failing_model_id):
                    raise RuntimeError("the rate limit store is unreachable for this deployment")
                return await super().async_increment_cache(key, value, **kwargs)

        dual_cache = _CacheThatFailsForOneDeployment("flaky-id")
        check = ModelRateLimitingCheck(dual_cache=dual_cache)
        flaky = {**self.RPM_DEPLOYMENT, "model_info": {"id": "flaky-id"}}
        minute = litellm.utils.get_utc_datetime().strftime("%H-%M")
        _, held_key = check._get_cache_keys(self.RPM_DEPLOYMENT, minute)

        await check.async_pre_call_check(self.RPM_DEPLOYMENT)
        admitted_despite_the_failure = await check.async_pre_call_check(flaky)
        await check.async_pre_call_release(flaky, None)

        assert (admitted_despite_the_failure, await dual_cache.async_get_cache(key=held_key)) == (flaky, 1)
