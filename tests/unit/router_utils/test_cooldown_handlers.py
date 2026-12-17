import asyncio
import contextlib
import importlib
import json
import random
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Generator, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from types import GeneratorType, MappingProxyType
from typing import Final, Literal
from unittest.mock import MagicMock, patch

import httpx
import pytest
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm import CustomLLM, Router
from litellm._internal_context import current_service_target
from litellm.caching.dual_cache import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import INTERNAL_CALL_ORIGIN_METADATA_KEY
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils import litellm_logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.anthropic.pass_through.adapters.streaming_iterator import AnthropicStreamWrapper
from litellm.llms.anthropic.pass_through.messages.streaming_iterator import (
    AnthropicMessagesStreamingResponse,
    BaseAnthropicMessagesStreamingIterator,
)
from litellm.responses import streaming_iterator as responses_streaming_iterator
from litellm.router_utils import cooldown_handlers
from litellm.router_utils.cooldown_cache import CooldownCache, CooldownCacheValue, ModelCooldownId
from litellm.router_utils.cooldown_callbacks import router_cooldown_event_callback
from litellm.router_utils.cooldown_handlers import (
    Attempt,
    _get_deployment_cooldown_policy,
    _has_explicit_allowed_fails_policy_for_exception,
    _increment_allowed_fails,
    _is_cooldown_required,
    _resolve_allowed_fails_from_policy,
    _should_cooldown_based_on_deployment_policy,
    _should_cooldown_deployment,
    _should_run_cooldown_logic,
    async_get_cooldown_deployments,
    cast_exception_status_to_int,
    mark_advisor_orchestration_failure,
    set_cooldown_deployments,
    should_cooldown_based_on_allowed_fails_policy,
)
from litellm.router_utils.fallback_event_handlers import (
    _trigger_cooldown_for_failed_deployment,
)
from litellm.router_utils.router_callbacks.track_deployment_metrics import (
    get_deployment_failures_for_current_minute,
    increment_deployment_failures_for_current_minute,
    increment_deployment_successes_for_current_minute,
)
from litellm.types.router import (
    AllowedFailsPolicy,
    Deployment,
    DeploymentTypedDict,
    LiteLLM_Params,
    LiteLLMParamsTypedDict,
    ModelInfo,
    RouterRateLimitError,
)
from litellm.types.utils import (
    BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN,
    Delta,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
)
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


class TestGetDeploymentCooldownPolicy:
    def _make_router(self, deployment_id: str, model_info: dict | None = None):
        router = MagicMock()
        if model_info is None:
            router.get_model_info.return_value = None
        else:
            router.get_model_info.return_value = {"model_info": model_info}
        return router

    def test_deployment_not_found_returns_none_none(self):
        router = self._make_router("dep-1")
        policy, allowed = _get_deployment_cooldown_policy(router, "dep-1")
        assert policy is None
        assert allowed is None

    def test_no_model_info_returns_none_none(self):
        router = MagicMock()
        router.get_model_info.return_value = {"model_info": {}}
        policy, allowed = _get_deployment_cooldown_policy(router, "dep-1")
        assert policy is None
        assert allowed is None

    def test_returns_policy_dict_and_allowed_fails(self):
        router = self._make_router(
            "dep-1",
            {"allowed_fails_policy": {"RateLimitErrorAllowedFails": 2}, "allowed_fails": 3},
        )
        policy, allowed = _get_deployment_cooldown_policy(router, "dep-1")
        assert policy == {"RateLimitErrorAllowedFails": 2}
        assert allowed == 3

    def test_non_dict_policy_treated_as_none(self):
        router = self._make_router("dep-1", {"allowed_fails_policy": "invalid", "allowed_fails": 5})
        policy, allowed = _get_deployment_cooldown_policy(router, "dep-1")
        assert policy is None
        assert allowed == 5

    def test_allowed_fails_only(self):
        router = self._make_router("dep-1", {"allowed_fails": 1})
        policy, allowed = _get_deployment_cooldown_policy(router, "dep-1")
        assert policy is None
        assert allowed == 1


class TestResolveAllowedFailsFromPolicy:
    def test_none_policy_returns_none(self):
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(None, exc) is None

    def test_matching_rate_limit_error(self):
        policy = {"RateLimitErrorAllowedFails": 3}
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 3

    def test_matching_internal_server_error(self):
        policy = {"InternalServerErrorAllowedFails": 5}
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 5

    def test_matching_service_unavailable_error(self):
        policy = {"ServiceUnavailableErrorAllowedFails": 4}
        exc = litellm.ServiceUnavailableError("503", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 4

    def test_matching_bad_gateway_error(self):
        policy = {"BadGatewayErrorAllowedFails": 2}
        exc = litellm.BadGatewayError("502", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 2

    def test_matching_not_found_error(self):
        policy = {"NotFoundErrorAllowedFails": 1}
        exc = litellm.NotFoundError("404", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 1

    def test_unmatched_exception_returns_none(self):
        policy = {"RateLimitErrorAllowedFails": 3}
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) is None

    def test_field_absent_from_policy_returns_none(self):
        policy: dict[str, int] = {}
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) is None

    def test_content_policy_violation_not_shadowed_by_bad_request_error(self):
        """ContentPolicyViolationError subclasses BadRequestError, so if
        BadRequestError were checked first, this would incorrectly resolve to
        BadRequestErrorAllowedFails (10) instead of
        ContentPolicyViolationErrorAllowedFails (2)."""
        policy = {"BadRequestErrorAllowedFails": 10, "ContentPolicyViolationErrorAllowedFails": 2}
        exc = litellm.ContentPolicyViolationError("flagged content", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 2


class TestShouldCooldownBasedOnDeploymentPolicy:
    def _make_router(self, model_info: dict | None = None):
        router = MagicMock()
        if model_info is None:
            router.get_model_info.return_value = None
        else:
            router.get_model_info.return_value = model_info
        return router

    def test_policy_match_uses_exception_type_as_cache_key_suffix(self):
        policy = {"RateLimitErrorAllowedFails": 0}
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            result = _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, policy, None, is_single_deployment_model_group=False
            )

        assert result is True
        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["allowed_fails_override"] == 0
        assert call_kwargs["cache_key_suffix"] == "RateLimitError"

    def test_no_policy_match_uses_dep_allowed_fails_and_generic_suffix(self):
        policy: dict[str, int] = {}
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = False
            result = _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, policy, dep_allowed_fails=3, is_single_deployment_model_group=False
            )

        assert result is False
        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["allowed_fails_override"] == 3
        assert call_kwargs["cache_key_suffix"] == "generic"

    def test_dep_allowed_fails_on_single_deployment_group_does_not_cooldown(self):
        """A generic, deployment-wide allowed_fails predates the per-exception-type
        policy and is a less deliberate opt-in, so on a single-deployment model group
        it must not silently disable the "avoid cooldowns on single deployment model
        groups" safety net."""
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            result = _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, dep_allowed_fails=3, is_single_deployment_model_group=True
            )

        assert result is False
        mock_sc.assert_not_called()

    def test_named_policy_on_single_deployment_group_still_cools_down(self):
        """Unlike a generic allowed_fails, an explicit per-exception-type policy entry
        is a deliberate opt-in and must still apply on a single-deployment group."""
        policy = {"RateLimitErrorAllowedFails": 0}
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            result = _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, policy, None, is_single_deployment_model_group=True
            )

        assert result is True
        mock_sc.assert_called_once()

    def test_no_policy_and_no_dep_allowed_fails_defers_to_router_level(self):
        """When neither a deployment policy nor a deployment-wide allowed_fails covers
        this exception, defer to router-level behavior instead of forcing an
        immediate cooldown (allowed_fails_override=0 would trip on the first failure
        of any exception type the deployment's config doesn't mention)."""
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["allowed_fails_override"] is None
        assert call_kwargs["cache_key_suffix"] is None

    def test_partial_policy_without_dep_allowed_fails_defers_for_uncovered_exception(self):
        """A deployment that only sets RateLimitErrorAllowedFails must not force a
        zero-fail threshold on an unrelated TimeoutError; it should defer to
        router-level behavior for exception types its policy doesn't mention."""
        policy = {"RateLimitErrorAllowedFails": 0}
        exc = litellm.Timeout("timed out", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = False
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, policy, dep_allowed_fails=None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["allowed_fails_override"] is None
        assert call_kwargs["cache_key_suffix"] is None

    def test_cooldown_time_from_model_info_passed_through(self):
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {"cooldown_time": 120.0}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["cooldown_time_override"] == 120.0

    def test_cooldown_time_from_litellm_params_used_as_fallback(self):
        """cooldown_time has pre-existing litellm_params support on the primary
        failure path, so it must still be honored here when model_info doesn't
        set it."""
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {"cooldown_time": 120.0}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["cooldown_time_override"] == 120.0

    def test_cooldown_time_from_model_info_takes_priority_over_litellm_params(self):
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {"cooldown_time": 120.0}, "model_info": {"cooldown_time": 15.0}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["cooldown_time_override"] == 15.0

    def test_model_info_none_passes_none_cooldown_time(self):
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router(None)

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = False
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["cooldown_time_override"] is None


class TestShouldCooldownBasedOnAllowedFailsPolicy:
    def _make_router(self, cooldown_time: float = 60.0, cache: DualCache | None = None) -> MagicMock:
        router = MagicMock()
        router.cooldown_time = cooldown_time
        router.allowed_fails = 0
        router.allowed_fails_policy = None
        router.get_allowed_fails_from_policy.return_value = None
        router.cache = cache if cache is not None else DualCache(in_memory_cache=InMemoryCache())
        return router

    def test_cooldown_time_override_zero_is_not_falsy(self):
        """cooldown_time_override=0 must be honored; it must not fall through to the router-level value."""
        router = self._make_router(cooldown_time=60.0)
        router.cache = MagicMock()
        router.cache.increment_cache.return_value = 1
        exc = litellm.RateLimitError("429", "openai", "gpt-4")

        should_cooldown_based_on_allowed_fails_policy(
            litellm_router_instance=router,
            deployment="dep-1",
            original_exception=exc,
            allowed_fails_override=5,
            cooldown_time_override=0.0,
        )

        increment_call = router.cache.increment_cache.call_args
        assert increment_call is not None
        assert increment_call[1]["ttl"] == 0.0, (
            "cooldown_time_override=0 should be used as TTL, not the router-level 60.0"
        )

    def test_fail_counter_is_shared_across_router_instances(self):
        """Two workers (two Router objects over one shared cache) must pool their failures toward allowed_fails."""
        shared_cache = DualCache(in_memory_cache=InMemoryCache())
        workers = (self._make_router(cache=shared_cache), self._make_router(cache=shared_cache))
        exc = litellm.AuthenticationError("401", "openai", "gpt-4")

        results = [
            should_cooldown_based_on_allowed_fails_policy(
                litellm_router_instance=workers[i % 2],
                deployment="dep-1",
                original_exception=exc,
                allowed_fails_override=5,
            )
            for i in range(6)
        ]

        assert results == [False, False, False, False, False, True]
        assert shared_cache.get_cache(key="deployment:dep-1:allowed_fails") == 6

    def test_fleet_wide_count_from_redis_decides_cooldown(self):
        """The Redis (fleet-wide) count decides, even when this process has only seen one failure."""
        redis_cache = MagicMock()
        redis_cache.increment_cache.return_value = 6
        router = self._make_router(cache=DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis_cache))
        exc = litellm.AuthenticationError("401", "openai", "gpt-4")

        result = should_cooldown_based_on_allowed_fails_policy(
            litellm_router_instance=router,
            deployment="dep-1",
            original_exception=exc,
            allowed_fails_override=5,
        )

        assert result is True
        redis_cache.increment_cache.assert_called_once_with("deployment:dep-1:allowed_fails", 1, ttl=60.0)

    def test_redis_outage_falls_back_to_this_workers_count(self):
        """When every Redis increment fails, the worker's own in-memory count must still cool the deployment down."""
        redis_cache = MagicMock()
        redis_cache.increment_cache.side_effect = ConnectionError("redis down")
        router = self._make_router(cache=DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis_cache))
        exc = litellm.AuthenticationError("401", "openai", "gpt-4")

        results = [
            should_cooldown_based_on_allowed_fails_policy(
                litellm_router_instance=router,
                deployment="dep-1",
                original_exception=exc,
                allowed_fails_override=5,
            )
            for _ in range(6)
        ]

        assert results == [False, False, False, False, False, True]
        assert redis_cache.increment_cache.call_count == 6


class TestRoutingGroupCooldownAlternatives:
    def _router(self, routing_groups=None):
        from litellm import Router

        return Router(
            model_list=[
                {
                    "model_name": "solo-member",
                    "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-test"},
                    "model_info": {"id": "cg-deploy-1"},
                },
                {
                    "model_name": "other-member",
                    "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test"},
                    "model_info": {"id": "cg-deploy-2"},
                },
            ],
            routing_groups=routing_groups,
        )

    def test_group_call_429_cools_down_member_with_alternatives(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(
            routing_groups=[
                {
                    "group_name": "grouped",
                    "models": ["solo-member", "other-member"],
                    "routing_strategy": "simple-shuffle",
                }
            ]
        )
        assert (
            _should_cooldown_deployment(
                litellm_router_instance=router,
                deployment="cg-deploy-1",
                exception_status=429,
                original_exception=Exception("rate limited"),
                requested_model_group="grouped",
            )
            is True
        )

    def test_direct_member_429_keeps_single_deployment_exemption(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(
            routing_groups=[
                {
                    "group_name": "grouped",
                    "models": ["solo-member", "other-member"],
                    "routing_strategy": "simple-shuffle",
                }
            ]
        )
        assert (
            _should_cooldown_deployment(
                litellm_router_instance=router,
                deployment="cg-deploy-1",
                exception_status=429,
                original_exception=Exception("rate limited"),
                requested_model_group="solo-member",
            )
            is False
        )

    def test_429_without_request_context_keeps_exemption(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(routing_groups=None)
        assert (
            _should_cooldown_deployment(
                litellm_router_instance=router,
                deployment="cg-deploy-1",
                exception_status=429,
                original_exception=Exception("rate limited"),
            )
            is False
        )


class TestTeamModelCooldownAlternatives:
    def _router(self, team_deployments: int, blocked_ids: frozenset[str] = frozenset()) -> litellm.Router:
        return litellm.Router(
            model_list=[
                {
                    "model_name": f"model_name_team-1_{i}",
                    "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test"},
                    "model_info": {
                        "id": f"team-deploy-{i}",
                        "team_id": "team-1",
                        "team_public_model_name": "team-gpt-4o-mini",
                        "blocked": f"team-deploy-{i}" in blocked_ids,
                    },
                }
                for i in range(team_deployments)
            ]
        )

    def test_429_on_team_deployment_with_sibling_cools_down(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(team_deployments=2)
        assert (
            _should_cooldown_deployment(
                litellm_router_instance=router,
                deployment="team-deploy-0",
                exception_status=429,
                original_exception=Exception("rate limited"),
                requested_model_group="team-gpt-4o-mini",
            )
            is True
        )

    def test_429_on_only_team_deployment_keeps_single_deployment_exemption(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(team_deployments=1)
        assert (
            _should_cooldown_deployment(
                litellm_router_instance=router,
                deployment="team-deploy-0",
                exception_status=429,
                original_exception=Exception("rate limited"),
                requested_model_group="team-gpt-4o-mini",
            )
            is False
        )

    def test_429_with_only_a_blocked_sibling_keeps_single_deployment_exemption(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(team_deployments=2, blocked_ids=frozenset({"team-deploy-1"}))
        assert (
            _should_cooldown_deployment(
                litellm_router_instance=router,
                deployment="team-deploy-0",
                exception_status=429,
                original_exception=Exception("rate limited"),
                requested_model_group="team-gpt-4o-mini",
            )
            is False
        )


class TestIncrementAllowedFailsServiceTarget:
    def test_fail_counter_bump_declares_the_router_cooldowns_key_family(self):
        """The allowed_fails INCR is cooldown bookkeeping, so its service span must read
        ``redis.incr router_cooldowns`` rather than a bare ``redis.incr``."""
        seen: list[str | None] = []
        cache = MagicMock(spec=DualCache)

        def _increment(**_kwargs):
            seen.append(current_service_target())
            return 2

        cache.increment_cache.side_effect = _increment

        assert _increment_allowed_fails(cache, "deployment:dep-1:fails", ttl=60.0) == 2
        assert seen == ["router_cooldowns"]
        assert current_service_target() is None

    def test_in_memory_fallback_reads_under_the_same_target(self):
        seen: list[str | None] = []
        cache = MagicMock(spec=DualCache)
        cache.increment_cache.side_effect = ConnectionError("redis down")

        def _get(**_kwargs):
            seen.append(current_service_target())
            return 4

        cache.get_cache.side_effect = _get

        assert _increment_allowed_fails(cache, "deployment:dep-1:fails", ttl=60.0) == 4
        assert seen == ["router_cooldowns"]


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
def setup_and_teardown():
    """
    This fixture reloads litellm before every function. To speed up testing by removing callbacks being chained.
    """
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    try:
        if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
            importlib.reload(litellm.proxy.proxy_server)
    except Exception:
        pass
    loop = asyncio.get_event_loop_policy().new_event_loop()
    asyncio.set_event_loop(loop)
    yield
    loop.close()
    asyncio.set_event_loop(None)


def _make_router(model_list: list, **kwargs) -> Router:
    return Router(model_list=model_list, **kwargs)


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestDeploymentLevelAllowedFails:
    def test_deployment_level_allowed_fails_overrides_router_level(self):
        """
        A deployment with model_info.allowed_fails=0 must enter cooldown after 1
        failure even when the router-level allowed_fails=10.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {
                        "id": "primary",
                        "allowed_fails": 0,
                    },
                },
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {"id": "secondary"},
                },
            ],
            allowed_fails=10,
        )

        _exception = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        should_cooldown = _should_cooldown_deployment(
            litellm_router_instance=router,
            deployment="primary",
            exception_status=429,
            original_exception=_exception,
        )

        assert should_cooldown is True, "Deployment-level allowed_fails=0 should force cooldown after first failure"

    def test_deployment_level_allowed_fails_does_not_affect_other_deployments(self):
        """
        A deployment without model_info.allowed_fails must still use the router-level
        allowed_fails and not be pulled into cooldown prematurely.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {
                        "id": "primary",
                        "allowed_fails": 0,
                    },
                },
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {"id": "secondary"},
                },
            ],
            allowed_fails=10,
        )

        _exception = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        should_cooldown = _should_cooldown_deployment(
            litellm_router_instance=router,
            deployment="secondary",
            exception_status=429,
            original_exception=_exception,
        )

        assert should_cooldown is False, (
            "secondary has no deployment-level policy; with allowed_fails=10 it should not cool down on first failure"
        )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestDeploymentLevelAllowedFailsPolicyByExceptionType:
    def test_rate_limit_error_triggers_cooldown_with_zero_threshold(self):
        """
        RateLimitErrorAllowedFails=0 must trigger cooldown after 1 RateLimitError
        even when allowed_fails=5 for other exception types.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {
                        "id": "primary",
                        "allowed_fails_policy": {
                            "RateLimitErrorAllowedFails": 0,
                            "InternalServerErrorAllowedFails": 5,
                        },
                    },
                },
            ],
            allowed_fails=10,
        )

        rate_limit_exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        should_cooldown = _should_cooldown_deployment(
            litellm_router_instance=router,
            deployment="primary",
            exception_status=429,
            original_exception=rate_limit_exc,
        )

        assert should_cooldown is True, "RateLimitErrorAllowedFails=0 must trigger cooldown on first rate limit error"

    def test_internal_server_error_respects_per_exception_threshold(self):
        """
        InternalServerErrorAllowedFails=5 must allow 5 InternalServerErrors before cooldown.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {
                        "id": "primary",
                        "allowed_fails_policy": {
                            "RateLimitErrorAllowedFails": 0,
                            "InternalServerErrorAllowedFails": 5,
                        },
                    },
                },
            ],
            allowed_fails=10,
        )

        ise = litellm.InternalServerError("Internal error", "openai", "gpt-4")

        for _ in range(5):
            should_cooldown = _should_cooldown_deployment(
                litellm_router_instance=router,
                deployment="primary",
                exception_status=500,
                original_exception=ise,
            )
            assert should_cooldown is False, "Should not cooldown within the allowed_fails threshold"

        should_cooldown = _should_cooldown_deployment(
            litellm_router_instance=router,
            deployment="primary",
            exception_status=500,
            original_exception=ise,
        )
        assert should_cooldown is True, "Should cooldown after exceeding InternalServerErrorAllowedFails=5"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestExceptionTypeCountersTrackedIndependently:
    def test_cache_key_suffix_separates_exception_type_counters(self):
        """
        When cache_key_suffix is provided, fail counters for different exception types
        must be independent; RateLimitError fails must not bleed into generic counters.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {"id": "primary"},
                },
            ],
            allowed_fails=10,
        )

        rate_limit_exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        ise = litellm.InternalServerError("Internal error", "openai", "gpt-4")

        for _ in range(3):
            should_cooldown_based_on_allowed_fails_policy(
                litellm_router_instance=router,
                deployment="primary",
                original_exception=rate_limit_exc,
                allowed_fails_override=5,
                cache_key_suffix="RateLimitError",
            )

        rl_counter = router.cache.get_cache(key="deployment:primary:allowed_fails:RateLimitError") or 0
        generic_counter = router.cache.get_cache(key="deployment:primary:allowed_fails:generic") or 0

        assert rl_counter == 3, "RateLimitError counter should be 3"
        assert generic_counter == 0, "generic counter must be untouched by RateLimitError increments"

        should_cooldown_based_on_allowed_fails_policy(
            litellm_router_instance=router,
            deployment="primary",
            original_exception=ise,
            allowed_fails_override=5,
            cache_key_suffix="generic",
        )

        generic_counter_after = router.cache.get_cache(key="deployment:primary:allowed_fails:generic") or 0
        rl_counter_after = router.cache.get_cache(key="deployment:primary:allowed_fails:RateLimitError") or 0

        assert generic_counter_after == 1, "generic counter should now be 1"
        assert rl_counter_after == 3, "RateLimitError counter must remain unchanged after InternalServerError"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestCooldownCacheTTLCorrection:
    def _make_cooldown_cache(self) -> CooldownCache:
        in_memory = InMemoryCache()
        dual_cache = DualCache(in_memory_cache=in_memory)
        return CooldownCache(cache=dual_cache, default_cooldown_time=60.0)

    def test_expired_entry_evicted_and_not_returned(self):
        """
        An entry with timestamp+cooldown_time in the past must be evicted from
        in-memory cache and excluded from the active cooldown list.
        """
        cc = self._make_cooldown_cache()
        model_id = "expired-deployment"
        key = CooldownCache.get_cooldown_cache_key(model_id)

        expired_value: CooldownCacheValue = {
            "exception_received": "Rate limit",
            "status_code": "429",
            "timestamp": time.time() - 120.0,
            "cooldown_time": 60.0,
        }
        cc.in_memory_cache.set_cache(key, expired_value, ttl=600)

        active = cc.get_active_cooldowns(model_ids=[model_id], parent_otel_span=None)

        assert active == [], "Expired cooldown entry must not appear in active cooldowns"
        assert cc.in_memory_cache.get_cache(key) is None, "Expired entry must be evicted from in-memory cache"

    def test_active_entry_is_returned(self):
        """
        An entry whose cooldown window has not elapsed must appear in the active list.
        """
        cc = self._make_cooldown_cache()
        model_id = "active-deployment"
        key = CooldownCache.get_cooldown_cache_key(model_id)

        active_value: CooldownCacheValue = {
            "exception_received": "Rate limit",
            "status_code": "429",
            "timestamp": time.time(),
            "cooldown_time": 60.0,
        }
        cc.in_memory_cache.set_cache(key, active_value, ttl=60)

        active = cc.get_active_cooldowns(model_ids=[model_id], parent_otel_span=None)

        assert len(active) == 1
        assert active[0][0] == model_id

    def test_ttl_corrected_when_in_memory_expiry_far_exceeds_remaining(self):
        """
        When DualCache backfills from Redis using the default 600s TTL, the in-memory
        TTL must be corrected to min(remaining, 60) seconds.
        """
        cc = self._make_cooldown_cache()
        model_id = "backfilled-deployment"
        key = CooldownCache.get_cooldown_cache_key(model_id)

        remaining = 30.0
        value: CooldownCacheValue = {
            "exception_received": "Rate limit",
            "status_code": "429",
            "timestamp": time.time() - (60.0 - remaining),
            "cooldown_time": 60.0,
        }
        cc.in_memory_cache.set_cache(key, value, ttl=600)

        before_expiry = cc.in_memory_cache.ttl_dict.get(key)
        assert before_expiry is not None

        cc.get_active_cooldowns(model_ids=[model_id], parent_otel_span=None)

        after_expiry = cc.in_memory_cache.ttl_dict.get(key)
        assert after_expiry is not None
        corrected_remaining = after_expiry - time.time()
        assert corrected_remaining <= 60.0, "Corrected TTL must not exceed 60s"
        assert corrected_remaining > 0, "Corrected TTL must be positive (cooldown still active)"

    @pytest.mark.asyncio
    async def test_async_expired_entry_evicted(self):
        """
        Async path must also evict expired entries.
        """
        cc = self._make_cooldown_cache()
        model_id = "async-expired"
        key = CooldownCache.get_cooldown_cache_key(model_id)

        expired_value: CooldownCacheValue = {
            "exception_received": "Rate limit",
            "status_code": "429",
            "timestamp": time.time() - 120.0,
            "cooldown_time": 60.0,
        }
        cc.in_memory_cache.set_cache(key, expired_value, ttl=600)

        active = await cc.async_get_active_cooldowns(model_ids=[model_id], parent_otel_span=None)

        assert active == [], "Expired entry must not appear in async active cooldowns"
        assert cc.in_memory_cache.get_cache(key) is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestFallbackDeploymentCooldown:
    def test_trigger_cooldown_for_failed_deployment_calls_set_cooldown(self):
        """
        _trigger_cooldown_for_failed_deployment must call set_cooldown_deployments
        with the deployment ID stamped on the exception.
        """
        mock_router = MagicMock()
        mock_router.cooldown_time = 60.0
        mock_router.get_model_info.return_value = None

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        exc.failed_deployment_id = "fallback-deployment"

        with patch("litellm.router_utils.fallback_event_handlers.set_cooldown_deployments") as mock_set_cooldown:
            _trigger_cooldown_for_failed_deployment(
                litellm_router=mock_router,
                kwargs={},
                exception=exc,
            )

            mock_set_cooldown.assert_called_once()
            call_kwargs = mock_set_cooldown.call_args[1]
            assert call_kwargs["deployment"] == "fallback-deployment"
            assert call_kwargs["original_exception"] is exc

    def test_trigger_cooldown_no_op_when_deployment_id_missing(self):
        """
        _trigger_cooldown_for_failed_deployment must not raise and must skip
        set_cooldown_deployments when the exception has no failed_deployment_id.
        """
        mock_router = MagicMock()

        with patch("litellm.router_utils.fallback_event_handlers.set_cooldown_deployments") as mock_set_cooldown:
            _trigger_cooldown_for_failed_deployment(
                litellm_router=mock_router,
                kwargs={},
                exception=RuntimeError("no stamped deployment id"),
            )

            mock_set_cooldown.assert_not_called()

    def test_trigger_cooldown_does_not_trust_caller_supplied_metadata_bucket(self):
        """
        A metadata bucket can't reliably be told apart from a caller-supplied one
        without knowing the call's function_name, so a client with permission to
        set metadata must not be able to get an arbitrary deployment cooled down
        by forging a deployment_model_name marker.
        """
        mock_router = MagicMock()
        mock_router.cooldown_time = 60.0
        mock_router.get_model_info.return_value = None

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        kwargs = {
            "metadata": {
                "model_info": {"id": "attacker-chosen-deployment"},
                "deployment_model_name": "gpt-4",
            }
        }

        with patch("litellm.router_utils.fallback_event_handlers.set_cooldown_deployments") as mock_set_cooldown:
            _trigger_cooldown_for_failed_deployment(
                litellm_router=mock_router,
                kwargs=kwargs,
                exception=exc,
            )

            mock_set_cooldown.assert_not_called()

    def test_trigger_cooldown_increments_failure_counter_before_cooldown_check(self):
        """
        The fallback path must feed the same per-minute failure counter the
        primary path uses, or repeated fallback failures never accumulate toward
        the default percent-fail-rate cooldown threshold.
        """
        mock_router = MagicMock()
        mock_router.cooldown_time = 60.0
        mock_router.get_model_info.return_value = None

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        exc.failed_deployment_id = "fallback-deployment"

        with (
            patch("litellm.router_utils.fallback_event_handlers.set_cooldown_deployments") as mock_set_cooldown,
            patch(
                "litellm.router_utils.fallback_event_handlers.increment_deployment_failures_for_current_minute"
            ) as mock_increment,
        ):
            _trigger_cooldown_for_failed_deployment(litellm_router=mock_router, kwargs={}, exception=exc)

            mock_increment.assert_called_once_with(
                litellm_router_instance=mock_router, deployment_id="fallback-deployment"
            )
            mock_set_cooldown.assert_called_once()

    def test_trigger_cooldown_uses_deployment_cooldown_time_override(self):
        """
        When the deployment has a model_info.cooldown_time, that value must be
        passed as time_to_cooldown rather than the router-level cooldown_time.
        """
        mock_router = MagicMock()
        mock_router.cooldown_time = 300.0
        mock_router.get_model_info.return_value = {"model_info": {"cooldown_time": 30.0}}

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        exc.failed_deployment_id = "fallback-deployment"

        with patch("litellm.router_utils.fallback_event_handlers.set_cooldown_deployments") as mock_set_cooldown:
            _trigger_cooldown_for_failed_deployment(
                litellm_router=mock_router,
                kwargs={},
                exception=exc,
            )

            call_kwargs = mock_set_cooldown.call_args[1]
            assert call_kwargs["time_to_cooldown"] == 30.0, (
                "Deployment-level cooldown_time must override router-level value"
            )

    def test_trigger_cooldown_skipped_for_advisor_orchestration_failure(self):
        """
        A failure tagged as originating from advisor orchestration (not the selected
        deployment) must not cool down the fallback deployment, matching the same
        guard already applied in Router.deployment_callback_on_failure.
        """
        mock_router = MagicMock()
        mock_router.cooldown_time = 60.0
        mock_router.get_model_info.return_value = None

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        exc.failed_deployment_id = "fallback-deployment"
        mark_advisor_orchestration_failure(exc)

        with patch("litellm.router_utils.fallback_event_handlers.set_cooldown_deployments") as mock_set_cooldown:
            _trigger_cooldown_for_failed_deployment(
                litellm_router=mock_router,
                kwargs={},
                exception=exc,
            )

            mock_set_cooldown.assert_not_called()

    def test_trigger_cooldown_falls_back_to_litellm_params_cooldown_time(self):
        """
        cooldown_time has pre-existing litellm_params support on the primary
        failure path (Router.deployment_callback_on_failure), so it must still be
        honored as a fallback when model_info doesn't set it, unlike the new
        allowed_fails/allowed_fails_policy fields which are model_info-only.
        """
        mock_router = MagicMock()
        mock_router.cooldown_time = 300.0
        mock_router.get_model_info.return_value = {"litellm_params": {"cooldown_time": 30.0}}

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        exc.failed_deployment_id = "fallback-deployment"

        with patch("litellm.router_utils.fallback_event_handlers.set_cooldown_deployments") as mock_set_cooldown:
            _trigger_cooldown_for_failed_deployment(
                litellm_router=mock_router,
                kwargs={},
                exception=exc,
            )

            call_kwargs = mock_set_cooldown.call_args[1]
            assert call_kwargs["time_to_cooldown"] == 30.0, (
                "litellm_params.cooldown_time must still be honored as a fallback"
            )

    def test_trigger_cooldown_prefers_model_info_cooldown_time_over_litellm_params(self):
        mock_router = MagicMock()
        mock_router.cooldown_time = 300.0
        mock_router.get_model_info.return_value = {
            "model_info": {"cooldown_time": 15.0},
            "litellm_params": {"cooldown_time": 30.0},
        }

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        exc.failed_deployment_id = "fallback-deployment"

        with patch("litellm.router_utils.fallback_event_handlers.set_cooldown_deployments") as mock_set_cooldown:
            _trigger_cooldown_for_failed_deployment(
                litellm_router=mock_router,
                kwargs={},
                exception=exc,
            )

            call_kwargs = mock_set_cooldown.call_args[1]
            assert call_kwargs["time_to_cooldown"] == 15.0, "model_info.cooldown_time must take priority"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestSingleDeploymentModelGroupProtection:
    def test_generic_allowed_fails_does_not_bypass_single_deployment_protection(self):
        """
        Setting only a generic model_info.allowed_fails on a single-deployment model
        group must not disable the "avoid cooldowns on single deployment model groups"
        safety net; before this feature existed the field had no effect at all here,
        so a plain 500 error must behave the same as the no-policy control.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {"id": "solo", "allowed_fails": 1},
                },
            ],
        )

        exc = Exception("Internal error")
        for _ in range(2):
            should_cooldown = _should_cooldown_deployment(
                litellm_router_instance=router,
                deployment="solo",
                exception_status=500,
                original_exception=exc,
            )
            assert should_cooldown is False, (
                "single-deployment model group must stay protected from a generic allowed_fails override"
            )

    def test_named_exception_policy_still_overrides_single_deployment_protection(self):
        """
        Unlike a generic allowed_fails, an explicit per-exception-type allowed_fails_policy
        entry is a deliberate, unambiguous opt-in and must still apply even on a
        single-deployment model group.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {
                        "id": "solo",
                        "allowed_fails_policy": {"RateLimitErrorAllowedFails": 0},
                    },
                },
            ],
        )

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        should_cooldown = _should_cooldown_deployment(
            litellm_router_instance=router,
            deployment="solo",
            exception_status=429,
            original_exception=exc,
        )
        assert should_cooldown is True, "explicit per-exception-type policy must still cool down a solo deployment"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestShouldCooldownBasedOnAllowedFailsPolicyFalsyZero:
    def test_router_level_policy_of_zero_is_not_swallowed_by_allowed_fails(self):
        """
        Router.get_allowed_fails_from_policy returning 0 (a legitimate "cooldown after
        the very first failure" policy) must not be treated as falsy and replaced by
        router.allowed_fails.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {"id": "primary"},
                },
            ],
            allowed_fails=10,
            allowed_fails_policy=AllowedFailsPolicy(RateLimitErrorAllowedFails=0),
        )

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        should_cooldown = should_cooldown_based_on_allowed_fails_policy(
            litellm_router_instance=router,
            deployment="primary",
            original_exception=exc,
        )
        assert should_cooldown is True, "RateLimitErrorAllowedFails=0 must cool down after the first failure"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestResolveAllowedFailsFromPolicyFallsThrough:
    def test_none_value_on_first_match_falls_through_to_next_type(self):
        """
        ContentPolicyViolationError is also a BadRequestError; if the policy names
        ContentPolicyViolationError but leaves its value unset (None) while setting
        BadRequestErrorAllowedFails, resolution must fall through to the
        BadRequestError entry rather than stopping at the first isinstance match.
        """
        policy = {
            "ContentPolicyViolationErrorAllowedFails": None,
            "BadRequestErrorAllowedFails": 3,
        }
        exc = litellm.ContentPolicyViolationError("flagged", "openai", "gpt-4")
        result = _resolve_allowed_fails_from_policy(policy=policy, exception=exc)
        assert result == 3, "must fall through to BadRequestErrorAllowedFails when the more specific field is unset"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestDeploymentCallbackOnFailureCooldownTimePrecedence:
    def test_model_info_cooldown_time_used_in_primary_sync_path(self):
        """
        Router.deployment_callback_on_failure (the primary sync failure-callback path,
        as opposed to the fallback path covered by TestFallbackDeploymentCooldown) must
        also honor a model_info.cooldown_time, not just litellm_params.cooldown_time.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {"id": "primary", "cooldown_time": 15.0},
                },
            ],
        )

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        kwargs = {
            "exception": exc,
            "litellm_params": {
                "model_info": {"id": "primary", "cooldown_time": 15.0},
            },
        }

        with patch("litellm.router.set_cooldown_deployments") as mock_set_cooldown:
            router.deployment_callback_on_failure(
                kwargs=kwargs,
                completion_response=None,
                start_time=0,
                end_time=1,
            )

            mock_set_cooldown.assert_called_once()
            call_kwargs = mock_set_cooldown.call_args[1]
            assert call_kwargs["time_to_cooldown"] == 15.0, (
                "model_info.cooldown_time must be honored in the primary sync failure-callback path"
            )

    def test_litellm_params_cooldown_time_still_honored_as_fallback(self):
        """cooldown_time has pre-existing litellm_params support on this primary
        path; it must keep working when model_info doesn't set it."""
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4", "cooldown_time": 20.0},
                    "model_info": {"id": "primary"},
                },
            ],
        )

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        kwargs = {
            "exception": exc,
            "litellm_params": {
                "model_info": {"id": "primary"},
                "cooldown_time": 20.0,
            },
        }

        with patch("litellm.router.set_cooldown_deployments") as mock_set_cooldown:
            router.deployment_callback_on_failure(
                kwargs=kwargs,
                completion_response=None,
                start_time=0,
                end_time=1,
            )

            call_kwargs = mock_set_cooldown.call_args[1]
            assert call_kwargs["time_to_cooldown"] == 20.0, "litellm_params.cooldown_time must still be honored"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestNewAllowedFailsPolicyFields:
    def test_service_unavailable_error_matched_by_policy(self):
        """
        ServiceUnavailableError must be matched against ServiceUnavailableErrorAllowedFails.
        """
        policy = {"ServiceUnavailableErrorAllowedFails": 0}
        exc = litellm.ServiceUnavailableError("Service unavailable", "openai", "gpt-4")
        result = _resolve_allowed_fails_from_policy(policy=policy, exception=exc)
        assert result == 0

    def test_bad_gateway_error_matched_by_policy(self):
        """
        BadGatewayError must be matched against BadGatewayErrorAllowedFails.
        """
        policy = {"BadGatewayErrorAllowedFails": 2}
        exc = litellm.BadGatewayError("Bad gateway", "openai", "gpt-4")
        result = _resolve_allowed_fails_from_policy(policy=policy, exception=exc)
        assert result == 2

    def test_not_found_error_matched_by_policy(self):
        """
        NotFoundError must be matched against NotFoundErrorAllowedFails.
        """
        policy = {"NotFoundErrorAllowedFails": 1}
        exc = litellm.NotFoundError("Not found", "openai", "gpt-4")
        result = _resolve_allowed_fails_from_policy(policy=policy, exception=exc)
        assert result == 1

    def test_unknown_exception_type_returns_none(self):
        """
        An exception type not in the policy mapping must return None.
        """
        policy = {"RateLimitErrorAllowedFails": 0}
        exc = ValueError("unexpected error")
        result = _resolve_allowed_fails_from_policy(policy=policy, exception=exc)
        assert result is None

    def test_allowed_fails_policy_model_accepts_new_fields(self):
        """
        AllowedFailsPolicy Pydantic model must accept the three new fields.
        """
        policy = AllowedFailsPolicy(
            ServiceUnavailableErrorAllowedFails=3,
            BadGatewayErrorAllowedFails=2,
            NotFoundErrorAllowedFails=1,
        )
        assert policy.ServiceUnavailableErrorAllowedFails == 3
        assert policy.BadGatewayErrorAllowedFails == 2
        assert policy.NotFoundErrorAllowedFails == 1


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestRouterLevelGetAllowedFailsFromPolicy:
    """Router.get_allowed_fails_from_policy must handle all AllowedFailsPolicy fields."""

    def _make_router(self, **policy_kwargs):
        return Router(
            model_list=[{"model_name": "gpt-4", "litellm_params": {"model": "gpt-4", "api_key": "fake"}}],
            allowed_fails_policy=AllowedFailsPolicy(**policy_kwargs),
        )

    def test_internal_server_error_returned(self):
        router = self._make_router(InternalServerErrorAllowedFails=7)
        exc = litellm.InternalServerError("500 error", "openai", "gpt-4")
        assert router.get_allowed_fails_from_policy(exc) == 7

    def test_service_unavailable_error_returned(self):
        router = self._make_router(ServiceUnavailableErrorAllowedFails=4)
        exc = litellm.ServiceUnavailableError("503 error", "openai", "gpt-4")
        assert router.get_allowed_fails_from_policy(exc) == 4

    def test_bad_gateway_error_returned(self):
        router = self._make_router(BadGatewayErrorAllowedFails=2)
        exc = litellm.BadGatewayError("502 error", "openai", "gpt-4")
        assert router.get_allowed_fails_from_policy(exc) == 2

    def test_not_found_error_returned(self):
        router = self._make_router(NotFoundErrorAllowedFails=1)
        exc = litellm.NotFoundError("404 error", "openai", "gpt-4")
        assert router.get_allowed_fails_from_policy(exc) == 1

    def test_unmatched_exception_returns_none(self):
        router = self._make_router(InternalServerErrorAllowedFails=5)
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        assert router.get_allowed_fails_from_policy(exc) is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_router_cooldown_event_callback_no_deployment():
    """
    Test the router_cooldown_event_callback function

    Ensures that the router_cooldown_event_callback function does not raise an error when no deployment is found

    In this scenario it should do nothing
    """
    # Mock Router instance
    mock_router = MagicMock()
    mock_router.get_deployment.return_value = None

    await router_cooldown_event_callback(
        litellm_router_instance=mock_router,
        deployment_id="test-deployment",
        exception_status="429",
        cooldown_time=60.0,
    )

    # Assert that the router's get_deployment method was called
    mock_router.get_deployment.assert_called_once_with(model_id="test-deployment")


@pytest.fixture
def testing_litellm_router():
    return Router(
        model_list=[
            {
                "model_name": "gpt-5-mini",
                "litellm_params": {"model": "gpt-5-mini"},
                "model_id": "test_deployment",
            },
            {
                "model_name": "test_deployment",
                "litellm_params": {"model": "openai/test_deployment"},
                "model_id": "test_deployment_2",
            },
            {
                "model_name": "test_deployment",
                "litellm_params": {"model": "openai/test_deployment-2"},
                "model_id": "test_deployment_3",
            },
        ]
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_run_cooldown_logic(testing_litellm_router):
    testing_litellm_router.disable_cooldowns = True
    # don't run cooldown logic if disable_cooldowns is True
    assert _should_run_cooldown_logic(testing_litellm_router, "test_deployment", 500, Exception("Test")) is False

    # don't cooldown if deployment is None
    testing_litellm_router.disable_cooldowns = False
    assert _should_run_cooldown_logic(testing_litellm_router, None, 500, Exception("Test")) is False


@pytest.fixture
def single_deployment_router():
    """A router with one deployment whose model_info.id is the lookup-able
    "dep-1" (unlike `testing_litellm_router`'s top-level "model_id" key, which
    is not absorbed into model_info.id and so never resolves via
    get_model_info/get_model_group)."""
    return Router(
        model_list=[
            {
                "model_name": "gpt-5-mini",
                "litellm_params": {"model": "gpt-5-mini"},
                "model_info": {"id": "dep-1"},
            },
        ]
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_run_cooldown_logic_generic_bad_request_excluded_by_default(
    single_deployment_router,
):
    """A generic BadRequestError/ContentPolicyViolationError (400) is excluded from
    cooldown evaluation by _is_cooldown_required when no allowed_fails_policy is
    configured for that exception type. This is the pre-existing, intentional
    default: a client error is usually not the deployment's fault."""
    exc = litellm.BadRequestError("bad request", "openai", "gpt-5-mini")
    assert _should_run_cooldown_logic(single_deployment_router, "dep-1", 400, exc) is False


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_run_cooldown_logic_router_level_policy_does_not_override_bad_request_exclusion(
    single_deployment_router,
):
    """A router-level allowed_fails_policy is a pre-existing, router-wide setting that
    predates the per-deployment override feature, so it must keep its existing behavior
    and stay subject to the generic 4XX exclusion. Only an explicit deployment-level
    policy (an unambiguous per-exception opt-in for that one deployment) overrides it;
    see test_should_run_cooldown_logic_explicit_deployment_level_policy_overrides_content_policy_exclusion."""
    exc = litellm.BadRequestError("bad request", "openai", "gpt-5-mini")
    single_deployment_router.allowed_fails_policy = AllowedFailsPolicy(BadRequestErrorAllowedFails=5)
    assert _should_run_cooldown_logic(single_deployment_router, "dep-1", 400, exc) is False


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_run_cooldown_logic_explicit_deployment_level_policy_overrides_content_policy_exclusion(
    single_deployment_router,
):
    """Same as the router-level case, but for a deployment-level allowed_fails_policy
    entry (this PR's per-deployment feature) targeting ContentPolicyViolationError."""
    exc = litellm.ContentPolicyViolationError("flagged content", "openai", "gpt-5-mini")
    deployment_dict = single_deployment_router.get_model_info(id="dep-1")
    deployment_dict["model_info"]["allowed_fails_policy"] = {"ContentPolicyViolationErrorAllowedFails": 0}
    assert _should_run_cooldown_logic(single_deployment_router, "dep-1", 400, exc) is True


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestHasExplicitAllowedFailsPolicyForException:
    def test_no_policy_anywhere_returns_false(self, single_deployment_router):
        exc = litellm.BadRequestError("bad request", "openai", "gpt-5-mini")
        assert _has_explicit_allowed_fails_policy_for_exception(single_deployment_router, "dep-1", exc) is False

    def test_router_level_policy_for_matching_exception_returns_false(self, single_deployment_router):
        """Deliberately scoped to deployment-level only: a router-level policy
        predates this feature and must not be treated as an explicit per-exception
        opt-in for cooldown-gate purposes."""
        exc = litellm.RateLimitError("rate limited", "openai", "gpt-5-mini")
        single_deployment_router.allowed_fails_policy = AllowedFailsPolicy(RateLimitErrorAllowedFails=3)
        assert _has_explicit_allowed_fails_policy_for_exception(single_deployment_router, "dep-1", exc) is False

    def test_router_level_policy_for_different_exception_returns_false(self, single_deployment_router):
        exc = litellm.BadRequestError("bad request", "openai", "gpt-5-mini")
        single_deployment_router.allowed_fails_policy = AllowedFailsPolicy(RateLimitErrorAllowedFails=3)
        assert _has_explicit_allowed_fails_policy_for_exception(single_deployment_router, "dep-1", exc) is False

    def test_deployment_level_policy_for_matching_exception_returns_true(self, single_deployment_router):
        exc = litellm.ContentPolicyViolationError("flagged", "openai", "gpt-5-mini")
        deployment_dict = single_deployment_router.get_model_info(id="dep-1")
        deployment_dict["model_info"]["allowed_fails_policy"] = {"ContentPolicyViolationErrorAllowedFails": 0}
        assert _has_explicit_allowed_fails_policy_for_exception(single_deployment_router, "dep-1", exc) is True

    def test_none_deployment_returns_false(self, single_deployment_router):
        exc = litellm.RateLimitError("rate limited", "openai", "gpt-5-mini")
        single_deployment_router.allowed_fails_policy = AllowedFailsPolicy(RateLimitErrorAllowedFails=3)
        assert _has_explicit_allowed_fails_policy_for_exception(single_deployment_router, None, exc) is False


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_cooldown_deployment_rate_limit_error(testing_litellm_router):
    """
    Test the _should_cooldown_deployment function when a rate limit error occurs
    """
    # Test 429 error (rate limit) -> always cooldown a deployment returning 429s
    _exception = litellm.exceptions.RateLimitError("Rate limit", "openai", "gpt-5-mini")
    assert _should_cooldown_deployment(testing_litellm_router, "test_deployment", 429, _exception) is True


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_cooldown_deployment_auth_limit_error(testing_litellm_router):
    """
    Test the _should_cooldown_deployment function when an auth limit error occurs
    """
    # Test 401 error (auth limit) -> always cooldown a deployment returning 401s
    _exception = litellm.exceptions.AuthenticationError("Unauthorized", "openai", "gpt-5-mini")
    assert _should_cooldown_deployment(testing_litellm_router, "test_deployment", 401, _exception) is True


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize("exception_status", (401, 402))
def test_is_cooldown_required_for_account_errors(testing_litellm_router, exception_status):
    assert (
        _is_cooldown_required(
            litellm_router_instance=testing_litellm_router,
            model_id="test_deployment",
            exception_status=exception_status,
        )
        is True
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize("allowed_fails", (None, 0))
def test_single_deployment_402_does_not_cooldown(
    allowed_fails: int | None,
) -> None:
    assert (
        _should_cooldown_deployment(
            Router(
                model_list=[
                    {
                        "model_name": "gpt-5-mini",
                        "litellm_params": {"model": "gpt-5-mini"},
                        "model_info": {"id": "dep-1"},
                    },
                ],
                allowed_fails=allowed_fails,
            ),
            "dep-1",
            402,
            litellm.PaymentRequiredError(
                message="Insufficient credits",
                model="gpt-5-mini",
                llm_provider="openai",
            ),
        )
        is False
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_single_deployment_402_respects_router_allowed_fails_policy() -> None:
    assert (
        _should_cooldown_deployment(
            Router(
                model_list=[
                    {
                        "model_name": "gpt-5-mini",
                        "litellm_params": {"model": "gpt-5-mini"},
                        "model_info": {"id": "dep-1"},
                    },
                ],
                allowed_fails_policy=AllowedFailsPolicy(BadRequestErrorAllowedFails=0),
            ),
            "dep-1",
            402,
            litellm.PaymentRequiredError(
                message="Insufficient credits",
                model="gpt-5-mini",
                llm_provider="openai",
            ),
        )
        is True
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_single_deployment_402_respects_deployment_allowed_fails_policy() -> None:
    assert (
        _should_cooldown_deployment(
            Router(
                model_list=[
                    {
                        "model_name": "gpt-5-mini",
                        "litellm_params": {"model": "gpt-5-mini"},
                        "model_info": {
                            "id": "dep-1",
                            "allowed_fails_policy": {"BadRequestErrorAllowedFails": 0},
                        },
                    },
                ],
            ),
            "dep-1",
            402,
            litellm.PaymentRequiredError(
                message="Insufficient credits",
                model="gpt-5-mini",
                llm_provider="openai",
            ),
        )
        is True
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_multi_deployment_402_cools_down(testing_litellm_router: Router) -> None:
    assert (
        _should_cooldown_deployment(
            testing_litellm_router,
            "test_deployment",
            402,
            litellm.PaymentRequiredError(
                message="Insufficient credits",
                model="gpt-5-mini",
                llm_provider="openai",
            ),
        )
        is True
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_should_cooldown_deployment(testing_litellm_router):
    """
    Cooldown a deployment if it fails 60% of requests in 1 minute - DEFAULT threshold is 50%
    """
    import logging

    from litellm._logging import verbose_router_logger

    verbose_router_logger.setLevel(logging.DEBUG)

    # Test 429 error (rate limit) -> always cooldown a deployment returning 429s
    _exception = litellm.exceptions.RateLimitError("Rate limit", "openai", "gpt-5-mini")
    assert _should_cooldown_deployment(testing_litellm_router, "test_deployment", 429, _exception) is True

    available_deployment = testing_litellm_router.get_available_deployment(model="test_deployment")
    print("available_deployment", available_deployment)
    assert available_deployment is not None

    deployment_id = available_deployment["model_info"]["id"]
    print("deployment_id", deployment_id)

    # set current success for deployment to 40
    for _ in range(40):
        increment_deployment_successes_for_current_minute(
            litellm_router_instance=testing_litellm_router, deployment_id=deployment_id
        )

    # now we fail 40 requests in a row
    tasks = []
    for _ in range(41):
        tasks.append(
            testing_litellm_router.acompletion(
                model=deployment_id,
                messages=[{"role": "user", "content": "Hello, world!"}],
                max_tokens=100,
                mock_response="litellm.InternalServerError",
            )
        )
    try:
        await asyncio.gather(*tasks)
    except Exception:
        pass

    await asyncio.sleep(1)

    # expect this to fail since it's now 51% of requests are failing
    assert _should_cooldown_deployment(testing_litellm_router, deployment_id, 500, Exception("Test")) is True


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_should_cooldown_deployment_allowed_fails_set_on_router():
    """
    Test the _should_cooldown_deployment function when Router.allowed_fails is set
    """
    # Create a Router instance with a test deployment
    router = Router(
        model_list=[
            {
                "model_name": "gpt-5-mini",
                "litellm_params": {"model": "gpt-5-mini"},
                "model_id": "test_deployment",
            },
        ]
    )

    # Set up allowed_fails for the test deployment
    router.allowed_fails = 100

    # should not cooldown when fails are below the allowed limit
    for _ in range(100):
        assert _should_cooldown_deployment(router, "test_deployment", 500, Exception("Test")) is False

    assert _should_cooldown_deployment(router, "test_deployment", 500, Exception("Test")) is True


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_increment_deployment_successes_for_current_minute_does_not_write_to_redis(
    testing_litellm_router,
):
    """
    Ensure tracking deployment metrics does not write to redis

    Important - If it writes to redis on every request it will seriously impact performance / latency
    """
    from litellm.caching.dual_cache import DualCache
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.caching.redis_cache import RedisCache
    from litellm.router_utils.router_callbacks.track_deployment_metrics import (
        increment_deployment_successes_for_current_minute,
    )

    # Mock RedisCache
    mock_redis_cache = MagicMock(spec=RedisCache)

    testing_litellm_router.cache = DualCache(redis_cache=mock_redis_cache, in_memory_cache=InMemoryCache())

    # Call the function we're testing
    increment_deployment_successes_for_current_minute(
        litellm_router_instance=testing_litellm_router, deployment_id="test_deployment"
    )

    increment_deployment_failures_for_current_minute(
        litellm_router_instance=testing_litellm_router, deployment_id="test_deployment"
    )

    time.sleep(1)

    # Assert that no methods were called on the mock_redis_cache
    assert not mock_redis_cache.method_calls, "RedisCache methods should not be called"

    print(
        "in memory cache values=",
        testing_litellm_router.cache.in_memory_cache.cache_dict,
    )
    assert testing_litellm_router.cache.in_memory_cache.get_cache("test_deployment:successes") is not None


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_cast_exception_status_to_int():
    assert cast_exception_status_to_int(200) == 200
    assert cast_exception_status_to_int("404") == 404
    assert cast_exception_status_to_int("invalid") == 500


@pytest.fixture
def router():
    return Router(
        model_list=[
            {
                "model_name": "gpt-5.5",
                "litellm_params": {"model": "gpt-5.5"},
                "model_info": {
                    "id": "gpt-4--0",
                },
            }
        ]
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_successes_for_current_minute")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_failures_for_current_minute")
def test_should_cooldown_high_traffic_all_fails(mock_failures, mock_successes, router):
    # Simulate 10 failures, 0 successes
    from litellm.constants import SINGLE_DEPLOYMENT_TRAFFIC_FAILURE_THRESHOLD

    mock_failures.return_value = SINGLE_DEPLOYMENT_TRAFFIC_FAILURE_THRESHOLD + 1
    mock_successes.return_value = 0

    should_cooldown = _should_cooldown_deployment(
        litellm_router_instance=router,
        deployment="gpt-4--0",
        exception_status=500,
        original_exception=Exception("Test error"),
    )

    assert should_cooldown is True, "Should cooldown when all requests fail with sufficient traffic"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_successes_for_current_minute")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_failures_for_current_minute")
def test_no_cooldown_low_traffic(mock_failures, mock_successes, router):
    # Simulate 3 failures (below MIN_TRAFFIC_THRESHOLD)
    mock_failures.return_value = 3
    mock_successes.return_value = 0

    should_cooldown = _should_cooldown_deployment(
        litellm_router_instance=router,
        deployment="gpt-4--0",
        exception_status=500,
        original_exception=Exception("Test error"),
    )

    assert should_cooldown is False, "Should not cooldown when traffic is below threshold"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_successes_for_current_minute")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_failures_for_current_minute")
def test_cooldown_rate_limit(mock_failures, mock_successes, router):
    """
    Don't cooldown single deployment models, for anything besides traffic
    """
    mock_failures.return_value = 1
    mock_successes.return_value = 0

    should_cooldown = _should_cooldown_deployment(
        litellm_router_instance=router,
        deployment="gpt-4--0",
        exception_status=429,  # Rate limit error
        original_exception=Exception("Rate limit exceeded"),
    )

    assert should_cooldown is False, "Should not cooldown on rate limit error for single deployment models"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_successes_for_current_minute")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_failures_for_current_minute")
def test_mixed_success_failure(mock_failures, mock_successes, router):
    # Simulate 3 failures, 7 successes
    mock_failures.return_value = 3
    mock_successes.return_value = 7

    should_cooldown = _should_cooldown_deployment(
        litellm_router_instance=router,
        deployment="gpt-4--0",
        exception_status=500,
        original_exception=Exception("Test error"),
    )

    assert should_cooldown is False, "Should not cooldown when failure rate is below threshold"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_is_cooldown_required_empty_string_exception_status(testing_litellm_router):
    """
    Test that _is_cooldown_required returns False when exception_status is an empty string
    """
    result = _is_cooldown_required(
        litellm_router_instance=testing_litellm_router,
        model_id="test_deployment",
        exception_status="",
    )

    assert result is False, "Should not require cooldown when exception_status is empty string"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_cooldown_deployment_minimum_request_threshold(testing_litellm_router):
    """
    Test that error rate cooldown does NOT trigger on first failure.

    Fixes GitHub issue #17418: Error Rate Cooldown Triggers on First Failed Request

    The problem: With DEFAULT_FAILURE_THRESHOLD_PERCENT=0.5 (50%), a deployment
    gets cooled down after just 1 failed request because 1/1 = 100% > 50%.

    The fix: Add a minimum request threshold (DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS)
    before applying error rate cooldown.
    """
    from litellm.constants import DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS

    # Get a deployment that's not a single-deployment model group
    # (test_deployment_2 and test_deployment_3 are both for "test_deployment" model)
    available_deployment = testing_litellm_router.get_available_deployment(model="test_deployment")
    assert available_deployment is not None
    deployment_id = available_deployment["model_info"]["id"]

    # Simulate only 1 failure (below minimum threshold)
    # This should NOT trigger cooldown even though 100% > 50%
    increment_deployment_failures_for_current_minute(
        litellm_router_instance=testing_litellm_router, deployment_id=deployment_id
    )

    _exception = litellm.exceptions.InternalServerError("Internal error", "openai", "gpt-5-mini")

    # With only 1 request, should NOT cooldown (below minimum threshold)
    should_cooldown = _should_cooldown_deployment(testing_litellm_router, deployment_id, 500, _exception)
    assert should_cooldown is False, (
        f"Should NOT cooldown with only 1 failed request (below minimum threshold of {DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS})"
    )

    # Now add more failures to reach the minimum threshold
    for _ in range(DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS - 1):
        increment_deployment_failures_for_current_minute(
            litellm_router_instance=testing_litellm_router, deployment_id=deployment_id
        )

    # Now with enough requests (all failures), it SHOULD trigger cooldown
    should_cooldown = _should_cooldown_deployment(testing_litellm_router, deployment_id, 500, _exception)
    assert should_cooldown is True, (
        f"Should cooldown when we have {DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS} failed requests (100% failure rate)"
    )


@pytest.mark.asyncio
async def test_dynamic_cooldowns():
    """
    Assert kwargs for completion/embedding have 'cooldown_time' as a litellm_param
    """
    # litellm.set_verbose = True
    tmp_mock = MagicMock()

    litellm.failure_callback = [tmp_mock]

    router = Router(
        model_list=[
            {
                "model_name": "my-fake-model",
                "litellm_params": {
                    "model": "openai/gpt-1",
                    "api_key": "my-key",
                    "mock_response": Exception("this is an error"),
                },
            }
        ],
        cooldown_time=60,
    )

    try:
        _ = router.completion(
            model="my-fake-model",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            cooldown_time=0,
            num_retries=0,
        )
    except Exception:
        pass

    tmp_mock.assert_called_once()

    print(tmp_mock.call_count)

    assert "cooldown_time" in tmp_mock.call_args[0][0]["litellm_params"]
    assert tmp_mock.call_args[0][0]["litellm_params"]["cooldown_time"] == 0


@pytest.mark.asyncio
async def test_cooldown_time_zero_uses_zero_not_default():
    """
    Test that when cooldown_time=0 is passed, it uses 0 instead of the default cooldown time
    AND that the early exit logic prevents cooldown entirely
    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "cooldown_time": 0,
                },
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4",
                },
            },
        ],
        cooldown_time=300,
        num_retries=0,
    )

    with patch.object(router.cooldown_cache, "add_deployment_to_cooldown") as mock_add_cooldown:
        try:
            await router.acompletion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                mock_response="litellm.RateLimitError",
            )
        except litellm.RateLimitError:
            pass

        mock_add_cooldown.assert_not_called()

    cooldown_list = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert len(cooldown_list) == 0

    healthy_deployments, _ = await router._async_get_healthy_deployments(model="gpt-3.5-turbo", parent_otel_span=None)
    assert len(healthy_deployments) == 1


def test_should_run_cooldown_logic_early_exit_on_zero_cooldown():
    """
    Unit test for _should_run_cooldown_logic to verify early exit when time_to_cooldown is 0
    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                },
                "model_info": {
                    "id": "test-deployment-id",
                },
            }
        ],
        cooldown_time=300,
    )

    result = _should_run_cooldown_logic(
        litellm_router_instance=router,
        deployment="test-deployment-id",
        exception_status=429,
        original_exception=litellm.RateLimitError("test error", "openai", "gpt-3.5-turbo"),
        time_to_cooldown=0.0,
    )
    assert result is False, "Should not run cooldown logic when time_to_cooldown is 0"

    result = _should_run_cooldown_logic(
        litellm_router_instance=router,
        deployment="test-deployment-id",
        exception_status=429,
        original_exception=litellm.RateLimitError("test error", "openai", "gpt-3.5-turbo"),
        time_to_cooldown=1e-10,
    )
    assert result is False, "Should not run cooldown logic when time_to_cooldown is effectively 0"

    result = _should_run_cooldown_logic(
        litellm_router_instance=router,
        deployment="test-deployment-id",
        exception_status=429,
        original_exception=litellm.RateLimitError("test error", "openai", "gpt-3.5-turbo"),
        time_to_cooldown=None,
    )
    assert result is True, "Should run cooldown logic when time_to_cooldown is None"

    result = _should_run_cooldown_logic(
        litellm_router_instance=router,
        deployment="test-deployment-id",
        exception_status=429,
        original_exception=litellm.RateLimitError("test error", "openai", "gpt-3.5-turbo"),
        time_to_cooldown=60.0,
    )
    assert result is True, "Should run cooldown logic when time_to_cooldown is positive"


@pytest.mark.parametrize("num_deployments", [1, 2])
def test_single_deployment_no_cooldowns(num_deployments: int):
    """
    Do not cooldown on single deployment.

    Cooldown on multiple deployments.
    """
    model_list = []
    for i in range(num_deployments):
        model = DeploymentTypedDict(
            model_name="gpt-3.5-turbo",
            litellm_params=LiteLLMParamsTypedDict(
                model="gpt-3.5-turbo",
            ),
        )
        model_list.append(model)

    router = Router(model_list=model_list, num_retries=0)

    with patch.object(router.cooldown_cache, "add_deployment_to_cooldown", new=MagicMock()) as mock_client:
        try:
            router.completion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                mock_response="litellm.RateLimitError",
            )
        except litellm.RateLimitError:
            pass

        if num_deployments == 1:
            mock_client.assert_not_called()
        else:
            mock_client.assert_called_once()


@pytest.mark.asyncio
async def test_single_deployment_no_cooldowns_test_prod():
    """
    Do not cooldown on single deployment.

    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                },
            },
            {
                "model_name": "gpt-5",
                "litellm_params": {
                    "model": "openai/gpt-5",
                },
            },
            {
                "model_name": "gpt-12",
                "litellm_params": {
                    "model": "openai/gpt-12",
                },
            },
        ],
        num_retries=0,
    )

    with patch.object(router.cooldown_cache, "add_deployment_to_cooldown", new=MagicMock()) as mock_client:
        try:
            await router.acompletion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                mock_response="litellm.RateLimitError",
            )
        except litellm.RateLimitError:
            pass

        await asyncio.sleep(2)

        mock_client.assert_not_called()


@pytest.mark.asyncio()
async def test_high_traffic_cooldowns_all_healthy_deployments():
    """
    PROD TEST - 3 deployments, each deployment fails 25% requests. Assert that no deployments get put into cooldown
    """

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-2",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-3",
                },
            },
        ],
        set_verbose=True,
        debug_level="DEBUG",
    )

    all_deployment_ids = router.get_model_ids()

    from collections import defaultdict

    # Create a defaultdict to track successes and failures for each model ID
    model_stats = defaultdict(lambda: {"successes": 0, "failures": 0})

    litellm.set_verbose = True
    for _ in range(100):
        try:
            model_id = random.choice(all_deployment_ids)

            num_successes = model_stats[model_id]["successes"]
            num_failures = model_stats[model_id]["failures"]
            total_requests = num_failures + num_successes
            if total_requests > 0:
                print(
                    "num failures= ",
                    num_failures,
                    "num successes= ",
                    num_successes,
                    "num_failures/total = ",
                    num_failures / total_requests,
                )

            if total_requests == 0:
                mock_response = "hi"
            elif num_failures / total_requests <= 0.25:
                # Randomly decide between fail and succeed
                if random.random() < 0.5:
                    mock_response = "hi"
                else:
                    mock_response = "litellm.InternalServerError"
            else:
                mock_response = "hi"

            await router.acompletion(
                model=model_id,
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                mock_response=mock_response,
            )
            model_stats[model_id]["successes"] += 1

            await asyncio.sleep(0.0001)
        except litellm.InternalServerError:
            model_stats[model_id]["failures"] += 1
            pass
        except Exception as e:
            print("Failed test model stats=", model_stats)
            raise e
    print("model_stats: ", model_stats)

    cooldown_list = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert len(cooldown_list) == 0


@pytest.mark.asyncio()
async def test_high_traffic_cooldowns_one_bad_deployment():
    """
    PROD TEST - 3 deployments, 1- deployment fails 6/10 requests, assert that bad deployment gets put into cooldown
    """

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-2",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-3",
                },
            },
        ],
        set_verbose=True,
        debug_level="DEBUG",
    )

    all_deployment_ids = router.get_model_ids()

    from collections import defaultdict

    # Create a defaultdict to track successes and failures for each model ID
    model_stats = defaultdict(lambda: {"successes": 0, "failures": 0})
    bad_deployment_id = random.choice(all_deployment_ids)
    litellm.set_verbose = True
    for _ in range(100):
        try:
            model_id = random.choice(all_deployment_ids)

            num_successes = model_stats[model_id]["successes"]
            num_failures = model_stats[model_id]["failures"]
            total_requests = num_failures + num_successes
            if total_requests > 0:
                print(
                    "num failures= ",
                    num_failures,
                    "num successes= ",
                    num_successes,
                    "num_failures/total = ",
                    num_failures / total_requests,
                )

            if total_requests == 0:
                mock_response = "hi"
            elif bad_deployment_id == model_id:
                if num_failures / total_requests <= 0.6:
                    mock_response = "litellm.InternalServerError"

            elif num_failures / total_requests <= 0.25:
                # Randomly decide between fail and succeed
                if random.random() < 0.5:
                    mock_response = "hi"
                else:
                    mock_response = "litellm.InternalServerError"
            else:
                mock_response = "hi"

            await router.acompletion(
                model=model_id,
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                mock_response=mock_response,
            )
            model_stats[model_id]["successes"] += 1

            await asyncio.sleep(0.0001)
        except litellm.InternalServerError:
            model_stats[model_id]["failures"] += 1
            pass
        except Exception as e:
            print("Failed test model stats=", model_stats)
            raise e
    print("model_stats: ", model_stats)

    cooldown_list = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert len(cooldown_list) == 1


@pytest.mark.asyncio()
async def test_high_traffic_cooldowns_one_rate_limited_deployment():
    """
    PROD TEST - 3 deployments, 1- deployment fails 6/10 requests, assert that bad deployment gets put into cooldown
    """

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-2",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-3",
                },
            },
        ],
        set_verbose=True,
        debug_level="DEBUG",
    )

    all_deployment_ids = router.get_model_ids()

    from collections import defaultdict

    # Create a defaultdict to track successes and failures for each model ID
    model_stats = defaultdict(lambda: {"successes": 0, "failures": 0})
    bad_deployment_id = random.choice(all_deployment_ids)
    litellm.set_verbose = True
    for _ in range(100):
        try:
            model_id = random.choice(all_deployment_ids)

            num_successes = model_stats[model_id]["successes"]
            num_failures = model_stats[model_id]["failures"]
            total_requests = num_failures + num_successes
            if total_requests > 0:
                print(
                    "num failures= ",
                    num_failures,
                    "num successes= ",
                    num_successes,
                    "num_failures/total = ",
                    num_failures / total_requests,
                )

            if total_requests == 0:
                mock_response = "hi"
            elif bad_deployment_id == model_id:
                if num_failures / total_requests <= 0.6:
                    mock_response = "litellm.RateLimitError"

            elif num_failures / total_requests <= 0.25:
                # Randomly decide between fail and succeed
                if random.random() < 0.5:
                    mock_response = "hi"
                else:
                    mock_response = "litellm.InternalServerError"
            else:
                mock_response = "hi"

            await router.acompletion(
                model=model_id,
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                mock_response=mock_response,
            )
            model_stats[model_id]["successes"] += 1

            await asyncio.sleep(0.0001)
        except litellm.InternalServerError:
            model_stats[model_id]["failures"] += 1
            pass
        except litellm.RateLimitError:
            model_stats[bad_deployment_id]["failures"] += 1
            pass
        except Exception as e:
            print("Failed test model stats=", model_stats)
            raise e
    print("model_stats: ", model_stats)

    cooldown_list = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert len(cooldown_list) == 1


def test_router_fallbacks_with_cooldowns_and_model_id():
    """
    Test that after a RateLimitError, the router can still route subsequent
    requests to the same deployment (i.e., mock errors don't permanently
    cool down the deployment).
    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "gpt-3.5-turbo"},
                "model_info": {
                    "id": "123",
                },
            }
        ],
        routing_strategy="usage-based-routing-v2",
    )

    try:
        router.completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="litellm.RateLimitError",
        )
    except litellm.RateLimitError:
        pass

    response = router.completion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="hello",
    )
    assert response is not None


@pytest.mark.asyncio()
async def test_router_fallbacks_with_cooldowns_and_dynamic_credentials():
    """
    A 429 answered to a caller-supplied credential cools down none of the shared deployments,
    so the next credential still reaches them, while a 429 owned by a shared deployment does
    """
    from litellm.router_utils.cooldown_handlers import async_get_cooldown_deployments

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "gpt-3.5-turbo"},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in ("123", "456")
        ],
        num_retries=0,
    )
    messages = [{"role": "user", "content": "hi"}]

    with pytest.raises(litellm.RateLimitError):
        await router.acompletion(
            model="gpt-3.5-turbo", messages=messages, api_key="my-bad-key-1", mock_response="litellm.RateLimitError"
        )
    await asyncio.sleep(1)
    assert await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None) == []

    response = await router.acompletion(
        model="gpt-3.5-turbo", messages=messages, api_key="my-good-key-2", mock_response="served with credential 2"
    )
    assert response.choices[0].message.content == "served with credential 2"

    with pytest.raises(litellm.RateLimitError):
        await router.acompletion(model="gpt-3.5-turbo", messages=messages, mock_response="litellm.RateLimitError")
    await asyncio.sleep(1)
    cooled_down = await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    assert len(cooled_down) == 1 and cooled_down[0] in {"123", "456"}


# A wildcard deployment (litellm_params.model such as anthropic/*) serves every model of one provider account, so a
# failure of one model cools that deployment for that model alone.

_POOLED_COOLDOWNS: Final = MappingProxyType(
    {"RateLimitErrorAllowedFails": 0, "InternalServerErrorAllowedFails": 0, "ServiceUnavailableErrorAllowedFails": 0}
)
_SECOND_FAILURE_COOLS: Final = MappingProxyType(
    {"RateLimitErrorAllowedFails": 1, "InternalServerErrorAllowedFails": 1, "ServiceUnavailableErrorAllowedFails": 1}
)
# Longer than any test runs, so a cooldown a test reads was not lost to its clock.
_LONG_COOLDOWN: Final = 600
_ORG_X_FAILURES: Final = (litellm.RateLimitError, litellm.InternalServerError, litellm.ServiceUnavailableError)


def _ping() -> list[dict[str, str]]:
    return [{"role": "user", "content": "ping"}]


def _organization_copies(
    template: str = "anthropic/*", model_name: str | None = None, policy: Mapping[str, int] | None = _POOLED_COOLDOWNS
) -> list[DeploymentTypedDict]:
    """One copy of `template` per organization, each cooling on its first 429, 500 or 503 as the gateway's do, unless
    `policy` says otherwise, or, given no policy, as the router does by default. org-x wins every pick it is offered
    (weight 1 against 0), so a pick says whether org-x cools for the requested model."""
    return [
        {
            "model_name": model_name or template,
            "litellm_params": {
                "model": template,
                "api_key": f"key-{organization}",
                "weight": weight,
                "use_in_pass_through": True,
            },
            "model_info": {"id": organization, **({} if policy is None else {"allowed_fails_policy": dict(policy)})},
        }
        for organization, weight in (("org-x", 1), ("org-y", 0))
    ]


_Offers = tuple[str, str, str, str, tuple[str, ...], tuple[str, ...]]
_EVERY_OFFER_AT_ORG_X: Final[_Offers] = ("org-x", "org-x", "org-x", "org-x", ("org-x", "org-y"), ("org-x", "org-y"))
_EVERY_OFFER_AT_ORG_Y: Final[_Offers] = ("org-y", "org-y", "org-y", "org-y", ("org-y",), ("org-y",))
_ONLY_CLAUDE_A_LEFT_ORG_X: Final = (_EVERY_OFFER_AT_ORG_X, _EVERY_OFFER_AT_ORG_Y)
_NOTHING_LEFT_ORG_X: Final = (_EVERY_OFFER_AT_ORG_X, _EVERY_OFFER_AT_ORG_X)


def _ids(deployments: object) -> tuple[str, ...]:
    assert isinstance(deployments, list)
    return tuple(sorted(deployment["model_info"]["id"] for deployment in deployments))


async def _offers(router: Router, model: str) -> _Offers:
    """Every pick and healthy list a request for `model` reads: the async, sync and both pass-through picks, then the
    async and sync healthy lists the retry loops read."""
    async_healthy, _ = await router._async_get_healthy_deployments(model=model, parent_otel_span=None)  # pyright: ignore[reportPrivateUsage]  # the retry gate's read under test
    sync_healthy, _ = router._get_healthy_deployments(model=model, parent_otel_span=None)  # pyright: ignore[reportPrivateUsage]  # the retry gate's read under test
    picks: Final = (
        await router.async_get_available_deployment(model=model, request_kwargs={}),
        router.get_available_deployment(model=model),
        await router.async_get_available_deployment_for_pass_through(model=model, request_kwargs={}),
        router.get_available_deployment_for_pass_through(model=model),
    )
    async_pick, sync_pick, async_pass_through, sync_pass_through = (pick["model_info"]["id"] for pick in picks)
    return async_pick, sync_pick, async_pass_through, sync_pass_through, _ids(async_healthy), _ids(sync_healthy)


async def _offers_for_claude_b_then_claude_a(router: Router, prefix: str = "anthropic/") -> tuple[_Offers, _Offers]:
    return await _offers(router, f"{prefix}claude-b"), await _offers(router, f"{prefix}claude-a")


_ANTHROPIC_ERROR_TYPES: Final = MappingProxyType(
    {404: "not_found_error", 429: "rate_limit_error", 500: "api_error", 503: "api_error"}
)
_SSE_HEADERS: Final = MappingProxyType({"content-type": "text/event-stream"})


def _sse(event: str, payload: Mapping[str, object]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(dict(payload))}\n\n".encode()


def _message_start(model: str) -> bytes:
    message: Final = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    return _sse("message_start", {"type": "message_start", "message": message})


def _content_frames(model: str) -> bytes:
    """A stream's first frames up to its first content, the text "pong"."""
    return b"".join(
        (
            _message_start(model),
            _sse(
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            _sse(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "pong"}},
            ),
        )
    )


def _served_stream(model: str) -> bytes:
    return b"".join(
        (
            _content_frames(model),
            _sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
            _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 1},
                },
            ),
            _sse("message_stop", {"type": "message_stop"}),
        )
    )


def _served_message(model: str) -> Mapping[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "pong"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _anthropic_error(status: int) -> Mapping[str, object]:
    return {"type": "error", "error": {"type": _ANTHROPIC_ERROR_TYPES[status], "message": f"org-x answered {status}"}}


class _Reads(httpx.SyncByteStream, httpx.AsyncByteStream):
    """A response body that arrives in `chunks`, one network read each, and then, given `raises`, raises it from the
    next read."""

    def __init__(self, chunks: tuple[bytes, ...], raises: Exception | None = None) -> None:
        self.chunks: Final = chunks
        self.raises: Final = raises

    def __iter__(self) -> Iterator[bytes]:
        yield from self.chunks
        if self.raises is not None:
            raise self.raises

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk
        if self.raises is not None:
            raise self.raises


def _content_then_error(model: str, error_event: Mapping[str, object], split: bool) -> tuple[bytes, ...]:
    """The reads of a stream that sends content and then `error_event`, which, when `split`, arrives over two reads
    that cut its data line in half."""
    error_frame: Final = _sse("error", error_event)
    half: Final = len(error_frame) // 2
    return (
        (_content_frames(model), error_frame[:half], error_frame[half:])
        if split
        else (_content_frames(model) + error_frame,)
    )


class _AnthropicOrganizations:
    """Anthropic behind each organization's key: org-y serves every model, and org-x refuses every call with
    `status`, as its HTTP answer or, for a stream when `in_stream`, as an error event before any content. Given
    `error_after_content`, org-x streams content and then that error event instead, split over two reads when
    `split_error`. Given `raises_not_found`, org-x's stream sends message_start and then its next read raises a
    NotFoundError instead. It answers under litellm's own HTTP handlers, so their status checks and error mapping run
    as against the real API."""

    def __init__(
        self,
        status: int,
        in_stream: bool,
        error_after_content: Mapping[str, object] | None = None,
        split_error: bool = False,
        raises_not_found: bool = False,
    ) -> None:
        self.status: Final = status
        self.in_stream: Final = in_stream
        self.error_after_content: Final = error_after_content
        self.split_error: Final = split_error
        self.raises_not_found: Final = raises_not_found
        self.calls: tuple[tuple[str, object], ...] = ()

    def answer(self, request: httpx.Request) -> httpx.Response:
        key: Final = request.headers.get("x-api-key")
        organization: Final = key.removeprefix("key-") if isinstance(key, str) else ""
        body: Final = json.loads(request.content) if request.content else {}
        model: Final = str(body.get("model"))
        streamed: Final = body.get("stream") is True
        self.calls = (*self.calls, (organization, model))
        if organization == "org-y" and streamed:
            return httpx.Response(
                200, headers=_SSE_HEADERS, stream=httpx.ByteStream(_served_stream(model)), request=request
            )
        if organization == "org-y":
            return httpx.Response(200, json=_served_message(model), request=request)
        if streamed and self.raises_not_found:
            missing: Final = litellm.NotFoundError(message="org-x answered 404", llm_provider="anthropic", model=model)
            raising: Final = _Reads((_message_start(model),), missing)
            return httpx.Response(200, headers=_SSE_HEADERS, stream=raising, request=request)
        if streamed and self.error_after_content is not None:
            failed: Final = _content_then_error(model, self.error_after_content, self.split_error)
            return httpx.Response(200, headers=_SSE_HEADERS, stream=_Reads(failed), request=request)
        if streamed and self.in_stream:
            refused: Final = _message_start(model) + _sse("error", _anthropic_error(self.status))
            return httpx.Response(200, headers=_SSE_HEADERS, stream=httpx.ByteStream(refused), request=request)
        return httpx.Response(self.status, json=_anthropic_error(self.status), request=request)


def _anthropic_organizations(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    in_stream: bool = False,
    error_after_content: Mapping[str, object] | None = None,
    split_error: bool = False,
    raises_not_found: bool = False,
) -> _AnthropicOrganizations:
    upstream: Final = _AnthropicOrganizations(status, in_stream, error_after_content, split_error, raises_not_found)

    async def async_send(_client: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> httpx.Response:
        return upstream.answer(request)

    def sync_send(_client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        return upstream.answer(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", async_send)
    monkeypatch.setattr(httpx.Client, "send", sync_send)
    return upstream


def _proxy_logging(call_type: str) -> object:
    """The proxy builds one Logging object per request and hands it to the router, so every attempt of the request
    runs its failure callbacks through it and only the first attempt's failure reaches them."""
    logging_obj, _ = litellm.utils.function_setup(
        call_type,
        litellm.utils.Rules(),
        datetime.now(),  # noqa: DTZ005  # matches the logger's naive clock
        model="anthropic/claude-a",
        messages=_ping(),
        litellm_call_id=str(uuid.uuid4()),
    )
    return logging_obj


_Send = Callable[[Router, str, Mapping[str, object]], Awaitable[None]]


async def _chat(router: Router, model: str, request: Mapping[str, object]) -> None:
    await router.acompletion(model=model, messages=_ping(), **request)


async def _chat_stream(router: Router, model: str, request: Mapping[str, object]) -> None:
    response: Final = await router.acompletion(model=model, messages=_ping(), stream=True, **request)
    assert isinstance(response, CustomStreamWrapper)
    async for _ in response:
        pass


async def _messages(router: Router, model: str, request: Mapping[str, object]) -> None:
    await router.aanthropic_messages(model=model, messages=_ping(), max_tokens=16, **request)


async def _messages_stream(router: Router, model: str, request: Mapping[str, object]) -> None:
    response: Final = await router.aanthropic_messages(
        model=model, messages=_ping(), max_tokens=16, stream=True, **request
    )
    assert isinstance(response, AsyncIterator)
    async for _ in response:
        pass


async def _responses(router: Router, model: str, request: Mapping[str, object]) -> None:
    await router.aresponses(model=model, input="ping", **request)


async def _responses_stream(router: Router, model: str, request: Mapping[str, object]) -> None:
    response: Final = await router.aresponses(model=model, input="ping", stream=True, **request)
    assert isinstance(response, AsyncIterator)
    async for _ in response:
        pass


async def _sync_chat(router: Router, model: str, request: Mapping[str, object]) -> None:
    router.completion(model=model, messages=_ping(), **request)


async def _sync_chat_stream(router: Router, model: str, request: Mapping[str, object]) -> None:
    response: Final = router.completion(model=model, messages=_ping(), stream=True, **request)
    assert isinstance(response, CustomStreamWrapper)
    for _ in response:
        pass


async def _sync_responses(router: Router, model: str, request: Mapping[str, object]) -> None:
    router.responses(model=model, input="ping", **request)


async def _sync_responses_stream(router: Router, model: str, request: Mapping[str, object]) -> None:
    response: Final = router.responses(model=model, input="ping", stream=True, **request)
    assert isinstance(response, Iterable)
    for _ in response:
        pass


@dataclass(frozen=True, slots=True)
class _Surface:
    send: _Send
    call_type: str
    # Router.responses, like every sync generic call, makes one attempt and retries nothing, so org-x's failure reaches
    # the caller.
    retried: bool = True


_CHAT_STREAM: Final = _Surface(_chat_stream, "acompletion")
_MESSAGES_STREAM: Final = _Surface(_messages_stream, "anthropic_messages")
_RESPONSES_STREAM: Final = _Surface(_responses_stream, "aresponses")
_SYNC_CHAT_STREAM: Final = _Surface(_sync_chat_stream, "completion")
_SYNC_RESPONSES: Final = _Surface(_sync_responses, "responses", retried=False)
_SYNC_RESPONSES_STREAM: Final = _Surface(_sync_responses_stream, "responses", retried=False)
_SURFACES: Final = (
    pytest.param(_Surface(_chat, "acompletion"), id="chat"),
    pytest.param(_CHAT_STREAM, id="chat-stream"),
    pytest.param(_Surface(_messages, "anthropic_messages"), id="native-messages"),
    pytest.param(_MESSAGES_STREAM, id="native-messages-stream"),
    pytest.param(_Surface(_responses, "aresponses"), id="responses"),
    pytest.param(_RESPONSES_STREAM, id="responses-stream"),
    pytest.param(_Surface(_sync_chat, "completion"), id="sync-chat"),
    pytest.param(_SYNC_CHAT_STREAM, id="sync-chat-stream"),
    pytest.param(_SYNC_RESPONSES, id="sync-responses"),
    pytest.param(_SYNC_RESPONSES_STREAM, id="sync-responses-stream"),
)
_ORG_X_THEN_ORG_Y: Final = (("org-x", "claude-a"), ("org-y", "claude-a"))


@pytest.mark.asyncio
@pytest.mark.parametrize("status", (429, 500, 503))
@pytest.mark.parametrize("surface", _SURFACES)
@pytest.mark.parametrize("shared_logging", (True, False), ids=("proxy-logging", "fresh-logging"))
async def test_a_wildcard_failure_moves_only_its_model_to_the_other_organization(
    status: int, surface: _Surface, shared_logging: bool, monkeypatch: pytest.MonkeyPatch
):
    """With the gateway's first-failure policy, org-x's 429, 500 or 503 for claude-a sends the retry of that request to
    org-y, and every later pick for claude-a too, at once, while claude-b keeps org-x and nothing cools org-x whole.
    The failure cools org-x for claude-a once."""
    upstream: Final = _anthropic_organizations(monkeypatch, status)
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    router: Final = Router(model_list=_organization_copies(), num_retries=1, cooldown_time=_LONG_COOLDOWN)
    request: Final = {"litellm_logging_obj": _proxy_logging(surface.call_type)} if shared_logging else {}

    with contextlib.nullcontext() if surface.retried else pytest.raises(_ORG_X_FAILURES):
        await surface.send(router, "anthropic/claude-a", request)

    assert upstream.calls == _ORG_X_THEN_ORG_Y[: 2 if surface.retried else 1]
    assert await _offers_for_claude_b_then_claude_a(router) == _ONLY_CLAUDE_A_LEFT_ORG_X
    assert await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None) == []
    assert await _cooldown_events_so_far(cooling) == (("org-x", False),)


_STREAM_FAILURES: Final = (
    pytest.param(_CHAT_STREAM, 429, id="chat-stream-429"),
    pytest.param(_CHAT_STREAM, 500, id="chat-stream-500"),
    pytest.param(_MESSAGES_STREAM, 429, id="native-messages-stream-429"),
    pytest.param(_MESSAGES_STREAM, 500, id="native-messages-stream-500"),
    pytest.param(_RESPONSES_STREAM, 429, id="responses-stream-429"),
    pytest.param(_RESPONSES_STREAM, 500, id="responses-stream-500"),
    # A sync generic stream is the provider's own object, so an error event inside it reaches the caller and cools
    # nothing: test_a_failure_while_a_sync_generic_stream_is_read_cools_nothing.
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("surface", "status"), _STREAM_FAILURES)
@pytest.mark.parametrize("shared_logging", (True, False), ids=("proxy-logging", "fresh-logging"))
async def test_a_wildcard_streams_error_event_before_content_cools_the_streamed_model_alone(
    surface: _Surface, status: int, shared_logging: bool, monkeypatch: pytest.MonkeyPatch
):
    """An error event the stream meets after its provider call returned, before any content. No retry of the request
    follows, so the next picks show what cooled."""
    _anthropic_organizations(monkeypatch, status, in_stream=True)
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    router: Final = Router(model_list=_organization_copies(), num_retries=0, cooldown_time=_LONG_COOLDOWN)
    request: Final = {"litellm_logging_obj": _proxy_logging(surface.call_type)} if shared_logging else {}

    with contextlib.suppress(*_ORG_X_FAILURES, MidStreamFallbackError):
        await surface.send(router, "anthropic/claude-a", request)

    assert await _offers_for_claude_b_then_claude_a(router) == _ONLY_CLAUDE_A_LEFT_ORG_X
    assert await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None) == []
    assert await _cooldown_events_so_far(cooling) == (("org-x", False),)


class _YieldingFailureHook(CustomLogger):
    """A deployment failure hook that awaits `pause` seconds, as a hook that writes to a database does, or nothing for
    no pause, and records every failure the router reports to it."""

    def __init__(self, pause: float | None = 0.05) -> None:
        super().__init__()
        self.pause: Final = pause
        self.failures: tuple[str, ...] = ()
        self.entered: Final = asyncio.Event()

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: Mapping[str, object],
        exception: Exception,
        call_type: object,
        fallback_depth: int | None = None,
    ) -> None:
        self.failures = (*self.failures, type(exception).__name__)
        self.entered.set()
        if self.pause is not None:
            await asyncio.sleep(self.pause)


_WILDCARD_AND_NAMED: Final = (
    pytest.param("anthropic/*", None, "anthropic/claude-a", id="wildcard"),
    pytest.param("anthropic/claude-a", "claude-a", "claude-a", id="named"),
)
_WILDCARD_AND_NAMED_WITH_THEIR_OTHER_MODELS: Final = (
    pytest.param("anthropic/*", None, "anthropic/claude-a", ("anthropic/claude-b",), id="wildcard"),
    pytest.param("anthropic/claude-a", "claude-a", "claude-a", (), id="named"),
)
_STREAM_FAILURES_THE_ROUTER_REPORTS: Final = (
    pytest.param(_CHAT_STREAM, True, id="chat-stream-event-before-content"),
    pytest.param(_CHAT_STREAM, False, id="chat-stream-event-after-content"),
    pytest.param(_MESSAGES_STREAM, True, id="native-messages-stream-event-before-content"),
    pytest.param(_RESPONSES_STREAM, True, id="responses-stream-event-before-content"),
    pytest.param(_RESPONSES_STREAM, False, id="responses-stream-event-after-content"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("surface", "before_content"), _STREAM_FAILURES_THE_ROUTER_REPORTS)
@pytest.mark.parametrize(
    ("template", "model_name", "model", "other_models"), _WILDCARD_AND_NAMED_WITH_THEIR_OTHER_MODELS
)
@pytest.mark.parametrize("shared_logging", (True, False), ids=("proxy-logging", "fresh-logging"))
async def test_a_stream_failure_the_router_reports_cools_a_wildcard_copy_for_its_model_and_a_named_copy_whole(
    surface: _Surface,
    before_content: bool,
    template: str,
    model_name: str | None,
    model: str,
    other_models: tuple[str, ...],
    shared_logging: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """org-x's stream meets a 429 error event, before any content or after it, where the router reports the stream's
    failure itself, as on the base: to the deployment failure hook once, counted once. A wildcard copy cools for
    claude-a alone, so the next pick for claude-a leaves org-x while every other model it serves keeps org-x, and a
    named copy cools whole, so the next pick for its model leaves org-x."""
    _anthropic_organizations(
        monkeypatch,
        429,
        in_stream=before_content,
        error_after_content=None if before_content else _anthropic_error(429),
    )
    hook: Final = _YieldingFailureHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    router: Final = Router(
        model_list=_organization_copies(template, model_name=model_name), num_retries=0, cooldown_time=_LONG_COOLDOWN
    )
    request: Final = {"litellm_logging_obj": _proxy_logging(surface.call_type)} if shared_logging else {}

    with ThreadPoolExecutor(max_workers=1) as logging_threads:
        monkeypatch.setattr(litellm_logging, "executor", logging_threads)
        with contextlib.suppress(*_ORG_X_FAILURES, MidStreamFallbackError):
            await surface.send(router, model, request)
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(logging_threads.submit(lambda: None).result)

    assert len(hook.failures) == 1
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="org-x") == 1
    assert await _cooldown_events_so_far(cooling) == (("org-x", model_name is not None),)
    assert (await router.async_get_available_deployment(model=model, request_kwargs={}))["model_info"]["id"] == "org-y"
    assert [
        (await router.async_get_available_deployment(model=other, request_kwargs={}))["model_info"]["id"]
        for other in other_models
    ] == ["org-x"] * len(other_models)


async def _join_threads_started_since(before: frozenset[threading.Thread]) -> None:
    """Waits for every thread started since `before` that no pool owns: a sync stream hands its failure to the
    logging on a thread of its own (CustomStreamWrapper.__next__), which nothing else waits for."""
    for thread in frozenset(threading.enumerate()) - before:
        if not thread.name.startswith(("ThreadPoolExecutor", "asyncio")):
            await asyncio.to_thread(thread.join, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("before_content", (True, False), ids=("event-before-content", "event-after-content"))
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
async def test_known_limit_a_sync_chat_stream_failing_in_the_stream_reaches_only_the_logging(
    before_content: bool, template: str, model_name: str | None, model: str, monkeypatch: pytest.MonkeyPatch
):
    """org-x's sync chat stream meets a 429 error event, before any content or after it. As on the base, the stream's
    logging thread counts it once, runs no deployment failure hook and cools no copy, so the next pick stays on
    org-x."""
    _anthropic_organizations(
        monkeypatch,
        429,
        in_stream=before_content,
        error_after_content=None if before_content else _anthropic_error(429),
    )
    hook: Final = _YieldingFailureHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    router: Final = Router(
        model_list=_organization_copies(template, model_name=model_name), num_retries=0, cooldown_time=_LONG_COOLDOWN
    )

    with ThreadPoolExecutor(max_workers=1) as logging_threads:
        monkeypatch.setattr(litellm_logging, "executor", logging_threads)
        before: Final = frozenset(threading.enumerate())
        with contextlib.suppress(*_ORG_X_FAILURES, MidStreamFallbackError):
            await _sync_chat_stream(router, model, {})
        await _join_threads_started_since(before)
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(logging_threads.submit(lambda: None).result)

    assert hook.failures == ()
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="org-x") == 1
    assert (await router.async_get_available_deployment(model=model, request_kwargs={}))["model_info"]["id"] == "org-x"


@pytest.mark.asyncio
@pytest.mark.parametrize("split", (False, True), ids=("whole", "split-over-two-reads"))
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
async def test_known_limit_a_native_messages_error_frame_after_content_counts_and_cools_nothing(
    template: str, model_name: str | None, model: str, split: bool, monkeypatch: pytest.MonkeyPatch
):
    """org-x streams content and then a 429 error frame, which reaches the caller as org-x sent it, whole or cut over
    two reads. Neither the router nor the logging counts an error frame after content, as on the base, so the request
    counts no failure and cools nothing, and the next pick stays on org-x."""
    upstream: Final = _anthropic_organizations(
        monkeypatch, 429, error_after_content=_anthropic_error(429), split_error=split
    )
    hook: Final = _YieldingFailureHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    router: Final = Router(
        model_list=_organization_copies(template, model_name=model_name), num_retries=1, cooldown_time=_LONG_COOLDOWN
    )

    with ThreadPoolExecutor(max_workers=1) as logging_threads:
        monkeypatch.setattr(litellm_logging, "executor", logging_threads)
        response: Final = await router.aanthropic_messages(
            model=model,
            messages=_ping(),
            max_tokens=16,
            stream=True,
            litellm_logging_obj=_proxy_logging("anthropic_messages"),
        )
        assert isinstance(response, AsyncIterator)
        received: Final = [chunk async for chunk in response]
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(logging_threads.submit(lambda: None).result)

    assert upstream.calls == (("org-x", "claude-a"),)
    assert b"".join(received) == _content_frames("claude-a") + _sse("error", _anthropic_error(429))
    assert hook.failures == ()
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="org-x") == 0
    assert await _cooldown_events_so_far(cooling) == ()
    assert (await router.async_get_available_deployment(model=model, request_kwargs={}))["model_info"]["id"] == "org-x"


def _chat_chunks_then_connection_lost(content: bool) -> AsyncIterator[ModelResponseStream]:
    """A chat provider stream that loses the connection, after one content chunk when `content`."""

    async def reads() -> AsyncIterator[ModelResponseStream]:
        if content:
            yield ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(content="pong"))])
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")

    return reads()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template", "model_name", "group"),
    (
        pytest.param("anthropic/*", None, "anthropic/claude-a", id="wildcard"),
        pytest.param("anthropic/claude-a", "claude-a", "claude-a", id="named"),
    ),
)
@pytest.mark.parametrize(
    ("content", "hooked_failures"),
    (
        pytest.param(False, ("RemoteProtocolError",), id="before-content"),
        pytest.param(True, (), id="after-content"),
    ),
)
async def test_a_messages_adapter_stream_reports_its_lost_connection_never_the_error_frame_it_translates_it_to(
    template: str,
    model_name: str | None,
    group: str,
    content: bool,
    hooked_failures: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
):
    """org-x serves /v1/messages through the chat adapter, and its connection is lost. The adapter turns the lost
    connection into an api_error frame for the client, but that frame is the gateway's translation, not a 500 org-x
    sent: the failure counted once is the lost connection, which cools nothing, so the next pick for the group stays on
    org-x. Before content the adapter hands the lost connection to the attempt, which reports it to the deployment
    failure hook; after content the adapter's own failure dispatch counts it, and that dispatch runs no such hook."""
    hook: Final = _YieldingFailureHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    router: Final = Router(
        model_list=_organization_copies(template, model_name=model_name), num_retries=0, cooldown_time=_LONG_COOLDOWN
    )
    logger: Final = _proxy_logging("anthropic_messages")
    routed: Final = MappingProxyType({"id": "org-x"})
    logger.model_call_details["litellm_params"] = {
        "model_info": dict(routed),
        "metadata": {"model_group": group, "model_info": dict(routed)},
        "aanthropic_messages": True,
    }
    adapter: Final = AnthropicStreamWrapper(
        completion_stream=_chat_chunks_then_connection_lost(content), model="claude-a", litellm_logging_obj=logger
    )

    with ThreadPoolExecutor(max_workers=1) as logging_threads:
        monkeypatch.setattr(litellm_logging, "executor", logging_threads)
        stream: Final = await router._aanthropic_messages_streaming_iterator(  # pyright: ignore[reportPrivateUsage]  # the adapter is wired here
            response=adapter.async_anthropic_sse_wrapper(),
            initial_kwargs={
                "model": group,
                "stream": True,
                "litellm_logging_obj": logger,
                "litellm_metadata": {"model_info": dict(routed)},
            },
            attempt=Attempt(deployment_id="org-x", served_model="anthropic/claude-a"),
        )
        received: Final = [chunk async for chunk in stream]
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(logging_threads.submit(lambda: None).result)

    assert b'"api_error"' in b"".join(received)
    assert hook.failures == hooked_failures
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="org-x") == 1
    assert await _cooldown_events_so_far(cooling) == ()
    assert (await router.async_get_available_deployment(model=group, request_kwargs={}))["model_info"]["id"] == "org-x"


def _pumps(reads: AsyncIterator[bytes]) -> Callable[..., Awaitable[AnthropicMessagesStreamingResponse]]:
    """Stands in for litellm.anthropic_messages on the Bedrock invoke /v1/messages path: the routed deployment's
    provider stream `reads`, read through the detached pump that path reads a provider stream with, logged on the
    request's Logging object for the deployment the router routed it to."""

    async def anthropic_messages(**request: object) -> AnthropicMessagesStreamingResponse:
        logger: Final = request["litellm_logging_obj"]
        assert isinstance(logger, litellm_logging.Logging)
        logger.model_call_details["litellm_params"] = {
            "model_info": request["model_info"],
            "metadata": request["litellm_metadata"],
            "aanthropic_messages": True,
        }
        pump: Final = BaseAnthropicMessagesStreamingIterator(logger, {"model": "claude-a", "stream": True})
        return AnthropicMessagesStreamingResponse(
            completion_stream=pump.async_sse_wrapper(reads),
            hidden_params={"additional_headers": {}},
            litellm_logging_obj=logger,
        )

    return anthropic_messages


async def _pumped_stream(router: Router, model: str, reads: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """The stream the router hands the caller of a /v1/messages request for `model` that the pump serves."""
    stream: Final = await router._aanthropic_messages_with_streaming_fallbacks(  # pyright: ignore[reportPrivateUsage]  # the pump is wired here
        original_function=_pumps(reads),
        model=model,
        stream=True,
        messages=_ping(),
        max_tokens=16,
        litellm_logging_obj=_proxy_logging("anthropic_messages"),
    )
    assert isinstance(stream, AsyncIterator)
    return stream


async def _content_then_429_frame() -> AsyncIterator[bytes]:
    yield _content_frames("claude-a")
    yield _sse("error", _anthropic_error(429))


@pytest.mark.asyncio
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
async def test_known_limit_a_pumped_error_frame_after_content_counts_and_cools_nothing(
    template: str, model_name: str | None, model: str, monkeypatch: pytest.MonkeyPatch
):
    """org-x streams content and then a 429 error frame through the pump the Bedrock invoke /v1/messages path reads a
    provider stream with. The frame reaches the caller, and neither the router nor the logging counts an error frame
    after content, as on the base: no failure counted or reported, nothing cools, and the next pick stays on org-x."""
    hook: Final = _YieldingFailureHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    router: Final = Router(
        model_list=_organization_copies(template, model_name=model_name), num_retries=0, cooldown_time=_LONG_COOLDOWN
    )

    with ThreadPoolExecutor(max_workers=1) as logging_threads:
        monkeypatch.setattr(litellm_logging, "executor", logging_threads)
        stream: Final = await _pumped_stream(router, model, _content_then_429_frame())
        received: Final = [chunk async for chunk in stream]
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(logging_threads.submit(lambda: None).result)

    assert _sse("error", _anthropic_error(429)) in b"".join(received)
    assert hook.failures == ()
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="org-x") == 0
    assert await _cooldown_events_so_far(cooling) == ()
    assert (await router.async_get_available_deployment(model=model, request_kwargs={}))["model_info"]["id"] == "org-x"


async def _message_start_then_end() -> AsyncIterator[bytes]:
    yield _message_start("claude-a")


async def _message_start_then_500_frame() -> AsyncIterator[bytes]:
    yield _message_start("claude-a")
    yield _sse("error", _anthropic_error(500))


async def _message_start_then_429_frame() -> AsyncIterator[bytes]:
    yield _message_start("claude-a")
    yield _sse("error", _anthropic_error(429))


_PumpedOutcome = tuple[bytes, tuple[str, ...], int, tuple[tuple[str, bool], ...], str]


async def _pumped_stream_outcome(
    monkeypatch: pytest.MonkeyPatch,
    template: str,
    model_name: str | None,
    model: str,
    reads: Callable[[asyncio.Event], AsyncIterator[bytes]],
    hook_pause: float | None = 0.05,
) -> _PumpedOutcome:
    """A fresh router hands the caller of a /v1/messages request for `model` the stream the pump reads from
    `reads(entered)`, where `entered` is set as the deployment failure hook, which pauses `hook_pause`, is entered, and
    the caller reads it to its end. Returns what the caller received, the failures the hook saw, the failures counted
    for org-x, the cooldown events and the next pick for `model`."""
    hook: Final = _YieldingFailureHook(hook_pause)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    router: Final = Router(
        model_list=_organization_copies(template, model_name=model_name), num_retries=0, cooldown_time=_LONG_COOLDOWN
    )
    received: list[bytes] = []

    with ThreadPoolExecutor(max_workers=1) as logging_threads:
        monkeypatch.setattr(litellm_logging, "executor", logging_threads)
        stream: Final = await _pumped_stream(router, model, reads(hook.entered))
        with contextlib.suppress(*_ORG_X_FAILURES, httpx.RemoteProtocolError, MidStreamFallbackError):
            async for chunk in stream:
                received.append(chunk)
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(logging_threads.submit(lambda: None).result)

    return (
        b"".join(received),
        hook.failures,
        get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="org-x"),
        await _cooldown_events_so_far(cooling),
        (await router.async_get_available_deployment(model=model, request_kwargs={}))["model_info"]["id"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
async def test_known_limit_a_pumped_stream_ending_before_content_counts_its_synthesised_api_error_as_a_provider_500(
    template: str, model_name: str | None, model: str, monkeypatch: pytest.MonkeyPatch
):
    """org-x's stream sends message_start and ends without content or a terminal event, so the pump hands the caller
    the api_error frame it writes for an incomplete stream. The router reads that frame before content as a 500 org-x
    sent, as on the base: the deployment failure hook sees it, it counts once, and it cools org-x and moves the next
    pick exactly as org-x's own 500 frame before content does."""
    synthesised: Final = await _pumped_stream_outcome(
        monkeypatch, template, model_name, model, lambda _: _message_start_then_end()
    )
    provider_500: Final = await _pumped_stream_outcome(
        monkeypatch, template, model_name, model, lambda _: _message_start_then_500_frame()
    )

    assert b'"api_error"' in synthesised[0]
    assert synthesised[1:3] == (("InternalServerError",), 1)
    assert synthesised[1:] == provider_500[1:]


def _content_then_connection_lost(failed: asyncio.Event) -> AsyncIterator[bytes]:
    """A provider stream that sends content and then loses the connection, setting `failed` as it does."""

    async def reads() -> AsyncIterator[bytes]:
        yield _content_frames("claude-a")
        failed.set()
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")

    return reads()


@pytest.mark.asyncio
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
async def test_known_limit_a_pumped_stream_held_after_content_reports_its_lost_connection_only_to_the_logging(
    template: str, model_name: str | None, model: str, monkeypatch: pytest.MonkeyPatch
):
    """org-x streams content through the pump and then loses the connection while the caller holds the stream after
    the content, neither reading it again nor closing it. As on the base, the pump hands the lost connection to the
    logging dispatch alone: it counts once while the stream is held, no deployment failure hook runs, and closing the
    stream adds nothing."""
    hook: Final = _YieldingFailureHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    router: Final = Router(
        model_list=_organization_copies(template, model_name=model_name), num_retries=0, cooldown_time=_LONG_COOLDOWN
    )
    failed: Final = asyncio.Event()

    with ThreadPoolExecutor(max_workers=1) as logging_threads:
        monkeypatch.setattr(litellm_logging, "executor", logging_threads)
        stream: Final = await _pumped_stream(router, model, _content_then_connection_lost(failed))
        try:
            await anext(stream)
            await failed.wait()
            await asyncio.sleep(0.2)
            await GLOBAL_LOGGING_WORKER.flush()
            await asyncio.to_thread(logging_threads.submit(lambda: None).result)
            while_held: Final = (
                hook.failures,
                get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="org-x"),
            )
        finally:
            await stream.aclose()
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(logging_threads.submit(lambda: None).result)

    closed: Final = (
        hook.failures,
        get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="org-x"),
        await _cooldown_events_so_far(cooling),
    )
    assert (while_held, closed) == (((), 1), ((), 1, ()))


async def _429_frame_then_connection_lost() -> AsyncIterator[bytes]:
    yield _message_start("claude-a")
    yield _sse("error", _anthropic_error(429))
    raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")


@pytest.mark.asyncio
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
async def test_known_limit_a_pumped_429_frame_the_connection_loses_at_once_is_reported_as_the_lost_connection(
    template: str, model_name: str | None, model: str, monkeypatch: pytest.MonkeyPatch
):
    """org-x's stream sends a 429 error frame before content and loses the connection at once, while the frame still
    waits in the pump's queue for the router to read it, and the deployment failure hook awaits nothing. As on the
    base, the pump reports the lost connection before the router reads the 429, so the hook sees the lost connection
    alone, the failure counts once as that and never as the 429, nothing cools and the next pick stays on org-x."""
    outcome: Final = await _pumped_stream_outcome(
        monkeypatch, template, model_name, model, lambda _: _429_frame_then_connection_lost(), hook_pause=None
    )

    assert outcome[1:] == (("RemoteProtocolError",), 1, (), "org-x")


def _429_frame_then_raised_429(entered: asyncio.Event) -> AsyncIterator[bytes]:
    """A provider stream that sends a 429 error frame before content, and raises a 429 of its own once the deployment
    failure hook is entered."""

    async def reads() -> AsyncIterator[bytes]:
        yield _message_start("claude-a")
        yield _sse("error", _anthropic_error(429))
        await asyncio.wait_for(entered.wait(), 5)
        raise litellm.RateLimitError(message="org-x answered 429", llm_provider="anthropic", model="claude-a")

    return reads()


@pytest.mark.asyncio
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
async def test_known_limit_a_pumped_429_raised_while_the_hook_takes_the_429_frame_is_reported_and_counted_again(
    template: str, model_name: str | None, model: str, monkeypatch: pytest.MonkeyPatch
):
    """org-x's stream sends a 429 error frame before content, and the router reports it to a deployment failure hook
    that yields. The stream's failure context is marked reported only once that report returns, so the 429 org-x
    raises while the hook runs is reported again, as on the base: each of the two reports runs exactly as the report
    of the 429 frame alone does, so the hook calls, the count and the cooldown events are twice that report's and the
    next pick is the same."""
    single: Final = await _pumped_stream_outcome(
        monkeypatch, template, model_name, model, lambda _: _message_start_then_429_frame()
    )
    double: Final = await _pumped_stream_outcome(monkeypatch, template, model_name, model, _429_frame_then_raised_429)

    assert single[1:3] == (("RateLimitError",), 1)
    assert double[1:] == (single[1] * 2, single[2] * 2, single[3] * 2, single[4])


_RESPONSE: Final = MappingProxyType(
    {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "gpt-4o",
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
)
_RESPONSES_CONTENT_THEN_RATE_LIMIT: Final = (
    {"type": "response.created", "sequence_number": 0, "response": {**_RESPONSE, "status": "in_progress"}},
    {
        "type": "response.output_item.added",
        "sequence_number": 1,
        "output_index": 0,
        "item": {"id": "msg_1", "type": "message", "role": "assistant", "status": "in_progress", "content": []},
    },
    {
        "type": "response.content_part.added",
        "sequence_number": 2,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "part": {"type": "output_text", "text": "", "annotations": []},
    },
    {
        "type": "response.output_text.delta",
        "sequence_number": 3,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "delta": "pong",
    },
    {
        "type": "response.failed",
        "sequence_number": 4,
        "response": {
            **_RESPONSE,
            "status": "failed",
            "error": {"code": "rate_limit_exceeded", "message": "org-x answered 429"},
        },
    },
)


class _OpenAIOrganizations:
    """OpenAI's Responses API behind each organization's key, under litellm's own HTTP handlers: every stream sends
    content and then fails the response with a rate limit."""

    def __init__(self) -> None:
        self.calls: tuple[str, ...] = ()

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.calls = (*self.calls, request.headers.get("authorization", "").removeprefix("Bearer key-"))
        body: Final = b"".join(_sse(str(event["type"]), event) for event in _RESPONSES_CONTENT_THEN_RATE_LIMIT)
        return httpx.Response(200, headers=_SSE_HEADERS, stream=httpx.ByteStream(body), request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template", "model_name", "model"),
    (
        pytest.param("openai/*", None, "openai/gpt-4o", id="wildcard"),
        pytest.param("openai/gpt-4o", "gpt-4o", "gpt-4o", id="named"),
    ),
)
async def test_known_limit_a_responses_backed_messages_stream_failing_after_content_reaches_only_the_logging(
    template: str, model_name: str | None, model: str, monkeypatch: pytest.MonkeyPatch
):
    """A /v1/messages stream that an OpenAI copy serves through the Responses API fails with a rate limit after
    content. The Responses stream hands its failure to the logging dispatch, and the caller gets the adapter's error
    frame, which the router does not count after content, as on the base. So no deployment failure hook runs and the
    failure counts once; the logging dispatch cools a named copy whole and cannot tell which model a wildcard copy
    failed for, so the wildcard copy cools nothing."""
    upstream: Final = _OpenAIOrganizations()

    async def async_send(_client: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> httpx.Response:
        return upstream.answer(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", async_send)
    hook: Final = _YieldingFailureHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    router: Final = Router(
        model_list=_organization_copies(template, model_name=model_name), num_retries=0, cooldown_time=_LONG_COOLDOWN
    )

    with ThreadPoolExecutor(max_workers=1) as logging_threads:
        monkeypatch.setattr(litellm_logging, "executor", logging_threads)
        monkeypatch.setattr(responses_streaming_iterator, "executor", logging_threads)
        response: Final = await router.aanthropic_messages(
            model=model,
            messages=_ping(),
            max_tokens=16,
            stream=True,
            litellm_logging_obj=_proxy_logging("anthropic_messages"),
        )
        assert isinstance(response, AsyncIterator)
        received: Final = [chunk async for chunk in response]
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(logging_threads.submit(lambda: None).result)

    assert upstream.calls == ("org-x",)
    assert b'"rate_limit_error"' in b"".join(received)
    assert hook.failures == ()
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="org-x") == 1
    assert (await router.async_get_available_deployment(model=model, request_kwargs={}))["model_info"]["id"] == (
        "org-y" if model_name is not None else "org-x"
    )


_NOT_FOUND_SURFACES: Final = (
    pytest.param(_messages, id="native-messages"),
    pytest.param(_responses, id="responses"),
    pytest.param(_chat, id="chat"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("send", _NOT_FOUND_SURFACES)
async def test_a_model_calls_404_cools_a_wildcard_copy_as_it_cools_a_named_one(
    send: _Send, monkeypatch: pytest.MonkeyPatch
):
    """A 404 a model call gets back says the copy does not serve that model, whatever its deployment is called, so
    under the router's default policy a wildcard copy cools for that model exactly where a named copy cools whole."""
    _anthropic_organizations(monkeypatch, 404)
    wildcard: Final = Router(model_list=_organization_copies(policy=None), num_retries=0, cooldown_time=_LONG_COOLDOWN)
    named: Final = Router(
        model_list=_organization_copies("anthropic/claude-a", model_name="claude-a", policy=None),
        num_retries=0,
        cooldown_time=_LONG_COOLDOWN,
    )

    for router, model in ((wildcard, "anthropic/claude-a"), (named, "claude-a")):
        with contextlib.suppress(litellm.NotFoundError, litellm.BadRequestError, MidStreamFallbackError):
            await send(router, model, {})
    await GLOBAL_LOGGING_WORKER.flush()

    picks: Final = {
        "wildcard": (await wildcard.async_get_available_deployment(model="anthropic/claude-a", request_kwargs={}))[
            "model_info"
        ]["id"],
        "named": (await named.async_get_available_deployment(model="claude-a", request_kwargs={}))["model_info"]["id"],
    }
    assert picks == {"wildcard": "org-y", "named": "org-y"}


def _openai_refusals(monkeypatch: pytest.MonkeyPatch, status: int) -> object:
    """OpenAI behind each organization's key, under litellm's own HTTP handlers, answering every call with `status`."""
    return _openai_without_the_resource(monkeypatch, status)


_RESPONSES_REFUSALS: Final = (
    pytest.param(_anthropic_organizations, "anthropic", "claude-a", 404, litellm.NotFoundError, 2, id="anthropic-404"),
    pytest.param(_anthropic_organizations, "anthropic", "claude-a", 429, litellm.RateLimitError, 2, id="anthropic-429"),
    pytest.param(_openai_refusals, "openai", "gpt-4o", 404, litellm.BadRequestError, 1, id="openai-404"),
    pytest.param(_openai_refusals, "openai", "gpt-4o", 429, litellm.RateLimitError, 1, id="openai-429"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("refuse", "provider", "served", "status", "raised", "hook_calls"), _RESPONSES_REFUSALS)
@pytest.mark.parametrize("named", (False, True), ids=("wildcard", "named"))
async def test_known_limit_a_responses_call_through_the_anthropic_bridge_runs_the_deployment_failure_hook_twice(
    refuse: Callable[[pytest.MonkeyPatch, int], object],
    provider: str,
    served: str,
    status: int,
    raised: type[Exception],
    hook_calls: int,
    named: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """org-x answers a Responses call that streams nothing with `status`. As on the base, an Anthropic copy, which
    serves the call through the completion bridge, runs the deployment failure hook twice for that one failure, and an
    OpenAI copy, which serves the Responses API itself, runs it once. The failure counts once either way."""
    refuse(monkeypatch, status)
    hook: Final = _YieldingFailureHook(None)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    router: Final = Router(
        model_list=_organization_copies(
            f"{provider}/{served}" if named else f"{provider}/*", model_name=served if named else None, policy=None
        ),
        num_retries=0,
        cooldown_time=_LONG_COOLDOWN,
    )

    with ThreadPoolExecutor(max_workers=1) as logging_threads:
        monkeypatch.setattr(litellm_logging, "executor", logging_threads)
        with pytest.raises(raised):
            await _responses(router, served if named else f"{provider}/{served}", {})
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.to_thread(logging_threads.submit(lambda: None).result)

    assert hook.failures == (raised.__name__,) * hook_calls
    assert get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id="org-x") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
@pytest.mark.parametrize("shared_logging", (True, False), ids=("proxy-logging", "fresh-logging"))
async def test_a_not_found_event_in_a_native_messages_stream_is_neither_reported_nor_counted_as_on_the_base(
    template: str, model_name: str | None, model: str, shared_logging: bool, monkeypatch: pytest.MonkeyPatch
):
    """org-x's /v1/messages stream for claude-a meets a not_found_error event before any content, under the router's
    default policy. The router reports no 404 a generic call's stream meets, as on the base, so no deployment failure
    hook runs, nothing counts or cools, and the next pick stays on org-x."""
    _anthropic_organizations(monkeypatch, 404, in_stream=True)
    request: Final = {"litellm_logging_obj": _proxy_logging("anthropic_messages")} if shared_logging else {}

    outcome: Final = await _stream_failure_outcome(
        monkeypatch, template, model_name, model, request, policy=None, send=_messages_stream, starts_a_dispatch=False
    )

    assert outcome == (0, (0, 0, 0), (), "org-x")


@pytest.mark.asyncio
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
@pytest.mark.parametrize("shared_logging", (True, False), ids=("proxy-logging", "fresh-logging"))
async def test_known_limit_a_not_found_error_raised_in_a_native_messages_stream_reaches_only_the_logging(
    template: str, model_name: str | None, model: str, shared_logging: bool, monkeypatch: pytest.MonkeyPatch
):
    """org-x's /v1/messages stream for claude-a sends message_start, and then its next read raises a NotFoundError,
    before any content, under the router's default policy. The router's report rejects a 404 a generic call's stream
    meets, as on the base, so no deployment failure hook runs, and the failure reaches the logging dispatch, which
    counts it once, cools a named copy whole and cannot tell which model a wildcard copy failed for. So the next pick
    leaves org-x for a named copy alone."""
    _anthropic_organizations(monkeypatch, 404, raises_not_found=True)
    request: Final = {"litellm_logging_obj": _proxy_logging("anthropic_messages")} if shared_logging else {}

    outcome: Final = await _stream_failure_outcome(
        monkeypatch, template, model_name, model, request, policy=None, send=_messages_stream
    )

    assert (outcome[0], outcome[1], outcome[3]) == (0, (1, 0, 0), "org-y" if model_name is not None else "org-x")


class _ProviderStream:
    """A provider's own sync stream object, with a cursor of its own: each read advances it, as a real Responses
    stream advances `_idx`."""

    def __init__(self) -> None:
        self.events: Final = ("response.created", "response.in_progress", "response.output_item.added")
        self.read = 0

    def __iter__(self) -> "_ProviderStream":
        return self

    def __next__(self) -> str:
        if self.read >= len(self.events):
            raise StopIteration
        event: Final = self.events[self.read]
        self.read += 1
        return event

    def __aiter__(self) -> "_ProviderStream":
        return self

    async def __anext__(self) -> str:
        try:
            return next(self)
        except StopIteration:
            raise StopAsyncIteration from None


_PROVIDER_STREAMS: Final[list[_ProviderStream]] = []  # mutable-ok: the provider stream each routed call opened


def _opens_a_provider_stream(**request: object) -> _ProviderStream:
    opened: Final = _ProviderStream()
    _PROVIDER_STREAMS.append(opened)
    return opened


@pytest.mark.asyncio
async def test_a_wildcard_sync_generic_stream_is_the_providers_own_stream():
    """The router returns a sync generic call's stream as the provider returned it, so its identity, its type and
    every attribute are the provider's, and reading it advances the provider's own cursor once per item."""
    _PROVIDER_STREAMS.clear()
    router: Final = Router(model_list=_organization_copies(), num_retries=0, cooldown_time=_LONG_COOLDOWN)
    open_through_router: Final = router.factory_function(_opens_a_provider_stream, call_type="responses")

    routed: Final = open_through_router(model="anthropic/claude-a", input="ping", stream=True)

    assert routed is _PROVIDER_STREAMS[0]
    assert [await anext(routed), await anext(routed), await anext(routed)] == list(_PROVIDER_STREAMS[0].events)


def _org_x_fails_after_one_chunk(**request: object) -> Generator[bytes, None, None]:
    """A provider call whose stream is a generator: one chunk, then org-x's 429."""
    yield b"pong"
    if request["api_key"] == "key-org-x":
        raise litellm.RateLimitError(message="rate limited", llm_provider="anthropic", model=str(request["model"]))


@pytest.mark.asyncio
async def test_a_failure_while_a_sync_generic_stream_is_read_cools_nothing(monkeypatch: pytest.MonkeyPatch):
    """Known limit: the router hands a sync generic stream to the caller untouched, so a failure raised while the
    caller reads it reaches the caller and cools no copy. The proxy serves these calls through their async form, so
    no served request takes this path. A failure the sync call itself raises still cools (the matrix rows)."""
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    router: Final = Router(model_list=_organization_copies(), num_retries=0, cooldown_time=_LONG_COOLDOWN)
    stream_through_router: Final = router.factory_function(
        _org_x_fails_after_one_chunk, call_type="generate_content_stream"
    )

    routed: Final = stream_through_router(model="anthropic/claude-a")

    assert isinstance(routed, GeneratorType)
    assert next(routed) == b"pong"
    with pytest.raises(litellm.RateLimitError):
        next(routed)
    assert await _offers_for_claude_b_then_claude_a(router) == _NOTHING_LEFT_ORG_X
    assert await _cooldown_events_so_far(cooling) == ()


class _RepointsTheDeploymentItChecks(CustomLogger):
    """Points the deployment its pre-call check is handed at claude-b, after the router built the request for claude-a
    from it, as a check that edits the deployment it gets can."""

    async def async_pre_call_check(self, deployment: dict, parent_otel_span: object) -> None:
        self.pre_call_check(deployment)

    def pre_call_check(self, deployment: dict) -> None:
        deployment["litellm_params"]["model"] = "anthropic/claude-b"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("surface", "in_stream"),
    (
        pytest.param(_Surface(_chat, "acompletion"), False, id="chat"),
        pytest.param(_CHAT_STREAM, True, id="chat-stream-event"),
        pytest.param(_Surface(_messages, "anthropic_messages"), False, id="native-messages"),
        pytest.param(_MESSAGES_STREAM, True, id="native-messages-stream-event"),
        pytest.param(_Surface(_responses, "aresponses"), False, id="responses"),
        pytest.param(_RESPONSES_STREAM, True, id="responses-stream-event"),
        pytest.param(_Surface(_sync_chat, "completion"), False, id="sync-chat"),
        pytest.param(_SYNC_RESPONSES, False, id="sync-responses"),
    ),
)
async def test_a_pre_call_check_that_edits_the_deployment_never_moves_the_cooldown_off_the_model_sent(
    surface: _Surface, in_stream: bool, monkeypatch: pytest.MonkeyPatch
):
    upstream: Final = _anthropic_organizations(monkeypatch, 429, in_stream=in_stream)
    monkeypatch.setattr(litellm, "callbacks", [_RepointsTheDeploymentItChecks()])
    router: Final = Router(model_list=_organization_copies(), num_retries=0, cooldown_time=_LONG_COOLDOWN)

    with contextlib.suppress(*_ORG_X_FAILURES, MidStreamFallbackError):
        await surface.send(router, "anthropic/claude-a", {})
    monkeypatch.setattr(litellm, "callbacks", [])

    assert upstream.calls == (("org-x", "claude-a"),)
    assert await _offers_for_claude_b_then_claude_a(router) == _ONLY_CLAUDE_A_LEFT_ORG_X


_ONE_FAILURE_PER_REQUEST: Final = (
    *(pytest.param(*row.values, False, id=f"{row.id}-answer") for row in _SURFACES),
    pytest.param(_CHAT_STREAM, True, id="chat-stream-event"),
    pytest.param(_MESSAGES_STREAM, True, id="native-messages-stream-event"),
    pytest.param(_RESPONSES_STREAM, True, id="responses-stream-event"),
)


async def _fail_at_org_x(router: Router, surface: _Surface, shared_logging: bool) -> None:
    request: Final = {"litellm_logging_obj": _proxy_logging(surface.call_type)} if shared_logging else {}
    with contextlib.suppress(*_ORG_X_FAILURES, MidStreamFallbackError):
        await surface.send(router, "anthropic/claude-a", request)


@pytest.mark.asyncio
@pytest.mark.parametrize(("surface", "in_stream"), _ONE_FAILURE_PER_REQUEST)
@pytest.mark.parametrize("shared_logging", (True, False), ids=("proxy-logging", "fresh-logging"))
async def test_each_failed_wildcard_attempt_is_evaluated_once(
    surface: _Surface, in_stream: bool, shared_logging: bool, monkeypatch: pytest.MonkeyPatch
):
    """org-x lets one failure pass and cools on the second it evaluates. Two requests each fail once at org-x: no
    cooldown follows the first and one cooldown of claude-a follows the second, so each failure was evaluated exactly
    once, where none would never cool org-x and two would cool it after the first request."""
    upstream: Final = _anthropic_organizations(monkeypatch, 429, in_stream=in_stream)
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    router: Final = Router(
        model_list=_organization_copies(policy=_SECOND_FAILURE_COOLS), num_retries=0, cooldown_time=_LONG_COOLDOWN
    )

    await _fail_at_org_x(router, surface, shared_logging)
    after_one_failure: Final = (await _cooldown_events_so_far(cooling), await _offers(router, "anthropic/claude-a"))
    await _fail_at_org_x(router, surface, shared_logging)

    assert upstream.calls == (("org-x", "claude-a"),) * 2
    assert after_one_failure == ((), _EVERY_OFFER_AT_ORG_X)
    assert await _offers_for_claude_b_then_claude_a(router) == _ONLY_CLAUDE_A_LEFT_ORG_X
    assert await _cooldown_events_so_far(cooling) == (("org-x", False),)


class _OpenAIWithoutTheResource:
    """OpenAI behind each organization's key, answering every call with `status`: by default the 404 of something it
    does not have, and otherwise OpenAI's rate limit."""

    def __init__(self, status: int = 404) -> None:
        self.status: Final = status
        self.calls: tuple[tuple[str, str], ...] = ()

    def answer(self, request: httpx.Request) -> httpx.Response:
        organization: Final = request.headers.get("authorization", "").removeprefix("Bearer key-")
        self.calls = (*self.calls, (organization, request.url.path))
        error: Final = (
            {"message": "No such object.", "type": "invalid_request_error", "param": None, "code": None}
            if self.status == 404
            else {"message": "Rate limit reached.", "type": "requests", "param": None, "code": "rate_limit_exceeded"}
        )
        return httpx.Response(self.status, json={"error": error}, request=request)


def _openai_without_the_resource(monkeypatch: pytest.MonkeyPatch, status: int = 404) -> _OpenAIWithoutTheResource:
    upstream: Final = _OpenAIWithoutTheResource(status)

    def send(_client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        return upstream.answer(request)

    async def async_send(_client: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> httpx.Response:
        return upstream.answer(request)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", async_send)
    return upstream


async def _get_a_missing_response(router: Router) -> None:
    await router.aget_responses(model="openai/gpt-4o", response_id="resp_missing")


async def _chat_with_a_missing_model(router: Router) -> None:
    await router.acompletion(model="openai/gpt-4o", messages=_ping())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("send", "next_pick"),
    (
        pytest.param(_get_a_missing_response, "org-x", id="stored-response-the-caller-named"),
        pytest.param(_chat_with_a_missing_model, "org-y", id="chat-model-the-copy-lacks"),
    ),
)
async def test_a_generic_calls_404_names_the_callers_resource_and_cools_no_wildcard_copy(
    send: Callable[[Router], Awaitable[None]], next_pick: str, monkeypatch: pytest.MonkeyPatch
):
    """A generic call (a stored response, a file, a batch) forwards an id the caller chose, so its 404 says that id
    does not exist and nothing about the copy that answered. A chat call's 404 is the copy's own answer for the model,
    which cools it at once by the router's default."""
    upstream: Final = _openai_without_the_resource(monkeypatch)
    router: Final = Router(
        model_list=_organization_copies("openai/*", policy=None), num_retries=0, cooldown_time=_LONG_COOLDOWN
    )

    with pytest.raises(litellm.BadRequestError) as missing:
        await send(router)

    assert ([organization for organization, _ in upstream.calls], missing.value.status_code) == (["org-x"], 404)
    assert (await router.async_get_available_deployment(model="openai/gpt-4o", request_kwargs={}))["model_info"][
        "id"
    ] == next_pick


_MISSING_CONTAINER_FILE: Final = MappingProxyType({"container_id": "cntr_missing", "file_id": "file_missing"})


async def _retrieve_a_missing_container_file(router: Router) -> None:
    await router.aretrieve_container_file(model="openai/gpt-4o", **_MISSING_CONTAINER_FILE)


async def _list_a_missing_containers_files(router: Router) -> None:
    await router.alist_container_files(model="openai/gpt-4o", container_id="cntr_missing")


async def _delete_a_missing_container_file(router: Router) -> None:
    await router.adelete_container_file(model="openai/gpt-4o", **_MISSING_CONTAINER_FILE)


async def _read_a_missing_container_files_content(router: Router) -> None:
    await router.aretrieve_container_file_content(model="openai/gpt-4o", **_MISSING_CONTAINER_FILE)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "send",
    (
        pytest.param(_retrieve_a_missing_container_file, id="aretrieve_container_file"),
        pytest.param(_list_a_missing_containers_files, id="alist_container_files"),
        pytest.param(_delete_a_missing_container_file, id="adelete_container_file"),
        pytest.param(_read_a_missing_container_files_content, id="aretrieve_container_file_content"),
    ),
)
async def test_a_container_file_calls_404_names_the_callers_resource_and_cools_no_wildcard_copy(
    send: Callable[[Router], Awaitable[None]], monkeypatch: pytest.MonkeyPatch
):
    """The container file calls are generated handlers the router registers under their operation names, so their 404
    says the caller's container or file does not exist, as a stored response's does, and cools no copy."""
    upstream: Final = _openai_without_the_resource(monkeypatch)
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    router: Final = Router(
        model_list=_organization_copies("openai/*", policy=None), num_retries=0, cooldown_time=_LONG_COOLDOWN
    )

    with pytest.raises((litellm.NotFoundError, litellm.BadRequestError)) as missing:
        await send(router)
    await GLOBAL_LOGGING_WORKER.flush()

    assert ([organization for organization, _ in upstream.calls], missing.value.status_code) == (["org-x"], 404)
    assert await _cooldown_events_so_far(cooling) == ()
    assert (await router.async_get_available_deployment(model="openai/gpt-4o", request_kwargs={}))["model_info"][
        "id"
    ] == "org-x"


@pytest.mark.asyncio
async def test_a_request_with_read_only_metadata_is_refused_for_its_cooling_copy():
    """One copy cools and the request excludes the other, so selection refuses the request and names the cooling
    copy. The refusal decides which copies the request's tags allow on a copy of the request's metadata, whatever
    mapping the caller sent it as."""
    router: Final = Router(
        model_list=[
            {
                "model_name": "group",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake"},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in ("cooling", "excluded")
        ],
        num_retries=0,
    )
    _cool(router.cooldown_cache, (("cooling", 41),))

    with pytest.raises(RouterRateLimitError) as refusal:
        await router.async_get_available_deployment(
            model="group",
            request_kwargs={"metadata": MappingProxyType({}), "_excluded_deployment_ids": ("excluded",)},
        )

    assert refusal.value.cooldown_list == ["cooling"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("send", "caller_metadata"),
    (
        pytest.param(_chat, {"litellm_metadata": {"model_info": {"id": "org-x"}}}, id="chat-forged-model-info"),
        pytest.param(
            _chat,
            {"litellm_metadata": {"deployment": "anthropic/claude-b", "trace_note": "from the caller"}},
            id="chat-unrelated-note",
        ),
        pytest.param(
            _messages,
            {"metadata": {"model_info": {"id": "org-x"}, "deployment": "anthropic/claude-b"}},
            id="native-messages-forged-deployment",
        ),
    ),
)
async def test_a_callers_metadata_never_names_the_model_a_wildcard_deployment_cools(
    send: _Send, caller_metadata: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
):
    _anthropic_organizations(monkeypatch, 429)
    router: Final = Router(model_list=_organization_copies(), num_retries=0)

    with pytest.raises(litellm.RateLimitError):
        await send(router, "anthropic/claude-a", caller_metadata)

    assert await _offers_for_claude_b_then_claude_a(router) == _ONLY_CLAUDE_A_LEFT_ORG_X


class _FailureDispatches:
    """Wraps Logging.dispatch_failure_handlers from now on, so a test can wait for every failure dispatch a Logging
    object starts, whether the running loop has run it yet or not. A Logging class without that method fails the test
    at once."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.finished: tuple[asyncio.Future[None], ...] = ()
        dispatch_failure_handlers: Final = litellm_logging.Logging.dispatch_failure_handlers

        def dispatch(
            logging_obj: litellm_logging.Logging,
            exception: Exception,
            traceback_exception: str,
            prefer_async_handlers: bool = False,
        ) -> Coroutine[object, object, None]:
            finished: Final[asyncio.Future[None]] = asyncio.get_running_loop().create_future()
            self.finished = (*self.finished, finished)

            async def run() -> None:
                try:
                    await dispatch_failure_handlers(logging_obj, exception, traceback_exception, prefer_async_handlers)
                finally:
                    finished.set_result(None)

            return run()

        monkeypatch.setattr(litellm_logging.Logging, "dispatch_failure_handlers", dispatch)

    async def all_done(self) -> int:
        """Waits up to 5 seconds for every dispatch started so far to finish, and returns how many there were."""
        await asyncio.wait_for(asyncio.gather(*self.finished), 5)
        return len(self.finished)


async def _stream_failure_outcome(
    monkeypatch: pytest.MonkeyPatch,
    template: str,
    model_name: str | None,
    model: str,
    request: Mapping[str, object],
    policy: Mapping[str, int] | None = _POOLED_COOLDOWNS,
    send: _Send = _chat_stream,
    starts_a_dispatch: bool = True,
) -> tuple[int, tuple[int, ...], tuple[tuple[str, bool], ...], str]:
    """org-x's stream, which `send` opens for `request`, a chat stream unless given another, fails on a fresh router
    whose copies cool by `policy` and whose model list also holds an unrelated named copy. Returns how often the
    deployment failure hook ran, the failures counted for org-x, org-y and the unrelated copy, the cooldown events and
    the next pick for `model`. It fails unless the stream starts a failure dispatch exactly when `starts_a_dispatch`.
    The router is discarded before this returns, so the logging dispatch of a router built after it never counts a
    failure for it."""
    hook: Final = _YieldingFailureHook()
    monkeypatch.setattr(litellm, "callbacks", [hook])
    cooling: Final = _recorded_cooldown_events(monkeypatch)
    dispatches: Final = _FailureDispatches(monkeypatch)
    router: Final = Router(
        model_list=[
            *_organization_copies(template, model_name=model_name, policy=policy),
            {
                "model_name": "unrelated",
                "litellm_params": {"model": "anthropic/claude-u", "api_key": "key-org-u"},
                "model_info": {"id": "unrelated", "allowed_fails_policy": dict(_POOLED_COOLDOWNS)},
            },
        ],
        num_retries=0,
        cooldown_time=_LONG_COOLDOWN,
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as logging_threads:
            monkeypatch.setattr(litellm_logging, "executor", logging_threads)
            with contextlib.suppress(*_ORG_X_FAILURES, litellm.NotFoundError, MidStreamFallbackError):
                await send(router, model, request)
            dispatched: Final = await dispatches.all_done()
            await GLOBAL_LOGGING_WORKER.flush()
            await asyncio.to_thread(logging_threads.submit(lambda: None).result)

        assert (dispatched > 0) == starts_a_dispatch, f"the failed stream started {dispatched} failure dispatches"
        counted: Final = tuple(
            get_deployment_failures_for_current_minute(litellm_router_instance=router, deployment_id=deployment_id)
            for deployment_id in ("org-x", "org-y", "unrelated")
        )
        return (
            len(hook.failures),
            counted,
            await _cooldown_events_so_far(cooling),
            (await router.async_get_available_deployment(model=model, request_kwargs={}))["model_info"]["id"],
        )
    finally:
        router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_metadata",
    (
        pytest.param({"trace_note": "from the caller"}, id="unrelated-note"),
        pytest.param({"model_info": {"id": "unrelated"}}, id="forged-deployment-id"),
    ),
)
@pytest.mark.parametrize("before_content", (True, False), ids=("event-before-content", "event-after-content"))
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
async def test_a_callers_metadata_neither_moves_nor_suppresses_the_report_of_a_failed_chat_stream(
    caller_metadata: Mapping[str, object],
    before_content: bool,
    template: str,
    model_name: str | None,
    model: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """The caller sends litellm_metadata of its own with a chat stream, a note or the id of another copy, and org-x's
    stream meets a 429 error event. The router reports the failure for the attempt that failed, exactly as it does
    without that metadata: the deployment failure hook runs once, org-x alone counts it, a wildcard copy cools for
    claude-a and a named copy whole, and the next pick leaves org-x."""
    _anthropic_organizations(
        monkeypatch,
        429,
        in_stream=before_content,
        error_after_content=None if before_content else _anthropic_error(429),
    )
    expected: Final = (1, (1, 0, 0), (("org-x", model_name is not None),), "org-y")

    without: Final = await _stream_failure_outcome(monkeypatch, template, model_name, model, {})
    given: Final = await _stream_failure_outcome(
        monkeypatch, template, model_name, model, {"litellm_metadata": caller_metadata}
    )

    assert (without, given) == (expected, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
async def test_known_limit_a_callers_original_generic_function_drops_the_report_of_a_chat_streams_404(
    template: str, model_name: str | None, model: str, monkeypatch: pytest.MonkeyPatch
):
    """A direct SDK caller sends original_generic_function, the key the router marks its generic calls with, with a
    chat stream, and org-x's stream sends message_start and then its next read raises a NotFoundError, before any
    content, under the router's default policy. As on the base, the router's report takes the stream for a generic
    call's and rejects its 404, so the deployment failure hook, which runs once without that key, does not run. The
    failure reaches the logging dispatch alone, which counts it once and cools a named copy whole but no wildcard copy,
    so the next pick leaves org-x for a named copy alone."""
    _anthropic_organizations(monkeypatch, 404, raises_not_found=True)

    without: Final = await _stream_failure_outcome(monkeypatch, template, model_name, model, {}, policy=None)
    marked: Final = await _stream_failure_outcome(
        monkeypatch, template, model_name, model, {"original_generic_function": "note"}, policy=None
    )

    assert (without[0], marked[0]) == (1, 0)
    assert (marked[1], marked[3]) == ((1, 0, 0), "org-y" if model_name is not None else "org-x")


@pytest.mark.asyncio
@pytest.mark.parametrize(("template", "model_name", "model"), _WILDCARD_AND_NAMED)
async def test_known_limit_a_callers_background_cost_poll_origin_drops_the_count_of_a_chat_streams_404(
    template: str, model_name: str | None, model: str, monkeypatch: pytest.MonkeyPatch
):
    """A direct SDK caller marks its chat stream's metadata with the internal call origin of the background response
    cost poll, which the proxy strips from a client's request, and org-x's stream sends message_start and then its
    next read raises a NotFoundError, before any content, under the router's default policy. As on the base, the
    cooldown accounting takes the 404 for the poll's: the failure, counted once without that origin, counts nothing,
    nothing cools and the next pick stays on org-x."""
    _anthropic_organizations(monkeypatch, 404, raises_not_found=True)
    poll: Final = {"metadata": {INTERNAL_CALL_ORIGIN_METADATA_KEY: BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN}}

    without: Final = await _stream_failure_outcome(monkeypatch, template, model_name, model, {}, policy=None)
    marked: Final = await _stream_failure_outcome(monkeypatch, template, model_name, model, poll, policy=None)

    assert without[1] == (1, 0, 0)
    assert marked[1:] == ((0, 0, 0), (), "org-x")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_metadata",
    (
        pytest.param({}, id="none"),
        pytest.param({"litellm_metadata": {"trace_note": "from the caller"}}, id="note"),
        pytest.param(
            {"litellm_metadata": {"model_info": {"id": "org-x"}, "deployment": "anthropic/claude-b"}}, id="forged"
        ),
    ),
)
async def test_a_failed_wildcard_fallback_attempt_cools_its_model_alone(
    caller_metadata: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
):
    """The fallback attempt shares the request's Logging object, which already logged the primary's failure."""
    _anthropic_organizations(monkeypatch, 429)
    router: Final = Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {"model": "anthropic/claude-primary", "api_key": "key-org-x"},
                "model_info": {"id": "primary-1"},
            },
            *_organization_copies(),
        ],
        num_retries=0,
        fallbacks=[{"primary": ["anthropic/claude-a"]}],
    )

    with pytest.raises(litellm.RateLimitError):
        await router.acompletion(
            model="primary", messages=_ping(), litellm_logging_obj=_proxy_logging("acompletion"), **caller_metadata
        )

    assert await _offers_for_claude_b_then_claude_a(router) == _ONLY_CLAUDE_A_LEFT_ORG_X


class _RefusesOrgXBeforeTheCall(CustomLogger):
    """Refuses every call routed to org-x with one RateLimitError object, as a hook that keeps its error can."""

    def __init__(self) -> None:
        super().__init__()
        self.refusal: Final = litellm.RateLimitError(message="over org-x's rpm", llm_provider="anthropic", model="x")

    async def async_pre_call_check(self, deployment: dict, parent_otel_span: object) -> None:
        if deployment["model_info"]["id"] == "org-x":
            raise self.refusal


@pytest.mark.asyncio
async def test_a_reused_pre_call_refusal_cools_the_model_of_the_attempt_it_refused(monkeypatch: pytest.MonkeyPatch):
    """org-x cools on its second counted 429 and counts failures across models, so claude-a's refusal cools nothing and
    claude-b's, the same exception object raised again, cools org-x for claude-b and never for claude-a."""
    _anthropic_organizations(monkeypatch, 429)
    monkeypatch.setattr(litellm, "callbacks", [_RefusesOrgXBeforeTheCall()])
    second_429: Final = {"RateLimitErrorAllowedFails": 1}
    router: Final = Router(
        model_list=[
            {**deployment, "model_info": {"id": deployment["model_info"]["id"], "allowed_fails_policy": second_429}}
            for deployment in _organization_copies()
        ],
        num_retries=0,
    )

    for model in ("anthropic/claude-a", "anthropic/claude-b"):
        with pytest.raises(litellm.RateLimitError):
            await _chat(router, model, {})
    monkeypatch.setattr(litellm, "callbacks", [])

    assert await _offers_for_claude_b_then_claude_a(router) == (_EVERY_OFFER_AT_ORG_Y, _EVERY_OFFER_AT_ORG_X)


class _CopiesTheRoutedModelInfo(CustomLogger):
    """Replaces every model_info the router put on the request with a plain copy, in the request it is handed, as a
    hook that rewrites that request can."""

    async def async_pre_call_deployment_hook(self, kwargs: dict, call_type: object) -> None:
        for bucket in (kwargs, kwargs.get("metadata"), kwargs.get("litellm_metadata")):
            if isinstance(bucket, dict) and isinstance(bucket.get("model_info"), Mapping):
                bucket["model_info"] = dict(bucket["model_info"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("surface", "in_stream"),
    (
        pytest.param(_Surface(_chat, "acompletion"), False, id="chat"),
        pytest.param(_CHAT_STREAM, True, id="chat-stream-event"),
        pytest.param(_MESSAGES_STREAM, True, id="native-messages-stream-event"),
    ),
)
async def test_a_copied_model_info_still_cools_the_failed_model_alone(
    surface: _Surface, in_stream: bool, monkeypatch: pytest.MonkeyPatch
):
    _anthropic_organizations(monkeypatch, 429, in_stream=in_stream)
    monkeypatch.setattr(litellm, "callbacks", [_CopiesTheRoutedModelInfo()])
    router: Final = Router(model_list=_organization_copies(), num_retries=0)

    with contextlib.suppress(litellm.RateLimitError, litellm.InternalServerError, MidStreamFallbackError):
        await surface.send(router, "anthropic/claude-a", {"litellm_logging_obj": _proxy_logging(surface.call_type)})
    monkeypatch.setattr(litellm, "callbacks", [])

    assert await _offers_for_claude_b_then_claude_a(router) == _ONLY_CLAUDE_A_LEFT_ORG_X


@pytest.mark.asyncio
async def test_a_wildcard_copy_added_as_a_pydantic_deployment_cools_its_model_alone(monkeypatch: pytest.MonkeyPatch):
    upstream: Final = _anthropic_organizations(monkeypatch, 429)
    router: Final = Router(model_list=[], num_retries=1)
    for copy in _organization_copies():
        router.add_deployment(
            Deployment(
                model_name=copy["model_name"],
                litellm_params=LiteLLM_Params(**copy["litellm_params"]),
                model_info=ModelInfo(**copy["model_info"]),
            )
        )

    await _chat(router, "anthropic/claude-a", {"litellm_logging_obj": _proxy_logging("acompletion")})

    assert upstream.calls == (("org-x", "claude-a"), ("org-y", "claude-a"))
    assert await _offers_for_claude_b_then_claude_a(router) == _ONLY_CLAUDE_A_LEFT_ORG_X


@pytest.mark.asyncio
@pytest.mark.parametrize("pattern", ("chat/*", "claude-*"))
async def test_a_pattern_route_to_one_upstream_model_cools_like_a_named_deployment(
    pattern: str, monkeypatch: pytest.MonkeyPatch
):
    _anthropic_organizations(monkeypatch, 429)
    router: Final = Router(model_list=_organization_copies("anthropic/claude-a", model_name=pattern), num_retries=0)

    with pytest.raises(litellm.RateLimitError):
        await _chat(router, pattern.replace("*", "one"), {})

    assert await _offers(router, pattern.replace("*", "two")) == _EVERY_OFFER_AT_ORG_Y
    assert await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None) == ["org-x"]


_TEAM_PRIVATE: Final = MappingProxyType({"team_id": "team-1", "team_public_model_name": "anthropic/*"})


@pytest.mark.asyncio
@pytest.mark.parametrize(("model_name", "team_info"), (("anthropic/*", {}), ("private-claude", _TEAM_PRIVATE)))
async def test_a_failure_that_names_no_model_never_cools_a_wildcard_template_whole(
    model_name: str, team_info: Mapping[str, str]
):
    """A wildcard upstream template serves every model of its provider, so a cooldown of the whole deployment would
    cover models that never failed, whatever public name the deployment is routed under."""
    router: Final = Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {"model": "anthropic/*", "api_key": "key-org-x"},
                "model_info": {"id": "org-x", "allowed_fails_policy": dict(_POOLED_COOLDOWNS), **team_info},
            }
        ],
        num_retries=0,
    )
    refusal: Final = litellm.RateLimitError(message="limit", llm_provider="anthropic", model="claude-a")

    assert not set_cooldown_deployments(router, refusal, 429, deployment="org-x", time_to_cooldown=60)
    assert await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None) == []


@pytest.mark.asyncio
async def test_a_team_wildcard_replaced_by_a_fixed_template_cools_whole():
    """Whether a deployment is a wildcard is read from its template as it is now, not as it was registered."""
    router: Final = Router(
        model_list=[
            {
                "model_name": "private-claude",
                "litellm_params": {"model": "anthropic/*", "api_key": "key-org-x"},
                "model_info": {"id": "org-x", **_TEAM_PRIVATE},
            }
        ],
        num_retries=0,
        allowed_fails_policy=AllowedFailsPolicy(RateLimitErrorAllowedFails=0),
    )
    router.upsert_deployment(
        Deployment(
            model_name="private-claude",
            litellm_params=LiteLLM_Params(model="anthropic/claude-a", api_key="key-org-x"),
            model_info=ModelInfo(id="org-x", team_id="team-1"),
        )
    )
    refusal: Final = litellm.RateLimitError(message="limit", llm_provider="anthropic", model="claude-a")

    assert set_cooldown_deployments(router, refusal, 429, deployment="org-x", time_to_cooldown=60)
    assert await async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None) == ["org-x"]


@pytest.mark.asyncio
async def test_a_refusal_names_a_cooling_deployment_whose_id_is_empty(monkeypatch: pytest.MonkeyPatch):
    _anthropic_organizations(monkeypatch, 429)
    router: Final = Router(
        model_list=[
            {
                "model_name": "named",
                "litellm_params": {"model": "anthropic/claude-a", "api_key": "key-org-x"},
                "model_info": {"id": ""},
            }
        ],
        num_retries=0,
        cooldown_time=11,
        allowed_fails_policy=AllowedFailsPolicy(RateLimitErrorAllowedFails=0),
    )
    with pytest.raises(litellm.RateLimitError):
        await _chat(router, "named", {})

    with pytest.raises(RouterRateLimitError) as sync_refusal:
        router.get_available_deployment(model="named")
    with pytest.raises(RouterRateLimitError) as async_refusal:
        await router.async_get_available_deployment(model="named", request_kwargs={})

    assert [
        (refusal.value.cooldown_list, refusal.value.all_deployments_in_cooldown, 0 < refusal.value.cooldown_time <= 11)
        for refusal in (sync_refusal, async_refusal)
    ] == [([""], True, True)] * 2


class _CooldownEventRecorder:
    """Stands in for router_cooldown_event_callback and records the cooldown events the router emits."""

    def __init__(self) -> None:
        self.events: tuple[tuple[str, bool], ...] = ()

    async def __call__(
        self,
        litellm_router_instance: Router,
        deployment_id: str,
        exception_status: object,
        cooldown_time: object,
        deployment_down: bool = True,
    ) -> None:
        self.events = (*self.events, (deployment_id, deployment_down))


def _recorded_cooldown_events(monkeypatch: pytest.MonkeyPatch) -> _CooldownEventRecorder:
    """Records every cooldown event the router emits from now on: the event behind the cooled-down metric, one per
    cooldown the router writes."""
    recorder: Final = _CooldownEventRecorder()
    monkeypatch.setattr(cooldown_handlers, "router_cooldown_event_callback", recorder)
    return recorder


async def _cooldown_events_so_far(recorder: _CooldownEventRecorder) -> tuple[tuple[str, bool], ...]:
    """The events `recorder` holds once every event the running loop was handed has run."""
    await asyncio.sleep(0)
    return recorder.events


def test_set_cooldown_deployments_outside_an_event_loop_cools_and_reports_it(monkeypatch: pytest.MonkeyPatch):
    recorder: Final = _CooldownEventRecorder()
    monkeypatch.setattr(cooldown_handlers, "router_cooldown_event_callback", recorder)
    router: Final = Router(model_list=_organization_copies("anthropic/claude-a"), num_retries=0)
    refusal: Final = litellm.RateLimitError(message="limit", llm_provider="anthropic", model="claude-a")

    assert set_cooldown_deployments(router, refusal, 429, deployment="org-x", time_to_cooldown=60) is True
    assert recorder.events == (("org-x", True),)


@pytest.mark.parametrize(("template", "deployment_down"), (("anthropic/claude-a", True), ("anthropic/*", False)))
def test_a_sync_call_outside_an_event_loop_cools_its_deployment_and_reports_it_once(
    template: str, deployment_down: bool, monkeypatch: pytest.MonkeyPatch
):
    """A sync caller runs no event loop to schedule the cooldown event on, and the event still runs, once."""
    _anthropic_organizations(monkeypatch, 429)
    recorder: Final = _CooldownEventRecorder()
    monkeypatch.setattr(cooldown_handlers, "router_cooldown_event_callback", recorder)
    router: Final = Router(model_list=_organization_copies(template), num_retries=0)

    with pytest.raises(litellm.RateLimitError):
        router.completion(model="anthropic/claude-a", messages=_ping())

    assert recorder.events == (("org-x", deployment_down),)
    assert router.get_available_deployment(model="anthropic/claude-a")["model_info"]["id"] == "org-y"


def _stopped_cooldown_clock(router: Router, at: float) -> MagicMock:
    """Gives `router` a cooldown cache on a clock stopped at `at`, so a refusal's retry delay, the time left until a
    cooldown expires, does not depend on how long the test ran. Move it with `clock.return_value`."""
    clock: Final = MagicMock(return_value=at)
    router.cooldown_cache = CooldownCache(cache=router.cache, default_cooldown_time=router.cooldown_time, clock=clock)
    return clock


@pytest.mark.asyncio
@pytest.mark.parametrize("team_only", (False, True))
async def test_all_cooled_wildcard_reports_the_resolved_candidates(team_only: bool):
    model = "anthropic/claude-a"
    rows = [
        {
            "model_name": f"private-{deployment_id}" if team_only else "anthropic/*",
            "litellm_params": {"model": "anthropic/*", "api_key": "fake", "weight": weight},
            "model_info": {
                "id": deployment_id,
                **({"team_id": "team", "team_public_model_name": "anthropic/*"} if team_only else {}),
            },
        }
        for deployment_id, weight in (("w", 1), ("w2", 0))
    ]
    router = Router(
        model_list=rows,
        num_retries=0,
        cooldown_time=5,
        allowed_fails_policy=AllowedFailsPolicy(RateLimitErrorAllowedFails=0),
    )
    _stopped_cooldown_clock(router, 1_000.0)
    request = {"metadata": {"user_api_key_team_id": "team"}} if team_only else {}
    try:
        assert (await router.async_get_available_deployment(model=model, request_kwargs=request))["model_info"][
            "id"
        ] == "w"
        for deployment_id in ("w", "w2"):
            assert set_cooldown_deployments(
                router,
                litellm.RateLimitError(message="limit", llm_provider="anthropic", model=model),
                429,
                deployment=deployment_id,
                time_to_cooldown=120,
                served_model=model,
            )
            if deployment_id == "w":
                assert (await router.async_get_available_deployment(model=model, request_kwargs=request))["model_info"][
                    "id"
                ] == "w2"
        with pytest.raises(RouterRateLimitError) as refusal:
            await router.async_get_available_deployment(model=model, request_kwargs=request)
        assert (
            refusal.value.cooldown_time,
            sorted(refusal.value.cooldown_list),
            refusal.value.all_deployments_in_cooldown,
        ) == (120.0, ["w", "w2"], True)
    finally:
        await asyncio.sleep(0)
        router.reset()


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_model", ("anthropic/*", "anthropic/claude-a"))
async def test_every_deployment_cooling_for_a_model_reports_the_providers_retry_after(configured_model: str):
    router: Final = Router(model_list=_organization_copies(configured_model), num_retries=0, cooldown_time=5)
    _stopped_cooldown_clock(router, 1_000.0)
    for _ in ("org-x", "org-y"):
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(
                model="anthropic/claude-a",
                messages=_ping(),
                mock_response=litellm.RateLimitError(
                    message="limit",
                    llm_provider="anthropic",
                    model="claude-a",
                    response=httpx.Response(429, headers={"retry-after": "120"}),
                ),
            )
        await asyncio.sleep(1)

    with pytest.raises(RouterRateLimitError) as sync_refusal:
        router.get_available_deployment(model="anthropic/claude-a")
    with pytest.raises(RouterRateLimitError) as async_refusal:
        await router.async_get_available_deployment(model="anthropic/claude-a", request_kwargs={})

    assert [
        (refusal.value.cooldown_time, sorted(refusal.value.cooldown_list), refusal.value.all_deployments_in_cooldown)
        for refusal in (sync_refusal, async_refusal)
    ] == [(120.0, ["org-x", "org-y"], True)] * 2


def _pass_through_rows() -> list[DeploymentTypedDict]:
    eligible: Final = [
        {
            "model_name": "anthropic/*",
            "litellm_params": {
                "model": "anthropic/*",
                "api_key": "fake",
                "weight": weight,
                "use_in_pass_through": True,
            },
            "model_info": {"id": deployment_id},
        }
        for deployment_id, weight in (("pt-1", 1), ("pt-2", 0))
    ]
    ineligible: Final = {
        "model_name": "anthropic/*",
        "litellm_params": {"model": "anthropic/*", "api_key": "fake", "weight": 0},
        "model_info": {"id": "no-pt"},
    }
    unrelated: Final = {
        "model_name": "unrelated",
        "litellm_params": {"model": "anthropic/claude-b", "api_key": "fake"},
        "model_info": {"id": "unrelated"},
    }
    return [*eligible, ineligible, unrelated]


@pytest.mark.asyncio
async def test_pass_through_all_eligible_cooled_refuses_the_same_way_on_both_paths():
    """When every pass-through-eligible copy cools, sync and async both report the rate-limit refusal."""
    router: Final = Router(
        model_list=_pass_through_rows(),
        num_retries=0,
        cooldown_time=5,
        allowed_fails_policy=AllowedFailsPolicy(RateLimitErrorAllowedFails=0),
    )
    for deployment_id in ("pt-1", "pt-2"):
        assert set_cooldown_deployments(
            router,
            litellm.RateLimitError(message="limit", llm_provider="anthropic", model="anthropic/claude-a"),
            429,
            deployment=deployment_id,
            time_to_cooldown=120,
            served_model="anthropic/claude-a",
        )
    router.cooldown_cache.add_deployment_to_cooldown("unrelated", Exception("limit"), 429, 120)
    with pytest.raises(RouterRateLimitError):
        router.get_available_deployment_for_pass_through(model="anthropic/claude-a", request_kwargs={})
    with pytest.raises(RouterRateLimitError) as refusal:
        await router.async_get_available_deployment_for_pass_through(model="anthropic/claude-a", request_kwargs={})
    assert sorted(refusal.value.cooldown_list) == ["pt-1", "pt-2"]


_PARITY_PROVIDER: Final = "parity-stub"


class _ParityUpstream(CustomLLM):
    """The upstream every parity deployment calls; counts the calls the requests made."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def completion(self, *args: object, **kwargs: object) -> ModelResponse:  # kwargs-ok: CustomLLM's call contract
        self.calls += 1
        return ModelResponse()

    async def acompletion(self, *args: object, **kwargs: object) -> ModelResponse:  # kwargs-ok: as completion
        return self.completion(*args, **kwargs)


class _SelectorDeclinesRouter(Router):
    """A router whose strategy declines every healthy candidate, as an rpm- or budget-capped strategy can."""

    def _select_deployment_sync(self, **kwargs: object) -> None:  # kwargs-ok: ignores the selector's arguments
        return None

    async def _select_deployment_async(self, **kwargs: object) -> None:  # kwargs-ok: ignores the selector's arguments
        return None


def _parity_row(
    group: str,
    deployment_id: str,
    *,
    model: str = "gpt-4o",
    pass_through: bool = False,
    paused: bool = False,
    tags: tuple[str, ...] = (),
    team_id: str | None = None,
    team_public_model_name: str | None = None,
    order: int | None = None,
) -> Mapping[str, object]:
    return {
        "model_name": group,
        "litellm_params": {
            "model": f"{_PARITY_PROVIDER}/{model}",
            "use_in_pass_through": pass_through,
            **({"tags": list(tags)} if tags else {}),
            **({"order": order} if order is not None else {}),
        },
        "model_info": {
            "id": deployment_id,
            "blocked": paused,
            **({"team_id": team_id, "team_public_model_name": team_public_model_name} if team_id else {}),
        },
    }


_ParityOutcome = tuple[str, tuple[str, ...], bool | None, float | None, int]
_SERVED_ONCE: Final[_ParityOutcome] = ("served", (), None, None, 1)
_NO_PASS_THROUGH_COPY: Final[_ParityOutcome] = ("BadRequestError", (), None, None, 0)
_WILDCARD_MODEL: Final = f"{_PARITY_PROVIDER}/claude-a"
_MIXED_GROUP: Final = (_parity_row("group", "pt", pass_through=True), _parity_row("group", "plain"))
_SELECTION_MEMBER_LANDED: Final = (
    "sync and async now agree on a pinned divergence row: sync selection applies the request's tag or web-search "
    "filter now, so drop sync_expected and make this row a sync == async parity row"
)


def _refused(cooled: tuple[str, ...], all_cooled: bool, retry_after: float) -> _ParityOutcome:
    return ("RouterRateLimitError", cooled, all_cooled, retry_after, 0)


@dataclass(frozen=True, slots=True)
class _ParityCase:
    rows: tuple[Mapping[str, object], ...]
    cooled: tuple[tuple[str | ModelCooldownId, float], ...]
    expected: _ParityOutcome
    # Set only on a row where sync selection skips a filter async selection applies: the row asserts the two paths
    # differ, so it fails once sync selection applies the filter and must then become a parity row.
    sync_expected: _ParityOutcome | None = None
    model: str = "group"
    pass_through: bool = False
    metadata: Mapping[str, object] = MappingProxyType({})
    routing_group_members: tuple[str, ...] = ()
    routing_strategy: Literal["simple-shuffle", "least-busy"] = "simple-shuffle"
    enable_tag_filtering: bool = False
    selector_declines: bool = False
    model_group_alias: Mapping[str, str] = MappingProxyType({})
    target_order: int | None = None
    excluded_ids: tuple[str, ...] = ()
    # Seconds the router's clock moves on after `cooled` is written; `cooled_later` is written after that, and the
    # request is made then.
    elapsed: float = 0.0
    cooled_later: tuple[tuple[str | ModelCooldownId, float], ...] = ()


_ALIAS_CHAIN: Final = MappingProxyType({"alias": "group", "group": "second"})
_PARITY_CLOCK_START: Final = 1_000.0

_PARITY_CASES: Final = (
    pytest.param(
        _ParityCase(_MIXED_GROUP, (("pt", 41), ("plain", 11)), _refused(("pt",), True, 41), pass_through=True),
        id="pass-through copy cooled 41s beside an ordinary copy cooled 11s",
    ),
    pytest.param(
        _ParityCase(
            (_parity_row("member-pt", "pt", pass_through=True), _parity_row("member-plain", "plain")),
            (("pt", 41), ("plain", 11)),
            _refused(("pt",), True, 41),
            model="the-group",
            pass_through=True,
            routing_group_members=("member-pt", "member-plain"),
        ),
        id="pass-through copy and ordinary copy of a routing group cooled",
    ),
    pytest.param(
        _ParityCase(
            (*_MIXED_GROUP, _parity_row("other", "unrelated")),
            (("pt", 41), ("plain", 42), ("unrelated", 11)),
            _refused(("plain", "pt"), True, 41),
        ),
        id="named group cooled beside an unrelated cooled copy",
    ),
    pytest.param(
        _ParityCase(
            (
                _parity_row("private-one", "team-1", team_id="T", team_public_model_name="group"),
                _parity_row("private-two", "team-2", team_id="T", team_public_model_name="group"),
            ),
            (("team-1", 41),),
            _refused(("team-1",), False, 41),
            metadata=MappingProxyType({"user_api_key_team_id": "T"}),
            routing_strategy="least-busy",
            selector_declines=True,
        ),
        id="team public name whose strategy declines a cooled and a healthy copy",
    ),
    pytest.param(
        _ParityCase(
            (
                _parity_row("group", "global"),
                _parity_row("private", "team", team_id="T", team_public_model_name="group"),
            ),
            (("team", 41),),
            _refused(("team",), True, 41),
            metadata=MappingProxyType({"user_api_key_team_id": "T"}),
        ),
        id="team public name shadowing a healthy global group",
    ),
    pytest.param(
        _ParityCase(
            (_parity_row(f"{_PARITY_PROVIDER}/*", "wild", model="*"), _parity_row("other", "unrelated")),
            (("wild", 60), ("unrelated", 11)),
            _refused(("wild",), True, 60),
            model=_WILDCARD_MODEL,
        ),
        id="wildcard copy cooled beside an unrelated cooled copy",
    ),
    pytest.param(
        _ParityCase(
            (
                _parity_row(
                    "private-team-wild",
                    "wild",
                    model="*",
                    team_id="T",
                    team_public_model_name=f"{_PARITY_PROVIDER}/*",
                ),
            ),
            (("wild", 60), (ModelCooldownId("wild", _WILDCARD_MODEL), 5)),
            _refused(("wild",), True, 60),
            model=_WILDCARD_MODEL,
            metadata=MappingProxyType({"user_api_key_team_id": "T"}),
        ),
        id="team wildcard copy cooling 60s whole and 5s for the requested model",
    ),
    pytest.param(
        _ParityCase(
            (
                _parity_row("group", "pt", pass_through=True, tags=("b",)),
                _parity_row("group", "plain", tags=("a",)),
            ),
            (("pt", 41),),
            _NO_PASS_THROUGH_COPY,
            # Sync selection does not apply tag filtering, so its candidates keep the tag-b copy.
            sync_expected=_refused(("pt",), True, 41),
            pass_through=True,
            metadata=MappingProxyType({"tags": ["a"]}),
            enable_tag_filtering=True,
        ),
        id="divergent until sync selection applies tags: cooled pass-through copy the request's tags exclude",
    ),
    pytest.param(
        _ParityCase(
            (_parity_row("group", "pt", pass_through=True), _parity_row("group", "plain", paused=True)),
            (("pt", 41),),
            _refused(("pt",), True, 41),
            pass_through=True,
        ),
        id="pass-through copy cooled beside a paused ordinary copy",
    ),
    pytest.param(
        _ParityCase((_parity_row("group", "plain"),), (("plain", 11),), _NO_PASS_THROUGH_COPY, pass_through=True),
        id="no pass-through copy and the ordinary copy cooled",
    ),
    pytest.param(
        _ParityCase(_MIXED_GROUP, (("pt", 41),), _refused(("pt",), True, 41), pass_through=True),
        id="pass-through copy cooled beside a healthy ordinary copy",
    ),
    pytest.param(
        _ParityCase(
            (
                _parity_row(f"{_PARITY_PROVIDER}/*", "pt-1", model="*", pass_through=True),
                _parity_row(f"{_PARITY_PROVIDER}/*", "pt-2", model="*", pass_through=True),
                _parity_row(f"{_PARITY_PROVIDER}/*", "no-pt", model="*"),
                _parity_row("unrelated", "unrelated"),
            ),
            (
                (ModelCooldownId("pt-1", _WILDCARD_MODEL), 120),
                (ModelCooldownId("pt-2", _WILDCARD_MODEL), 120),
                ("unrelated", 120),
            ),
            _refused(("pt-1", "pt-2"), True, 120),
            model=_WILDCARD_MODEL,
            pass_through=True,
        ),
        id="every pass-through wildcard copy cooling for the model",
    ),
    pytest.param(
        _ParityCase(
            (
                _parity_row(f"{_PARITY_PROVIDER}/*", "w-0", model="*", paused=True),
                _parity_row(f"{_PARITY_PROVIDER}/*", "w-1", model="*"),
            ),
            ((ModelCooldownId("w-1", _WILDCARD_MODEL), 60),),
            _refused(("w-1",), False, 60),
            model=_WILDCARD_MODEL,
        ),
        id="wildcard copy cooling for the model beside a paused copy",
    ),
    pytest.param(
        _ParityCase(
            (
                _parity_row(f"{_PARITY_PROVIDER}/*", "w", model="*"),
                _parity_row(f"{_PARITY_PROVIDER}/*", "w2", model="*"),
            ),
            ((ModelCooldownId("w", _WILDCARD_MODEL), 120), (ModelCooldownId("w2", _WILDCARD_MODEL), 120)),
            _refused(("w", "w2"), True, 120),
            model=_WILDCARD_MODEL,
        ),
        id="every wildcard copy cooling for the model",
    ),
    pytest.param(
        _ParityCase(
            (_parity_row("group", "right"), _parity_row("second", "wrong")),
            (("right", 41), ("wrong", 11)),
            _refused(("right",), True, 41),
            model="alias",
            model_group_alias=_ALIAS_CHAIN,
        ),
        id="alias whose group is itself an alias: the copy the first hop names cooled",
    ),
    pytest.param(
        _ParityCase(
            (_parity_row("group", "right", pass_through=True), _parity_row("second", "wrong")),
            (("right", 41),),
            _refused(("right",), True, 41),
            model="alias",
            pass_through=True,
            model_group_alias=_ALIAS_CHAIN,
        ),
        id="alias whose group is itself an alias: the only pass-through copy, the first hop's, cooled",
    ),
    pytest.param(
        _ParityCase(
            (_parity_row("group", "pt", pass_through=True, tags=("a",)),),
            (("pt", 41),),
            _refused(("pt",), True, 41),
            metadata=MappingProxyType({"tags": ["b"]}),
            enable_tag_filtering=True,
        ),
        id="every copy cooled and the request's tag matches none: selection never reaches the tag filter",
    ),
    pytest.param(
        _ParityCase(
            (_parity_row("group", "pt", pass_through=True, tags=("a",)),),
            (("pt", 41),),
            _refused(("pt",), True, 41),
            pass_through=True,
            metadata=MappingProxyType({"tags": ["b"]}),
            enable_tag_filtering=True,
        ),
        id="every pass-through copy cooled and the request's tag matches none",
    ),
    pytest.param(
        _ParityCase(
            (_parity_row(f"{_PARITY_PROVIDER}/*", "wild", model="*"),),
            (("wild", 60),),
            _refused(("wild",), True, 20),
            model=_WILDCARD_MODEL,
            elapsed=50,
            cooled_later=((ModelCooldownId("wild", _WILDCARD_MODEL), 20),),
        ),
        id="wildcard copy 50s into a 60s cooldown, then cooled 20s for the model: both expire within 20s",
    ),
    pytest.param(
        _ParityCase((_parity_row("group", "named"),), (("named", 60),), _refused(("named",), True, 10), elapsed=50),
        id="copy 50s into a 60s cooldown waits the 10s left",
    ),
    pytest.param(
        _ParityCase((_parity_row("group", ""),), (("", 11),), _refused(("",), True, 11)),
        id="a copy whose id is the empty string cooled",
    ),
    pytest.param(
        _ParityCase(
            (_parity_row("group", "first", order=1), _parity_row("group", "second", order=2)),
            (("first", 11), ("second", 41)),
            _refused(("second",), True, 41),
            target_order=2,
        ),
        id="request targeting order 2 while the order-1 copy cools 11s and the order-2 copy 41s",
    ),
    pytest.param(
        _ParityCase(
            (_parity_row("group", "first", pass_through=True), _parity_row("group", "second", pass_through=True)),
            (("first", 11), ("second", 41)),
            _refused(("second",), True, 41),
            pass_through=True,
            excluded_ids=("first",),
        ),
        id="pass-through request excluding the copy cooled 11s while the other copy cools 41s",
    ),
    pytest.param(
        _ParityCase(
            (
                _parity_row("group", "first", pass_through=True, order=1),
                _parity_row("group", "second", pass_through=True, order=2),
            ),
            (("first", 11), ("second", 41)),
            _refused(("second",), True, 41),
            pass_through=True,
            target_order=2,
        ),
        id="pass-through request targeting order 2 while the order-1 copy cools 11s and the order-2 copy 41s",
    ),
    pytest.param(
        _ParityCase(_MIXED_GROUP, (("pt", 41),), _SERVED_ONCE),
        id="control: the healthy copy serves",
    ),
)


@pytest.fixture
def parity_upstream(monkeypatch: pytest.MonkeyPatch) -> _ParityUpstream:
    upstream: Final = _ParityUpstream()
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": _PARITY_PROVIDER, "custom_handler": upstream}])
    monkeypatch.setattr(litellm, "provider_list", list(litellm.provider_list))
    monkeypatch.setattr(litellm, "_custom_providers", list(litellm._custom_providers))
    return upstream


_ParityRouting = TypedDict(
    "_ParityRouting",
    {"_target_order": ReadOnly[int | None], "_excluded_deployment_ids": ReadOnly[tuple[str, ...]]},
)


async def _parity_request(router: Router, case: _ParityCase, use_async: bool) -> None:
    metadata: Final = dict(case.metadata)
    routing: Final = _ParityRouting(_target_order=case.target_order, _excluded_deployment_ids=case.excluded_ids)
    if case.pass_through and use_async:
        await router.async_get_available_deployment_for_pass_through(
            model=case.model, request_kwargs={"metadata": metadata, **routing}
        )
    elif case.pass_through:
        router.get_available_deployment_for_pass_through(
            model=case.model, request_kwargs={"metadata": metadata, **routing}
        )
    elif use_async:
        await router.acompletion(
            model=case.model, messages=[{"role": "user", "content": "hi"}], metadata=metadata, **routing
        )
    else:
        router.completion(model=case.model, messages=[{"role": "user", "content": "hi"}], metadata=metadata, **routing)


def _cool(cooldown_cache: CooldownCache, cooled: tuple[tuple[str | ModelCooldownId, float], ...]) -> None:
    for cooldown_id, seconds in cooled:
        cooldown_cache.add_deployment_to_cooldown(
            model_id=cooldown_id,
            original_exception=litellm.RateLimitError(message="limit", llm_provider="openai", model="gpt-4o"),
            exception_status=429,
            cooldown_time=seconds,
        )


async def _parity_outcome(case: _ParityCase, use_async: bool, upstream: _ParityUpstream) -> _ParityOutcome:
    router: Final = (_SelectorDeclinesRouter if case.selector_declines else Router)(
        model_list=[dict(row) for row in case.rows],
        cooldown_time=73,
        num_retries=0,
        routing_strategy=case.routing_strategy,
        enable_tag_filtering=case.enable_tag_filtering,
        routing_groups=[
            {"group_name": case.model, "models": list(case.routing_group_members), "routing_strategy": "simple-shuffle"}
        ]
        if case.routing_group_members
        else None,
        model_group_alias=dict(case.model_group_alias) or None,
    )
    clock: Final = _stopped_cooldown_clock(router, _PARITY_CLOCK_START)
    _cool(router.cooldown_cache, case.cooled)
    clock.return_value = _PARITY_CLOCK_START + case.elapsed
    _cool(router.cooldown_cache, case.cooled_later)
    calls_before: Final = upstream.calls
    try:
        await _parity_request(router, case, use_async)
    except RouterRateLimitError as refusal:
        return (
            type(refusal).__name__,
            tuple(sorted(refusal.cooldown_list)),
            refusal.all_deployments_in_cooldown,
            refusal.cooldown_time,
            upstream.calls - calls_before,
        )
    except litellm.BadRequestError as refusal:
        return (type(refusal).__name__, (), None, None, upstream.calls - calls_before)
    finally:
        await asyncio.sleep(0)
        router.reset()
    return ("served", (), None, None, upstream.calls - calls_before)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _PARITY_CASES)
async def test_sync_and_async_paths_give_one_answer_when_no_deployment_can_serve(
    case: _ParityCase, parity_upstream: _ParityUpstream
):
    """The sync and async routing paths answer a request no deployment can serve from the same candidates and
    cooldowns with the same refusal: the cooling copies, whether every copy is cooling, the retry delay, the upstream
    calls made and the error class."""
    outcomes: Final = (
        await _parity_outcome(case, use_async=False, upstream=parity_upstream),
        await _parity_outcome(case, use_async=True, upstream=parity_upstream),
    )
    assert case.sync_expected is None or outcomes[0] != outcomes[1], _SELECTION_MEMBER_LANDED
    assert outcomes == (case.sync_expected or case.expected, case.expected)
