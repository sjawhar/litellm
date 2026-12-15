"""
Tests for weighted-routing failover (router_settings.enable_weighted_failover).

When enabled and the routing strategy is "simple-shuffle", a retryable failure
on one deployment causes the request to re-pick a different deployment in the
SAME model group (weighted across the remaining deployments) before any
cross-group fallback runs.
"""

import asyncio
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Final, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import litellm
from litellm import Router
from litellm.exceptions import MidStreamFallbackError
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.utils import get_excluded_filtered_deployments


# ---------------------------------------------------------------------------
# Unit tests for get_excluded_filtered_deployments
# ---------------------------------------------------------------------------


def _make_dep(
    dep_id: str, weight: Optional[int] = None, model_name: str = "test-model", order: Optional[int] = None
) -> dict:
    params: dict = {"model": "gpt-4o", "api_key": "key"}
    if weight is not None:
        params["weight"] = weight
    if order is not None:
        params["order"] = order
    return {
        "model_name": model_name,
        "litellm_params": params,
        "model_info": {"id": dep_id},
    }


def _cool_down(router: Router, *deployment_ids: str) -> None:
    """Put deployments into real cooldown state so the weighted-failover candidate-scoped cooldown
    read sees them, rather than patching a specific cooldown function the predicate may no longer call."""
    for deployment_id in deployment_ids:
        router.cooldown_cache.add_deployment_to_cooldown(
            model_id=deployment_id,
            original_exception=litellm.RateLimitError(message="upstream 429", llm_provider="openai", model="gpt-4o"),
            exception_status=429,
            cooldown_time=60,
        )


class TestGetExcludedFilteredDeployments:
    def test_no_excluded_returns_all(self):
        deps = [_make_dep("a"), _make_dep("b")]
        result = get_excluded_filtered_deployments(deps, excluded_deployment_ids=None)
        assert len(result) == 2

    def test_empty_excluded_returns_all(self):
        deps = [_make_dep("a"), _make_dep("b")]
        result = get_excluded_filtered_deployments(deps, excluded_deployment_ids=[])
        assert len(result) == 2

    def test_drops_excluded(self):
        deps = [_make_dep("a"), _make_dep("b"), _make_dep("c")]
        result = get_excluded_filtered_deployments(deps, excluded_deployment_ids=["b"])
        ids = sorted(d["model_info"]["id"] for d in result)
        assert ids == ["a", "c"]

    def test_all_excluded_returns_empty(self):
        # When every healthy deployment has been excluded, the helper must
        # return an empty list so the caller raises its usual no-deployments
        # error. Returning the original list here would re-include the
        # just-failed deployment and let weighted failover re-pick it.
        deps = [_make_dep("a"), _make_dep("b")]
        result = get_excluded_filtered_deployments(deps, excluded_deployment_ids=["a", "b"])
        assert result == []

    def test_excluded_set_with_unknown_ids(self):
        deps = [_make_dep("a"), _make_dep("b")]
        result = get_excluded_filtered_deployments(deps, excluded_deployment_ids=["zzz"])
        assert len(result) == 2

    def test_handles_missing_model_info(self):
        deps = [
            {"model_name": "x", "litellm_params": {"model": "gpt-4o"}},  # no model_info
            _make_dep("b"),
        ]
        result = get_excluded_filtered_deployments(deps, excluded_deployment_ids=["b"])
        assert len(result) == 1


# ---------------------------------------------------------------------------
# Router helpers (router_code_coverage.py requires these names in a *router* test file)
# ---------------------------------------------------------------------------


def test_set_failed_deployment_id_on_exception():
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "key"},
                "model_info": {"id": "dep-a"},
            }
        ],
    )
    exc = Exception("fail")
    dep = _make_dep("dep-a")
    router._set_failed_deployment_id_on_exception(exc, dep)
    assert getattr(exc, "failed_deployment_id", None) == "dep-a"
    router._set_failed_deployment_id_on_exception(exc, _make_dep("dep-b"))
    assert exc.failed_deployment_id == "dep-a"


def test_stamp_failed_deployment_id_with_effective_model_info_prefers_kwargs():
    """kwargs["model_info"] (the dynamic client-side-credential id, when present) must win
    over the static deployment's model_info, so a bad-credential tenant's failures are
    attributed to their own dynamic deployment id, not the shared static one."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "key"},
                "model_info": {"id": "dep-a"},
            }
        ],
    )
    exc = Exception("fail")
    router._stamp_failed_deployment_id_with_effective_model_info(
        exc, _make_dep("dep-a"), {"model_info": {"id": "dynamic-dep"}}
    )
    assert exc.failed_deployment_id == "dynamic-dep"


def test_stamp_failed_deployment_id_with_effective_model_info_falls_back_to_deployment():
    """With no dynamic id in kwargs (the common, non-client-side-credential case), the
    static deployment's own model_info.id must still be stamped."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "key"},
                "model_info": {"id": "dep-a"},
            }
        ],
    )
    exc = Exception("fail")
    router._stamp_failed_deployment_id_with_effective_model_info(exc, _make_dep("dep-a"), {})
    assert exc.failed_deployment_id == "dep-a"


@pytest.mark.asyncio
async def test_ageneric_api_call_with_fallbacks_helper_stamps_failed_deployment_id():
    """_ageneric_api_call_with_fallbacks_helper must stamp failed_deployment_id on a
    failure, same as _completion/_acompletion, so callers identifying the failed
    deployment (cooldown, weighted failover) work for this call type too instead of
    depending on which metadata bucket ("metadata" vs "litellm_metadata") it uses."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "test-key"},
                "model_info": {"id": "dep-a"},
            }
        ],
    )

    async def _failing_original_function(**kwargs):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError) as exc_info:
        await router._ageneric_api_call_with_fallbacks_helper(
            model="test-model",
            original_generic_function=_failing_original_function,
        )

    assert getattr(exc_info.value, "failed_deployment_id", None) == "dep-a"


@pytest.mark.asyncio
async def test_ageneric_api_call_with_fallbacks_helper_stamps_dynamic_id_for_clientside_credentials():
    """A client-side-credential call (tenant-supplied api_key) generates a dynamic
    deployment id distinct from the shared static deployment. Stamping the static id
    instead would let one tenant's bad credentials cool down the deployment every
    other tenant sharing this config relies on."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "test-key"},
                "model_info": {"id": "dep-a"},
            }
        ],
    )

    async def _failing_original_function(**kwargs):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError) as exc_info:
        await router._ageneric_api_call_with_fallbacks_helper(
            model="test-model",
            original_generic_function=_failing_original_function,
            api_key="tenant-supplied-key",
            litellm_metadata={"model_group": "test-model"},
        )

    failed_deployment_id = getattr(exc_info.value, "failed_deployment_id", None)
    assert failed_deployment_id is not None
    assert failed_deployment_id != "dep-a"


@pytest.mark.asyncio
async def test_acompletion_stamps_dynamic_id_for_clientside_credentials():
    """Same bug as the generic-API-call helper above, but in the regular completion
    path: _acompletion's exception handlers must stamp the dynamic client-side-credential
    deployment id, not the shared static deployment's id."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "test-key"},
                "model_info": {"id": "dep-a"},
            }
        ],
    )

    with patch("litellm.acompletion", new_callable=AsyncMock, side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError) as exc_info:
            await router._acompletion(
                model="test-model",
                messages=[{"role": "user", "content": "Hello"}],
                api_key="tenant-supplied-key",
                metadata={"model_group": "test-model"},
            )

    failed_deployment_id = getattr(exc_info.value, "failed_deployment_id", None)
    assert failed_deployment_id is not None
    assert failed_deployment_id != "dep-a"


@pytest.mark.asyncio
async def test_acompletion_stamps_dynamic_id_for_clientside_credentials_on_timeout():
    """Same bug as the RuntimeError case above, but for the separate `except litellm.Timeout`
    branch in `_acompletion`: it has its own call to the stamping helper, so a fix that only
    covers the generic `except Exception` branch would leave a caller-supplied timeout
    (`litellm.Timeout` is what `x-litellm-timeout` maps to) stamping the shared static id."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "test-key"},
                "model_info": {"id": "dep-a"},
            }
        ],
    )

    timeout_exc = litellm.Timeout(message="boom", model="test-model", llm_provider="openai")
    with patch("litellm.acompletion", new_callable=AsyncMock, side_effect=timeout_exc):
        with pytest.raises(litellm.Timeout) as exc_info:
            await router._acompletion(
                model="test-model",
                messages=[{"role": "user", "content": "Hello"}],
                api_key="tenant-supplied-key",
                metadata={"model_group": "test-model"},
            )

    failed_deployment_id = getattr(exc_info.value, "failed_deployment_id", None)
    assert failed_deployment_id is not None
    assert failed_deployment_id != "dep-a"


def test_completion_stamps_dynamic_id_for_clientside_credentials():
    """Sync counterpart: _completion's exception handler must stamp the dynamic
    client-side-credential deployment id, not the shared static deployment's id."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "test-key"},
                "model_info": {"id": "dep-a"},
            }
        ],
    )

    with patch("litellm.completion", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError) as exc_info:
            router._completion(
                model="test-model",
                messages=[{"role": "user", "content": "Hello"}],
                api_key="tenant-supplied-key",
                metadata={"model_group": "test-model"},
            )

    failed_deployment_id = getattr(exc_info.value, "failed_deployment_id", None)
    assert failed_deployment_id is not None
    assert failed_deployment_id != "dep-a"


@pytest.mark.asyncio
async def test_maybe_run_weighted_failover_returns_none_without_failed_id():
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "key", "weight": 1},
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "key", "weight": 1},
                "model_info": {"id": "B"},
            },
        ],
        routing_strategy="simple-shuffle",
        enable_weighted_failover=True,
    )
    result = await router._maybe_run_weighted_failover(
        exception=Exception("fail"),
        original_model_group="test-model",
        all_deployments=[_make_dep("A"), _make_dep("B")],
        args=(),
        kwargs={"metadata": {}},
        input_kwargs={},
    )
    assert result is None


@pytest.mark.asyncio
async def test_maybe_run_weighted_failover_persists_excluded_ids_to_kwargs(monkeypatch):
    """Regression: writing to the metadata dict returned by `setdefault` must
    update the dict in `kwargs` itself so the next hop sees prior exclusions.
    Previously `setdefault(..., {}) or {}` returned a disconnected dict on the
    first hop, dropping `_failover_excluded_ids` writes.
    """
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "k", "weight": 1},
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "k", "weight": 1},
                "model_info": {"id": "B"},
            },
        ],
        routing_strategy="simple-shuffle",
        enable_weighted_failover=True,
    )

    async def _stub_run_async_fallback(*args, **kwargs):
        return "ok"

    monkeypatch.setattr("litellm.router.run_async_fallback", _stub_run_async_fallback)

    exc = Exception("fail")
    exc.failed_deployment_id = "A"
    kwargs: dict = {"metadata": {}}
    await router._maybe_run_weighted_failover(
        exception=exc,
        original_model_group="test-model",
        all_deployments=[_make_dep("A"), _make_dep("B")],
        args=(),
        kwargs=kwargs,
        input_kwargs={},
    )
    # The dict inside kwargs must reflect the write — proves `meta` was the
    # same object as kwargs["metadata"] (no disconnected copy).
    assert kwargs["metadata"].get("_failover_excluded_ids") == ("A",)


# ---------------------------------------------------------------------------
# Integration tests for weighted-failover end-to-end via Router
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_failover_when_flag_off():
    """Default behavior: a failure on the picked deployment surfaces to caller."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("region-A failed"),
                    "weight": 1,
                },
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "ok from B",
                    "weight": 0,  # weight=0 so A is always picked
                },
                "model_info": {"id": "B"},
            },
        ],
        routing_strategy="simple-shuffle",
        num_retries=0,
        # enable_weighted_failover defaults to False
    )

    with pytest.raises(litellm.InternalServerError):
        await router.acompletion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
        )


@pytest.mark.asyncio
async def test_failover_lands_on_other_deployment_when_flag_on():
    """Flag on: when A fails, request must succeed via B in the same call."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("region-A down"),
                    "weight": 1,  # always picked first (B has weight 0)
                },
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "ok from B",
                    "weight": 0,
                },
                "model_info": {"id": "B"},
            },
        ],
        routing_strategy="simple-shuffle",
        num_retries=0,
        enable_weighted_failover=True,
    )

    response = await router.acompletion(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert response._hidden_params["model_id"] == "B"


@pytest.mark.asyncio
async def test_failover_chain_three_deployments():
    """A and B fail, request succeeds on C."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("A down"),
                    "weight": 1_000_000,  # A always picked first
                },
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("B down"),
                    "weight": 1,  # picked when A is excluded
                },
                "model_info": {"id": "B"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "ok from C",
                    "weight": 0,
                },
                "model_info": {"id": "C"},
            },
        ],
        routing_strategy="simple-shuffle",
        num_retries=0,
        enable_weighted_failover=True,
    )

    response = await router.acompletion(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert response._hidden_params["model_id"] == "C"


@pytest.mark.asyncio
async def test_failover_exhausted_raises_original_error_class():
    """When ALL deployments fail, the request raises (does not hang)."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("A down"),
                    "weight": 1,
                },
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("B down"),
                    "weight": 1,
                },
                "model_info": {"id": "B"},
            },
        ],
        routing_strategy="simple-shuffle",
        num_retries=0,
        enable_weighted_failover=True,
    )

    with pytest.raises(litellm.InternalServerError):
        await router.acompletion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
        )


@pytest.mark.asyncio
async def test_failover_falls_through_to_external_fallback():
    """When all deployments in the group fail, external fallback still runs."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("A down"),
                    "weight": 1,
                },
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("B down"),
                    "weight": 1,
                },
                "model_info": {"id": "B"},
            },
            {
                "model_name": "fallback-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "ok from fallback",
                },
                "model_info": {"id": "fallback"},
            },
        ],
        routing_strategy="simple-shuffle",
        num_retries=0,
        enable_weighted_failover=True,
        fallbacks=[{"test-model": ["fallback-model"]}],
    )

    response = await router.acompletion(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert response._hidden_params["model_id"] == "fallback"


@pytest.mark.asyncio
async def test_weights_respected_when_all_healthy():
    """With both regions healthy, the picker should still honor configured
    weights — failover must not change the steady-state load shape."""
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "from A",
                    "weight": 80,
                },
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "from B",
                    "weight": 20,
                },
                "model_info": {"id": "B"},
            },
        ],
        routing_strategy="simple-shuffle",
        num_retries=0,
        enable_weighted_failover=True,
    )

    counts: Counter = Counter()
    for _ in range(1000):
        resp = await router.acompletion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
        )
        counts[resp._hidden_params["model_id"]] += 1

    # Expect ~80/20 split. Loose bounds to keep the test stable under CI load.
    assert counts["A"] > counts["B"] * 2  # A should heavily dominate
    assert counts["B"] > 50  # but B should still get a meaningful share


@pytest.mark.asyncio
async def test_failover_skipped_for_non_simple_shuffle():
    """Weighted failover is only wired up for `simple-shuffle`. With another
    strategy, a failure on the picked deployment must NOT silently retry the
    other deployment in the same group. Both deployments fail here to keep the
    test deterministic regardless of which one the strategy picks first.
    """
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("A down"),
                },
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("B down"),
                },
                "model_info": {"id": "B"},
            },
        ],
        routing_strategy="latency-based-routing",
        num_retries=0,
        enable_weighted_failover=True,
    )

    with pytest.raises(litellm.InternalServerError):
        await router.acompletion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
        )


@pytest.mark.asyncio
async def test_failover_skipped_for_context_window_error():
    """ContextWindowExceededError must NOT trigger weighted failover —
    it has its own dedicated fallback path. Uses the router's built-in
    `mock_testing_context_fallbacks` to deterministically raise the right
    exception class.
    """
    import litellm

    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "ok from A",
                    "weight": 1,
                },
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "ok from B",
                    "weight": 1,
                },
                "model_info": {"id": "B"},
            },
        ],
        routing_strategy="simple-shuffle",
        num_retries=0,
        enable_weighted_failover=True,
    )

    with pytest.raises(litellm.ContextWindowExceededError):
        await router.acompletion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            mock_testing_context_fallbacks=True,
        )


@pytest.mark.asyncio
async def test_user_config_two_region_failover():
    """Mirrors the user's actual proxy_server_config.yaml shape: two Azure
    regions weighted 50/50, num_retries=0. With the flag on, a failure in
    one region is recovered by the other in the same request."""
    router = Router(
        model_list=[
            {
                "model_name": "gpt-5.4-mini",
                "litellm_params": {
                    "model": "azure/deployment-eastus2",
                    "api_key": "bad",
                    "api_base": "https://eastus2.example",
                    "mock_response": Exception("eastus2 5xx"),
                    "weight": 50,
                },
                "model_info": {"id": "eastus2"},
            },
            {
                "model_name": "gpt-5.4-mini",
                "litellm_params": {
                    "model": "azure/deployment-northcentralus",
                    "api_key": "good",
                    "api_base": "https://northcentralus.example",
                    "mock_response": "ok from northcentralus",
                    "weight": 50,
                },
                "model_info": {"id": "northcentralus"},
            },
        ],
        routing_strategy="simple-shuffle",
        cooldown_time=120,
        num_retries=0,
        enable_pre_call_checks=True,
        disable_cooldowns=False,
        allowed_fails=5,
        enable_weighted_failover=True,
    )

    # Force eastus2 to be picked first by leaving its weight intact and
    # asserting we always end up on northcentralus when eastus2 errors.
    # Run several requests and ensure we never see an unhandled failure.
    successes = Counter()
    for _ in range(20):
        resp = await router.acompletion(
            model="gpt-5.4-mini",
            messages=[{"role": "user", "content": "hi"}],
        )
        successes[resp._hidden_params["model_id"]] += 1

    # With one region permanently failing, every request must land on the
    # other region (either directly because it was picked first, or via
    # failover because eastus2 was picked first).
    assert successes["northcentralus"] == 20
    assert successes["eastus2"] == 0


# ---------------------------------------------------------------------------
# Tests for healthy-deployment-only check in _maybe_run_weighted_failover
# (Issue: weighted failover checked all deployments, not just healthy ones)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_maybe_run_weighted_failover_skips_when_remaining_all_in_cooldown(
    monkeypatch,
):
    """When every non-excluded deployment is in cooldown, _maybe_run_weighted_failover
    must return None immediately without invoking run_async_fallback.

    Previously the check was against all_deployments (including cooldown ones), so
    run_async_fallback would be called unnecessarily and would raise RouterRateLimitError.
    """
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "k", "weight": 1},
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "k", "weight": 1},
                "model_info": {"id": "B"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "k", "weight": 1},
                "model_info": {"id": "C"},
            },
        ],
        routing_strategy="simple-shuffle",
        enable_weighted_failover=True,
    )

    # A just failed; B and C are both in cooldown.
    exc = Exception("A down")
    exc.failed_deployment_id = "A"
    _cool_down(router, "B", "C")

    run_async_fallback_called = False

    async def _should_not_be_called(*args, **kwargs):
        nonlocal run_async_fallback_called
        run_async_fallback_called = True
        return "should not reach here"

    monkeypatch.setattr("litellm.router.run_async_fallback", _should_not_be_called)

    result = await router._maybe_run_weighted_failover(
        exception=exc,
        original_model_group="test-model",
        all_deployments=[_make_dep("A"), _make_dep("B"), _make_dep("C")],
        args=(),
        kwargs={"metadata": {}},
        input_kwargs={},
    )

    assert result is None, "Should return None when all remaining deployments are in cooldown"
    assert not run_async_fallback_called, "run_async_fallback must NOT be called when no healthy deployments remain"


@pytest.mark.asyncio
async def test_maybe_run_weighted_failover_proceeds_when_one_healthy_remains(
    monkeypatch,
):
    """When at least one non-excluded deployment is healthy (not in cooldown),
    _maybe_run_weighted_failover should still invoke run_async_fallback normally.
    """
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "k", "weight": 1},
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "k", "weight": 1},
                "model_info": {"id": "B"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {"model": "gpt-4o", "api_key": "k", "weight": 1},
                "model_info": {"id": "C"},
            },
        ],
        routing_strategy="simple-shuffle",
        enable_weighted_failover=True,
    )

    # A just failed; B is in cooldown; C is healthy.
    exc = Exception("A down")
    exc.failed_deployment_id = "A"
    _cool_down(router, "B")

    run_async_fallback_called = False

    async def _stub_run_async_fallback(*args, **kwargs):
        nonlocal run_async_fallback_called
        run_async_fallback_called = True
        return "ok from C"

    monkeypatch.setattr("litellm.router.run_async_fallback", _stub_run_async_fallback)

    result = await router._maybe_run_weighted_failover(
        exception=exc,
        original_model_group="test-model",
        all_deployments=[_make_dep("A"), _make_dep("B"), _make_dep("C")],
        args=(),
        kwargs={"metadata": {}},
        input_kwargs={},
    )

    assert result == "ok from C"
    assert run_async_fallback_called, "run_async_fallback must be called when a healthy deployment remains"


@pytest.mark.asyncio
async def test_failover_falls_through_to_external_fallback_when_remaining_in_cooldown():
    """End-to-end: when the only non-failed deployments are in cooldown,
    weighted failover must fall through to the configured cross-group fallback.

    Without the fix the _maybe_run_weighted_failover would invoke run_async_fallback
    unnecessarily (because it counted cooldown deployments as "remaining"), get back
    RouterRateLimitError, return None, and reach the same fallback path — but only
    incidentally. With the fix the early-exit path is taken directly.
    """
    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("A down"),
                    "weight": 1_000_000,  # always picked first
                },
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": Exception("B down"),
                    "weight": 1,
                },
                "model_info": {"id": "B"},
            },
            {
                "model_name": "fallback-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "ok from fallback",
                },
                "model_info": {"id": "fallback"},
            },
        ],
        routing_strategy="simple-shuffle",
        num_retries=0,
        enable_weighted_failover=True,
        fallbacks=[{"test-model": ["fallback-model"]}],
    )

    # Put B in cooldown so weighted failover can't use it after A fails.
    _cool_down(router, "B")
    response = await router.acompletion(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
    )

    assert response._hidden_params["model_id"] == "fallback"


_Call = tuple[str, object]


def _fails_on(calls: list[_Call], refuses: Callable[[str, Mapping[str, object]], bool]):
    async def fake_acompletion(**kwargs):
        deployment_id: Final = kwargs["model_info"]["id"]
        calls.append((deployment_id, kwargs.get("temperature")))
        if refuses(deployment_id, kwargs):
            raise litellm.InternalServerError(message=f"{deployment_id} is down", model="gpt-4o", llm_provider="openai")
        return litellm.ModelResponse(model="gpt-4o")

    return fake_acompletion


def _failing(*deployment_ids: str) -> Callable[[str, Mapping[str, object]], bool]:
    return lambda deployment_id, _kwargs: deployment_id in deployment_ids


async def _one_request(router: Router, fake_acompletion: Callable, **request: object) -> str:
    with patch("litellm.acompletion", new=fake_acompletion):
        try:
            response: Final = await router.acompletion(
                model="test-model", messages=[{"role": "user", "content": "original"}], **request
            )
        except litellm.InternalServerError as error:
            return f"raised {error}"
    return f"served by {response._hidden_params['model_id']}"


def _pool_with_a_fallback_group(**router_settings: object) -> Router:
    return Router(
        model_list=[
            _make_dep("A", weight=1),
            _make_dep("B", weight=0),
            _make_dep("fallback", model_name="fallback-model"),
        ],
        num_retries=0,
        enable_weighted_failover=True,
        **router_settings,
    )


_EVERY_FALLBACK_SOURCE: Final = pytest.mark.parametrize(
    ("router_settings", "request_settings"),
    [({"fallbacks": [{"test-model": ["fallback-model"]}]}, {}), ({}, {"fallbacks": ["fallback-model"]})],
    ids=["router-fallbacks", "caller-fallbacks"],
)


@pytest.mark.asyncio
@_EVERY_FALLBACK_SOURCE
async def test_failover_and_the_fallbacks_after_it_walk_a_failing_fallback_group_once(
    router_settings: dict, request_settings: dict
):
    calls: Final[list[_Call]] = []

    outcome: Final = await _one_request(
        _pool_with_a_fallback_group(**router_settings),
        _fails_on(calls, _failing("A", "B", "fallback")),
        **request_settings,
    )

    assert [deployment_id for deployment_id, _ in calls] == ["A", "B", "fallback"]
    assert outcome.startswith("raised litellm.InternalServerError: A is down")
    assert "Fallback to fallback-model also failed: litellm.InternalServerError: fallback is down" in outcome


@pytest.mark.asyncio
@_EVERY_FALLBACK_SOURCE
async def test_failover_and_the_fallbacks_after_it_call_a_serving_fallback_group_once(
    router_settings: dict, request_settings: dict
):
    calls: Final[list[_Call]] = []

    outcome: Final = await _one_request(
        _pool_with_a_fallback_group(**router_settings), _fails_on(calls, _failing("A", "B")), **request_settings
    )

    assert [deployment_id for deployment_id, _ in calls] == ["A", "B", "fallback"]
    assert outcome == "served by fallback"


@pytest.mark.asyncio
@_EVERY_FALLBACK_SOURCE
async def test_failover_that_serves_makes_no_fallback_call(router_settings: dict, request_settings: dict):
    calls: Final[list[_Call]] = []

    outcome: Final = await _one_request(
        _pool_with_a_fallback_group(**router_settings), _fails_on(calls, _failing("A")), **request_settings
    )

    assert [deployment_id for deployment_id, _ in calls] == ["A", "B"]
    assert outcome == "served by B"


@pytest.mark.asyncio
@_EVERY_FALLBACK_SOURCE
async def test_fallback_group_still_runs_once_when_failover_has_no_deployment_left(
    router_settings: dict, request_settings: dict
):
    router: Final = _pool_with_a_fallback_group(**router_settings)
    _cool_down(router, "B")
    calls: Final[list[_Call]] = []

    outcome: Final = await _one_request(router, _fails_on(calls, _failing("A")), **request_settings)

    assert [deployment_id for deployment_id, _ in calls] == ["A", "fallback"]
    assert outcome == "served by fallback"


@pytest.mark.asyncio
async def test_fallback_group_runs_from_the_outer_level_when_the_failover_hop_spent_the_fallback_depth():
    calls: Final[list[_Call]] = []

    outcome: Final = await _one_request(
        _pool_with_a_fallback_group(fallbacks=[{"test-model": ["fallback-model"]}], max_fallbacks=1),
        _fails_on(calls, _failing("A", "B")),
    )

    assert [deployment_id for deployment_id, _ in calls] == ["A", "B", "fallback"]
    assert outcome == "served by fallback"


@pytest.mark.asyncio
async def test_fallback_after_the_failover_hop_is_not_held_to_the_hops_excluded_deployment():
    calls: Final[list[_Call]] = []

    def refuses(deployment_id: str, kwargs: Mapping[str, object]) -> bool:
        return deployment_id == "B" or kwargs.get("temperature") is None

    outcome: Final = await _one_request(
        _pool_with_a_fallback_group(),
        _fails_on(calls, refuses),
        fallbacks=[{"model": "test-model", "temperature": 0.5}],
    )

    assert calls == [("A", None), ("B", None), ("A", 0.5)]
    assert outcome == "served by A"


@pytest.mark.asyncio
@pytest.mark.parametrize("special_error", [litellm.ContextWindowExceededError, litellm.ContentPolicyViolationError])
@pytest.mark.parametrize(
    ("override_target", "expected_override_calls"),
    [
        ("backup", [("H", "overridden"), ("J", "overridden")]),
        ("intermediate", [("K", "overridden"), ("H", "overridden")]),
    ],
    ids=["override-names-the-fallback-group", "override-reaches-the-fallback-group-downstream"],
)
async def test_outer_fallback_with_the_original_messages_runs_after_the_hop_tried_its_group_with_other_messages(
    special_error: type[Exception], override_target: str, expected_override_calls: list[tuple[str, str]]
):
    special_fallbacks_setting: Final = (
        "context_window_fallbacks"
        if special_error is litellm.ContextWindowExceededError
        else "content_policy_fallbacks"
    )
    router: Final = Router(
        model_list=[
            _make_dep("A", weight=1),
            _make_dep("B", weight=0),
            _make_dep("H", model_name="backup"),
            _make_dep("K", model_name="intermediate"),
            _make_dep("J", model_name="dead-end"),
        ],
        fallbacks=[
            {"test-model": ["backup"]},
            {override_target: ["dead-end" if override_target == "backup" else "backup"]},
        ],
        num_retries=0,
        enable_weighted_failover=True,
        disable_cooldowns=True,
        **{
            special_fallbacks_setting: [
                {"test-model": [{"model": override_target, "messages": [{"role": "user", "content": "overridden"}]}]}
            ]
        },
    )
    calls: Final[list[tuple[str, str]]] = []

    async def fake_acompletion(**kwargs):
        deployment_id: Final = kwargs["model_info"]["id"]
        content: Final = kwargs["messages"][0]["content"]
        calls.append((deployment_id, content))
        if deployment_id == "B":
            raise special_error(message="B refuses", model="gpt-4o", llm_provider="openai")
        if deployment_id != "H" or content != "original":
            raise litellm.InternalServerError(message=f"{deployment_id} is down", model="gpt-4o", llm_provider="openai")
        return litellm.ModelResponse(model="gpt-4o")

    outcome: Final = await _one_request(router, fake_acompletion)

    assert calls == [("A", "original"), ("B", "original"), *expected_override_calls, ("H", "original")]
    assert outcome == "served by H"


@pytest.mark.asyncio
async def test_outer_fallback_with_the_original_messages_runs_after_a_sibling_entry_inherited_other_messages():
    router: Final = Router(
        model_list=[
            _make_dep("A", weight=1),
            _make_dep("B", weight=0),
            _make_dep("H", model_name="backup"),
            _make_dep("K", model_name="intermediate"),
        ],
        fallbacks=[{"test-model": ["backup"]}],
        context_window_fallbacks=[
            {
                "test-model": [
                    {"model": "intermediate", "messages": [{"role": "user", "content": "overridden"}]},
                    "backup",
                ]
            }
        ],
        num_retries=0,
        enable_weighted_failover=True,
        disable_cooldowns=True,
    )
    calls: Final[list[tuple[str, str]]] = []

    async def fake_acompletion(**kwargs):
        deployment_id: Final = kwargs["model_info"]["id"]
        content: Final = kwargs["messages"][0]["content"]
        calls.append((deployment_id, content))
        if deployment_id == "B":
            raise litellm.ContextWindowExceededError(message="B refuses", model="gpt-4o", llm_provider="openai")
        if deployment_id != "H" or content != "original":
            raise litellm.InternalServerError(message=f"{deployment_id} is down", model="gpt-4o", llm_provider="openai")
        return litellm.ModelResponse(model="gpt-4o")

    outcome: Final = await _one_request(router, fake_acompletion)

    assert calls == [
        ("A", "original"),
        ("B", "original"),
        ("K", "overridden"),
        ("H", "overridden"),
        ("H", "original"),
    ]
    assert outcome == "served by H"


_OVERRIDDEN_ENTRY: Final = {"model": "backup", "messages": [{"role": "user", "content": "overridden"}]}


async def _calls_with_messages(router: Router, refuses: Callable[[str, str], Exception | None], **request: object):
    calls: Final[list[tuple[str, str]]] = []

    async def fake_acompletion(**kwargs):
        deployment_id: Final = kwargs["model_info"]["id"]
        content: Final = kwargs["messages"][0]["content"]
        calls.append((deployment_id, content))
        refusal: Final = refuses(deployment_id, content)
        if refusal is not None:
            raise refusal
        return litellm.ModelResponse(model="gpt-4o")

    outcome: Final = await _one_request(router, fake_acompletion, **request)
    return calls, outcome


def _down(deployment_id: str, content: str) -> Exception:
    return litellm.InternalServerError(message=f"{deployment_id} is down", model="gpt-4o", llm_provider="openai")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_fallbacks", "request_settings", "expected_after_b"),
    [
        (None, {"fallbacks": [_OVERRIDDEN_ENTRY]}, [("H", "overridden")]),
        ([{"test-model": [_OVERRIDDEN_ENTRY]}], {}, [("H", "overridden")]),
        (
            [{"test-model": [_OVERRIDDEN_ENTRY]}, {"backup": ["intermediate"]}, {"intermediate": [_OVERRIDDEN_ENTRY]}],
            {},
            [("H", "overridden"), ("K", "overridden")],
        ),
    ],
    ids=["caller-list", "router-list", "router-list-with-a-cycle"],
)
async def test_failover_and_the_fallbacks_after_it_send_an_identical_changed_request_once(
    router_fallbacks: Optional[list[dict]], request_settings: dict, expected_after_b: list[tuple[str, str]]
):
    router: Final = Router(
        model_list=[
            _make_dep("A", weight=1),
            _make_dep("B", weight=0),
            _make_dep("H", model_name="backup"),
            _make_dep("K", model_name="intermediate"),
        ],
        num_retries=0,
        max_fallbacks=8,
        enable_weighted_failover=True,
        disable_cooldowns=True,
        **({} if router_fallbacks is None else {"fallbacks": router_fallbacks}),
    )

    calls, outcome = await _calls_with_messages(router, _down, **request_settings)

    assert calls == [("A", "original"), ("B", "original"), *expected_after_b]
    assert outcome.startswith("raised litellm.InternalServerError: A is down")


@pytest.mark.asyncio
@pytest.mark.parametrize("second_order_level", [False, True], ids=["one-order-level", "two-order-levels"])
async def test_a_changed_request_reaches_a_group_already_tried_with_the_original_request(second_order_level: bool):
    router: Final = Router(
        model_list=[
            _make_dep("A", weight=1),
            _make_dep("B", weight=0),
            _make_dep("H", model_name="backup"),
            _make_dep("K", model_name="intermediate", order=1),
            *([_make_dep("L", model_name="intermediate", order=2)] if second_order_level else []),
        ],
        context_window_fallbacks=[{"test-model": ["backup"]}],
        fallbacks=[
            {"test-model": [{"model": "intermediate", "messages": [{"role": "user", "content": "overridden"}]}]},
            {"intermediate": ["backup"]},
        ],
        num_retries=0,
        max_fallbacks=8,
        enable_weighted_failover=True,
        disable_cooldowns=True,
    )

    def refuses(deployment_id: str, content: str) -> Exception | None:
        if deployment_id == "B":
            return litellm.ContextWindowExceededError(message="B refuses", model="gpt-4o", llm_provider="openai")
        return None if (deployment_id, content) == ("H", "overridden") else _down(deployment_id, content)

    calls, outcome = await _calls_with_messages(router, refuses)

    assert calls == [
        ("A", "original"),
        ("B", "original"),
        ("H", "original"),
        ("K", "overridden"),
        *([("L", "overridden")] if second_order_level else []),
        ("H", "overridden"),
    ]
    assert outcome == "served by H"


@pytest.mark.asyncio
async def test_a_silent_experiment_on_the_failover_hop_walks_its_own_copy_of_the_record():
    mirrored_fallback_called: Final = asyncio.Event()
    calls: Final[list[str]] = []

    async def fake_acompletion(**kwargs):
        deployment_id: Final = kwargs["model_info"]["id"]
        calls.append(deployment_id)
        if deployment_id == "fallback":
            mirrored_fallback_called.set()
            return litellm.ModelResponse(model="gpt-4o")
        if deployment_id == "B":
            await asyncio.wait_for(mirrored_fallback_called.wait(), timeout=10)
        raise litellm.InternalServerError(message=f"{deployment_id} is down", model="gpt-4o", llm_provider="openai")

    mirroring_b: Final = _make_dep("B", weight=0)
    router: Final = Router(
        model_list=[
            _make_dep("A", weight=1),
            {**mirroring_b, "litellm_params": {**mirroring_b["litellm_params"], "silent_model": "silent-model"}},
            _make_dep("S", model_name="silent-model"),
            _make_dep("fallback", model_name="fallback-model"),
        ],
        num_retries=0,
        enable_weighted_failover=True,
        fallbacks=[{"test-model": ["fallback-model"]}, {"silent-model": ["fallback-model"]}],
    )

    outcome: Final = await _one_request(router, fake_acompletion)

    assert calls == ["A", "B", "S", "fallback", "fallback"]
    assert outcome == "served by fallback"


_OVERRIDDEN_MESSAGES: Final = [{"role": "user", "content": "overridden"}]
_ORIGINAL_BACKUP_ENTRY: Final = {"model": "backup", "messages": [{"role": "user", "content": "original"}]}
_OVERRIDDEN_INTERMEDIATE_ENTRY: Final = {"model": "intermediate", "messages": _OVERRIDDEN_MESSAGES}


def _b_overflows_and_only_serves(serving: tuple[str, str] | None) -> Callable[[str, str], Exception | None]:
    def refuses(deployment_id: str, content: str) -> Exception | None:
        if deployment_id == "B":
            return litellm.ContextWindowExceededError(message="B refuses", model="gpt-4o", llm_provider="openai")
        return None if (deployment_id, content) == serving else _down(deployment_id, content)

    return refuses


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context_window_group", "expected_context_window_call"),
    [("backup", ("H", "overridden")), ("other", ("J", "overridden"))],
    ids=["same-group", "different-group-control"],
)
async def test_a_budget_skipped_entry_does_not_change_the_attempt_after_it(
    context_window_group: str, expected_context_window_call: tuple[str, str]
):
    async def within_budget(*, model: str, **_: object) -> bool:
        return model != "intermediate"

    router: Final = Router(
        model_list=[
            _make_dep("A", weight=1),
            _make_dep("B", weight=0),
            _make_dep("H", model_name="backup"),
            _make_dep("K", model_name="intermediate"),
            _make_dep("J", model_name="other"),
        ],
        context_window_fallbacks=[{"test-model": [{"model": context_window_group, "messages": _OVERRIDDEN_MESSAGES}]}],
        fallbacks=[{"test-model": [_OVERRIDDEN_INTERMEDIATE_ENTRY, "backup"]}],
        fallback_budget_check=within_budget,
        num_retries=0,
        max_fallbacks=2,
        enable_weighted_failover=True,
        disable_cooldowns=True,
    )

    calls, outcome = await _calls_with_messages(router, _b_overflows_and_only_serves(("H", "original")))

    assert calls == [("A", "original"), ("B", "original"), expected_context_window_call, ("H", "original")]
    assert outcome == "served by H"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outer_entry",
    [{"messages": _OVERRIDDEN_MESSAGES}, {"model": "test-model", "messages": _OVERRIDDEN_MESSAGES}],
    ids=["implicit-group", "explicit-group-control"],
)
async def test_a_parameter_only_entry_is_keyed_by_the_group_it_runs_on(outer_entry: dict):
    router: Final = Router(
        model_list=[_make_dep("A", weight=1), _make_dep("B", weight=0), _make_dep("K", model_name="intermediate")],
        context_window_fallbacks=[{"test-model": ["intermediate"]}],
        fallbacks=[{"test-model": [outer_entry]}, {"intermediate": [{"messages": _OVERRIDDEN_MESSAGES}]}],
        num_retries=0,
        max_fallbacks=3,
        enable_weighted_failover=True,
        disable_cooldowns=True,
    )

    def refuses(deployment_id: str, content: str) -> Exception | None:
        if (deployment_id, content) == ("B", "original"):
            return litellm.ContextWindowExceededError(message="B refuses", model="gpt-4o", llm_provider="openai")
        return None if (deployment_id, content) == ("A", "overridden") else _down(deployment_id, content)

    calls, outcome = await _calls_with_messages(router, refuses)

    assert calls == [
        ("A", "original"),
        ("B", "original"),
        ("K", "original"),
        ("K", "overridden"),
        ("A", "overridden"),
    ]
    assert outcome == "served by A"


def _router_with_a_context_window_fallback(first: object, regular: list[object], *deployments: dict) -> Router:
    return Router(
        model_list=[
            _make_dep("A", weight=1),
            _make_dep("B", weight=0),
            _make_dep("H", model_name="backup"),
            _make_dep("K", model_name="intermediate", order=1),
            *deployments,
        ],
        context_window_fallbacks=[{"test-model": [first]}],
        fallbacks=[{"test-model": regular}, {"intermediate": [_ORIGINAL_BACKUP_ENTRY]}],
        num_retries=0,
        max_fallbacks=2,
        enable_weighted_failover=True,
        disable_cooldowns=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "regular", "deployments", "expected_after_b"),
    [
        ("backup", ["backup"], (), [("H", "original")]),
        ("backup", [_ORIGINAL_BACKUP_ENTRY], (), [("H", "original")]),
        ("backup", [_OVERRIDDEN_INTERMEDIATE_ENTRY], (), [("H", "original"), ("K", "overridden")]),
        (
            "backup",
            [_OVERRIDDEN_INTERMEDIATE_ENTRY],
            (_make_dep("L", model_name="intermediate", order=2),),
            [("H", "original"), ("K", "overridden"), ("L", "overridden")],
        ),
        (
            {"model": "backup", "messages": _OVERRIDDEN_MESSAGES, "temperature": 0.5},
            [{"temperature": 0.5, "messages": [{"content": "overridden", "role": "user"}], "model": "backup"}],
            (),
            [("H", "overridden")],
        ),
    ],
    ids=[
        "bare-name-control",
        "entry-restates-the-original",
        "nested-entry-restores-the-original",
        "order-level-entry-restores-the-original",
        "reordered-keys-control",
    ],
)
async def test_an_effectively_identical_request_is_sent_once(
    first: object, regular: list[object], deployments: tuple[dict, ...], expected_after_b: list[tuple[str, str]]
):
    calls, outcome = await _calls_with_messages(
        _router_with_a_context_window_fallback(first, regular, *deployments), _b_overflows_and_only_serves(None)
    )

    assert calls == [("A", "original"), ("B", "original"), *expected_after_b]
    assert outcome.startswith("raised litellm.InternalServerError: A is down")


class _StreamFailingBeforeItsFirstChunk(CustomStreamWrapper):
    def __init__(self, deployment_id: str) -> None:
        super().__init__(
            completion_stream=object(), model="gpt-4o", custom_llm_provider="openai", logging_obj=MagicMock()
        )
        self.deployment_id = deployment_id

    def __aiter__(self) -> "_StreamFailingBeforeItsFirstChunk":
        return self

    async def __anext__(self) -> litellm.ModelResponseStream:
        error: Final = MidStreamFallbackError(
            message=f"{self.deployment_id} is down",
            model="gpt-4o",
            llm_provider="openai",
            is_pre_first_chunk=True,
            original_exception=_down(self.deployment_id, "original"),
        )
        error.failed_deployment_id = self.deployment_id
        raise error


@pytest.mark.asyncio
async def test_an_effectively_identical_request_is_sent_once_after_a_stream_fails_before_its_first_chunk():
    router: Final = _router_with_a_context_window_fallback("backup", [_ORIGINAL_BACKUP_ENTRY])
    refuses: Final = _b_overflows_and_only_serves(None)
    calls: Final[list[tuple[str, str]]] = []

    async def fake_acompletion(**kwargs):
        deployment_id: Final = kwargs["model_info"]["id"]
        content: Final = kwargs["messages"][0]["content"]
        calls.append((deployment_id, content))
        if deployment_id == "A":
            return _StreamFailingBeforeItsFirstChunk(deployment_id)
        raise refuses(deployment_id, content)

    with patch("litellm.acompletion", new=fake_acompletion):
        stream: Final = await router.acompletion(
            model="test-model", messages=[{"role": "user", "content": "original"}], stream=True
        )
        with pytest.raises(litellm.InternalServerError, match="A is down"):
            _ = [chunk async for chunk in stream]

    assert calls == [("A", "original"), ("B", "original"), ("H", "original")]


@pytest.mark.asyncio
async def test_request_params_changed_at_two_levels_key_the_attempt_by_both():
    router: Final = Router(
        model_list=[
            _make_dep("A", weight=1),
            _make_dep("B", weight=0),
            _make_dep("fallback", model_name="fallback-model"),
            _make_dep("K", model_name="k-model"),
        ],
        fallbacks=[
            {"test-model": [{"model": "fallback-model", "temperature": 0.5}, {"model": "k-model", "top_p": 0.9}]}
        ],
        context_window_fallbacks=[{"test-model": [{"model": "k-model", "top_p": 0.9}]}],
        num_retries=0,
        enable_weighted_failover=True,
        disable_cooldowns=True,
    )
    calls: Final[list[tuple[str, object, object]]] = []

    async def fake_acompletion(**kwargs):
        deployment_id: Final = kwargs["model_info"]["id"]
        temperature: Final = kwargs.get("temperature")
        calls.append((deployment_id, temperature, kwargs.get("top_p")))
        if deployment_id == "B":
            raise litellm.ContextWindowExceededError(message="B refuses", model="gpt-4o", llm_provider="openai")
        if deployment_id != "K" or temperature is None:
            raise _down(deployment_id, "original")
        return litellm.ModelResponse(model="gpt-4o")

    outcome: Final = await _one_request(router, fake_acompletion)

    assert calls == [("A", None, None), ("B", None, None), ("K", None, 0.9), ("fallback", 0.5, 0.9), ("K", 0.5, 0.9)]
    assert outcome == "served by K"


@pytest.mark.asyncio
async def test_an_entry_after_a_skipped_entry_is_keyed_by_the_request_it_sends():
    router: Final = Router(
        model_list=[
            _make_dep("A", weight=1),
            _make_dep("B", weight=0),
            _make_dep("fallback", model_name="fallback-model"),
            _make_dep("K", model_name="k-model"),
        ],
        num_retries=0,
        enable_weighted_failover=True,
        disable_cooldowns=True,
    )
    calls: Final[list[_Call]] = []

    def refuses(deployment_id: str, kwargs: Mapping[str, object]) -> bool:
        return deployment_id in ("A", "B", "fallback") or kwargs.get("temperature") == 0.5

    outcome: Final = await _one_request(
        router,
        _fails_on(calls, refuses),
        fallbacks=[{"model": "fallback-model", "temperature": 0.5}, {"model": "k-model"}],
    )

    assert calls == [("A", None), ("B", None), ("fallback", 0.5), ("K", 0.5), ("K", None)]
    assert outcome == "served by K"
