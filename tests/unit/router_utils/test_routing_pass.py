import dataclasses
import time
from typing import Final

import pytest

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.router_utils.routing_pass import (
    ROUTED_ATTEMPTS_KWARG,
    ROUTING_PASS_KWARG,
    RoutingPass,
    new_request_attempts,
)
from litellm.types.router import RouterGeneralSettings


class _PassReader(CustomLogger):
    def __init__(self, router: Router, cool_during_pass: str | None = None, replace_with: object = None) -> None:
        super().__init__()
        self.router: Final = router
        self.cool_during_pass: Final = cool_during_pass
        self.replace_with: Final = replace_with
        self.passes: list[object] = []

    async def async_filter_deployments(
        self, model, healthy_deployments, messages, request_kwargs=None, parent_otel_span=None
    ):
        self.passes.append((request_kwargs or {}).get(ROUTING_PASS_KWARG))
        if self.cool_during_pass is not None:
            self.router.cooldown_cache.add_deployment_to_cooldown(
                model_id=self.cool_during_pass,
                original_exception=Exception("late"),
                exception_status=500,
                cooldown_time=60,
            )
        if self.replace_with is not None and request_kwargs is not None:
            request_kwargs[ROUTING_PASS_KWARG] = self.replace_with
        return healthy_deployments


def _deployment(model_id: str, blocked: bool = False) -> dict[str, object]:
    return {
        "model_name": "pool",
        "litellm_params": {"model": "openai/gpt-4", "api_key": f"fake-{model_id}"},
        "model_info": {"id": model_id, **({"blocked": True} if blocked else {})},
    }


def _router() -> Router:
    return Router(
        model_list=[_deployment("a"), _deployment("b"), _deployment("c", blocked=True), _deployment("d")],
        router_general_settings=RouterGeneralSettings(pool_model_groups=("pool",)),
    )


def _pooled_request(**fields: object) -> dict[str, object]:
    """The kwargs a pooled request's pick carries: the router-created history its entry recorded"""
    return {"metadata": {}, ROUTED_ATTEMPTS_KWARG: new_request_attempts(), **fields}


@pytest.fixture
def callbacks(monkeypatch: pytest.MonkeyPatch):
    def install(*readers: _PassReader) -> None:
        monkeypatch.setattr(litellm, "callbacks", [*litellm.callbacks, *readers])

    return install


class _PassMutator(CustomLogger):
    """A callback that tries to empty the pass's offered set for the callbacks after it"""

    def __init__(self) -> None:
        super().__init__()
        self.refused: list[bool] = []

    async def async_filter_deployments(
        self, model, healthy_deployments, messages, request_kwargs=None, parent_otel_span=None
    ):
        routing_pass: Final = (request_kwargs or {}).get(ROUTING_PASS_KWARG)
        try:
            routing_pass.offered_ids = frozenset()  # pyright: ignore[reportAttributeAccessIssue]  # the write under test
        except dataclasses.FrozenInstanceError:
            self.refused.append(True)
        else:
            self.refused.append(False)
        return healthy_deployments


@pytest.mark.asyncio
async def test_a_callback_cannot_change_a_field_of_the_pass_the_next_callback_reads(callbacks):
    router: Final = _router()
    mutator: Final = _PassMutator()
    reader: Final = _PassReader(router)
    callbacks(mutator, reader)
    await router.async_get_available_deployment(model="pool", request_kwargs=_pooled_request())

    assert mutator.refused == [True]
    [routing_pass] = reader.passes
    assert getattr(routing_pass, "offered_ids", None) == frozenset({"a", "b", "d"})


@pytest.mark.asyncio
async def test_the_filter_callbacks_get_the_routers_own_view_of_the_pass(callbacks):
    router: Final = _router()
    router.cooldown_cache.add_deployment_to_cooldown(
        model_id="b", original_exception=Exception("429"), exception_status=429, cooldown_time=60
    )
    reader: Final = _PassReader(router)
    callbacks(reader)
    request_kwargs: Final = _pooled_request(
        metadata={"_routed_attempts": (("a", "pool", 429),)},
        _excluded_deployment_ids=["d"],
        _retry_skipped_deployment_ids=("a",),
        **{ROUTING_PASS_KWARG: "a value the caller sent"},
    )
    before: Final = time.time()
    await router.async_get_available_deployment(model="pool", request_kwargs=request_kwargs)
    after: Final = time.time()

    [routing_pass] = reader.passes
    assert isinstance(routing_pass, RoutingPass)
    assert routing_pass.eligible_ids == ("a", "b", "d")
    assert routing_pass.offered_ids == frozenset({"a", "d"})
    assert routing_pass.cooldown_ids == frozenset({"b"})
    assert before <= routing_pass.cooldown_read_at <= after
    assert routing_pass.excluded_ids == frozenset({"d"})
    assert routing_pass.retry_skipped_ids == frozenset({"a"})
    assert routing_pass.tried == (), "a caller's planted record became the request's history"
    assert ROUTING_PASS_KWARG not in request_kwargs


@pytest.mark.asyncio
async def test_every_callback_gets_the_passs_cooldown_read_and_not_a_later_one(callbacks):
    router: Final = _router()
    first: Final = _PassReader(router, cool_during_pass="a")
    second: Final = _PassReader(router)
    callbacks(first, second)
    await router.async_get_available_deployment(model="pool", request_kwargs=_pooled_request())

    assert [getattr(p, "cooldown_ids", None) for p in (*first.passes, *second.passes)] == [frozenset(), frozenset()]


@pytest.mark.asyncio
async def test_a_callback_that_replaces_the_pass_does_not_change_what_the_next_one_gets(callbacks):
    router: Final = _router()
    first: Final = _PassReader(router, replace_with="replaced by the first callback")
    second: Final = _PassReader(router)
    callbacks(first, second)
    await router.async_get_available_deployment(model="pool", request_kwargs=_pooled_request())

    [given_first] = first.passes
    [given_second] = second.passes
    assert isinstance(given_first, RoutingPass)
    assert given_second is given_first


@pytest.mark.asyncio
async def test_a_direct_dispatch_without_the_routers_record_hands_the_callbacks_none(callbacks):
    router: Final = _router()
    reader: Final = _PassReader(router)
    callbacks(reader)
    await router.async_callback_filter_deployments(
        model="pool",
        healthy_deployments=[_deployment("a")],
        messages=None,
        parent_otel_span=None,
        request_kwargs={ROUTING_PASS_KWARG: "a value the caller sent"},
    )

    assert reader.passes and not any(isinstance(handed, RoutingPass) for handed in reader.passes), reader.passes


@pytest.mark.asyncio
async def test_a_callers_record_never_reaches_a_callback_or_a_specific_deployment_call(callbacks):
    router: Final = _router()
    reader: Final = _PassReader(router)
    callbacks(reader)
    request_kwargs: Final = _pooled_request(**{ROUTING_PASS_KWARG: "a value the caller sent"})
    await router.async_get_available_deployment(
        model="openai/gpt-4", request_kwargs=request_kwargs, specific_deployment=True
    )
    assert ROUTING_PASS_KWARG not in request_kwargs
    assert all(isinstance(p, RoutingPass) for p in reader.passes)


@pytest.mark.asyncio
async def test_a_token_count_pick_carries_no_history_so_it_gets_no_pass(callbacks):
    """Only a pick for a pooled request, which carries its history, is the pool's. A standalone pick of a pooled
    group, a token count, runs the release's selection and hands the callbacks no RoutingPass"""
    router: Final = _router()
    reader: Final = _PassReader(router)
    callbacks(reader)
    picked: Final = await router.async_get_available_deployment(model="pool", request_kwargs={})

    assert reader.passes == [None], reader.passes
    assert picked["model_info"]["id"] in {"a", "b", "d"}
