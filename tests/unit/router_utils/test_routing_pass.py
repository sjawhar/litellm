from typing import Final

import pytest

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.router_utils.routing_pass import (
    POOL_ATTEMPTS_KWARG,
    ROUTING_PASS_KWARG,
    RoutingPass,
    TriedAttempt,
    is_pooled_route,
)
from litellm.types.router import RouterGeneralSettings


class _PassReader(CustomLogger):
    def __init__(self, replace_with: object = None) -> None:
        super().__init__()
        self.replace_with: Final = replace_with
        self.passes: list[object] = []

    async def async_filter_deployments(
        self, model, healthy_deployments, messages, request_kwargs=None, parent_otel_span=None
    ):
        self.passes.append((request_kwargs or {}).get(ROUTING_PASS_KWARG))
        if self.replace_with is not None and request_kwargs is not None:
            request_kwargs[ROUTING_PASS_KWARG] = self.replace_with
        return healthy_deployments


def _deployment(group: str, model_id: str) -> dict[str, object]:
    return {
        "model_name": group,
        "litellm_params": {"model": "openai/gpt-4", "api_key": f"fake-{model_id}"},
        "model_info": {"id": model_id},
    }


def _router() -> Router:
    return Router(
        model_list=[_deployment("pool", "a"), _deployment("pool", "b"), _deployment("plain", "p")],
        router_general_settings=RouterGeneralSettings(pool_model_groups=("pool",)),
    )


@pytest.fixture
def callbacks(monkeypatch: pytest.MonkeyPatch):
    def install(*readers: _PassReader) -> None:
        monkeypatch.setattr(litellm, "callbacks", [*litellm.callbacks, *readers])

    return install


@pytest.mark.asyncio
async def test_a_token_count_pick_of_a_pooled_group_hands_the_pin_a_pass_with_no_history(callbacks):
    """A pick outside any inference request, such as a token count, of a pooled group is a pooled route's pick: the
    pin gets the router's pass, and it carries no history because no attempt of a request has failed"""
    router: Final = _router()
    reader: Final = _PassReader()
    callbacks(reader)
    picked: Final = await router.async_get_available_deployment(model="pool", request_kwargs={})
    assert picked["model_info"]["id"] in {"a", "b"}
    assert reader.passes == [RoutingPass(tried=())]
    router.discard()


@pytest.mark.asyncio
async def test_a_pick_of_a_group_outside_the_pool_gets_no_pass(callbacks):
    router: Final = _router()
    reader: Final = _PassReader()
    callbacks(reader)
    request_kwargs: Final[dict[str, object]] = {}
    picked: Final = await router.async_get_available_deployment(model="plain", request_kwargs=request_kwargs)
    assert picked["model_info"]["id"] == "p"
    assert reader.passes == [None]
    router.discard()


@pytest.mark.asyncio
async def test_a_callback_that_replaces_the_pass_does_not_change_what_the_next_one_gets(callbacks):
    """The router sets its own pass before every callback, so one callback's replacement never reaches the next, and
    the pass is taken back once the callbacks are done"""
    router: Final = _router()
    first: Final = _PassReader(replace_with={"tried": "forged"})
    second: Final = _PassReader()
    callbacks(first, second)
    tried: Final = (TriedAttempt(0, "a", "pool", 500),)
    request_kwargs: Final[dict[str, object]] = {POOL_ATTEMPTS_KWARG: tried}
    await router.async_get_available_deployment(model="pool", request_kwargs=request_kwargs)
    assert first.passes == [RoutingPass(tried=tried)]
    assert second.passes == [RoutingPass(tried=tried)]
    assert ROUTING_PASS_KWARG not in request_kwargs
    assert POOL_ATTEMPTS_KWARG not in request_kwargs
    router.discard()


@pytest.mark.asyncio
async def test_a_direct_dispatch_without_the_routers_record_hands_the_callbacks_none(callbacks):
    router: Final = _router()
    reader: Final = _PassReader()
    callbacks(reader)
    await router.async_callback_filter_deployments(
        model="pool",
        healthy_deployments=[_deployment("pool", "a")],
        messages=None,
        parent_otel_span=None,
        request_kwargs={},
    )
    assert reader.passes == [None]
    router.discard()


@pytest.mark.parametrize(
    ("candidates", "pooled"),
    [
        ([_deployment("pool", "a"), _deployment("pool", "b")], True),
        ([_deployment("pool", "a"), _deployment("plain", "p")], False),
        ([], False),
        (_deployment("pool", "a"), False),
    ],
    ids=["every-candidate-pooled", "one-candidate-outside", "no-candidates", "a-single-deployment-dict"],
)
def test_a_route_is_pooled_only_when_every_resolved_candidate_sits_in_a_pooled_group(candidates, pooled):
    assert is_pooled_route(candidates, frozenset({"pool"})) is pooled
    assert is_pooled_route(candidates, frozenset()) is False
