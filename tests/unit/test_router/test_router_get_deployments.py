from __future__ import annotations

import copy
import os
import traceback
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

import pytest

import litellm
from litellm import Router
from litellm.types.router import RouterErrors, RouterRateLimitError


@pytest.mark.asyncio
async def test_wildcard_openai_routing():
    """
    Initialize router with *, all models go through * and use OPENAI_API_KEY
    """
    try:
        model_list = [
            {
                "model_name": "*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": os.getenv("OPENAI_API_KEY"),
                },
                "tpm": 100,
            },
        ]

        router = Router(
            model_list=model_list,
        )

        messages = [
            {"content": "Tell me a joke.", "role": "user"},
        ]

        selection_counts = defaultdict(int)
        for _ in range(25):
            response = await router.acompletion(
                model="gpt-4",
                messages=messages,
                mock_response="good morning",
            )
            # print("response1", response)

            selection_counts[response["model"]] += 1

            response = await router.acompletion(
                model="gpt-3.5-turbo",
                messages=messages,
                mock_response="good morning",
            )
            # print("response2", response)

            selection_counts[response["model"]] += 1

            response = await router.acompletion(
                model="gpt-4-turbo-preview",
                messages=messages,
                mock_response="good morning",
            )
            # print("response3", response)

            # print("response", response)

            selection_counts[response["model"]] += 1

        assert selection_counts["gpt-4"] == 25
        assert selection_counts["gpt-3.5-turbo"] == 25
        assert selection_counts["gpt-4-turbo-preview"] == 25

    except Exception as e:
        pytest.fail(f"Error occurred: {e}")


def test_get_available_deployment_for_pass_through():
    """
    Test get_available_deployment_for_pass_through function
    - Tests that only deployments with use_in_pass_through=True are returned
    - Tests that BadRequestError is raised when no pass-through deployments exist
    """
    try:
        litellm.set_verbose = False
        model_list = [
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": os.getenv("OPENAI_API_KEY"),
                    "use_in_pass_through": True,
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "use_in_pass_through": False,
                },
            },
        ]
        router = Router(
            model_list=model_list,
        )

        # Test that only pass-through deployment is returned
        selected_model = router.get_available_deployment_for_pass_through("gpt-3.5-turbo")
        assert selected_model["litellm_params"]["model"] == "gpt-3.5-turbo"
        assert selected_model["litellm_params"]["use_in_pass_through"] is True

        router.reset()
    except Exception as e:
        traceback.print_exc()
        pytest.fail(f"Error occurred: {e}")


def test_get_available_deployment_for_pass_through_no_deployments():
    """
    Test get_available_deployment_for_pass_through raises BadRequestError
    when no deployments have use_in_pass_through=True
    """
    try:
        litellm.set_verbose = False
        model_list = [
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": os.getenv("OPENAI_API_KEY"),
                    "use_in_pass_through": False,
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "use_in_pass_through": False,
                },
            },
        ]
        router = Router(
            model_list=model_list,
        )

        # Test that BadRequestError is raised when no pass-through deployments exist
        with pytest.raises(litellm.BadRequestError) as exc_info:
            router.get_available_deployment_for_pass_through("gpt-3.5-turbo")
        e = exc_info.value
        assert "use_in_pass_through=True" in str(e)

        router.reset()
    except Exception as e:
        if isinstance(e, litellm.BadRequestError):
            pass  # Expected error
        else:
            traceback.print_exc()
            pytest.fail(f"Error occurred: {e}")


@pytest.mark.asyncio
async def test_async_get_available_deployment_for_pass_through():
    """
    Test async_get_available_deployment_for_pass_through function
    - Tests that only deployments with use_in_pass_through=True are returned
    - Tests async version works correctly
    """
    try:
        litellm.set_verbose = False
        model_list = [
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": os.getenv("OPENAI_API_KEY"),
                    "use_in_pass_through": True,
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "use_in_pass_through": False,
                },
            },
        ]
        router = Router(
            model_list=model_list,
        )

        # Test that only pass-through deployment is returned
        selected_model = await router.async_get_available_deployment_for_pass_through(
            model="gpt-3.5-turbo", request_kwargs={}
        )
        assert selected_model["litellm_params"]["model"] == "gpt-3.5-turbo"
        assert selected_model["litellm_params"]["use_in_pass_through"] is True

        router.reset()
    except Exception as e:
        traceback.print_exc()
        pytest.fail(f"Error occurred: {e}")


def test_filter_pass_through_deployments():
    """
    Test _filter_pass_through_deployments function
    - Tests that it correctly filters deployments with use_in_pass_through=True
    """
    try:
        litellm.set_verbose = False
        model_list = [
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": os.getenv("OPENAI_API_KEY"),
                    "use_in_pass_through": True,
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "use_in_pass_through": False,
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-35-turbo",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "use_in_pass_through": True,
                },
            },
        ]
        router = Router(
            model_list=model_list,
        )

        # Get all healthy deployments
        healthy_deployments = router.get_model_list()

        # Filter pass-through deployments
        pass_through_deployments = router._filter_pass_through_deployments(healthy_deployments)

        # Should only have 2 deployments with use_in_pass_through=True
        assert len(pass_through_deployments) == 2

        # Verify all returned deployments have use_in_pass_through=True
        for deployment in pass_through_deployments:
            assert deployment["litellm_params"]["use_in_pass_through"] is True

        router.reset()
    except Exception as e:
        traceback.print_exc()
        pytest.fail(f"Error occurred: {e}")


_Selector = Literal["sync", "sync_pass_through", "async", "async_pass_through"]


def _group_copy(
    deployment_id: str, *, weight: int, tags: tuple[str, ...] = (), model_info: Mapping[str, object] | None = None
) -> Mapping[str, object]:
    return {
        "model_name": "group",
        "litellm_params": {
            "model": "openai/gpt-4o",
            "api_key": "fake-key",
            "use_in_pass_through": True,
            "weight": weight,
            **({"tags": list(tags)} if tags else {}),
        },
        "model_info": {"id": deployment_id, **(model_info or {})},
    }


@dataclass(frozen=True, slots=True)
class _RequestFilterCase:
    excluded: Mapping[str, object]
    kept: Mapping[str, object]
    request_kwargs: Mapping[str, object]
    enable_tag_filtering: bool = False

    def router(self, *copies: Mapping[str, object]) -> Router:
        return Router(model_list=copy.deepcopy(list(copies)), enable_tag_filtering=self.enable_tag_filtering)

    def fresh_request_kwargs(self) -> dict[str, object]:  # mutable-ok: the selectors pop keys from the kwargs they get
        return copy.deepcopy(dict(self.request_kwargs))


_REQUEST_FILTER_CASES: Final = {
    "tags": _RequestFilterCase(
        excluded=_group_copy("tag-b", weight=1, tags=("b",)),
        kept=_group_copy("tag-a", weight=0, tags=("a",)),
        request_kwargs={"metadata": {"tags": ["a"]}},
        enable_tag_filtering=True,
    ),
    "web search": _RequestFilterCase(
        excluded=_group_copy("no-web-search", weight=1, model_info={"supports_web_search": False}),
        kept=_group_copy("web-search", weight=0),
        request_kwargs={"tools": [{"type": "web_search"}]},
    ),
    "team": _RequestFilterCase(
        excluded=_group_copy("team-owned", weight=1, model_info={"team_id": "team-1"}),
        kept=_group_copy("global", weight=0),
        request_kwargs={"metadata": {}},
    ),
}


async def _select(router: Router, selector: _Selector, request_kwargs: dict[str, object]) -> Mapping[str, object]:
    match selector:
        case "sync":
            return router.get_available_deployment(model="group", request_kwargs=request_kwargs)
        case "sync_pass_through":
            return router.get_available_deployment_for_pass_through(model="group", request_kwargs=request_kwargs)
        case "async":
            return await router.async_get_available_deployment(model="group", request_kwargs=request_kwargs)
        case "async_pass_through":
            return await router.async_get_available_deployment_for_pass_through(
                model="group", request_kwargs=request_kwargs
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("case_name", tuple(_REQUEST_FILTER_CASES))
@pytest.mark.parametrize("selector", ("sync", "sync_pass_through", "async", "async_pass_through"))
async def test_every_selector_skips_the_copy_the_request_filters_exclude(case_name: str, selector: _Selector):
    """The excluded copy carries all the weight, so a selector that skips the tag, web-search or team filter picks it
    on every call, and one that applies the filter picks the other copy on every call."""
    case: Final = _REQUEST_FILTER_CASES[case_name]
    router: Final = case.router(case.excluded, case.kept)

    picked: Final = await _select(router, selector, case.fresh_request_kwargs())

    assert picked["model_info"]["id"] == case.kept["model_info"]["id"], f"{selector} picked {picked['model_info']}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_name", "selector", "refusal", "message"),
    (
        ("tags", "sync", ValueError, RouterErrors.no_deployments_with_tag_routing.value),
        ("tags", "sync_pass_through", ValueError, RouterErrors.no_deployments_with_tag_routing.value),
        ("web search", "sync", RouterRateLimitError, RouterErrors.no_deployments_available.value),
        ("web search", "sync_pass_through", litellm.BadRequestError, "use_in_pass_through=True"),
        ("team", "sync", RouterRateLimitError, RouterErrors.no_deployments_available.value),
        ("team", "sync_pass_through", litellm.BadRequestError, "use_in_pass_through=True"),
    ),
)
async def test_sync_selection_refuses_when_the_request_filters_exclude_every_copy(
    case_name: str, selector: _Selector, refusal: type[Exception], message: str
):
    case: Final = _REQUEST_FILTER_CASES[case_name]
    router: Final = case.router(case.excluded)

    with pytest.raises(refusal, match=message):
        await _select(router, selector, case.fresh_request_kwargs())
