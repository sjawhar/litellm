"""Behavior pins for ``proxy_server.py`` model routes.

Pins (PR2):
    - GET /v1/models
    - GET /models
    - GET /v1/models/{model_id}
    - GET /models/{model_id}
"""

from __future__ import annotations

import asyncio
import weakref
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from starlette.requests import Request

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy import proxy_server
from litellm.proxy import utils as proxy_utils
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.utils import create_model_info_response
from litellm.types.router import Deployment, DeploymentModelListingInfo

from .conftest import ListingContextRecorder, listing_headers, normalize  # type: ignore[import-not-found]


def _stub_model_info_response(
    model_id: str = "gpt-4", provider: str = "openai"
) -> dict:
    return {
        "id": model_id,
        "object": "model",
        "created": 0,
        "owned_by": provider,
    }


@pytest.fixture
def patched_models(monkeypatch):
    """Stub router + utility helpers used by the /models routes."""
    from litellm.proxy import utils as proxy_utils

    router = MagicMock()
    router.get_fully_blocked_model_names = MagicMock(return_value=set())
    router.get_model_names = MagicMock(return_value=["gpt-4", "claude-sonnet"])
    router.get_model_access_groups = MagicMock(return_value={})

    deployment = MagicMock()
    deployment.litellm_params.model = "gpt-4"
    router.get_deployment_by_model_group_name = MagicMock(return_value=deployment)
    router.get_routable_upstream_model = MagicMock(return_value="gpt-4")
    router.get_configured_display_name = MagicMock(return_value=None)
    router.get_configured_service_tiers = MagicMock(return_value=())

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())

    async def _fake_get_available_models_for_user(**kwargs):
        return ["gpt-4", "claude-sonnet"]

    monkeypatch.setattr(
        proxy_utils,
        "get_available_models_for_user",
        _fake_get_available_models_for_user,
    )

    def _fake_create_model_info_response(model_id, provider="openai", **kwargs):
        return _stub_model_info_response(model_id=model_id, provider=provider)

    monkeypatch.setattr(
        proxy_utils, "create_model_info_response", _fake_create_model_info_response
    )

    monkeypatch.setattr(proxy_utils, "validate_model_access", lambda **kwargs: None)

    monkeypatch.setattr(
        litellm,
        "get_llm_provider",
        lambda model: (model, "openai", None, None),
    )

    return router


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
def test_get_models_happy_path(client, auth_as, patched_models, path):
    """Pins: ``GET /v1/models``, ``GET /models``."""
    with auth_as():
        response = client.get(path)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "data": [
            {
                "id": "<VOLATILE>",
                "object": "model",
                "created": "<VOLATILE>",
                "owned_by": "openai",
            },
            {
                "id": "<VOLATILE>",
                "object": "model",
                "created": "<VOLATILE>",
                "owned_by": "openai",
            },
        ],
        "object": "list",
    }


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
def test_get_models_anthropic_format_when_header_present(
    client, auth_as, patched_models, path
):
    """Pins: ``GET /v1/models`` returns the Anthropic-native models shape when
    the caller sends an ``anthropic-version`` header (Claude Code gateway
    discovery), while the default OpenAI shape is unchanged without it."""
    with auth_as():
        response = client.get(path, headers={"anthropic-version": "2023-06-01"})
    assert response.status_code == 200
    body = response.json()
    assert "object" not in body
    assert body["has_more"] is False
    assert body["first_id"] == "gpt-4"
    assert body["last_id"] == "claude-sonnet"
    assert [m["id"] for m in body["data"]] == ["gpt-4", "claude-sonnet"]
    for entry in body["data"]:
        assert entry["type"] == "model"
        assert entry["display_name"] == entry["id"]
        assert entry["created_at"].endswith("Z")


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
def test_anthropic_format_exposes_token_limits(
    client, auth_as, patched_models, monkeypatch, path
):
    """Claude Code sizes requests off the listing, so the Anthropic-native entries
    carry the same token limits the OpenAI listing resolves, with the output budget
    named max_tokens as the Messages API names it."""
    from litellm.proxy import utils as proxy_utils

    def _create_model_info_response(model_id, provider="openai", **kwargs):
        if model_id != "claude-sonnet":
            return _stub_model_info_response(model_id=model_id, provider=provider)
        return {
            **_stub_model_info_response(model_id=model_id, provider=provider),
            "max_input_tokens": 200000,
            "max_output_tokens": 64000,
        }

    monkeypatch.setattr(
        proxy_utils, "create_model_info_response", _create_model_info_response
    )

    with auth_as():
        response = client.get(path, headers={"anthropic-version": "2023-06-01"})

    assert response.status_code == 200
    gpt_4, claude = response.json()["data"]
    assert claude["max_input_tokens"] == 200000
    assert claude["max_tokens"] == 64000
    assert "max_output_tokens" not in claude
    assert gpt_4["max_input_tokens"] is None
    assert gpt_4["max_tokens"] is None


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
def test_anthropic_format_carries_router_configured_token_limits(client, auth_as, patched_models, monkeypatch, path):
    """Pins the whole resolution chain, not just the formatter: a deployment's
    configured limits beat the cost map, and the configured output budget is what
    lands on the Anthropic ``max_tokens``. All eight limits differ, so an entry
    built from another entry's lookup shows up as the wrong numbers."""

    def _configured(model_name):
        max_input, max_output = (300000, 32000) if model_name == "gpt-4" else (500000, 4096)
        return DeploymentModelListingInfo(
            cost_map_keys=(model_name,), max_input_tokens=max_input, max_output_tokens=max_output
        )

    def _cost_map_lookup(model_id):
        max_input, max_output = (200000, 64000) if model_id == "gpt-4" else (100000, 8000)
        return {"max_input_tokens": max_input, "max_output_tokens": max_output, "mode": "chat"}

    patched_models.get_model_listing_info = MagicMock(side_effect=_configured)

    def _resolved(**kwargs):
        return create_model_info_response(**kwargs, get_model_info=_cost_map_lookup)

    monkeypatch.setattr(proxy_utils, "create_model_info_response", _resolved)

    with auth_as():
        response = client.get(path, headers={"anthropic-version": "2023-06-01"})

    assert response.status_code == 200
    gpt_4, claude = response.json()["data"]
    assert (gpt_4["max_input_tokens"], gpt_4["max_tokens"]) == (300000, 32000)
    assert (claude["max_input_tokens"], claude["max_tokens"]) == (500000, 4096)


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
def test_anthropic_format_uses_configured_display_name(client, auth_as, patched_models, path):
    """A deployment's ``model_info.display_name`` becomes the Anthropic-native
    ``display_name`` so Claude Code's picker shows a clean name while the id keeps
    routing; models without one keep the id fallback, and the OpenAI-shaped
    listing carries no display_name either way."""

    def _configured(model_name):
        return "Kimi K3" if model_name == "gpt-4" else None

    patched_models.get_configured_display_name = MagicMock(side_effect=_configured)

    with auth_as():
        anthropic_response = client.get(path, headers={"anthropic-version": "2023-06-01"})
        openai_response = client.get(path)

    assert anthropic_response.status_code == 200
    gpt_4, claude = anthropic_response.json()["data"]
    assert (gpt_4["id"], gpt_4["display_name"]) == ("gpt-4", "Kimi K3")
    assert (claude["id"], claude["display_name"]) == ("claude-sonnet", "claude-sonnet")

    assert openai_response.status_code == 200
    openai_models = openai_response.json()["data"]
    assert [m["id"] for m in openai_models] == ["gpt-4", "claude-sonnet"]
    assert all("display_name" not in m for m in openai_models)


@pytest.mark.parametrize("params", [{}, {"scope": "expand"}])
def test_anthropic_display_name_resolved_via_internal_team_key(
    client, auth_as, patched_models, monkeypatch, params
):
    """For a team-scoped row the configured display name must be looked up by the
    internal routing key while the entry itself is keyed by the public name, so
    the clean name lands on the id the client actually sees."""
    from litellm.proxy import utils as proxy_utils
    from litellm.proxy.auth import model_checks

    internal_name = "model_name_team-1_c0ffee"

    patched_models.get_model_list = MagicMock(
        return_value=[
            {
                "model_name": internal_name,
                "model_info": {
                    "team_id": "team-1",
                    "team_public_model_name": "gpt-4-team",
                },
            }
        ]
    )
    patched_models.get_model_names = MagicMock(return_value=[internal_name])
    patched_models.get_configured_display_name = MagicMock(
        side_effect=lambda model_name: "Team GPT" if model_name == internal_name else None
    )

    async def _fake_get_available_models_for_user(**kwargs):
        return [internal_name]

    monkeypatch.setattr(
        proxy_utils,
        "get_available_models_for_user",
        _fake_get_available_models_for_user,
    )
    monkeypatch.setattr(
        model_checks, "get_complete_model_list", lambda **kwargs: [internal_name]
    )

    with auth_as():
        response = client.get(
            "/v1/models", params=params, headers={"anthropic-version": "2023-06-01"}
        )

    assert response.status_code == 200
    (entry,) = response.json()["data"]
    assert (entry["id"], entry["display_name"]) == ("gpt-4-team", "Team GPT")


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
def test_get_models_invalid_scope_returns_400(client, auth_as, patched_models, path):
    """Pins: ``GET /v1/models``, ``GET /models`` (error path: invalid scope)."""
    with auth_as():
        response = client.get(path, params={"scope": "not-a-real-scope"})
    assert response.status_code == 400
    assert "Invalid scope parameter" in str(response.json())


@pytest.mark.parametrize("path", ["/v1/models/gpt-4", "/models/gpt-4"])
def test_get_model_by_id_happy_path(client, auth_as, patched_models, path):
    """Pins: ``GET /v1/models/{model_id}``, ``GET /models/{model_id}``."""
    with auth_as():
        response = client.get(path)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "object": "model",
        "created": "<VOLATILE>",
        "owned_by": "openai",
    }


@pytest.mark.parametrize("path", ["/v1/models/missing", "/models/missing"])
def test_get_model_by_id_not_found(client, auth_as, patched_models, path):
    """Pins: ``GET /v1/models/{model_id}``, ``GET /models/{model_id}`` (error: 404)."""
    patched_models.get_deployment_by_model_group_name = MagicMock(return_value=None)
    with auth_as():
        response = client.get(path)
    assert response.status_code == 404
    assert "not found" in response.text.lower()


@pytest.mark.parametrize("params", [{}, {"scope": "expand"}])
def test_anthropic_format_returns_public_team_model_name(
    client, auth_as, patched_models, monkeypatch, params
):
    """Regression: the Anthropic-native listing must go through the same team
    name translation as the OpenAI listing, so a caller never sees the internal
    ``model_name_{team_id}_{uuid}`` routing key."""
    from litellm.proxy import utils as proxy_utils
    from litellm.proxy.auth import model_checks

    internal_name = "model_name_team-1_c0ffee"

    patched_models.get_model_list = MagicMock(
        return_value=[
            {
                "model_name": internal_name,
                "model_info": {
                    "team_id": "team-1",
                    "team_public_model_name": "gpt-4-team",
                },
            }
        ]
    )
    patched_models.get_model_names = MagicMock(return_value=[internal_name])

    async def _fake_get_available_models_for_user(**kwargs):
        return [internal_name]

    monkeypatch.setattr(
        proxy_utils,
        "get_available_models_for_user",
        _fake_get_available_models_for_user,
    )
    monkeypatch.setattr(
        model_checks, "get_complete_model_list", lambda **kwargs: [internal_name]
    )

    with auth_as():
        response = client.get(
            "/v1/models", params=params, headers={"anthropic-version": "2023-06-01"}
        )

    assert response.status_code == 200
    assert [m["id"] for m in response.json()["data"]] == ["gpt-4-team"]
    assert internal_name not in response.text


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
@pytest.mark.parametrize(
    "caller_headers",
    [
        {"anthropic-version": "2023-06-01", "user-agent": "claude-code/2.1.267"},
        {"anthropic-version": "2023-06-01", "user-agent": "claude-cli/2.1.267 (external, sdk-cli)"},
        {"anthropic-version": "2023-06-01", "x-gateway-client": "claude-code"},
    ],
)
def test_anthropic_format_lists_claude_code_view_ids_for_claude_code(
    client, auth_as, patched_models, monkeypatch, path, caller_headers
):
    """Claude Code drops every id without claude/anthropic in it and reads [1m] as its 1M marker, so for Claude
    Code (its discovery fetch's own user agent, its SDK's, or the gateway-client header a launcher sends) every
    group is listed under a Claude-shaped id with the marker where the window reaches 1M; the display name stays
    the served name."""

    def _create_model_info_response(model_id, provider="openai", **kwargs):
        if model_id != "claude-sonnet":
            return _stub_model_info_response(model_id=model_id, provider=provider)
        return {**_stub_model_info_response(model_id=model_id, provider=provider), "max_input_tokens": 1000000}

    patched_models.model_group_alias = {}
    patched_models.has_model_id.return_value = False
    patched_models.get_candidate_model_ids_for_route.side_effect = lambda name, team_id=None: frozenset({name}) if name in ("gpt-4", "claude-sonnet") else frozenset()
    monkeypatch.setattr(proxy_utils, "create_model_info_response", _create_model_info_response)

    with auth_as():
        response = client.get(path, headers=caller_headers)

    assert response.status_code == 200
    body = response.json()
    assert [(m["id"], m["display_name"]) for m in body["data"]] == [
        ("claude-router-6770742d34", "gpt-4"),
        ("claude-sonnet[1m]", "claude-sonnet"),
    ]
    assert (body["first_id"], body["last_id"]) == ("claude-router-6770742d34", "claude-sonnet[1m]")
    assert [row["source_model"] for row in body["data"]] == ["gpt-4", "claude-sonnet"]


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
def test_anthropic_format_keeps_served_ids_for_other_anthropic_clients(client, auth_as, patched_models, path):
    """An Anthropic SDK asking for the vendor shape gets the served ids: the view is Claude Code's alone."""
    with auth_as():
        response = client.get(path, headers={"anthropic-version": "2023-06-01", "user-agent": "anthropic-sdk-python/0.40"})

    assert response.status_code == 200
    assert [m["id"] for m in response.json()["data"]] == ["gpt-4", "claude-sonnet"]


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
@pytest.mark.parametrize("params", [{}, {"scope": "expand"}])
def test_codex_format_when_client_version_present(client, auth_as, patched_models, path, params):
    """Codex CLI fetches a provider's catalog as ``GET /v1/models?client_version=<its version>`` and
    decodes Codex's own ``{"models": [...]}`` shape; the same request without the parameter keeps the
    OpenAI shape byte for byte."""
    with auth_as():
        codex_response = client.get(path, params={**params, "client_version": "0.159.3"})
        openai_response = client.get(path, params=params)

    assert codex_response.status_code == 200
    assert codex_response.headers["content-type"] == "application/json"
    body = codex_response.json()
    assert list(body) == ["models"]
    assert [(m["slug"], m["display_name"], m["priority"]) for m in body["models"]] == [
        ("gpt-4", "gpt-4", 0),
        ("claude-sonnet", "claude-sonnet", 1),
    ]
    assert all(m["base_instructions"] and m["visibility"] == "list" for m in body["models"])

    assert openai_response.status_code == 200
    assert normalize(openai_response.json()) == {
        "data": [
            {"id": "<VOLATILE>", "object": "model", "created": "<VOLATILE>", "owned_by": "openai"},
            {"id": "<VOLATILE>", "object": "model", "created": "<VOLATILE>", "owned_by": "openai"},
        ],
        "object": "list",
    }


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
def test_codex_format_wins_over_the_anthropic_header(client, auth_as, patched_models, path):
    with auth_as():
        response = client.get(path, params={"client_version": "0.159.3"}, headers={"anthropic-version": "2023-06-01"})

    assert response.status_code == 200
    assert list(response.json()) == ["models"]


@pytest.mark.parametrize("path", ["/v1/models", "/models"])
def test_codex_format_carries_configured_service_tiers(client, auth_as, patched_models, path):
    """A deployment's ``model_info.service_tiers`` becomes the entry's ``service_tiers``, which Codex
    offers as slash commands; a model without one offers none, and the OpenAI shape gains no field."""
    patched_models.get_configured_service_tiers = MagicMock(
        side_effect=lambda model_name, team_id=None: (["ultrafast"],) if model_name == "gpt-4" else (None,)
    )

    with auth_as():
        codex_response = client.get(path, params={"client_version": "0.159.3"})
        openai_response = client.get(path)

    gpt_4, claude = codex_response.json()["models"]
    assert gpt_4["service_tiers"] == [
        {"id": "ultrafast", "name": "Ultrafast", "description": "Sends service_tier=ultrafast upstream"}
    ]
    assert claude["service_tiers"] == []
    assert all("service_tiers" not in m for m in openai_response.json()["data"])


@pytest.mark.parametrize("params", [{}, {"scope": "expand"}])
def test_codex_service_tiers_are_read_for_the_key_team(client, auth_as, patched_models, params):
    """A tier and the upstream model that picks Codex's stock entry are read off the deployments the
    key's team can route to, so both listing paths hand the router the key's team, and no team for a
    key without one."""
    patched_models.get_configured_service_tiers = MagicMock(
        side_effect=lambda model_name, team_id=None: (["ultrafast"],) if team_id == "team-1" else (None,)
    )
    patched_models.get_routable_upstream_model = MagicMock(
        side_effect=lambda model_name, team_id=None: "openai/gpt-5.5" if team_id == "team-1" else "gpt-4"
    )

    with auth_as(team_id="team-1"):
        team_response = client.get("/v1/models", params={**params, "client_version": "0.159.3"})
    with auth_as():
        teamless_response = client.get("/v1/models", params={**params, "client_version": "0.159.3"})

    assert [[t["id"] for t in m["service_tiers"]] for m in team_response.json()["models"]] == [["ultrafast"]] * 2
    assert [m["service_tiers"] for m in teamless_response.json()["models"]] == [[], []]
    assert all(m["supported_reasoning_levels"] for m in team_response.json()["models"])
    assert [m["supported_reasoning_levels"] for m in teamless_response.json()["models"]] == [[], []]


@pytest.mark.parametrize("params", [{}, {"scope": "expand"}])
def test_codex_service_tiers_resolved_via_internal_team_key(client, auth_as, patched_models, monkeypatch, params):
    """A team-scoped row's tiers are looked up by the internal routing key while the entry is keyed by
    the public name Codex sends back as the model."""
    from litellm.proxy import utils as proxy_utils
    from litellm.proxy.auth import model_checks

    internal_name = "model_name_team-1_c0ffee"

    patched_models.get_model_list = MagicMock(
        return_value=[
            {"model_name": internal_name, "model_info": {"team_id": "team-1", "team_public_model_name": "gpt-4-team"}}
        ]
    )
    patched_models.get_model_names = MagicMock(return_value=[internal_name])
    patched_models.get_configured_service_tiers = MagicMock(
        side_effect=lambda model_name, team_id=None: (["ultrafast"],) if model_name == internal_name else ()
    )

    async def _fake_get_available_models_for_user(**kwargs):
        return [internal_name]

    monkeypatch.setattr(proxy_utils, "get_available_models_for_user", _fake_get_available_models_for_user)
    monkeypatch.setattr(model_checks, "get_complete_model_list", lambda **kwargs: [internal_name])

    with auth_as():
        response = client.get("/v1/models", params={**params, "client_version": "0.159.3"})

    assert response.status_code == 200
    (entry,) = response.json()["models"]
    assert (entry["slug"], [tier["id"] for tier in entry["service_tiers"]]) == ("gpt-4-team", ["ultrafast"])


_PUBLIC_LIST_PATHS = ("/models", "/v1/models", "/models/plain-model", "/v1/models/plain-model")


@pytest.mark.parametrize("path", _PUBLIC_LIST_PATHS)
@pytest.mark.parametrize("account", [None, "a"])
def test_lc1_a_list_callback_gets_the_requests_signed_in_routing_context(client, listing_proxy, path, account):
    recorder = ListingContextRecorder()
    listing_proxy(recorder)

    response = client.get(path, headers=listing_headers(account))

    assert response.status_code == 200, response.text
    filter_contexts = tuple(context for step, context in recorder.seen if step == "filter")
    assert filter_contexts
    assert {context.routing.selected_account for context in filter_contexts} == {account}
    assert all(context.routing is context.caller.routing_context for context in filter_contexts)


@pytest.mark.parametrize("path", _PUBLIC_LIST_PATHS)
def test_lc3_a_tagged_request_on_a_list_route_carries_the_public_list_surface(client, listing_proxy, path):
    recorder = ListingContextRecorder()
    listing_proxy(recorder)

    response = client.get(path, headers=listing_headers("a"))

    assert response.status_code == 200, response.text
    assert recorder.contexts
    assert {context.surface for context in recorder.contexts} == {"public_list"}


@pytest.mark.parametrize(("version", "shape"), [(None, "openai"), ("2023-06-01", "anthropic"), ("", "anthropic")])
def test_lc4_the_listing_shape_is_the_shape_the_model_list_answers_in(client, listing_proxy, version, shape):
    recorder = ListingContextRecorder()
    listing_proxy(recorder)
    headers = listing_headers(**({"anthropic-version": version} if version is not None else {}))

    listed = client.get("/v1/models", headers=headers)
    read = client.get("/v1/models/plain-model", headers=headers)

    assert (listed.status_code, read.status_code) == (200, 200), (listed.text, read.text)
    assert recorder.contexts
    assert {context.shape for context in recorder.contexts} == {shape}
    assert ("has_more" in listed.json()) == (shape == "anthropic")


class _AccountView(CustomLogger):
    """A list callback keeping one memo per request on its listing context, as a deployment's callback would"""

    def __init__(self) -> None:
        super().__init__()
        self.views: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self.computed: list[str | None] = []
        self.seen: list[tuple[str, object]] = []

    def _view(self, listing_context) -> str:
        if listing_context not in self.views:
            self.computed.append(listing_context.routing.selected_account)
            self.views[listing_context] = f"public-{listing_context.routing.selected_account}"
        return self.views[listing_context]

    def listing_public_names(self, listing_context, llm_router, public_names):
        self.seen.append(("translation", listing_context))
        return {**public_names, "plain-model": self._view(listing_context)}

    async def async_filter_listed_models_in_context(self, listing_context, model_names):
        self.seen.append(("filter", listing_context))
        await asyncio.sleep(0)
        return [name for name in model_names if name == self._view(listing_context)]

    def listing_model_row(self, listing_context, model_id, llm_router, row):
        self.seen.append(("row", listing_context))
        return {**row, "mode": self._view(listing_context)}

    def listing_deployment(self, listing_context, model_name, llm_router, deployment):
        self.seen.append(("lookup", listing_context))
        return deployment

    def stages(self, listing_context) -> frozenset[str]:
        return frozenset(stage for stage, seen in self.seen if seen is listing_context)


@pytest.mark.parametrize("accounts", [("a", "b"), ("b", "a")])
async def test_lc2_one_context_serves_every_listing_step_of_a_request_and_no_other(app, listing_proxy, accounts):
    view = _AccountView()
    listing_proxy(view)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as proxy:
        lists = await asyncio.gather(
            *(proxy.get("/v1/models", headers=listing_headers(account)) for account in accounts)
        )
        reads = await asyncio.gather(
            *(proxy.get(f"/v1/models/public-{account}", headers=listing_headers(account)) for account in accounts)
        )

    assert [response.status_code for response in (*lists, *reads)] == [200] * 4, [r.text for r in (*lists, *reads)]
    assert [[(row["id"], row["mode"]) for row in response.json()["data"]] for response in lists] == [
        [(f"public-{account}", f"public-{account}")] for account in accounts
    ]
    assert [(response.json()["id"], response.json()["mode"]) for response in reads] == [
        (f"public-{account}", f"public-{account}") for account in accounts
    ]
    contexts = tuple({id(context): context for _, context in view.seen}.values())
    assert len(contexts) == 4
    assert sorted(view.computed) == sorted(accounts * 2)
    assert sum(stage == "translation" for stage, _ in view.seen) == len(contexts)
    assert sorted(view.stages(context) for context in contexts) == sorted(
        [frozenset({"translation", "filter", "row"})] * 2 + [frozenset({"translation", "filter", "lookup", "row"})] * 2
    )


class _Renamer(CustomLogger):
    def listing_public_names(self, listing_context, llm_router, public_names):
        return {**public_names, "plain-model": "renamed-model"}


class _RowFields(CustomLogger):
    def listing_model_row(self, listing_context, model_id, llm_router, row):
        return {**row, "max_input_tokens": 1234}


class _ProviderSwap(CustomLogger):
    def listing_deployment(self, listing_context, model_name, llm_router, deployment):
        return Deployment(model_name=model_name, litellm_params={"model": "anthropic/claude-test"})


class _NoDeployment(CustomLogger):
    def listing_deployment(self, listing_context, model_name, llm_router, deployment):
        return None


class _HidesRenamed(CustomLogger):
    async def async_filter_listed_models_in_context(self, listing_context, model_names):
        return [name for name in model_names if name != "renamed-model"]


@pytest.mark.parametrize("params", [{}, {"scope": "expand"}])
def test_a_name_callback_renames_the_listed_id_and_the_read_answers_under_it(client, listing_proxy, params):
    listing_proxy()
    unextended = client.get("/v1/models", params=params, headers=listing_headers()).json()
    listing_proxy(_Renamer())
    renamed = client.get("/v1/models", params=params, headers=listing_headers()).json()
    read = client.get("/v1/models/renamed-model", headers=listing_headers())
    read_by_group = client.get("/v1/models/plain-model", headers=listing_headers())

    assert [row["id"] for row in unextended["data"]] == ["plain-model"]
    assert [row["id"] for row in renamed["data"]] == ["renamed-model"]
    assert (read.status_code, read_by_group.status_code) == (200, 200), (read.text, read_by_group.text)
    assert (read.json()["id"], read_by_group.json()["id"]) == ("renamed-model", "renamed-model")


def test_a_name_left_out_under_its_listed_id_leaves_every_route(client, listing_proxy):
    listing_proxy(_Renamer(), _HidesRenamed())

    listed = client.get("/v1/models", headers=listing_headers())
    read = client.get("/v1/models/renamed-model", headers=listing_headers())
    groups = client.get("/model_group/info", headers=listing_headers())

    assert (listed.json()["data"], read.status_code) == ([], 404)
    assert groups.json()["data"] == []


def test_a_router_alias_leaves_with_its_target_under_the_targets_listed_id(client, listing_proxy):
    aliases = {"fast": "plain-model"}
    listing_proxy(_Renamer(), model_group_alias=aliases)
    shown = client.get("/v1/models", headers=listing_headers()).json()
    listing_proxy(_Renamer(), _HidesRenamed(), model_group_alias=aliases)
    hidden = client.get("/v1/models", headers=listing_headers()).json()

    assert sorted(row["id"] for row in shown["data"]) == ["fast", "renamed-model"]
    assert hidden["data"] == []


class _RenamesRouterAlias(_Renamer):
    def listing_public_names(self, listing_context, llm_router, public_names):
        return {**super().listing_public_names(listing_context, llm_router, public_names), "fast": "renamed-fast"}


def test_a_renamed_router_alias_disappears_with_its_hidden_target(client, listing_proxy):
    aliases = {"fast": "plain-model"}
    listing_proxy(_RenamesRouterAlias(), model_group_alias=aliases)
    shown = client.get("/v1/models", headers=listing_headers()).json()
    listing_proxy(_RenamesRouterAlias(), _HidesRenamed(), model_group_alias=aliases)
    hidden = client.get("/v1/models", headers=listing_headers()).json()

    assert sorted(row["id"] for row in shown["data"]) == ["renamed-fast", "renamed-model"]
    assert hidden["data"] == []


class _CachesRows(CustomLogger):
    def __init__(self):
        super().__init__()
        self.rows = {}

    def listing_model_row(self, listing_context, model_id, llm_router, row):
        return self.rows.setdefault(model_id, row)


def test_a_cached_model_row_keeps_distinct_ids_for_aliases(client, auth_as, listing_proxy):
    cached = _CachesRows()
    listing_proxy(cached)
    with auth_as(aliases={"fast": "plain-model"}):
        response = client.get("/v1/models")

    assert response.status_code == 200, response.text
    assert sorted(row["id"] for row in response.json()["data"]) == ["fast", "plain-model"]
    assert cached.rows["plain-model"]["id"] == "plain-model"


class _CollidingNames(CustomLogger):
    def listing_public_names(self, listing_context, llm_router, public_names):
        return {**public_names, "private-model": "shared", "public-model": "shared"}

    def listing_model_row(self, listing_context, model_id, llm_router, row):
        return {**row, "mode": model_id}


def test_a_public_id_read_uses_the_same_discoverable_row_as_the_list(client, auth_as, listing_proxy):
    listing_proxy(_CollidingNames(), names=("private-model", "public-model"), undiscoverable=("private-model",))
    with auth_as(LitellmUserRoles.INTERNAL_USER, models=["private-model", "public-model"]):
        listed = client.get("/v1/models")
        model = client.get("/v1/models/shared")
        exact = client.get("/v1/models/private-model")

    assert listed.status_code == model.status_code == exact.status_code == 200
    assert [(row["id"], row["mode"]) for row in listed.json()["data"]] == [("shared", "public-model")]
    assert (model.json()["id"], model.json()["mode"]) == ("shared", "public-model")
    assert exact.json()["mode"] == "private-model"


def test_an_undiscoverable_model_keeps_its_known_public_id(client, auth_as, listing_proxy):
    listing_proxy(_CollidingNames(), names=("private-model",), undiscoverable=("private-model",))
    with auth_as(LitellmUserRoles.INTERNAL_USER, models=["private-model"]):
        listed = client.get("/v1/models")
        model = client.get("/v1/models/shared")

    assert listed.json()["data"] == []
    assert model.status_code == 200, model.text
    assert (model.json()["id"], model.json()["mode"]) == ("shared", "private-model")


def test_a_model_read_does_not_authorize_a_literal_id_as_a_batch(client, auth_as, listing_proxy):
    listing_proxy(names=("ns/a", "b", "ns/a,b"))
    with auth_as(LitellmUserRoles.INTERNAL_USER, models=["ns/a", "b"]):
        known = client.get("/v1/models/ns/a")
        forbidden = client.get("/v1/models/ns/a,b")

    assert known.status_code == 200, known.text
    assert forbidden.status_code == 404, forbidden.text


def test_the_internal_read_route_grant_does_not_admit_google_count_posts():
    from fastapi import HTTPException

    path = "/models/google/gemma-test:countTokens"
    caller = UserAPIKeyAuth(allowed_routes=["internal_user_routes"])
    read = Request({"type": "http", "method": "GET", "path": path,
                    "path_params": {"model_id": "google/gemma-test:countTokens"}})
    count = Request({"type": "http", "method": "POST", "path": path,
                     "path_params": {"model_name": "google/gemma-test"}})

    assert RouteChecks.is_virtual_key_allowed_to_call_route(path, caller, request=read)
    with pytest.raises(HTTPException) as refused:
        RouteChecks.is_virtual_key_allowed_to_call_route(path, caller, request=count)
    assert refused.value.status_code == 403


def test_a_key_alias_cannot_restore_a_public_id_removed_by_a_filter(client, auth_as, listing_proxy):
    class HidesFast(CustomLogger):
        async def async_filter_listed_models(self, user_api_key_dict, model_names):
            return [name for name in model_names if name != "fast"]

    listing_proxy(_RenamesToFast(), HidesFast(), names=("plain-model", "other-model"))
    with auth_as(aliases={"fast": "other-model"}):
        scoped = client.get("/v1/models")
        removed = client.get("/v1/models/fast")
        other = client.get("/v1/models/other-model")

    assert [row["id"] for row in scoped.json()["data"]] == ["other-model"]
    assert removed.status_code == 404
    assert other.status_code == 200, other.text


@pytest.mark.parametrize("prefix", ["/models", "/v1/models"])
def test_model_read_auth_does_not_parse_a_colon_id_as_a_google_model_action(prefix):
    from litellm.proxy.auth.auth_utils import get_model_from_request

    model_id = "google/gemma-test:7b"
    path = f"{prefix}/{model_id}"
    read = Request({"type": "http", "method": "GET", "path": path, "path_params": {"model_id": model_id}})
    count = Request({"type": "http", "method": "POST", "path": "/models/google/gemma-test:countTokens"})

    assert get_model_from_request({}, path, request=read) is None
    assert get_model_from_request({}, count.scope["path"], request=count) == "google/gemma-test"


class _RenamesToFast(CustomLogger):
    def listing_public_names(self, listing_context, llm_router, public_names):
        return {**public_names, "plain-model": "fast"}

    def listing_model_row(self, listing_context, model_id, llm_router, row):
        return {**row, "mode": model_id}


def test_a_key_alias_named_like_a_renamed_listed_id_does_not_take_its_read(client, auth_as, listing_proxy):
    listing_proxy(_RenamesToFast(), names=("plain-model", "other-model"))

    with auth_as(aliases={"fast": "other-model"}):
        read = client.get("/v1/models/fast")
    with auth_as(aliases={"slow": "other-model"}):
        aliased = client.get("/v1/models/slow")

    assert (read.status_code, aliased.status_code) == (200, 200), (read.text, aliased.text)
    assert (read.json()["id"], read.json()["mode"]) == ("fast", "plain-model")
    assert (aliased.json()["id"], aliased.json()["mode"]) == ("slow", "other-model")


@pytest.mark.parametrize(
    ("path", "params"), [("/v1/models", {}), ("/v1/models", {"scope": "expand"}), ("/v1/models/plain-model", {})]
)
def test_a_row_callback_changes_the_row_each_public_route_shows(client, listing_proxy, path, params):
    listing_proxy()
    unextended = client.get(path, params=params, headers=listing_headers()).json()
    listing_proxy(_RowFields())
    extended = client.get(path, params=params, headers=listing_headers()).json()

    rows = [response["data"][0] if "data" in response else response for response in (unextended, extended)]
    assert rows[0].get("max_input_tokens") != 1234
    assert rows[1] == {**rows[0], "max_input_tokens": 1234}


def test_a_deployment_callback_decides_what_the_model_read_reads(client, listing_proxy):
    listing_proxy()
    unextended = client.get("/v1/models/plain-model", headers=listing_headers())
    listing_proxy(_ProviderSwap())
    swapped = client.get("/v1/models/plain-model", headers=listing_headers())
    listing_proxy(_NoDeployment())
    missing = client.get("/v1/models/plain-model", headers=listing_headers())

    assert (unextended.status_code, swapped.status_code, missing.status_code) == (200, 200, 404)
    assert (unextended.json()["owned_by"], swapped.json()["owned_by"]) == ("openai", "anthropic")


class _RoutingReader(CustomLogger):
    async def async_filter_listed_models_in_context(self, listing_context, model_names):
        return model_names if listing_context.routing.selected_account is None else []


@pytest.mark.parametrize("names", [(), ("plain-model",)])
def test_a_callback_reading_the_routing_context_fails_closed_without_one(client, auth_as, listing_proxy, names):
    listing_proxy(_RoutingReader(), names=names)

    with auth_as():
        response = client.get("/v1/models")

    assert response.status_code == 500
    assert response.json()["error"]["type"] == "routing_context_missing"


@pytest.mark.parametrize("prefix", ["/models", "/v1/models"])
@pytest.mark.parametrize("model_id", ["google/gemma-test", "ft:gpt-test:org::id"])
def test_lc5_a_listed_id_with_a_slash_or_colon_reads_back_behind_the_same_sign_in(
    client, listing_proxy, prefix, model_id
):
    listing_proxy(names=("plain-model", model_id))

    listed = client.get(prefix, headers=listing_headers())
    plain = client.get(f"{prefix}/plain-model", headers=listing_headers())
    read = client.get(f"{prefix}/{model_id}", headers=listing_headers())

    assert {row["id"] for row in listed.json()["data"]} == {"plain-model", model_id}
    assert (plain.status_code, read.status_code) == (200, 200), (plain.text, read.text)
    assert read.json() == {**plain.json(), "id": model_id}
    assert client.get(f"{prefix}/{model_id}").status_code == client.get(f"{prefix}/plain-model").status_code == 401
    assert client.get(f"{prefix}/", headers=listing_headers()).json() == listed.json()


@pytest.mark.parametrize("prefix", ["/models", "/v1/models"])
def test_a_trailing_slash_redirects_to_the_same_model_read(client, listing_proxy, prefix):
    listing_proxy()
    plain = client.get(f"{prefix}/plain-model", headers=listing_headers())
    redirected = client.get(f"{prefix}/plain-model/", headers=listing_headers())

    assert plain.status_code == redirected.status_code == 200
    assert [response.status_code for response in redirected.history] == [307]
    assert redirected.json() == plain.json()


@pytest.mark.parametrize("prefix", ["/models", "/v1/models"])
@pytest.mark.parametrize("model_id", ["plain-model", "google/gemma-test", "ft:gpt-test:org::id"])
def test_lc5_an_internal_user_may_read_every_listed_id_form(prefix, model_id):
    route = f"{prefix}/{model_id}"
    request = Request({"type": "http", "method": "GET", "path": route, "headers": [],
                       "query_string": b"", "path_params": {"model_id": model_id}})

    assert (
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER,
            route=route,
            request=request,
            valid_token=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER),
            request_data={},
        )
        is None
    )


@pytest.mark.parametrize("grant", ["key", "project"])
def test_read_authorizes_the_exact_row_even_if_its_id_is_a_caller_alias(
    client, auth_as, listing_proxy, monkeypatch, grant
):
    from litellm.proxy import _types
    from litellm.proxy.auth import auth_checks

    permitted, restricted = "permitted-model", "restricted-model"
    listing_proxy(names=(permitted, restricted))
    # A catalog can offer a name that a later grant check refuses.
    monkeypatch.setattr(proxy_utils, "get_available_models_for_user", AsyncMock(return_value=[permitted, restricted]))
    if grant == "project":
        project = _types.LiteLLM_ProjectTable(project_id="restricted-project", models=[permitted])
        monkeypatch.setattr(auth_checks, "get_project_object", AsyncMock(return_value=project))
    limits = {"models": [permitted]} if grant == "key" else {"project_id": "restricted-project"}
    with auth_as(LitellmUserRoles.INTERNAL_USER, **limits):
        without_alias = client.get(f"/v1/models/{restricted}")
    with auth_as(LitellmUserRoles.INTERNAL_USER, aliases={restricted: permitted}, **limits):
        with_alias = client.get(f"/v1/models/{restricted}")
        allowed = client.get(f"/v1/models/{permitted}")

    assert (without_alias.status_code, with_alias.status_code, allowed.status_code) == (403, 403, 200)
    assert allowed.json()["id"] == permitted
