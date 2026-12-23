import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from fastapi import Request, Response
from starlette.types import Message
from starlette.websockets import WebSocket

import litellm
from litellm import Router
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.constants import ROUTING_PROVIDER_HINT_METADATA_KEY
from litellm.llms.anthropic.cache_aware_routing import AnthropicCacheRouting
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_TeamTable, LitellmUserRoles, ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.fallback_model_access import is_model_authorized_for_token
from litellm.proxy.auth.request_routing import REQUEST_ROUTING_REGISTRY
from litellm.proxy.common_request_processing import (
    _resolve_per_request_model_group_alias,  # pyright: ignore[reportPrivateUsage]  # the per-request alias path under test
)
from litellm.proxy.common_utils.cache_aware_routing import (
    _available,  # pyright: ignore[reportPrivateUsage]  # the cache candidate path under test
    _Candidate,  # pyright: ignore[reportPrivateUsage]  # the cache candidate path under test
    _candidate,  # pyright: ignore[reportPrivateUsage]  # the cache candidate path under test
)
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper
from litellm.proxy.management_endpoints.auto_router_endpoints import (
    _authorize_member_dry_run_config,  # pyright: ignore[reportPrivateUsage]  # the member dry-run path under test
    _authorize_models_this_test_can_call,  # pyright: ignore[reportPrivateUsage]  # the saved auto-router path under test
    _resolve_saved_routing_test,  # pyright: ignore[reportPrivateUsage]  # the saved auto-router path under test
)
from litellm.proxy.management_endpoints.prompt_cache_prediction import predict_cache_cost
from litellm.proxy.management_helpers import auto_router_permissions
from litellm.proxy.openai_files_endpoints.common_utils import authorize_model_for_key
from litellm.proxy.realtime_endpoints.endpoints import (
    create_realtime_client_secret,
    create_realtime_transcription_session,
)
from litellm.router_utils.pattern_match_deployments import current_provider_hint, provider_hint_scope
from litellm.types.management_endpoints.auto_router_endpoints import (
    AutoRouterRoutingTestRequest,
    RequestComplexityRouterConfig,
)
from litellm.types.management_endpoints.prompt_cache_prediction import CachePredictionRequest
from litellm.types.proxy.request_routing import AccountSelection, RequestRoutingContext, RequestRoutingHooks
from litellm.types.router import Deployment

MODEL: Final = "eos-alpha"


@pytest.fixture
def router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "test-provider-key",
                    "api_base": "https://realtime.test/v1",
                },
                "model_info": {"id": "provider-wildcard", "access_groups": ["openai/*"]},
            }
        ]
    )


@pytest.fixture
def cache_router(monkeypatch: pytest.MonkeyPatch) -> Router:
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    return Router(
        model_list=[
            {
                "model_name": "anthropic/*",
                "litellm_params": {"model": "anthropic/*", "api_key": "test-provider-key"},
                "model_info": {"id": "cache-provider-wildcard", "access_groups": ["anthropic/*"]},
            },
            {
                "model_name": "exact-cache-model",
                "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "test-provider-key"},
                "model_info": {"id": "exact-cache-deployment"},
            },
        ]
    )


def _token(provider_hint: str | None, provider: str = "openai") -> UserAPIKeyAuth:
    token: Final = UserAPIKeyAuth(
        api_key="request-key",
        models=[f"{provider}/*"],
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    return token.model_copy(
        update={
            "routing_context": RequestRoutingContext(
                selected_account="account-a",
                routing_tags=("account:a",),
                inherited_tags=(),
                provider_hint=provider_hint,
            )
        }
    )


class _Accepted(Exception):
    pass


async def _websocket_events(token: UserAPIKeyAuth) -> list[Message]:
    events: Final[list[Message]] = []

    async def receive() -> Message:
        return {"type": "websocket.connect"}

    async def send(message: Message) -> None:
        events.append(message)
        if message["type"] == "websocket.accept":
            raise _Accepted

    websocket: Final = WebSocket(
        {"type": "websocket", "path": "/v1/realtime", "headers": [], "query_string": b""}, receive, send
    )
    try:
        await proxy_server.realtime_websocket_endpoint(
            websocket=websocket, model=MODEL, intent=None, guardrails=None, user_api_key_dict=token
        )
    except _Accepted:
        pass
    return events


@pytest.mark.asyncio
async def test_realtime_websocket_checks_the_signed_in_provider(
    router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.model_list)
    assert current_provider_hint() is None
    assert (await _websocket_events(_token("openai")))[0]["type"] == "websocket.accept"
    assert current_provider_hint() is None
    refused: Final = await _websocket_events(_token(None))
    assert refused[0]["type"] == "websocket.close"
    assert refused[0]["code"] == 1008
    assert current_provider_hint() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("session_type", ["realtime", "transcription"])
async def test_realtime_client_secret_checks_the_signed_in_provider(
    router: Router, monkeypatch: pytest.MonkeyPatch, session_type: str
) -> None:
    session: Final = (
        {"type": "realtime", "model": MODEL}
        if session_type == "realtime"
        else {"type": "transcription", "audio": {"input": {"transcription": {"model": MODEL}}}}
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.model_list)
    monkeypatch.setattr(proxy_server, "master_key", "test-master-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post("https://realtime.test/v1/realtime/client_secrets").mock(
            return_value=httpx.Response(200, json={"value": "upstream-secret"})
        )
        assert current_provider_hint() is None
        result: Final = await create_realtime_client_secret(
            _request("/v1/realtime/client_secrets", {"session": session}), Response(), _token("openai")
        )
        payload: Final = decrypt_value_helper(result.value, key="client_secret.value")
        assert payload is not None
        assert (json.loads(payload)["model_id"], json.loads(payload)["session_type"]) == (MODEL, session_type)
        assert current_provider_hint() is None
        with pytest.raises(ProxyException) as refused:
            await create_realtime_client_secret(
                _request("/v1/realtime/client_secrets", {"session": session}), Response(), _token(None)
            )
        assert refused.value.type == ProxyErrorTypes.key_model_access_denied
        assert current_provider_hint() is None


def _request(path: str, body: Mapping[str, object]) -> Request:
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "server": ("proxy.test", 80),
            "scheme": "http",
        }
    )
    request._body = json.dumps(body).encode()  # pyright: ignore[reportPrivateUsage]  # simulate the received body
    request.state.litellm_received_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return request


@pytest.mark.asyncio
async def test_realtime_transcription_endpoint_checks_the_signed_in_provider(
    router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.model_list)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post("https://realtime.test/v1/realtime/transcription_sessions").mock(
            return_value=httpx.Response(200, json={"id": "transcription-session"})
        )
        assert current_provider_hint() is None
        result: Final = await create_realtime_transcription_session(
            _request("/v1/realtime/transcription_sessions", {"model": MODEL}), Response(), _token("openai")
        )
        assert result.model_dump()["id"] == "transcription-session"
        assert current_provider_hint() is None
        with pytest.raises(ProxyException) as refused:
            await create_realtime_transcription_session(
                _request("/v1/realtime/transcription_sessions", {"model": MODEL}), Response(), _token(None)
            )
        assert refused.value.type == ProxyErrorTypes.key_model_access_denied
        assert current_provider_hint() is None


@pytest.mark.asyncio
async def test_per_request_alias_checks_the_signed_in_provider(router: Router) -> None:
    settings: Final = {"model_group_alias": {"friendly": MODEL}}
    assert current_provider_hint() is None
    assert await _resolve_per_request_model_group_alias("friendly", settings, _token("openai"), router) == MODEL
    assert current_provider_hint() is None
    with pytest.raises(ProxyException):
        await _resolve_per_request_model_group_alias("friendly", settings, _token(None), router)
    assert current_provider_hint() is None


@pytest.mark.asyncio
async def test_file_model_authorization_checks_the_signed_in_provider(router: Router) -> None:
    assert current_provider_hint() is None
    assert await authorize_model_for_key(MODEL, router, _token("openai")) is None
    assert current_provider_hint() is None
    with pytest.raises(ProxyException):
        await authorize_model_for_key(MODEL, router, _token(None))
    assert current_provider_hint() is None


@pytest.mark.asyncio
async def test_cache_prediction_checks_the_signed_in_provider(router: Router, monkeypatch: pytest.MonkeyPatch) -> None:
    prediction_router: Final = Router(
        model_list=[
            *router.model_list,
            {
                "model_name": "prediction-alias",
                "litellm_params": {"model": "openai/configured-model", "api_key": "test-provider-key"},
                "model_info": {"id": "prediction-deployment"},
            },
        ],
        model_group_alias={"prediction-alias": MODEL},
    )
    monkeypatch.setattr(proxy_server, "llm_router", prediction_router)
    request: Final = CachePredictionRequest(
        current_deployment_id="prediction-deployment",
        candidate_deployment_id="prediction-deployment",
        request={},
    )
    assert current_provider_hint() is None
    result: Final = await predict_cache_cost(request, _request("/cost/predict-cache", {}), _token("openai"))
    assert (result.stay.deployment_id, result.switch.deployment_id) == (
        "prediction-deployment",
        "prediction-deployment",
    )
    assert result.stay.estimate is None and result.switch.estimate is None
    assert current_provider_hint() is None
    with pytest.raises(ProxyException) as refused:
        await predict_cache_cost(request, _request("/cost/predict-cache", {}), _token(None))
    assert refused.value.type == ProxyErrorTypes.key_model_access_denied
    assert current_provider_hint() is None


@pytest.mark.asyncio
async def test_auto_router_classifier_checks_the_signed_in_provider(router: Router) -> None:
    config: Final = RequestComplexityRouterConfig.model_validate(
        {"classifier_type": "llm", "classifier_llm_config": {"model": MODEL}, "tiers": {"SIMPLE": "small"}}
    )
    assert current_provider_hint() is None
    assert await _authorize_models_this_test_can_call(config, _token("openai"), router) is None
    assert current_provider_hint() is None
    with pytest.raises(ProxyException):
        await _authorize_models_this_test_can_call(config, _token(None), router)
    assert current_provider_hint() is None


# Round 3, Opus 4: a member's auto-router dependencies are checked under the account its destination team's tags
# select, so a bare account-only tier model is a configured model
@pytest.mark.asyncio
async def test_member_auto_router_dependencies_resolve_under_the_teams_account(
    router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    def team_account(routing_tags: tuple[str, ...]) -> AccountSelection:
        return (
            AccountSelection(account="account-a", provider_hint="openai")
            if "account:a" in routing_tags
            else AccountSelection(account=None)
        )

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(
        auto_router_permissions,
        "_load_member_auto_router_dependency_objects",
        AsyncMock(return_value=auto_router_permissions.MemberAutoRouterDependencyObjects(None, None, None)),
    )
    previous: Final = REQUEST_ROUTING_REGISTRY.get()
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=team_account))
    try:
        actor: Final = await _authorize_member_dry_run_config(
            config={"classifier_type": "heuristic", "tiers": {"SIMPLE": MODEL}},
            default_model=None,
            user_api_key_dict=UserAPIKeyAuth(api_key="member-key", user_id="member-user", models=[]),
            team=LiteLLM_TeamTable(team_id="router-team", models=[], metadata={"tags": ["account:a"]}),
        )
    finally:
        REQUEST_ROUTING_REGISTRY.set(previous)

    assert actor.routing_context is not None
    assert actor.routing_context.selected_account == "account-a"
    assert current_provider_hint() is None


@pytest.mark.asyncio
async def test_saved_auto_router_checks_the_signed_in_provider(router: Router) -> None:
    router.add_deployment(
        Deployment.model_validate(
            {
                "model_name": "saved-team-router",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {"classifier_type": "heuristic", "tiers": {"SIMPLE": "small"}},
                },
                "model_info": {
                    "id": "saved-router-id",
                    "team_id": "owner-team",
                    "team_public_model_name": MODEL,
                },
            }
        )
    )
    request: Final = AutoRouterRoutingTestRequest.model_validate(
        {
            "prompt": "hello",
            "saved_model_id": "saved-router-id",
            "complexity_router_config": {"classifier_type": "heuristic", "tiers": {"SIMPLE": "small"}},
        }
    )
    assert current_provider_hint() is None
    result: Final = await _resolve_saved_routing_test(request, _token("openai"), router)
    assert result.router_name == "saved-team-router"
    assert current_provider_hint() is None
    with pytest.raises(ProxyException):
        await _resolve_saved_routing_test(request, _token(None), router)
    assert current_provider_hint() is None


@pytest.mark.asyncio
async def test_fallback_access_checks_the_signed_in_provider(router: Router) -> None:
    assert current_provider_hint() is None
    assert await is_model_authorized_for_token(model=MODEL, valid_token=_token("openai"), llm_router=router) is True
    assert current_provider_hint() is None
    assert await is_model_authorized_for_token(model=MODEL, valid_token=_token(None), llm_router=router) is False
    assert current_provider_hint() is None


@pytest.mark.asyncio
async def test_fallback_team_check_keeps_the_signed_in_provider(
    router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    hinted: Final = _token("openai").model_copy(
        update={"models": ["*"], "team_id": "test-team", "team_models": ["openai/*"]}
    )
    unhinted: Final = _token(None).model_copy(
        update={"models": ["*"], "team_id": "test-team", "team_models": ["openai/*"]}
    )
    assert current_provider_hint() is None
    assert await is_model_authorized_for_token(model=MODEL, valid_token=hinted, llm_router=router) is True
    assert current_provider_hint() is None
    assert await is_model_authorized_for_token(model=MODEL, valid_token=unhinted, llm_router=router) is False
    assert current_provider_hint() is None


@pytest.mark.asyncio
async def test_cache_candidate_availability_checks_the_signed_in_provider(cache_router: Router) -> None:
    with provider_hint_scope("anthropic"):
        deployments: Final = cache_router.get_model_list(model_name=MODEL)
    assert deployments is not None and len(deployments) == 1
    deployment: Final = Deployment.model_validate(deployments[0])
    assert AnthropicCacheRouting.supports(deployment)
    candidate: Final = _Candidate(MODEL, "SIMPLE", deployment)
    kwargs: Final = {"metadata": {ROUTING_PROVIDER_HINT_METADATA_KEY: "anthropic"}}
    assert current_provider_hint() is None
    assert await _available(candidate, cache_router, _token("anthropic", "anthropic"), kwargs, None) is True
    assert current_provider_hint() is None
    assert await _available(candidate, cache_router, _token(None, "anthropic"), kwargs, None) is False
    assert current_provider_hint() is None


def test_cache_candidate_lookup_does_not_reach_the_provider_wildcard(cache_router: Router) -> None:
    assert _candidate(cache_router, "SIMPLE", "exact-cache-model", {}) is not None
    with provider_hint_scope("anthropic"):
        deployments: Final = cache_router.get_model_list(model_name=MODEL)
        assert deployments is not None and len(deployments) == 1
        assert AnthropicCacheRouting.supports(Deployment.model_validate(deployments[0]))
        assert _candidate(cache_router, "SIMPLE", MODEL, {}) is None
    assert current_provider_hint() is None
