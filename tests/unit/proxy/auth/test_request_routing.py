"""Sign-in prepares a request's routing inputs once, before the first model check reads them (request_routing)"""

import asyncio
import json
from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI, Request

import litellm
import litellm.proxy.auth.user_api_key_auth as auth_module
from litellm import Router
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LiteLLM_JWTAuth,
    LiteLLM_ProjectTableCachedObj,
    LiteLLM_TeamTableCachedObj,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
    hash_token,
)
from litellm.proxy.auth.handle_jwt import JWTAuthManager
from litellm.proxy.auth.request_routing import REQUEST_ROUTING_REGISTRY, RoutingContextMissing
from litellm.proxy.auth.user_api_key_auth import (
    _run_post_custom_auth_checks,  # pyright: ignore[reportPrivateUsage]  # the custom-auth path under test
    enforce_router_settings_fallback_access,
    user_api_key_auth,
    validate_resolved_virtual_key,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
from litellm.proxy.proxy_server import openai_exception_handler
from litellm.proxy.utils import ProxyLogging
from litellm.router_utils.pattern_match_deployments import current_provider_hint, provider_hint_scope
from litellm.types.proxy.request_routing import (
    AccountPolicyResult,
    AccountRefusal,
    AccountSelection,
    PreflightRefusal,
    PreflightTarget,
    RequestRoutingContext,
    RequestRoutingHooks,
)

PREFIX: Final = "account:"
ASTRA: Final = "account:astra-preview"
HDO: Final = "account:hdo"
PROVIDERS: Final = {"astra-preview": "openai", "hdo": "anthropic"}
TEAM_ID: Final = "routing-team"
PROJECT_ID: Final = "routing-project"
MASTER_KEY: Final = "sk-routing-master"
CHAT: Final = "/v1/chat/completions"
MESSAGES: Final = "/v1/messages"

MODEL_LIST: Final = [
    {
        "model_name": "openai/*",
        "litellm_params": {"model": "openai/*", "api_key": "sk-astra", "tags": [ASTRA]},
        "model_info": {"id": "astra-select", "access_groups": ["every-model"]},
    },
    {
        "model_name": "anthropic/*",
        "litellm_params": {"model": "anthropic/*", "api_key": "sk-hdo", "tags": [HDO]},
        "model_info": {"id": "hdo-select", "access_groups": ["every-model"]},
    },
    {
        "model_name": "chat",
        "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-astra", "tags": [ASTRA]},
        "model_info": {"id": "chat-astra"},
    },
    {
        "model_name": "chat",
        "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "sk-hdo", "tags": [HDO]},
        "model_info": {"id": "chat-hdo"},
    },
]


def account_policy(routing_tags: tuple[str, ...]) -> AccountPolicyResult:
    names: Final = tuple(tag.removeprefix(PREFIX) for tag in routing_tags if tag.startswith(PREFIX))
    if len(names) > 1:
        return AccountRefusal(f"more than one account tag: {names}")
    if not names:
        return AccountSelection(account=None)
    if names[0] not in PROVIDERS:
        return AccountRefusal(f"no account named {names[0]!r}")
    return AccountSelection(account=names[0], provider_hint=PROVIDERS[names[0]])


class PreflightLog:
    def __init__(self, refuse: frozenset[str] = frozenset()) -> None:
        self.refuse: Final = refuse
        self.targets: Final[list[tuple[str, PreflightTarget, str]]] = []

    def __call__(self, context: RequestRoutingContext, target: PreflightTarget, route: str) -> PreflightRefusal | None:
        self.targets.append((context.selected_account or "", target, route))
        return PreflightRefusal(f"{target.model} serves another account") if target.model in self.refuse else None


def _request(path: str, body: Mapping[str, object] | None = None, headers: Mapping[str, str] | None = None) -> Request:
    raw: Final = json.dumps(body).encode() if body is not None else b""
    request: Final = Request(
        {
            "type": "http",
            "method": "POST" if body is not None else "GET",
            "path": path,
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                *((name.lower().encode(), value.encode()) for name, value in (headers or {}).items()),
            ],
        }
    )
    request._body = raw  # pyright: ignore[reportPrivateUsage]  # Starlette's body cache stands in for the socket
    return request


def _body(model: str, tags: list[str] | None = None) -> dict[str, object]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        **({"tags": tags} if tags is not None else {}),
    }


def _prisma() -> MagicMock:
    prisma: Final = MagicMock(name="prisma_client")
    prisma.db.query_first = AsyncMock(return_value=None)
    return prisma


@pytest.fixture
def router() -> Router:
    return Router(model_list=MODEL_LIST, enable_tag_filtering=True)


@pytest.fixture
def preflight() -> PreflightLog:
    return PreflightLog()


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch, router: Router, preflight: PreflightLog) -> Iterator[UserApiKeyCache]:
    cache: Final = UserApiKeyCache(in_memory_cache=InMemoryCache())
    for name, value in (
        ("llm_router", router),
        ("llm_model_list", router.get_model_list()),
        ("prisma_client", _prisma()),
        ("user_api_key_cache", cache),
        ("proxy_logging_obj", ProxyLogging(user_api_key_cache=cache)),
        ("general_settings", {}),
        ("master_key", MASTER_KEY),
        ("user_custom_auth", None),
    ):
        monkeypatch.setattr(proxy_server, name, value)
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=account_policy, preflight=preflight))
    yield cache
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks())


async def _cache_team(cache: UserApiKeyCache, tags: list[str], models: list[str] | None = None) -> None:
    await cache.async_set_cache(
        key=f"team_id:{TEAM_ID}",
        value=LiteLLM_TeamTableCachedObj(team_id=TEAM_ID, metadata={"tags": tags}, models=models or []),
    )


async def _cache_project(cache: UserApiKeyCache, tags: list[str]) -> None:
    await cache.async_set_cache(
        key=f"project_id:{PROJECT_ID}",
        value=LiteLLM_ProjectTableCachedObj(project_id=PROJECT_ID, metadata={"tags": tags}),
    )


def _key(models: list[str], **fields: object) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(token=hash_token("sk-routing-key"), models=models, **fields)


async def _virtual_key_sign_in(token: UserAPIKeyAuth, body: dict[str, object], path: str = CHAT) -> UserAPIKeyAuth:
    return await validate_resolved_virtual_key(
        request=_request(path, body),
        request_data=body,
        valid_token=token,
        api_key="sk-routing-key",
        route=path,
        start_time=datetime.now(timezone.utc),
        parent_otel_span=None,
        end_user_id=None,
        end_user_params={},
        _end_user_object=None,
    )


# F0 and F6, the virtual-key path: the key check reads the account the request, the key's team (read after the key
# was cached) or its project selects
@pytest.mark.parametrize("carried_by", ["request", "team", "project"])
async def test_the_key_check_reads_the_account_the_request_its_team_or_its_project_selects(
    gateway: UserApiKeyCache, carried_by: str
) -> None:
    await _cache_team(gateway, [ASTRA] if carried_by == "team" else [])
    await _cache_project(gateway, [ASTRA] if carried_by == "project" else [])
    cached_key: Final = _key(["every-model"], team_id=TEAM_ID, team_metadata={}, project_id=PROJECT_ID)

    auth: Final = await _virtual_key_sign_in(
        cached_key, _body("eos-alpha", [ASTRA] if carried_by == "request" else None)
    )

    assert auth.routing_context == RequestRoutingContext(
        selected_account="astra-preview",
        routing_tags=(ASTRA,),
        inherited_tags=() if carried_by == "request" else (ASTRA,),
        provider_hint="openai",
    )
    assert cached_key.routing_context is None


async def test_without_an_account_the_key_check_refuses_the_bare_name(gateway: UserApiKeyCache) -> None:
    await _cache_team(gateway, [])

    with pytest.raises(ProxyException) as refused:
        await _virtual_key_sign_in(_key(["every-model"], team_id=TEAM_ID), _body("eos-alpha"))

    assert refused.value.type == ProxyErrorTypes.key_model_access_denied


# F0's control: a request the key check refuses has read its team and project, one database query on a miss
@pytest.mark.parametrize(("cached", "queries"), [(True, 0), (False, 1)])
async def test_a_refused_request_reads_its_team_and_project_before_the_key_check(
    gateway: UserApiKeyCache, cached: bool, queries: int
) -> None:
    if cached:
        await _cache_team(gateway, [])
        await _cache_project(gateway, [])
    prisma: Final = proxy_server.prisma_client
    prisma.db.query_first = AsyncMock(
        return_value={
            "user_row": None,
            "team_row": {"team_id": TEAM_ID, "metadata": {}, "models": [], "blocked": False, "members_with_roles": []},
            "membership_row": None,
            "organization_row": None,
            "project_row": {"project_id": PROJECT_ID, "metadata": {}, "models": []},
        }
    )

    with pytest.raises(ProxyException) as refused:
        await _virtual_key_sign_in(_key(["openai/*"], team_id=TEAM_ID, project_id=PROJECT_ID), _body("eos-alpha"))

    assert refused.value.type == ProxyErrorTypes.key_model_access_denied
    assert prisma.db.query_first.await_count == queries


# F6, the custom-auth path: its key check reads the account of the token's team and of the project it reads
@pytest.mark.parametrize("carried_by", ["team", "project"])
async def test_the_custom_auth_key_check_reads_the_account_of_its_team_or_project(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch, carried_by: str
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"custom_auth_run_common_checks": True})
    await _cache_team(gateway, [ASTRA] if carried_by == "team" else [])
    await _cache_project(gateway, [ASTRA] if carried_by == "project" else [])
    token: Final = UserAPIKeyAuth(
        models=["every-model"],
        team_id=TEAM_ID,
        team_metadata={"tags": [ASTRA]} if carried_by == "team" else {},
        project_id=PROJECT_ID,
    )
    body: Final = _body("eos-alpha")

    auth: Final = await _run_post_custom_auth_checks(
        valid_token=token, request=_request(CHAT, body), request_data=body, route=CHAT, parent_otel_span=None
    )

    assert auth.routing_context is not None
    assert (auth.routing_context.selected_account, auth.routing_context.provider_hint) == ("astra-preview", "openai")


# Round 2, Sol 6: the custom-auth path routes from the live team read, not from a stale team copy on the token
async def test_the_custom_auth_path_reads_the_live_team_tags(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"custom_auth_run_common_checks": True})
    await _cache_team(gateway, [ASTRA], models=["every-model"])
    token: Final = UserAPIKeyAuth(models=["every-model"], team_id=TEAM_ID, team_metadata={})
    body: Final = _body("eos-alpha")

    auth: Final = await _run_post_custom_auth_checks(
        valid_token=token, request=_request(CHAT, body), request_data=body, route=CHAT, parent_otel_span=None
    )

    assert auth.routing_context is not None
    assert auth.routing_context.selected_account == "astra-preview"


async def test_virtual_key_keeps_native_team_fallback_when_no_routing_hooks_are_registered(
    gateway: UserApiKeyCache,
) -> None:
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks())
    team_table: Final = proxy_server.prisma_client.db.litellm_teamtable
    team_table.find_unique = AsyncMock(side_effect=ConnectionError("database unavailable"))
    token: Final = _key(
        [], team_id="native-degraded-team", team_models=["every-model"], team_metadata={"tags": [ASTRA]}
    )

    auth: Final = await _virtual_key_sign_in(token, _body("chat"))

    assert auth.routing_context is not None
    assert auth.routing_context.selected_account is None
    assert auth.routing_context.inherited_tags == (ASTRA,)
    team_table.find_unique.assert_awaited_once()


async def test_virtual_key_keeps_native_missing_project_behavior_without_routing_hooks(
    gateway: UserApiKeyCache,
) -> None:
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks())
    project_table: Final = proxy_server.prisma_client.db.litellm_projecttable
    project_table.find_unique = AsyncMock(return_value=None)
    token: Final = _key([], project_id="native-missing-project", project_metadata={"tags": [ASTRA]})

    auth: Final = await _virtual_key_sign_in(token, _body("chat"))

    assert auth.routing_context is not None
    assert auth.routing_context.selected_account is None
    assert auth.routing_context.inherited_tags == (ASTRA,)
    project_table.find_unique.assert_awaited_once()


async def test_ui_team_sentinel_does_not_require_a_team_row(gateway: UserApiKeyCache) -> None:
    token: Final = _key([], team_id=auth_module.UI_TEAM_ID)
    auth: Final = await _virtual_key_sign_in(token, _body("chat", [ASTRA]))
    assert auth.routing_context is not None
    assert auth.routing_context.selected_account == "astra-preview"


async def test_virtual_key_uses_last_good_team_row_for_routing_during_outage(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from litellm.proxy.common_utils.user_api_key_cache import (
        last_good_auth_entries_scope,
        last_good_reads_started_at,
        recall_last_good,
        remember_last_good,
    )

    cache: Final = UserApiKeyCache(in_memory_cache=InMemoryCache(), serve_last_good_entries=True)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    team_id: Final = "last-good-routing-team"
    team: Final = LiteLLM_TeamTableCachedObj(team_id=team_id, metadata={"tags": [ASTRA]})
    with last_good_reads_started_at(time.monotonic()):
        await remember_last_good(cache, f"team_id:{team_id}", team)
    assert await recall_last_good(cache, f"team_id:{team_id}", LiteLLM_TeamTableCachedObj) is not None
    team_table: Final = proxy_server.prisma_client.db.litellm_teamtable
    team_table.find_unique = AsyncMock(side_effect=ConnectionError("database unavailable"))
    token: Final = _key([], team_id=team_id, team_metadata={"tags": [HDO]})

    with last_good_auth_entries_scope() as scope:
        auth: Final = await _virtual_key_sign_in(token, _body("chat"))

    assert auth.routing_context is not None
    assert auth.routing_context.selected_account == "astra-preview"
    assert scope.served
    team_table.find_unique.assert_awaited_once()


@pytest.mark.parametrize("missing_team", [True, False], ids=["deleted-team", "database-unreachable"])
@pytest.mark.parametrize("enforce_common_checks", [False, True])
async def test_custom_auth_does_not_route_from_stale_team_tags_after_failed_team_lookup(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch, missing_team: bool, enforce_common_checks: bool
) -> None:
    from fastapi import HTTPException

    monkeypatch.setattr(proxy_server, "general_settings", {"custom_auth_run_common_checks": enforce_common_checks})
    team_table: Final = proxy_server.prisma_client.db.litellm_teamtable
    team_table.find_unique = (
        AsyncMock(return_value=None) if missing_team else AsyncMock(side_effect=ConnectionError("database unavailable"))
    )
    token: Final = UserAPIKeyAuth(
        models=[], team_id=f"unreadable-team-{missing_team}-{enforce_common_checks}", team_metadata={"tags": [ASTRA]}
    )
    body: Final = _body("eos-alpha")

    with pytest.raises(HTTPException):
        await _run_post_custom_auth_checks(
            valid_token=token, request=_request(CHAT, body), request_data=body, route=CHAT, parent_otel_span=None
        )
    team_table.find_unique.assert_awaited_once()


@pytest.mark.parametrize("missing_project", [True, False], ids=["deleted-project", "database-unreachable"])
@pytest.mark.parametrize("enforce_common_checks", [False, True])
async def test_custom_auth_does_not_route_from_stale_project_tags_after_failed_project_lookup(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch, missing_project: bool, enforce_common_checks: bool
) -> None:
    from fastapi import HTTPException

    monkeypatch.setattr(proxy_server, "general_settings", {"custom_auth_run_common_checks": enforce_common_checks})
    project_table: Final = proxy_server.prisma_client.db.litellm_projecttable
    project_table.find_unique = (
        AsyncMock(return_value=None)
        if missing_project
        else AsyncMock(side_effect=ConnectionError("database unavailable"))
    )
    token: Final = UserAPIKeyAuth(
        models=[],
        project_id=f"unreadable-project-{missing_project}-{enforce_common_checks}",
        project_metadata={"tags": [ASTRA]},
    )
    body: Final = _body("eos-alpha")

    with pytest.raises(HTTPException if missing_project else ConnectionError) as failure:
        await _run_post_custom_auth_checks(
            valid_token=token, request=_request(CHAT, body), request_data=body, route=CHAT, parent_otel_span=None
        )
    assert "project" in str(failure.value).lower() or isinstance(failure.value, ConnectionError)
    project_table.find_unique.assert_awaited_once()


@pytest.mark.parametrize("missing_team", [True, False], ids=["deleted-team", "database-unreachable"])
async def test_virtual_key_does_not_select_account_from_unavailable_team(
    gateway: UserApiKeyCache, missing_team: bool
) -> None:
    from fastapi import HTTPException

    team_table: Final = proxy_server.prisma_client.db.litellm_teamtable
    team_table.find_unique = (
        AsyncMock(return_value=None) if missing_team else AsyncMock(side_effect=ConnectionError("database unavailable"))
    )
    token: Final = _key(
        [],
        team_id=f"unavailable-virtual-team-{missing_team}",
        team_models=["every-model"],
        team_metadata={"tags": [ASTRA]},
    )

    with pytest.raises(HTTPException):
        await _virtual_key_sign_in(token, _body("eos-alpha"))
    team_table.find_unique.assert_awaited_once()


@pytest.mark.parametrize("missing_project", [True, False], ids=["deleted-project", "database-unreachable"])
async def test_virtual_key_does_not_select_account_from_unavailable_project(
    gateway: UserApiKeyCache, missing_project: bool
) -> None:
    from fastapi import HTTPException

    project_table: Final = proxy_server.prisma_client.db.litellm_projecttable
    project_table.find_unique = (
        AsyncMock(return_value=None)
        if missing_project
        else AsyncMock(side_effect=ConnectionError("database unavailable"))
    )
    token: Final = _key(
        [], project_id=f"unavailable-virtual-project-{missing_project}", project_metadata={"tags": [ASTRA]}
    )

    with pytest.raises(HTTPException if missing_project else ConnectionError):
        await _virtual_key_sign_in(token, _body("eos-alpha"))
    project_table.find_unique.assert_awaited_once()


@pytest.mark.parametrize("missing_project", [True, False], ids=["deleted-project", "database-unreachable"])
async def test_jwt_does_not_select_account_from_unavailable_project(gateway: UserApiKeyCache, missing_project: bool):
    from fastapi import HTTPException

    project_table: Final = proxy_server.prisma_client.db.litellm_projecttable
    project_table.find_unique = (
        AsyncMock(return_value=None)
        if missing_project
        else AsyncMock(side_effect=ConnectionError("database unavailable"))
    )
    token: Final = UserAPIKeyAuth(
        project_id=f"unavailable-jwt-project-{missing_project}", project_metadata={"tags": [ASTRA]}
    )
    body: Final = _body("eos-alpha")

    with pytest.raises(HTTPException if missing_project else ConnectionError):
        await auth_module._jwt_sign_in_and_enforce(  # pyright: ignore[reportPrivateUsage]  # JWT admission boundary
            valid_token=token,
            request_data=body,
            request=_request(CHAT, body),
            route=CHAT,
            llm_router=proxy_server.llm_router,
            model_max_budget_limiter=MagicMock(),
        )
    project_table.find_unique.assert_awaited_once()


# F6, the box identity-token path: a custom auth that resolves the caller to a virtual key through
# validate_resolved_virtual_key, so the key check there reads the account of the key's team
async def test_a_custom_auth_that_resolves_a_virtual_key_carries_the_account_of_its_team(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _cache_team(gateway, [ASTRA])
    body: Final = _body("eos-alpha")

    async def identity_token_sign_in(request: Request, api_key: str) -> UserAPIKeyAuth:
        return await validate_resolved_virtual_key(
            request=request,
            request_data=body,
            valid_token=_key(["every-model"], team_id=TEAM_ID, team_metadata={}),
            api_key=api_key,
            route=CHAT,
            start_time=datetime.now(timezone.utc),
            parent_otel_span=None,
            end_user_id=None,
            end_user_params={},
            _end_user_object=None,
        )

    monkeypatch.setattr(proxy_server, "user_custom_auth", identity_token_sign_in)

    auth: Final = await user_api_key_auth(request=_request(CHAT, body), api_key="Bearer box-identity-token")

    assert auth.routing_context is not None
    assert auth.routing_context.selected_account == "astra-preview"


# Round 3, Sol 4: with enable_post_custom_auth_checks unset, a custom auth's token reaches the sign-in wrapper as the
# callback returned it, and the wrapper routes from the live team read, not from the team copy on that token
async def test_a_custom_auth_token_routes_from_the_live_team_without_post_auth_checks(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _cache_team(gateway, [ASTRA])
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", False, raising=False)

    async def stale_team_copy(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(models=["every-model"], team_id=TEAM_ID, team_metadata={"tags": [HDO]})

    monkeypatch.setattr(proxy_server, "user_custom_auth", stale_team_copy)

    auth: Final = await user_api_key_auth(request=_request(CHAT, _body("eos-alpha")), api_key="Bearer custom-token")

    assert auth.routing_context is not None
    assert auth.routing_context.selected_account == "astra-preview"


# F6, the JWT path: it returns before validate_resolved_virtual_key, so the sign-in wrapper prepares its routing from
# the team the JWT resolves to, and LiteLLM's checks after it run with that account's provider in force
async def test_a_jwt_caller_signs_in_with_the_account_its_team_selects_in_force(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    team: Final = LiteLLM_TeamTableCachedObj(team_id=TEAM_ID, metadata={"tags": [ASTRA]}, models=["every-model"])
    await gateway.async_set_cache(key=f"team_id:{TEAM_ID}", value=team)
    jwt_handler: Final = MagicMock()
    jwt_handler.is_jwt.return_value = True
    jwt_handler.litellm_jwtauth = LiteLLM_JWTAuth()
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_jwt_auth": True})
    monkeypatch.setattr(proxy_server, "jwt_handler", jwt_handler)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(
        JWTAuthManager,
        "auth_builder",
        AsyncMock(
            return_value={
                "is_proxy_admin": False,
                "team_object": team,
                "user_object": None,
                "end_user_object": None,
                "org_object": None,
                "token": "jwt",
                "team_id": TEAM_ID,
                "user_id": "routing-jwt-user",
                "user_email": None,
                "end_user_id": None,
                "org_id": None,
                "team_membership": None,
                "jwt_claims": {"sub": "routing-jwt-user"},
            }
        ),
    )
    body: Final = _body("eos-alpha")
    hints_in_force: Final[list[str | None]] = []
    common_checks: Final = auth_module.common_checks

    async def recording_common_checks(**kwargs: object) -> bool:
        hints_in_force.append(current_provider_hint())
        return await common_checks(**kwargs)

    monkeypatch.setattr(auth_module, "common_checks", recording_common_checks)

    auth: Final = await user_api_key_auth(request=_request(CHAT, body), api_key="Bearer eyJhbGciOiJSUzI1NiJ9.e30.sig")

    assert auth.routing_context == RequestRoutingContext(
        selected_account="astra-preview", routing_tags=(ASTRA,), inherited_tags=(ASTRA,), provider_hint="openai"
    )
    assert hints_in_force == ["openai"]
    assert current_provider_hint() is None


# F6m: the master key returns before validate_resolved_virtual_key, so its routing is prepared in the sign-in wrapper,
# on a request-scoped copy of the cached master-key object: the next request with no account selects none
async def test_the_master_key_carries_the_account_its_request_selects(gateway: UserApiKeyCache) -> None:
    body: Final = _body("eos-alpha")

    auth: Final = await user_api_key_auth(
        request=_request(CHAT, body, {"x-litellm-tags": ASTRA}), api_key=f"Bearer {MASTER_KEY}"
    )
    await asyncio.sleep(0)
    next_request: Final = await user_api_key_auth(request=_request(CHAT, body), api_key=f"Bearer {MASTER_KEY}")

    assert auth.routing_context == RequestRoutingContext(
        selected_account="astra-preview", routing_tags=(ASTRA,), inherited_tags=(), provider_hint="openai"
    )
    assert next_request.routing_context == RequestRoutingContext(
        selected_account=None, routing_tags=(), inherited_tags=(), provider_hint=None
    )


@pytest.mark.parametrize(
    "route", [MESSAGES, "/v1/messages/count_tokens", "/v1/responses/input_tokens", "/utils/token_counter"]
)
@pytest.mark.parametrize(
    ("tags", "expected_account"),
    [([ASTRA], "astra-preview"), ([], None)],
    ids=["tagged", "untagged"],
)
async def test_master_sign_in_normalizes_claude_model_in_the_selected_provider(
    gateway: UserApiKeyCache,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    tags: list[str],
    expected_account: str | None,
) -> None:
    scoped: Final = Router(
        model_list=[
            {
                "model_name": "openai/routing-scope-*",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-fake"},
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", scoped)
    seen_tags: Final[list[tuple[str, ...]]] = []

    def select_account(routing_tags: tuple[str, ...]) -> AccountPolicyResult:
        seen_tags.append(routing_tags)
        return account_policy(routing_tags)

    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=select_account))
    encoded: Final = "claude-router-726f7574696e672d73636f70652d70726f6265"
    expected_model: Final = "routing-scope-probe" if expected_account is not None else encoded
    request: Final = _request(route, _body(encoded, tags))

    auth: Final = await user_api_key_auth(request=request, api_key=f"Bearer {MASTER_KEY}")

    assert auth.routing_context is not None
    assert auth.routing_context.selected_account == expected_account
    assert await request.json() == _body(expected_model, tags)
    assert seen_tags == [tuple(tags)]


# F9/F10: a request's routing context never survives the key cache, so an auth object that carried one cannot hand
# its account to a later request through the cache, in memory or in Redis
async def test_the_key_cache_drops_a_requests_routing_context(gateway: UserApiKeyCache) -> None:
    from litellm.proxy.auth.auth_checks import cache_key_object

    context: Final = RequestRoutingContext(
        selected_account="astra-preview", routing_tags=(ASTRA,), inherited_tags=(), provider_hint="openai"
    )
    signed_in: Final = _key(["every-model"]).model_copy(
        update={"routing_context": context, "routing_caller_tags": (ASTRA,)}
    )
    cache_key: Final = hash_token(MASTER_KEY)

    await cache_key_object(
        hashed_token=cache_key, user_api_key_obj=signed_in, user_api_key_cache=gateway, proxy_logging_obj=None
    )
    stored: Final = await gateway.async_get_cache(key=cache_key)
    read_back: Final = await gateway.async_get_cache(key=cache_key, model_type=UserAPIKeyAuth)

    assert stored is not None
    assert "astra-preview" not in str(stored)
    assert read_back is not None
    assert read_back.token == signed_in.token
    assert (read_back.routing_context, read_back.routing_caller_tags) == (None, ())


# Round 3, Sol 6: a request signed in through the sign-in wrapper (here the master key) keeps its own tags as the spend
# logs' caller_tags, beside the account its routing context selects
async def test_the_master_key_keeps_the_callers_tags_for_the_spend_logs(gateway: UserApiKeyCache) -> None:
    body: Final = _body("eos-alpha", [ASTRA, "nightly-eval"])
    request: Final = _request(CHAT, body)

    auth: Final = await user_api_key_auth(request=request, api_key=f"Bearer {MASTER_KEY}")
    data: Final = await add_litellm_data_to_request(
        data=dict(body), request=request, user_api_key_dict=auth, proxy_config=MagicMock(), general_settings={}
    )

    assert auth.routing_context is not None
    assert auth.routing_context.selected_account == "astra-preview"
    assert data["metadata"]["caller_tags"] == (ASTRA, "nightly-eval")


async def test_the_master_key_preflight_refuses_another_accounts_deployment_before_common_checks(
    gateway: UserApiKeyCache,
) -> None:
    REQUEST_ROUTING_REGISTRY.set(
        RequestRoutingHooks(account_policy=account_policy, preflight=PreflightLog(frozenset({"hdo-select"})))
    )
    body: Final = _body("hdo-select")

    with pytest.raises(ProxyException) as refused:
        await user_api_key_auth(request=_request(CHAT, body, {"x-litellm-tags": ASTRA}), api_key=f"Bearer {MASTER_KEY}")

    assert (refused.value.type, refused.value.code) == (ProxyErrorTypes.routing_preflight_denied, "403")


@pytest.mark.parametrize(
    "path",
    [
        "/v1/messages/count_tokens",
        "/claude_code_gateway/v1/messages/count_tokens",
        "/models/hdo-select:countTokens",
        "/v1beta/models/hdo-select:countTokens",
        "/utils/token_counter",
        "/responses/input_tokens",
        "/v1/responses/input_tokens",
        "/openai/v1/responses/input_tokens",
    ],
)
async def test_count_sign_in_prepares_the_account_without_preflighting_the_model(
    gateway: UserApiKeyCache, path: str
) -> None:
    refusing: Final = PreflightLog(frozenset({"hdo-select"}))
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=account_policy, preflight=refusing))
    request: Final = _request(path, _body("hdo-select", [ASTRA]))

    auth: Final = await user_api_key_auth(request=request, api_key=f"Bearer {MASTER_KEY}")

    assert auth.routing_context is not None
    assert auth.routing_context.selected_account == "astra-preview"
    assert refusing.targets == []


# F6b: every list, information and inference route signs in with the context, the preflight refuses nothing on a list
# or information route, and a bad account tag is LiteLLM's 400 there too
@pytest.mark.parametrize(
    ("path", "model"),
    [("/v1/models", "hdo-select"), ("/v1/models/hdo-select", None), ("/model/info", None), (CHAT, "eos-alpha")],
)
async def test_each_list_information_and_inference_route_carries_the_routing_context(
    gateway: UserApiKeyCache, path: str, model: str | None
) -> None:
    refusing: Final = PreflightLog(frozenset({"hdo-select"}))
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=account_policy, preflight=refusing))
    body: Final = _body(model) if model is not None else None

    by_master_key: Final = await user_api_key_auth(
        request=_request(path, body, {"x-litellm-tags": ASTRA}), api_key=f"Bearer {MASTER_KEY}"
    )
    by_virtual_key: Final = await _virtual_key_sign_in(_key([]), {**(body or {}), "tags": [ASTRA]}, path)

    assert by_master_key.routing_context is not None
    assert by_master_key.routing_context.selected_account == "astra-preview"
    assert by_virtual_key.routing_context is not None
    assert by_virtual_key.routing_context.selected_account == "astra-preview"
    assert refusing.targets == []


@pytest.mark.parametrize("path", ["/v1/models", CHAT, "/v1/messages/count_tokens"])
async def test_a_bad_account_tag_is_refused_at_sign_in(gateway: UserApiKeyCache, path: str) -> None:
    body: Final = _body("eos-alpha") if path != "/v1/models" else None

    with pytest.raises(ProxyException) as refused:
        await user_api_key_auth(
            request=_request(path, body, {"x-litellm-tags": f"{PREFIX}nobody"}), api_key=f"Bearer {MASTER_KEY}"
        )

    assert (refused.value.type, refused.value.code) == (ProxyErrorTypes.bad_request_error, "400")


async def test_a_request_with_the_context_removed_fails_closed_with_the_defined_500(gateway: UserApiKeyCache) -> None:
    request: Final = _request(CHAT, _body("eos-alpha"))

    with pytest.raises(RoutingContextMissing) as missing:
        await add_litellm_data_to_request(
            data=_body("eos-alpha"), request=request, user_api_key_dict=UserAPIKeyAuth(), proxy_config=MagicMock()
        )
    response: Final = await openai_exception_handler(request, missing.value)

    assert response.status_code == 500
    assert json.loads(response.body) == {
        "error": {
            "type": "routing_context_missing",
            "code": "500",
            "message": "litellm prepared no routing context for this request",
        }
    }


# F9: the provider hint is the request's own, so two requests selecting different accounts each read their own in
# every reader, whichever of them signs in first
@pytest.mark.parametrize("paused", ["astra-preview", "hdo"])
async def test_concurrent_requests_each_read_their_own_account(
    gateway: UserApiKeyCache, router: Router, paused: str
) -> None:
    await _cache_team(gateway, [])
    release: Final = asyncio.Event()
    holding: Final = asyncio.Event()
    observed: Final[dict[str, tuple[str | None, tuple[str, ...]]]] = {}

    def user_of(account: str) -> str:
        return f"routing-user-{account}-while-{paused}-waits"

    async def find_user(**query: object) -> None:
        where: Final = query["where"]
        user: Final = where["user_id"] if isinstance(where, dict) else ""
        if user == user_of(paused):
            holding.set()
            await release.wait()
        observed[user] = (
            current_provider_hint(),
            tuple(deployment["model_info"]["id"] for deployment in router.get_model_list(model_name="eos-alpha") or []),
        )

    prisma: Final = proxy_server.prisma_client
    prisma.db.query_first = AsyncMock(side_effect=RuntimeError("no prefetch"))
    prisma.db.litellm_usertable.find_unique = find_user

    async def sign_in(account: str) -> UserAPIKeyAuth:
        return await _virtual_key_sign_in(
            _key(["every-model"], user_id=user_of(account), team_id=TEAM_ID),
            _body("eos-alpha", [f"{PREFIX}{account}"]),
        )

    first: Final = asyncio.create_task(sign_in(paused))
    await asyncio.wait((first, asyncio.create_task(holding.wait())), return_when=asyncio.FIRST_COMPLETED)
    assert not first.done(), first.exception() if first.done() else None
    other: Final = await sign_in("hdo" if paused == "astra-preview" else "astra-preview")
    release.set()
    held: Final = await first

    assert {auth.routing_context.selected_account for auth in (held, other) if auth.routing_context} == {
        "astra-preview",
        "hdo",
    }
    assert held.routing_context is not None
    assert held.routing_context.selected_account == paused
    assert observed == {
        user_of("astra-preview"): ("openai", ("astra-select",)),
        user_of("hdo"): ("anthropic", ("hdo-select",)),
    }


# The hint gives a provider only to a bare name LiteLLM cannot place: a name LiteLLM knows keeps its own provider, and
# a name that names a family LiteLLM does not know stays unrouted, whichever account the request selects
def test_the_provider_hint_applies_only_to_a_bare_name_litellm_cannot_place(
    router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "anthropic_models", {*litellm.anthropic_models, "routing-known-model"})

    with provider_hint_scope("openai"):
        known: Final = tuple(
            deployment["model_info"]["id"]
            for deployment in router.get_model_list(model_name="routing-known-model") or []
        )
        other_family: Final = router.get_model_list(model_name="unknown-family/eos-alpha")

    assert known == ("hdo-select",)
    assert not other_family


def test_the_group_info_cache_answers_each_provider_hint_with_its_own_group(router: Router) -> None:
    def providers(hint: str) -> list[str] | None:
        with provider_hint_scope(hint):
            info: Final = router.cached_model_group_info("eos-alpha")
        return info.providers if info is not None else None

    first: Final = (providers("openai"), providers("anthropic"))
    router._cached_get_model_group_info.cache_clear()  # pyright: ignore[reportPrivateUsage]  # the other order
    second: Final = (providers("anthropic"), providers("openai"))

    assert first == (["openai"], ["anthropic"])
    assert second == (["anthropic"], ["openai"])
    router._cached_get_model_group_info.cache_clear()  # pyright: ignore[reportPrivateUsage]  # a fresh entry
    outside_any_request: Final = router._cached_get_model_group_info(  # pyright: ignore[reportPrivateUsage]  # its entry
        "eos-alpha", "anthropic"
    )
    assert outside_any_request is not None
    assert outside_any_request.providers == ["anthropic"]


# F10: the router routes by the tags and the provider sign-in prepared, so a tag a guardrail writes into the metadata
# afterwards changes neither the selected account nor the deployment, for a named group and for a bare name
@pytest.mark.parametrize(("model", "deployment"), [("chat", "chat-astra"), ("eos-alpha", "astra-select")])
async def test_a_tag_written_after_sign_in_changes_neither_the_account_nor_the_deployment(
    gateway: UserApiKeyCache, router: Router, model: str, deployment: str
) -> None:
    body: Final = _body(model, [ASTRA])
    request: Final = _request(CHAT, body)
    with provider_hint_scope(None):
        auth: Final = await _virtual_key_sign_in(_key([]), dict(body))
    data: Final = await add_litellm_data_to_request(
        data=dict(body), request=request, user_api_key_dict=auth, proxy_config=MagicMock(), general_settings={}
    )

    data["metadata"]["tags"].append(HDO)
    picks: Final = {
        (await router.async_get_available_deployment(model=model, request_kwargs=data, messages=body["messages"]))[
            "model_info"
        ]["id"]
        for _ in range(8)
    }

    assert current_provider_hint() is None
    assert picks == {deployment}
    assert data["metadata"]["user_api_key_auth"].routing_context.selected_account == "astra-preview"


# F11: enforce_router_settings_fallback_access gives the registered preflight each saved fallback target, resolved,
# and answers its refusal
async def test_each_saved_fallback_target_meets_the_preflight_and_its_refusal_is_answered(
    gateway: UserApiKeyCache, router: Router
) -> None:
    preflight: Final = PreflightLog(frozenset({"hdo-select"}))
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=account_policy, preflight=preflight))
    body: Final = _body("chat", [ASTRA])
    auth: Final = await _virtual_key_sign_in(_key([]), dict(body))
    request_data: Final = {
        **body,
        "router_settings_override": {"fallbacks": [{"chat": ["astra-select", "hdo-select"]}]},
    }

    with pytest.raises(ProxyException) as refused:
        await enforce_router_settings_fallback_access(
            request_data=request_data, valid_token=auth, general_settings={}, llm_router=router, request=_request(CHAT)
        )

    assert (refused.value.type, refused.value.code) == (ProxyErrorTypes.routing_preflight_denied, "403")
    assert [
        (account, target.kind, target.model, target.deployment.model_info.id if target.deployment else None)
        for account, target, _ in preflight.targets
    ] == [
        ("astra-preview", "saved_fallback", "astra-select", "astra-select"),
        ("astra-preview", "saved_fallback", "hdo-select", "hdo-select"),
    ]


# Round 2, Sol 1: the zero-cost budget-skip cache is keyed by model and provider hint, so a free account and a paid
# account that share a bare name do not share one cached answer
@pytest.mark.parametrize(("first", "second"), [("openai", "anthropic"), ("anthropic", "openai")])
def test_the_zero_cost_cache_answers_each_account_separately(first: str, second: str) -> None:
    from litellm.proxy.auth.auth_checks import is_model_cost_zero

    free_then_paid: Final = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "k",
                    "input_cost_per_token": 0,
                    "output_cost_per_token": 0,
                },
                "model_info": {"id": "free-openai"},
            },
            {
                "model_name": "anthropic/*",
                "litellm_params": {
                    "model": "anthropic/*",
                    "api_key": "k",
                    "input_cost_per_token": 1e-6,
                    "output_cost_per_token": 1e-6,
                },
                "model_info": {"id": "paid-anthropic"},
            },
        ]
    )

    def is_free(provider: str) -> bool:
        with provider_hint_scope(provider):
            return is_model_cost_zero("zerocost-probe", free_then_paid)

    assert is_free(first) is (first == "openai")
    assert is_free(second) is (second == "openai")
    assert is_free(first) is (first == "openai")


# Round 2, Opus 2: a key model check that runs after sign-in returned reads the account the token signed in for, even
# when sign-in's own scope has been reset
async def test_a_key_check_after_sign_in_reads_the_tokens_own_account(gateway: UserApiKeyCache) -> None:
    from litellm.proxy.auth.auth_checks import can_key_call_resolved_model

    body: Final = _body("eos-alpha", [ASTRA])
    auth: Final = await _virtual_key_sign_in(_key(["every-model"]), dict(body))

    with provider_hint_scope(None):
        await can_key_call_resolved_model(
            model="eos-alpha", llm_model_list=None, valid_token=auth, llm_router=proxy_server.llm_router
        )
        assert current_provider_hint() is None
        with pytest.raises(ProxyException):
            await can_key_call_resolved_model(
                model="eos-alpha",
                llm_model_list=None,
                valid_token=_key(["every-model"]),
                llm_router=proxy_server.llm_router,
            )


# Round 2, Sol 3: the preflight sees the deployment an alias resolves to, not the alias the caller sent
async def test_the_preflight_sees_the_deployment_an_alias_resolves_to(gateway: UserApiKeyCache, router: Router) -> None:
    refusing: Final = PreflightLog(frozenset({"hdo-select"}))
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=account_policy, preflight=refusing))
    key: Final = _key([], aliases={"my-haiku": "hdo-select"})
    body: Final = _body("my-haiku", [HDO])

    with pytest.raises(ProxyException) as refused:
        await _virtual_key_sign_in(key, dict(body))

    assert refused.value.type == ProxyErrorTypes.routing_preflight_denied
    assert [target.model for _, target, _ in refusing.targets] == ["hdo-select"]


def _aliased_router(monkeypatch: pytest.MonkeyPatch, aliases: dict[str, str]) -> Router:
    aliased: Final = Router(model_list=MODEL_LIST, enable_tag_filtering=True, model_group_alias=aliases)
    monkeypatch.setattr(proxy_server, "llm_router", aliased)
    return aliased


# Round 3, Sol 3: the request setup applies the team's aliases before the key's, so the preflight sees the deployment a
# team alias resolves to
async def test_the_preflight_sees_the_deployment_a_team_alias_resolves_to(gateway: UserApiKeyCache) -> None:
    refusing: Final = PreflightLog(frozenset({"hdo-select"}))
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=account_policy, preflight=refusing))
    key: Final = _key([], team_model_aliases={"team-haiku": "hdo-select"})

    with pytest.raises(ProxyException) as refused:
        await _virtual_key_sign_in(key, _body("team-haiku", [HDO]))

    assert refused.value.type == ProxyErrorTypes.routing_preflight_denied
    assert [target.model for _, target, _ in refusing.targets] == ["hdo-select"]


async def test_the_completion_default_is_the_deployment_sign_in_preflights(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"completion_model": "hdo-select"})
    refusing: Final = PreflightLog(frozenset({"hdo-select"}))
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=account_policy, preflight=refusing))
    body: Final = _body("chat", [ASTRA])

    with pytest.raises(ProxyException) as refused:
        await user_api_key_auth(request=_request(CHAT, body), api_key=f"Bearer {MASTER_KEY}")

    assert refused.value.type == ProxyErrorTypes.routing_preflight_denied
    assert [target.model for _, target, _ in refusing.targets] == ["hdo-select"]


@pytest.mark.parametrize(
    ("path", "requested_model"), [(MESSAGES, "chat"), (CHAT, "chat,astra-select")], ids=["messages", "chat-batch"]
)
async def test_native_inference_preflights_the_completion_default(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch, path: str, requested_model: str
) -> None:
    from litellm.proxy import common_request_processing
    from litellm.proxy.anthropic_endpoints.endpoints import router as messages_router

    monkeypatch.setattr(proxy_server, "general_settings", {"completion_model": "hdo-select"})
    dispatched: Final[list[object]] = []

    async def stop_before_provider(*, data: Mapping[str, object], **_: object) -> None:
        dispatched.append(data.get("model"))
        raise ProxyException(message="Stopped before provider", type="test_dispatch", param=None, code=418)

    monkeypatch.setattr(common_request_processing, "route_request", stop_before_provider)
    app: Final = FastAPI()
    app.include_router(messages_router)
    app.add_api_route(CHAT, proxy_server.chat_completion, methods=["POST"])
    app.exception_handler(ProxyException)(openai_exception_handler)
    transport: Final = httpx.ASGITransport(app=app)
    body: Final = {**_body(requested_model, [ASTRA]), "max_tokens": 1}
    headers: Final = {"Authorization": f"Bearer {MASTER_KEY}"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        allowed: Final = await client.post(path, json=body, headers=headers)
        assert allowed.status_code == 418, allowed.text
        assert dispatched == ["hdo-select"]

        refusing: Final = PreflightLog(frozenset({"hdo-select"}))
        REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=account_policy, preflight=refusing))
        denied: Final = await client.post(path, json=body, headers=headers)

    assert denied.status_code == 403, denied.text
    assert [target.model for _, target, _ in refusing.targets] == ["hdo-select"]
    assert dispatched == ["hdo-select"]


async def test_the_preflight_skips_a_deleted_team_alias_just_as_dispatch_does(gateway: UserApiKeyCache) -> None:
    await _cache_team(gateway, [])
    refusing: Final = PreflightLog(frozenset({"hdo-select"}))
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=account_policy, preflight=refusing))
    key: Final = _key([], team_id=TEAM_ID, team_model_aliases={"hdo-select": f"model_name_{TEAM_ID}_deleted"})

    with pytest.raises(ProxyException) as refused:
        await _virtual_key_sign_in(key, _body("hdo-select", [ASTRA]))

    assert refused.value.type == ProxyErrorTypes.routing_preflight_denied
    assert [target.model for _, target, _ in refusing.targets] == ["hdo-select"]


# Round 3, Sol 3: the router serves a deployment id before it reads its own aliases, so a deployment id that is also a
# router alias reaches the preflight as that deployment
async def test_the_preflight_sees_a_deployment_id_that_a_router_alias_would_shadow(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    _aliased_router(monkeypatch, {"hdo-select": "chat"})
    refusing: Final = PreflightLog(frozenset({"hdo-select"}))
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=account_policy, preflight=refusing))

    with pytest.raises(ProxyException) as refused:
        await _virtual_key_sign_in(_key([]), _body("hdo-select", [ASTRA]))

    assert refused.value.type == ProxyErrorTypes.routing_preflight_denied
    assert [
        (target.model, target.deployment.model_info.id if target.deployment else None)
        for _, target, _ in refusing.targets
    ] == [("hdo-select", "hdo-select")]


# Round 3, Sol 3: a request fallback and a batch member reach the preflight as the group the router alias serves
@pytest.mark.parametrize(
    ("named_by", "kind"), [("fallbacks", "fallback"), ("batch", "batch_member")], ids=["fallback", "batch-member"]
)
async def test_the_preflight_sees_the_group_a_router_alias_serves_a_fallback_or_batch_member(
    gateway: UserApiKeyCache, monkeypatch: pytest.MonkeyPatch, named_by: str, kind: str
) -> None:
    _aliased_router(monkeypatch, {"chat-alias": "chat"})
    refusing: Final = PreflightLog(frozenset({"chat"}))
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(account_policy=account_policy, preflight=refusing))
    body: Final = (
        {**_body("eos-alpha", [ASTRA]), "fallbacks": ["chat-alias"]}
        if named_by == "fallbacks"
        else _body("eos-alpha,chat-alias", [ASTRA])
    )

    with pytest.raises(ProxyException) as refused:
        await _virtual_key_sign_in(_key([]), dict(body))

    assert refused.value.type == ProxyErrorTypes.routing_preflight_denied
    assert (kind, "chat") in [(target.kind, target.model) for _, target, _ in refusing.targets]


# Round 2, Sol 4 and Opus 1: a Gemini generateContent call under /models/ reaches the preflight; a model-list or
# model-detail read does not
@pytest.mark.parametrize(
    ("path", "refused"),
    [
        ("/models/hdo-select:generateContent", True),
        ("/v1beta/models/hdo-select:streamGenerateContent", True),
        ("/v1/models/hdo-select", False),
        ("/models/hdo-select", False),
    ],
)
async def test_a_model_action_under_models_reaches_the_preflight_but_a_read_does_not(
    gateway: UserApiKeyCache, path: str, refused: bool
) -> None:
    REQUEST_ROUTING_REGISTRY.set(
        RequestRoutingHooks(account_policy=account_policy, preflight=PreflightLog(frozenset({"hdo-select"})))
    )
    body: Final = {"contents": []}

    async def run() -> UserAPIKeyAuth:
        return await user_api_key_auth(
            request=_request(path, body, {"x-litellm-tags": ASTRA}), api_key=f"Bearer {MASTER_KEY}"
        )

    if refused:
        with pytest.raises(ProxyException) as denied:
            await run()
        assert denied.value.type == ProxyErrorTypes.routing_preflight_denied
    else:
        assert (await run()).routing_context is not None


# Round 2, Opus 3: the two callables load from general_settings.request_routing the way custom_auth loads, and sign-in
# calls both
async def test_the_request_routing_callables_load_from_general_settings(gateway: UserApiKeyCache) -> None:
    from litellm.proxy.auth.request_routing import load_request_routing_hooks

    hooks: Final = load_request_routing_hooks(
        {
            "account_policy": "tests.unit.proxy.auth.routing_hooks_fixture.account_policy",
            "preflight": "tests.unit.proxy.auth.routing_hooks_fixture.preflight",
        },
        config_file_path=None,
    )
    REQUEST_ROUTING_REGISTRY.set(hooks)
    from tests.unit.proxy.auth import routing_hooks_fixture

    routing_hooks_fixture.seen.clear()

    auth: Final = await _virtual_key_sign_in(_key([]), _body("astra-select", [ASTRA]))

    assert auth.routing_context is not None
    assert auth.routing_context.selected_account == "astra-preview"
    assert routing_hooks_fixture.seen == ["account_policy", "preflight"]


async def test_a_json_array_body_preserves_path_parameters_for_sign_in(gateway: UserApiKeyCache) -> None:
    from litellm.proxy.auth.user_api_key_auth import (
        _read_request_body_deferring_parse_failure,  # pyright: ignore[reportPrivateUsage]  # sign-in body boundary
    )

    request: Final = _request("/v1/messages/batch", None)
    request.scope["path_params"] = {"model": "path-model"}
    request.scope["query_string"] = b"tenant=example"
    request._body = b'[{"model": "eos-alpha"}]'  # pyright: ignore[reportPrivateUsage]  # the socket body

    parsed, error = await _read_request_body_deferring_parse_failure(request)
    assert error is None
    assert parsed["model"] == "path-model"
    assert parsed["tenant"] == "example"
    assert await request.body() == b'[{"model": "eos-alpha"}]'

    auth: Final = await user_api_key_auth(request=request, api_key=f"Bearer {MASTER_KEY}")
    assert auth.routing_context == RequestRoutingContext(
        selected_account=None, routing_tags=(), inherited_tags=(), provider_hint=None
    )
