# Test the following scenarios:
# 1. Generate a Key, and use it to make a call


import asyncio
import base64
import copy
import hashlib
import itertools
import json
import logging
import re
import threading
import time
import traceback
from collections.abc import Awaitable, Callable, Coroutine, ItemsView, Iterator, KeysView, Mapping, ValuesView
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone, tzinfo
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Final, NoReturn, get_args
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import httpx
import pytest
import respx
import tiktoken
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, JsonValue
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

load_dotenv()

# this file is to test litellm/proxy


from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import litellm
from litellm import Router
from litellm._logging import verbose_proxy_logger
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.integrations.custom_logger import CustomLogger, Span
from litellm.llms.anthropic.count_tokens import handler as anthropic_count_tokens_handler
from litellm.llms.base_llm.base_utils import BaseTokenCounter
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.bedrock.count_tokens.bedrock_token_counter import BedrockTokenCounter
from litellm.llms.bedrock.count_tokens.handler import BedrockCountTokensHandler
from litellm.llms.bedrock.count_tokens.kimi_k3 import (
    KIMI_K3_RANKS_SHA256,
    KimiK3Encodings,
    KimiK3TokenizerSource,
    kimi_k3_template_tokens,
    kimi_k3_tokens,
    load_kimi_k3_encoding,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.gemini.count_tokens import handler as gemini_count_tokens_handler
from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler import VertexAIPartnerModelsTokenCounter
from litellm.proxy import litellm_pre_call_utils
from litellm.proxy._types import (
    LiteLLM_TeamTableCachedObj,
    LitellmUserRoles,
    ProxyException,
    TokenCountRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.anthropic_endpoints.endpoints import (
    count_tokens as anthropic_count_tokens,
)
from litellm.proxy.auth.request_routing import REQUEST_ROUTING_REGISTRY
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.token_count_settings import (
    ProviderCountFailure,
    TokenCountModel,
    TokenCountSettings,
    cost_map_entry,
)
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.hooks.responses_id_security import ResponsesIDSecurity
from litellm.proxy.google_endpoints.endpoints import _google_count_tokens_request
from litellm.proxy.proxy_server import (
    _estimate_or_provider_error,
    _provider_token_count,
    _try_provider_token_count,
    count_request_tokens,
    token_counter,
)
from litellm.proxy.proxy_server import app as proxy_app
from litellm.router_utils.common_utils import get_request_team_id, is_proxy_admin_request
from litellm.router_utils.pre_call_checks.deployment_affinity_check import DeploymentAffinityCheck
from litellm.rust_bridge.fork_guard import ForkedAfterNativeRuntimeStarted
from litellm.types.llms.openai import AllMessageValues
from litellm.types.proxy.request_routing import (
    PreflightRefusal,
    PreflightTarget,
    RequestRoutingContext,
    RequestRoutingHooks,
)
from litellm.types.router import OptionalPreCallChecks, RouterRateLimitError
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem
from litellm.types.utils import (
    ADDRESSED_RESPONSE_ID_FIELD,
    CallTypes,
    SelectTokenizerResponse,
    SpecialEnums,
    TokenCountMessagesFormat,
    TokenCountResponse,
)
from tests.unit.proxy.auth.signed_in import signed_in, signed_in_override


def _hugging_face_offline() -> NoReturn:
    raise OSError("unit tests never download the Kimi K3 tokenizer")


@pytest.fixture(autouse=True)
def _kimi_k3_tokenizer_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "_KIMI_K3_ENCODINGS",
        KimiK3Encodings(
            source=KimiK3TokenizerSource(ranks_path=_hugging_face_offline, sha256=KIMI_K3_RANKS_SHA256),
            retry_after_seconds=60,
        ),
    )


@pytest.fixture
def bedrock_sonnet_5_5_mapped_as_on_main() -> Iterator[None]:
    entries: Final = {
        name: {
            "litellm_provider": "bedrock_converse",
            "mode": "chat",
            "token_count_model": {"model": count_model, "region": "us-east-1"},
        }
        for name, count_model in (
            ("anthropic.claude-sonnet-5-5", "anthropic.claude-opus-5-5"),
            ("us.anthropic.claude-sonnet-5-5", "us.anthropic.claude-opus-5-5"),
        )
    }
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(litellm, "model_cost", {**litellm.model_cost, **entries})
        litellm.utils._invalidate_model_cost_lowercase_map()
        yield
    litellm.utils._invalidate_model_cost_lowercase_map()


@pytest.mark.asyncio
async def test_vLLM_token_counting():
    """
    Test Token counter for vLLM models
    - User passes model="special-alias"
    - token_counter should infer that special_alias -> maps to wolfram/miquliz-120b-v2.0
    -> token counter should use hugging face tokenizer
    """

    llm_router = Router(
        model_list=[
            {
                "model_name": "special-alias",
                "litellm_params": {
                    "model": "openai/wolfram/miquliz-120b-v2.0",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                },
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    response = await token_counter(
        request=TokenCountRequest(
            model="special-alias",
            messages=[{"role": "user", "content": "hello"}],
        )
    )

    print("response: ", response)

    assert response.tokenizer_type == "openai_tokenizer"  # SHOULD use the default tokenizer
    assert response.model_used == "wolfram/miquliz-120b-v2.0"


@pytest.mark.asyncio
async def test_token_counting_model_not_in_model_list():
    """
    Test Token counter - when a model is not in model_list
    -> should use the default OpenAI tokenizer
    """

    llm_router = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4",
                },
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    response = await token_counter(
        request=TokenCountRequest(
            model="special-alias",
            messages=[{"role": "user", "content": "hello"}],
        )
    )

    print("response: ", response)

    assert response.tokenizer_type == "openai_tokenizer"  # SHOULD use the OpenAI tokenizer
    assert response.model_used == "special-alias"


@pytest.mark.asyncio
async def test_gpt_token_counting():
    """
    Test Token counter
    -> should work for gpt-4
    """

    llm_router = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4",
                },
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    response = await token_counter(
        request=TokenCountRequest(
            model="gpt-4",
            messages=[{"role": "user", "content": "hello"}],
        )
    )

    print("response: ", response)

    assert response.tokenizer_type == "openai_tokenizer"  # SHOULD use the OpenAI tokenizer
    assert response.request_model == "gpt-4"


@pytest.mark.asyncio
async def test_anthropic_messages_count_tokens_endpoint():
    """
    Test /v1/messages/count_tokens endpoint with Anthropic model
    - Should return response in Anthropic format: {"input_tokens": <count>}
    - Should work as wrapper around internal token_counter function
    """
    from unittest.mock import MagicMock

    from fastapi import Request

    from litellm.proxy.anthropic_endpoints.endpoints import count_tokens

    # Mock request object
    mock_request = MagicMock(spec=Request)
    mock_request_data = {
        "model": "claude-3-sonnet-20240229",
        "messages": [{"role": "user", "content": "Hello Claude!"}],
    }

    # Mock the _read_request_body function
    async def mock_read_request_body(request):
        return mock_request_data

    # Mock UserAPIKeyAuth
    mock_user_api_key_dict = MagicMock()

    # Patch the _read_request_body function
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    # Mock the internal token_counter function to return a controlled response
    async def mock_token_counter(
        request,
        call_endpoint=False,
        messages_format="openai",
        output_format=None,
        routing=None,
    ):
        assert call_endpoint == True, "Should be called with call_endpoint=True for Anthropic endpoint"
        assert request.model == "claude-3-sonnet-20240229"
        assert request.messages == [{"role": "user", "content": "Hello Claude!"}]

        from litellm.types.utils import TokenCountResponse

        return TokenCountResponse(
            total_tokens=15,
            request_model="claude-3-sonnet-20240229",
            model_used="claude-3-sonnet-20240229",
            tokenizer_type="openai_tokenizer",
        )

    # Patch the imported token_counter function from proxy_server
    import litellm.proxy.proxy_server as proxy_server

    original_token_counter = proxy_server.count_request_tokens
    proxy_server.count_request_tokens = mock_token_counter

    try:
        # Call the endpoint
        response = await count_tokens(mock_request, mock_user_api_key_dict)

        # Verify response format matches Anthropic spec
        assert isinstance(response, dict)
        assert "input_tokens" in response
        assert response["input_tokens"] == 15
        assert len(response) == 1  # Should only contain input_tokens

        print("✅ Anthropic endpoint test passed!")

    finally:
        # Restore original functions
        anthropic_endpoints.read_request_body = original_read_request_body
        proxy_server.count_request_tokens = original_token_counter


@pytest.mark.asyncio
async def test_anthropic_messages_count_tokens_with_non_anthropic_model():
    """
    Test /v1/messages/count_tokens endpoint with non-Anthropic model (GPT-4)
    - Should still work and return Anthropic format
    - Should call internal token_counter with from_anthropic_endpoint=True
    """
    from unittest.mock import MagicMock

    from fastapi import Request

    from litellm.proxy.anthropic_endpoints.endpoints import count_tokens

    # Mock request object
    mock_request = MagicMock(spec=Request)
    mock_request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello GPT!"}],
    }

    # Mock the _read_request_body function
    async def mock_read_request_body(request):
        return mock_request_data

    # Mock UserAPIKeyAuth
    mock_user_api_key_dict = MagicMock()

    # Patch the _read_request_body function
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    # Mock the internal token_counter function to return a controlled response
    async def mock_token_counter(
        request,
        call_endpoint=True,
        messages_format="openai",
        output_format=None,
        routing=None,
    ):
        assert call_endpoint == True, "Should be called with call_endpoint=True for Anthropic endpoint"
        assert request.model == "gpt-4"
        assert request.messages == [{"role": "user", "content": "Hello GPT!"}]

        from litellm.types.utils import TokenCountResponse

        return TokenCountResponse(
            total_tokens=12,
            request_model="gpt-4",
            model_used="gpt-4",
            tokenizer_type="openai_tokenizer",
        )

    # Patch the imported token_counter function from proxy_server
    import litellm.proxy.proxy_server as proxy_server

    original_token_counter = proxy_server.count_request_tokens
    proxy_server.count_request_tokens = mock_token_counter

    try:
        # Call the endpoint
        response = await count_tokens(mock_request, mock_user_api_key_dict)

        # Verify response format matches Anthropic spec
        assert isinstance(response, dict)
        assert "input_tokens" in response
        assert response["input_tokens"] == 12
        assert len(response) == 1  # Should only contain input_tokens

        print("✅ Non-Anthropic model test passed!")

    finally:
        # Restore original functions
        anthropic_endpoints.read_request_body = original_read_request_body
        proxy_server.count_request_tokens = original_token_counter


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (400, 401, 403, 404, 429, 500))
@pytest.mark.parametrize(
    ("model", "count_url"),
    (
        ("anthropic/claude-sonnet-5-5", "https://api.anthropic.com/v1/messages/count_tokens"),
        ("openai/gpt-6.1-sol", "https://api.openai.com/v1/responses/input_tokens"),
    ),
)
async def test_provider_errors_return_labelled_local_estimates(
    monkeypatch: pytest.MonkeyPatch, status_code: int, model: str, count_url: str
) -> None:
    messages: Final = [
        {"role": "user", "content": "Count the whole request locally when the count API is unavailable."}
    ]
    router: Final = Router(
        model_list=[{"model_name": "counted", "litellm_params": {"model": model, "api_key": "test-count-key"}}]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "disable_token_counter", False)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")

    with respx.mock(assert_all_called=True) as upstream:
        upstream.post(count_url).mock(
            return_value=httpx.Response(
                status_code, json={"type": "error", "error": {"type": "api_error", "message": "Count unavailable"}}
            )
        )
        counted: Final = await token_counter(
            request=TokenCountRequest(model="counted", messages=messages), call_endpoint=True
        )

    assert counted.total_tokens == litellm.token_counter(model=model.split("/", 1)[1], messages=messages)
    assert counted.count_source == "local_estimate"
    assert counted.error is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "part",
    (
        {"fileData": {"mimeType": "image/png", "fileUri": "gs://bucket/image.png"}},
        {"inlineData": {"mimeType": "image/png", "data": "aW1hZ2U="}},
        {"text": "Reasoning about the request", "thought": True},
    ),
)
async def test_google_provider_errors_preserve_legacy_translated_message_estimates(
    monkeypatch: pytest.MonkeyPatch, part: dict[str, JsonValue]
) -> None:
    model: Final = "openai/gpt-6.1-sol"
    request: Final = _google_count_tokens_request(
        "counted", {"contents": [{"role": "user", "parts": [{"text": "Describe this"}, part]}]}
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "counted", "litellm_params": {"model": model, "api_key": "test-key"}}]),
    )
    monkeypatch.setattr(litellm, "disable_token_counter", False)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    with respx.mock(assert_all_called=True) as upstream:
        upstream.post("https://api.openai.com/v1/responses/input_tokens").mock(
            return_value=httpx.Response(400, json={"error": {"message": "Count unavailable"}})
        )
        counted: Final = await token_counter(request=request, call_endpoint=True)
    assert counted.total_tokens == litellm.token_counter(model="gpt-6.1-sol", messages=request.messages)
    assert counted.count_source == "local_estimate"
    assert counted.error is False


_MESSAGES_BODY: Final = {"model": "counted", "messages": [{"role": "user", "content": "Hi"}]}
_MESSAGES_COUNT: Final = ("/v1/messages/count_tokens", _MESSAGES_BODY)
_RESPONSES_COUNT_BODY: Final = {"model": "counted", "input": "Hi"}
_GOOGLE_COUNT_BODY: Final = {"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]}
_ESTIMATE_COUNT: Final = ("/utils/token_counter", _MESSAGES_BODY)
_TOKEN_COUNTER_COUNT: Final = ("/utils/token_counter?call_endpoint=true", _MESSAGES_BODY)
_EVERY_COUNT_ROUTE: Final = (
    _MESSAGES_COUNT,
    ("/v1/responses/input_tokens", _RESPONSES_COUNT_BODY),
    ("/responses/input_tokens", _RESPONSES_COUNT_BODY),
    ("/openai/v1/responses/input_tokens", _RESPONSES_COUNT_BODY),
    ("/v1beta/models/counted:countTokens", _GOOGLE_COUNT_BODY),
    ("/models/counted:countTokens", _GOOGLE_COUNT_BODY),
    _TOKEN_COUNTER_COUNT,
)
_MESSAGES_AND_MODEL_CALL: Final = pytest.param(
    _MESSAGES_COUNT, ("/v1/messages", {**_MESSAGES_BODY, "max_tokens": 8}), id="messages"
)
_RESPONSES_AND_MODEL_CALL: Final = pytest.param(
    ("/v1/responses/input_tokens", _RESPONSES_COUNT_BODY), ("/v1/responses", _RESPONSES_COUNT_BODY), id="responses"
)
# No Google pair: a :generateContent call keeps its tags in `metadata` while the router's generic path reads the
# `litellm_metadata` it adds, so that model call routes untagged on every request
_COUNT_AND_MODEL_CALL: Final = (
    _MESSAGES_AND_MODEL_CALL,
    _RESPONSES_AND_MODEL_CALL,
    pytest.param(_TOKEN_COUNTER_COUNT, ("/chat/completions", _MESSAGES_BODY), id="token counter"),
)
_DEFAULT_HOST: Final = "default.count.test"
_SELECTED_HOST: Final = "selected.count.test"
_REGEX_HOST: Final = "regex.count.test"
_TEAM_ID: Final = "team-count"
_ANTHROPIC_MESSAGE: Final = {
    "id": "msg_count",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5-5",
    "content": [{"type": "text", "text": "Hi"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 7, "output_tokens": 1},
}


def _deployment(
    host: str, model_info: Mapping[str, object] = MappingProxyType({}), **routing: object
) -> dict[str, object]:
    return {
        "model_name": "counted",
        "litellm_params": {
            "model": "anthropic/claude-sonnet-5-5",
            "api_key": f"{host}-key",
            "api_base": f"https://{host}",
            **routing,
        },
        "model_info": dict(model_info),
    }


_TAGGED_POOL: Final = (
    _deployment(_DEFAULT_HOST, tags=["default"]),
    _deployment(_SELECTED_HOST, tags=["account:selected"]),
)
_REGEX_POOL: Final = (
    _deployment(_DEFAULT_HOST, tags=["default"]),
    _deployment(_REGEX_HOST, tag_regex=["^User-Agent: special/"]),
)
_ORDERED_POOL: Final = (
    _deployment(_DEFAULT_HOST, tags=["default"], order=2),
    _deployment(_SELECTED_HOST, tags=["account:selected"], order=1),
)
_RESERVED_FOR_THE_TEAM: Final = _deployment(
    _SELECTED_HOST,
    {"access_windows": [{"start": "09:00:00", "end": "17:00:00", "timezone": "UTC", "team_ids": [_TEAM_ID]}]},
    tags=["account:selected"],
)
_INSIDE_THE_RESERVATION: Final = datetime(2026, 1, 5, 12, 0, tzinfo=timezone.utc)


@dataclass(frozen=True, slots=True)
class _Routed:
    body: Mapping[str, object] = MappingProxyType({})
    headers: tuple[tuple[str, str], ...] = ()
    caller: UserAPIKeyAuth = field(default_factory=lambda: UserAPIKeyAuth(api_key="sk-caller"))
    deployments: tuple[Mapping[str, object], ...] = _TAGGED_POOL
    tag_filtering: bool = True
    team_router_settings: Mapping[str, object] | None = None
    local_counting: bool = True
    router_clock: datetime | None = None
    model_group_alias: Mapping[str, str] = MappingProxyType({})
    cooled_deployments: tuple[str, ...] = ()
    routing_strategy: str = "simple-shuffle"


def _frozen_clock(at: datetime) -> type[datetime]:
    class _Frozen(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:  # pyright: ignore[reportIncompatibleMethodOverride]  # datetime.now returns Self, the frozen instant is a plain datetime
            return at.astimezone(tz) if tz is not None else at

    return _Frozen


def _provider_answer(request: httpx.Request) -> httpx.Response:
    counted: Final = request.url.path.endswith("/count_tokens")
    return httpx.Response(200, json={"input_tokens": 7} if counted else _ANTHROPIC_MESSAGE)


def _post(
    monkeypatch: pytest.MonkeyPatch,
    route: tuple[str, Mapping[str, object]],
    routed: _Routed,
    auth_override: Callable[[Request], Awaitable[UserAPIKeyAuth]] | None = None,
) -> tuple[httpx.Response, tuple[str, ...]]:
    teams: Final = UserApiKeyCache()
    if routed.team_router_settings is not None:
        teams.set_cache(
            key=f"team_id:{_TEAM_ID}",
            value=LiteLLM_TeamTableCachedObj(team_id=_TEAM_ID, router_settings=dict(routed.team_router_settings)),
        )
        # get_team_object reads no cache, not even this one, without a database client
        monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", object())
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", teams)
    router: Final = Router(
        model_list=copy.deepcopy([dict(deployment) for deployment in routed.deployments]),
        enable_tag_filtering=routed.tag_filtering,
        model_group_alias=dict(routed.model_group_alias),
        routing_strategy=routed.routing_strategy,
    )
    for deployment_id in routed.cooled_deployments:
        router.cooldown_cache.add_deployment_to_cooldown(
            model_id=deployment_id,
            original_exception=Exception("the deployment is cooling"),
            exception_status=429,
            cooldown_time=60,
        )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "disable_token_counter", not routed.local_counting)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    if routed.router_clock is not None:
        monkeypatch.setattr(litellm.router, "datetime", _frozen_clock(routed.router_clock))
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setitem(
        proxy_app.dependency_overrides, user_api_key_auth, auth_override or signed_in_override(routed.caller)
    )
    path, body = route
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__regex=rf"^https://({_DEFAULT_HOST}|{_SELECTED_HOST}|{_REGEX_HOST})/").mock(
            side_effect=_provider_answer
        )
        response: Final = TestClient(proxy_app).post(path, json={**body, **routed.body}, headers=list(routed.headers))
        hosts: Final = tuple(call.request.url.host for call in upstream.calls)
    return response, hosts


def _hosts_counting(
    monkeypatch: pytest.MonkeyPatch, route: tuple[str, Mapping[str, object]], routed: _Routed
) -> tuple[str, ...]:
    response, hosts = _post(monkeypatch, route, routed)
    assert response.status_code == 200, response.text
    return hosts


@pytest.mark.parametrize("route", _EVERY_COUNT_ROUTE)
def test_a_count_tagged_for_an_account_is_counted_by_that_accounts_deployment_alone(
    monkeypatch: pytest.MonkeyPatch, route: tuple[str, Mapping[str, object]]
) -> None:
    hosts: Final = _hosts_counting(monkeypatch, route, _Routed(headers=(("x-litellm-tags", "account:selected"),)))

    assert hosts == (_SELECTED_HOST,)


@pytest.mark.parametrize("route", _EVERY_COUNT_ROUTE)
def test_a_count_uses_the_sign_in_context_after_request_tags_change(
    monkeypatch: pytest.MonkeyPatch, route: tuple[str, Mapping[str, object]]
) -> None:
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body, safe_set_request_parsed_body
    from litellm.types.proxy.request_routing import AccountSelection, RequestRoutingHooks

    seen: Final[list[str | None]] = []

    async def sign_in_then_change(request: Request) -> UserAPIKeyAuth:
        body: Final = await read_request_body(request)
        caller: Final = await signed_in(
            UserAPIKeyAuth(api_key="sk-caller"),
            request,
            body,
            hooks=RequestRoutingHooks(account_policy=lambda tags: AccountSelection(account="selected")),
        )
        assert caller.routing_context is not None
        seen.append(caller.routing_context.selected_account)
        safe_set_request_parsed_body(request, {**body, "tags": ["account:other"]})
        return caller

    response, hosts = _post(
        monkeypatch, route, _Routed(body={"tags": ["account:selected"]}), auth_override=sign_in_then_change
    )

    assert seen == ["selected"]
    assert (response.status_code, hosts) == (200, (_SELECTED_HOST,)), response.text


@pytest.mark.parametrize("route", _EVERY_COUNT_ROUTE)
def test_a_count_uses_the_provider_hint_sign_in_prepared_for_a_bare_model(
    monkeypatch: pytest.MonkeyPatch, route: tuple[str, Mapping[str, object]]
) -> None:
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body
    from litellm.types.proxy.request_routing import AccountSelection, RequestRoutingHooks

    async def sign_in_with_hint(request: Request) -> UserAPIKeyAuth:
        return await signed_in(
            UserAPIKeyAuth(api_key="sk-caller"),
            request,
            await read_request_body(request),
            hooks=RequestRoutingHooks(
                account_policy=lambda tags: AccountSelection(account="selected", provider_hint="anthropic")
            ),
        )

    selected: Final = _deployment(_SELECTED_HOST, tags=["account:selected"])
    params: Final = selected["litellm_params"]
    assert isinstance(params, dict)
    wildcard: Final = {
        **selected,
        "model_name": "anthropic/*",
        "litellm_params": {**params, "model": "anthropic/*"},
    }
    response, hosts = _post(
        monkeypatch,
        _addressed_to(route, "eos-alpha"),
        _Routed(body={"tags": ["account:selected"]}, deployments=(wildcard,)),
        auth_override=sign_in_with_hint,
    )

    assert (response.status_code, hosts) == (200, (_SELECTED_HOST,)), response.text


@pytest.mark.parametrize("route", _EVERY_COUNT_ROUTE)
def test_a_count_with_no_sign_in_routing_context_fails_closed(
    monkeypatch: pytest.MonkeyPatch, route: tuple[str, Mapping[str, object]]
) -> None:
    async def without_context(request: Request) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key="sk-caller")

    response, hosts = _post(
        monkeypatch, route, _Routed(headers=(("x-litellm-tags", "account:selected"),)), auth_override=without_context
    )

    assert (response.status_code, hosts) == (500, ())
    assert "litellm prepared no routing context for this request" in response.text


@pytest.mark.parametrize("route", _EVERY_COUNT_ROUTE)
def test_an_untagged_count_is_counted_by_the_default_deployment(
    monkeypatch: pytest.MonkeyPatch, route: tuple[str, Mapping[str, object]]
) -> None:
    assert _hosts_counting(monkeypatch, route, _Routed()) == (_DEFAULT_HOST,)


_SAME_REQUEST: Final = (
    pytest.param(_Routed(), _DEFAULT_HOST, id="untagged"),
    pytest.param(_Routed(headers=(("x-litellm-tags", "account:selected"),)), _SELECTED_HOST, id="header"),
    pytest.param(
        _Routed(headers=(("x-litellm-tags", "account:selected"), ("x-litellm-tags", "account:other"))),
        _SELECTED_HOST,
        id="repeated header, the first copy selects",
    ),
    pytest.param(
        _Routed(headers=(("x-litellm-tags", "account:other"), ("x-litellm-tags", "account:selected"))),
        _DEFAULT_HOST,
        id="repeated header, the first copy does not select",
    ),
    pytest.param(_Routed(body={"metadata": {"tags": ["account:selected"]}}), _SELECTED_HOST, id="metadata"),
    pytest.param(
        _Routed(body={"litellm_metadata": {"tags": ["account:selected"]}}), _SELECTED_HOST, id="litellm_metadata"
    ),
    pytest.param(
        _Routed(body={"litellm_metadata": json.dumps({"tags": ["account:selected"]})}),
        _SELECTED_HOST,
        id="litellm_metadata as a JSON string",
    ),
    pytest.param(
        _Routed(body={"tags": ["account:selected"]}, headers=(("x-litellm-tags", "!account:selected"),)),
        _SELECTED_HOST,
        id="body tags over the header",
    ),
    pytest.param(
        _Routed(body={"metadata": {"tags": ["account:other"]}}, headers=(("x-litellm-tags", "account:selected"),)),
        _SELECTED_HOST,
        id="metadata tags beside the header",
    ),
    pytest.param(
        _Routed(caller=UserAPIKeyAuth(api_key="sk-caller", metadata={"tags": ["account:selected"]})),
        _SELECTED_HOST,
        id="key tags",
    ),
    pytest.param(
        _Routed(caller=UserAPIKeyAuth(api_key="sk-caller", team_metadata={"tags": ["account:selected"]})),
        _SELECTED_HOST,
        id="team tags",
    ),
    pytest.param(
        _Routed(caller=UserAPIKeyAuth(api_key="sk-caller", project_metadata={"tags": ["account:selected"]})),
        _SELECTED_HOST,
        id="project tags",
    ),
    pytest.param(
        _Routed(headers=(("user-agent", "special/1"),), deployments=_REGEX_POOL),
        _REGEX_HOST,
        id="user agent a tag_regex matches",
    ),
    pytest.param(
        _Routed(headers=(("user-agent", "special/1"), ("x-litellm-tags", "lane:unknown")), deployments=_REGEX_POOL),
        _REGEX_HOST,
        id="user agent a tag_regex matches beside a tag",
    ),
    pytest.param(
        _Routed(
            caller=UserAPIKeyAuth(api_key="sk-caller", router_settings={"enable_tag_filtering": True}),
            deployments=_ORDERED_POOL,
            tag_filtering=False,
        ),
        _DEFAULT_HOST,
        id="key turns tag filtering on",
    ),
    pytest.param(
        _Routed(
            caller=UserAPIKeyAuth(api_key="sk-caller", team_id=_TEAM_ID),
            deployments=_ORDERED_POOL,
            tag_filtering=False,
            team_router_settings={"enable_tag_filtering": True},
        ),
        _DEFAULT_HOST,
        id="team turns tag filtering on",
    ),
    pytest.param(
        _Routed(
            caller=UserAPIKeyAuth(api_key="sk-caller", team_id=_TEAM_ID, router_settings={"num_retries": 0}),
            deployments=_ORDERED_POOL,
            tag_filtering=False,
            team_router_settings={"enable_tag_filtering": True},
        ),
        _SELECTED_HOST,
        id="key router settings outrank the team's",
    ),
    pytest.param(
        _Routed(
            headers=(("x-litellm-tags", "account:selected"),),
            caller=UserAPIKeyAuth(api_key="sk-caller", team_id=_TEAM_ID),
            deployments=(_deployment(_DEFAULT_HOST, tags=["default"]), _RESERVED_FOR_THE_TEAM),
            router_clock=_INSIDE_THE_RESERVATION,
        ),
        _SELECTED_HOST,
        id="a deployment reserved for the caller's team",
    ),
    pytest.param(
        _Routed(
            headers=(("x-litellm-tags", "account:selected"),),
            caller=UserAPIKeyAuth(api_key="sk-caller", user_role=LitellmUserRoles.PROXY_ADMIN),
            deployments=(_deployment(_SELECTED_HOST, {"team_id": _TEAM_ID}, tags=["account:selected"]),),
        ),
        _SELECTED_HOST,
        id="a proxy admin on a team's deployment",
    ),
)


@pytest.mark.parametrize(("count_route", "model_call_route"), _COUNT_AND_MODEL_CALL)
@pytest.mark.parametrize(("routed", "picked"), _SAME_REQUEST)
def test_a_count_reaches_the_deployment_a_model_call_with_the_same_request_reaches(
    monkeypatch: pytest.MonkeyPatch,
    count_route: tuple[str, Mapping[str, object]],
    model_call_route: tuple[str, Mapping[str, object]],
    routed: _Routed,
    picked: str,
) -> None:
    _, model_call_hosts = _post(monkeypatch, model_call_route, routed)
    _, count_hosts = _post(monkeypatch, count_route, routed)

    assert (frozenset(model_call_hosts), frozenset(count_hosts)) == ({picked}, {picked})


# No token counter pair: /chat/completions replaces a `metadata` that is not an object with {} before its pre-call,
# while the other model calls parse a JSON-encoded one as add_litellm_data_to_request does
@pytest.mark.parametrize(("count_route", "model_call_route"), (_MESSAGES_AND_MODEL_CALL, _RESPONSES_AND_MODEL_CALL))
def test_a_count_reads_the_tags_of_metadata_sent_as_a_json_string_as_a_model_call_does(
    monkeypatch: pytest.MonkeyPatch,
    count_route: tuple[str, Mapping[str, object]],
    model_call_route: tuple[str, Mapping[str, object]],
) -> None:
    routed: Final = _Routed(body={"metadata": json.dumps({"tags": ["account:selected"]})})
    _, model_call_hosts = _post(monkeypatch, model_call_route, routed)
    _, count_hosts = _post(monkeypatch, count_route, routed)

    assert (frozenset(model_call_hosts), frozenset(count_hosts)) == ({_SELECTED_HOST}, {_SELECTED_HOST})


def _refused_tags(response: httpx.Response) -> str | None:
    refused: Final = re.search(r"tags=(\[[^\]]*\])", response.text)
    return refused.group(1) if refused else None


@pytest.mark.parametrize(("count_route", "model_call_route"), _COUNT_AND_MODEL_CALL)
@pytest.mark.parametrize("local_counting", (True, False), ids=("local counting", "no local counting"))
@pytest.mark.parametrize(
    "refused",
    (
        _Routed(headers=(("x-litellm-tags", "&account:missing"),)),
        _Routed(body={"metadata": {"tags": ["&account:missing"]}, "litellm_metadata": {"tags": ["account:selected"]}}),
        _Routed(
            body={
                "metadata": {"tags": ["&account:missing", "&account:missing"]},
                "litellm_metadata": {"tags": ["&account:missing", "&account:missing"]},
            }
        ),
        _Routed(
            headers=(("x-litellm-tags", "account:selected"),),
            caller=UserAPIKeyAuth(api_key="sk-caller", models=["group-a"]),
            deployments=(
                _deployment(_DEFAULT_HOST, {"access_groups": ["group-a"]}, tags=["default"]),
                _deployment(_SELECTED_HOST, {"access_groups": ["group-b"]}, tags=["account:selected"]),
            ),
        ),
    ),
    ids=("header", "both metadata buckets", "a tag repeated in a bucket", "a tag served outside the key's access group"),
)
def test_a_count_whose_tags_no_deployment_serves_is_refused_as_the_model_call_is(
    monkeypatch: pytest.MonkeyPatch,
    count_route: tuple[str, Mapping[str, object]],
    model_call_route: tuple[str, Mapping[str, object]],
    local_counting: bool,
    refused: _Routed,
) -> None:
    routed: Final = replace(refused, local_counting=local_counting)
    model_call, model_call_hosts = _post(monkeypatch, model_call_route, routed)
    count, count_hosts = _post(monkeypatch, count_route, routed)

    assert (model_call.is_error, model_call_hosts, _refused_tags(model_call) is not None) == (True, (), True)
    assert (count.status_code, count_hosts, _refused_tags(count)) == (
        model_call.status_code,
        (),
        _refused_tags(model_call),
    )


_TAG_ROUTING_FIELDS: Final = ("tags", "inherited_tags", "user_agent")
_CALLER_ROUTING_FIELDS: Final = ("user_api_key_team_id", "user_api_key_hash", "user_api_key_user_id")
_ROUTER_SETTING_FIELDS: Final = ("routing_strategy", "_router_weights", "previous_response_id", "enable_tag_filtering")


def _router_pick_inputs(request_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    routing_bucket: Final = request_kwargs.get("litellm_metadata" if "litellm_metadata" in request_kwargs else "metadata")
    tag_fields: Final = routing_bucket if isinstance(routing_bucket, Mapping) else MappingProxyType({})
    buckets: Final = tuple(
        bucket
        for bucket in (request_kwargs.get("metadata"), request_kwargs.get("litellm_metadata"))
        if isinstance(bucket, Mapping)
    )
    caller_fields: Final = {
        name: next((bucket[name] for bucket in buckets if bucket.get(name) is not None), None)
        for name in (*_CALLER_ROUTING_FIELDS, "user_api_key_auth", "model_group")
    }
    auth: Final = caller_fields["user_api_key_auth"]
    return {
        **{name: tag_fields.get(name) for name in _TAG_ROUTING_FIELDS},
        **{name: caller_fields[name] for name in _CALLER_ROUTING_FIELDS},
        "access": (auth.models, auth.team_models, auth.user_role) if isinstance(auth, UserAPIKeyAuth) else None,
        "router's team": get_request_team_id(request_kwargs),
        "router's proxy admin": is_proxy_admin_request(request_kwargs),
        "router's affinity key": DeploymentAffinityCheck.get_user_key_from_request_kwargs(request_kwargs),
        "router's session": DeploymentAffinityCheck._get_session_id_from_request_kwargs(dict(request_kwargs)),  # pyright: ignore[reportPrivateUsage]  # the session id exactly as the router's affinity step reads it
        "model group": request_kwargs.get("model") or caller_fields["model_group"],
        **{name: request_kwargs.get(name) for name in _ROUTER_SETTING_FIELDS},
    }


class _PickInputs(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen: tuple[Mapping[str, object], ...] = ()

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list,
        messages: list[AllMessageValues] | None,
        request_kwargs: dict | None = None,
        parent_otel_span: Span | None = None,
    ) -> list[dict]:
        self.seen = (*self.seen, _router_pick_inputs(request_kwargs or {}))
        return healthy_deployments


_IDENTIFIED: Final = UserAPIKeyAuth(
    api_key="sk-caller",
    key_alias="count-key",
    user_id="count-user",
    team_id=_TEAM_ID,
    org_id="count-org",
    models=["counted"],
    metadata={"tags": ["account:selected"]},
)
_TAGGED: Final = (("x-litellm-tags", "account:selected"),)
_ANTHROPIC_SESSION: Final = "e96634a3-fa28-4083-b354-55542e2dca01"
_ANTHROPIC_USER_ID: Final = f"user_abc_account_x_session_{_ANTHROPIC_SESSION}"
_BAGGAGE: Final = ("baggage", "session.id=bag-session-0001")
_SAME_PICK_INPUTS: Final = (
    pytest.param(_Routed(headers=(("x-litellm-tags", "account:selected"),)), id="header"),
    pytest.param(_Routed(body={"metadata": {"tags": ["account:selected"]}}), id="metadata bucket"),
    pytest.param(_Routed(body={"litellm_metadata": {"tags": ["account:selected"]}}), id="litellm_metadata bucket"),
    pytest.param(
        _Routed(body={"metadata": {"tags": ["account:other"]}, "litellm_metadata": {"tags": ["account:selected"]}}),
        id="both buckets",
    ),
    pytest.param(
        _Routed(headers=(("x-litellm-tags", "account:selected"), ("x-litellm-agent-id", "agent-from-header"))),
        id="agent id header",
    ),
    pytest.param(_Routed(headers=(("x-litellm-tags", "account:other"),), caller=_IDENTIFIED), id="key and team identity"),
    pytest.param(
        _Routed(
            headers=(("x-litellm-tags", "account:selected"),),
            caller=UserAPIKeyAuth(api_key="sk-caller", router_settings={"enable_tag_filtering": True}),
            tag_filtering=False,
        ),
        id="key turns tag filtering on",
    ),
    pytest.param(
        _Routed(headers=(("x-litellm-tags", "account:selected"), ("x-litellm-session-id", "session-from-header"))),
        id="session id header",
    ),
    pytest.param(
        _Routed(
            headers=(("x-litellm-tags", "account:selected"),),
            caller=UserAPIKeyAuth(
                api_key="sk-caller",
                router_settings={"routing_strategy": "simple-shuffle", "weights": {"counted": {"selected": 1}}},
            ),
        ),
        id="key routing strategy and weights",
    ),
    pytest.param(_Routed(headers=_TAGGED, body={"litellm_session_id": "top-0001"}), id="body litellm_session_id"),
    pytest.param(
        _Routed(headers=_TAGGED, body={"litellm_session_id": "top-0001", "metadata": {"session_id": "meta-0001"}}),
        id="litellm_session_id beside metadata.session_id",
    ),
    pytest.param(
        _Routed(
            headers=_TAGGED,
            body={"metadata": {"session_id": "meta-0001"}, "litellm_metadata": {"session_id": "lm-0001"}},
        ),
        id="session ids in both buckets",
    ),
    pytest.param(_Routed(headers=_TAGGED, body={"metadata": {"session_id": 123456789}}), id="numeric session id"),
    pytest.param(
        _Routed(headers=_TAGGED, body={"metadata": {"user_id": _ANTHROPIC_USER_ID}}), id="Anthropic metadata.user_id"
    ),
    pytest.param(_Routed(headers=(*_TAGGED, _BAGGAGE)), id="baggage"),
    pytest.param(
        _Routed(headers=(*_TAGGED, _BAGGAGE), body={"litellm_session_id": "top-0001"}),
        id="baggage beside litellm_session_id",
    ),
)


def _first_picks(
    monkeypatch: pytest.MonkeyPatch,
    count_route: tuple[str, Mapping[str, object]],
    model_call_route: tuple[str, Mapping[str, object]],
    routed: _Routed,
) -> tuple[tuple[Mapping[str, object], ...], tuple[Mapping[str, object], ...]]:
    model_call_picks: Final = _PickInputs()
    monkeypatch.setattr(litellm, "callbacks", [*litellm.callbacks, model_call_picks])
    _post(monkeypatch, model_call_route, replace(routed, caller=routed.caller.model_copy(deep=True)))
    count_picks: Final = _PickInputs()
    monkeypatch.setattr(litellm, "callbacks", [*litellm.callbacks[:-1], count_picks])
    _post(monkeypatch, count_route, replace(routed, caller=routed.caller.model_copy(deep=True)))
    return model_call_picks.seen[:1], count_picks.seen[:1]


@pytest.mark.parametrize(("count_route", "model_call_route"), _COUNT_AND_MODEL_CALL)
@pytest.mark.parametrize("routed", _SAME_PICK_INPUTS)
def test_a_tagged_count_hands_the_router_the_pick_inputs_a_model_call_hands_it(
    monkeypatch: pytest.MonkeyPatch,
    count_route: tuple[str, Mapping[str, object]],
    model_call_route: tuple[str, Mapping[str, object]],
    routed: _Routed,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    model_call_picks, count_picks = _first_picks(monkeypatch, count_route, model_call_route, routed)

    assert model_call_picks and model_call_picks[0]["tags"]
    assert count_picks == model_call_picks


@pytest.mark.parametrize(("count_route", "model_call_route"), (_MESSAGES_AND_MODEL_CALL, _RESPONSES_AND_MODEL_CALL))
@pytest.mark.parametrize(
    "metadata",
    ({"session_id": "json-session-0001"}, {"user_id": _ANTHROPIC_USER_ID}),
    ids=("session_id", "Anthropic user_id"),
)
def test_a_tagged_count_reads_the_session_of_metadata_sent_as_a_json_string_as_a_model_call_does(
    monkeypatch: pytest.MonkeyPatch,
    count_route: tuple[str, Mapping[str, object]],
    model_call_route: tuple[str, Mapping[str, object]],
    metadata: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    model_call_picks, count_picks = _first_picks(
        monkeypatch, count_route, model_call_route, _Routed(headers=_TAGGED, body={"metadata": json.dumps(metadata)})
    )

    assert model_call_picks and model_call_picks[0]["router's session"]
    assert count_picks == model_call_picks


@pytest.mark.parametrize(("count_route", "model_call_route"), _COUNT_AND_MODEL_CALL)
@pytest.mark.parametrize("local_counting", (True, False), ids=("local counting", "no local counting"))
def test_a_tagged_count_the_router_refuses_for_another_teams_reservation_gets_the_model_calls_answer(
    monkeypatch: pytest.MonkeyPatch,
    count_route: tuple[str, Mapping[str, object]],
    model_call_route: tuple[str, Mapping[str, object]],
    local_counting: bool,
) -> None:
    routed: Final = _Routed(
        headers=(("x-litellm-tags", "account:selected"),),
        caller=UserAPIKeyAuth(api_key="sk-caller", team_id="team-other"),
        deployments=(_RESERVED_FOR_THE_TEAM,),
        local_counting=local_counting,
        router_clock=_INSIDE_THE_RESERVATION,
    )
    model_call, model_call_hosts = _post(monkeypatch, model_call_route, routed)
    count, count_hosts = _post(monkeypatch, count_route, routed)

    assert (model_call.is_error, model_call_hosts, "reserved for another team" in model_call.text) == (True, (), True)
    assert (count.status_code, count_hosts, "reserved for another team" in count.text) == (
        model_call.status_code,
        (),
        True,
    )


@pytest.mark.parametrize("route", _EVERY_COUNT_ROUTE)
@pytest.mark.parametrize("tag_filtering_override", (None, False, True), ids=("no override", "off", "on"))
def test_an_untagged_count_the_router_cannot_route_still_counts_locally(
    monkeypatch: pytest.MonkeyPatch, route: tuple[str, Mapping[str, object]], tag_filtering_override: bool | None
) -> None:
    settings: Final = {} if tag_filtering_override is None else {"enable_tag_filtering": tag_filtering_override}
    response, hosts = _post(
        monkeypatch,
        route,
        _Routed(
            caller=UserAPIKeyAuth(api_key="sk-caller", router_settings=settings),
            deployments=({**_deployment(_DEFAULT_HOST, tags=["account:selected"]), "model_name": "other"},),
        ),
    )

    assert (response.status_code, hosts) == (200, ()), response.text


class _FailingPick(CustomLogger):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error: Final = error

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list,
        messages: list[AllMessageValues] | None,
        request_kwargs: dict | None = None,
        parent_otel_span: Span | None = None,
    ) -> list[dict]:
        raise self.error


@pytest.mark.parametrize("route", _EVERY_COUNT_ROUTE)
@pytest.mark.parametrize(
    ("refusal", "status", "text"),
    (
        (HTTPException(status_code=403, detail="pinned to another deployment"), 403, "pinned to another deployment"),
        (HTTPException(status_code=401, detail="no access to this deployment"), 401, "no access to this deployment"),
        (
            ProxyException(message="refused by the access check", type="auth_error", param=None, code=403),
            403,
            "refused by the access check",
        ),
        (
            litellm.PermissionDeniedError(
                message="refused by the permission check",
                model="counted",
                llm_provider="",
                response=httpx.Response(403, request=httpx.Request("POST", "https://refused.count.test")),
            ),
            403,
            "refused by the permission check",
        ),
        (
            litellm.BadRequestError(message="refused by the filter", model="counted", llm_provider=""),
            400,
            "refused by the filter",
        ),
        (
            HTTPException(status_code=403, detail="pinned elsewhere. There are no healthy deployments for this model"),
            403,
            "pinned elsewhere",
        ),
    ),
    ids=("filter 403", "filter 401", "proxy exception 403", "permission denied", "bad request", "403 naming no healthy"),
)
def test_an_untagged_count_whose_pick_is_refused_answers_the_refusal(
    monkeypatch: pytest.MonkeyPatch,
    route: tuple[str, Mapping[str, object]],
    refusal: Exception,
    status: int,
    text: str,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_FailingPick(refusal)])

    response, hosts = _post(monkeypatch, route, _Routed(deployments=_IDENTIFIED_POOL))

    assert (response.status_code, hosts, text in response.text) == (status, (), True), response.text


@pytest.mark.parametrize(("count_route", "model_call_route"), _COUNT_AND_MODEL_CALL)
def test_a_tagged_count_whose_pick_finds_nothing_available_answers_what_the_model_call_answers(
    monkeypatch: pytest.MonkeyPatch,
    count_route: tuple[str, Mapping[str, object]],
    model_call_route: tuple[str, Mapping[str, object]],
) -> None:
    cooling: Final = RouterRateLimitError(
        model="counted", cooldown_time=5, enable_pre_call_checks=False, cooldown_list=["d"]
    )
    monkeypatch.setattr(litellm, "callbacks", [_FailingPick(cooling)])
    routed: Final = _Routed(headers=_TAGGED, deployments=_IDENTIFIED_POOL)

    model_call, model_call_hosts = _post(monkeypatch, model_call_route, routed)
    count, count_hosts = _post(monkeypatch, count_route, routed)

    assert (model_call.status_code, model_call_hosts) == (429, ()), model_call.text
    assert (count.status_code, count_hosts) == (429, ()), count.text


@pytest.mark.parametrize("route", _EVERY_COUNT_ROUTE)
@pytest.mark.parametrize(
    "unavailable",
    (
        RouterRateLimitError(model="counted", cooldown_time=5, enable_pre_call_checks=False, cooldown_list=["d"]),
        HTTPException(status_code=429, detail="the group is drained"),
    ),
    ids=("cooling down", "drained 429"),
)
def test_an_untagged_count_whose_pick_finds_nothing_available_still_counts_locally(
    monkeypatch: pytest.MonkeyPatch, route: tuple[str, Mapping[str, object]], unavailable: Exception
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_FailingPick(unavailable)])

    response, hosts = _post(monkeypatch, route, _Routed(deployments=_IDENTIFIED_POOL))

    assert (response.status_code, hosts) == (200, ()), response.text


@pytest.mark.parametrize(
    ("router_enabled", "group_override", "matched_status"),
    [(True, None, 429), (False, None, 200), (False, True, 429), (True, False, 200)],
    ids=["router-enabled", "router-disabled", "group-enabled", "group-disabled"],
)
@pytest.mark.parametrize("aliased", (False, True), ids=("direct", "alias"))
def test_only_a_matching_user_agent_makes_an_unavailable_count_pick_strict(
    monkeypatch: pytest.MonkeyPatch,
    router_enabled: bool,
    group_override: bool | None,
    matched_status: int,
    aliased: bool,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_FailingPick(HTTPException(status_code=429, detail="count pool drained"))])
    default_model: Final = _deployment(_DEFAULT_HOST, {"enable_tag_filtering": group_override}, tags=["default"])
    model_group: Final = "resolved-count-group" if aliased else "counted"
    matched: Final = _Routed(
        headers=(("user-agent", "special/1"),),
        deployments=tuple({**deployment, "model_name": model_group} for deployment in (default_model, _REGEX_POOL[1])),
        tag_filtering=router_enabled,
        model_group_alias={"counted": model_group} if aliased else MappingProxyType({}),
    )
    refused, refused_hosts = _post(monkeypatch, _MESSAGES_COUNT, matched)
    ordinary, ordinary_hosts = _post(
        monkeypatch, _MESSAGES_COUNT, replace(matched, headers=(("user-agent", "ordinary/1"),))
    )

    assert (refused.status_code, refused_hosts) == (matched_status, ()), refused.text
    assert (ordinary.status_code, ordinary_hosts) == (200, ()), ordinary.text
    assert ordinary.json()["litellm_count_source"] == "local_estimate"


def test_cooled_regex_deployment_does_not_hide_routing_intent_from_count(monkeypatch: pytest.MonkeyPatch) -> None:
    matched: Final = _Routed(
        headers=(("user-agent", "special/1"),),
        deployments=(
            {
                **_deployment(_DEFAULT_HOST, {"id": "cooled-pool", "enable_tag_filtering": True}, tags=["default"]),
                "model_name": "resolved-count-group",
            },
            {
                **_deployment(_REGEX_HOST, {"id": "cooled-regex"}, tag_regex=["^User-Agent: special/"]),
                "model_name": "resolved-count-group",
            },
        ),
        model_group_alias={"counted": "resolved-count-group"},
        tag_filtering=False,
        cooled_deployments=("cooled-pool", "cooled-regex"),
    )
    refused, refused_hosts = _post(monkeypatch, _MESSAGES_COUNT, matched)
    ordinary, ordinary_hosts = _post(
        monkeypatch, _MESSAGES_COUNT, replace(matched, headers=(("user-agent", "ordinary/1"),))
    )

    assert (refused.status_code, refused_hosts) == (429, ()), refused.text
    assert (ordinary.status_code, ordinary_hosts) == (200, ()), ordinary.text
    assert ordinary.json()["litellm_count_source"] == "local_estimate"


def test_lar1_count_uses_native_routing_intent_on_an_unavailable_pick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_FailingPick(HTTPException(status_code=429, detail="pool drained"))])
    matched: Final = _Routed(
        headers=(("user-agent", "special/1"),), deployments=_REGEX_POOL, routing_strategy="lar1"
    )
    strict, strict_hosts = _post(monkeypatch, _MESSAGES_COUNT, matched)
    ordinary, ordinary_hosts = _post(
        monkeypatch, _MESSAGES_COUNT, replace(matched, headers=(("user-agent", "ordinary/1"),))
    )
    assert (strict.status_code, strict_hosts) == (429, ()), strict.text
    assert (ordinary.status_code, ordinary_hosts) == (200, ()), ordinary.text
    assert ordinary.json()["litellm_count_source"] == "local_estimate"


def _lar1_count_inputs(user_agent: str) -> litellm_pre_call_utils.TokenCountRouting:
    metadata: Final = {"user_agent": user_agent}
    return litellm_pre_call_utils.TokenCountRouting(
        model="counted",
        request_kwargs={"metadata": metadata},
        call_type=CallTypes.anthropic_messages,
        caller_metadata=metadata,
        routed_by_request=False,
    )


def _lar1_count_router() -> Router:
    return Router(
        model_list=copy.deepcopy([dict(deployment) for deployment in _REGEX_POOL]),
        routing_strategy="lar1",
        enable_tag_filtering=True,
    )


@pytest.mark.asyncio
async def test_count_pick_restores_observation_before_later_request_in_same_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.proxy_server import _count_deployment

    monkeypatch.setattr(litellm, "callbacks", [_FailingPick(HTTPException(status_code=429, detail="pool drained"))])
    router: Final = _lar1_count_router()
    with pytest.raises(ProxyException) as denied:
        await _count_deployment(router, "counted", _lar1_count_inputs("special/1"))
    assert denied.value.code == "429"

    from litellm.router_strategy.tag_based_routing import current_tag_routing_observation

    assert current_tag_routing_observation() is None
    assert await _count_deployment(router, "counted", _lar1_count_inputs("ordinary/1")) is None
    assert current_tag_routing_observation() is None


@pytest.mark.asyncio
async def test_concurrent_count_picks_cannot_see_each_others_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.proxy_server import _count_deployment

    special_arrived: Final = asyncio.Event()
    ordinary_arrived: Final = asyncio.Event()
    special_observed: Final = asyncio.Event()
    observations: Final[dict[str, bool | None]] = {}

    class OverlappingPicks(_FailingPick):
        async def async_filter_deployments(
            self,
            model: str,
            healthy_deployments: list,
            messages: list[AllMessageValues] | None,
            request_kwargs: dict | None = None,
            parent_otel_span: Span | None = None,
        ) -> list[dict]:
            from litellm.router_strategy.tag_based_routing import current_tag_routing_observation

            agent: Final = (request_kwargs or {}).get("metadata", {}).get("user_agent")
            if agent == "special/1":
                special_arrived.set()
                await ordinary_arrived.wait()
            else:
                await special_arrived.wait()
                ordinary_arrived.set()
                await special_observed.wait()
            observation: Final = current_tag_routing_observation()
            observations[agent] = observation.user_agent_matched if observation is not None else None
            if agent == "special/1":
                special_observed.set()
            raise self.error

    monkeypatch.setattr(litellm, "callbacks", [OverlappingPicks(HTTPException(status_code=429, detail="pool drained"))])
    router: Final = _lar1_count_router()
    async with asyncio.timeout(5):
        matched, ordinary = await asyncio.gather(
            _count_deployment(router, "counted", _lar1_count_inputs("special/1")),
            _count_deployment(router, "counted", _lar1_count_inputs("ordinary/1")),
            return_exceptions=True,
        )
    assert isinstance(matched, ProxyException)
    assert matched.code == "429"
    assert ordinary is None
    assert observations == {"special/1": True, "ordinary/1": False}


@pytest.mark.asyncio
async def test_a_speculative_health_probe_cannot_report_count_routing_intent(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.proxy_server import _count_deployment

    router: Final = Router(
        model_list=[
            _deployment(_DEFAULT_HOST, tags=["default"]),
            {**_deployment(_REGEX_HOST, tag_regex=["^User-Agent: special/"]), "model_name": "probe-only"},
        ],
        routing_strategy="lar1",
        enable_tag_filtering=True,
    )

    class ProbeThenUnavailable(_FailingPick):
        async def async_filter_deployments(
            self,
            model: str,
            healthy_deployments: list,
            messages: list[AllMessageValues] | None,
            request_kwargs: dict | None = None,
            parent_otel_span: Span | None = None,
        ) -> list[dict]:
            if model == "probe-only":
                return healthy_deployments
            await router.async_get_healthy_deployments(
                model="probe-only", request_kwargs=dict(request_kwargs or {}), health_check_probe=True
            )
            raise self.error

    monkeypatch.setattr(
        litellm, "callbacks", [ProbeThenUnavailable(HTTPException(status_code=429, detail="count pool drained"))]
    )
    assert await _count_deployment(router, "counted", _lar1_count_inputs("special/1")) is None


def test_an_untagged_count_keeps_the_keys_model_access_group(monkeypatch: pytest.MonkeyPatch) -> None:
    routed: Final = _Routed(
        headers=(("user-agent", "ordinary/1"),),
        caller=UserAPIKeyAuth(api_key="sk-caller", models=["allowed-group"]),
        deployments=(
            _deployment(_DEFAULT_HOST, {"access_groups": ["other-group"]}, tags=["default"], order=1),
            _deployment(_SELECTED_HOST, {"access_groups": ["allowed-group"]}, tags=["default"], order=2),
        ),
    )

    assert _hosts_counting(monkeypatch, _MESSAGES_COUNT, routed) == (_SELECTED_HOST,)


@pytest.mark.parametrize("route", _EVERY_COUNT_ROUTE)
@pytest.mark.parametrize(
    ("failure", "status", "text"),
    (
        (RuntimeError("the deployment filter broke"), 500, "the deployment filter broke"),
        (HTTPException(status_code=503, detail="the filter's store is down"), 503, "the filter's store is down"),
        (ValueError("the filter read a malformed pin"), 500, "the filter read a malformed pin"),
    ),
    ids=("runtime error", "filter 503", "value error"),
)
def test_an_untagged_count_whose_pick_fails_unexpectedly_answers_the_failure(
    monkeypatch: pytest.MonkeyPatch,
    route: tuple[str, Mapping[str, object]],
    failure: Exception,
    status: int,
    text: str,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_FailingPick(failure)])

    response, hosts = _post(monkeypatch, route, _Routed(deployments=_IDENTIFIED_POOL))

    assert (response.status_code, hosts, text in response.text) == (status, (), True), response.text


_ALIASED_POOL: Final = (
    _deployment(_DEFAULT_HOST, tags=["default"]),
    {**_deployment(_SELECTED_HOST, tags=["default"]), "model_name": "aliased"},
)


@pytest.mark.parametrize(("count_route", "model_call_route"), _COUNT_AND_MODEL_CALL)
@pytest.mark.parametrize(
    "caller",
    (
        UserAPIKeyAuth(api_key="sk-caller", aliases={"counted": "aliased"}),
        UserAPIKeyAuth(api_key="sk-caller", models=["aliased"], aliases={"counted": "aliased"}),
        UserAPIKeyAuth(api_key="sk-caller", team_id=_TEAM_ID, team_model_aliases={"counted": "aliased"}),
        UserAPIKeyAuth(api_key="sk-caller", router_settings={"model_group_alias": {"counted": "aliased"}}),
    ),
    ids=("key aliases", "a key allowed only the alias's target", "team model aliases", "key model_group_alias"),
)
@pytest.mark.parametrize("headers", ((), (("x-litellm-tags", "lane:spend"),)), ids=("untagged", "spend-tagged"))
def test_a_count_of_an_aliased_model_reaches_only_the_group_the_model_call_reaches(
    monkeypatch: pytest.MonkeyPatch,
    count_route: tuple[str, Mapping[str, object]],
    model_call_route: tuple[str, Mapping[str, object]],
    caller: UserAPIKeyAuth,
    headers: tuple[tuple[str, str], ...],
) -> None:
    routed: Final = _Routed(headers=headers, caller=caller, deployments=_ALIASED_POOL)
    _, model_call_hosts = _post(monkeypatch, model_call_route, replace(routed, caller=caller.model_copy(deep=True)))
    count_hosts: Final = frozenset(
        host
        for _ in range(4)
        for host in _post(monkeypatch, count_route, replace(routed, caller=caller.model_copy(deep=True)))[1]
    )

    assert (frozenset(model_call_hosts), count_hosts) == ({_SELECTED_HOST}, {_SELECTED_HOST})


@pytest.mark.parametrize("use_config", (True, False), ids=("configured default", "command line default"))
def test_count_uses_the_dispatch_default_for_body_models_but_keeps_the_google_path(
    monkeypatch: pytest.MonkeyPatch, use_config: bool
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "general_settings", {"completion_model": "aliased"} if use_config else {}
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_model", "counted" if use_config else "aliased")
    routed: Final = _Routed(deployments=_ALIASED_POOL)
    google: Final = _EVERY_COUNT_ROUTE[4]

    assert _hosts_counting(monkeypatch, google, replace(routed, body={"model": "aliased"})) == (_DEFAULT_HOST,)
    assert _hosts_counting(monkeypatch, _MESSAGES_COUNT, routed) == (_SELECTED_HOST,)


def test_a_count_default_cannot_redirect_a_key_to_a_model_it_cannot_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", {"completion_model": "aliased"})
    routed: Final = _Routed(
        caller=UserAPIKeyAuth(api_key="sk-caller", models=["counted"]),
        deployments=_ALIASED_POOL,
    )

    refused, hosts = _post(monkeypatch, _MESSAGES_COUNT, routed)

    assert (refused.status_code, hosts) == (403, ()), refused.text
    admitted: Final = replace(routed, caller=UserAPIKeyAuth(api_key="sk-caller", models=["counted", "aliased"]))
    assert _hosts_counting(monkeypatch, _MESSAGES_COUNT, admitted) == (_SELECTED_HOST,)


def test_google_count_checks_access_to_the_path_model_even_with_an_allowed_body_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route: Final = _addressed_to(_EVERY_COUNT_ROUTE[4], "aliased")
    routed: Final = _Routed(
        body={"model": "counted"},
        caller=UserAPIKeyAuth(api_key="sk-caller", models=["counted"]),
        deployments=_ALIASED_POOL,
    )

    refused, hosts = _post(monkeypatch, route, routed)

    assert (refused.status_code, hosts) == (403, ()), refused.text
    admitted: Final = replace(routed, caller=UserAPIKeyAuth(api_key="sk-caller", models=["counted", "aliased"]))
    assert _hosts_counting(monkeypatch, route, admitted) == (_SELECTED_HOST,)


_WEIGHTED_POOL: Final = (
    _deployment(_SELECTED_HOST, {"id": "selected"}, tags=["account:selected"]),
    _deployment(_REGEX_HOST, {"id": "other"}, tags=["account:selected"]),
)


_IDENTIFIED_POOL: Final = (
    _deployment(_DEFAULT_HOST, {"id": "default-deployment"}, tags=["default"]),
    _deployment(_SELECTED_HOST, {"id": "selected-deployment"}, tags=["account:selected"]),
)


class _DeploymentHook(CustomLogger):
    def __init__(self, refusal: int | None) -> None:
        super().__init__()
        self.refusal: Final = refusal
        self.seen: tuple[Mapping[str, object], ...] = ()
        self.markers: tuple[object, ...] = ()

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict | None:
        buckets: Final = tuple(
            bucket for bucket in (kwargs.get("metadata"), kwargs.get("litellm_metadata")) if isinstance(bucket, Mapping)
        )
        model_info: Final = kwargs.get("model_info")
        self.markers = (*self.markers, kwargs.get(litellm_pre_call_utils.TOKEN_COUNT_HOOK_MARKER_KEY))
        self.seen = (
            *self.seen,
            {
                "call type": call_type,
                "deployment id": model_info.get("id") if isinstance(model_info, Mapping) else None,
                "model": kwargs.get("model"),
                "api_base": kwargs.get("api_base"),
                "tags": next((tuple(b["tags"]) for b in buckets if b.get("tags")), ()),
                "caller": next((b["user_api_key_auth"].api_key for b in buckets if b.get("user_api_key_auth")), None),
                "model group": next((b["model_group"] for b in buckets if b.get("model_group")), None),
                "model group alias": next((b["model_group_alias"] for b in buckets if "model_group_alias" in b), None),
            },
        )
        if self.refusal is not None:
            raise HTTPException(status_code=self.refusal, detail="the deployment hook refuses this deployment")
        return None


@pytest.mark.parametrize(("count_route", "model_call_route"), _COUNT_AND_MODEL_CALL)
def test_only_a_count_marks_itself_a_count_to_the_deployment_hooks(
    monkeypatch: pytest.MonkeyPatch,
    count_route: tuple[str, Mapping[str, object]],
    model_call_route: tuple[str, Mapping[str, object]],
) -> None:
    forged: Final = _Routed(
        body={litellm_pre_call_utils.TOKEN_COUNT_HOOK_MARKER_KEY: {"call_endpoint": True}},
        deployments=_IDENTIFIED_POOL,
    )
    model_call_hook: Final = _DeploymentHook(refusal=None)
    monkeypatch.setattr(litellm, "callbacks", [model_call_hook])
    _post(monkeypatch, model_call_route, forged)
    count_hook: Final = _DeploymentHook(refusal=None)
    monkeypatch.setattr(litellm, "callbacks", [count_hook])
    count, _ = _post(monkeypatch, count_route, forged)

    marker_type: Final = litellm.proxy.proxy_server.TokenCountHookMarker

    assert count.status_code == 200, count.text
    assert count_hook.markers == (marker_type(call_endpoint=True),)
    assert all(isinstance(marker, marker_type) for marker in count_hook.markers), count_hook.markers
    assert model_call_hook.markers and not any(
        isinstance(marker, marker_type) for marker in model_call_hook.markers
    )



@pytest.mark.parametrize(
    ("mode", "call_type"),
    (("embedding", CallTypes.aembedding), ("rerank", CallTypes.arerank), (None, CallTypes.acompletion)),
    ids=("embedding", "rerank", "no mode"),
)
def test_a_count_runs_the_hooks_as_the_call_the_deployment_serves(
    monkeypatch: pytest.MonkeyPatch, mode: str | None, call_type: CallTypes
) -> None:
    model_info: Final = {"id": "counted-deployment", **({"mode": mode} if mode is not None else {})}
    hook: Final = _DeploymentHook(refusal=None)
    monkeypatch.setattr(litellm, "callbacks", [hook])

    count, _ = _post(monkeypatch, _ESTIMATE_COUNT, _Routed(deployments=(_deployment(_SELECTED_HOST, model_info),)))

    assert count.status_code == 200, count.text
    assert [seen["call type"] for seen in hook.seen] == [call_type]


def _addressed_to(route: tuple[str, Mapping[str, object]], model: str) -> tuple[str, Mapping[str, object]]:
    path, body = route
    return path.replace("/counted:", f"/{model}:"), {**body, **({"model": model} if "model" in body else {})}


_HOOK_TARGETS: Final = pytest.mark.parametrize("model", ("counted", "selected-deployment"), ids=("group", "deployment id"))
_HOOK_TAGS: Final = pytest.mark.parametrize(
    "headers", ((), (("x-litellm-tags", "account:selected"),)), ids=("untagged", "tagged")
)


@pytest.mark.parametrize(("count_route", "model_call_route"), _COUNT_AND_MODEL_CALL)
@_HOOK_TARGETS
@_HOOK_TAGS
def test_a_count_runs_the_deployment_hook_the_model_call_runs_on_its_deployment(
    monkeypatch: pytest.MonkeyPatch,
    count_route: tuple[str, Mapping[str, object]],
    model_call_route: tuple[str, Mapping[str, object]],
    model: str,
    headers: tuple[tuple[str, str], ...],
) -> None:
    routed: Final = _Routed(headers=headers, deployments=_IDENTIFIED_POOL)
    model_call_hook: Final = _DeploymentHook(refusal=None)
    monkeypatch.setattr(litellm, "callbacks", [model_call_hook])
    _, model_call_hosts = _post(monkeypatch, _addressed_to(model_call_route, model), routed)
    count_hook: Final = _DeploymentHook(refusal=None)
    monkeypatch.setattr(litellm, "callbacks", [count_hook])
    count, count_hosts = _post(monkeypatch, _addressed_to(count_route, model), routed)

    assert count.status_code == 200, count.text
    assert len(count_hook.seen) == 1 and model_call_hook.seen
    model_call_seen, count_seen = model_call_hook.seen[0], count_hook.seen[0]
    reached: Final = {_SELECTED_HOST: "selected-deployment", _DEFAULT_HOST: "default-deployment"}
    assert count_seen["deployment id"] == reached[count_hosts[0]]
    assert {**count_seen, "deployment id": None} == {**model_call_seen, "deployment id": None}
    assert model_call_seen["deployment id"] == reached[model_call_hosts[0]]


@pytest.mark.parametrize("route", _EVERY_COUNT_ROUTE)
@_HOOK_TARGETS
@_HOOK_TAGS
@pytest.mark.parametrize("refusal", (403, None), ids=("a refusing hook", "control: a hook that admits"))
def test_a_deployment_hooks_refusal_answers_the_count_with_its_status(
    monkeypatch: pytest.MonkeyPatch,
    route: tuple[str, Mapping[str, object]],
    model: str,
    headers: tuple[tuple[str, str], ...],
    refusal: int | None,
) -> None:
    hook: Final = _DeploymentHook(refusal=refusal)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    response, hosts = _post(
        monkeypatch, _addressed_to(route, model), _Routed(headers=headers, deployments=_IDENTIFIED_POOL)
    )

    assert len(hook.seen) == 1
    assert (response.status_code, bool(hosts)) == ((refusal, False) if refusal else (200, True)), response.text


@pytest.mark.parametrize(
    "route",
    (_MESSAGES_COUNT, _TOKEN_COUNTER_COUNT, _EVERY_COUNT_ROUTE[1]),
    ids=("messages", "token counter", "responses"),
)
@pytest.mark.parametrize("same_group", (True, False), ids=("inside-grant", "outside-grant"))
def test_specific_count_selects_an_exact_provider_model_only_inside_the_authorized_group(
    monkeypatch: pytest.MonkeyPatch, route: tuple[str, Mapping[str, object]], same_group: bool
) -> None:
    name: Final = "anthropic/claude-sonnet-5-5"
    addressed: Final = _addressed_to(route, name)
    routed: Final = _Routed(
        caller=UserAPIKeyAuth(api_key="sk-caller", models=[name]),
        deployments=(
            {
                **_deployment(_DEFAULT_HOST, tags=["default"], model="anthropic/claude-opus-5-5", order=1),
                "model_name": name,
            },
            {
                **_deployment(_SELECTED_HOST, tags=["default"], model=name, order=2),
                "model_name": name if same_group else "restricted-group",
            },
        ),
    )

    assert _hosts_counting(monkeypatch, addressed, routed) == (_DEFAULT_HOST,)
    response, hosts = _post(monkeypatch, addressed, replace(routed, body={"specific_deployment": True}))
    assert (response.status_code, hosts) == ((200, (_SELECTED_HOST,)) if same_group else (403, ())), response.text


@pytest.mark.parametrize("route", (_MESSAGES_COUNT, _EVERY_COUNT_ROUTE[4]), ids=("messages", "google path"))
def test_count_preflight_refuses_the_resolved_deployment_before_provider_work(
    monkeypatch: pytest.MonkeyPatch, route: tuple[str, Mapping[str, object]]
) -> None:
    routed: Final = _Routed(
        headers=_TAGGED,
        caller=UserAPIKeyAuth(
            api_key="sk-caller",
            aliases={"selected-deployment": "counted"},
            router_settings={"model_group_alias": {"counted": "selected-deployment"}},
        ),
        deployments=_IDENTIFIED_POOL,
    )
    hook: Final = _DeploymentHook(refusal=None)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    message: Final = "preflight refused the selected count deployment"

    def preflight(_context: RequestRoutingContext, target: PreflightTarget, _route: str) -> PreflightRefusal | None:
        return PreflightRefusal(message) if target.model == "selected-deployment" else None

    prior: Final = REQUEST_ROUTING_REGISTRY.get()
    REQUEST_ROUTING_REGISTRY.set(RequestRoutingHooks(preflight=preflight))
    try:
        refused, hosts = _post(monkeypatch, route, routed)
    finally:
        REQUEST_ROUTING_REGISTRY.set(prior)

    assert (refused.status_code, hosts, hook.seen) == (403, (), ()), refused.text
    assert message in refused.text
    assert _hosts_counting(monkeypatch, route, routed) == (_SELECTED_HOST,)


@pytest.mark.parametrize("route", _EVERY_COUNT_ROUTE)
def test_a_tagged_count_follows_the_keys_router_weights_as_the_model_call_does(
    monkeypatch: pytest.MonkeyPatch, route: tuple[str, Mapping[str, object]]
) -> None:
    routed: Final = _Routed(
        headers=(("x-litellm-tags", "account:selected"),),
        caller=UserAPIKeyAuth(api_key="sk-caller", router_settings={"weights": {"counted": {"selected": 1, "other": 0}}}),
        deployments=_WEIGHTED_POOL,
    )
    model_call_hosts: Final = frozenset(
        host for _ in range(8) for host in _post(monkeypatch, _MESSAGES_AND_MODEL_CALL.values[1], routed)[1]
    )
    count_hosts: Final = frozenset(host for _ in range(8) for host in _post(monkeypatch, route, routed)[1])

    assert (model_call_hosts, count_hosts) == ({_SELECTED_HOST}, {_SELECTED_HOST})


def test_an_explicit_count_strategy_wins_over_the_saved_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    routed: Final = _Routed(
        caller=UserAPIKeyAuth(
            api_key="sk-caller",
            router_settings={"routing_strategy": "cost-based-routing", "weights": {"counted": {"weighted": 1, "cheap": 0}}},
        ),
        deployments=(
            _deployment(_DEFAULT_HOST, {"id": "cheap"}, tags=["default"], input_cost_per_token=1.0),
            _deployment(_SELECTED_HOST, {"id": "weighted"}, tags=["default"], input_cost_per_token=2.0),
        ),
    )

    assert _hosts_counting(monkeypatch, _MESSAGES_COUNT, routed) == (_DEFAULT_HOST,)
    explicit: Final = replace(routed, body={"routing_strategy": "simple-shuffle"})
    assert _hosts_counting(monkeypatch, _MESSAGES_COUNT, explicit) == (_SELECTED_HOST,)


def _register_responses_id_hook(monkeypatch: pytest.MonkeyPatch) -> ResponsesIDSecurity:
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-count-salt")
    hook: Final = ResponsesIDSecurity(
        general_settings_reader=lambda: MappingProxyType({}), signing_key_reader=lambda: "sk-count-salt"
    )
    monkeypatch.setitem(litellm.proxy.proxy_server.proxy_logging_obj.proxy_hook_mapping, "responses_id_security", hook)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    return hook


def _proxy_issued_response_id(original_id: str) -> str:
    managed_id: Final = SpecialEnums.LITELLM_MANAGED_RESPONSE_API_RESPONSE_ID_COMPLETE_STR.value.format(original_id, "", "")
    return f"resp_{encrypt_value_helper(value=managed_id)}"


@pytest.mark.parametrize("responses_id_hook", (False, True), ids=("no responses id hook", "the responses id hook"))
def test_a_tagged_responses_count_hands_the_router_the_previous_response_id_a_model_call_hands_it(
    monkeypatch: pytest.MonkeyPatch, responses_id_hook: bool
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    if responses_id_hook:
        _register_responses_id_hook(monkeypatch)
    previous_response_id: Final = (
        _proxy_issued_response_id("resp_count_continuity") if responses_id_hook else "resp_count_continuity"
    )
    model_call_picks, count_picks = _first_picks(
        monkeypatch,
        *_RESPONSES_AND_MODEL_CALL.values,
        _Routed(headers=_TAGGED, body={"previous_response_id": previous_response_id}),
    )

    assert model_call_picks and model_call_picks[0]["previous_response_id"] == "resp_count_continuity"
    assert count_picks == model_call_picks


@pytest.mark.parametrize("tagged", (True, False), ids=("tagged", "untagged"))
def test_a_responses_count_whose_previous_response_id_the_proxy_did_not_issue_is_refused_as_the_model_call_is(
    monkeypatch: pytest.MonkeyPatch, tagged: bool
) -> None:
    _register_responses_id_hook(monkeypatch)
    count_route, model_call_route = _RESPONSES_AND_MODEL_CALL.values
    routed: Final = _Routed(headers=_TAGGED if tagged else (), body={"previous_response_id": "resp_not_from_this_proxy"})
    model_call, model_call_hosts = _post(monkeypatch, model_call_route, routed)
    count, count_hosts = _post(monkeypatch, count_route, routed)

    assert (model_call.status_code, model_call_hosts) == (403, ())
    assert (count.status_code, count_hosts) == (403, ()), count.text


@pytest.mark.parametrize("tagged", (True, False), ids=("tagged", "untagged"))
@pytest.mark.parametrize(
    ("issued_in", "forged_in", "answered"),
    (
        (ADDRESSED_RESPONSE_ID_FIELD, "previous_response_id", (200, True)),
        ("previous_response_id", ADDRESSED_RESPONSE_ID_FIELD, (403, False)),
    ),
    ids=("issued id in the addressed field", "issued id in previous_response_id"),
)
def test_a_responses_count_authorizes_the_response_id_the_model_call_authorizes(
    monkeypatch: pytest.MonkeyPatch, tagged: bool, issued_in: str, forged_in: str, answered: tuple[int, bool]
) -> None:
    _register_responses_id_hook(monkeypatch)
    count_route, model_call_route = _RESPONSES_AND_MODEL_CALL.values
    routed: Final = _Routed(
        headers=_TAGGED if tagged else (),
        body={issued_in: _proxy_issued_response_id("resp_count_continuity"), forged_in: "resp_not_from_this_proxy"},
    )
    model_call, model_call_hosts = _post(monkeypatch, model_call_route, routed)
    count, count_hosts = _post(monkeypatch, count_route, routed)

    assert (model_call.status_code, bool(model_call_hosts)) == answered
    assert (count.status_code, bool(count_hosts)) == answered, count.text


class _KeysRead(dict[str, object]):
    def __init__(self, fields: Mapping[str, object], read: set[str]) -> None:
        super().__init__(fields)
        self.read: Final = read

    def _read_all(self) -> None:
        self.read.update(super().keys())

    def get(self, key: str, default: object = None) -> object:  # pyright: ignore[reportIncompatibleMethodOverride]  # records the read, then answers as dict.get
        self.read.add(key)
        return super().get(key, default)

    def __getitem__(self, key: str) -> object:
        self.read.add(key)
        return super().__getitem__(key)

    def __contains__(self, key: object) -> bool:
        self.read.add(str(key))
        return super().__contains__(key)

    def __iter__(self) -> Iterator[str]:
        self._read_all()
        return super().__iter__()

    def keys(self) -> KeysView[str]:  # pyright: ignore[reportIncompatibleMethodOverride]  # records the read, then answers as dict.keys
        self._read_all()
        return super().keys()

    def values(self) -> ValuesView[object]:  # pyright: ignore[reportIncompatibleMethodOverride]  # records the read, then answers as dict.values
        self._read_all()
        return super().values()

    def items(self) -> ItemsView[str, object]:  # pyright: ignore[reportIncompatibleMethodOverride]  # records the read, then answers as dict.items
        self._read_all()
        return super().items()

    def copy(self) -> dict[str, object]:
        self._read_all()
        return dict(super().items())

    def __copy__(self) -> dict[str, object]:
        return self.copy()

    def __deepcopy__(self, memo: dict[int, object]) -> dict[str, object]:
        return copy.deepcopy(self.copy(), memo)


class _ReadsThroughItems(CustomLogger):
    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list,
        messages: list[AllMessageValues] | None,
        request_kwargs: dict | None = None,
        parent_otel_span: Span | None = None,
    ) -> list[dict]:
        metadata: Final = (request_kwargs or {}).get("metadata")
        assert isinstance(metadata, Mapping) and tuple(metadata.items())
        return healthy_deployments


class _ReadsTheAuthsEndUser(CustomLogger):
    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list,
        messages: list[AllMessageValues] | None,
        request_kwargs: dict | None = None,
        parent_otel_span: Span | None = None,
    ) -> list[dict]:
        metadata: Final = (request_kwargs or {}).get("metadata")
        auth: Final = metadata.get("user_api_key_auth") if isinstance(metadata, Mapping) else None
        assert isinstance(auth, UserAPIKeyAuth) and auth.end_user_id
        return healthy_deployments


def _auth_recording_reads(read: set[str], **fields: object) -> UserAPIKeyAuth:
    class _RecordedAuth(UserAPIKeyAuth):
        def __getattribute__(self, name: str) -> object:
            if name == "end_user_id":
                read.add(f"user_api_key_auth.{name}")
            return super().__getattribute__(name)

    return _RecordedAuth.model_validate(fields)


_HEADER_ONLY_IDENTITY: Final = frozenset(("user_api_key_end_user_id", "agent_id", "user_api_key_auth.end_user_id"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra_pick_steps", "expected_reads"),
    (
        ((), frozenset()),
        ((_ReadsThroughItems(),), frozenset(("user_api_key_end_user_id", "agent_id"))),
        ((_ReadsTheAuthsEndUser(),), frozenset(("user_api_key_auth.end_user_id",))),
    ),
    ids=(
        "the router's own pick steps",
        "control: a pick step that reads them through items()",
        "control: a pick step that reads the key object's end user",
    ),
)
async def test_no_router_pick_step_reads_the_identity_fields_a_model_call_alone_takes_from_headers(
    monkeypatch: pytest.MonkeyPatch,
    extra_pick_steps: tuple[CustomLogger, ...],
    expected_reads: frozenset[str],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    router: Final = Router(
        model_list=[
            _deployment(_DEFAULT_HOST, {"access_groups": ["group-a"]}, tags=["default"]),
            _deployment(_SELECTED_HOST, {"access_groups": ["group-a"], "team_id": _TEAM_ID}, tags=["account:selected"]),
        ],
        enable_tag_filtering=True,
        optional_pre_call_checks=list(get_args(get_args(OptionalPreCallChecks)[0])),
    )
    monkeypatch.setattr(litellm, "callbacks", [*litellm.callbacks, *extra_pick_steps])
    read: Final[set[str]] = set()
    auth: Final = _auth_recording_reads(
        read, api_key="sk-caller", team_id=_TEAM_ID, models=["group-a"], end_user_id="end-user-from-header"
    )
    metadata: Final = _KeysRead(
        {
            "tags": ["account:selected"],
            "user_api_key_auth": auth,
            "user_api_key_team_id": _TEAM_ID,
            "user_api_key_hash": "a" * 64,
            "user_api_key_user_id": "count-user",
            "session_id": "count-session",
            "user_api_key_end_user_id": "end-user-from-header",
            "agent_id": "agent-from-header",
        },
        read,
    )
    read.clear()

    await router.async_get_available_deployment(model="counted", request_kwargs={"metadata": metadata})

    assert (
        {"tags", "user_api_key_auth", "user_api_key_team_id", "user_api_key_hash", "session_id"} - read,
        _HEADER_ONLY_IDENTITY & read,
    ) == (set(), expected_reads)


def test_a_keys_required_tag_holds_on_a_count_whose_caller_excludes_it(monkeypatch: pytest.MonkeyPatch) -> None:
    hosts: Final = _hosts_counting(
        monkeypatch,
        _MESSAGES_COUNT,
        _Routed(
            headers=(("x-litellm-tags", "!account:selected"),),
            caller=UserAPIKeyAuth(api_key="sk-caller", metadata={"tags": ["&account:selected"]}),
            deployments=(
                _deployment(_DEFAULT_HOST, tags=["default"]),
                _deployment(_SELECTED_HOST, {"allow_fail_open": True}, tags=["account:selected"]),
            ),
        ),
    )

    assert hosts == (_SELECTED_HOST,)


@pytest.mark.parametrize(
    "deployments",
    (
        _TAGGED_POOL,
        (*_TAGGED_POOL, {**_deployment(_REGEX_HOST, tag_regex=["^User-Agent: special/"]), "model_name": "other"}),
    ),
    ids=("no tag_regex", "tag_regex in another group"),
)
def test_a_user_agent_without_a_match_in_the_resolved_group_can_still_estimate(
    monkeypatch: pytest.MonkeyPatch, deployments: tuple[Mapping[str, object], ...]
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_FailingPick(HTTPException(status_code=429, detail="count pool drained"))])
    response, hosts = _post(
        monkeypatch, _MESSAGES_COUNT, _Routed(headers=(("user-agent", "special/1"),), deployments=deployments)
    )
    assert (response.status_code, hosts) == (200, ()), response.text
    assert response.json()["litellm_count_source"] == "local_estimate"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", ("/v1/messages/count_tokens", "/utils/token_counter"), ids=("litellm_metadata route", "metadata route")
)
async def test_a_count_routes_by_the_tags_sign_in_prepared_without_rereading_them(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=copy.deepcopy(list(_TAGGED_POOL))))
    request: Final = Request(
        {"type": "http", "method": "POST", "path": path, "headers": [(b"x-litellm-tags", b"account:selected")]}
    )
    caller: Final = UserAPIKeyAuth(
        api_key="sk-caller",
        metadata={"tags": ["key:tag"]},
        team_metadata={"tags": ["team:tag"]},
        project_metadata={"tags": ["project:tag"]},
    )
    body: Final = {
        **_MESSAGES_BODY,
        "metadata": {"tags": ["caller:metadata"]},
        "litellm_metadata": {"tags": ["caller:litellm"]},
    }
    signed: Final = await signed_in(caller, request, body)

    routing: Final = await litellm_pre_call_utils.token_count_routing(request, body, signed, model="counted")
    pick_metadata: Final = routing.request_kwargs.get("metadata") if routing.request_kwargs else None
    assert signed.routing_context is not None and "account:selected" in signed.routing_context.routing_tags
    assert isinstance(pick_metadata, Mapping)
    assert tuple(pick_metadata["tags"]) == signed.routing_context.routing_tags
    assert pick_metadata["inherited_tags"] == signed.routing_context.inherited_tags


@pytest.mark.parametrize("body", ([], 17), ids=("list", "number"))
def test_the_token_counter_answers_a_body_that_is_not_an_object_with_its_validation_error(
    monkeypatch: pytest.MonkeyPatch, body: object
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=copy.deepcopy(list(_TAGGED_POOL))))
    monkeypatch.setitem(proxy_app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-caller"))

    response: Final = TestClient(proxy_app, raise_server_exceptions=False).post("/utils/token_counter", json=body)

    assert response.status_code == 422, response.text


@pytest.mark.asyncio
async def test_anthropic_endpoint_error_handling():
    """
    Test error handling in the /v1/messages/count_tokens endpoint
    """
    from unittest.mock import MagicMock

    from fastapi import Request

    from litellm.proxy.anthropic_endpoints.endpoints import count_tokens

    # Mock request object
    mock_request = MagicMock(spec=Request)
    mock_request.headers = {}
    mock_request.scope = {}
    mock_user_api_key_dict = MagicMock()

    # Test missing model parameter
    mock_request_data = {
        "messages": [{"role": "user", "content": "Hello!"}]
        # Missing "model" key
    }

    async def mock_read_request_body(request):
        return mock_request_data

    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    try:
        response = await count_tokens(mock_request, mock_user_api_key_dict)

        assert response.status_code == 400
        assert json.loads(response.body) == {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "model parameter is required"},
        }

        print("✅ Error handling test passed!")

    finally:
        anthropic_endpoints.read_request_body = original_read_request_body


@pytest.mark.asyncio
async def test_factory_anthropic_endpoint_calls_anthropic_counter():
    """Test that /v1/messages/count_tokens with Anthropic model uses Anthropic counter."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from fastapi.testclient import TestClient

    from litellm.proxy.proxy_server import app

    # Mock the global handler instance in token_counter module
    mock_handler = MagicMock()
    mock_handler.handle_count_tokens_request = AsyncMock(return_value={"input_tokens": 42})

    with patch(
        "litellm.llms.anthropic.count_tokens.token_counter.anthropic_count_tokens_handler",
        mock_handler,
    ):
        # Mock router to return Anthropic deployment
        with patch("litellm.proxy.proxy_server.llm_router") as mock_router:
            mock_router.model_list = [
                {
                    "model_name": "claude-3-5-sonnet",
                    "litellm_params": {"model": "anthropic/claude-3-5-sonnet-20241022"},
                    "model_info": {},
                }
            ]

            # Mock the async method properly
            mock_router.async_get_available_deployment = AsyncMock(
                return_value={
                    "model_name": "claude-3-5-sonnet",
                    "litellm_params": {"model": "anthropic/claude-3-5-sonnet-20241022"},
                    "model_info": {},
                }
            )

            # Set ANTHROPIC_API_KEY for the test
            with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}):
                client = TestClient(app)

                response = client.post(
                    "/v1/messages/count_tokens",
                    json={
                        "model": "claude-3-5-sonnet",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                    headers={"Authorization": "Bearer test-key"},
                )

                assert response.status_code == 200
                data = response.json()
                assert data["input_tokens"] == 42

                # Verify that Anthropic handler was called
                mock_handler.handle_count_tokens_request.assert_called_once()


@pytest.mark.asyncio
async def test_factory_gpt4_endpoint_does_not_call_anthropic_counter():
    """Test that /v1/messages/count_tokens with GPT-4 does NOT use Anthropic counter."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from fastapi.testclient import TestClient

    from litellm.proxy.proxy_server import app

    # Mock the global handler instance in token_counter module
    mock_handler = MagicMock()
    mock_handler.handle_count_tokens_request = AsyncMock(return_value={"input_tokens": 42})

    with patch(
        "litellm.llms.anthropic.count_tokens.token_counter.anthropic_count_tokens_handler",
        mock_handler,
    ):
        # Mock litellm token counter
        with patch("litellm.token_counter") as mock_litellm_counter:
            mock_litellm_counter.return_value = 50

            # Mock router to return GPT-4 deployment
            with patch("litellm.proxy.proxy_server.llm_router") as mock_router:
                mock_router.model_list = [
                    {
                        "model_name": "gpt-4",
                        "litellm_params": {"model": "databricks/gpt-4"},
                        "model_info": {},
                    }
                ]

                # Mock the async method properly
                mock_router.async_get_available_deployment = AsyncMock(
                    return_value={
                        "model_name": "gpt-4",
                        "litellm_params": {"model": "databricks/gpt-4"},
                        "model_info": {},
                    }
                )

                client = TestClient(app)

                response = client.post(
                    "/v1/messages/count_tokens",
                    json={
                        "model": "gpt-4",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                    headers={"Authorization": "Bearer test-key"},
                )

                assert response.status_code == 200
                data = response.json()
                assert data["input_tokens"] == 50

                # Verify that Anthropic handler was NOT called
                mock_handler.handle_count_tokens_request.assert_not_called()


@pytest.mark.asyncio
async def test_factory_normal_token_counter_endpoint_does_not_call_anthropic():
    """Test that /utils/token_counter does NOT use Anthropic counter even with Anthropic model."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from fastapi.testclient import TestClient

    from litellm.proxy.proxy_server import app

    # Mock the global handler instance in token_counter module
    mock_handler = MagicMock()
    mock_handler.handle_count_tokens_request = AsyncMock(return_value={"input_tokens": 42})

    with patch(
        "litellm.llms.anthropic.count_tokens.token_counter.anthropic_count_tokens_handler",
        mock_handler,
    ):
        # Mock litellm token counter
        with patch("litellm.token_counter") as mock_litellm_counter:
            mock_litellm_counter.return_value = 35

            # Mock router to return Anthropic deployment
            with patch("litellm.proxy.proxy_server.llm_router") as mock_router:
                mock_router.model_list = [
                    {
                        "model_name": "claude-3-5-sonnet",
                        "litellm_params": {"model": "anthropic/claude-3-5-sonnet-20241022"},
                        "model_info": {},
                    }
                ]

                # Mock the async method properly
                mock_router.async_get_available_deployment = AsyncMock(
                    return_value={
                        "model_name": "claude-3-5-sonnet",
                        "litellm_params": {"model": "anthropic/claude-3-5-sonnet-20241022"},
                        "model_info": {},
                    }
                )

                client = TestClient(app)

                response = client.post(
                    "/utils/token_counter",
                    json={
                        "model": "claude-3-5-sonnet",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                    headers={"Authorization": "Bearer test-key"},
                )

                assert response.status_code == 200
                data = response.json()
                assert data["total_tokens"] == 35

                # Verify that Anthropic handler was NOT called (since call_endpoint=False)
                mock_handler.handle_count_tokens_request.assert_not_called()


@pytest.mark.asyncio
async def test_factory_registration():
    """Test that the new factory pattern correctly provides counters."""
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    # Test Anthropic ModelInfo provides token counter
    anthropic_model_info = AnthropicModelInfo()
    counter = anthropic_model_info.get_token_counter()
    assert counter is not None

    # Create test deployments
    anthropic_deployment = {"litellm_params": {"model": "anthropic/claude-3-5-sonnet-20241022"}}

    non_anthropic_deployment = {"litellm_params": {"model": "openai/gpt-4"}}

    # Test Anthropic counter supports provider
    assert counter.should_use_token_counting_api(custom_llm_provider="anthropic")
    assert not counter.should_use_token_counting_api(custom_llm_provider="openai")

    # Test non-Anthropic provider
    assert not counter.should_use_token_counting_api(custom_llm_provider="openai")

    # Test None deployment
    assert not counter.should_use_token_counting_api(custom_llm_provider=None)


@pytest.mark.asyncio
async def test_bedrock_count_tokens_endpoint():
    """
    Test that Bedrock CountTokens endpoint correctly extracts model from request body.
    """
    from litellm.router import Router

    # Mock the Bedrock CountTokens handler
    async def mock_count_tokens_handler(request_data, litellm_params, resolved_model):
        # Verify the correct model was resolved
        assert resolved_model == "anthropic.claude-3-sonnet-20240229-v1:0"
        assert request_data["model"] == "anthropic.claude-3-sonnet-20240229-v1:0"
        assert request_data["messages"] == [{"role": "user", "content": "Hello!"}]

        return {"input_tokens": 25}

    # Set up router with Bedrock model
    llm_router = Router(
        model_list=[
            {
                "model_name": "claude-bedrock",
                "litellm_params": {"model": "bedrock/anthropic.claude-3-sonnet-20240229-v1:0"},
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    # Test the mock handler directly to verify correct parameter extraction
    request_data = {
        "model": "anthropic.claude-3-sonnet-20240229-v1:0",
        "messages": [{"role": "user", "content": "Hello!"}],
    }

    # Test the mock handler directly to verify correct parameter extraction
    await mock_count_tokens_handler(request_data, {}, "anthropic.claude-3-sonnet-20240229-v1:0")


@pytest.mark.asyncio
async def test_vertex_ai_anthropic_token_counting():
    """
    Unit test for Vertex AI Anthropic token counting with mocked API calls.

    This tests the token counting implementation for Vertex AI partner models
    without making actual API calls. Mocks at the handler level to test the full flow.
    """
    from unittest.mock import patch

    # Mock the Vertex AI partner models token counter response
    mock_token_response = {
        "input_tokens": 15,
        "tokenizer_used": "vertex_ai_partner_models",
    }

    llm_router = Router(
        model_list=[
            {
                "model_name": "vertex_ai/claude-3-5-sonnet-20241022",
                "litellm_params": {
                    "model": "vertex_ai/claude-3-5-sonnet-20241022",
                    "vertex_project": "test-project",
                    "vertex_location": "us-east5",
                },
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    # Mock the lower level handler method
    with patch(
        "litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler.VertexAIPartnerModelsTokenCounter.handle_count_tokens_request"
    ) as mock_handle_count_tokens:
        mock_handle_count_tokens.return_value = mock_token_response

        # Test with messages format and call_endpoint=True
        response = await token_counter(
            request=TokenCountRequest(
                model="vertex_ai/claude-3-5-sonnet-20241022",
                messages=[
                    {
                        "role": "user",
                        "content": "Hello Claude on Vertex AI! How are you?",
                    }
                ],
            ),
            call_endpoint=True,
        )

        # Validate that handle_count_tokens_request was called
        assert mock_handle_count_tokens.called

        # Verify the call arguments
        call_args = mock_handle_count_tokens.call_args
        assert call_args is not None
        assert call_args.kwargs["model"] == "claude-3-5-sonnet-20241022"
        assert "messages" in call_args.kwargs["request_data"]
        assert call_args.kwargs["request_data"]["messages"][0]["content"] == "Hello Claude on Vertex AI! How are you?"

        # Validate response structure
        assert response.model_used == "claude-3-5-sonnet-20241022"
        assert response.request_model == "vertex_ai/claude-3-5-sonnet-20241022"
        assert response.total_tokens == 15
        assert response.tokenizer_type == "vertex_ai_partner_models"

        # Validate original response contains input_tokens
        assert response.original_response is not None
        assert "input_tokens" in response.original_response
        assert response.original_response["input_tokens"] == 15


@pytest.mark.parametrize("vertex_location", ["global", "us-central1"])
def test_vertex_ai_partner_models_token_counting_endpoint(vertex_location):
    """
    Test that the VertexAIPartnerModelsTokenCounter builds the correct endpoint URL
    for different vertex locations, including the special 'global' location.
    """
    from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler import (
        VertexAIPartnerModelsTokenCounter,
    )

    endpoint = VertexAIPartnerModelsTokenCounter()._build_count_tokens_endpoint(
        model="claude-3-5-sonnet-20241022",
        project_id="test-project",
        vertex_location=vertex_location,
        api_base=None,
    )
    if vertex_location == "global":
        assert endpoint.startswith("https://aiplatform.googleapis.com")
    else:
        assert endpoint.startswith(f"https://{vertex_location}-aiplatform.googleapis.com")


class _FailingRuntimeHandler(BedrockCountTokensHandler):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    async def handle_count_tokens_request(
        self,
        request_data: dict[str, object],
        litellm_params: dict[str, object],
        resolved_model: str,
        client: AsyncHTTPHandler | None = None,
    ) -> dict[str, JsonValue]:
        raise self._error


@pytest.mark.asyncio
async def test_bedrock_token_counter_error_propagation_bedrock_error():
    """
    Test that BedrockTokenCounter properly returns error response when BedrockError is raised.
    Verifies that the status code and error message are preserved.
    """
    counter = BedrockTokenCounter(
        runtime_handler=_FailingRuntimeHandler(BedrockError(status_code=429, message="Rate limit exceeded"))
    )

    result = await counter.count_tokens(
        model_to_use="anthropic.claude-3-sonnet",
        messages=[{"role": "user", "content": "hello"}],
        contents=None,
        deployment={"litellm_params": {}},
        request_model="bedrock/anthropic.claude-3-sonnet",
    )

    assert result is not None
    assert result.error is True
    assert result.status_code == 429
    assert "Rate limit exceeded" in result.error_message
    assert result.tokenizer_type == "bedrock_api"
    assert result.total_tokens == 0


@pytest.mark.asyncio
async def test_bedrock_token_counter_error_propagation_generic_exception():
    """
    Test that BedrockTokenCounter returns error response with 500 status for generic exceptions.
    """
    counter = BedrockTokenCounter(runtime_handler=_FailingRuntimeHandler(Exception("Unexpected error")))

    result = await counter.count_tokens(
        model_to_use="anthropic.claude-3-sonnet",
        messages=[{"role": "user", "content": "hello"}],
        contents=None,
        deployment={"litellm_params": {}},
        request_model="bedrock/anthropic.claude-3-sonnet",
    )

    assert result is not None
    assert result.error is True
    assert result.status_code == 500
    assert "Unexpected error" in result.error_message


@pytest.mark.asyncio
async def test_bedrock_handler_httpx_error_status_code_propagation():
    """
    Test that BedrockCountTokensHandler properly extracts status code from httpx.HTTPStatusError.
    """
    handler = BedrockCountTokensHandler()

    # Create a mock httpx response with 403 status
    mock_response = MagicMock()
    mock_response.status_code = 403
    mock_response.text = "Forbidden - Invalid credentials"

    # Create HTTPStatusError
    http_error = httpx.HTTPStatusError(
        message="Client error '403 Forbidden'",
        request=MagicMock(),
        response=mock_response,
    )

    with patch.object(handler, "validate_count_tokens_request"):
        with patch.object(handler, "_get_aws_region_name", return_value="us-west-2"):
            with patch.object(handler, "transform_anthropic_to_bedrock_count_tokens", return_value={}):
                with patch.object(
                    handler,
                    "get_bedrock_count_tokens_endpoint",
                    return_value="https://example.com",
                ):
                    with patch.object(handler, "_sign_request", return_value=({}, "{}")):
                        with patch("litellm.llms.bedrock.count_tokens.handler.get_async_httpx_client") as mock_client:
                            mock_async_client = AsyncMock()
                            mock_async_client.post = AsyncMock(side_effect=http_error)
                            mock_client.return_value = mock_async_client

                            with pytest.raises(BedrockError) as exc_info:
                                await handler.handle_count_tokens_request(
                                    request_data={
                                        "model": "test",
                                        "messages": [{"role": "user", "content": "hello"}],
                                    },
                                    litellm_params={},
                                    resolved_model="anthropic.claude-3-sonnet",
                                )

                            assert exc_info.value.status_code == 403
                            # Message should be the raw response text
                            assert exc_info.value.message == "Forbidden - Invalid credentials"


@pytest.mark.asyncio
async def test_proxy_token_counter_error_raises_exception_when_disabled():
    """
    Test that proxy token_counter raises ProxyException when disable_token_counter=True
    and provider returns an error response.
    """
    # Create error response
    error_response = TokenCountResponse(
        total_tokens=0,
        request_model="bedrock/anthropic.claude-3-sonnet",
        model_used="anthropic.claude-3-sonnet",
        tokenizer_type="bedrock_api",
        error=True,
        error_message="Rate limit exceeded",
        status_code=429,
    )

    # Create mock router that returns a deployment
    mock_deployment = {
        "litellm_params": {
            "model": "bedrock/anthropic.claude-3-sonnet",
        },
        "model_info": {},
    }

    mock_router = MagicMock()
    mock_router.async_get_available_deployment = AsyncMock(return_value=mock_deployment)

    setattr(litellm.proxy.proxy_server, "llm_router", mock_router)

    # Save original value and function
    original_disable = litellm.disable_token_counter
    original_get_provider_token_counter = litellm.proxy.proxy_server._get_provider_token_counter

    try:
        litellm.disable_token_counter = True

        # Create a mock counter that returns an error response
        mock_counter = MagicMock(spec=BedrockTokenCounter)
        mock_counter.should_use_token_counting_api.return_value = True
        mock_counter.count_tokens = AsyncMock(return_value=error_response)

        # Replace the function directly
        def mock_get_provider_token_counter(deployment, model_to_use):
            return (mock_counter, "anthropic.claude-3-sonnet", "bedrock")

        litellm.proxy.proxy_server._get_provider_token_counter = mock_get_provider_token_counter

        with pytest.raises(ProxyException) as exc_info:
            await token_counter(
                request=TokenCountRequest(
                    model="claude-bedrock",
                    messages=[{"role": "user", "content": "hello"}],
                ),
                call_endpoint=True,
            )

        assert exc_info.value.code == "429"
        assert "Rate limit exceeded" in exc_info.value.message
    finally:
        litellm.disable_token_counter = original_disable
        litellm.proxy.proxy_server._get_provider_token_counter = original_get_provider_token_counter


@pytest.mark.asyncio
async def test_anthropic_endpoint_returns_anthropic_error_format():
    """
    Test that /v1/messages/count_tokens returns errors in Anthropic format.
    """
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints
    import litellm.proxy.proxy_server as proxy_server

    # Mock request object
    mock_request = MagicMock(spec=Request)
    mock_request.headers = {}
    mock_request_data = {
        "model": "claude-bedrock",
        "messages": [{"role": "user", "content": "Hello!"}],
    }

    async def mock_read_request_body(request):
        return mock_request_data

    mock_user_api_key_dict = MagicMock()

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    original_token_counter = proxy_server.count_request_tokens

    # Mock token_counter to raise ProxyException with Bedrock-style error
    async def mock_token_counter_error(
        request,
        call_endpoint=False,
        messages_format="openai",
        output_format=None,
        routing=None,
    ):
        raise ProxyException(
            message='{"detail":{"message":"Input is too long for requested model."}}',
            type="token_counting_error",
            param="model",
            code=400,
        )

    proxy_server.count_request_tokens = mock_token_counter_error

    try:
        response: Final[object] = await anthropic_count_tokens(mock_request, mock_user_api_key_dict)

        assert isinstance(response, JSONResponse)
        assert response.status_code == 400
        detail = json.loads(bytes(response.body))
        assert detail["type"] == "error"
        assert detail["error"]["type"] == "invalid_request_error"
        assert detail["error"]["message"] == "Input is too long for requested model."
    finally:
        anthropic_endpoints.read_request_body = original_read_request_body
        proxy_server.count_request_tokens = original_token_counter


@pytest.mark.asyncio
async def test_anthropic_endpoint_403_permission_error_format():
    """
    Test that 403 errors are returned as permission_error in Anthropic format.
    """
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints
    import litellm.proxy.proxy_server as proxy_server

    mock_request = MagicMock(spec=Request)
    mock_request.headers = {}
    mock_request_data = {
        "model": "claude-bedrock",
        "messages": [{"role": "user", "content": "Hello!"}],
    }

    async def mock_read_request_body(request):
        return mock_request_data

    mock_user_api_key_dict = MagicMock()

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    original_token_counter = proxy_server.count_request_tokens

    # Mock token_counter to raise ProxyException with 403 error
    async def mock_token_counter_error(
        request,
        call_endpoint=False,
        messages_format="openai",
        output_format=None,
        routing=None,
    ):
        raise ProxyException(
            message='{"Message":"Bearer Token has expired"}',
            type="token_counting_error",
            param="model",
            code=403,
        )

    proxy_server.count_request_tokens = mock_token_counter_error

    try:
        response: Final[object] = await anthropic_count_tokens(mock_request, mock_user_api_key_dict)

        assert isinstance(response, JSONResponse)
        assert response.status_code == 403
        detail = json.loads(bytes(response.body))
        assert detail["type"] == "error"
        assert detail["error"]["type"] == "permission_error"
        assert detail["error"]["message"] == "Bearer Token has expired"
    finally:
        anthropic_endpoints.read_request_body = original_read_request_body
        proxy_server.count_request_tokens = original_token_counter


@pytest.mark.asyncio
async def test_anthropic_endpoint_429_rate_limit_error_format():
    """
    Test that 429 errors are returned as rate_limit_error in Anthropic format.
    """
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints
    import litellm.proxy.proxy_server as proxy_server

    mock_request = MagicMock(spec=Request)
    mock_request.headers = {}
    mock_request_data = {
        "model": "claude-bedrock",
        "messages": [{"role": "user", "content": "Hello!"}],
    }

    async def mock_read_request_body(request):
        return mock_request_data

    mock_user_api_key_dict = MagicMock()

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    original_token_counter = proxy_server.count_request_tokens

    # Mock token_counter to raise ProxyException with 429 error
    async def mock_token_counter_error(
        request,
        call_endpoint=False,
        messages_format="openai",
        output_format=None,
        routing=None,
    ):
        raise ProxyException(
            message="Rate limit exceeded",
            type="token_counting_error",
            param="model",
            code=429,
        )

    proxy_server.count_request_tokens = mock_token_counter_error

    try:
        response: Final[object] = await anthropic_count_tokens(mock_request, mock_user_api_key_dict)

        assert isinstance(response, JSONResponse)
        assert response.status_code == 429
        detail = json.loads(bytes(response.body))
        assert detail["type"] == "error"
        assert detail["error"]["type"] == "rate_limit_error"
        assert detail["error"]["message"] == "Rate limit exceeded"
    finally:
        anthropic_endpoints.read_request_body = original_read_request_body
        proxy_server.count_request_tokens = original_token_counter


class _ScriptedCounter(BaseTokenCounter):
    def __init__(self, replies: dict[str, TokenCountResponse], burst: int = 1) -> None:
        self._replies = replies
        self._burst = burst
        self._burst_arrived = asyncio.Event()
        self.calls: list[tuple[str, object, object, object]] = []
        self.regions: list[object] = []

    def should_use_token_counting_api(self, custom_llm_provider: str | None = None) -> bool:
        return True

    async def count_tokens(
        self,
        model_to_use: str,
        messages: object,
        contents: object,
        deployment: object = None,
        request_model: str = "",
        tools: object = None,
        system: object = None,
        messages_format: TokenCountMessagesFormat = "openai",
        output_format: JsonValue = None,
        context_management: object = None,
    ) -> TokenCountResponse | None:
        self.calls.append((model_to_use, messages, tools, system))
        self.regions.append(None if deployment is None else deployment["litellm_params"].get("aws_region_name"))
        if len(self.calls) >= self._burst:
            self._burst_arrived.set()
        await self._burst_arrived.wait()
        return self._replies[model_to_use]


def _provider_reply(
    model: str, total_tokens: int = 0, status_code: int | None = None, rejected_before_provider_call: bool = False
) -> TokenCountResponse:
    return TokenCountResponse(
        total_tokens=total_tokens,
        request_model="sonnet-5-5",
        model_used=model,
        tokenizer_type="bedrock_api",
        error=status_code is not None,
        error_message=None if status_code is None else f"scripted {status_code} for {model}",
        status_code=status_code,
        rejected_before_provider_call=rejected_before_provider_call,
    )


_COUNT_REQUEST = TokenCountRequest(
    model="sonnet-5-5",
    messages=[{"role": "user", "content": "hello"}],
    tools=[{"name": "get_quote", "input_schema": {"type": "object"}}],
    system="be brief",
)


_SONNET_DEPLOYMENT: Final = MappingProxyType(
    {"litellm_params": {"model": "bedrock/us.anthropic.claude-sonnet-5-5", "aws_region_name": "us-west-2"}}
)
_OPUS_IN_US_EAST_1: Final = TokenCountModel(model="us.anthropic.claude-opus-5-5", region="us-east-1")


async def _ladder(
    counter: _ScriptedCounter, settings: TokenCountSettings, local_estimate_allowed: bool = True
) -> TokenCountResponse | ProviderCountFailure | None:
    return await _provider_token_count(
        count_with=partial(
            _try_provider_token_count,
            counter,
            "bedrock",
            messages=_COUNT_REQUEST.messages,
            contents=_COUNT_REQUEST.contents,
            deployment=_SONNET_DEPLOYMENT,
            request_model=_COUNT_REQUEST.model,
            tools=_COUNT_REQUEST.tools,
            system=_COUNT_REQUEST.system,
        ),
        model_to_use="us.anthropic.claude-sonnet-5-5",
        settings=settings,
        local_estimate_allowed=local_estimate_allowed,
    )


@pytest.mark.asyncio
async def test_model_without_token_count_model_counts_itself_in_the_deployment_region():
    counter: Final = _ScriptedCounter({"us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", total_tokens=447)})

    result: Final = await _ladder(counter, TokenCountSettings(framing=10, count_model=None))

    assert result is not None
    assert (result.total_tokens, result.count_source) == (447, "provider")
    assert ([call[0] for call in counter.calls], counter.regions) == (["us.anthropic.claude-sonnet-5-5"], ["us-west-2"])


@pytest.mark.parametrize(
    ("count_model", "region"),
    [
        (_OPUS_IN_US_EAST_1, "us-east-1"),
        (TokenCountModel(model="us.anthropic.claude-opus-5-5", region=None), "us-west-2"),
    ],
)
@pytest.mark.asyncio
async def test_token_count_model_counts_the_same_request_in_its_own_region_without_trying_the_model(
    count_model: TokenCountModel, region: str
):
    counter: Final = _ScriptedCounter({"us.anthropic.claude-opus-5-5": _provider_reply("opus", total_tokens=447)})

    result: Final = await _ladder(counter, TokenCountSettings(framing=None, count_model=count_model))

    assert result is not None
    assert (result.total_tokens, result.count_source, result.model_used) == (
        447,
        "token_count_model",
        "us.anthropic.claude-opus-5-5",
    )
    assert ([call[0] for call in counter.calls], counter.regions) == (["us.anthropic.claude-opus-5-5"], [region])
    assert counter.calls[0][1:] == (_COUNT_REQUEST.messages, _COUNT_REQUEST.tools, _COUNT_REQUEST.system)
    assert _SONNET_DEPLOYMENT["litellm_params"]["aws_region_name"] == "us-west-2"


@pytest.mark.parametrize("status_code", (400, 401, 403, 404, 429, 500))
@pytest.mark.parametrize("framing", (None, 0, 10))
@pytest.mark.asyncio
async def test_provider_count_errors_preserve_legacy_local_fallback(status_code: int, framing: int | None):
    counter: Final = _ScriptedCounter(
        {"us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", status_code=status_code)}
    )

    result: Final = await _ladder(counter, TokenCountSettings(framing=framing, count_model=None))

    assert isinstance(result, ProviderCountFailure)
    assert (result.status_code, result.message) == (status_code, f"scripted {status_code} for sonnet")


@pytest.mark.parametrize("status_code", [400, 403, 404, 500])
@pytest.mark.asyncio
async def test_token_count_model_failure_names_its_region_so_the_user_can_enable_it(status_code: int):
    counter: Final = _ScriptedCounter(
        {"us.anthropic.claude-opus-5-5": _provider_reply("opus", status_code=status_code)}
    )

    result: Final = await _ladder(counter, TokenCountSettings(framing=None, count_model=_OPUS_IN_US_EAST_1))

    assert isinstance(result, ProviderCountFailure)
    assert result.status_code == status_code
    assert result.message.startswith(f"scripted {status_code} for opus")
    assert "us.anthropic.claude-opus-5-5 in us-east-1" in result.message
    assert len(counter.calls) == 1


@pytest.mark.asyncio
async def test_token_count_model_without_a_region_preserves_its_error_for_a_failed_local_estimate():
    counter: Final = _ScriptedCounter({"us.anthropic.claude-opus-5-5": _provider_reply("opus", status_code=404)})

    result: Final = await _ladder(
        counter,
        TokenCountSettings(
            framing=None, count_model=TokenCountModel(model="us.anthropic.claude-opus-5-5", region=None)
        ),
    )

    assert isinstance(result, ProviderCountFailure)
    assert (result.status_code, result.message) == (404, "scripted 404 for opus")


@pytest.mark.asyncio
async def test_uncountable_model_without_framing_preserves_legacy_local_fallback():
    counter: Final = _ScriptedCounter({"us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", status_code=404)})

    result: Final = await _ladder(counter, TokenCountSettings(framing=None, count_model=None))

    assert isinstance(result, ProviderCountFailure)
    assert (result.status_code, result.message) == (404, "scripted 404 for sonnet")


@pytest.mark.asyncio
async def test_uncountable_model_with_framing_falls_through_to_the_local_estimate():
    counter: Final = _ScriptedCounter({"us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", status_code=400)})

    result: Final = await _ladder(counter, TokenCountSettings(framing=0, count_model=None))

    assert isinstance(result, ProviderCountFailure)
    assert len(counter.calls) == 1


@pytest.mark.parametrize("status_code", [400, 404])
@pytest.mark.asyncio
async def test_token_count_model_failure_allows_a_framed_local_estimate(status_code: int):
    counter: Final = _ScriptedCounter(
        {"us.anthropic.claude-opus-5-5": _provider_reply("opus", status_code=status_code)}
    )

    result: Final = await _ladder(counter, TokenCountSettings(framing=78, count_model=_OPUS_IN_US_EAST_1))

    assert isinstance(result, ProviderCountFailure)
    assert result.status_code == status_code
    assert "us.anthropic.claude-opus-5-5 in us-east-1" in result.message


@pytest.mark.asyncio
async def test_uncountable_model_with_framing_raises_when_local_counting_is_disabled():
    counter: Final = _ScriptedCounter({"us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", status_code=400)})

    with pytest.raises(ProxyException) as raised:
        await _ladder(counter, TokenCountSettings(framing=10, count_model=None), local_estimate_allowed=False)

    assert raised.value.code == "400"


@pytest.mark.asyncio
async def test_rejected_provider_conversion_still_allows_a_local_estimate():
    counter: Final = _ScriptedCounter(
        {
            "us.anthropic.claude-sonnet-5-5": _provider_reply(
                "sonnet", status_code=400, rejected_before_provider_call=True
            )
        }
    )

    result: Final = await _ladder(counter, TokenCountSettings(framing=100, count_model=None))

    assert isinstance(result, ProviderCountFailure)
    assert (result.status_code, result.message) == (400, "scripted 400 for sonnet")


@pytest.mark.parametrize("model", ["openai/gpt-5.4-mini", "gemini/gemini-3.8-flash"])
@pytest.mark.asyncio
async def test_framing_keeps_the_400_for_blocks_the_provider_counter_cannot_convert(
    monkeypatch: pytest.MonkeyPatch, model: str
):
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "framed",
                    "litellm_params": {"model": model, "api_key": "sk-unused-framed"},
                    "model_info": {"token_count_framing": 100},
                }
            ]
        ),
    )
    search_result: Final = {"type": "search_result", "source": "https://example.com", "title": "Notes", "content": []}

    with pytest.raises(ProxyException) as raised:
        await count_request_tokens(
            request=TokenCountRequest(
                model="framed",
                messages=[{"role": "user", "content": [{"type": "text", "text": "Summarize."}, search_result]}],
            ),
            call_endpoint=True,
            messages_format="anthropic",
        )

    assert raised.value.code == "400"
    assert "search_result" in raised.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unreadable_body",
    [
        pytest.param(
            {
                "messages": [
                    {"role": "user", "content": "What is new?"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "server_tool_use",
                                "id": "srvtoolu_01",
                                "name": "web_search",
                                "input": {"query": "new"},
                            },
                            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_01", "content": []},
                        ],
                    },
                ]
            },
            id="web_search_blocks",
        ),
        pytest.param(
            {
                "messages": [{"role": "user", "content": "What is new?"}],
                "tools": [{"name": "search", "input_schema": {"type": "object", "properties": {"query": True}}}],
            },
            id="boolean_subschema_tool",
        ),
        pytest.param(
            {
                "messages": [{"role": "user", "content": "What is new?"}],
                "tools": [
                    {"name": "search", "input_schema": {"type": "object", "properties": {"tags": {"type": "array"}}}}
                ],
            },
            id="array_schema_without_items",
        ),
    ],
)
async def test_framed_estimate_that_cannot_read_the_body_answers_the_provider_error(
    monkeypatch: pytest.MonkeyPatch, unreadable_body: dict[str, list[dict[str, object]]]
):
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "kimi", "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"}}]),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )

    with pytest.raises(ProxyException) as raised:
        await token_counter(request=TokenCountRequest(model="kimi", **unreadable_body), call_endpoint=True)
    readable: Final = await token_counter(
        request=TokenCountRequest(model="kimi", messages=[{"role": "user", "content": "What is new?"}]),
        call_endpoint=True,
    )

    assert (raised.value.code, raised.value.message) == ("400", "scripted 400 for kimi")
    assert readable.count_source == "local_estimate"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contents",
    [
        pytest.param([{"role": "user", "parts": [{"text": "What is new in the release notes?"}]}], id="text"),
        pytest.param(
            [
                {"role": "user", "parts": [{"text": "Weather in Paris?"}]},
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}, "thoughtSignature": "c2ln"}
                    ],
                },
                {
                    "role": "user",
                    "parts": [{"functionResponse": {"name": "get_weather", "response": {"forecast": "Sun"}}}],
                },
            ],
            id="sdk_agent_loop",
        ),
        pytest.param(
            [
                {"role": "user", "parts": [{"text": "Hi"}]},
                {"role": "model", "parts": [{"text": "Hello!", "thoughtSignature": "c2ln"}]},
                {"role": "user", "parts": [{"text": "What is new?"}]},
            ],
            id="sdk_chat_with_a_thought_signature",
        ),
        pytest.param([], id="empty"),
    ],
)
async def test_framed_estimate_counts_google_contents_like_the_same_conversation_sent_as_messages(
    monkeypatch: pytest.MonkeyPatch, contents: list[dict[str, object]]
):
    _framed_kimi(monkeypatch)
    google_request: Final = _google_count_tokens_request("kimi", {"contents": contents})

    from_google: Final = await token_counter(request=google_request, call_endpoint=True)
    from_messages: Final = await token_counter(
        request=TokenCountRequest(model="kimi", messages=google_request.messages), call_endpoint=True
    )

    assert from_google.count_source == "local_estimate"
    assert from_google.total_tokens == from_messages.total_tokens


@pytest.mark.asyncio
async def test_framed_deployment_whose_custom_tokenizer_cannot_load_answers_the_provider_error(
    monkeypatch: pytest.MonkeyPatch,
):
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "kimi",
                    "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"},
                    "model_info": {"custom_tokenizer": {"identifier": "moonshotai/kimi-k3", "revision": "main"}},
                }
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )

    with pytest.raises(ProxyException) as raised:
        await token_counter(
            request=TokenCountRequest(model="kimi", messages=[{"role": "user", "content": "What is new?"}]),
            call_endpoint=True,
        )

    assert (raised.value.code, raised.value.message) == ("400", "scripted 400 for kimi")


def _framed_kimis_with_custom_tokenizers(
    monkeypatch: pytest.MonkeyPatch, tokenizers: Mapping[str, tuple[str, str]], burst: int = 1
) -> None:
    counter: Final = _ScriptedCounter(
        {
            "us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400),
            "us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", total_tokens=12),
        },
        burst=burst,
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "sonnet",
                    "litellm_params": {"model": "bedrock/us.anthropic.claude-sonnet-5-5"},
                    "model_info": {"token_count_model": {}},
                },
                *(
                    {
                        "model_name": name,
                        "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"},
                        "model_info": {
                            "custom_tokenizer": {"identifier": identifier, "revision": revision, "auth_token": None}
                        },
                    }
                    for name, (identifier, revision) in tokenizers.items()
                ),
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )


def _framed_kimi_with_custom_tokenizer(monkeypatch: pytest.MonkeyPatch, identifier: str) -> None:
    _framed_kimis_with_custom_tokenizers(monkeypatch, {"kimi": (identifier, "main")})


async def _count_status(model: str = "kimi") -> str:
    try:
        response: Final = await token_counter(
            request=TokenCountRequest(model=model, messages=[{"role": "user", "content": "What is new?"}]),
            call_endpoint=True,
        )
    except ProxyException as e:
        return e.code
    return response.count_source or ""


class _SkippableClockLoop(asyncio.SelectorEventLoop):
    skipped_seconds: float = 0.0

    def time(self) -> float:
        return super().time() + self.skipped_seconds

    def skip(self, seconds: float) -> None:
        self.skipped_seconds += seconds


def _run_on_skippable_clock(
    scenario: Callable[[_SkippableClockLoop], Coroutine[object, object, tuple[str, ...]]],
) -> tuple[str, ...]:
    loop: Final = _SkippableClockLoop()
    try:
        return loop.run_until_complete(scenario(loop))
    finally:
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()


async def _until_finished(tasks: tuple[asyncio.Future[str], ...], count: int) -> None:
    for finished in itertools.islice(asyncio.as_completed(tasks), count):
        await finished


def _tokenizer_that_panics_while_encoding() -> SelectTokenizerResponse:
    template: Final = Tokenizer(WordLevel({"[UNK]": 0, "<s>": 1}, unk_token="[UNK]"))
    template.pre_tokenizer = Whitespace()
    template.post_processor = TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    spec: Final = json.loads(template.to_str())
    return litellm.utils.create_tokenizer(
        json.dumps({**spec, "post_processor": {**spec["post_processor"], "special_tokens": {}}})
    )


def test_hanging_tokenizer_download_answers_the_provider_error_after_the_wait_with_one_download_while_it_runs(
    monkeypatch: pytest.MonkeyPatch,
):
    _framed_kimi_with_custom_tokenizer(monkeypatch, "lit-tests/hanging-tokenizer")
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    downloads: Final[list[str]] = []

    def hanging_download(model: str, custom_tokenizer: object = None) -> NoReturn:
        downloads.append(model)
        download_started.set()
        hub_released.wait(10)
        raise OSError("hub unreachable")

    monkeypatch.setattr(litellm.utils, "_select_tokenizer", hanging_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_REUSE_SECONDS", 1e-9)

    async def burst_past_the_wait_then_one_more(loop: _SkippableClockLoop) -> tuple[str, ...]:
        try:
            burst: Final = asyncio.gather(*(_count_status() for _ in range(60)))
            await asyncio.to_thread(download_started.wait, 10)
            loop.skip(31)
            answered: Final = await asyncio.wait_for(burst, 8)
            later: Final = await asyncio.wait_for(_count_status(), 8)
        finally:
            hub_released.set()
        return (*answered, later)

    assert set(_run_on_skippable_clock(burst_past_the_wait_then_one_more)) == {"400"}
    assert len(downloads) == 1


@pytest.mark.asyncio
async def test_framed_count_waits_for_a_tokenizer_download_that_finishes_within_the_wait(
    monkeypatch: pytest.MonkeyPatch,
):
    _framed_kimi_with_custom_tokenizer(monkeypatch, "lit-tests/slow-tokenizer")
    real_select_tokenizer: Final = litellm.utils._select_tokenizer
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()

    def slow_download(model: str, custom_tokenizer: object = None):
        download_started.set()
        hub_released.wait(10)
        return real_select_tokenizer(model="gpt-5.4-mini")

    monkeypatch.setattr(litellm.utils, "_select_tokenizer", slow_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)
    count: Final = asyncio.create_task(_count_status())
    try:
        await asyncio.to_thread(download_started.wait, 10)
    finally:
        hub_released.set()

    assert await asyncio.wait_for(count, 10) == "local_estimate"


@pytest.mark.asyncio
async def test_failed_tokenizer_download_is_reused_until_the_retry_window_passes(monkeypatch: pytest.MonkeyPatch):
    _framed_kimi_with_custom_tokenizer(monkeypatch, "lit-tests/flaky-tokenizer")
    real_select_tokenizer: Final = litellm.utils._select_tokenizer
    downloads: Final[list[str]] = []

    def hub_down_once(model: str, custom_tokenizer: object = None):
        downloads.append(model)
        if len(downloads) == 1:
            raise OSError("hub unreachable")
        return real_select_tokenizer(model="gpt-5.4-mini")

    monkeypatch.setattr(litellm.utils, "_select_tokenizer", hub_down_once)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_REUSE_SECONDS", 1e9)
    within_window: Final = [await _count_status() for _ in range(3)]
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_REUSE_SECONDS", 1e-9)
    after_window: Final = await _count_status()

    assert within_window == ["400", "400", "400"]
    assert after_window == "local_estimate"
    assert len(downloads) == 2


def test_failed_tokenizer_load_is_reused_for_the_window_after_it_fails(monkeypatch: pytest.MonkeyPatch):
    _framed_kimi_with_custom_tokenizer(monkeypatch, "lit-tests/slow-failing-tokenizer")
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    downloads: Final[list[str]] = []

    def slow_failing_download(model: str, custom_tokenizer: object = None) -> NoReturn:
        downloads.append(model)
        download_started.set()
        hub_released.wait(10)
        raise OSError("hub unreachable")

    monkeypatch.setattr(litellm.utils, "_select_tokenizer", slow_failing_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 1000)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_REUSE_SECONDS", 60)

    async def fail_after_longer_than_the_window_then_retry(loop: _SkippableClockLoop) -> tuple[str, ...]:
        first: Final = asyncio.ensure_future(_count_status())
        try:
            await asyncio.to_thread(download_started.wait, 10)
            loop.skip(120)
        finally:
            hub_released.set()
        return await asyncio.wait_for(first, 8), await asyncio.wait_for(_count_status(), 8)

    assert _run_on_skippable_clock(fail_after_longer_than_the_window_then_retry) == ("400", "400")
    assert len(downloads) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "second_tokenizer",
    [("lit-tests/tokenizer-b", "main"), ("lit-tests/tokenizer-a", "v2")],
    ids=["identifier", "revision"],
)
async def test_framed_deployments_with_different_custom_tokenizers_each_load_their_own(
    monkeypatch: pytest.MonkeyPatch, second_tokenizer: tuple[str, str]
):
    _framed_kimis_with_custom_tokenizers(
        monkeypatch, {"kimi-a": ("lit-tests/tokenizer-a", "main"), "kimi-b": second_tokenizer}
    )
    real_select_tokenizer: Final = litellm.utils._select_tokenizer
    loaded: Final[list[object]] = []

    def load(model: str, custom_tokenizer: object = None) -> SelectTokenizerResponse:
        loaded.append(custom_tokenizer)
        return real_select_tokenizer(model="gpt-5.4-mini")

    monkeypatch.setattr(litellm.utils, "_select_tokenizer", load)

    statuses: Final = [await _count_status(name) for name in ("kimi-a", "kimi-b")]

    assert statuses == ["local_estimate", "local_estimate"]
    assert loaded == [
        {"identifier": "lit-tests/tokenizer-a", "revision": "main", "auth_token": None},
        {"identifier": second_tokenizer[0], "revision": second_tokenizer[1], "auth_token": None},
    ]


@pytest.mark.asyncio
async def test_tokenizer_loads_past_the_cap_answer_the_provider_error_without_stalling_other_counts(
    monkeypatch: pytest.MonkeyPatch,
):
    tokenizers: Final = {f"kimi-{n}": (f"lit-tests/unreachable-tokenizer-{n}", "main") for n in range(5)}
    _framed_kimis_with_custom_tokenizers(monkeypatch, tokenizers, burst=len(tokenizers))
    real_select_tokenizer: Final = litellm.utils._select_tokenizer
    hub_released: Final = threading.Event()
    downloads: Final[list[object]] = []

    def held_download(model: str, custom_tokenizer: object = None) -> SelectTokenizerResponse:
        downloads.append(custom_tokenizer)
        hub_released.wait(10)
        return real_select_tokenizer(model="gpt-5.4-mini")

    monkeypatch.setattr(litellm.utils, "_select_tokenizer", held_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_MAX_RUNNING", 2)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)
    monkeypatch.setattr(anyio.to_thread.current_default_thread_limiter(), "total_tokens", 2)
    framed: Final = tuple(asyncio.ensure_future(_count_status(name)) for name in tokenizers)
    try:
        await asyncio.wait_for(_until_finished(framed, 3), 8)
        unrelated: Final = await asyncio.wait_for(_count_status("sonnet"), 5)
    finally:
        hub_released.set()
    statuses: Final = await asyncio.wait_for(asyncio.gather(*framed), 8)

    assert sorted(statuses) == ["400"] * 3 + ["local_estimate"] * 2
    assert unrelated == "provider"
    assert len(downloads) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("panics_while", ["loading", "counting"])
async def test_framed_count_answers_the_provider_error_when_the_tokenizer_panics(
    monkeypatch: pytest.MonkeyPatch, panics_while: str
):
    _framed_kimi_with_custom_tokenizer(monkeypatch, f"lit-tests/panicking-tokenizer-{panics_while}")
    panicking: Final = _tokenizer_that_panics_while_encoding()

    def load(model: str, custom_tokenizer: object = None) -> SelectTokenizerResponse:
        if panics_while == "loading":
            panicking["tokenizer"].encode("hello world")
        return panicking

    monkeypatch.setattr(litellm.utils, "_select_tokenizer", load)

    assert await _count_status() == "400"


def _framed_kimi(monkeypatch: pytest.MonkeyPatch) -> None:
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "kimi", "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"}}]),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )


@pytest.mark.asyncio
async def test_local_count_loads_the_tokenizer_again_after_a_failed_load(monkeypatch: pytest.MonkeyPatch):
    _framed_kimi_with_custom_tokenizer(monkeypatch, "lit-tests/local-route-tokenizer")
    real_select_tokenizer: Final = litellm.utils._select_tokenizer
    downloads: Final[list[str]] = []

    def hub_down_once(model: str, custom_tokenizer: object = None):
        downloads.append(model)
        if len(downloads) == 1:
            raise OSError("hub unreachable")
        return real_select_tokenizer(model="gpt-5.4-mini")

    monkeypatch.setattr(litellm.utils, "_select_tokenizer", hub_down_once)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_REUSE_SECONDS", 1e9)
    request: Final = TokenCountRequest(model="kimi", messages=[{"role": "user", "content": "What is new?"}])

    with pytest.raises(OSError, match="hub unreachable"):
        await token_counter(request=request)
    retried: Final = await token_counter(request=request)

    assert retried.count_source == "local_estimate" and retried.total_tokens > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reuse_seconds", "tokenizer_types"),
    [(1e9, ("openai_tokenizer", "openai_tokenizer")), (1e-9, ("openai_tokenizer", "huggingface_tokenizer"))],
    ids=["within_the_window", "after_the_window"],
)
async def test_framed_count_loads_the_tokenizer_again_only_after_the_window_of_a_load_that_fell_back(
    monkeypatch: pytest.MonkeyPatch, reuse_seconds: float, tokenizer_types: tuple[str, str]
):
    _framed_kimi(monkeypatch)
    real_select_tokenizer: Final = litellm.utils._select_tokenizer
    hub_tokenizer: Final = litellm.utils.create_tokenizer(
        Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")).to_str()
    )
    loads: Final[list[str]] = []

    def hub_up_on_the_second_load(model: str, custom_tokenizer: object = None):
        loads.append(model)
        return real_select_tokenizer(model="gpt-5.4-mini") if len(loads) == 1 else hub_tokenizer

    monkeypatch.setattr(litellm.utils, "_select_tokenizer", hub_up_on_the_second_load)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_REUSE_SECONDS", reuse_seconds)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_MAX_RUNNING", 1)
    request: Final = TokenCountRequest(model="kimi", messages=[{"role": "user", "content": "What is new?"}])

    first: Final = await token_counter(request=request, call_endpoint=True)
    second: Final = await token_counter(request=request, call_endpoint=True)

    assert (first.tokenizer_type, second.tokenizer_type) == tokenizer_types


async def _fork_guard_traceback_frames() -> int:
    with pytest.raises(ForkedAfterNativeRuntimeStarted) as raised:
        await token_counter(
            request=TokenCountRequest(model="kimi", messages=[{"role": "user", "content": "What is new?"}]),
            call_endpoint=True,
        )
    return len(traceback.extract_tb(raised.value.__traceback__))


@pytest.mark.asyncio
async def test_fork_guard_error_while_loading_the_tokenizer_is_raised_to_every_count_sharing_the_load(
    monkeypatch: pytest.MonkeyPatch,
):
    _framed_kimi(monkeypatch)

    def forked_load(model: str, custom_tokenizer: object = None) -> NoReturn:
        raise ForkedAfterNativeRuntimeStarted("native runtime started before fork")

    monkeypatch.setattr(litellm.utils, "_select_tokenizer", forked_load)

    frames: Final = [await _fork_guard_traceback_frames() for _ in range(3)]

    assert len(set(frames)) == 1


@pytest.mark.asyncio
async def test_swallowed_estimate_error_is_logged_by_type_without_the_request_content(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "kimi", "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"}}]),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )
    verbose_proxy_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name), pytest.raises(ProxyException):
            await token_counter(
                request=TokenCountRequest(
                    model="kimi",
                    messages=[
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "ok", "tool_calls": "private-marker-in-the-prompt"},
                    ],
                ),
                call_endpoint=True,
            )
    finally:
        verbose_proxy_logger.removeHandler(caplog.handler)

    warnings: Final = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("count error 400" in message and "ValueError" in message for message in warnings)
    assert not any("private-marker-in-the-prompt" in message for message in warnings)


@pytest.mark.asyncio
async def test_fork_guard_error_in_the_estimate_is_never_answered_as_the_provider_error():
    async def forked_estimate() -> NoReturn:
        raise ForkedAfterNativeRuntimeStarted("native runtime started before fork")

    with pytest.raises(ForkedAfterNativeRuntimeStarted):
        await _estimate_or_provider_error(
            forked_estimate(), provider_failure=ProviderCountFailure(status_code=400, message="scripted 400")
        )


@pytest.mark.asyncio
async def test_local_estimate_adds_the_configured_framing_once_per_request(monkeypatch: pytest.MonkeyPatch):
    def deployment(name: str, model_info: dict[str, object]) -> dict[str, object]:
        return {
            "model_name": name,
            "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": f"sk-unused-{name}"},
            "model_info": model_info,
        }

    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[deployment("framed", {"token_count_framing": 100}), deployment("plain", {})]),
    )
    messages: Final = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello there"}]

    plain: Final = await token_counter(request=TokenCountRequest(model="plain", messages=messages))
    framed: Final = await token_counter(request=TokenCountRequest(model="framed", messages=messages))
    framed_prompt: Final = await token_counter(request=TokenCountRequest(model="framed", prompt="hello there"))

    assert plain.total_tokens == litellm.token_counter(model="gpt-5.4-mini", messages=messages)
    assert framed.total_tokens == plain.total_tokens + 100
    assert (plain.count_source, framed.count_source) == ("local_estimate", "local_estimate")
    assert framed_prompt.total_tokens == litellm.token_counter(model="gpt-5.4-mini", text="hello there")


@pytest.mark.asyncio
async def test_framing_comes_from_the_row_the_deployment_provider_or_base_model_names(monkeypatch: pytest.MonkeyPatch):
    def deployment(name: str, litellm_params: dict[str, object], model_info: dict[str, object]) -> dict[str, object]:
        return {
            "model_name": name,
            "litellm_params": {**litellm_params, "api_key": "unused", "api_base": "https://unused.invalid"},
            "model_info": model_info,
        }

    kimi: Final = "databricks/system.ai.kimi-k3"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                deployment("prefixed", {"model": kimi}, {}),
                deployment("split", {"model": "system.ai.kimi-k3", "custom_llm_provider": "databricks"}, {}),
                deployment("aliased", {"model": "gpt-5.4-mini", "custom_llm_provider": "openai"}, {"base_model": kimi}),
            ]
        ),
    )
    messages: Final = [{"role": "user", "content": "hello there"}]
    framing: Final = cost_map_entry(kimi)["token_count_framing"]

    prefixed: Final = await token_counter(request=TokenCountRequest(model="prefixed", messages=messages))
    split: Final = await token_counter(request=TokenCountRequest(model="split", messages=messages))
    aliased: Final = await token_counter(request=TokenCountRequest(model="aliased", messages=messages))

    assert prefixed.total_tokens == litellm.token_counter(model="system.ai.kimi-k3", messages=messages) + framing
    assert split.total_tokens == prefixed.total_tokens
    assert aliased.total_tokens == litellm.token_counter(model="gpt-5.4-mini", messages=messages) + framing


_KIMI_WEATHER: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def _byte_level_kimi_k3(path: Path) -> KimiK3TokenizerSource:
    path.write_bytes(b"\n".join(base64.b64encode(bytes((value,))) + b" %d" % value for value in range(256)))
    return KimiK3TokenizerSource(ranks_path=lambda: str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _available_kimi_k3(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tiktoken.Encoding:
    source: Final = _byte_level_kimi_k3(tmp_path / "tiktoken.model")
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_KIMI_K3_ENCODINGS", KimiK3Encodings(source=source, retry_after_seconds=60)
    )
    encoding: Final = load_kimi_k3_encoding(source)
    assert encoding is not None
    return encoding


def _shipped_kimi_k3_framing() -> int:
    framing: Final = cost_map_entry("bedrock/us.moonshotai.kimi-k3")["token_count_framing"]
    assert isinstance(framing, int)
    return framing


@pytest.mark.asyncio
async def test_bedrock_kimi_k3_is_counted_with_its_tokenizer_plus_the_shipped_framing_in_both_request_formats(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _framed_kimi(monkeypatch)
    encoding: Final = _available_kimi_k3(monkeypatch, tmp_path)
    question: Final = {"role": "user", "content": "Weather in Paris?"}
    openai_messages: Final = [
        {"role": "system", "content": "Be terse."},
        question,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "Sun"},
    ]

    openai: Final = await count_request_tokens(
        request=TokenCountRequest(model="kimi", messages=openai_messages, tools=[_KIMI_WEATHER]), call_endpoint=True
    )
    anthropic: Final = await count_request_tokens(
        request=TokenCountRequest(
            model="kimi",
            system="Be terse.",
            messages=[
                question,
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"city": "Paris"}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "Sun"}]},
            ],
            tools=[
                {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "input_schema": _KIMI_WEATHER["function"]["parameters"],
                }
            ],
        ),
        call_endpoint=True,
        messages_format="anthropic",
    )
    exact: Final = kimi_k3_tokens(encoding, "us.moonshotai.kimi-k3", openai_messages, [_KIMI_WEATHER])

    assert exact is not None
    assert (openai.total_tokens, openai.tokenizer_type, openai.count_source) == (
        exact + _shipped_kimi_k3_framing(),
        "huggingface_tokenizer",
        "local_estimate",
    )
    assert (anthropic.total_tokens, anthropic.tokenizer_type) == (openai.total_tokens, "huggingface_tokenizer")


@pytest.mark.asyncio
async def test_bedrock_kimi_k3_deployment_with_a_custom_tokenizer_keeps_counting_with_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _framed_kimi_with_custom_tokenizer(monkeypatch, "lit-tests/kimi-custom-tokenizer")
    _available_kimi_k3(monkeypatch, tmp_path)
    custom: Final = litellm.utils._select_tokenizer(model="gpt-5.4-mini")
    monkeypatch.setattr(litellm.utils, "_select_tokenizer", lambda model, custom_tokenizer=None: custom)
    messages: Final = [{"role": "user", "content": "What is new?"}]

    counted: Final = await token_counter(request=TokenCountRequest(model="kimi", messages=messages), call_endpoint=True)

    assert counted.total_tokens == (
        litellm.token_counter(model=counted.model_used, messages=messages, custom_tokenizer=custom)
        + kimi_k3_template_tokens(len(messages), False)
        + _shipped_kimi_k3_framing()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "tools", "template_tokens"),
    [
        pytest.param([{"role": "user", "content": "What is new?"}], None, 14, id="one_message"),
        pytest.param(
            [
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": "Sunny."},
                {"role": "user", "content": "And Oslo?"},
            ],
            [_KIMI_WEATHER],
            14 + 3 * 13 + 40,
            id="turns_and_tools",
        ),
    ],
)
async def test_bedrock_kimi_k3_without_its_tokenizer_adds_the_template_offsets_to_the_local_estimate(
    monkeypatch: pytest.MonkeyPatch,
    messages: list[dict[str, object]],
    tools: list[dict[str, object]] | None,
    template_tokens: int,
):
    _framed_kimi(monkeypatch)

    counted: Final = await token_counter(
        request=TokenCountRequest(model="kimi", messages=messages, tools=tools), call_endpoint=True
    )
    estimate: Final = litellm.token_counter(
        model=counted.model_used,
        messages=messages,
        tools=tools,
        custom_tokenizer=litellm.utils._select_tokenizer(model=counted.model_used),
    )

    assert counted.total_tokens == estimate + template_tokens + _shipped_kimi_k3_framing()


@pytest.mark.asyncio
async def test_slow_cost_map_lookup_does_not_stall_other_requests_on_the_worker(monkeypatch: pytest.MonkeyPatch):
    real_get_model_info: Final = litellm.get_model_info
    lookup_started: Final = threading.Event()
    other_request_ran: Final = threading.Event()
    released_by_the_other_request: Final[list[bool]] = []

    def slow_get_model_info(model: str, *args: object, **kwargs: object):
        if model == "slow-lookup-model":
            lookup_started.set()
            released_by_the_other_request.append(other_request_ran.wait(5))
        return real_get_model_info(model, *args, **kwargs)

    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", None)
    monkeypatch.setattr(litellm, "get_model_info", slow_get_model_info)
    counting: Final = asyncio.create_task(
        token_counter(
            request=TokenCountRequest(model="slow-lookup-model", messages=[{"role": "user", "content": "hi"}])
        )
    )
    await asyncio.to_thread(lookup_started.wait, 5)
    other_request_ran.set()
    await counting

    assert set(released_by_the_other_request) == {True}


@pytest.mark.asyncio
async def test_uncountable_model_keeps_the_provider_error_when_local_counting_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
):
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "kimi",
                    "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"},
                    "model_info": {"token_count_framing": 78},
                }
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )
    monkeypatch.setattr(litellm, "disable_token_counter", True)

    with pytest.raises(ProxyException) as raised:
        await token_counter(
            request=TokenCountRequest(model="kimi", messages=[{"role": "user", "content": "hi"}]), call_endpoint=True
        )

    assert raised.value.code == "400"
    assert "scripted 400 for kimi" in raised.value.message


@pytest.mark.parametrize(
    ("model_info", "counted_with"),
    [
        ({}, ("us.anthropic.claude-opus-5-5", "us-east-1", 447)),
        (
            {"token_count_model": {"model": "us.anthropic.claude-opus-5-5", "region": "ap-southeast-4"}},
            ("us.anthropic.claude-opus-5-5", "ap-southeast-4", 447),
        ),
        ({"token_count_model": {}}, ("us.anthropic.claude-sonnet-5-5", "us-west-2", 300)),
    ],
)
@pytest.mark.usefixtures("bedrock_sonnet_5_5_mapped_as_on_main")
@pytest.mark.asyncio
async def test_configured_token_count_model_overrides_the_shipped_one_and_an_empty_one_counts_the_model_itself(
    monkeypatch: pytest.MonkeyPatch, model_info: dict[str, object], counted_with: tuple[str, str, int]
):
    counter: Final = _ScriptedCounter(
        {
            "us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", total_tokens=300),
            "us.anthropic.claude-opus-5-5": _provider_reply("opus", total_tokens=447),
        }
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "sonnet",
                    "litellm_params": {
                        "model": "bedrock/us.anthropic.claude-sonnet-5-5",
                        "aws_region_name": "us-west-2",
                    },
                    "model_info": model_info,
                }
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )

    counted: Final = await token_counter(
        request=TokenCountRequest(model="sonnet", messages=[{"role": "user", "content": "hi"}]), call_endpoint=True
    )

    assert (counter.calls[0][0], counter.regions[0], counted.total_tokens) == counted_with
    assert len(counter.calls) == 1


@pytest.mark.parametrize(
    ("aws_region_name", "counted_in"),
    [("eu-central-1", "eu-central-1"), ("us-west-2", "us-east-1")],
)
@pytest.mark.usefixtures("bedrock_sonnet_5_5_mapped_as_on_main")
@pytest.mark.asyncio
async def test_shipped_token_count_model_keeps_the_prompt_in_the_deployment_geography(
    monkeypatch: pytest.MonkeyPatch, aws_region_name: str, counted_in: str
):
    counter: Final = _ScriptedCounter({"anthropic.claude-opus-5-5": _provider_reply("opus", total_tokens=447)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "sonnet",
                    "litellm_params": {
                        "model": "bedrock/anthropic.claude-sonnet-5-5",
                        "aws_region_name": aws_region_name,
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )

    await token_counter(
        request=TokenCountRequest(model="sonnet", messages=[{"role": "user", "content": "hi"}]), call_endpoint=True
    )

    assert (counter.calls[0][0], counter.regions[0]) == ("anthropic.claude-opus-5-5", counted_in)


class _SlowVault:
    def sync_read_secret(self, secret_name: str) -> None:
        time.sleep(0.5)


async def _longest_stall(done: asyncio.Event) -> float:
    if done.is_set():
        return 0.0
    started: Final = time.monotonic()
    await asyncio.sleep(0.01)
    return max(time.monotonic() - started, await _longest_stall(done))


@pytest.mark.usefixtures("bedrock_sonnet_5_5_mapped_as_on_main")
@pytest.mark.asyncio
async def test_region_lookup_for_a_shipped_count_model_leaves_the_event_loop_free(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy import proxy_server

    counter: Final = _ScriptedCounter({"anthropic.claude-opus-5-5": _provider_reply("opus", total_tokens=447)})

    def bedrock_counter(deployment: object, model: str) -> tuple[_ScriptedCounter, str, str]:
        return counter, model, "bedrock"

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[{"model_name": "sonnet", "litellm_params": {"model": "bedrock/anthropic.claude-sonnet-5-5"}}]
        ),
    )
    monkeypatch.setattr(proxy_server, "_get_provider_token_counter", bedrock_counter)
    monkeypatch.setattr(litellm, "secret_manager_client", _SlowVault())
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.HASHICORP_VAULT)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
    done: Final = asyncio.Event()

    async def count() -> TokenCountResponse:
        try:
            return await token_counter(
                request=TokenCountRequest(model="sonnet", messages=[{"role": "user", "content": "hi"}]),
                call_endpoint=True,
            )
        finally:
            done.set()

    started: Final = time.monotonic()
    stall, response = await asyncio.gather(_longest_stall(done), count())

    assert time.monotonic() - started >= 1.0
    assert stall < 0.4
    assert response.total_tokens == 447


@pytest.mark.asyncio
async def test_framing_still_applies_while_the_deployment_is_cooling_down(monkeypatch: pytest.MonkeyPatch):
    router: Final = Router(
        model_list=[
            {
                "model_name": "framed",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "sk-unused-framed"},
                "model_info": {"id": "framed-deployment", "token_count_framing": 100},
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    messages: Final = [{"role": "user", "content": "hello there"}]
    warm: Final = await token_counter(request=TokenCountRequest(model="framed", messages=messages))

    router.cooldown_cache.add_deployment_to_cooldown(
        model_id="framed-deployment",
        original_exception=Exception("rate limited"),
        exception_status=429,
        cooldown_time=60,
    )
    cooling: Final = await token_counter(request=TokenCountRequest(model="framed", messages=messages))

    assert warm.total_tokens == litellm.token_counter(model="gpt-5.4-mini", messages=messages) + 100
    assert cooling.total_tokens - 100 == litellm.token_counter(model="framed", messages=messages)
    assert cooling.count_source == "local_estimate"


class _GeminiPart(BaseModel):
    model_config = ConfigDict(frozen=True)
    text: str = ""


class _GeminiContent(BaseModel):
    model_config = ConfigDict(frozen=True)
    parts: tuple[_GeminiPart, ...] = ()


class _GeminiCountTokensBody(BaseModel):
    model_config = ConfigDict(frozen=True)
    contents: tuple[_GeminiContent, ...] = ()


def _word_count(content: _GeminiContent) -> int:
    return sum(len(part.text.split()) for part in content.parts)


def _gemini_word_counting_peer(request: httpx.Request) -> httpx.Response:
    body: Final = _GeminiCountTokensBody.model_validate_json(request.content)
    total: Final = sum(_word_count(content) for content in body.contents)
    return httpx.Response(200, json={"totalTokens": total}, request=request)


def _unavailable_peer(request: httpx.Request) -> httpx.Response:
    return httpx.Response(503, json={"error": {"message": "unavailable"}}, request=request)


def _gemini_router(drop_params: bool = False) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "gemini-counted",
                "litellm_params": {
                    "model": "gemini/gemini-3.8-flash",
                    "api_key": "test-key",
                    "api_base": "https://count-tokens.test",
                    "drop_params": drop_params,
                },
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text", ["hello there", "The quick brown fox jumps over the lazy dog. " * 50], ids=["short", "long"]
)
async def test_call_endpoint_counts_a_prompt_like_the_same_text_sent_as_a_user_message(
    text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _gemini_router())
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(_gemini_word_counting_peer))

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        from_prompt: Final = await token_counter(
            request=TokenCountRequest(model="gemini-counted", prompt=text), call_endpoint=True
        )
        from_message: Final = await token_counter(
            request=TokenCountRequest(model="gemini-counted", messages=[{"role": "user", "content": text}]),
            call_endpoint=True,
        )

    assert from_prompt.error is False
    assert from_prompt.total_tokens == from_message.total_tokens == len(text.split())


class _PartnerMessage(BaseModel):
    model_config = ConfigDict(frozen=True)
    content: str = ""


class _PartnerCountRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    messages: tuple[_PartnerMessage, ...] = ()


async def _vertex_partner_word_count(
    model: str, request_data: JsonValue, litellm_params: JsonValue
) -> dict[str, JsonValue]:
    body: Final = _PartnerCountRequest.model_validate(request_data)
    return {"input_tokens": sum(len(message.content.split()) for message in body.messages)}


@pytest.mark.asyncio
async def test_call_endpoint_counts_a_prompt_on_a_vertex_ai_deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "vertex-counted",
                "litellm_params": {
                    "model": "vertex_ai/claude-sonnet-5-5",
                    "vertex_project": "test-project",
                    "vertex_location": "us-east5",
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    text: Final = "The quick brown fox jumps over the lazy dog."

    with patch.object(
        VertexAIPartnerModelsTokenCounter, "handle_count_tokens_request", side_effect=_vertex_partner_word_count
    ):
        from_prompt: Final = await token_counter(
            request=TokenCountRequest(model="vertex-counted", prompt=text), call_endpoint=True
        )

    assert (from_prompt.error, from_prompt.total_tokens) == (False, 9)


_FOX: Final = "The quick brown fox jumps over the lazy dog."


_CONVERSATIONS: Final = (
    {"messages": [{"role": "user", "content": _FOX}]},
    {"contents": [{"role": "user", "parts": [{"text": _FOX}]}]},
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("conversation", "call_endpoint"),
    ((_CONVERSATIONS[0], True), (_CONVERSATIONS[1], True), (_CONVERSATIONS[0], False)),
    ids=("provider_messages", "provider_contents", "local_messages"),
)
@pytest.mark.parametrize(
    ("global_drop_params", "deployment_drop_params"),
    ((False, False), (False, True), (True, False), (True, True)),
    ids=("no_drop", "deployment_drop", "global_drop", "both_drop"),
)
async def test_conversation_takes_precedence_over_prompt_regardless_of_drop_params(
    conversation: dict[str, JsonValue],
    call_endpoint: bool,
    global_drop_params: bool,
    deployment_drop_params: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _gemini_router(drop_params=deployment_drop_params))
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(_gemini_word_counting_peer))

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        with_prompt: Final = await token_counter(
            request=TokenCountRequest(model="gemini-counted", prompt="hi", **conversation), call_endpoint=call_endpoint
        )
        conversation_only: Final = await token_counter(
            request=TokenCountRequest(model="gemini-counted", **conversation), call_endpoint=call_endpoint
        )

    assert with_prompt.error is False
    assert with_prompt.total_tokens == conversation_only.total_tokens > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_conversation", [{"messages": []}, {"contents": []}], ids=["messages", "contents"])
async def test_call_endpoint_prompt_next_to_an_empty_conversation_counts_the_prompt(
    empty_conversation: dict[str, JsonValue], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _gemini_router())
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(_gemini_word_counting_peer))

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        counted: Final = await token_counter(
            request=TokenCountRequest(model="gemini-counted", prompt=_FOX, **empty_conversation), call_endpoint=True
        )

    assert (counted.error, counted.total_tokens) == (False, 9)


@pytest.mark.asyncio
async def test_local_count_of_a_prompt_next_to_empty_messages_counts_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _gemini_router())

    with_empty: Final = await token_counter(request=TokenCountRequest(model="gemini-counted", prompt=_FOX, messages=[]))
    alone: Final = await token_counter(request=TokenCountRequest(model="gemini-counted", prompt=_FOX))

    assert with_empty.error is False
    assert with_empty.total_tokens == alone.total_tokens > 0


_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chat_fields",
    [{"system": "You answer in one short sentence. " * 20}, {"tools": [_WEATHER_TOOL]}],
    ids=["system", "tools"],
)
@pytest.mark.parametrize("empty_conversation", [{}, {"messages": []}], ids=["no_messages", "empty_messages"])
async def test_local_count_of_a_prompt_with_system_or_tools_counts_them_like_the_message_form(
    chat_fields: dict[str, JsonValue], empty_conversation: dict[str, JsonValue], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _gemini_router())

    from_prompt: Final = await token_counter(
        request=TokenCountRequest(model="gemini-counted", prompt=_FOX, **empty_conversation, **chat_fields)
    )
    from_message: Final = await token_counter(
        request=TokenCountRequest(model="gemini-counted", messages=[{"role": "user", "content": _FOX}], **chat_fields)
    )
    prompt_alone: Final = await token_counter(request=TokenCountRequest(model="gemini-counted", prompt=_FOX))

    assert from_prompt.error is False
    assert from_prompt.total_tokens == from_message.total_tokens > prompt_alone.total_tokens


@pytest.mark.asyncio
async def test_call_endpoint_prompt_keeps_the_local_count_on_a_counter_that_needs_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "anthropic-counted",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-5-5",
                    "api_key": "test-key",
                    "api_base": "https://count-tokens.test",
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(_unavailable_peer))
    request: Final = TokenCountRequest(model="anthropic-counted", prompt="The quick brown fox jumps over the lazy dog.")

    with patch.object(anthropic_count_tokens_handler, "get_async_httpx_client", return_value=client):
        with_endpoint: Final = await token_counter(request=request, call_endpoint=True)
    local: Final = await token_counter(request=request, call_endpoint=False)

    assert (with_endpoint.error, with_endpoint.total_tokens, with_endpoint.tokenizer_type) == (
        False,
        local.total_tokens,
        local.tokenizer_type,
    )
