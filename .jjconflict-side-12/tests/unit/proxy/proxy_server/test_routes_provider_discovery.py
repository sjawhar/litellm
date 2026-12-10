"""Behavior pins for provider model discovery behind the proxy's catalog, file and batch routes.

Pins:
    - GET /v1/models, GET /model/info and GET /model_group/info keep the proxy serving while a provider holds
      its model list
    - a refusing provider is asked once per discovery cache TTL
    - discoveries for different providers, API keys or API bases run concurrently instead of waiting on each other
    - file and batch requests that resolve team provider credentials by expanding a wildcard keep the proxy
      serving while that discovery is held
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from typing import Final

import httpx
import pytest
import respx
from fastapi import FastAPI

import litellm
from litellm.caching.caching import DualCache
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles
from litellm.proxy.utils import ProxyLogging
from litellm.types.router import LiteLLM_Params
from litellm.utils import _model_cache, get_valid_models

_ANTHROPIC_MODELS_URL: Final = "https://api.anthropic.com/v1/models"
_DISCOVERED_MODEL_ID: Final = "claude-discovered-model"
_DISCOVERY_START_TIMEOUT_SECONDS: Final = 10.0
_DISCOVERY_RELEASE_TIMEOUT_SECONDS: Final = 5.0
_SCENARIO_TIMEOUT_SECONDS: Final = 30.0
_HELD_API_KEY: Final = "held-key"
_HELD_API_BASE: Final = "https://held-discovery.test"
_PLACEHOLDER_MODEL: Final = "discovery-placeholder"


class DiscoveryCacheClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def discovering_proxy(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[DiscoveryCacheClock]:
    """A proxy whose wildcard deployment reads its models from the provider's endpoint."""
    provider: Final = getattr(request, "param", "anthropic")
    model_list: Final = [
        {
            "model_name": f"{provider}/*",
            "litellm_params": {"model": f"{provider}/*", "api_key": "sk-test"},
        }
    ]
    router: Final = litellm.Router(model_list=model_list)
    clock: Final = DiscoveryCacheClock()
    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(_model_cache, "_clock", clock)
    _model_cache.flush_cache()
    yield clock
    _model_cache.flush_cache()
    router.discard()


def _anthropic_models_page(model_id: str) -> dict[str, object]:
    return {
        "data": [{"id": model_id, "type": "model", "display_name": "Discovered", "created_at": "2024-01-01T00:00:00Z"}],
        "has_more": False,
        "first_id": model_id,
        "last_id": model_id,
    }


@pytest.mark.parametrize(
    ("path", "params", "role", "listed_field"),
    [
        ("/v1/models", {}, LitellmUserRoles.INTERNAL_USER, "id"),
        ("/v1/models", {"scope": "expand"}, LitellmUserRoles.PROXY_ADMIN, "id"),
        ("/model/info", {}, LitellmUserRoles.INTERNAL_USER, "model_name"),
        ("/model_group/info", {}, LitellmUserRoles.PROXY_ADMIN, "model_group"),
        ("/model_group/info", {}, LitellmUserRoles.INTERNAL_USER, "model_group"),
    ],
)
def test_catalog_listing_keeps_the_loop_and_its_default_executor_serving_while_discovery_is_held(
    app: FastAPI,
    auth_as: Callable[..., AbstractContextManager[object]],
    discovering_proxy: DiscoveryCacheClock,
    path: str,
    params: dict[str, str],
    role: LitellmUserRoles,
    listed_field: str,
) -> None:
    """While the provider holds its model list, the same loop answers another request and runs other work on
    its one-thread default executor. The scenario runs on its own loop so that executor never leaks into the
    session loop."""
    loop_served: Final = threading.Event()
    served_during_discovery: Final = threading.Event()

    async def scenario(upstream: respx.MockRouter) -> tuple[httpx.Response, httpx.Response, int]:
        loop: Final = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        discovery_started: Final = asyncio.Event()

        def held_models_page(request: httpx.Request) -> httpx.Response:
            loop.call_soon_threadsafe(discovery_started.set)
            if loop_served.wait(timeout=_DISCOVERY_RELEASE_TIMEOUT_SECONDS):
                served_during_discovery.set()
            return httpx.Response(200, json=_anthropic_models_page(_DISCOVERED_MODEL_ID), request=request)

        async def serve_other_work(client: httpx.AsyncClient) -> httpx.Response:
            await asyncio.wait_for(discovery_started.wait(), timeout=_DISCOVERY_START_TIMEOUT_SECONDS)
            await loop.run_in_executor(None, threading.current_thread)
            response: Final = await client.get("/health/liveliness")
            loop_served.set()
            return response

        models_route: Final = upstream.get(_ANTHROPIC_MODELS_URL).mock(side_effect=held_models_page)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
            listing, probe = await asyncio.wait_for(
                asyncio.gather(client.get(path, params=params), serve_other_work(client)),
                timeout=_SCENARIO_TIMEOUT_SECONDS,
            )
        return listing, probe, models_route.call_count

    with respx.mock(assert_all_called=True) as upstream, auth_as(role):
        listing, probe, discovery_calls = asyncio.run(scenario(upstream))

    assert probe.status_code == 200, probe.text
    assert served_during_discovery.is_set(), "the loop and its default executor stalled behind provider discovery"
    assert listing.status_code == 200, listing.text
    assert [row[listed_field] for row in listing.json()["data"]] == [f"anthropic/{_DISCOVERED_MODEL_ID}"]
    assert discovery_calls == 1


async def test_v1_models_asks_a_refusing_provider_once_per_discovery_cache_ttl(
    app: FastAPI,
    auth_as: Callable[..., AbstractContextManager[object]],
    discovering_proxy: DiscoveryCacheClock,
) -> None:
    with respx.mock(assert_all_called=True) as upstream, auth_as(LitellmUserRoles.INTERNAL_USER):
        models_route: Final = upstream.get(_ANTHROPIC_MODELS_URL).respond(401, json={"error": {"message": "invalid"}})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
            first: Final = await client.get("/v1/models")
            discovering_proxy.now = _model_cache.default_ttl - 1
            within_ttl: Final = await client.get("/v1/models")
            calls_within_ttl: Final = models_route.call_count
            discovering_proxy.now = _model_cache.default_ttl + 1
            after_ttl: Final = await client.get("/v1/models")

    assert [response.status_code for response in (first, within_ttl, after_ttl)] == [200, 200, 200]
    assert [response.json()["data"] for response in (first, within_ttl, after_ttl)] == [[], [], []]
    assert (calls_within_ttl, models_route.call_count) == (1, 2)


@pytest.mark.parametrize(
    ("second_provider", "second_api_key", "second_api_base"),
    [
        pytest.param("xai", _HELD_API_KEY, _HELD_API_BASE, id="provider"),
        pytest.param("anthropic", "independent-key", _HELD_API_BASE, id="api_key"),
        pytest.param("anthropic", _HELD_API_KEY, "https://independent-discovery.test", id="api_base"),
    ],
)
def test_provider_discovery_for_independent_cache_keys_runs_concurrently(
    discovering_proxy: DiscoveryCacheClock, second_provider: str, second_api_key: str, second_api_base: str
) -> None:
    first_started: Final = threading.Event()
    release_first: Final = threading.Event()
    independent_listing_finished: Final = threading.Event()
    first_params: Final = LiteLLM_Params(model=_PLACEHOLDER_MODEL, api_key=_HELD_API_KEY, api_base=_HELD_API_BASE)
    second_params: Final = LiteLLM_Params(model=_PLACEHOLDER_MODEL, api_key=second_api_key, api_base=second_api_base)

    def models_page(request: httpx.Request) -> httpx.Response:
        if not first_started.is_set():
            first_started.set()
            if release_first.wait(timeout=_DISCOVERY_RELEASE_TIMEOUT_SECONDS):
                independent_listing_finished.set()
        return httpx.Response(200, json=_anthropic_models_page(_DISCOVERED_MODEL_ID), request=request)

    with respx.mock(assert_all_called=True) as upstream, ThreadPoolExecutor(max_workers=2) as callers:
        models_route: Final = upstream.route(method="GET").mock(side_effect=models_page)
        first: Final = callers.submit(
            get_valid_models,
            check_provider_endpoint=True,
            custom_llm_provider="anthropic",
            litellm_params=first_params,
        )
        try:
            assert first_started.wait(timeout=_DISCOVERY_START_TIMEOUT_SECONDS)
            second: Final = callers.submit(
                get_valid_models,
                check_provider_endpoint=True,
                custom_llm_provider=second_provider,
                litellm_params=second_params,
            )
            second_models: Final = second.result(timeout=_DISCOVERY_START_TIMEOUT_SECONDS)
        finally:
            release_first.set()
        first_models: Final = first.result(timeout=_DISCOVERY_START_TIMEOUT_SECONDS)

    assert independent_listing_finished.is_set(), "an unrelated cache key waited behind the held discovery"
    assert first_models == [f"anthropic/{_DISCOVERED_MODEL_ID}"]
    assert second_models == [f"{second_provider}/{_DISCOVERED_MODEL_ID}"]
    assert models_route.call_count == 2


@pytest.mark.parametrize("discovering_proxy", ["openai"], indirect=True)
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1/files"),
        ("GET", "/v1/files"),
        ("GET", "/v1/files/file-discovery"),
        ("GET", "/v1/files/file-discovery/content"),
        ("DELETE", "/v1/files/file-discovery"),
        ("POST", "/v1/batches"),
        ("GET", "/v1/batches"),
        ("GET", "/v1/batches/batch-discovery"),
        ("POST", "/v1/batches/batch-discovery/cancel"),
    ],
)
def test_file_and_batch_requests_keep_serving_while_team_credential_discovery_is_held(
    app: FastAPI,
    auth_as: Callable[..., AbstractContextManager[object]],
    discovering_proxy: DiscoveryCacheClock,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
) -> None:
    from litellm.proxy.openai_files_endpoints import files_endpoints

    monkeypatch.setattr(files_endpoints, "files_config", [{"custom_llm_provider": "openai"}])
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging._add_proxy_hooks(proxy_server.llm_router)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    loop_served: Final = threading.Event()
    served_during_discovery: Final = threading.Event()
    file_response: Final = {
        "id": "file-discovery",
        "object": "file",
        "bytes": 2,
        "created_at": 0,
        "filename": "batch.jsonl",
        "purpose": "batch",
        "status": "uploaded",
    }
    batch_response: Final = {
        "id": "batch-discovery",
        "object": "batch",
        "completion_window": "24h",
        "created_at": 0,
        "endpoint": "/v1/chat/completions",
        "input_file_id": "file-discovery",
        "status": "validating",
    }

    async def scenario(upstream: respx.MockRouter) -> tuple[httpx.Response, int, int]:
        loop: Final = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        discovery_started: Final = asyncio.Event()

        def models_page(request: httpx.Request) -> httpx.Response:
            loop.call_soon_threadsafe(discovery_started.set)
            if loop_served.wait(timeout=_DISCOVERY_RELEASE_TIMEOUT_SECONDS):
                served_during_discovery.set()
            return httpx.Response(200, json={"data": [{"id": _DISCOVERED_MODEL_ID}]}, request=request)

        async def serve_other_work(client: httpx.AsyncClient) -> httpx.Response:
            await asyncio.wait_for(discovery_started.wait(), timeout=_DISCOVERY_START_TIMEOUT_SECONDS)
            await loop.run_in_executor(None, threading.current_thread)
            response: Final = await client.get("/health/liveliness")
            loop_served.set()
            return response

        models_route: Final = upstream.get("https://api.openai.com/v1/models").mock(side_effect=models_page)
        provider_route: Final = upstream.route(method=method, url=f"https://api.openai.com{path}")
        if path.endswith("/content"):
            provider_route.respond(200, content=b"provider-file-content", headers={"content-type": "text/plain"})
        elif method == "DELETE":
            provider_route.respond(200, json={"id": "file-discovery", "object": "file", "deleted": True})
        elif path in ("/v1/files", "/v1/batches") and method == "GET":
            provider_route.respond(
                200,
                json={
                    "object": "list",
                    "data": [file_response if path == "/v1/files" else batch_response],
                    "has_more": False,
                    "first_id": None,
                    "last_id": None,
                },
            )
        else:
            provider_route.respond(200, json=batch_response if "/batches" in path else file_response)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
            if method == "POST" and path == "/v1/files":
                operation = client.post(
                    path,
                    data={"purpose": "assistants"},
                    files={"file": ("input.txt", b"hi", "text/plain")},
                    headers={"custom-llm-provider": "openai"},
                )
            elif method == "POST" and path == "/v1/batches":
                operation = client.post(
                    path,
                    json={
                        "input_file_id": "file-discovery",
                        "endpoint": "/v1/chat/completions",
                        "completion_window": "24h",
                    },
                    headers={"custom-llm-provider": "openai"},
                )
            else:
                operation = client.request(method, path, headers={"custom-llm-provider": "openai"})
            response, probe = await asyncio.wait_for(
                asyncio.gather(operation, serve_other_work(client)), timeout=_SCENARIO_TIMEOUT_SECONDS
            )
        assert response.status_code == 200, response.text
        assert provider_route.calls.last.request.headers["authorization"] == "Bearer sk-test"
        return probe, models_route.call_count, provider_route.call_count

    with respx.mock(assert_all_called=True) as upstream, auth_as(LitellmUserRoles.PROXY_ADMIN):
        probe, discovery_calls, provider_calls = asyncio.run(scenario(upstream))

    assert probe.status_code == 200, probe.text
    assert served_during_discovery.is_set(), "credential discovery blocked serving work"
    assert (discovery_calls, provider_calls) == (1, 1)
