"""litellm's private cache of the clients and handlers a single-attempt request sends through"""

import ast
import asyncio
import gc
import importlib
import inspect
import pathlib
import sys
import weakref
from collections.abc import Callable
from types import MappingProxyType, ModuleType
from typing import Final

import httpx
import openai
import pytest
import respx

import litellm
import litellm.llms._single_attempt_clients as single_attempt_clients_module
from litellm._internal_context import single_attempt
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.llms._single_attempt_clients import (
    single_attempt_async_handler,
    single_attempt_async_openai_client,
    single_attempt_client,
    single_attempt_openai_client,
    single_attempt_sync_handler,
)
from litellm.llms.azure.common_utils import AzureGatewayClient, BaseAzureLLM
from litellm.llms.openai.common_utils import SingleAttemptAsyncOpenAI

_CHAT_COMPLETION: Final = MappingProxyType(
    {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    }
)


def _replying(sends: list[httpx.Request]) -> Callable[[httpx.Request], httpx.Response]:
    def respond(request: httpx.Request) -> httpx.Response:
        sends.append(request)
        return httpx.Response(200, json=dict(_CHAT_COMPLETION))

    return respond


@pytest.mark.asyncio
async def test_opted_in_requests_with_one_configuration_build_one_private_client(
    monkeypatch: pytest.MonkeyPatch, litellm_http_upstream: respx.MockRouter, single_attempt_client_cache: LLMClientCache
) -> None:
    constructed: Final[list[object]] = []  # mutable-ok: every private SDK client the cache builds

    class _CountedAsyncOpenAI(SingleAttemptAsyncOpenAI):
        def __init__(self, **kwargs: object) -> None:
            constructed.append(self)
            super().__init__(**kwargs)

    monkeypatch.setattr(single_attempt_clients_module, "SingleAttemptAsyncOpenAI", _CountedAsyncOpenAI)
    sends: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    litellm_http_upstream.route().mock(side_effect=_replying(sends))
    with single_attempt(True):
        replies: Final = [
            await litellm.acompletion(
                model="openai/gpt-4o",
                api_key="k",
                api_base="https://reuse.example/v1",
                messages=[{"role": "user", "content": "hi"}],
            )
            for _ in range(2)
        ]

    shared_sdk_clients: Final = [
        client
        for client in litellm.in_memory_llm_clients_cache.cache_dict.values()
        if isinstance(client, (openai.OpenAI, openai.AsyncOpenAI))
    ]
    assert [reply.choices[0].message.content for reply in replies] == ["ok", "ok"]
    assert [len(sends), len(constructed), len(shared_sdk_clients)] == [2, 1, 0]
    assert list(single_attempt_client_cache.cache_dict.values()) == constructed


_OPENAI_CONFIG: Final = MappingProxyType(
    {"api_key": "k", "base_url": "https://config.example/v1", "timeout": 30.0, "organization": None}
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        MappingProxyType({"api_key": "other"}),
        MappingProxyType({"base_url": "https://other.example/v1"}),
        MappingProxyType({"timeout": 5.0}),
        MappingProxyType({"organization": "org"}),
    ],
    ids=["api_key", "base_url", "timeout", "organization"],
)
async def test_each_sdk_configuration_gets_its_own_private_client(
    litellm_http_upstream: respx.MockRouter,
    single_attempt_client_cache: LLMClientCache,
    change: MappingProxyType[str, object],
) -> None:
    first: Final = single_attempt_async_openai_client(**_OPENAI_CONFIG)
    again: Final = single_attempt_async_openai_client(**_OPENAI_CONFIG)
    changed: Final = single_attempt_async_openai_client(**{**_OPENAI_CONFIG, **change})

    assert [again is first, changed is first, len(single_attempt_client_cache.cache_dict)] == [True, False, 2]
    assert [first.max_retries, changed.max_retries] == [0, 0]


@pytest.mark.asyncio
async def test_a_different_default_header_gets_its_own_private_handler(
    monkeypatch: pytest.MonkeyPatch, litellm_http_upstream: respx.MockRouter, single_attempt_client_cache: LLMClientCache
) -> None:
    first: Final = single_attempt_async_handler("openai")
    again: Final = single_attempt_async_handler("openai")
    monkeypatch.setenv("LITELLM_USER_AGENT", "caller-agent/1.0")
    changed: Final = single_attempt_async_handler("openai")
    sends: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    litellm_http_upstream.route().mock(side_effect=_replying(sends))

    await changed.post("https://header.example/v1/chat/completions", json={})

    assert [again is first, changed is first, len(single_attempt_client_cache.cache_dict)] == [True, False, 2]
    assert [request.headers["user-agent"] for request in sends] == ["caller-agent/1.0"]


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _expire_every_entry(cache: LLMClientCache) -> None:
    cache.ttl_dict = {key: 0 for key in cache.ttl_dict}
    cache.expiration_heap = [(0, key) for _, key in cache.expiration_heap]


@pytest.mark.asyncio
async def test_the_private_cache_closes_a_handler_once_it_has_evicted_it(
    monkeypatch: pytest.MonkeyPatch, litellm_http_upstream: respx.MockRouter, single_attempt_client_cache: LLMClientCache
) -> None:
    clock: Final = _FakeClock()
    monkeypatch.setattr(
        single_attempt_client_cache,
        "evicted_client_closer",
        single_attempt_clients_module._evicted_client_closer(grace_seconds=60.0, clock=clock),
    )
    handler: Final = single_attempt_async_handler("openai")
    _expire_every_entry(single_attempt_client_cache)

    single_attempt_client_cache.evict_cache()
    await asyncio.sleep(0.1)
    closed_within_the_grace_window: Final = handler._client.is_closed
    clock.advance(61.0)
    single_attempt_client_cache.get_cache("any-key")
    await asyncio.sleep(0.1)

    assert [closed_within_the_grace_window, handler._client.is_closed] == [False, True]
    assert single_attempt_async_handler("openai") is not handler


class _HoldingProxy:
    """A local HTTP proxy that answers each request with a stream it holds open until released"""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.request_lines: list[bytes] = []  # mutable-ok: the proxy records each request line it receives

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head: Final = await reader.readuntil(b"\r\n\r\n")
        self.request_lines.append(head.split(b"\r\n", 1)[0])
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n"
            b"6\r\nfirst\n\r\n"
        )
        await writer.drain()
        await self.release.wait()
        writer.write(b"5\r\nlast\n\r\n0\r\n\r\n")
        await writer.drain()
        writer.close()


@pytest.mark.asyncio
async def test_the_private_cache_keeps_a_proxied_stream_open_past_eviction_and_closes_an_idle_handler(
    monkeypatch: pytest.MonkeyPatch, single_attempt_client_cache: LLMClientCache
) -> None:
    proxy: Final = _HoldingProxy()
    server: Final = await asyncio.start_server(proxy.serve, "127.0.0.1", 0)
    proxy_url: Final = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", proxy_url)
    monkeypatch.setenv("http_proxy", proxy_url)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)  # httpx mounts the proxy as its own transport
    clock: Final = _FakeClock()
    monkeypatch.setattr(
        single_attempt_client_cache,
        "evicted_client_closer",
        single_attempt_clients_module._evicted_client_closer(grace_seconds=60.0, clock=clock),
    )
    streaming: Final = single_attempt_async_handler("openai")
    idle: Final = single_attempt_async_handler("anthropic")

    response: Final = await streaming.post("http://upstream.invalid/v1/chat/completions", json={}, stream=True)
    _expire_every_entry(single_attempt_client_cache)
    single_attempt_client_cache.evict_cache()
    clock.advance(61.0)
    single_attempt_client_cache.get_cache("any-key")
    await asyncio.sleep(0.1)
    closed_past_eviction_and_grace: Final = [streaming._client.is_closed, idle._client.is_closed]
    proxy.release.set()
    body: Final = await response.aread()
    clock.advance(61.0)
    single_attempt_client_cache.get_cache("any-key")
    await asyncio.sleep(0.1)
    server.close()

    assert proxy.request_lines == [b"POST http://upstream.invalid/v1/chat/completions HTTP/1.1"]
    assert [closed_past_eviction_and_grace, body] == [[False, True], b"first\nlast\n"]
    assert streaming._client.is_closed is True


class _SameRepr:
    """An object whose repr is every other one's"""

    def __repr__(self) -> str:
        return "<same repr>"


class _TokenProvider(_SameRepr):
    def __init__(self, token: str) -> None:
        self._token = token

    def __call__(self) -> str:
        return self._token


@pytest.mark.asyncio
async def test_azure_ad_token_providers_that_share_a_repr_get_their_own_private_clients(
    litellm_http_upstream: respx.MockRouter, single_attempt_client_cache: LLMClientCache
) -> None:
    sends: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    litellm_http_upstream.route().mock(side_effect=_replying(sends))
    providers: Final = (_TokenProvider("token-a"), _TokenProvider("token-b"))
    azure: Final = BaseAzureLLM()
    with single_attempt(True):
        clients: Final = tuple(
            azure._request_azure_client(
                api_key=None,
                api_base="https://shared-repr.openai.azure.com",
                api_version="2024-10-21",
                litellm_params={"azure_ad_token_provider": provider},
                _is_async=True,
            )
            for provider in providers
        )
        for client in clients:
            await client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])

    assert repr(providers[0]) == repr(providers[1])
    assert [clients[0] is clients[1], len(single_attempt_client_cache.cache_dict)] == [False, 2]
    assert [request.headers["authorization"] for request in sends] == ["Bearer token-a", "Bearer token-b"]


class _Built:
    pass


def test_the_private_cache_keys_an_object_by_identity_and_holds_it_while_the_entry_lives(
    single_attempt_client_cache: LLMClientCache,
) -> None:
    keyed = _SameRepr()
    keyed_ref: Final = weakref.ref(keyed)
    first = single_attempt_client(_Built, {"setting": keyed}, _Built)
    reused: Final = single_attempt_client(_Built, {"setting": keyed}, _Built) is first
    distinct: Final = single_attempt_client(_Built, {"setting": _SameRepr()}, _Built) is not first
    del keyed, first
    gc.collect()
    held_while_cached: Final = keyed_ref() is not None
    single_attempt_client_cache.flush_cache()
    gc.collect()

    assert [reused, distinct, held_while_cached, keyed_ref() is None] == [True, True, True, True]


_TIMEOUT: Final = MappingProxyType({"connect": 3.0, "read": 10.0, "write": 10.0, "pool": 10.0})


def _timeout() -> httpx.Timeout:
    return httpx.Timeout(**_TIMEOUT)


async def _sent(reply: object) -> None:
    if inspect.isawaitable(reply):
        await reply


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
async def test_a_caller_changing_its_timeout_after_a_request_changes_no_private_handler(
    litellm_http_upstream: respx.MockRouter, single_attempt_client_cache: LLMClientCache, is_async: bool
) -> None:
    sends: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    litellm_http_upstream.route().mock(side_effect=_replying(sends))

    async def request_with(timeout: httpx.Timeout) -> object:
        handler: Final = (
            single_attempt_async_handler("openai", timeout=timeout)
            if is_async
            else single_attempt_sync_handler(timeout=timeout)
        )
        await _sent(handler.post("https://timeout.example/v1/chat/completions", json={}))
        return handler

    original: Final = _timeout()
    with single_attempt(True):
        first: Final = await request_with(original)
        original.read = 99.0
        again: Final = await request_with(_timeout())

    assert [again is first, len(single_attempt_client_cache.cache_dict)] == [True, 1]
    assert [first.timeout == _timeout(), first.timeout is original] == [True, False]
    assert [request.extensions["timeout"] for request in sends] == [dict(_TIMEOUT), dict(_TIMEOUT)]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
async def test_a_caller_changing_its_timeout_after_a_request_changes_no_private_openai_client(
    litellm_http_upstream: respx.MockRouter, single_attempt_client_cache: LLMClientCache, is_async: bool
) -> None:
    sends: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    litellm_http_upstream.route().mock(side_effect=_replying(sends))

    async def request_with(timeout: httpx.Timeout) -> object:
        build: Final = single_attempt_async_openai_client if is_async else single_attempt_openai_client
        client: Final = build(api_key="k", base_url="https://timeout.example/v1", timeout=timeout, organization=None)
        await _sent(client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}]))
        return client

    original: Final = _timeout()
    with single_attempt(True):
        first: Final = await request_with(original)
        original.read = 99.0
        again: Final = await request_with(_timeout())

    assert [again is first, len(single_attempt_client_cache.cache_dict)] == [True, 1]
    assert [first.timeout == _timeout(), first.timeout is original] == [True, False]
    assert [request.extensions["timeout"] for request in sends] == [dict(_TIMEOUT), dict(_TIMEOUT)]


@pytest.mark.asyncio
async def test_a_caller_changing_its_timeout_after_a_request_changes_no_private_azure_client(
    litellm_http_upstream: respx.MockRouter, single_attempt_client_cache: LLMClientCache
) -> None:
    sends: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    litellm_http_upstream.route().mock(side_effect=_replying(sends))
    azure: Final = BaseAzureLLM()

    async def request_with(timeout: httpx.Timeout) -> object:
        client: Final = azure._request_azure_client(
            api_key="k",
            api_base="https://timeout.openai.azure.com",
            api_version="2024-10-21",
            litellm_params={"timeout": timeout},
            _is_async=True,
        )
        await client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
        return client

    original: Final = _timeout()
    with single_attempt(True):
        first: Final = await request_with(original)
        original.read = 99.0
        again: Final = await request_with(_timeout())

    assert [again is first, len(single_attempt_client_cache.cache_dict)] == [True, 1]
    assert [first.timeout == _timeout(), first.timeout is original] == [True, False]
    assert [request.extensions["timeout"] for request in sends] == [dict(_TIMEOUT), dict(_TIMEOUT)]


@pytest.mark.asyncio
async def test_a_caller_changing_its_timeout_after_a_request_changes_no_private_cloudflare_gateway_client(
    litellm_http_upstream: respx.MockRouter, single_attempt_client_cache: LLMClientCache
) -> None:
    sends: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    litellm_http_upstream.route().mock(side_effect=_replying(sends))
    azure: Final = BaseAzureLLM()

    async def request_with(timeout: httpx.Timeout) -> object:
        gateway: Final = AzureGatewayClient(
            params={
                "api_version": "2024-10-21",
                "base_url": "https://gateway.example/azure-openai/resource/gpt-4o",
                "timeout": timeout,
                "api_key": "k",
            },
            is_async=True,
        )
        client: Final = azure._request_azure_client(api_key=None, api_base=None, client=gateway, _is_async=True)
        await client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
        return client

    original: Final = _timeout()
    with single_attempt(True):
        first: Final = await request_with(original)
        original.read = 99.0
        again: Final = await request_with(_timeout())

    assert [again is first, len(single_attempt_client_cache.cache_dict)] == [True, 1]
    assert [first.timeout == _timeout(), first.timeout is original] == [True, False]
    assert [request.extensions["timeout"] for request in sends] == [dict(_TIMEOUT), dict(_TIMEOUT)]


_PRIVATE_MODULE: Final = single_attempt_clients_module.__name__
_PACKAGE_ROOT: Final = pathlib.Path(litellm.__file__).parent.parent


def _module_name(path: pathlib.Path) -> str:
    parts: Final = path.relative_to(_PACKAGE_ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _private_cache_users() -> tuple[pathlib.Path, ...]:
    """Every litellm source file but the private module's own that names the private module"""
    return tuple(
        path
        for path in sorted((_PACKAGE_ROOT / "litellm").rglob("*.py"))
        if _module_name(path) != _PRIVATE_MODULE and b"_single_attempt_clients" in path.read_bytes()
    )


def _imported_module(path: pathlib.Path, node: ast.ImportFrom) -> str:
    """The absolute name of the module a from-import in ``path`` imports from"""
    package: Final = _module_name(path).split(".") if path.name == "__init__.py" else _module_name(path).split(".")[:-1]
    base: Final = package[: len(package) - node.level + 1] if node.level else []
    return ".".join([*base, *([node.module] if node.module else [])])


def _names_bound_to_the_private_module(path: pathlib.Path) -> tuple[str, ...]:
    """The names the imports in ``path`` bind to the private module or to anything from it"""
    bound: list[str] = []  # mutable-ok: collected across the module's import statements
    for node in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(node, ast.Import):
            bound.extend(
                alias.asname
                for alias in node.names
                if alias.asname is not None and f"{alias.name}.".startswith(f"{_PRIVATE_MODULE}.")
            )
        elif isinstance(node, ast.ImportFrom):
            module = _imported_module(path, node)
            bound.extend(
                alias.asname or alias.name
                for alias in node.names
                if module == _PRIVATE_MODULE or f"{module}.{alias.name}" == _PRIVATE_MODULE
            )
    return tuple(bound)


def test_no_litellm_module_binds_the_private_cache_or_anything_from_it_to_a_public_name() -> None:
    bound: Final = {_module_name(path): _names_bound_to_the_private_module(path) for path in _private_cache_users()}
    public: Final = {module: [name for name in names if not name.startswith("_")] for module, names in bound.items()}

    assert {module for module, names in bound.items() if names} >= {
        "litellm.llms.anthropic.chat.handler",
        "litellm.llms.azure.common_utils",
        "litellm.llms.azure_ai.anthropic.handler",
        "litellm.llms.custom_httpx.llm_http_handler",
        "litellm.llms.openai.completion.handler",
        "litellm.llms.openai.openai",
    }
    assert {module: names for module, names in public.items() if names} == {}


def test_no_public_name_in_a_litellm_module_holds_the_private_cache_or_anything_from_it() -> None:
    for path in _private_cache_users():
        importlib.import_module(_module_name(path))
    held: Final = {
        id(single_attempt_clients_module),
        id(single_attempt_clients_module._clients()),
        *(
            id(value)
            for value in vars(single_attempt_clients_module).values()
            if getattr(value, "__module__", None) == _PRIVATE_MODULE
        ),
    }
    exposed: list[str] = []  # mutable-ok: collected across every loaded litellm module
    for module_name, module in tuple(sys.modules.items()):
        if module_name.startswith("litellm") and module_name != _PRIVATE_MODULE and isinstance(module, ModuleType):
            exposed.extend(
                f"{module_name}.{name}"
                for name, value in tuple(vars(module).items())
                if not name.startswith("_") and id(value) in held
            )

    assert exposed == []
