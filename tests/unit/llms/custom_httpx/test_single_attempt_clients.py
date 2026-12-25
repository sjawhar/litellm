"""litellm's private cache of the clients and handlers a single-attempt request sends through"""

import asyncio
from collections.abc import Callable
from types import MappingProxyType
from typing import Final

import httpx
import openai
import pytest
import respx

import litellm
import litellm.llms._single_attempt_clients as single_attempt_clients_module
from litellm._internal_context import single_attempt
from litellm.caching.evicted_client_closer import EvictedClientCloser
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.llms._single_attempt_clients import single_attempt_async_handler, single_attempt_async_openai_client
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


@pytest.mark.asyncio
async def test_the_private_cache_closes_a_handler_once_it_has_evicted_it(
    monkeypatch: pytest.MonkeyPatch, litellm_http_upstream: respx.MockRouter, single_attempt_client_cache: LLMClientCache
) -> None:
    clock: Final = _FakeClock()
    monkeypatch.setattr(
        single_attempt_client_cache, "evicted_client_closer", EvictedClientCloser(grace_seconds=60.0, clock=clock)
    )
    handler: Final = single_attempt_async_handler("openai")
    single_attempt_client_cache.ttl_dict = {key: 0 for key in single_attempt_client_cache.ttl_dict}
    single_attempt_client_cache.expiration_heap = [(0, key) for _, key in single_attempt_client_cache.expiration_heap]

    single_attempt_client_cache.evict_cache()
    await asyncio.sleep(0.1)
    closed_within_the_grace_window: Final = handler._client.is_closed
    clock.advance(61.0)
    single_attempt_client_cache.get_cache("any-key")
    await asyncio.sleep(0.1)

    assert [closed_within_the_grace_window, handler._client.is_closed] == [False, True]
    assert single_attempt_async_handler("openai") is not handler
