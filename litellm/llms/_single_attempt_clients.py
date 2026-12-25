"""The SDK clients and HTTP handlers a single-attempt request sends through.

Under the opt-in, litellm sends a provider request only through a client or handler it builds here, over its own HTTP
client, with no SDK retries and with the one-send rules on every send. Each one is built once for its configuration and
kept in this module's own cache. No public litellm name or function returns one or takes one, so caller code never holds
one: it can't change how one sends, and it can't hand one back in. A module that uses this one binds it, and anything
from it, only to an underscore name. A value a cache key carries by value is a copy made here that no caller holds, and
the client is built from that same copy, so a caller changing what it passed can't change a cached client while its key
still describes the old value. The cache closes a client once it has evicted it and no transport the client sends
through is servicing a request.
"""

import asyncio
import functools
import hashlib
import os
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType, NoneType
from typing import TYPE_CHECKING, Final, TypeVar, overload

import httpx

import litellm
from litellm.constants import _DEFAULT_TTL_FOR_HTTPX_CLIENTS, EVICTED_LLM_CLIENT_CLOSE_GRACE_SECONDS
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    SingleAttemptAsyncClient,
    SingleAttemptClient,
    get_default_headers,
    get_ssl_configuration,
    http2_enabled,
    refuse_caller_sessions_under_single_attempt,
)
from litellm.llms.openai.common_utils import BaseOpenAILLM, SingleAttemptAsyncOpenAI, SingleAttemptOpenAI
from litellm.llms.openai.workload_identity import OpenAIWorkloadIdentityConfig
from litellm.types.llms.custom_http import VerifyTypes

if TYPE_CHECKING:
    from aiohttp import ClientSession

    from litellm.caching.evicted_client_closer import EvictedClientCloser
    from litellm.caching.llm_caching_handler import LLMClientCache

_ClientT = TypeVar("_ClientT")

# Configuration a cache key carries only as a hash
_SECRET_FIELDS: Final = frozenset({"api_key", "azure_ad_token", "client_secret", "azure_password"})

# The types whose repr is all of what a value of them is, so a cache key carries such a value by its repr. The workload
# identity configuration is a frozen dataclass of strings, whose generated repr shows each one. httpx.Timeout is the one
# a caller can change, so a key carries only a copy made by timeout_snapshot or settings_snapshot
_VALUE_TYPES: Final = frozenset({NoneType, bool, int, float, str, bytes, httpx.Timeout, OpenAIWorkloadIdentityConfig})

_build_lock: Final = threading.Lock()

# The objects each cached client's key names by identity, held for as long as the client lives. The cache entry holds
# the client, so while the entry lives no other object can take one of their ids and be handed the client
_keyed_objects: Final[weakref.WeakKeyDictionary[object, tuple[object, ...]]] = weakref.WeakKeyDictionary()


class _SingleAttemptAsyncHTTPHandler(AsyncHTTPHandler):
    _httpx_client_class = SingleAttemptAsyncClient


class _SingleAttemptHTTPHandler(HTTPHandler):
    _httpx_client_class = SingleAttemptClient


def _evicted_client_closer(
    grace_seconds: float = EVICTED_LLM_CLIENT_CLOSE_GRACE_SECONDS, clock: Callable[[], float] = time.monotonic
) -> "EvictedClientCloser":
    """The closer for this module's cache. It keeps an evicted client open while any transport the client sends through
    is servicing a request: its default one, or one httpx mounted for a proxy, which the shared closer doesn't read"""
    from litellm.caching.evicted_client_closer import EvictedClientCloser, has_connection_in_flight_on_any_transport

    return EvictedClientCloser(
        grace_seconds=grace_seconds, clock=clock, in_flight=has_connection_in_flight_on_any_transport
    )


@functools.cache
def _clients() -> "LLMClientCache":
    """This module's own cache, apart from litellm.in_memory_llm_clients_cache, with the same time limit and size bound,
    and its own closer for the clients it evicts"""
    from litellm.caching.llm_caching_handler import LLMClientCache

    return LLMClientCache(evicted_client_closer=_evicted_client_closer())


def _http_settings() -> Mapping[str, object]:
    """What else decides how litellm's own HTTP clients send: their transport, TLS and default headers"""
    return {
        "aiohttp_disabled": litellm.disable_aiohttp_transport,
        "force_ipv4": litellm.force_ipv4,
        "http2": http2_enabled(),
        "network_mock": getattr(litellm, "network_mock", False),
        "ssl": get_ssl_configuration(),
        "cert": os.getenv("SSL_CERTIFICATE", litellm.ssl_certificate),
        "default_headers": tuple(sorted(get_default_headers().items())),
    }


def _timeout_copy(timeout: httpx.Timeout) -> httpx.Timeout:
    return httpx.Timeout(connect=timeout.connect, read=timeout.read, write=timeout.write, pool=timeout.pool)


@overload
def timeout_snapshot(timeout: float | httpx.Timeout) -> float | httpx.Timeout: ...
@overload
def timeout_snapshot(timeout: float | httpx.Timeout | None) -> float | httpx.Timeout | None: ...
def timeout_snapshot(timeout: float | httpx.Timeout | None) -> float | httpx.Timeout | None:
    """``timeout`` as a value no caller holds, for both a cache key and the client built for it: an httpx.Timeout is
    rebuilt from its four values, since a caller can change the one it passed once the key describes it"""
    return _timeout_copy(timeout) if isinstance(timeout, httpx.Timeout) else timeout


def _value_snapshot(value: object) -> object:
    if isinstance(value, httpx.Timeout):
        return _timeout_copy(value)
    if type(value) in (tuple, list) and isinstance(value, (tuple, list)):
        items: Final[Sequence[object]] = value
        return tuple(_value_snapshot(item) for item in items)
    return value


def settings_snapshot(settings: Mapping[str, object]) -> Mapping[str, object]:
    """``settings`` with each value as one no caller holds, for both a cache key and the client built for it: an
    httpx.Timeout rebuilt from its four values, a list or tuple as a tuple of such values, and any other value as it is,
    which is either immutable or keyed by identity"""
    return MappingProxyType({name: _value_snapshot(value) for name, value in settings.items()})


def _by_value(value: object) -> bool:
    """Whether a cache key carries ``value`` by its repr: a value of exactly one of _VALUE_TYPES, or a tuple of such
    values. A subclass can give values that differ one repr, so a subclass's value doesn't count, and a list, which its
    holder can change, is keyed by identity"""
    if type(value) is tuple and isinstance(value, tuple):
        items: Final[Sequence[object]] = value
        return all(_by_value(item) for item in items)
    return type(value) in _VALUE_TYPES


def _by_identity(name: str, value: object) -> bool:
    """Whether a cache key carries the ``name`` field's ``value`` by its identity: a secret that is neither a string nor
    None, and any other value it can't carry by its repr, such as an Azure AD token provider or another callable, an SSL
    context or an aiohttp session. Two such objects can share a repr and not what they send"""
    if name in _SECRET_FIELDS:
        return value is not None and type(value) is not str
    return not _by_value(value)


def _key_value(name: str, value: object) -> str:
    if _by_identity(name, value):
        return f"id:{id(value)}"
    if name in _SECRET_FIELDS and isinstance(value, str):
        return f"sha256:{hashlib.sha256(value.encode()).hexdigest()}"
    return f"value:{value!r}"


def _running_loop() -> tuple[asyncio.AbstractEventLoop, ...]:
    try:
        return (asyncio.get_running_loop(),)
    except RuntimeError:
        return ()


def _cache_key(client_class: type, config: Mapping[str, object]) -> tuple[str, tuple[object, ...]]:
    """The cache key for a ``client_class`` client built for ``config``, and the objects the key names by identity: the
    class, each field it carries by identity, and the running event loop, whose id LLMClientCache adds to every key"""
    fields: Final = {**config, **_http_settings()}
    names: Final = sorted(fields)
    key: Final = repr((id(client_class), tuple((name, _key_value(name, fields[name])) for name in names)))
    identified: Final = tuple(fields[name] for name in names if _by_identity(name, fields[name]))
    return key, (client_class, *identified, *_running_loop())


def single_attempt_client(
    client_class: type[_ClientT], config: Mapping[str, object], build: Callable[[], _ClientT]
) -> _ClientT:
    """The ``client_class`` client for ``config``, built by ``build`` on first use. ``config`` holds everything ``build``
    reads that decides what the client sends, default headers and query included, and ``build`` reads the same objects:
    an httpx.Timeout or list among them is a snapshot (timeout_snapshot, settings_snapshot) no caller holds"""
    refuse_caller_sessions_under_single_attempt()
    key, keyed_objects = _cache_key(client_class, config)
    with _build_lock:
        cached: Final[object] = _clients().get_cache(key)
        if isinstance(cached, client_class):
            return cached
        built: Final = build()
        _keyed_objects[built] = keyed_objects
        _clients().set_cache(key=key, value=built, ttl=_DEFAULT_TTL_FOR_HTTPX_CLIENTS, litellm_owned_client=True)
        return built


def single_attempt_async_handler(
    llm_provider: str,
    ssl_verify: VerifyTypes | None = None,
    timeout: float | httpx.Timeout | None = None,
    shared_session: "ClientSession | None" = None,
) -> AsyncHTTPHandler:
    """The private counterpart of get_async_httpx_client. Under aiohttp it sends through the shared aiohttp session, as
    that one does"""
    handler_timeout: Final = timeout_snapshot(timeout)
    return single_attempt_client(
        _SingleAttemptAsyncHTTPHandler,
        {
            "llm_provider": llm_provider,
            "ssl_verify": ssl_verify,
            "timeout": handler_timeout,
            "shared_session": shared_session,
        },
        lambda: _SingleAttemptAsyncHTTPHandler(
            timeout=handler_timeout, ssl_verify=ssl_verify, shared_session=shared_session
        ),
    )


def single_attempt_sync_handler(
    ssl_verify: VerifyTypes | None = None, timeout: float | httpx.Timeout | None = None
) -> HTTPHandler:
    """The private counterpart of get_httpx_client"""
    handler_timeout: Final = timeout_snapshot(timeout)
    return single_attempt_client(
        _SingleAttemptHTTPHandler,
        {"ssl_verify": ssl_verify, "timeout": handler_timeout},
        lambda: _SingleAttemptHTTPHandler(timeout=handler_timeout, ssl_verify=ssl_verify),
    )


def _openai_config(
    api_key: str | None,
    base_url: str | None,
    timeout: float | httpx.Timeout | None,
    organization: str | None,
    workload_identity_config: OpenAIWorkloadIdentityConfig | None,
) -> Mapping[str, object]:
    return {
        "api_key": api_key,
        "base_url": base_url,
        "timeout": timeout,
        "organization": organization,
        "workload_identity_config": workload_identity_config,
    }


def single_attempt_openai_client(
    api_key: str | None,
    base_url: str | None,
    timeout: float | httpx.Timeout | None,
    organization: str | None,
    workload_identity_config: OpenAIWorkloadIdentityConfig | None = None,
) -> SingleAttemptOpenAI:
    sdk_timeout: Final = timeout_snapshot(timeout)
    return single_attempt_client(
        SingleAttemptOpenAI,
        _openai_config(api_key, base_url, sdk_timeout, organization, workload_identity_config),
        lambda: SingleAttemptOpenAI(
            api_key=None if workload_identity_config is not None else api_key,
            workload_identity=(
                None if workload_identity_config is None else workload_identity_config.to_sdk_workload_identity()
            ),
            base_url=base_url,
            http_client=BaseOpenAILLM._get_sync_http_client(),  # pyright: ignore[reportPrivateUsage]  # litellm's own HTTP client for its SDK clients
            timeout=sdk_timeout,
            max_retries=0,
            organization=organization,
        ),
    )


def single_attempt_async_openai_client(
    api_key: str | None,
    base_url: str | None,
    timeout: float | httpx.Timeout | None,
    organization: str | None,
    workload_identity_config: OpenAIWorkloadIdentityConfig | None = None,
    shared_session: "ClientSession | None" = None,
) -> SingleAttemptAsyncOpenAI:
    sdk_timeout: Final = timeout_snapshot(timeout)
    return single_attempt_client(
        SingleAttemptAsyncOpenAI,
        {
            **_openai_config(api_key, base_url, sdk_timeout, organization, workload_identity_config),
            "shared_session": shared_session,
        },
        lambda: SingleAttemptAsyncOpenAI(
            api_key=None if workload_identity_config is not None else api_key,
            workload_identity=(
                None if workload_identity_config is None else workload_identity_config.to_sdk_workload_identity()
            ),
            base_url=base_url,
            http_client=BaseOpenAILLM.get_async_http_client(shared_session),
            timeout=sdk_timeout,
            max_retries=0,
            organization=organization,
        ),
    )
