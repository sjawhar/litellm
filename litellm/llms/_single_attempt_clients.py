"""The SDK clients and HTTP handlers a single-attempt request sends through.

Under the opt-in, litellm sends a provider request only through a client or handler it builds here, over its own HTTP
client, with no SDK retries and with the one-send rules on every send. Each one is built once for its configuration and
kept in this module's own cache. No public litellm function returns one or takes one, so caller code never holds one:
it can't change how one sends, and it can't hand one back in. The cache closes a client once it has evicted it.
"""

import functools
import hashlib
import os
import ssl
import threading
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Final, TypeVar

import httpx

import litellm
from litellm.constants import _DEFAULT_TTL_FOR_HTTPX_CLIENTS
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

    from litellm.caching.llm_caching_handler import LLMClientCache

_ClientT = TypeVar("_ClientT")

# Configuration a cache key carries only as a hash
_SECRET_FIELDS: Final = frozenset({"api_key", "azure_ad_token", "client_secret", "azure_password"})

_build_lock: Final = threading.Lock()


class _SingleAttemptAsyncHTTPHandler(AsyncHTTPHandler):
    _httpx_client_class = SingleAttemptAsyncClient


class _SingleAttemptHTTPHandler(HTTPHandler):
    _httpx_client_class = SingleAttemptClient


@functools.cache
def _clients() -> "LLMClientCache":
    """This module's own cache, apart from litellm.in_memory_llm_clients_cache, with the same time limit, size bound and
    closing of the clients it evicts"""
    from litellm.caching.llm_caching_handler import LLMClientCache

    return LLMClientCache()


def _http_settings() -> Mapping[str, object]:
    """What else decides how litellm's own HTTP clients send: their transport, TLS and default headers"""
    ssl_config: Final = get_ssl_configuration()
    return {
        "aiohttp_disabled": litellm.disable_aiohttp_transport,
        "force_ipv4": litellm.force_ipv4,
        "http2": http2_enabled(),
        "network_mock": getattr(litellm, "network_mock", False),
        "ssl": id(ssl_config) if isinstance(ssl_config, ssl.SSLContext) else ssl_config,
        "cert": os.getenv("SSL_CERTIFICATE", litellm.ssl_certificate),
        "default_headers": sorted(get_default_headers().items()),
    }


def _key_field(name: str, value: object) -> str:
    shown: Final = (
        hashlib.sha256(value.encode()).hexdigest() if name in _SECRET_FIELDS and isinstance(value, str) else repr(value)
    )
    return f"{name}={shown}"


def _cache_key(client_class: type, config: Mapping[str, object]) -> str:
    fields: Final = {**config, **_http_settings()}
    return "|".join((client_class.__qualname__, *(_key_field(name, fields[name]) for name in sorted(fields))))


def single_attempt_client(
    client_class: type[_ClientT], config: Mapping[str, object], build: Callable[[], _ClientT]
) -> _ClientT:
    """The ``client_class`` client for ``config``, built by ``build`` on first use. ``config`` holds everything ``build``
    reads that decides what the client sends, default headers and query included"""
    refuse_caller_sessions_under_single_attempt()
    key: Final = _cache_key(client_class, config)
    with _build_lock:
        cached: Final[object] = _clients().get_cache(key)
        if isinstance(cached, client_class):
            return cached
        built: Final = build()
        _clients().set_cache(key=key, value=built, ttl=_DEFAULT_TTL_FOR_HTTPX_CLIENTS, litellm_owned_client=True)
        return built


def _session_id(shared_session: "ClientSession | None") -> int | None:
    """A cached client holds the session it was built over, so the id stays that session's while the entry lives"""
    return None if shared_session is None else id(shared_session)


def single_attempt_async_handler(
    llm_provider: str,
    ssl_verify: VerifyTypes | None = None,
    timeout: float | httpx.Timeout | None = None,
    shared_session: "ClientSession | None" = None,
) -> AsyncHTTPHandler:
    """The private counterpart of get_async_httpx_client. Under aiohttp it sends through the shared aiohttp session, as
    that one does"""
    return single_attempt_client(
        _SingleAttemptAsyncHTTPHandler,
        {
            "llm_provider": llm_provider,
            "ssl_verify": ssl_verify,
            "timeout": timeout,
            "shared_session": _session_id(shared_session),
        },
        lambda: _SingleAttemptAsyncHTTPHandler(timeout=timeout, ssl_verify=ssl_verify, shared_session=shared_session),
    )


def single_attempt_sync_handler(
    ssl_verify: VerifyTypes | None = None, timeout: float | httpx.Timeout | None = None
) -> HTTPHandler:
    """The private counterpart of get_httpx_client"""
    return single_attempt_client(
        _SingleAttemptHTTPHandler,
        {"ssl_verify": ssl_verify, "timeout": timeout},
        lambda: _SingleAttemptHTTPHandler(timeout=timeout, ssl_verify=ssl_verify),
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
    return single_attempt_client(
        SingleAttemptOpenAI,
        _openai_config(api_key, base_url, timeout, organization, workload_identity_config),
        lambda: SingleAttemptOpenAI(
            api_key=None if workload_identity_config is not None else api_key,
            workload_identity=(
                None if workload_identity_config is None else workload_identity_config.to_sdk_workload_identity()
            ),
            base_url=base_url,
            http_client=BaseOpenAILLM._get_sync_http_client(),  # pyright: ignore[reportPrivateUsage]  # litellm's own HTTP client for its SDK clients
            timeout=timeout,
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
    return single_attempt_client(
        SingleAttemptAsyncOpenAI,
        {
            **_openai_config(api_key, base_url, timeout, organization, workload_identity_config),
            "shared_session": _session_id(shared_session),
        },
        lambda: SingleAttemptAsyncOpenAI(
            api_key=None if workload_identity_config is not None else api_key,
            workload_identity=(
                None if workload_identity_config is None else workload_identity_config.to_sdk_workload_identity()
            ),
            base_url=base_url,
            http_client=BaseOpenAILLM.get_async_http_client(shared_session),
            timeout=timeout,
            max_retries=0,
            organization=organization,
        ),
    )
