from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import TypeAdapter, ValidationError

from litellm.constants import PROVIDER_REQUEST_ID_HEADERS

_HEADERS: Final = TypeAdapter(Mapping[str, str])
_REQUEST_ID_HEADERS: Final = ("request-id", "x-request-id", "llm_provider-request-id", "llm_provider-x-request-id")
_MAX_RETRY_AFTER_SECONDS: Final = 3600


def bounded_retry_after(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text: Final = value.strip(" \t")
    if not text.isascii() or not text.isdecimal():
        return None
    digits: Final = text.lstrip("0") or "0"
    if len(digits) > len(str(_MAX_RETRY_AFTER_SECONDS)) or int(digits) > _MAX_RETRY_AFTER_SECONDS:
        return None
    return digits


def count_retry_after(error: Exception, status_code: int) -> str | None:
    if status_code != 429:
        return None
    headers: Final[object] = getattr(error, "headers", None)
    if isinstance(headers, httpx.Headers):
        return bounded_retry_after(headers.get("retry-after"))
    return None


def count_retry_headers(response: httpx.Response) -> httpx.Headers | None:
    delay: Final = bounded_retry_after(response.headers.get("retry-after")) if response.status_code == 429 else None
    return httpx.Headers({"retry-after": delay}) if delay is not None else None


def get_provider_request_id(headers: object) -> str | None:
    try:
        values: Final = _HEADERS.validate_python(headers)
    except ValidationError:
        return None
    normalized: Final = {name.lower(): value for name, value in values.items()}
    return next((normalized[name] for name in _REQUEST_ID_HEADERS if normalized.get(name)), None)


def provider_request_id_headers(headers: Mapping[str, object] | None) -> httpx.Headers | None:
    """The provider request id headers in `headers` whose values are ASCII strings, or None when there are none."""
    request_id_headers: Final = tuple(
        (name, value)
        for name, value in (headers or {}).items()
        if name.lower() in PROVIDER_REQUEST_ID_HEADERS and isinstance(value, str) and value.isascii()
    )
    return httpx.Headers(request_id_headers) if request_id_headers else None


def get_response_headers(_response_headers: Mapping[str, str] | None = None) -> dict:
    """

    Sets the Appropriate OpenAI headers for the response and forward all headers as llm_provider-{header}

    Note: _response_headers Passed here should be OpenAI compatible headers

    Args:
        _response_headers (Optional[dict], optional): _response_headers. Defaults to None.

    Returns:
        dict: _response_headers with OpenAI headers and llm_provider-{header}

    """
    if _response_headers is None:
        return {}

    openai_headers: Final[dict[str, str]] = {}
    if "x-ratelimit-limit-requests" in _response_headers:
        openai_headers["x-ratelimit-limit-requests"] = _response_headers["x-ratelimit-limit-requests"]
    if "x-ratelimit-remaining-requests" in _response_headers:
        openai_headers["x-ratelimit-remaining-requests"] = _response_headers["x-ratelimit-remaining-requests"]
    if "x-ratelimit-limit-tokens" in _response_headers:
        openai_headers["x-ratelimit-limit-tokens"] = _response_headers["x-ratelimit-limit-tokens"]
    if "x-ratelimit-remaining-tokens" in _response_headers:
        openai_headers["x-ratelimit-remaining-tokens"] = _response_headers["x-ratelimit-remaining-tokens"]
    llm_provider_headers: Final = _get_llm_provider_headers(_response_headers)
    request_id: Final = get_provider_request_id(_response_headers)
    native_headers: Final = {"request-id": request_id} if request_id is not None else {}
    return {**llm_provider_headers, **openai_headers, **native_headers}


def _get_llm_provider_headers(response_headers: Mapping[str, str]) -> dict[str, str]:
    """
    Adds a llm_provider-{header} to all headers that are not already prefixed with llm_provider

    Forward all headers as llm_provider-{header}

    """
    llm_provider_headers: Final[dict[str, str]] = {}
    for k, v in response_headers.items():
        if "llm_provider" not in k:
            _key = "{}-{}".format("llm_provider", k)
            llm_provider_headers[_key] = v
        else:
            llm_provider_headers[k] = v
    return llm_provider_headers
