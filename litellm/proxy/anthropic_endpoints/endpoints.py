"""
Unified /v1/messages endpoint - (Anthropic Spec)
"""

from collections.abc import Mapping
from typing import Final

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm.anthropic_interface.exceptions import (
    AnthropicErrorDetail,
    AnthropicErrorResponse,
    AnthropicExceptionMapping,
)
from litellm.integrations.custom_guardrail import ModifyResponseException
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.llm_response_utils.get_headers import RETRY_AFTER_HEADER, bounded_retry_after
from litellm.llms.anthropic.pass_through.context_management import (
    AnthropicContextManagementError,
)
from litellm.llms.base_llm.guardrail_translation.utils import (
    blocked_response_usage as _blocked_response_usage,
)
from litellm.proxy._types import *
from litellm.proxy._types import proxy_exception_status_code
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import (
    ProxyBaseLLMRequestProcessing,
    create_response,
    log_llm_api_exception,
    proxy_exception_from_http_exception,
    proxy_exception_from_route_error,
    resolve_litellm_call_id,
)
from litellm.proxy.common_utils.error_body_call_id import error_body_call_id
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)
from litellm.proxy.common_utils.openai_error_payload import (
    LITELLM_CALL_ID_HEADER,
    attribute_of,
    error_status_code,
    openai_error_param,
    openai_error_type,
    with_litellm_call_id,
)
from litellm.proxy.common_utils.token_count_settings import ProviderCountError, count_source_fields
from litellm.proxy.litellm_pre_call_utils import token_count_routing
from litellm.types.utils import CallTypes, LlmProviders

router: Final = APIRouter()
_COUNT_REQUEST_FIELDS: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _with_provider_specific_fields(exc: ProxyException, detail: AnthropicErrorDetail) -> AnthropicErrorDetail:
    if not exc.provider_specific_fields:
        return detail
    with_fields: Final[AnthropicErrorDetail] = {**detail, "provider_specific_fields": exc.provider_specific_fields}
    return with_fields


def _anthropic_error_detail(
    exc: ProxyException, detail: AnthropicErrorDetail, call_id: str | None
) -> AnthropicErrorDetail:
    if call_id is None:
        return _with_provider_specific_fields(exc, detail)
    with_call_id: Final[AnthropicErrorDetail] = {
        **_with_provider_specific_fields(exc, detail),
        "litellm_call_id": call_id,
    }
    return with_call_id


def _retry_after_value(headers: object) -> object:
    values: Final = as_str_mapping(headers)
    if values is None:
        return None
    matched: Final = tuple(value for name, value in values.items() if name.lower() == RETRY_AFTER_HEADER)
    if len(matched) > 1:
        return ""
    return next(iter(matched), None)


def _retry_after_from_error(failure: Exception) -> str | None:
    if isinstance(failure, ProviderCountError):
        return failure.retry_after
    response: Final = attribute_of(failure, "response")
    sources: Final = (
        attribute_of(failure, "litellm_response_headers"),
        attribute_of(response, "headers"),
        attribute_of(failure, "headers"),
    )
    value: Final = next((found for source in sources if (found := _retry_after_value(source)) is not None), None)
    return bounded_retry_after(value)


def _retry_after_for(headers: Mapping[str, str], status_code: int, failure: Exception) -> str | None:
    if status_code != 429 or any(name.lower() == RETRY_AFTER_HEADER for name in headers):
        return None
    return _retry_after_from_error(failure)


def _anthropic_error_json_response(exc: ProxyException, request: Request) -> JSONResponse:
    from litellm.proxy.proxy_server import (
        _close_dangling_otel_server_span,  # pyright: ignore[reportPrivateUsage]  # proxy_server keeps the span-close helper private; error JSONResponses returned by the route must stamp the OTel server span like the global ProxyException handler does
        general_settings_view,
    )

    status_code: Final = int(exc.code) if exc.code is not None and exc.code.isdigit() else 500
    _close_dangling_otel_server_span(request, status_code, exc=exc)
    envelope: Final = AnthropicExceptionMapping.transform_to_anthropic_error(
        status_code=status_code,
        raw_message=exc.message,
        request_id=request.headers.get("x-request-id"),
    )
    body_call_id: Final = error_body_call_id(general_settings_view(), exc.headers.get(LITELLM_CALL_ID_HEADER))
    content: Final[AnthropicErrorResponse] = {
        **envelope,
        "error": _anthropic_error_detail(exc, envelope["error"], body_call_id),
    }
    delay: Final = _retry_after_for(exc.headers, status_code, exc) if isinstance(exc, ProviderCountError) else None
    headers: Final = exc.headers if delay is None else {**exc.headers, RETRY_AFTER_HEADER: delay}
    return JSONResponse(status_code=status_code, content=content, headers=headers)


def _strip_total_tokens_from_anthropic_response(response: Any) -> None:
    """Remove the OpenAI-flavored `usage.total_tokens` field that LiteLLM
    injects into Anthropic /v1/messages responses.

    The Anthropic /v1/messages spec only defines:
        input_tokens, output_tokens, cache_creation_input_tokens,
        cache_read_input_tokens, cache_creation.{ephemeral_5m,ephemeral_1h}
    The streaming SSE path (message_delta.usage) already does not include
    total_tokens; this brings the non-streaming path into the same shape.

    Handles both shapes returned by `base_process_llm_request`:
    - plain `dict` (most common — `AnthropicMessagesResponse` is a TypedDict
      and is `dict` at runtime)
    - Pydantic model whose `usage` attribute is dict-shaped (e.g. a
      BaseModel that holds raw Anthropic usage as a `dict[str, int]`)

    Streaming results (StreamingResponse, AsyncIterator, etc.) and Pydantic
    models with strongly-typed Usage sub-models are left untouched —
    those paths either have separate serialization handling or impose
    type constraints the helper does not try to subvert.
    """
    if response is None:
        return
    if isinstance(response, dict):
        usage = response.get("usage")
        if isinstance(usage, dict) and "total_tokens" in usage:
            usage.pop("total_tokens", None)
        return
    # Pydantic-model fallback: only mutate if `usage` is a dict.
    usage = getattr(response, "usage", None)
    if isinstance(usage, dict) and "total_tokens" in usage:
        usage.pop("total_tokens", None)


def _call_headers(
    user_api_key_dict: UserAPIKeyAuth,
    litellm_call_id: str | None,
    request_data: Mapping[str, object],
    version: str | None,
) -> Mapping[str, str]:
    return ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_api_key_dict,
        call_id=litellm_call_id,
        version=version,
        model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
        request_data=dict(request_data),
    )


@router.post(
    "/v1/messages",
    tags=["[beta] Anthropic `/v1/messages`"],
    dependencies=[Depends(user_api_key_auth)],
)
async def anthropic_response(
    fastapi_response: Response,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Use `{PROXY_BASE_URL}/anthropic/v1/messages` instead - [Docs](https://docs.litellm.ai/docs/pass_through/anthropic_completion).

    This was a BETA endpoint that calls 100+ LLMs in the anthropic format.
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data: Final = await read_request_body(request=request)
    base_llm_response_processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        result: Final = await base_llm_response_processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="anthropic_messages",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=None,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
        # Optionally strip the non-Anthropic `usage.total_tokens` field
        # LiteLLM adds internally. Anthropic's official /v1/messages spec
        # only defines input_tokens / output_tokens / cache_*_input_tokens;
        # total_tokens is an OpenAI convention. Default off
        # (`litellm.strip_anthropic_total_tokens = False`) to preserve
        # backward compatibility for clients that currently read it; set
        # to True to align the wire response with the spec (and with the
        # streaming SSE path, which already omits total_tokens).
        # spend_logs / Prometheus still compute total internally — this
        # only affects the wire response.
        if litellm.strip_anthropic_total_tokens:
            _strip_total_tokens_from_anthropic_response(result)
        return result
    except ModifyResponseException as e:
        # Guardrail flagged content in passthrough mode - return 200 with violation message
        _data: Final = e.request_data
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=_data,
        )

        # Create Anthropic-formatted response with violation message
        import uuid

        from litellm.types.utils import AnthropicMessagesResponse

        # Report the blocked LLM response's real token usage (carried on the
        # exception) instead of discarding it; zero for pre-call blocks.
        _usage: Final = _blocked_response_usage(e.original_response)

        _anthropic_response: Final = AnthropicMessagesResponse(
            id=f"msg_{uuid.uuid4()}",
            type="message",
            role="assistant",
            content=[{"type": "text", "text": e.message}],
            model=e.model,
            stop_reason="end_turn",
            usage=_usage,
        )
        blocked_headers: Final = _call_headers(
            user_api_key_dict, base_llm_response_processor.litellm_call_id, _data, version
        )

        if data.get("stream", None) is not None and data["stream"] is True:
            # For streaming, use the standard SSE data generator
            async def _passthrough_stream_generator():
                yield _anthropic_response

            selected_data_generator: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
                response=_passthrough_stream_generator(),
                user_api_key_dict=user_api_key_dict,
                request_data=_data,
                proxy_logging_obj=proxy_logging_obj,
            )

            return await create_response(
                generator=selected_data_generator,
                media_type="text/event-stream",
                headers=blocked_headers,
            )

        fastapi_response.headers.update(blocked_headers)
        return _anthropic_response
    except AnthropicContextManagementError as e:
        if e.status_code >= 500:
            # Server-side polyfill failures hit the failure hook for spend/alert
            # parity with the generic handler; 4xx validation errors do not.
            await proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=user_api_key_dict,
                original_exception=e,
                request_data=base_llm_response_processor.data,
            )
        body: Final = AnthropicExceptionMapping.transform_to_anthropic_error(
            status_code=e.status_code,
            raw_message=e.message,
            request_id=request.headers.get("x-request-id"),
        )
        return JSONResponse(
            status_code=e.status_code,
            content=body,
            headers=_call_headers(
                user_api_key_dict,
                base_llm_response_processor.litellm_call_id,
                base_llm_response_processor.data,
                version,
            ),
        )
    except Exception as e:
        hook_answer: Final = await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict, original_exception=e, request_data=base_llm_response_processor.data
        )
        log_llm_api_exception(e, base_llm_response_processor.litellm_call_id)
        failure: Final[Exception] = e if hook_answer is None else hook_answer

        if isinstance(failure, ProxyException):
            return _anthropic_error_json_response(
                with_litellm_call_id(failure, base_llm_response_processor.litellm_call_id), request
            )

        # Extract model_id from request metadata (same as success path)
        litellm_metadata: Final = data.get("litellm_metadata", {}) or {}
        model_info: Final = litellm_metadata.get("model_info", {}) or {}
        model_id: Final = model_info.get("id", "") or ""

        # Get headers
        headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            call_id=base_llm_response_processor.litellm_call_id,
            model_id=model_id,
            version=version,
            response_cost=0,
            model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
            request_data=data,
            timeout=getattr(failure, "timeout", None),
            litellm_logging_obj=None,
        )

        if isinstance(failure, HTTPException):
            return _anthropic_error_json_response(proxy_exception_from_http_exception(failure, headers), request)

        message: Final = str(attribute_of(failure, "message", failure))
        status_code: Final = error_status_code(failure, 500)
        delay: Final = (
            _retry_after_for(headers, status_code, failure)
            if attribute_of(failure, "llm_provider") == LlmProviders.ANTHROPIC.value
            and proxy_exception_status_code(message, str(status_code)) == "429"
            else None
        )
        return _anthropic_error_json_response(
            ProxyException(
                message=message,
                type=openai_error_type(failure, status_code),
                param=openai_error_param(failure),
                code=status_code,
                headers=headers if delay is None else {**headers, RETRY_AFTER_HEADER: delay},
            ),
            request,
        )


def _requested_output_format(data: Mapping[str, JsonValue]) -> JsonValue:
    output_format: Final = data.get("output_format")
    output_config: Final = data.get("output_config")
    if isinstance(output_format, dict) or not isinstance(output_config, dict):
        return output_format
    return output_config.get("format")


@router.post(
    "/v1/messages/count_tokens",
    tags=["[beta] Anthropic Messages Token Counting"],
    dependencies=[Depends(user_api_key_auth)],
)
async def count_tokens(
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # Used for auth
):
    """
    Count tokens for Anthropic Messages API format.
    
    This endpoint follows the Anthropic Messages API token counting specification.
    It accepts the same parameters as the /v1/messages endpoint but returns
    token counts instead of generating a response.
    
    Example usage:
    ```
    curl -X POST "http://localhost:4000/v1/messages/count_tokens?beta=true" \
      -H "Content-Type: application/json" \
      -H "Authorization: Bearer your-key" \
      -d '{
        "model": "claude-3-sonnet-20240229",
        "messages": [{"role": "user", "content": "Hello Claude!"}]
      }'
    ```
    
    Returns: {"input_tokens": <number>}
    """
    from litellm.proxy.proxy_server import count_request_tokens

    litellm_call_id: Final = resolve_litellm_call_id(request.headers.get("x-litellm-call-id"))
    try:
        request_data: Final = await read_request_body(request=request)
        data: Final[dict] = {**request_data}

        # Extract required fields
        model_name: Final = data.get("model")
        messages: Final = data.get("messages", [])

        if not model_name:
            raise HTTPException(status_code=400, detail="model parameter is required")

        if not messages:
            raise HTTPException(status_code=400, detail="messages parameter is required")

        # Create TokenCountRequest for the internal endpoint
        from litellm.proxy._types import TokenCountRequest

        token_request: Final = TokenCountRequest(
            model=model_name,
            messages=messages,
            tools=data.get("tools"),
            system=data.get("system"),
        )

        routing: Final = await token_count_routing(
            request,
            _COUNT_REQUEST_FIELDS.validate_python(data),
            user_api_key_dict,
            model=model_name if isinstance(model_name, str) else None,
            call_type=CallTypes.anthropic_messages,
        )
        token_response: Final = await count_request_tokens(
            request=token_request,
            call_endpoint=True,
            messages_format="anthropic",
            output_format=_requested_output_format(data),
            routing=routing,
        )
    except HTTPException as e:
        return _anthropic_error_json_response(proxy_exception_from_http_exception(e, {}), request)
    except ProxyException as e:
        return _anthropic_error_json_response(e, request)
    except Exception as e:
        log_llm_api_exception(e, litellm_call_id)
        return _anthropic_error_json_response(proxy_exception_from_route_error(e), request)
    else:
        return {"input_tokens": token_response.total_tokens, **count_source_fields(token_response)}


@router.post(
    "/api/event_logging/batch",
    tags=["[beta] Anthropic Event Logging"],
)
async def event_logging_batch(
    request: Request,
):
    """
    Stubbed endpoint for Anthropic event logging batch requests.

    This endpoint accepts event logging requests but does nothing with them.
    It exists to prevent 404 errors from Claude Code clients that send telemetry.
    """
    return {"status": "ok"}
