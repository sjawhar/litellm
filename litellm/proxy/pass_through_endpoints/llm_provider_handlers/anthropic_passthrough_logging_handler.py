import asyncio
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, cast

import httpx
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import ANTHROPIC_BATCHES_ROUTE
from litellm.litellm_core_utils.core_helpers import map_finish_reason
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import use_custom_pricing_for_model
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    get_content_from_model_response,
)
from litellm.llms.anthropic import get_anthropic_config
from litellm.llms.anthropic.chat.handler import (
    ModelResponseIterator as AnthropicModelResponseIterator,
)
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.common_utils import (
    REFUSAL_STOP_FIELDS,
    RefusalStopFields,
    refusal_provider_specific_fields,
)
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict
from litellm.proxy.auth.auth_utils import get_end_user_id_from_request_body
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.batch_attribution import (
    is_collection_route,
    log_batch_registration_result,
    optional_str,
    request_tags_from_metadata,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    PassthroughStandardLoggingPayload,
)
from litellm.types.utils import (
    CacheCreationTokenDetails,
    Choices,
    LiteLLMBatch,
    Message,
    ModelResponse,
    PromptTokensDetailsWrapper,
    StreamEnd,
    TextCompletionResponse,
    Usage,
    reports_a_usage_count,
)

if TYPE_CHECKING:
    from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType

    from ..success_handler import PassThroughEndpointLogging
else:
    PassThroughEndpointLogging = Any
    EndpointType = Any

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_BILLED_USAGE_FIELDS: Final = frozenset(
    (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_tokens_details",
        "completion_tokens_details",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    )
)


def _json_object(value: object) -> Mapping[str, object] | None:
    return _JSON_OBJECT.validate_python(value) if isinstance(value, Mapping) else None


def _with_cache_counts(
    details: PromptTokensDetailsWrapper | None,
    cache_read: int,
    cache_write: int,
    lifetimes: CacheCreationTokenDetails | None = None,
) -> PromptTokensDetailsWrapper:
    counts: Final = MappingProxyType(
        {
            "cached_tokens": cache_read,
            "cache_write_tokens": cache_write,
            "cache_creation_tokens": cache_write,
            **({} if lifetimes is None else {"cache_creation_token_details": lifetimes}),
        }
    )
    return PromptTokensDetailsWrapper(**counts) if details is None else details.model_copy(update=dict(counts))


def _count_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _nested_cache_writes(usages: Sequence[Mapping[str, object]]) -> CacheCreationTokenDetails | None:
    """The 5m and 1h cache writes of the last usage that sent message_start's nested cache_creation breakdown"""
    breakdowns: Final = (_json_object(fields.get("cache_creation")) for fields in reversed(usages))
    last: Final = next((breakdown for breakdown in breakdowns if breakdown is not None), None)
    if last is None:
        return None
    return CacheCreationTokenDetails(
        ephemeral_5m_input_tokens=_count_or_none(last.get("ephemeral_5m_input_tokens")),
        ephemeral_1h_input_tokens=_count_or_none(last.get("ephemeral_1h_input_tokens")),
    )


def _writes_of(lifetimes: CacheCreationTokenDetails | None) -> int:
    if lifetimes is None:
        return 0
    return (lifetimes.ephemeral_5m_input_tokens or 0) + (lifetimes.ephemeral_1h_input_tokens or 0)


def _event_usage(event: Mapping[str, object]) -> object:
    """The usage a message_start or message_delta event carries, None for any other event"""
    match event.get("type"):
        case "message_start":
            message: Final = _json_object(event.get("message"))
            return None if message is None else message.get("usage")
        case "message_delta":
            return event.get("usage")
        case _:
            return None


def _event_report(event: Mapping[str, object]) -> object:
    """The usage an event reports: its usage, without message_start's output placeholder"""
    usage: Final = _event_usage(event)
    fields: Final = _json_object(usage)
    if event.get("type") != "message_start" or fields is None:
        return usage
    return {field: value for field, value in fields.items() if field != "output_tokens"}


def _highest_delta_output(events: Sequence[Mapping[str, object]]) -> int | None:
    """
    The output count the stream's own message_delta events reported, read cumulatively: a later lower count does not
    withdraw an earlier higher one, and message_start's output is a placeholder
    """
    deltas: Final = (_json_object(event.get("usage")) for event in events if event.get("type") == "message_delta")
    counts: Final = (fields.get("output_tokens") for fields in deltas if fields is not None)
    return max((count for count in counts if isinstance(count, int) and not isinstance(count, bool)), default=None)


def _reports_an_input(fields: Mapping[str, object]) -> bool:
    """Whether a usage states an input as v1.106.3 reads it: input_tokens, or a flat cache count above 0"""
    input_tokens: Final = fields.get("input_tokens")
    caches: Final = (fields.get("cache_read_input_tokens"), fields.get("cache_creation_input_tokens"))
    if isinstance(input_tokens, int) and not isinstance(input_tokens, bool):
        return True
    return any(isinstance(cache, int) and not isinstance(cache, bool) and cache > 0 for cache in caches)


def _reports_a_count(events: Sequence[Mapping[str, object]]) -> bool:
    """Whether any event reported a count: an input, or the output of the stream's own message_delta"""
    usages: Final = (fields for fields in map(_json_object, map(_event_usage, events)) if fields is not None)
    return _highest_delta_output(events) is not None or any(map(_reports_an_input, usages))


def _unserved_usage(usage: Usage, events: Sequence[Mapping[str, object]]) -> Usage:
    """
    The usage of a stream that served no answer, as LiteLLM read it, which says `none` where no event reported a count
    and LiteLLM counted nothing
    """
    counted_nothing: Final = usage.prompt_tokens == 0 and usage.completion_tokens == 0
    return usage.as_reporting_no_count() if counted_nothing and not _reports_a_count(events) else usage


def _content_field(delta_type: object) -> str | None:
    match delta_type:
        case "text_delta":
            return "text"
        case "input_json_delta":
            return "partial_json"
        case "thinking_delta":
            return "thinking"
        case _:
            return None


def _relayed_content(event: Mapping[str, object]) -> str:
    """The text, tool input or thinking a content_block_delta carried to the client"""
    delta: Final = _json_object(event.get("delta")) if event.get("type") == "content_block_delta" else None
    field: Final = None if delta is None else _content_field(delta.get("type"))
    content: Final = None if delta is None or field is None else delta.get(field)
    return content if isinstance(content, str) else ""


def _relayed_output(events: Sequence[Mapping[str, object]]) -> bool:
    """Whether a content_block_delta carrying text, tool input or thinking reached the client: the stream served"""
    return any(map(_relayed_content, events))


def _relayed_text(event: Mapping[str, object]) -> str:
    delta: Final = _json_object(event.get("delta")) if event.get("type") == "content_block_delta" else None
    text: Final = None if delta is None or delta.get("type") != "text_delta" else delta.get("text")
    return text if isinstance(text, str) else ""


def _assembled_reasoning(response: ModelResponse) -> str:
    message: Final = getattr(response.choices[0], "message", None) if response.choices else None
    reasoning: Final = getattr(message, "reasoning_content", None)
    return reasoning if isinstance(reasoning, str) else ""


def _message_start_reports_usage(events: Sequence[Mapping[str, object]]) -> bool:
    """
    Whether v1.106.3's assembly can read message_start: its usage is an object, or left out, never null or another
    value, which that assembly fails on and so reads no output
    """
    starts: Final = (_json_object(event.get("message")) for event in events if event.get("type") == "message_start")
    message: Final = next(starts, None)
    return message is None or "usage" not in message or _json_object(message.get("usage")) is not None


def _output_count(model: str, text: str) -> int:
    if not text:
        return 0
    return int(
        litellm.token_counter(  # pyright: ignore[reportUnknownMemberType]  # an untyped public signature
            model=model, text=text, count_response_tokens=True
        )
    )


class AnthropicPassthroughLoggingHandler:
    @staticmethod
    def anthropic_passthrough_handler(
        httpx_response: httpx.Response,
        response_body: dict,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        request_body: dict | None = None,
        **kwargs,
    ) -> PassThroughEndpointLoggingTypedDict:
        """
        Transforms Anthropic response to OpenAI response, generates a standard logging object so downstream logging can be handled
        """
        # Check if this is a batch creation request
        if "/v1/messages/batches" in url_route and httpx_response.status_code == 200:
            # Get request body from parameter or kwargs
            request_body = request_body or kwargs.get("request_body", {})
            return AnthropicPassthroughLoggingHandler.batch_creation_handler(
                httpx_response=httpx_response,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )

        model: Final = response_body.get("model", "")
        speed: Final = AnthropicPassthroughLoggingHandler._cost_relevant_speed(
            request_body or kwargs.get("request_body")
        )
        anthropic_config: Final = get_anthropic_config(url_route)
        litellm_model_response: Final[ModelResponse] = anthropic_config().transform_response(
            raw_response=httpx_response,
            model_response=litellm.ModelResponse(),
            model=model,
            messages=[],
            logging_obj=logging_obj,
            optional_params={"speed": speed} if speed else {},
            api_key="",
            request_data={},
            encoding=litellm.encoding,
            json_mode=False,
            litellm_params={},
        )

        kwargs = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=litellm_model_response,
            model=model,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
            logging_obj=logging_obj,
            response_id=optional_str(response_body.get("id")),
        )

        return {
            "result": litellm_model_response,
            "kwargs": kwargs,
        }

    @staticmethod
    def _cost_relevant_speed(request_body: Mapping[str, object] | None) -> str | None:
        """
        Anthropic's ``speed=fast`` multiplies token cost. The response usage carries the
        served ``speed`` when the request asked for one, and ``calculate_usage`` prefers
        that served value; this request-side value is the fallback when the response
        omits it, so it still has to reach the usage-building paths.
        """
        speed: Final = (request_body or {}).get("speed")
        return speed if isinstance(speed, str) else None

    @staticmethod
    def _get_user_from_metadata(
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
    ) -> str | None:
        request_body: Final = passthrough_logging_payload.get("request_body")
        if request_body:
            return get_end_user_id_from_request_body(request_body)
        return None

    @staticmethod
    def _resolve_costing_model(model: str, logging_obj: LiteLLMLoggingObj) -> str:
        if model and model != "unknown":
            return model
        litellm_params: Final = (getattr(logging_obj, "model_call_details", {}) or {}).get("litellm_params", {}) or {}
        deployment_model: Final = litellm_params.get("model")
        if deployment_model and deployment_model != "unknown":
            return deployment_model
        model_group: Final = (litellm_params.get("metadata", {}) or {}).get("model_group")
        if model_group:
            return model_group.removeprefix("passthrough/")
        return model

    @staticmethod
    def _resolve_logged_model(
        litellm_logging_obj: LiteLLMLoggingObj,
        request_body: Mapping[str, object],
        all_chunks: Sequence[str | bytes],
    ) -> str:
        request_model: Final = request_body.get("model")
        logged_model: Final = (
            request_model
            if isinstance(request_model, str) and request_model
            else str(litellm_logging_obj.model_call_details.get("model") or "")
        )
        if logged_model and logged_model != "unknown":
            return logged_model
        return AnthropicPassthroughLoggingHandler._extract_model_from_anthropic_chunks(all_chunks) or logged_model

    @staticmethod
    def _usage_only_response_or_none(
        all_chunks: Sequence[str | bytes], model: str, speed: str | None
    ) -> ModelResponse | None:
        try:
            return AnthropicPassthroughLoggingHandler.build_usage_only_response_from_chunks(
                all_chunks=all_chunks, model=model, speed=speed
            )
        except Exception as e:  # noqa: BLE001  # the usage-only fallback must never raise out of failure logging
            verbose_proxy_logger.warning("Anthropic passthrough: usage-only fallback failed (model=%s): %s", model, e)
            return None

    @staticmethod
    def _assemble_streaming_response(
        all_chunks: Sequence[str | bytes],
        litellm_logging_obj: LiteLLMLoggingObj,
        model: str,
        speed: str | None,
        stream_end: StreamEnd,
    ) -> ModelResponse | TextCompletionResponse | None:
        try:
            assembled: Final = AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
                all_chunks=all_chunks,
                litellm_logging_obj=litellm_logging_obj,
                model=model,
                speed=speed,
                stream_end=stream_end,
            )
        except Exception as e:  # noqa: BLE001  # any assembly error falls back to usage-only cost
            verbose_proxy_logger.warning(
                "Anthropic passthrough: stream assembly raised (model=%s): %s; falling "
                "back to usage-only cost from raw SSE events.",
                model,
                e,
            )
            return AnthropicPassthroughLoggingHandler._usage_only_response_or_none(all_chunks, model, speed)
        if assembled is not None:
            return assembled
        return AnthropicPassthroughLoggingHandler._usage_only_response_or_none(all_chunks, model, speed)

    @staticmethod
    def _read_streaming_response(
        litellm_logging_obj: LiteLLMLoggingObj,
        request_body: Mapping[str, object],
        all_chunks: Sequence[str | bytes],
        events: Sequence[Mapping[str, object]],
        model: str,
        stream_end: StreamEnd,
    ) -> ModelResponse | TextCompletionResponse | None:
        """
        The response as LiteLLM read the chunks, an interrupted stream's relayed output recovered, as v1.106.3. A stream
        that served no answer reads every count as its events reported it, and where message_start's usage is not an
        object, which v1.106.3's assembly fails on, the usage-only response v1.106.3 falls back to
        """
        speed: Final = AnthropicPassthroughLoggingHandler._cost_relevant_speed(request_body)
        assembled: Final = (
            AnthropicPassthroughLoggingHandler._usage_only_response_or_none(all_chunks, model, speed)
            if stream_end == "unserved" and not _message_start_reports_usage(events)
            else AnthropicPassthroughLoggingHandler._assemble_streaming_response(
                all_chunks=all_chunks,
                litellm_logging_obj=litellm_logging_obj,
                model=model,
                speed=speed,
                stream_end=stream_end,
            )
        )
        if not isinstance(assembled, ModelResponse):
            return assembled
        recovered_usage: Final = AnthropicPassthroughLoggingHandler._recover_interrupted_stream_output_tokens(
            response=assembled, all_chunks=all_chunks, model=model
        )
        response: Final = (
            assembled if recovered_usage is None else assembled.model_copy(update={"usage": recovered_usage})
        )
        if recovered_usage is not None:
            AnthropicPassthroughLoggingHandler._clear_placeholder_cost(response=response, usage=recovered_usage)
        return response

    @staticmethod
    def _build_streaming_response_for_logging(
        litellm_logging_obj: LiteLLMLoggingObj,
        request_body: Mapping[str, object],
        all_chunks: Sequence[str | bytes],
        events: Sequence[Mapping[str, object]],
        model: str,
    ) -> ModelResponse | TextCompletionResponse | None:
        response: Final = AnthropicPassthroughLoggingHandler._read_streaming_response(
            litellm_logging_obj=litellm_logging_obj,
            request_body=request_body,
            all_chunks=all_chunks,
            events=events,
            model=model,
            stream_end="ended",
        )
        if not isinstance(response, ModelResponse):
            return response
        counted_usage: Final = AnthropicPassthroughLoggingHandler._counted_usage(
            response=response, request_body=request_body, all_chunks=all_chunks, events=events, model=model
        )
        if counted_usage is None:
            return response
        billed: Final = response.model_copy(update={"usage": counted_usage})
        AnthropicPassthroughLoggingHandler._clear_placeholder_cost(response=billed, usage=counted_usage)
        return billed

    @staticmethod
    def _read_unserved_streaming_response(
        litellm_logging_obj: LiteLLMLoggingObj,
        request_body: Mapping[str, object],
        all_chunks: Sequence[str | bytes],
        events: Sequence[Mapping[str, object]],
        model: str,
    ) -> ModelResponse | TextCompletionResponse | None:
        """A stream that relayed no content served no answer: its row is v1.106.3's, labelled by the unserved rule"""
        response: Final = AnthropicPassthroughLoggingHandler._read_streaming_response(
            litellm_logging_obj=litellm_logging_obj,
            request_body=request_body,
            all_chunks=all_chunks,
            events=events,
            model=model,
            stream_end="ended",
        )
        usage: Final = getattr(response, "usage", None)
        if not isinstance(response, ModelResponse) or not isinstance(usage, Usage):
            return response
        return response.model_copy(update={"usage": _unserved_usage(usage, events)})

    @staticmethod
    def _request_prompt(request_body: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        """A Messages request's system prompt and turns as the chat messages the prompt counter reads"""
        system: Final = request_body.get("system")
        messages: Final = request_body.get("messages")
        turns: Final = (
            cast("Sequence[Mapping[str, object]]", messages)  # cast-ok: Messages turns are JSON objects
            if isinstance(messages, list)
            else ()
        )
        return (*(({"role": "system", "content": system},) if "system" in request_body else ()), *turns)

    @staticmethod
    def _parsed_event(event_str: str) -> Mapping[str, object] | None:
        """One SSE event's JSON object, None where the event carries none"""
        return _json_object(AnthropicPassthroughLoggingHandler._extract_sse_data(event_str))

    @staticmethod
    def _stream_events(all_chunks: Sequence[str | bytes]) -> tuple[Mapping[str, object], ...]:
        return tuple(
            event
            for event in map(
                AnthropicPassthroughLoggingHandler._parsed_event,
                chain.from_iterable(map(AnthropicPassthroughLoggingHandler._split_sse_chunk_into_events, all_chunks)),
            )
            if event is not None
        )

    @staticmethod
    def _counted_prompt(model: str, request_body: Mapping[str, object]) -> int:
        return int(
            litellm.token_counter(  # pyright: ignore[reportUnknownMemberType]  # an untyped public signature
                model=model, messages=list(AnthropicPassthroughLoggingHandler._request_prompt(request_body))
            )
        )

    @staticmethod
    def _counted_reply(model: str, events: Sequence[Mapping[str, object]]) -> int:
        return int(
            litellm.token_counter(  # pyright: ignore[reportUnknownMemberType]  # an untyped public signature
                model=model, text="".join(map(_relayed_text, events)), count_response_tokens=True
            )
        )

    @staticmethod
    def _counted_output(model: str, response: ModelResponse, events: Sequence[Mapping[str, object]]) -> int:
        """
        Every output token a served cut relayed, where no message_delta reported a count: v1.106.3's interrupted-stream
        recovery count, the text and each tool call's JSON of the pass-through's own assembly, plus the relayed
        thinking counted on its own. Where v1.106.3's assembly reads nothing, because message_start carried no usage
        object or the assembly read no output and no thinking, it is the relayed text, tool input and thinking counted
        together in event order
        """
        output: Final = get_content_from_model_response(response) if _message_start_reports_usage(events) else ""
        thinking: Final = _assembled_reasoning(response) if _message_start_reports_usage(events) else ""
        if output or thinking:
            return _output_count(model, output) + _output_count(model, thinking)
        return _output_count(model, "".join(map(_relayed_content, events)))

    @staticmethod
    def _counted_usage(
        response: ModelResponse,
        request_body: Mapping[str, object],
        all_chunks: Sequence[str | bytes],
        events: Sequence[Mapping[str, object]],
        model: str,
    ) -> Usage | None:
        """
        LiteLLM's count of a stream that left its usage to LiteLLM, with `model` the request's model as the client sent
        it: a stream whose events report no count bills the request and the relayed text counted. None for a stream
        that reported its usage and was not cut, or a count the counter could not make.
        """
        usages: Final = tuple(map(_event_usage, events))
        if any(map(reports_a_usage_count, map(_event_report, events))):
            return AnthropicPassthroughLoggingHandler._cut_stream_usage(
                response, request_body, all_chunks, model, usages
            )
        try:
            prompt_tokens: Final = AnthropicPassthroughLoggingHandler._counted_prompt(model, request_body)
            reply_tokens: Final = AnthropicPassthroughLoggingHandler._counted_reply(model, events)
        except Exception as e:  # noqa: BLE001  # a count the counter cannot make keeps the stream's own numbers
            verbose_proxy_logger.warning("Anthropic passthrough: could not count the stream (model=%s): %s", model, e)
            return None
        return Usage(
            prompt_tokens=prompt_tokens, completion_tokens=reply_tokens, total_tokens=prompt_tokens + reply_tokens
        ).as_estimate()

    @staticmethod
    def _cut_stream_usage(
        response: ModelResponse,
        request_body: Mapping[str, object],
        all_chunks: Sequence[str | bytes],
        model: str,
        usages: Sequence[object],
    ) -> Usage | None:
        """
        A stream cut before message_delta bills its output as `_recover_interrupted_stream_output_tokens` counted it,
        beside the input an event reported, else the request counted. None for a stream that was not cut.
        """
        streamed_usage: Final = getattr(response, "usage", None)
        if not isinstance(streamed_usage, Usage) or not AnthropicPassthroughLoggingHandler._stream_was_interrupted(
            all_chunks
        ):
            return None
        input_reported: Final = any(
            isinstance(fields.get("input_tokens"), int) for fields in map(_json_object, usages) if fields is not None
        )
        if input_reported:
            return streamed_usage.as_estimate()
        try:
            prompt_tokens: Final = AnthropicPassthroughLoggingHandler._counted_prompt(model, request_body)
        except Exception as e:  # noqa: BLE001  # a count the counter cannot make keeps the stream's own numbers
            verbose_proxy_logger.warning("Anthropic passthrough: could not count the request (model=%s): %s", model, e)
            return streamed_usage.as_estimate()
        return streamed_usage.model_copy(
            update={"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens + streamed_usage.completion_tokens}
        ).as_estimate()

    @staticmethod
    def _bill_relayed_output(
        response: ModelResponse,
        request_body: Mapping[str, object],
        events: Sequence[Mapping[str, object]],
        model: str,
    ) -> ModelResponse:
        """
        A stream that failed after it served an answer bills each count an event reported: the input as v1.106.3
        reads it (input_tokens plus the two flat cache counts, the nested writes billed beside it at their own rates)
        and the highest output a message_delta reported, whose count is the stream's own, where message_start's output
        is a placeholder. It counts the request, floored at the cache writes, or every output token it relayed, for a
        side no event reported, and reads as LiteLLM's estimate only then. A cache count of 0 states no input, as an
        absent one does
        """
        streamed_usage: Final = getattr(response, "usage", None)
        if not isinstance(streamed_usage, Usage):
            return response
        usages: Final = tuple(fields for fields in map(_json_object, map(_event_usage, events)) if fields is not None)

        def last_count(field: str) -> int | None:
            return next(
                (
                    value
                    for fields in reversed(usages)
                    if isinstance((value := fields.get(field)), int) and not isinstance(value, bool)
                ),
                None,
            )

        reported_input: Final = last_count("input_tokens")
        reported_output: Final = _highest_delta_output(events)
        cache_read: Final = last_count("cache_read_input_tokens") or 0
        flat_write: Final = last_count("cache_creation_input_tokens") or 0
        lifetimes: Final = _nested_cache_writes(usages)
        cache_write: Final = max(flat_write, _writes_of(lifetimes))
        reports_input: Final = reported_input is not None or cache_read > 0 or flat_write > 0
        try:
            completion_tokens: Final = (
                AnthropicPassthroughLoggingHandler._counted_output(model, response, events)
                if reported_output is None
                else reported_output
            )
            prompt_tokens: Final = (
                (reported_input or 0) + cache_read + flat_write
                if reports_input
                else max(AnthropicPassthroughLoggingHandler._counted_prompt(model, request_body), cache_write)
            )
        except Exception as e:  # noqa: BLE001  # a count the counter cannot make keeps the stream's own numbers
            verbose_proxy_logger.warning(
                "Anthropic passthrough: could not count the failed stream (model=%s): %s", model, e
            )
            return response
        billed_cache_read: Final = cache_read if reports_input else 0
        stored_write: Final = flat_write if reports_input else cache_write
        billed_details: Final = (
            _with_cache_counts(
                streamed_usage.prompt_tokens_details if reports_input else None,
                billed_cache_read,
                stored_write,
                lifetimes,
            )
            if reports_input or cache_write
            else None
        )
        counted: Final = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            server_tool_use=streamed_usage.server_tool_use if "server_tool_use" in streamed_usage else None,
            cost=streamed_usage.cost if "cost" in streamed_usage else None,
            cache_read_input_tokens=billed_cache_read,
            cache_creation_input_tokens=stored_write,
        )
        extras: Final = _json_object(streamed_usage.model_extra) or MappingProxyType({})
        carried: Final = {field: value for field, value in extras.items() if field not in _BILLED_USAGE_FIELDS}
        # Usage() builds prompt_tokens_details from the cache counts; a counted prompt carries only the writes
        billed_sides: Final = counted.model_copy(update={**carried, "prompt_tokens_details": billed_details})
        billed_usage: Final = (
            billed_sides if reports_input and reported_output is not None else billed_sides.as_estimate()
        )
        billed: Final = response.model_copy(update={"usage": billed_usage})
        AnthropicPassthroughLoggingHandler._clear_placeholder_cost(response=billed, usage=billed_usage)
        return billed

    @staticmethod
    def record_partial_usage_for_failure(
        litellm_logging_obj: LiteLLMLoggingObj,
        request_body: Mapping[str, object],
        all_chunks: Sequence[str | bytes],
        relayed_to_client: bool,
    ) -> None:
        """
        A stream that failed after it served an answer, a content_block_delta with content reaching the client, bills
        what its events reported and counts what they left out. One that served none, whether no byte reached the
        client or no block carried content, bills the chunks as LiteLLM read them, as v1.106.3 does
        """
        if not all_chunks:
            return
        model: Final = AnthropicPassthroughLoggingHandler._resolve_logged_model(
            litellm_logging_obj, request_body, all_chunks
        )
        events: Final = AnthropicPassthroughLoggingHandler._stream_events(all_chunks)
        served: Final = relayed_to_client and _relayed_output(events)
        streamed_response: Final = (
            AnthropicPassthroughLoggingHandler._build_streaming_response_for_logging(
                litellm_logging_obj=litellm_logging_obj,
                request_body=request_body,
                all_chunks=all_chunks,
                events=events,
                model=model,
            )
            if served
            else AnthropicPassthroughLoggingHandler._read_streaming_response(
                litellm_logging_obj=litellm_logging_obj,
                request_body=request_body,
                all_chunks=all_chunks,
                events=events,
                model=model,
                stream_end="unserved",
            )
        )
        partial_response: Final = (
            AnthropicPassthroughLoggingHandler._bill_relayed_output(streamed_response, request_body, events, model)
            if served and isinstance(streamed_response, ModelResponse)
            else streamed_response
        )
        usage: Final = cast(Usage | None, getattr(partial_response, "usage", None))
        if partial_response is None or usage is None:
            return
        litellm_logging_obj.record_partial_usage_for_failure(
            usage=usage if served else _unserved_usage(usage, events),
            response_cost=AnthropicPassthroughLoggingHandler._cost_partial_stream(
                partial_response=partial_response, model=model, logging_obj=litellm_logging_obj
            ),
            relayed_output=served,
        )

    @staticmethod
    def _cost_partial_stream(
        partial_response: ModelResponse | TextCompletionResponse, model: str, logging_obj: LiteLLMLoggingObj
    ) -> float | None:
        try:
            return AnthropicPassthroughLoggingHandler._compute_response_cost(
                litellm_model_response=partial_response,
                model=AnthropicPassthroughLoggingHandler._resolve_costing_model(model, logging_obj),
                logging_obj=logging_obj,
            )
        except Exception as e:  # noqa: BLE001  # an uncostable partial stream still bills its tokens, at an unknown cost
            verbose_proxy_logger.warning(
                "Anthropic passthrough: could not cost the partial usage of an interrupted stream (model=%s): %s",
                model,
                e,
            )
            return None

    @staticmethod
    def _compute_response_cost(
        litellm_model_response: ModelResponse | TextCompletionResponse,
        model: str,
        logging_obj: LiteLLMLoggingObj,
    ) -> float:
        if logging_obj.model_call_details.get("cache_hit") is True:
            return 0.0
        custom_llm_provider: Final = logging_obj.model_call_details.get("custom_llm_provider")
        model_for_cost: Final = (
            f"{custom_llm_provider}/{model}"
            if custom_llm_provider and not model.startswith(f"{custom_llm_provider}/")
            else model
        )
        return litellm.completion_cost(
            completion_response=litellm_model_response,
            model=model_for_cost,
            custom_llm_provider=custom_llm_provider,
            custom_pricing=use_custom_pricing_for_model(
                litellm_params=(logging_obj.litellm_params if hasattr(logging_obj, "litellm_params") else None)
            ),
            router_model_id=logging_obj.get_router_model_id(),
        )

    @staticmethod
    def _extract_message_start_field(
        all_chunks: Sequence[str | bytes],
        field: str,
    ) -> str | None:
        for raw in all_chunks:
            text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            for line in text.splitlines():
                if not line.startswith("data:"):
                    continue
                try:
                    data = json.loads(line[len("data:") :].strip())
                except (json.JSONDecodeError, ValueError):
                    continue
                if not isinstance(data, dict):
                    continue
                if data.get("type") == "message_start":
                    value = (data.get("message") or {}).get(field)
                    if isinstance(value, str) and value:
                        return value
        return None

    @staticmethod
    def _extract_model_from_anthropic_chunks(
        all_chunks: Sequence[str | bytes],
    ) -> str | None:
        return AnthropicPassthroughLoggingHandler._extract_message_start_field(all_chunks, "model")

    @staticmethod
    def _extract_response_id_from_anthropic_chunks(
        all_chunks: Sequence[str | bytes],
    ) -> str | None:
        return AnthropicPassthroughLoggingHandler._extract_message_start_field(all_chunks, "id")

    @staticmethod
    def _stream_was_interrupted(
        all_chunks: Sequence[str | bytes],
    ) -> bool:
        """
        Anthropic ends a stream with ``content_block_stop`` -> ``message_delta``
        -> ``message_stop``; a client disconnect leaves the last event mid
        ``content_block_delta``. Scan from the tail and decide on the first
        terminal-region event, so the common completed case is O(1) rather than
        re-deserializing every line of the stream.
        """
        for raw in reversed(all_chunks):
            text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            for line in reversed(text.splitlines()):
                if not line.startswith("data:"):
                    continue
                try:
                    data = _JSON_OBJECT.validate_python(json.loads(line[len("data:") :].strip()))
                except (json.JSONDecodeError, ValueError):
                    continue
                etype = data.get("type")
                if etype == "message_delta":
                    return False
                if etype in (
                    "content_block_delta",
                    "content_block_stop",
                    "message_start",
                ):
                    return True
        return True

    @staticmethod
    def _recover_interrupted_stream_output_tokens(
        response: ModelResponse | TextCompletionResponse,
        all_chunks: Sequence[str | bytes],
        model: str,
    ) -> Usage | None:
        """
        An Anthropic stream interrupted before its terminal ``message_delta``
        (client disconnect) carries only the ``message_start`` ``output_tokens``
        placeholder (typically 1-3), so completion tokens and spend are
        undercounted ~20x. Re-tokenize the buffered output text to recover a
        realistic ``output_tokens`` for usage/cost, as a copy of the streamed usage.
        The count replaces the placeholder whether it is higher or lower, as the failure
        path counts the same output. A response that holds no text, such as the usage-only
        fallback of a stream that ended on an error frame, counts the text, tool input and
        thinking its events relayed instead. Completed streams are untouched because their
        terminal ``message_delta`` short-circuits here.
        """
        if not isinstance(response, ModelResponse):
            return None
        if not AnthropicPassthroughLoggingHandler._stream_was_interrupted(all_chunks):
            return None
        usage: Final = getattr(response, "usage", None)
        if not isinstance(usage, Usage):
            return None
        output_text: Final = get_content_from_model_response(response) or "".join(
            map(_relayed_content, AnthropicPassthroughLoggingHandler._stream_events(all_chunks))
        )
        if not output_text:
            return None
        try:
            recovered_output_tokens = litellm.token_counter(model=model, text=output_text, count_response_tokens=True)
        except Exception:
            verbose_proxy_logger.warning(
                "Could not re-tokenize interrupted stream output; keeping placeholder completion token count."
            )
            return None
        # Anthropic costing reads completion_tokens_details.text_tokens, so the
        # stale message_start placeholder there must be corrected too or spend
        # stays undercounted even after completion_tokens is fixed.
        details: Final = usage.completion_tokens_details
        recovered_details: Final = (
            {"completion_tokens_details": details.model_copy(update={"text_tokens": recovered_output_tokens})}
            if details is not None and details.text_tokens is not None
            else {}
        )
        return usage.model_copy(
            update={
                "completion_tokens": recovered_output_tokens,
                "total_tokens": (usage.prompt_tokens or 0) + recovered_output_tokens,
                **recovered_details,
            }
        )

    @staticmethod
    def _clear_placeholder_cost(response: ModelResponse, usage: Usage) -> None:
        usage.cost = None
        response._hidden_params.pop("response_cost", None)  # pyright: ignore[reportPrivateUsage]  # no public accessor

    @staticmethod
    def _create_anthropic_response_logging_payload(
        litellm_model_response: ModelResponse | TextCompletionResponse,
        model: str,
        kwargs: dict,
        start_time: datetime,
        end_time: datetime,
        logging_obj: LiteLLMLoggingObj,
        response_id: str | None = None,
    ):
        """
        Create the standard logging object for Anthropic passthrough

        handles streaming and non-streaming responses
        """
        # Only record complete_streaming_response for actual streaming responses.
        # perform_redaction scrubs this field only when stream is True, so setting
        # it on a non-streaming response would bypass message redaction.
        if logging_obj.model_call_details.get("stream") is True:
            logging_obj.model_call_details["complete_streaming_response"] = litellm_model_response
        try:
            model = AnthropicPassthroughLoggingHandler._resolve_costing_model(model, logging_obj)
            response_cost: Final = AnthropicPassthroughLoggingHandler._compute_response_cost(
                litellm_model_response=litellm_model_response, model=model, logging_obj=logging_obj
            )

            kwargs["response_cost"] = response_cost
            kwargs["model"] = model
            # the pass-through success path reads spend from
            # model_call_details["response_cost"], not from kwargs
            logging_obj.model_call_details["response_cost"] = response_cost
            passthrough_logging_payload: Final[PassthroughStandardLoggingPayload | None] = kwargs.get(
                "passthrough_logging_payload"
            )
            if passthrough_logging_payload:
                user: Final = AnthropicPassthroughLoggingHandler._get_user_from_metadata(
                    passthrough_logging_payload=passthrough_logging_payload,
                )
                if user:
                    kwargs.setdefault("litellm_params", {})
                    kwargs["litellm_params"].update({"proxy_server_request": {"body": {"user": user}}})

            # pretty print standard logging object
            verbose_proxy_logger.debug(
                "kwargs= %s",
                json.dumps(kwargs, indent=4, default=str),
            )

            litellm_model_response.id = response_id or logging_obj.litellm_call_id
            litellm_model_response.model = model
            logging_obj.model_call_details["model"] = model
            if not logging_obj.model_call_details.get("custom_llm_provider"):
                logging_obj.model_call_details["custom_llm_provider"] = litellm.LlmProviders.ANTHROPIC.value
            return kwargs
        except Exception as e:
            verbose_proxy_logger.exception("Error creating Anthropic response logging payload: %s", e)
            return kwargs

    @staticmethod
    def handle_logging_anthropic_collected_chunks(
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: dict,
        endpoint_type: EndpointType,
        start_time: datetime,
        all_chunks: list[str],
        end_time: datetime,
    ) -> PassThroughEndpointLoggingTypedDict:
        """
        Takes raw chunks from Anthropic passthrough endpoint and logs them in litellm callbacks

        - Builds complete response from chunks
        - Creates standard logging object
        - Logs in litellm callbacks
        """

        model: Final = AnthropicPassthroughLoggingHandler._resolve_logged_model(
            litellm_logging_obj, request_body, all_chunks
        )
        events: Final = AnthropicPassthroughLoggingHandler._stream_events(all_chunks)
        assemble: Final = (
            AnthropicPassthroughLoggingHandler._build_streaming_response_for_logging
            if _relayed_output(events)
            else AnthropicPassthroughLoggingHandler._read_unserved_streaming_response
        )
        complete_streaming_response: Final = assemble(
            litellm_logging_obj=litellm_logging_obj,
            request_body=request_body,
            all_chunks=all_chunks,
            events=events,
            model=model,
        )
        if complete_streaming_response is None:
            verbose_proxy_logger.error(
                "Unable to build complete streaming response for Anthropic passthrough endpoint, not logging..."
            )
            return {
                "result": None,
                "kwargs": {},
            }
        kwargs: Final = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=complete_streaming_response,
            model=model,
            kwargs={},
            start_time=start_time,
            end_time=end_time,
            logging_obj=litellm_logging_obj,
            response_id=AnthropicPassthroughLoggingHandler._extract_response_id_from_anthropic_chunks(all_chunks),
        )

        return {
            "result": complete_streaming_response,
            "kwargs": kwargs,
        }

    _handle_logging_anthropic_collected_chunks = handle_logging_anthropic_collected_chunks

    @staticmethod
    def _split_sse_chunk_into_events(chunk: str | bytes) -> list[str]:
        """
        Split a chunk that may contain multiple SSE events into individual events.

        SSE format: "event: type\ndata: {...}\n\n"
        Multiple events in a single chunk are separated by double newlines.

        Args:
            chunk: Raw chunk string that may contain multiple SSE events

        Returns:
            List of individual SSE event strings (each containing "event: X\ndata: {...}")
        """
        # Handle bytes input
        if isinstance(chunk, bytes):
            chunk = chunk.decode("utf-8")

        # Split on double newlines to separate SSE events
        # Filter out empty strings
        events: Final = [event.strip() for event in chunk.split("\n\n") if event.strip()]

        return events

    @staticmethod
    def build_complete_streaming_response(
        all_chunks: Sequence[str | bytes],
        litellm_logging_obj: LiteLLMLoggingObj,
        model: str,
        speed: str | None = None,
        stream_end: StreamEnd = "ended",
    ) -> ModelResponse | TextCompletionResponse | None:
        """
        Builds complete response from raw Anthropic chunks.

        Fast path: for the dominant case of a pure-text streaming response
        (no tool_use / thinking / non-text content blocks), the long run of
        ``content_block_delta`` text deltas is collapsed into a single
        equivalent SSE event before conversion. ``chunk_parser`` and
        ``stream_chunk_builder`` remain the single source of truth for chunk
        shape, usage math and finish-reason mapping, so the rebuilt response
        (and therefore the logged/billed payload) is identical -- this is
        asserted by a parity test. Anything non-trivial falls back to the
        unchanged legacy reconstruction.

        Per-event Pydantic ``ModelResponseStream`` construction dominated
        event-loop CPU under concurrent streaming; collapsing the homogeneous
        text run removes O(num_output_tokens) of it.
        """
        collapsed: Final = AnthropicPassthroughLoggingHandler._collapse_pure_text_chunks(all_chunks)
        if collapsed is not None:
            return AnthropicPassthroughLoggingHandler._build_complete_streaming_response_legacy(
                all_chunks=collapsed,
                litellm_logging_obj=litellm_logging_obj,
                model=model,
                speed=speed,
                stream_end=stream_end,
            )
        return AnthropicPassthroughLoggingHandler._build_complete_streaming_response_legacy(
            all_chunks=all_chunks,
            litellm_logging_obj=litellm_logging_obj,
            model=model,
            speed=speed,
            stream_end=stream_end,
        )

    _build_complete_streaming_response = build_complete_streaming_response

    # Anthropic SSE block/delta types that the fast path is NOT allowed to
    # collapse -- their presence forces the unchanged legacy path so tool
    # calls, thinking, citations, etc. keep byte-identical reconstruction.
    _FAST_PATH_DISALLOWED_DELTA_TYPES = frozenset(
        {
            "input_json_delta",
            "thinking_delta",
            "signature_delta",
            "citations_delta",
        }
    )

    @staticmethod
    def _collapse_pure_text_chunks(
        all_chunks: Sequence[str | bytes],
    ) -> list[str] | None:
        """
        Return a new chunk list with the contiguous run of text-only
        ``content_block_delta`` events replaced by a single equivalent event,
        or ``None`` if the stream is not a pure single-text-block response
        (in which case the caller uses the legacy path unchanged).

        Only ``message_start`` / ``content_block_start(text)`` /
        ``content_block_delta(text_delta)`` / ``content_block_stop`` /
        ``message_delta`` / ``message_stop`` / ``ping`` events are accepted.
        Any other content-block type or delta type returns ``None``.
        """
        normalized: Final[list[str]] = []
        for raw in all_chunks:
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            for ev in line.split("\n\n"):
                ev = ev.strip()
                if ev:
                    normalized.append(ev)

        text_block_indexes: Final[set] = set()
        out: Final[list[str]] = []
        pending_text: list[str] = []
        pending_index: int | None = None
        saw_any_text_delta = False

        def flush() -> None:
            nonlocal pending_text, pending_index
            if pending_text:
                merged: Final = {
                    "type": "content_block_delta",
                    "index": pending_index if pending_index is not None else 0,
                    "delta": {"type": "text_delta", "text": "".join(pending_text)},
                }
                out.append("data: " + json.dumps(merged))
                pending_text = []
                pending_index = None

        for ev in normalized:
            idx = ev.find("data:")
            if idx == -1:
                # Bare "event: <name>" line. The legacy converter turns this
                # into an empty ModelResponseStream that contributes nothing
                # to stream_chunk_builder. Drop the high-frequency interior
                # markers (content_block_delta / ping); keep every other
                # bare event line verbatim so chunk ordering and the
                # load-bearing chunks[0] (event: message_start) are retained.
                name = ev[len("event:") :].strip() if ev.startswith("event:") else ""
                if name in ("content_block_delta", "ping"):
                    continue
                flush()
                out.append(ev)
                continue

            json_str = ev[idx + len("data:") :].strip()
            try:
                data = json.loads(json_str)
            except (json.JSONDecodeError, ValueError):
                return None

            etype = data.get("type")
            if etype == "content_block_start":
                block = data.get("content_block") or {}
                if block.get("type") != "text":
                    return None
                text_block_indexes.add(data.get("index"))
                flush()
                out.append(ev)
            elif etype == "content_block_delta":
                delta = data.get("delta") or {}
                dtype = delta.get("type")
                if dtype in AnthropicPassthroughLoggingHandler._FAST_PATH_DISALLOWED_DELTA_TYPES:
                    return None
                if dtype != "text_delta":
                    return None
                cur_index = data.get("index")
                if cur_index not in text_block_indexes:
                    return None
                # Defensive: Anthropic sends blocks strictly sequentially
                # (start/deltas/stop, then next block), so pending_text from
                # block N must be flushed by content_block_stop before block
                # N+1's deltas arrive. If we ever see a delta whose index
                # disagrees with the current pending buffer, the stream is
                # interleaved -- fall back to legacy rather than risk merging
                # text from different blocks under a single index.
                if pending_text and pending_index is not None and cur_index != pending_index:
                    return None
                saw_any_text_delta = True
                pending_index = cur_index
                pending_text.append(delta.get("text") or "")
            elif etype == "ping":
                # Interior no-op; legacy maps it to an empty chunk.
                continue
            else:
                # message_start / content_block_stop / message_delta /
                # message_stop / error: pass through unchanged.
                flush()
                out.append(ev)

        flush()

        if not saw_any_text_delta:
            return None
        return out

    @staticmethod
    def _build_complete_streaming_response_legacy(
        all_chunks: Sequence[str | bytes],
        litellm_logging_obj: LiteLLMLoggingObj,
        model: str,
        speed: str | None = None,
        stream_end: StreamEnd = "ended",
    ) -> ModelResponse | TextCompletionResponse | None:
        """
        Original reconstruction: convert every SSE event to a generic chunk
        and assemble via stream_chunk_builder. Kept verbatim as the fallback
        / source of truth for the fast path's parity test.

        - Splits multi-event chunks into individual SSE events
        - Converts str chunks to generic chunks
        - Converts generic chunks to litellm chunks (OpenAI format)
        - Builds complete response from litellm chunks
        """
        verbose_proxy_logger.debug("Building complete streaming response from %d chunks", len(all_chunks))
        anthropic_model_response_iterator: Final = AnthropicModelResponseIterator(
            streaming_response=None,
            sync_stream=False,
            speed=speed,
        )
        all_openai_chunks: Final = []

        # Process each chunk - a chunk may contain multiple SSE events
        for _chunk_str in all_chunks:
            # Split chunk into individual SSE events
            individual_events = AnthropicPassthroughLoggingHandler._split_sse_chunk_into_events(_chunk_str)

            # Process each individual event
            for event_str in individual_events:
                try:
                    # Skip OpenAI-style [DONE] sentinels some Anthropic-compatible
                    # providers emit. Match the whole SSE line so a valid chunk whose
                    # text payload happens to contain "[DONE]" is not dropped.
                    if any(line.strip() == "data: [DONE]" for line in event_str.split("\n")):
                        continue
                    transformed_openai_chunk = anthropic_model_response_iterator.convert_str_chunk_to_generic_chunk(
                        chunk=event_str
                    )
                    if transformed_openai_chunk is not None:
                        all_openai_chunks.append(transformed_openai_chunk)

                except (StopIteration, StopAsyncIteration):
                    break
                except json.JSONDecodeError:
                    # Some upstreams emit non-JSON SSE lines; skip them so the
                    # logging pipeline is not broken by a single bad frame.
                    verbose_proxy_logger.debug(
                        "Skipping non-JSON SSE event: %s",
                        event_str[:200],
                    )
                    continue

        complete_streaming_response: Final = litellm.stream_chunk_builder(
            chunks=all_openai_chunks,
            logging_obj=litellm_logging_obj,
            stream_end=stream_end,
        )
        verbose_proxy_logger.debug("Complete streaming response built: %s", complete_streaming_response)
        return complete_streaming_response

    @staticmethod
    def _extract_sse_data(event_str: str) -> dict | None:
        """Parse the JSON object from the ``data:`` line of an Anthropic SSE event."""
        for line in event_str.splitlines():
            stripped = line.strip()
            if stripped.startswith("data:"):
                payload = stripped[len("data:") :].strip()
                if not payload or payload == "[DONE]":
                    return None
                try:
                    return cast(dict, json.loads(payload))
                except (ValueError, TypeError):
                    return None
        return None

    @staticmethod
    def build_usage_only_response_from_chunks(
        all_chunks: Sequence[str | bytes],
        model: str,
        speed: str | None = None,
    ) -> ModelResponse | None:
        """
        Build a usage-bearing ModelResponse from Anthropic SSE token-usage events, for
        cost tracking when stream_chunk_builder cannot reassemble the stream.

        Anthropic emits usage in ``message_start`` (uncached input + cache tokens, and an
        initial output_tokens) and the final ``message_delta`` (cumulative output_tokens)
        regardless of the content/tool shape, so cost is recoverable even when full
        content assembly fails. Returns ``None`` if no usage event is found.
        """
        input_tokens = 0
        cache_read = 0
        cache_creation = 0
        cache_creation_5m: int | None = None
        cache_creation_1h: int | None = None
        output_tokens = 0
        web_search_requests: int | None = None
        tool_search_requests: int | None = None
        inference_geo: str | None = None
        speed_from_stream: str | None = None
        stop_delta: RefusalStopFields = {}
        found_usage = False
        resolved_model = model
        for _chunk_str in all_chunks:
            for event_str in AnthropicPassthroughLoggingHandler._split_sse_chunk_into_events(_chunk_str):
                data = AnthropicPassthroughLoggingHandler._extract_sse_data(event_str)
                if not data:
                    continue
                event_type = data.get("type")
                if event_type == "message_start":
                    message = data.get("message") or {}
                    if not resolved_model or resolved_model == "unknown":
                        resolved_model = message.get("model") or resolved_model
                    usage = message.get("usage") or {}
                    input_tokens = usage.get("input_tokens") or input_tokens
                    cache_read = usage.get("cache_read_input_tokens") or cache_read
                    cache_creation = usage.get("cache_creation_input_tokens") or cache_creation
                    _cc = usage.get("cache_creation")
                    if isinstance(_cc, dict):
                        cache_creation_5m = _cc.get("ephemeral_5m_input_tokens")
                        cache_creation_1h = _cc.get("ephemeral_1h_input_tokens")
                    if usage.get("inference_geo") is not None:
                        inference_geo = usage.get("inference_geo")
                    if isinstance(usage.get("speed"), str):
                        speed_from_stream = usage.get("speed")
                    if usage.get("output_tokens") is not None:
                        output_tokens = usage.get("output_tokens")
                    found_usage = True
                elif event_type == "message_delta":
                    _delta = REFUSAL_STOP_FIELDS.validate_python(data.get("delta"))
                    if _delta.get("stop_reason"):
                        stop_delta = _delta
                    usage = data.get("usage") or {}
                    if usage.get("output_tokens") is not None:
                        output_tokens = usage.get("output_tokens")
                    _stu = usage.get("server_tool_use")
                    if isinstance(_stu, dict):
                        if _stu.get("web_search_requests") is not None:
                            web_search_requests = _stu.get("web_search_requests")
                        if _stu.get("tool_search_requests") is not None:
                            tool_search_requests = _stu.get("tool_search_requests")
                    if usage.get("cache_read_input_tokens") is not None:
                        cache_read = usage.get("cache_read_input_tokens")
                    if usage.get("inference_geo") is not None:
                        inference_geo = usage.get("inference_geo")
                    if isinstance(usage.get("speed"), str):
                        speed_from_stream = usage.get("speed")
                    found_usage = True
        if not found_usage:
            return None
        # If only the 5m/1h split was provided, derive the cache_creation total from it.
        if not cache_creation and (cache_creation_5m or cache_creation_1h):
            cache_creation = (cache_creation_5m or 0) + (cache_creation_1h or 0)
        # build usage via the same AnthropicConfig.calculate_usage path the success
        # cases use, so prompt_tokens are cache-inclusive and cache / server_tool_use /
        # inference_geo tokens are priced instead of left at $0
        usage_object: Final[dict] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        if cache_read:
            usage_object["cache_read_input_tokens"] = cache_read
        if cache_creation:
            usage_object["cache_creation_input_tokens"] = cache_creation
        if cache_creation_5m is not None or cache_creation_1h is not None:
            usage_object["cache_creation"] = {
                "ephemeral_5m_input_tokens": cache_creation_5m or 0,
                "ephemeral_1h_input_tokens": cache_creation_1h or 0,
            }
        if web_search_requests is not None or tool_search_requests is not None:
            _server_tool_use: Final[dict] = {}
            if web_search_requests is not None:
                _server_tool_use["web_search_requests"] = web_search_requests
            if tool_search_requests is not None:
                _server_tool_use["tool_search_requests"] = tool_search_requests
            usage_object["server_tool_use"] = _server_tool_use
        if inference_geo is not None:
            usage_object["inference_geo"] = inference_geo
        if speed_from_stream is not None:
            usage_object["speed"] = speed_from_stream
        usage_obj: Final = AnthropicConfig().calculate_usage(
            usage_object=usage_object, reasoning_content=None, speed=speed
        )
        stop_reason: Final = stop_delta.get("stop_reason")
        stop_fields: Final = refusal_provider_specific_fields(stop_delta)
        provider_reported: Final = any(
            map(reports_a_usage_count, map(_event_usage, AnthropicPassthroughLoggingHandler._stream_events(all_chunks)))
        )
        return ModelResponse(
            model=resolved_model,
            choices=[
                Choices(
                    finish_reason=(map_finish_reason(stop_reason) if isinstance(stop_reason, str) else "stop"),
                    index=0,
                    message=Message(role="assistant", content="", provider_specific_fields=dict(stop_fields) or None),
                )
            ],
            usage=usage_obj if provider_reported else usage_obj.as_reporting_no_count(),
        )

    _build_usage_only_response_from_chunks = build_usage_only_response_from_chunks

    @staticmethod
    def batch_creation_handler(
        httpx_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        request_body: dict | None = None,
        **kwargs,
    ) -> PassThroughEndpointLoggingTypedDict:
        """
        Handle Anthropic batch creation passthrough logging.
        Creates a managed object for cost tracking when batch job is successfully created.
        """
        import base64

        from litellm._uuid import uuid
        from litellm.llms.anthropic.batches.transformation import AnthropicBatchesConfig
        from litellm.types.utils import Choices, SpecialEnums

        try:
            _json_response: Final = httpx_response.json()

            # Only handle successful batch job creation (POST requests with 201 status)
            if httpx_response.status_code == 200 and "id" in _json_response:
                # Transform Anthropic response to LiteLLM batch format
                anthropic_batches_config: Final = AnthropicBatchesConfig()
                litellm_batch_response: Final = anthropic_batches_config.transform_retrieve_batch_response(
                    model=None,
                    raw_response=httpx_response,
                    logging_obj=logging_obj,
                    litellm_params={},
                )
                # Set status to "validating" for newly created batches so polling mechanism picks them up
                # The polling mechanism only looks for status="validating" jobs
                litellm_batch_response.status = "validating"

                # Extract batch ID from the response
                batch_id: Final = _json_response.get("id", "")

                # Get model from request body (batch response doesn't include model)
                request_body = request_body or {}
                # Try to extract model from the batch request body, supporting Anthropic's nested structure
                model_name: str = "unknown"
                if isinstance(request_body, dict):
                    # Standard: {"model": ...}
                    model_name = request_body.get("model") or "unknown"
                    if model_name == "unknown":
                        # Anthropic batches: look under requests[0].params.model
                        requests_list: Final = request_body.get("requests", [])
                        if isinstance(requests_list, list) and len(requests_list) > 0:
                            first_req: Final = requests_list[0]
                            if isinstance(first_req, dict):
                                params: Final = first_req.get("params", {})
                                if isinstance(params, dict):
                                    extracted_model: Final = params.get("model")
                                    if extracted_model:
                                        model_name = extracted_model

                # Create unified object ID for tracking
                # Format: base64(litellm_proxy;model_id:{};llm_batch_id:{})
                # For Anthropic passthrough, prefix model with "anthropic/" so router can determine provider
                actual_model_id = AnthropicPassthroughLoggingHandler.get_actual_model_id_from_router(model_name)

                # If model not in router, use "anthropic/{model_name}" format so router can determine provider
                if actual_model_id == model_name and not actual_model_id.startswith("anthropic/"):
                    actual_model_id = f"anthropic/{model_name}"

                unified_id_string: Final = SpecialEnums.LITELLM_MANAGED_BATCH_COMPLETE_STR.value.format(
                    actual_model_id, batch_id
                )
                unified_object_id: Final = base64.urlsafe_b64encode(unified_id_string.encode()).decode().rstrip("=")

                # Store the managed object for cost tracking
                # This will be picked up by check_batch_cost polling mechanism
                if is_collection_route(url_route, ANTHROPIC_BATCHES_ROUTE):
                    AnthropicPassthroughLoggingHandler._store_batch_managed_object(
                        unified_object_id=unified_object_id,
                        batch_object=litellm_batch_response,
                        model_object_id=batch_id,
                        logging_obj=logging_obj,
                        **kwargs,
                    )

                # Create a batch job response for logging
                litellm_model_response = ModelResponse()
                litellm_model_response.id = str(uuid.uuid4())
                litellm_model_response.model = model_name
                litellm_model_response.object = "batch"
                litellm_model_response.created = int(start_time.timestamp())

                # Add batch-specific metadata to indicate this is a pending batch job
                litellm_model_response.choices = [
                    Choices(
                        finish_reason="stop",
                        index=0,
                        message={
                            "role": "assistant",
                            "content": f"Batch job {batch_id} created and is pending. Status will be updated when the batch completes.",
                            "tool_calls": None,
                            "function_call": None,
                            "provider_specific_fields": {
                                "batch_job_id": batch_id,
                                "batch_job_state": "in_progress",
                                "unified_object_id": unified_object_id,
                            },
                        },
                    )
                ]

                # Set response cost to 0 initially (will be updated when batch completes)
                response_cost: Final = 0.0
                kwargs["response_cost"] = response_cost
                kwargs["model"] = model_name
                kwargs["batch_id"] = batch_id
                kwargs["unified_object_id"] = unified_object_id
                kwargs["batch_job_state"] = "in_progress"

                logging_obj.model = model_name
                logging_obj.model_call_details["model"] = logging_obj.model
                logging_obj.model_call_details["response_cost"] = response_cost
                logging_obj.model_call_details["batch_id"] = batch_id

                return {
                    "result": litellm_model_response,
                    "kwargs": kwargs,
                }
            else:
                # Handle non-successful responses
                litellm_model_response = ModelResponse()
                litellm_model_response.id = str(uuid.uuid4())
                litellm_model_response.model = "anthropic_batch"
                litellm_model_response.object = "batch"
                litellm_model_response.created = int(start_time.timestamp())

                # Add error-specific metadata
                litellm_model_response.choices = [
                    Choices(
                        finish_reason="stop",
                        index=0,
                        message={
                            "role": "assistant",
                            "content": f"Batch job creation failed. Status: {httpx_response.status_code}",
                            "tool_calls": None,
                            "function_call": None,
                            "provider_specific_fields": {
                                "batch_job_state": "failed",
                                "status_code": httpx_response.status_code,
                            },
                        },
                    )
                ]

                kwargs["response_cost"] = 0.0
                kwargs["model"] = "anthropic_batch"
                kwargs["batch_job_state"] = "failed"

                return {
                    "result": litellm_model_response,
                    "kwargs": kwargs,
                }

        except Exception as e:
            verbose_proxy_logger.error("Error in batch_creation_handler: %s", e)
            # Return basic response on error
            litellm_model_response = ModelResponse()
            litellm_model_response.id = str(uuid.uuid4())
            litellm_model_response.model = "anthropic_batch"
            litellm_model_response.object = "batch"
            litellm_model_response.created = int(start_time.timestamp())

            # Add error-specific metadata
            litellm_model_response.choices = [
                Choices(
                    finish_reason="stop",
                    index=0,
                    message={
                        "role": "assistant",
                        "content": f"Error creating batch job: {e}",
                        "tool_calls": None,
                        "function_call": None,
                        "provider_specific_fields": {
                            "batch_job_state": "failed",
                            "error": str(e),
                        },
                    },
                )
            ]

            kwargs["response_cost"] = 0.0
            kwargs["model"] = "anthropic_batch"
            kwargs["batch_job_state"] = "failed"

            return {
                "result": litellm_model_response,
                "kwargs": kwargs,
            }

    @staticmethod
    def _store_batch_managed_object(
        unified_object_id: str,
        batch_object: LiteLLMBatch,
        model_object_id: str,
        logging_obj: LiteLLMLoggingObj,
        **kwargs,
    ) -> None:
        """
        Register a newly created batch for cost tracking.
        This will be picked up by the check_batch_cost polling mechanism.

        Only the create reaches here, so the row records the creating key and its tags.
        An id-scoped route cannot rebuild the unified object id anyway: the model comes
        from the create's request body, which a retrieve does not have.
        """
        try:
            # Get the managed files hook from the logging object
            # This is a bit of a hack, but we need access to the proxy logging system
            from litellm.proxy.proxy_server import proxy_logging_obj

            managed_files_hook: Final = proxy_logging_obj.get_proxy_hook("managed_files")
            if managed_files_hook is not None and hasattr(managed_files_hook, "store_unified_object_id"):
                # Create a mock user API key dict for the managed object storage
                from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

                _request_metadata: Final = (kwargs.get("litellm_params", {}) or {}).get("metadata", {}) or {}

                user_api_key_dict: Final = UserAPIKeyAuth(
                    user_id=_request_metadata.get("user_api_key_user_id", "default-user"),
                    api_key=optional_str(_request_metadata.get("user_api_key")),
                    team_id=_request_metadata.get("user_api_key_team_id"),
                    team_alias=None,
                    user_role=LitellmUserRoles.CUSTOMER,  # Use proper enum value
                    user_email=None,
                    max_budget=None,
                    spend=0.0,  # Set to 0.0 instead of None
                    models=[],  # Set to empty list instead of None
                    tpm_limit=None,
                    rpm_limit=None,
                    budget_duration=None,
                    budget_reset_at=None,
                    max_parallel_requests=None,
                    allowed_model_region=None,
                    metadata={},  # Set to empty dict instead of None
                    key_alias=None,
                    permissions={},  # Set to empty dict instead of None
                    model_max_budget={},  # Set to empty dict instead of None
                    model_spend={},  # Set to empty dict instead of None
                )

                # Store the unified object for batch cost tracking
                task: Final = asyncio.create_task(
                    managed_files_hook.store_unified_object_id(
                        unified_object_id=unified_object_id,
                        file_object=batch_object,
                        litellm_parent_otel_span=None,
                        model_object_id=model_object_id,
                        file_purpose="batch",
                        user_api_key_dict=user_api_key_dict,
                        request_tags=request_tags_from_metadata(_request_metadata),
                        persist_attribution=True,
                    )
                )
                task.add_done_callback(
                    lambda finished: log_batch_registration_result(
                        finished, "Anthropic", unified_object_id, model_object_id, is_batch_create=True
                    )
                )
            else:
                verbose_proxy_logger.warning(
                    "Managed files hook not available, cannot store batch object for cost tracking"
                )

        except Exception as e:
            verbose_proxy_logger.error("Error storing Anthropic batch managed object: %s", e)

    @staticmethod
    def get_actual_model_id_from_router(model_name: str) -> str:
        from litellm.proxy.proxy_server import llm_router

        if llm_router is not None:
            # Try to find the model in the router by the model name
            # Use the existing get_model_ids method from router
            model_ids: Final = llm_router.get_model_ids(model_name=model_name)
            if model_ids and len(model_ids) > 0:
                # Use the first model ID found
                actual_model_id = model_ids[0]
                verbose_proxy_logger.info("Found model ID in router: %s", actual_model_id)
                return actual_model_id
            else:
                # Fallback to model name
                actual_model_id = model_name
                verbose_proxy_logger.warning("Model not found in router, using model name: %s", actual_model_id)
                return actual_model_id
        else:
            # Fallback if router is not available
            verbose_proxy_logger.warning("Router not available, using model name: %s", model_name)
            return model_name
