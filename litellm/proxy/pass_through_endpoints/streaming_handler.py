import functools
import traceback
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final, Protocol

import httpx
from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.core_helpers import bind_budget_reservation_to_callbacks
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import ParkedStreamFailure
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.anthropic.common_utils import anthropic_error_frame_exception, anthropic_error_frame_of
from litellm.proxy._types import PassThroughEndpointLoggingResultValues
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.sse_keepalive import split_complete_sse_frames
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from litellm.types.utils import ModelResponse, StandardPassThroughResponseObject, TextCompletionResponse, Usage

from .llm_provider_handlers.anthropic_passthrough_logging_handler import (
    AnthropicPassthroughLoggingHandler,
)
from .llm_provider_handlers.gemini_passthrough_logging_handler import (
    GeminiPassthroughLoggingHandler,
)
from .llm_provider_handlers.openai_passthrough_logging_handler import (
    OpenAIPassthroughLoggingHandler,
)
from .llm_provider_handlers.tinyfish_passthrough_logging_handler import (
    TinyFishPassthroughLoggingHandler,
    run_id_from_sse_frames,
    sse_poller_spawned,
)
from .llm_provider_handlers.vertex_passthrough_logging_handler import (
    VertexPassthroughLoggingHandler,
)
from .success_handler import PassThroughEndpointLogging

_SSE_LINE_BREAKS: Final = frozenset(b"\r\n")
# Every SSE blank line, whatever line endings its two breaks use (LF, CR, CRLF, mixed included), contains one of these.
_SSE_BLANK_LINES: Final = (b"\n\n", b"\n\r", b"\r\r")


def _last_sse_blank_line(stream: bytes) -> int:
    return max(stream.rfind(blank_line) for blank_line in _SSE_BLANK_LINES)


class _MessageUsage(TypedDict, total=False):
    usage: ReadOnly[Mapping[str, object] | None]


class _BillableMessageEvent(_MessageUsage, total=False):
    type: ReadOnly[str]
    message: ReadOnly[_MessageUsage | None]
    delta: ReadOnly[Mapping[str, object] | None]


_BILLABLE_MESSAGE_EVENT: Final[TypeAdapter[_BillableMessageEvent]] = TypeAdapter(_BillableMessageEvent)


def _billable_message_data(line: bytes) -> bool:
    try:
        event: Final = _BILLABLE_MESSAGE_EVENT.validate_json(line)
    except ValidationError:
        return False
    event_type: Final = event.get("type")
    match event_type:
        case "content_block_delta":
            delta: Final = event.get("delta")
            return delta is not None and any(delta.get(key) for key in ("text", "thinking", "partial_json"))
        case "message_start" | "message_delta":
            carrier: Final[_MessageUsage | None] = event.get("message") if event_type == "message_start" else event
        case _:
            return False
    usage: Final = carrier.get("usage") if carrier is not None else None
    return usage is not None and any(isinstance(value, int) and not isinstance(value, bool) for value in usage.values())


class RouteStreamingLogging(Protocol):
    def __call__(
        self,
        *,
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: dict,
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: list[bytes],
        end_time: datetime,
    ) -> Coroutine[None, None, None]: ...


@dataclass(frozen=True, slots=True)
class PassThroughStreamContext:
    passthrough_success_handler_obj: PassThroughEndpointLogging
    url_route: str
    start_time: datetime


class PassThroughStreamingHandler:
    @staticmethod
    def _stamp_first_chunk_if_needed(litellm_logging_obj: LiteLLMLoggingObj) -> None:
        if litellm_logging_obj.completion_start_time is None:
            litellm_logging_obj.update_completion_start_time(completion_start_time=datetime.now())

    @staticmethod
    async def schedule_stream_failure_logging(
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        request_body: dict[str, object],
        raw_bytes: Sequence[bytes],
        exception: Exception,
        stream_context: PassThroughStreamContext | None = None,
        relayed_to_client: bool | None = None,
    ) -> None:
        """`relayed_to_client` left out means the bytes handed over are the bytes the client received"""
        # the tinyfish poller writes the one authoritative row; a failure row here would collide on its request_id
        if endpoint_type == EndpointType.TINYFISH and sse_poller_spawned(litellm_logging_obj):
            return
        record_usage: Final = functools.partial(
            PassThroughStreamingHandler._record_partial_usage_for_failure,
            litellm_logging_obj=litellm_logging_obj,
            endpoint_type=endpoint_type,
            request_body=request_body,
            raw_bytes=raw_bytes,
            stream_context=stream_context,
            relayed_to_client=bool(raw_bytes) if relayed_to_client is None else relayed_to_client,
        )
        log_failure: Final = functools.partial(
            PassThroughStreamingHandler._enqueue_failure_dispatch,
            litellm_logging_obj,
            exception,
            traceback.format_exc(),
        )
        parked: Final = ParkedStreamFailure(record_usage=record_usage, log_failure=log_failure)
        if litellm_logging_obj.park_stream_failure(parked) is True:
            return
        await asyncify(record_usage)()
        litellm_logging_obj.record_attempt_failure(exception)
        log_failure()

    @staticmethod
    def _enqueue_failure_dispatch(
        litellm_logging_obj: LiteLLMLoggingObj, exception: Exception, traceback_text: str
    ) -> None:
        try:
            GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
                async_coroutine=litellm_logging_obj.dispatch_failure_handlers(
                    exception, traceback_text, prefer_async_handlers=True
                )
            )
        except Exception as e:
            verbose_proxy_logger.error("Error scheduling stream failure logging: %s", e)

    @staticmethod
    async def log_forwarded_stream_failure(
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        request_body: dict[str, object],  # mutable-ok: _record_partial_usage_for_failure takes the body as a dict
        raw_bytes: Sequence[bytes],
        exception: Exception,
        stream_context: PassThroughStreamContext,
        relayed_to_client: bool | None = None,
    ) -> None:
        """`relayed_to_client` left out means the bytes handed over are the bytes the client received"""
        await asyncify(PassThroughStreamingHandler._record_partial_usage_for_failure)(
            litellm_logging_obj=litellm_logging_obj,
            endpoint_type=endpoint_type,
            request_body=request_body,
            raw_bytes=raw_bytes,
            stream_context=stream_context,
            relayed_to_client=bool(raw_bytes) if relayed_to_client is None else relayed_to_client,
        )
        await litellm_logging_obj.log_forwarded_stream_failure(exception)

    @staticmethod
    def anthropic_stream_ending_failure(forwarded_failure: object, raw_bytes: Sequence[bytes]) -> Exception | None:
        """The failure an Anthropic stream's end logs for the failure its router forwarded on an `event: error` frame.
        The stream's last whole frame decides, as it decides the spend row's mark: a stream that went past the frame,
        or whose error frame is not whole, logs its success, and a stream that ends on an error frame logs the failure
        of that frame."""
        if not isinstance(forwarded_failure, Exception):
            return None
        error_ending: Final = PassThroughStreamingHandler._anthropic_error_ending(b"".join(raw_bytes))
        if error_ending is None:
            return None
        if anthropic_error_frame_of(forwarded_failure) == error_ending:
            return forwarded_failure
        forwarded_model: Final = getattr(forwarded_failure, "model", None)
        forwarded_provider: Final = getattr(forwarded_failure, "llm_provider", None)
        return anthropic_error_frame_exception(
            *error_ending,
            forwarded_model if isinstance(forwarded_model, str) else "",
            llm_provider=forwarded_provider if isinstance(forwarded_provider, str) else None,
        )

    @staticmethod
    def _stream_ending_failure(
        endpoint_type: EndpointType, forwarded_failure: object, raw_bytes: Sequence[bytes]
    ) -> Exception | None:
        """The failure a stream's end logs for the failure forwarded to it. The last-frame decision reads Anthropic
        `event: error` frames, so it decides only an Anthropic stream; any other stream logs the forwarded failure."""
        if endpoint_type != EndpointType.ANTHROPIC:
            return forwarded_failure if isinstance(forwarded_failure, Exception) else None
        return PassThroughStreamingHandler.anthropic_stream_ending_failure(forwarded_failure, raw_bytes)

    @staticmethod
    def _enqueue_end_of_stream_logging(
        litellm_logging_obj: LiteLLMLoggingObj,
        stream: int | None,
        forwarded_failure: Exception | None,
        build_failure_logging: Callable[[Exception], Coroutine[None, None, None]],
        build_success_logging: Callable[[], Coroutine[None, None, None]],
    ) -> None:
        end_of_stream_logging: Final = (
            build_failure_logging(forwarded_failure)
            if isinstance(forwarded_failure, Exception)
            else build_success_logging()
        )
        try:
            GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(async_coroutine=end_of_stream_logging)
        except Exception as e:
            litellm_logging_obj.clear_stream_body(stream)
            verbose_proxy_logger.error("Error scheduling chunk_processor logging: %s", e)
            return
        litellm_logging_obj.mark_stream_success_log_scheduled(stream)
        if not isinstance(forwarded_failure, Exception):
            bind_budget_reservation_to_callbacks(litellm_logging_obj.litellm_params)

    @staticmethod
    def _record_unpriced_partial_usage(
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        model_name: str,
        raw_bytes: Sequence[bytes],
        url_route: str,
    ) -> None:
        """The usage a failed stream reported, for a stream its handler could not price, so the failure row bills
        those tokens at an unknown cost instead of dropping them."""
        try:
            partial_response: Final = PassThroughStreamingHandler._assemble_partial_stream(
                litellm_logging_obj=litellm_logging_obj,
                endpoint_type=endpoint_type,
                model_name=model_name,
                raw_bytes=raw_bytes,
                url_route=url_route,
            )
        except Exception as e:  # noqa: BLE001  # a recovery error must not skip the failure log or mask its exception
            verbose_proxy_logger.warning(
                "Could not recover the partial usage of a failed %s pass-through stream: %s", endpoint_type.value, e
            )
            return
        usage: Final = getattr(partial_response, "usage", None)
        if isinstance(usage, Usage):
            litellm_logging_obj.record_partial_usage_for_failure(usage=usage, response_cost=None)

    @staticmethod
    def _assemble_partial_stream(
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        model_name: str,
        raw_bytes: Sequence[bytes],
        url_route: str,
    ) -> ModelResponse | TextCompletionResponse | None:
        all_chunks: Final = PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes)
        match endpoint_type:
            case EndpointType.VERTEX_AI:
                return VertexPassthroughLoggingHandler._build_complete_streaming_response(  # pyright: ignore[reportPrivateUsage]  # the assembly the priced handler runs
                    all_chunks=all_chunks,
                    litellm_logging_obj=litellm_logging_obj,
                    model=VertexPassthroughLoggingHandler.extract_model_from_url(url_route),
                    url_route=url_route,
                )
            case EndpointType.GEMINI:
                return GeminiPassthroughLoggingHandler._build_complete_streaming_response(  # pyright: ignore[reportPrivateUsage]  # the assembly the priced handler runs
                    all_chunks=all_chunks,
                    litellm_logging_obj=litellm_logging_obj,
                    model=GeminiPassthroughLoggingHandler.extract_model_from_url(url_route),
                    url_route=url_route,
                )
            case EndpointType.OPENAI if not OpenAIPassthroughLoggingHandler.is_openai_responses_route(url_route):
                return OpenAIPassthroughLoggingHandler()._build_complete_streaming_response(  # pyright: ignore[reportPrivateUsage]  # the assembly the priced handler runs
                    all_chunks=all_chunks,
                    litellm_logging_obj=litellm_logging_obj,
                    model=model_name,
                )
            case _:
                return None

    @staticmethod
    def _record_partial_usage_for_failure(
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        request_body: dict[str, object],
        raw_bytes: Sequence[bytes],
        stream_context: PassThroughStreamContext | None,
        relayed_to_client: bool,
    ) -> None:
        if endpoint_type == EndpointType.ANTHROPIC:
            AnthropicPassthroughLoggingHandler.record_partial_usage_for_failure(
                litellm_logging_obj=litellm_logging_obj,
                request_body=request_body,
                all_chunks=PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes),
                relayed_to_client=relayed_to_client,
            )
            return
        if stream_context is None or not raw_bytes:
            return
        try:
            partial_response, kwargs = PassThroughStreamingHandler._build_passthrough_logging_result(
                litellm_logging_obj=litellm_logging_obj,
                passthrough_success_handler_obj=stream_context.passthrough_success_handler_obj,
                url_route=stream_context.url_route,
                request_body=request_body,
                endpoint_type=endpoint_type,
                start_time=stream_context.start_time,
                raw_bytes=raw_bytes,
                end_time=datetime.now(timezone.utc),
                model=None,
            )
        except Exception as e:
            verbose_proxy_logger.warning(
                "Could not price the partial usage of a failed %s pass-through stream: %s", endpoint_type.value, e
            )
        else:
            usage: Final = getattr(partial_response, "usage", None)
            if isinstance(usage, Usage):
                response_cost: Final = kwargs.get("response_cost")
                litellm_logging_obj.record_partial_usage_for_failure(
                    usage=usage,
                    response_cost=float(response_cost) if isinstance(response_cost, (int, float)) else None,
                )
                return
        PassThroughStreamingHandler._record_unpriced_partial_usage(
            litellm_logging_obj=litellm_logging_obj,
            endpoint_type=endpoint_type,
            model_name=str(request_body.get("model", "gpt-4o")),
            raw_bytes=raw_bytes,
            url_route=stream_context.url_route,
        )

    @staticmethod
    def _contains_billable_message_frame(frames: bytes) -> bool:
        return any(_billable_message_data(line[5:]) for line in frames.splitlines() if line.startswith(b"data:"))

    @staticmethod
    def _stream_chunk_appender(
        append: Callable[[bytes], None], logging_obj: LiteLLMLoggingObj, stream: int | None
    ) -> Callable[[bytes], None]:
        if stream is None or stream == 1:
            return append
        pending: bytes | None = b""  # rebind-ok: retain an incomplete SSE frame until a billable frame arrives

        def append_and_read_frame(chunk: bytes) -> None:
            nonlocal pending
            append(chunk)
            if pending is None:
                return
            buffered: Final = pending + chunk
            blank_line: Final = _last_sse_blank_line(buffered)
            if blank_line < 0:
                pending = buffered  # rebind-ok: carry the partial frame into the next transport read
                return
            frame_end: Final = blank_line + 2
            if PassThroughStreamingHandler._contains_billable_message_frame(buffered[:frame_end]):
                logging_obj.mark_stream_body_started(stream)
                pending = None  # rebind-ok: the stream owns the bill, no further parsing
            else:
                pending = buffered[frame_end:]  # rebind-ok: discard only the complete frames already read

        return append_and_read_frame

    @staticmethod
    def _left_usage_to_replacement(
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        request_body: dict[str, object],  # mutable-ok: passed on to _record_partial_usage_for_failure
        raw_bytes: Sequence[bytes],
        status_code: int,
        stream_context: PassThroughStreamContext,
        relayed_to_client: bool,
    ) -> bool:
        """Whether the router closed this stream to replace its attempt. Its usage so far is then recorded for the
        replacement to carry onto the attempt's own spend row, in place of this stream's own log."""
        if litellm_logging_obj.is_closing_replaced_stream_attempt() is not True or status_code >= 400:
            return False
        PassThroughStreamingHandler._record_partial_usage_for_failure(
            litellm_logging_obj=litellm_logging_obj,
            endpoint_type=endpoint_type,
            request_body=request_body,
            raw_bytes=raw_bytes,
            stream_context=stream_context,
            relayed_to_client=relayed_to_client,
        )
        return True

    @staticmethod
    async def chunk_processor(
        response: httpx.Response,
        request_body: dict | None,
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        start_time: datetime,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        route_streaming_logging: RouteStreamingLogging | None = None,
    ):
        resolved_route_streaming_logging: Final[RouteStreamingLogging] = (
            route_streaming_logging or PassThroughStreamingHandler.route_streaming_logging_to_handler
        )
        raw_bytes: Final[list[bytes]] = []
        resolved_request_body: Final[dict[str, object]] = request_body or {}
        stream: Final = (
            litellm_logging_obj.open_stream()
            if getattr(litellm_logging_obj, "on_detached_stream_failure", None) is not None
            and endpoint_type == EndpointType.ANTHROPIC
            and response.status_code < 400
            else None
        )
        append_chunk: Final = PassThroughStreamingHandler._stream_chunk_appender(
            raw_bytes.append, litellm_logging_obj, stream
        )

        def _build_logging_coroutine() -> Coroutine[None, None, None]:
            return resolved_route_streaming_logging(
                litellm_logging_obj=litellm_logging_obj,
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                url_route=url_route,
                request_body=resolved_request_body,
                endpoint_type=endpoint_type,
                start_time=start_time,
                raw_bytes=raw_bytes,
                end_time=datetime.now(),
            )

        def _build_forwarded_failure_logging(exception: Exception) -> Coroutine[None, None, None]:
            return PassThroughStreamingHandler.log_forwarded_stream_failure(
                litellm_logging_obj=litellm_logging_obj,
                endpoint_type=endpoint_type,
                request_body=resolved_request_body,
                raw_bytes=raw_bytes,
                exception=exception,
                stream_context=PassThroughStreamContext(
                    passthrough_success_handler_obj=passthrough_success_handler_obj,
                    url_route=url_route,
                    start_time=start_time,
                ),
                relayed_to_client=relayed_to_client,
            )

        logging_scheduled = False
        relayed_to_client = False  # rebind-ok: a failure bills by whether any byte reached the client
        model_name: Final = PassThroughStreamingHandler._extract_model_for_cost_injection(
            request_body=request_body,
            url_route=url_route,
            endpoint_type=endpoint_type,
            litellm_logging_obj=litellm_logging_obj,
        )

        # Resolve once per stream rather than re-reading the global +
        # re-branching on every chunk. ``include_cost_in_streaming_usage`` is
        # set at config load and stable for the process, matching how the
        # proxy-level streaming fast path resolves it.
        cost_injection_active: Final = (
            bool(getattr(litellm, "include_cost_in_streaming_usage", False))
            and bool(model_name)
            and (
                endpoint_type in (EndpointType.ANTHROPIC, EndpointType.OPENAI)
                or (
                    endpoint_type == EndpointType.VERTEX_AI
                    and ("streamRawPredict" in url_route or "rawPredict" in url_route)
                )
            )
        )
        # TinyFish SSE bills via a detached poller spawned on the first run_id frame, so disconnects can't lose the charge
        tinyfish_scan_active = endpoint_type == EndpointType.TINYFISH  # rebind-ok: scan stops once the poller spawns
        tinyfish_pending = b""  # rebind-ok: SSE frame reassembly buffer across transport chunks
        try:
            if not cost_injection_active:
                # Hot path: just buffer for end-of-stream logging and forward.
                async for chunk in response.aiter_bytes():
                    append_chunk(chunk)
                    PassThroughStreamingHandler._stamp_first_chunk_if_needed(litellm_logging_obj)
                    if tinyfish_scan_active:
                        complete_frames, tinyfish_pending = split_complete_sse_frames(tinyfish_pending + chunk)
                        run_id = run_id_from_sse_frames(complete_frames) if b"run_id" in complete_frames else None
                        if run_id:
                            TinyFishPassthroughLoggingHandler.start_sse_run_billing(
                                run_id=run_id,
                                litellm_logging_obj=litellm_logging_obj,
                                start_time=start_time,
                            )
                            tinyfish_scan_active = False
                    relayed_to_client = True
                    yield chunk
            else:
                # ``cost_injection_active`` already requires ``model_name`` to
                # be truthy; pin to a typed local so mypy narrows ``Optional[str]``
                # -> ``str`` for the per-chunk call site.
                assert model_name is not None
                resolved_model_name: Final[str] = model_name
                pending = b""
                async for chunk in response.aiter_bytes():
                    append_chunk(chunk)
                    PassThroughStreamingHandler._stamp_first_chunk_if_needed(litellm_logging_obj)
                    complete_frames, pending = split_complete_sse_frames(pending + chunk)
                    if complete_frames:
                        relayed_to_client = True
                        yield ProxyBaseLLMRequestProcessing.process_chunk_with_cost_injection(
                            complete_frames, resolved_model_name, litellm_logging_obj
                        )
                if pending:
                    relayed_to_client = True
                    yield pending
            # Stream completed cleanly.  When the proxy armed deferred
            # dispatch (post-call guardrails active), park the logging
            # coroutine on logging_obj instead of enqueueing now, so
            # ProxyLogging._fire_deferred_stream_logging fires it after
            # guardrail end-of-stream blocks populate guardrail_information.
            # Disconnect paths skip this and fall through to the immediate
            # enqueue in ``finally`` to keep partial billing (LIT-2642);
            # upstream exceptions log a failure instead (LIT-3798).
            if (
                getattr(litellm_logging_obj, "_on_deferred_stream_complete", None) is not None
                and PassThroughStreamingHandler._stream_ending_failure(
                    endpoint_type, getattr(litellm_logging_obj, "_forwarded_stream_failure", None), raw_bytes
                )
                is None
                and raw_bytes
                and response.status_code < 400
            ):
                litellm_logging_obj.take_forwarded_stream_failure()
                logging_scheduled = True
                bind_budget_reservation_to_callbacks(litellm_logging_obj.litellm_params)
                litellm_logging_obj._deferred_stream_complete_args = (_build_logging_coroutine(),)
                litellm_logging_obj.mark_stream_success_log_scheduled(stream)
        except Exception as e:
            litellm_logging_obj.clear_stream_body(stream)
            verbose_proxy_logger.error("Error in chunk_processor: %s", e)
            if response.status_code < 400:
                logging_scheduled = True
                await PassThroughStreamingHandler.schedule_stream_failure_logging(
                    litellm_logging_obj=litellm_logging_obj,
                    endpoint_type=endpoint_type,
                    request_body=resolved_request_body,
                    raw_bytes=raw_bytes,
                    exception=e,
                    relayed_to_client=relayed_to_client,
                    stream_context=PassThroughStreamContext(
                        passthrough_success_handler_obj=passthrough_success_handler_obj,
                        url_route=url_route,
                        start_time=start_time,
                    ),
                )
            raise
        finally:
            # GeneratorExit (raised on client disconnect) is not caught by
            # `except Exception`; the finally block ensures partial usage
            # still gets logged for spend tracking. See LIT-2642.
            # Upstream 4xx/5xx responses are already logged as a failure by
            # the caller before this generator starts (see
            # _log_passthrough_upstream_failure); logging them again here as
            # a success would double-log the same request.
            superseded: Final = stream is not None and litellm_logging_obj.stream_success_log_superseded(stream)
            left_to_replacement: Final = (
                not logging_scheduled
                and PassThroughStreamingHandler._left_usage_to_replacement(
                    litellm_logging_obj=litellm_logging_obj,
                    endpoint_type=endpoint_type,
                    request_body=resolved_request_body,
                    raw_bytes=raw_bytes,
                    status_code=response.status_code,
                    stream_context=PassThroughStreamContext(
                        passthrough_success_handler_obj=passthrough_success_handler_obj,
                        url_route=url_route,
                        start_time=start_time,
                    ),
                    relayed_to_client=relayed_to_client,
                )
            )
            if (
                not (logging_scheduled or left_to_replacement)
                and raw_bytes
                and response.status_code < 400
                and not superseded
            ):
                logging_scheduled = True
                PassThroughStreamingHandler._enqueue_end_of_stream_logging(
                    litellm_logging_obj=litellm_logging_obj,
                    stream=stream,
                    forwarded_failure=PassThroughStreamingHandler._stream_ending_failure(
                        endpoint_type, litellm_logging_obj.take_forwarded_stream_failure(), raw_bytes
                    ),
                    build_failure_logging=_build_forwarded_failure_logging,
                    build_success_logging=_build_logging_coroutine,
                )

    @staticmethod
    async def route_streaming_logging_to_handler(
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: dict,
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: Sequence[bytes],
        end_time: datetime,
        model: str | None = None,
    ):
        """
        Route the logging for the collected chunks to the appropriate handler

        Supported endpoint types:
        - Anthropic
        - Vertex AI
        - OpenAI
        """
        from litellm.llms.anthropic.pass_through.messages.streaming_iterator import (
            is_message_stop_chunk,  # pyright: ignore[reportPrivateUsage]  # both native stream paths share terminal-event detection
            is_provider_error_chunk,  # pyright: ignore[reportPrivateUsage]  # provider errors must not become cache evidence
        )

        # Transport reads can split event names and JSON payloads. Recognize terminal
        # events only after the shared SSE framer has reassembled the collected bytes.
        stream_bytes: Final = b"".join(raw_bytes) if endpoint_type == EndpointType.ANTHROPIC else b""
        complete_frames, incomplete_tail = split_complete_sse_frames(stream_bytes)
        litellm_logging_obj.model_call_details[  # rebind-ok: stamp evidence on the per-request state read by callbacks
            "prompt_cache_response_complete"
        ] = (
            endpoint_type == EndpointType.ANTHROPIC
            and not incomplete_tail.strip()
            and is_message_stop_chunk(complete_frames)
            and not is_provider_error_chunk(complete_frames)
        )
        if (
            endpoint_type == EndpointType.ANTHROPIC
            and getattr(litellm_logging_obj, "on_detached_stream_failure", None) is not None
        ):
            error_ending: Final = PassThroughStreamingHandler._anthropic_error_ending(stream_bytes)
            if error_ending is not None:
                PassThroughStreamingHandler._mark_stream_failure(litellm_logging_obj, error_ending)
        try:
            # TinyFish billing is owned by the detached poller; the $0 fallback below is only for streams with no run_id
            if endpoint_type == EndpointType.TINYFISH:
                if sse_poller_spawned(litellm_logging_obj):
                    return
                late_run_id: Final = run_id_from_sse_frames(b"".join(raw_bytes))
                if late_run_id:
                    # the run_id arrived in an unterminated frame; poll to terminal instead of mispricing a RUNNING run
                    TinyFishPassthroughLoggingHandler.start_sse_run_billing(
                        run_id=late_run_id,
                        litellm_logging_obj=litellm_logging_obj,
                        start_time=start_time,
                    )
                    return
                tinyfish_payload: Final = (
                    await TinyFishPassthroughLoggingHandler.handle_logging_tinyfish_collected_chunks(
                        litellm_logging_obj=litellm_logging_obj,
                        url_route=url_route,
                        start_time=start_time,
                        all_chunks=PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes),
                        end_time=end_time,
                    )
                )
                await litellm_logging_obj.dispatch_success_handlers(
                    result=tinyfish_payload["result"],
                    start_time=start_time,
                    end_time=end_time,
                    cache_hit=litellm_logging_obj.model_call_details.get("cache_hit") is True,
                    prefer_async_handlers=True,
                    **tinyfish_payload["kwargs"],
                )
                return
            (
                standard_logging_response_object,
                kwargs,
            ) = await asyncify(PassThroughStreamingHandler._build_passthrough_logging_result)(
                litellm_logging_obj=litellm_logging_obj,
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                url_route=url_route,
                request_body=request_body,
                endpoint_type=endpoint_type,
                start_time=start_time,
                raw_bytes=raw_bytes,
                end_time=end_time,
                model=model,
            )
            # Always reached from an async context (anthropic_messages,
            # google_genai, and proxy pass-through stream tasks). prefer_async_handlers
            # keeps async-only loggers running even when call_type isn't pass_through
            # and litellm_params lacks an async flag (e.g. aanthropic_messages).
            await litellm_logging_obj.dispatch_success_handlers(
                result=standard_logging_response_object,
                start_time=start_time,
                end_time=end_time,
                cache_hit=litellm_logging_obj.model_call_details.get("cache_hit") is True,
                prefer_async_handlers=True,
                **kwargs,
            )
        except Exception as e:
            verbose_proxy_logger.error("Error in _route_streaming_logging_to_handler: %s", e)

    _route_streaming_logging_to_handler = route_streaming_logging_to_handler

    @staticmethod
    def _anthropic_error_ending(stream: bytes) -> tuple[str, str, int] | None:
        """The ``(error_type, message, status_code)`` of an Anthropic stream whose last whole frame is an
        ``event: error`` frame, or None. The last whole frame is the one the stream's last blank line closes; a partial
        frame after it is not whole. A blank line is any pair of SSE line breaks, mixed endings included, so the
        stream is read here and not through ``split_complete_sse_frames``, which knows only unmixed blank lines. The
        frame is found by offset, so the stream is read in place."""
        from litellm.llms.anthropic.pass_through.messages.streaming_iterator import parse_anthropic_error_event

        closing_blank_line: Final = _last_sse_blank_line(stream)
        if closing_blank_line < 0:
            return None
        frame_end: Final = next(
            (end for end in range(closing_blank_line, 0, -1) if stream[end - 1] not in _SSE_LINE_BREAKS), 0
        )
        frame_start: Final = max(
            (
                found + len(blank_line)
                for blank_line in _SSE_BLANK_LINES
                if (found := stream.rfind(blank_line, 0, frame_end)) >= 0
            ),
            default=0,
        )
        return parse_anthropic_error_event(stream[frame_start:frame_end])

    @staticmethod
    def _mark_stream_failure(litellm_logging_obj: LiteLLMLoggingObj, error_ending: tuple[str, str, int]) -> None:
        """Before the base route's own end-of-stream logging runs, mark the request's spend row a failure under the
        frame's status, in the one metadata bucket the spend log reads (``litellm_metadata`` when it carries fields,
        else ``metadata``). The base success path then bills and settles the stream unchanged, under this status; the
        row's ``error_code`` is the frame's HTTP status and its ``error_class`` is the frame's own error type. A mark
        the spend log would not read is no mark at all, so an empty metadata leaves the stream unmarked. The frame's
        message is a provider string, so it goes, as the provider sent it, through the same spend-log sanitizing and
        traceback suppression the proxy's own failure writer applies before storing one."""
        from litellm.proxy.spend_tracking.spend_tracking_utils import spend_log_frame_error_information

        llm_provider: Final = litellm_logging_obj.model_call_details.get("custom_llm_provider")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # Logging.model_call_details is an untyped request dict
        error_information: Final = spend_log_frame_error_information(
            error_ending, llm_provider=llm_provider if isinstance(llm_provider, str) else ""
        )
        litellm_params: Final = litellm_logging_obj.model_call_details.get("litellm_params")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # Logging.model_call_details is an untyped request dict
        if not isinstance(litellm_params, Mapping):
            return
        for name in ("litellm_metadata", "metadata"):
            bucket = litellm_params.get(name)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the untyped request buckets, scanned in the spend log's own order
            if isinstance(bucket, dict) and bucket:
                bucket["status"] = "failure"
                bucket["error_information"] = error_information
                return

    @staticmethod
    def _build_passthrough_logging_result(
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: dict,
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: Sequence[bytes],
        end_time: datetime,
        model: str | None,
    ) -> tuple[PassThroughEndpointLoggingResultValues, dict]:
        """
        Synchronous, CPU-bound reconstruction of the standard logging payload
        from collected raw SSE bytes. Extracted from
        _route_streaming_logging_to_handler so the per-endpoint dispatch can
        be unit-tested in isolation. The async callers run it in a worker
        thread so the token counts inside stay off the event loop.
        """
        all_chunks: Final = PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes)
        standard_logging_response_object: PassThroughEndpointLoggingResultValues | None = None
        kwargs: dict = {}
        if endpoint_type == EndpointType.ANTHROPIC:
            anthropic_passthrough_logging_handler_result: Final = (
                AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(
                    litellm_logging_obj=litellm_logging_obj,
                    passthrough_success_handler_obj=passthrough_success_handler_obj,
                    url_route=url_route,
                    request_body=request_body,
                    endpoint_type=endpoint_type,
                    start_time=start_time,
                    all_chunks=all_chunks,
                    end_time=end_time,
                )
            )
            standard_logging_response_object = anthropic_passthrough_logging_handler_result["result"]
            kwargs = anthropic_passthrough_logging_handler_result["kwargs"]
        elif endpoint_type == EndpointType.VERTEX_AI:
            vertex_passthrough_logging_handler_result: Final = (
                VertexPassthroughLoggingHandler.handle_logging_vertex_collected_chunks(
                    litellm_logging_obj=litellm_logging_obj,
                    passthrough_success_handler_obj=passthrough_success_handler_obj,
                    url_route=url_route,
                    request_body=request_body,
                    endpoint_type=endpoint_type,
                    start_time=start_time,
                    all_chunks=all_chunks,
                    end_time=end_time,
                    model=model,
                )
            )
            standard_logging_response_object = vertex_passthrough_logging_handler_result["result"]
            kwargs = vertex_passthrough_logging_handler_result["kwargs"]
        elif endpoint_type == EndpointType.GEMINI:
            gemini_passthrough_logging_handler_result: Final = (
                GeminiPassthroughLoggingHandler._handle_logging_gemini_collected_chunks(  # pyright: ignore[reportPrivateUsage]  # mirrors sibling handler dispatch
                    litellm_logging_obj=litellm_logging_obj,
                    passthrough_success_handler_obj=passthrough_success_handler_obj,
                    url_route=url_route,
                    request_body=request_body,
                    endpoint_type=endpoint_type,
                    start_time=start_time,
                    all_chunks=all_chunks,
                    end_time=end_time,
                    model=model,
                )
            )
            standard_logging_response_object = (  # rebind-ok: branch bind in shared if/elif dispatch
                gemini_passthrough_logging_handler_result["result"]
            )
            kwargs = (  # rebind-ok: branch bind in shared if/elif dispatch
                gemini_passthrough_logging_handler_result["kwargs"]
            )
        elif endpoint_type == EndpointType.OPENAI:
            openai_passthrough_logging_handler_result: Final = (
                OpenAIPassthroughLoggingHandler.handle_logging_openai_collected_chunks(
                    litellm_logging_obj=litellm_logging_obj,
                    passthrough_success_handler_obj=passthrough_success_handler_obj,
                    url_route=url_route,
                    request_body=request_body,
                    endpoint_type=endpoint_type,
                    start_time=start_time,
                    all_chunks=all_chunks,
                    end_time=end_time,
                )
            )
            standard_logging_response_object = openai_passthrough_logging_handler_result["result"]
            kwargs = openai_passthrough_logging_handler_result["kwargs"]

        if standard_logging_response_object is None:
            standard_logging_response_object = StandardPassThroughResponseObject(
                response=f"cannot parse chunks to standard response object. Chunks={all_chunks}"
            )
        return standard_logging_response_object, kwargs

    @staticmethod
    def _extract_model_for_cost_injection(
        request_body: dict | None,
        url_route: str,
        endpoint_type: EndpointType,
        litellm_logging_obj: LiteLLMLoggingObj,
    ) -> str | None:
        """
        Extract model name for cost injection from various sources.
        """
        # Try to get model from request body
        if request_body:
            model = request_body.get("model")
            if model:
                return model

        # Try to get model from logging object
        if hasattr(litellm_logging_obj, "model_call_details"):
            model = litellm_logging_obj.model_call_details.get("model")
            if model:
                return model

        # For Vertex AI, try to extract from URL
        if endpoint_type == EndpointType.VERTEX_AI:
            model = VertexPassthroughLoggingHandler.extract_model_from_url(url_route)
            if model and model != "unknown":
                return model

        return None

    @staticmethod
    def _convert_raw_bytes_to_str_lines(raw_bytes: Sequence[bytes]) -> list[str]:
        """
        Converts a list of raw bytes into a list of string lines, similar to aiter_lines()

        Args:
            raw_bytes: List of bytes chunks from aiter.bytes()

        Returns:
            List of string lines, with each line being a complete data: {} chunk
        """
        # errors="replace" so a stream cut mid-multibyte-sequence (client disconnect)
        # still decodes and logs the usage events already received, instead of raising
        # and dropping the whole request from SpendLogs
        combined_str: Final = b"".join(raw_bytes).decode("utf-8", errors="replace")

        # Split by newlines and filter out empty lines
        lines: Final = [line.strip() for line in combined_str.split("\n") if line.strip()]

        return lines
