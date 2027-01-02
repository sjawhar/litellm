"""Regression tests for PassThroughStreamingHandler.chunk_processor."""

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx

import litellm
import litellm.proxy.pass_through_endpoints.llm_provider_handlers.tinyfish_passthrough_logging_handler as tinyfish_handler_module
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import (
    Logging as LiteLLMLoggingObj,
    StandardLoggingPayloadSetup,
    failed_attempts_spend,
)
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.anthropic.common_utils import anthropic_error_frame_exception, anthropic_error_frame_of
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.hooks.proxy_track_cost_callback import _failed_attempt_row, _ProxyDBLogger
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.tinyfish_passthrough_logging_handler import (
    mark_sse_poller_spawned,
    sse_poller_spawned,
)
from litellm.proxy.pass_through_endpoints.streaming_handler import (
    PassThroughStreamingHandler,
)
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging
from litellm.proxy.utils import ProxyLogging
from litellm.router import Router
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType


def _make_streaming_response(chunks):
    mock = MagicMock(spec=httpx.Response)
    mock.status_code = 200

    async def _aiter_bytes():
        for c in chunks:
            yield c

    mock.aiter_bytes = _aiter_bytes
    return mock


def _unarmed_logging_obj():
    """Real Logging objects only carry _on_deferred_stream_complete when the
    proxy arms deferred dispatch; a bare MagicMock's auto-attribute is truthy
    and would spuriously trigger the deferral branch."""
    obj = MagicMock()
    obj._on_deferred_stream_complete = None
    obj.on_detached_stream_failure = None
    return obj


@pytest.mark.asyncio
async def test_chunk_processor_logs_on_normal_completion():
    chunks = [b"chunk-1", b"chunk-2", b"chunk-3"]
    response = _make_streaming_response(chunks)

    mock_logging_obj = _unarmed_logging_obj()
    mock_passthrough_handler = MagicMock()

    with patch.object(
        PassThroughStreamingHandler,
        "route_streaming_logging_to_handler",
        new=AsyncMock(),
    ) as mock_route:
        received = []
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "claude-3-haiku"},
            litellm_logging_obj=mock_logging_obj,
            endpoint_type=EndpointType.GENERIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=mock_passthrough_handler,
            url_route="/bedrock/model/claude/invoke-with-response-stream",
        ):
            received.append(chunk)

        await asyncio.sleep(0)

    assert received == chunks
    mock_route.assert_called_once()
    call_kwargs = mock_route.call_args.kwargs
    assert call_kwargs["raw_bytes"] == chunks


@pytest.mark.asyncio
async def test_chunk_processor_logs_on_client_disconnect():
    chunks = [b"event-1", b"event-2", b"event-3"]
    response = _make_streaming_response(chunks)

    mock_logging_obj = _unarmed_logging_obj()
    mock_passthrough_handler = MagicMock()

    with patch.object(
        PassThroughStreamingHandler,
        "route_streaming_logging_to_handler",
        new=AsyncMock(),
    ) as mock_route:
        gen = PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "claude-3-haiku"},
            litellm_logging_obj=mock_logging_obj,
            endpoint_type=EndpointType.GENERIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=mock_passthrough_handler,
            url_route="/bedrock/model/claude/invoke-with-response-stream",
        )

        first = await gen.__anext__()
        await gen.aclose()

        await asyncio.sleep(0)

    assert first == chunks[0]
    mock_route.assert_called_once()
    call_kwargs = mock_route.call_args.kwargs
    assert call_kwargs["raw_bytes"] == [chunks[0]]


@pytest.mark.asyncio
async def test_chunk_processor_does_not_schedule_success_logging_for_upstream_error():
    """A 4xx/5xx upstream response is already logged as a failure by the caller
    before this generator starts; scheduling success logging here too would
    double-log the same request in SpendLogs."""
    chunks = [b'{"error": "denied"}']
    response = _make_streaming_response(chunks)
    response.status_code = 403

    mock_logging_obj = _unarmed_logging_obj()
    mock_passthrough_handler = MagicMock()

    with patch.object(
        PassThroughStreamingHandler,
        "route_streaming_logging_to_handler",
        new=AsyncMock(),
    ) as mock_route:
        received = []
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "claude-3-haiku"},
            litellm_logging_obj=mock_logging_obj,
            endpoint_type=EndpointType.GENERIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=mock_passthrough_handler,
            url_route="/bedrock/model/claude/invoke-with-response-stream",
        ):
            received.append(chunk)

        await asyncio.sleep(0)

    assert received == chunks
    mock_route.assert_not_called()


@pytest.mark.asyncio
async def test_chunk_processor_does_not_schedule_logging_when_no_chunks():
    response = _make_streaming_response([])

    mock_logging_obj = _unarmed_logging_obj()
    mock_passthrough_handler = MagicMock()

    with patch.object(
        PassThroughStreamingHandler,
        "route_streaming_logging_to_handler",
        new=AsyncMock(),
    ) as mock_route:
        received = []
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "claude-3-haiku"},
            litellm_logging_obj=mock_logging_obj,
            endpoint_type=EndpointType.GENERIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=mock_passthrough_handler,
            url_route="/bedrock/model/claude/invoke-with-response-stream",
        ):
            received.append(chunk)

    assert received == []
    mock_route.assert_not_called()


@pytest.mark.asyncio
async def test_chunk_processor_routes_logging_through_logging_worker():
    """The spend-log coroutine must be handed to the durable logging worker, which
    keeps a strong reference and drains on shutdown, instead of a bare
    asyncio.create_task that the event loop only weak-references and can drop
    under GC/load, silently losing the SpendLogs row for a successful call."""
    chunks = [b"chunk-1", b"chunk-2"]
    response = _make_streaming_response(chunks)

    enqueued = []

    def _capture(async_coroutine):
        enqueued.append(async_coroutine)
        async_coroutine.close()

    with (
        patch.object(
            PassThroughStreamingHandler,
            "route_streaming_logging_to_handler",
            new=AsyncMock(),
        ),
        patch.object(
            GLOBAL_LOGGING_WORKER,
            "ensure_initialized_and_enqueue",
            side_effect=_capture,
        ) as mock_enqueue,
    ):
        received = []
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "claude-3-haiku"},
            litellm_logging_obj=_unarmed_logging_obj(),
            endpoint_type=EndpointType.GENERIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/bedrock/model/claude/invoke-with-response-stream",
        ):
            received.append(chunk)

    assert received == chunks
    mock_enqueue.assert_called_once()
    assert asyncio.iscoroutine(enqueued[0])


@pytest.mark.asyncio
async def test_chunk_processor_routes_logging_through_logging_worker_on_disconnect():
    """Even when the client disconnects mid-stream, the partial-usage log must go
    through the durable logging worker rather than a droppable bare task."""
    chunks = [b"event-1", b"event-2", b"event-3"]
    response = _make_streaming_response(chunks)

    enqueued = []

    def _capture(async_coroutine):
        enqueued.append(async_coroutine)
        async_coroutine.close()

    with (
        patch.object(
            PassThroughStreamingHandler,
            "route_streaming_logging_to_handler",
            new=AsyncMock(),
        ),
        patch.object(
            GLOBAL_LOGGING_WORKER,
            "ensure_initialized_and_enqueue",
            side_effect=_capture,
        ) as mock_enqueue,
    ):
        gen = PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "claude-3-haiku"},
            litellm_logging_obj=_unarmed_logging_obj(),
            endpoint_type=EndpointType.GENERIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/bedrock/model/claude/invoke-with-response-stream",
        )
        await gen.__anext__()
        await gen.aclose()

    mock_enqueue.assert_called_once()
    assert asyncio.iscoroutine(enqueued[0])


def _logging_obj_with_write_once_cst():
    """Build a MagicMock that mirrors the real Logging behavior: update_completion_start_time
    latches self.completion_start_time so the write-once guard actually latches."""
    obj = _unarmed_logging_obj()
    obj.completion_start_time = None

    def _update(*, completion_start_time):
        obj.completion_start_time = completion_start_time

    obj.update_completion_start_time.side_effect = _update
    return obj


@pytest.mark.asyncio
async def test_chunk_processor_stamps_completion_start_time_on_first_chunk():
    """Regression: LIT-4185 — streaming pass-through must stamp completion_start_time on
    the first upstream chunk. Otherwise _success_handler_helper_fn falls back to
    completion_start_time = end_time, and Prometheus/OTEL/SpendLogs TTFT reads as
    total request duration (0 speedup)."""
    chunks = [b"chunk-1", b"chunk-2", b"chunk-3"]
    response = _make_streaming_response(chunks)

    mock_logging_obj = _logging_obj_with_write_once_cst()
    mock_passthrough_handler = MagicMock()

    with patch.object(
        PassThroughStreamingHandler,
        "route_streaming_logging_to_handler",
        new=AsyncMock(),
    ):
        received = []
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "claude-haiku-4-5"},
            litellm_logging_obj=mock_logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=mock_passthrough_handler,
            url_route="/v1/messages",
        ):
            received.append(chunk)

        await asyncio.sleep(0)

    assert received == chunks
    mock_logging_obj.update_completion_start_time.assert_called_once()
    stamped = mock_logging_obj.update_completion_start_time.call_args.kwargs["completion_start_time"]
    assert isinstance(stamped, datetime)


@pytest.mark.asyncio
async def test_chunk_processor_does_not_reset_completion_start_time_on_later_chunks():
    """The stamp must be write-once: reading it on chunk 2/3 must not overwrite a real TTFT
    from chunk 1 (which would collapse TTFT to time-to-last-chunk)."""
    chunks = [b"chunk-1", b"chunk-2", b"chunk-3"]
    response = _make_streaming_response(chunks)

    real_first = datetime(2020, 1, 1, 0, 0, 0)
    mock_logging_obj = _unarmed_logging_obj()
    # Simulate first-chunk stamp having already landed (e.g. under contention or a
    # prior wrapper that already set it): later chunks must be no-ops.
    mock_logging_obj.completion_start_time = real_first
    mock_passthrough_handler = MagicMock()

    with patch.object(
        PassThroughStreamingHandler,
        "route_streaming_logging_to_handler",
        new=AsyncMock(),
    ):
        async for _ in PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "claude-haiku-4-5"},
            litellm_logging_obj=mock_logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=mock_passthrough_handler,
            url_route="/v1/messages",
        ):
            pass

    mock_logging_obj.update_completion_start_time.assert_not_called()
    assert mock_logging_obj.completion_start_time == real_first


@pytest.mark.asyncio
async def test_chunk_processor_stamps_completion_start_time_on_cost_injection_path():
    """The cost-injection branch runs alongside a hot path; both must stamp TTFT."""
    import litellm as litellm_mod

    chunks = [b"event: message_start\ndata: {}\n\n"]
    response = _make_streaming_response(chunks)

    mock_logging_obj = _logging_obj_with_write_once_cst()
    mock_logging_obj.model_call_details = {"model": "claude-haiku-4-5"}
    mock_passthrough_handler = MagicMock()

    original = getattr(litellm_mod, "include_cost_in_streaming_usage", False)
    litellm_mod.include_cost_in_streaming_usage = True
    try:
        with patch.object(
            PassThroughStreamingHandler,
            "route_streaming_logging_to_handler",
            new=AsyncMock(),
        ):
            async for _ in PassThroughStreamingHandler.chunk_processor(
                response=response,
                request_body={"model": "claude-haiku-4-5"},
                litellm_logging_obj=mock_logging_obj,
                endpoint_type=EndpointType.ANTHROPIC,
                start_time=datetime.now(),
                passthrough_success_handler_obj=mock_passthrough_handler,
                url_route="/v1/messages",
            ):
                pass
    finally:
        litellm_mod.include_cost_in_streaming_usage = original

    mock_logging_obj.update_completion_start_time.assert_called_once()


def _openai_passthrough_stream_chunks():
    return [
        (
            b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk",'
            b'"choices":[{"index":0,"delta":{"content":"Hi"}}],"usage":null}\n\n'
        ),
        b": keepalive\n\n",
        (
            b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[],'
            b'"usage":{"prompt_tokens":11,"completion_tokens":4,"total_tokens":15,'
            b'"prompt_tokens_details":{"cached_tokens":0,"audio_tokens":0},'
            b'"completion_tokens_details":{"reasoning_tokens":0,"audio_tokens":0,'
            b'"accepted_prediction_tokens":0,"rejected_prediction_tokens":0}}}\n\n'
        ),
        b"data: [DONE]\n\n",
    ]


async def _collect_openai_passthrough_chunks(chunks, endpoint_type):
    response = _make_streaming_response(chunks)
    received = []
    async for chunk in PassThroughStreamingHandler.chunk_processor(
        response=response,
        request_body={"model": "gpt-4o-mini", "stream": True},
        litellm_logging_obj=_unarmed_logging_obj(),
        endpoint_type=endpoint_type,
        start_time=datetime.now(),
        passthrough_success_handler_obj=MagicMock(),
        url_route="/openai/v1/chat/completions",
        route_streaming_logging=AsyncMock(),
    ):
        received.append(chunk)
    await asyncio.sleep(0)
    return received


@pytest.mark.asyncio
async def test_chunk_processor_injects_cost_into_openai_passthrough_usage_frame(monkeypatch):
    """Regression: issue #36492 — with include_cost_in_streaming_usage on, the final
    OpenAI passthrough chat.completion.chunk usage frame must carry usage.cost, like
    every other streaming surface already does."""
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
    chunks = _openai_passthrough_stream_chunks()

    received = await _collect_openai_passthrough_chunks(chunks, EndpointType.OPENAI)

    assert received[0] == chunks[0]
    assert received[1] == chunks[1]
    assert received[3] == chunks[3]
    final_payload = json.loads(received[2].decode("utf-8").split("data:", 1)[1].strip())
    pricing = litellm.model_cost["gpt-4o-mini"]
    expected_cost = 11 * pricing["input_cost_per_token"] + 4 * pricing["output_cost_per_token"]
    assert final_payload["usage"]["cost"] == pytest.approx(expected_cost)
    assert final_payload["usage"]["cost"] > 0
    assert final_payload["usage"]["prompt_tokens"] == 11
    assert final_payload["usage"]["completion_tokens"] == 4
    assert final_payload["usage"]["total_tokens"] == 15


@pytest.mark.asyncio
async def test_chunk_processor_injects_cost_into_usage_frame_fragmented_across_chunks(monkeypatch):
    """Regression: an SSE usage frame split across transport chunks must still get
    cost injected once the frame completes, instead of passing through untouched."""
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
    whole = _openai_passthrough_stream_chunks()
    usage_frame = whole[2]
    split_at = len(usage_frame) // 2
    chunks = [whole[0], whole[1], usage_frame[:split_at], usage_frame[split_at:], whole[3]]

    received = await _collect_openai_passthrough_chunks(chunks, EndpointType.OPENAI)

    reassembled = b"".join(received).decode("utf-8")
    usage_lines = [ln for ln in reassembled.split("\n") if '"total_tokens"' in ln]
    assert len(usage_lines) == 1
    final_payload = json.loads(usage_lines[0].split("data:", 1)[1].strip())
    assert final_payload["usage"]["cost"] > 0
    assert final_payload["usage"]["prompt_tokens"] == 11
    assert reassembled.endswith("data: [DONE]\n\n")


@pytest.mark.asyncio
async def test_chunk_processor_streams_crlf_delimited_frames_live_and_injects_cost(monkeypatch):
    """Regression: CRLF-delimited SSE frames must flow as they complete instead of
    buffering until EOF, and the usage frame must still get cost injected."""
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
    chunks = [chunk.replace(b"\n\n", b"\r\n\r\n") for chunk in _openai_passthrough_stream_chunks()]

    received = await _collect_openai_passthrough_chunks(chunks, EndpointType.OPENAI)

    assert len(received) == len(chunks)
    assert received[0] == chunks[0]
    injected_usage_frame = received[2]
    assert injected_usage_frame.endswith(b"\r\n\r\n")
    assert b"\n" not in injected_usage_frame.replace(b"\r\n", b"")
    reassembled = b"".join(received).decode("utf-8")
    usage_lines = [ln for ln in reassembled.replace("\r\n", "\n").split("\n") if '"total_tokens"' in ln]
    assert len(usage_lines) == 1
    final_payload = json.loads(usage_lines[0].split("data:", 1)[1].strip())
    assert final_payload["usage"]["cost"] > 0


@pytest.mark.asyncio
async def test_chunk_processor_flag_off_leaves_openai_passthrough_stream_byte_identical(monkeypatch):
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", False)
    chunks = _openai_passthrough_stream_chunks()

    received = await _collect_openai_passthrough_chunks(chunks, EndpointType.OPENAI)

    assert received == chunks


@pytest.mark.asyncio
async def test_chunk_processor_flag_on_leaves_openai_frames_without_usage_untouched(monkeypatch):
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
    chunks = [
        (
            b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk",'
            b'"choices":[{"index":0,"delta":{"content":"Hi"}}],"usage":null}\n\n'
        ),
        b": keepalive\n\n",
        b"not json at all\n\n",
        b"data: [DONE]\n\n",
    ]

    received = await _collect_openai_passthrough_chunks(chunks, EndpointType.OPENAI)

    assert received == chunks


@pytest.mark.asyncio
async def test_chunk_processor_flag_on_leaves_generic_passthrough_untouched(monkeypatch):
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)
    chunks = _openai_passthrough_stream_chunks()

    received = await _collect_openai_passthrough_chunks(chunks, EndpointType.GENERIC)

    assert received == chunks


def test_convert_raw_bytes_survives_truncated_multibyte_sequence():
    """A stream cut mid-multibyte-sequence (client disconnect) must still decode
    via errors="replace" so the usage events already received are logged, instead
    of raising UnicodeDecodeError and dropping the whole request from SpendLogs."""
    # the 3-byte "☃" (E2 98 83) is cut after 2 bytes, leaving an invalid sequence
    # that strict utf-8 decode would raise on, discarding the message_delta line too
    truncated_codepoint = "☃".encode("utf-8")[:2]
    raw_bytes = [
        b'data: {"text": "' + truncated_codepoint,
        b'\ndata: {"type": "message_delta"}\n',
    ]

    lines = PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes)

    assert any('"type": "message_delta"' in line for line in lines)


@pytest.mark.asyncio
async def test_chunk_processor_defers_logging_until_fire_when_armed():
    """Regression for PR #38722: native /v1/messages streams route through
    chunk_processor, which enqueued the spend log the moment the stream ended,
    racing the guardrail end-of-stream scan and logging
    guardrail_information as null. With deferred dispatch armed, the completed
    stream must park the logging coroutine on logging_obj and only enqueue it
    when ProxyLogging._fire_deferred_stream_logging fires after the scan."""
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging

    chunks = [b"event-1", b"event-2"]
    response = _make_streaming_response(chunks)

    logging_obj = _unarmed_logging_obj()
    logging_obj._deferred_stream_complete_args = None

    enqueued = []

    def _capture(async_coroutine):
        enqueued.append(async_coroutine)
        async_coroutine.close()

    with patch.object(  # test-quality-ok: GLOBAL_LOGGING_WORKER is a process-global singleton with no injection seam
        GLOBAL_LOGGING_WORKER,
        "ensure_initialized_and_enqueue",
        side_effect=_capture,
    ) as mock_enqueue:
        gen = PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "claude-3-haiku"},
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/v1/messages",
            route_streaming_logging=AsyncMock(),
        )
        ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
            response=gen,
            route_type="anthropic_messages",
            user_api_key_dict=MagicMock(),
            logging_obj=logging_obj,
        )

        received = []
        async for chunk in gen:
            received.append(chunk)
        await asyncio.sleep(0)

        assert received == chunks
        mock_enqueue.assert_not_called()
        parked = logging_obj._deferred_stream_complete_args
        assert isinstance(parked, tuple) and len(parked) == 1
        assert asyncio.iscoroutine(parked[0])

        ProxyLogging._fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
        await asyncio.sleep(0)

        mock_enqueue.assert_called_once()


@pytest.mark.asyncio
async def test_chunk_processor_enqueues_immediately_on_disconnect_even_when_armed():
    """Client disconnects never reach _fire_deferred_stream_logging, so parking
    the coroutine there would lose the partial-usage spend log (LIT-2642); the
    disconnect path must keep enqueueing immediately."""
    chunks = [b"event-1", b"event-2", b"event-3"]
    response = _make_streaming_response(chunks)

    logging_obj = _unarmed_logging_obj()

    async def _armed_closure(logging_coroutine):
        raise AssertionError("deferred closure must not fire on disconnect")

    logging_obj._on_deferred_stream_complete = _armed_closure
    logging_obj._deferred_stream_complete_args = None

    enqueued = []

    def _capture(async_coroutine):
        enqueued.append(async_coroutine)
        async_coroutine.close()

    with patch.object(  # test-quality-ok: GLOBAL_LOGGING_WORKER is a process-global singleton with no injection seam
        GLOBAL_LOGGING_WORKER,
        "ensure_initialized_and_enqueue",
        side_effect=_capture,
    ) as mock_enqueue:
        gen = PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "claude-3-haiku"},
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/v1/messages",
            route_streaming_logging=AsyncMock(),
        )
        await gen.__anext__()
        await gen.aclose()

    mock_enqueue.assert_called_once()
    assert logging_obj._deferred_stream_complete_args is None


class _EventRecorder(CustomLogger):
    def __init__(self):
        super().__init__()
        self.failure_kwargs = []
        self.success_kwargs = []

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.failure_kwargs.append(kwargs)

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.success_kwargs.append(kwargs)


def _anthropic_sse(event: str, payload: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode()


_MID_STREAM_FRAMES = (
    _anthropic_sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 52, "output_tokens": 1},
            },
        },
    ),
    _anthropic_sse(
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    ),
    _anthropic_sse(
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}},
    ),
)


def _anthropic_stream_that_times_out_mid_stream():
    mock = MagicMock(spec=httpx.Response)
    mock.status_code = 200

    async def _aiter_bytes():
        for frame in _MID_STREAM_FRAMES:
            yield frame
        raise httpx.ReadTimeout("Timeout on reading data from socket")

    mock.aiter_bytes = _aiter_bytes
    return mock


@pytest.mark.asyncio
async def test_chunk_processor_logs_failure_not_success_on_mid_stream_exception():
    """A stream that dies after the first chunks is a failed request: the failure
    callbacks must fire once with the partial usage and cost, and the success
    routing must never run for it."""
    recorder = _EventRecorder()
    logging_obj = LiteLLMLoggingObj(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id="test-mid-stream-timeout",
        function_id="test-mid-stream-timeout",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    success_routes = []

    async def _record_success_route(**kwargs):
        success_routes.append(kwargs)

    received = []

    async def _consume_stream():
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=_anthropic_stream_that_times_out_mid_stream(),
            request_body={"model": "claude-sonnet-5", "stream": True},
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/v1/messages",
            route_streaming_logging=_record_success_route,
        ):
            received.append(chunk)

    with pytest.raises(httpx.ReadTimeout):
        await _consume_stream()

    for _ in range(300):
        if recorder.failure_kwargs:
            break
        await asyncio.sleep(0.01)

    assert len(received) == 3
    assert success_routes == []
    assert recorder.success_kwargs == []
    assert len(recorder.failure_kwargs) == 1
    failure_payload = recorder.failure_kwargs[0]["standard_logging_object"]
    assert failure_payload["status"] == "failure"
    assert failure_payload["prompt_tokens"] == 52
    assert failure_payload["response_cost"] > 0
    assert isinstance(recorder.failure_kwargs[0]["exception"], httpx.ReadTimeout)


@pytest.mark.asyncio
async def test_a_stream_that_drops_mid_stream_hands_its_own_error_to_the_retry_that_carries_its_spend():
    logging_obj = LiteLLMLoggingObj(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id="test-dropped-then-retried",
        function_id="test-dropped-then-retried",
    )

    with pytest.raises(httpx.ReadTimeout) as dropped:
        async for _ in PassThroughStreamingHandler.chunk_processor(
            response=_anthropic_stream_that_times_out_mid_stream(),
            request_body={"model": "claude-sonnet-5", "stream": True},
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/v1/messages",
            route_streaming_logging=AsyncMock(),
        ):
            pass
    logging_obj.carry_failed_attempt_spend()

    (attempt,) = failed_attempts_spend(logging_obj.model_call_details)
    assert attempt.exception is dropped.value
    assert attempt.usage.prompt_tokens == 52


def _recorded_logging_obj(call_id):
    recorder = _EventRecorder()
    logging_obj = LiteLLMLoggingObj(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id=call_id,
        function_id=call_id,
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    return logging_obj, recorder


async def _failure_rows(recorder):
    for _ in range(300):
        if recorder.failure_kwargs:
            break
        await asyncio.sleep(0.01)
    payloads = [kwargs["standard_logging_object"] for kwargs in recorder.failure_kwargs]
    fields = ("status", "prompt_tokens", "completion_tokens", "total_tokens", "response_cost")
    return [(*(payload[field] for field in fields), payload["metadata"]["usage_source"]) for payload in payloads]


@pytest.mark.asyncio
async def test_failure_logging_called_with_v1_106_3_arguments_writes_the_relay_paths_row():
    """A caller written for v1.106.3 hands schedule_stream_failure_logging the bytes it relayed and no word on whether
    they reached the client. Its stream still writes one failure row, the same row the proxy's own relay path writes
    when the same bytes reach the client and the upstream then breaks"""
    request_body = {"model": "claude-sonnet-5", "stream": True}
    relayed_obj, relayed_recorder = _recorded_logging_obj("relay-path")
    with pytest.raises(httpx.ReadTimeout):
        async for _ in PassThroughStreamingHandler.chunk_processor(
            response=_anthropic_stream_that_times_out_mid_stream(),
            request_body=request_body,
            litellm_logging_obj=relayed_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/v1/messages",
        ):
            pass
    caller_obj, caller_recorder = _recorded_logging_obj("v1-106-3-caller")

    await PassThroughStreamingHandler.schedule_stream_failure_logging(
        litellm_logging_obj=caller_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        request_body=request_body,
        raw_bytes=list(_MID_STREAM_FRAMES),
        exception=httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
    )

    caller_rows = await _failure_rows(caller_recorder)
    assert caller_rows == await _failure_rows(relayed_recorder)
    assert [(row[0], row[1]) for row in caller_rows] == [("failure", 52)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lifetime", "rate_field"),
    [
        pytest.param("ephemeral_5m_input_tokens", "cache_creation_input_token_cost", id="five-minute"),
        pytest.param("ephemeral_1h_input_tokens", "cache_creation_input_token_cost_above_1hr", id="one-hour"),
    ],
)
async def test_failure_logging_bills_the_nested_cache_writes_message_start_reported(lifetime: str, rate_field: str):
    """
    A Messages stream that relayed a reply and then failed, after a message_start reporting no input and only 779 cache
    writes in its nested breakdown, writes a failure row that bills the 779 once at their own rate, its counted prompt
    floored at them, since the provider charged them
    """
    start = _message_start({"input_tokens": None, "output_tokens": None, "cache_creation": {lifetime: 779}})

    rows = await _cut_messages_rows((start, *_text_block("Once upon a time")))

    reply = litellm.token_counter(model=_CUT_MODEL, text="Once upon a time", count_response_tokens=True)
    rates = litellm.model_cost[_CUT_MODEL]
    assert [row[:4] for row in rows] == [("failure", 779, reply, 779 + reply)]
    assert rows[0][4] == pytest.approx(779 * rates[rate_field] + reply * rates["output_cost_per_token"])


_CUT_MODEL = "claude-sonnet-5"


def _message_start(usage: dict | None) -> bytes:
    message = {"id": "msg_cut", "type": "message", "role": "assistant", "model": _CUT_MODEL, "content": []}
    return _anthropic_sse("message_start", {"type": "message_start", "message": {**message, "usage": usage}})


def _block(index: int, block: dict, *deltas: dict) -> tuple[bytes, ...]:
    """A content block's start and the deltas it relayed, with no content_block_stop: the stream is cut inside it"""
    start = _anthropic_sse(
        "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
    )
    return (
        start,
        *(
            _anthropic_sse("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta})
            for delta in deltas
        ),
    )


def _text_block(text: str, index: int = 0) -> tuple[bytes, ...]:
    return _block(index, {"type": "text", "text": ""}, {"type": "text_delta", "text": text})


def _message_delta(output_tokens: int) -> bytes:
    return _anthropic_sse(
        "message_delta",
        {"type": "message_delta", "delta": {"stop_reason": None}, "usage": {"output_tokens": output_tokens}},
    )


async def _cut_messages_recorder(frames: tuple[bytes, ...]) -> _EventRecorder:
    """The recorder of a /v1/messages stream that relayed `frames` to the client and then broke"""
    logging_obj, recorder = _recorded_logging_obj("cut-messages")
    await PassThroughStreamingHandler.schedule_stream_failure_logging(
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        request_body={"model": _CUT_MODEL, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        raw_bytes=list(frames),
        exception=httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
    )
    return recorder


async def _cut_messages_rows(frames: tuple[bytes, ...]) -> list:
    """The failure rows of a /v1/messages stream that relayed `frames` to the client and then broke"""
    return await _failure_rows(await _cut_messages_recorder(frames))


def _relayed_output_count(frames: tuple[bytes, ...]) -> int:
    """
    Every output token the frames relay, as the ruled formula counts it on the pass-through's own assembly: v1.106.3's
    interrupted-stream count of the text and each tool call's JSON, plus the relayed thinking counted on its own
    """
    from litellm.litellm_core_utils.prompt_templates.common_utils import get_content_from_model_response
    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
        AnthropicPassthroughLoggingHandler,
    )

    logging_obj, _ = _recorded_logging_obj("assembly")
    assembled = AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
        all_chunks=list(frames), litellm_logging_obj=logging_obj, model=_CUT_MODEL
    )
    assert isinstance(assembled, litellm.ModelResponse)
    thinking = assembled.choices[0].message.reasoning_content or ""
    output = get_content_from_model_response(assembled)
    assert thinking and output
    return sum(
        litellm.token_counter(model=_CUT_MODEL, text=text, count_response_tokens=True) for text in (output, thinking)
    )


_THINKING_TEXT_AND_TOOL = (
    *_block(0, {"type": "thinking", "thinking": ""}, {"type": "thinking_delta", "thinking": "The user wants weather"}),
    *_text_block("Let me look that up for you.", index=1),
    *_block(
        2,
        {"type": "tool_use", "id": "toolu_cut", "name": "get_weather", "input": {}},
        {"type": "input_json_delta", "partial_json": '{"city": "Par'},
    ),
)


@pytest.mark.asyncio
async def test_failure_logging_bills_every_output_token_a_cut_relayed():
    """
    A Messages stream cut inside a tool call, after it relayed a thinking block and text, and before any message_delta,
    bills every output token it relayed, the thinking, the text and the tool call's input, by the ruled formula on the
    pass-through's own assembly, not the text alone
    """
    frames = (_message_start({"input_tokens": 52, "output_tokens": 1}), *_THINKING_TEXT_AND_TOOL)

    rows = await _cut_messages_rows(frames)

    output = _relayed_output_count(frames)
    text_only = litellm.token_counter(model=_CUT_MODEL, text="Let me look that up for you.", count_response_tokens=True)
    rates = litellm.model_cost[_CUT_MODEL]
    assert output > text_only
    assert [row[:4] for row in rows] == [("failure", 52, output, 52 + output)]
    assert rows[0][4] == pytest.approx(52 * rates["input_cost_per_token"] + output * rates["output_cost_per_token"])
    assert rows[0][5] == "estimated"


@pytest.mark.asyncio
async def test_failure_logging_keeps_the_input_a_message_start_reported_beside_nested_cache_writes():
    """
    A cut whose message_start reported its input beside nested cache writes stores the prompt as v1.106.3 reads it,
    input_tokens with no writes added, so the field means the same on every route, and still bills the writes once at
    their rate
    """
    start = _message_start(
        {
            "input_tokens": 572,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": None,
            "cache_creation": {"ephemeral_5m_input_tokens": 1985, "ephemeral_1h_input_tokens": 0},
        }
    )
    frames = (start, *_THINKING_TEXT_AND_TOOL)

    rows = await _cut_messages_rows(frames)

    output = _relayed_output_count(frames)
    rates = litellm.model_cost[_CUT_MODEL]
    assert [row[:4] for row in rows] == [("failure", 572, output, 572 + output)]
    assert rows[0][4] == pytest.approx(
        572 * rates["input_cost_per_token"]
        + 1985 * rates["cache_creation_input_token_cost"]
        + output * rates["output_cost_per_token"]
    )


@pytest.mark.asyncio
async def test_failure_logging_bills_the_highest_output_a_message_delta_reported():
    """A cut whose message_delta events reported 1110 and then 0 bills 1110: a later lower count withdraws nothing"""
    frames = (
        _message_start({"input_tokens": 52, "output_tokens": 1}),
        *_text_block("Hi"),
        _message_delta(1110),
        _message_delta(0),
    )

    rows = await _cut_messages_rows(frames)

    rates = litellm.model_cost[_CUT_MODEL]
    assert [row[:4] for row in rows] == [("failure", 52, 1110, 1162)]
    assert rows[0][4] == pytest.approx(52 * rates["input_cost_per_token"] + 1110 * rates["output_cost_per_token"])
    assert rows[0][5] == "provider"


@pytest.mark.asyncio
async def test_failure_logging_counts_a_text_only_cut_from_its_text():
    """A cut that relayed only text counts its output from that text, as before"""
    rows = await _cut_messages_rows((_message_start({"input_tokens": 52, "output_tokens": 1}), *_text_block("partial")))

    reply = litellm.token_counter(model=_CUT_MODEL, text="partial", count_response_tokens=True)
    assert [(*row[:4], row[5]) for row in rows] == [("failure", 52, reply, 52 + reply, "estimated")]


@pytest.mark.asyncio
async def test_failure_logging_counts_the_relayed_content_in_event_order_where_the_assembly_reads_none():
    """
    A served cut whose message_start carried no usage leaves the pass-through's assembly nothing to read, so its output
    is counted over the relayed thinking, text and tool input strings in the order they arrived
    """
    rows = await _cut_messages_rows((_message_start(None), *_THINKING_TEXT_AND_TOOL))

    relayed = "The user wants weather" + "Let me look that up for you." + '{"city": "Par'
    output = litellm.token_counter(model=_CUT_MODEL, text=relayed, count_response_tokens=True)
    assert [row[2] for row in rows] == [output]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_usage", "tail", "row"),
    [
        pytest.param(
            {"input_tokens": 10, "output_tokens": 1},
            _block(0, {"type": "text", "text": ""}),
            (10, 1, 11),
            id="empty-block-start",
        ),
        pytest.param(
            {"input_tokens": 3291, "output_tokens": 3},
            _block(0, {"type": "text", "text": ""}, {"type": "compaction_delta", "content": None}),
            (3291, 3, 3294),
            id="delta-without-content",
        ),
        pytest.param(
            {"input_tokens": None, "output_tokens": None, "cache_creation": {"ephemeral_5m_input_tokens": 779}},
            (),
            (0, 0, 0),
            id="nested-writes-only",
        ),
    ],
)
async def test_failure_logging_keeps_v1_106_3s_row_for_a_cut_that_served_nothing(
    start_usage: dict, tail: tuple[bytes, ...], row: tuple[int, int, int]
):
    """
    A cut whose client got no content_block_delta carrying content served no answer, so its row is the one v1.106.3
    writes, message_start's placeholder output kept and no prompt counted or floored at the writes, whose cost the
    reading still bills
    """
    frames = (_message_start(start_usage), *tail)

    rows = await _cut_messages_rows(frames)

    rates = litellm.model_cost[_CUT_MODEL]
    writes = 779 if "cache_creation" in start_usage else 0
    assert [row_[1:4] for row_ in rows] == [row]
    assert rows[0][4] == pytest.approx(
        row[0] * rates["input_cost_per_token"]
        + row[1] * rates["output_cost_per_token"]
        + writes * rates["cache_creation_input_token_cost"]
    )


def _usage_details(usage_object: dict) -> tuple[object, ...]:
    """The cache counts and the cached, cache-write and reasoning details a row's usage object holds"""
    prompt = usage_object.get("prompt_tokens_details") or {}
    completion = usage_object.get("completion_tokens_details") or {}
    return (
        usage_object.get("cache_read_input_tokens"),
        usage_object.get("cache_creation_input_tokens"),
        prompt.get("cached_tokens"),
        prompt.get("cache_write_tokens"),
        completion.get("reasoning_tokens"),
    )


_PASS_THROUGH_MODEL = "claude-haiku-4-5"


async def _pass_through_cut_payload(frames: tuple[bytes, ...]) -> tuple[list, dict]:
    """
    The failure rows of a /v1/messages pass-through stream to an Anthropic deployment that relayed `frames` to the
    client and then broke, its logging object holding the provider and the empty optional params the pass-through
    route gives it, and the failure payload the proxy's failure row reads from that logging object once failure
    logging is done
    """
    recorder = _EventRecorder()
    logging_obj = LiteLLMLoggingObj(
        model=_PASS_THROUGH_MODEL,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="pass-through-cut",
        function_id="pass-through-cut",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    logging_obj.optional_params = {}
    await PassThroughStreamingHandler.schedule_stream_failure_logging(
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        request_body={"model": _PASS_THROUGH_MODEL, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        raw_bytes=list(frames),
        exception=httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
    )
    rows = await _failure_rows(recorder)
    return rows, logging_obj.model_call_details["standard_logging_object"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_usage", "breakdown"),
    [
        pytest.param(None, False, id="usage-null"),
        pytest.param(
            {"input_tokens": None, "output_tokens": 0, "cache_read_input_tokens": None},
            True,
            id="usage-reports-no-count",
        ),
    ],
)
async def test_failure_logging_keeps_v1_106_3s_usage_object_for_a_cut_that_served_nothing(
    start_usage: dict | None, breakdown: bool
):
    """
    A cut that served no answer writes v1.106.3's row, usage object included: the cache counts and the cached,
    cache-write and reasoning details v1.106.3 read, 0 each where no event reported one, and the cost breakdown of the
    response it costed. A message_start whose usage is null fails v1.106.3's assembly, so v1.106.3 costs the usage-only
    reading it falls back to, which records no breakdown; one it assembles records the zero breakdown of its cost
    """
    rows, payload = await _pass_through_cut_payload(
        (_message_start(start_usage), *_block(0, {"type": "text", "text": ""}))
    )

    assert [row[1:4] for row in rows] == [(0, 0, 0)]
    assert _usage_details(payload["metadata"]["usage_object"]) == (0, 0, 0, 0, 0)
    assert (payload.get("cost_breakdown") is not None) == breakdown


def _anthropic_stream_that_fails_before_relaying(received_before_failing: bytes):
    mock = MagicMock(spec=httpx.Response)
    mock.status_code = 200

    async def _aiter_bytes():
        if received_before_failing:
            yield received_before_failing
        raise httpx.ReadTimeout("Timeout on reading data from socket")

    mock.aiter_bytes = _aiter_bytes
    return mock


_HALF_A_MESSAGE_START = _anthropic_sse(
    "message_start",
    {
        "type": "message_start",
        "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5", "content": []},
    },
)[:40]


async def _failure_payloads_after_an_unrelayed_stream(received_before_failing: bytes):
    """The chunks the client received and the failure payloads logged for an Anthropic stream that fails"""
    recorder = _EventRecorder()
    logging_obj = LiteLLMLoggingObj(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id="test-unserved-stream",
        function_id="test-unserved-stream",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    received = []

    async def _consume_stream():
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=_anthropic_stream_that_fails_before_relaying(received_before_failing),
            request_body={"model": "claude-sonnet-5", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/v1/messages",
        ):
            received.append(chunk)

    with pytest.raises(httpx.ReadTimeout):
        await _consume_stream()

    for _ in range(300):
        if recorder.failure_kwargs:
            break
        await asyncio.sleep(0.01)
    return received, [kwargs["standard_logging_object"] for kwargs in recorder.failure_kwargs]


@pytest.mark.parametrize(
    ("received_before_failing", "cost_injection"),
    [(b"", False), (_HALF_A_MESSAGE_START, True)],
    ids=["no-bytes", "message-start-received-not-relayed"],
)
@pytest.mark.asyncio
async def test_chunk_processor_failing_before_it_relayed_a_byte_writes_no_counted_usage(
    monkeypatch, received_before_failing, cost_injection
):
    """A stream that fails before any byte reached the client served no answer, so its failure row is the one
    v1.106.3 writes: no prompt counted and no cost, whether nothing arrived or a message_start frame arrived but,
    still incomplete under cost injection, was never relayed."""
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", cost_injection)

    received, payloads = await _failure_payloads_after_an_unrelayed_stream(received_before_failing)

    assert received == []
    assert len(payloads) == 1
    assert (payloads[0]["prompt_tokens"], payloads[0]["total_tokens"], payloads[0]["response_cost"]) == (0, 0, 0)


@pytest.mark.asyncio
async def test_chunk_processor_failing_on_an_unrelayed_message_start_says_no_count_was_reported(monkeypatch):
    """A stream whose half-received message_start never reached the client served no answer: its row is v1.106.3's,
    0/0/0 at no cost, and since no event reported a count and LiteLLM counted none, it says `none`"""
    monkeypatch.setattr(litellm, "include_cost_in_streaming_usage", True)

    received, payloads = await _failure_payloads_after_an_unrelayed_stream(_HALF_A_MESSAGE_START)

    assert received == []
    rows = [(payload["prompt_tokens"], payload["completion_tokens"], payload["response_cost"]) for payload in payloads]
    assert rows == [(0, 0, 0)]
    assert payloads[0]["metadata"]["usage_source"] == "none", payloads[0]["metadata"]


@pytest.mark.asyncio
async def test_chunk_processor_failing_after_it_relayed_no_content_counts_no_prompt():
    """
    A stream that relayed its message_start and an empty text block to the client and then failed served no answer.
    With no input reported and only nested cache writes, its row is v1.106.3's: no prompt counted from the request or
    floored at the writes, as a served cut's would be, and the writes billed at their own rate
    """
    start = _message_start(
        {"input_tokens": None, "output_tokens": None, "cache_creation": {"ephemeral_5m_input_tokens": 779}}
    )
    frames = start + b"".join(_block(0, {"type": "text", "text": ""}))

    received, payloads = await _failure_payloads_after_an_unrelayed_stream(frames)

    assert b"".join(received) == frames
    rows = [(payload["prompt_tokens"], payload["completion_tokens"], payload["total_tokens"]) for payload in payloads]
    assert rows == [(0, 0, 0)]
    rates = litellm.model_cost[_CUT_MODEL]
    assert payloads[0]["response_cost"] == pytest.approx(779 * rates["cache_creation_input_token_cost"])


def _google_sse(prompt_tokens: int, completion_tokens: int, text: str) -> bytes:
    payload = {
        "candidates": [{"content": {"parts": [{"text": text}], "role": "model"}, "index": 0}],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": completion_tokens,
            "totalTokenCount": prompt_tokens + completion_tokens,
        },
        "modelVersion": "gemini-3.8-flash",
    }
    return f"data: {json.dumps(payload)}\r\n\r\n".encode()


def _google_stream_that_times_out_mid_stream():
    mock = MagicMock(spec=httpx.Response)
    mock.status_code = 200

    async def _aiter_bytes():
        yield _google_sse(9, 4, "The sea")
        yield _google_sse(9, 12, " is wide and restless")
        raise httpx.ReadTimeout("Timeout on reading data from socket")

    mock.aiter_bytes = _aiter_bytes
    return mock


@pytest.mark.parametrize(
    "endpoint_type, url_route",
    [
        (EndpointType.GEMINI, "/gemini/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse"),
        (
            EndpointType.VERTEX_AI,
            "/vertex_ai/v1/projects/p/locations/us-central1/publishers/google/models/gemini-3.8-flash:streamGenerateContent?alt=sse",
        ),
    ],
)
@pytest.mark.asyncio
async def test_chunk_processor_bills_partial_google_usage_on_mid_stream_exception(endpoint_type, url_route):
    """Google streams carry cumulative usage on every chunk, so a stream that
    dies mid-way must log a failure billed at what was already delivered rather
    than a failure at zero usage."""
    recorder = _EventRecorder()
    logging_obj = LiteLLMLoggingObj(
        model="gemini-3.8-flash",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id=f"test-google-mid-stream-timeout-{endpoint_type.value}",
        function_id="test-google-mid-stream-timeout",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="gemini-3.8-flash",
        user="unknown",
        optional_params={},
        litellm_params={"metadata": {}},
        call_type="pass_through_endpoint",
    )
    success_routes = []

    async def _record_success_route(**kwargs):
        success_routes.append(kwargs)

    async def _consume_stream():
        async for _ in PassThroughStreamingHandler.chunk_processor(
            response=_google_stream_that_times_out_mid_stream(),
            request_body={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
            litellm_logging_obj=logging_obj,
            endpoint_type=endpoint_type,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(),
            url_route=url_route,
            route_streaming_logging=_record_success_route,
        ):
            pass

    with pytest.raises(httpx.ReadTimeout):
        await _consume_stream()

    for _ in range(300):
        if recorder.failure_kwargs:
            break
        await asyncio.sleep(0.01)

    assert success_routes == []
    assert recorder.success_kwargs == []
    assert len(recorder.failure_kwargs) == 1
    failure_payload = recorder.failure_kwargs[0]["standard_logging_object"]
    assert failure_payload["status"] == "failure"
    assert failure_payload["prompt_tokens"] == 9
    assert failure_payload["completion_tokens"] == 12
    assert failure_payload["response_cost"] > 12 * 3.75e-06
    assert isinstance(recorder.failure_kwargs[0]["exception"], httpx.ReadTimeout)


class TestTinyFishStreamBilling:
    """SSE billing is owned by the detached poller spawned on the first run_id frame; it must
    survive gen.aclose() (client disconnect) and the stream-end path must not double-bill."""

    RUNS_URL = "https://agent.tinyfish.ai/v1/runs/run-sse-1?screenshots=none"
    SSE_ROUTE = "https://agent.tinyfish.ai/v1/automation/run-sse"

    @pytest.fixture
    def tinyfish_env(self, monkeypatch):
        monkeypatch.setenv("TINYFISH_API_KEY", "sk-tf-test")
        monkeypatch.delenv("TINYFISH_COST_PER_STEP", raising=False)
        monkeypatch.delenv("TINYFISH_AGENT_API_BASE", raising=False)
        # aiohttp transport bypasses respx; force plain httpx and drop any cached aiohttp client
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()

    def _tinyfish_logging_obj(self):
        obj = _unarmed_logging_obj()
        obj.model_call_details = {}
        obj.dispatch_success_handlers = AsyncMock()
        return obj

    def _spawned_since(self, tasks_before):
        return tinyfish_handler_module._BACKGROUND_BILLING_TASKS - tasks_before

    @pytest.mark.asyncio
    async def test_run_id_split_across_chunks_spawns_one_poller(self, tinyfish_env):
        chunks = [
            b'data: {"run_id": "run-s',
            b'se-1", "event": "INITIALIZED"}\n\n',
            b'data: {"run_id": "run-sse-1", "event": "COMPLETE"}\n\n',
        ]
        logging_obj = self._tinyfish_logging_obj()
        tasks_before = set(tinyfish_handler_module._BACKGROUND_BILLING_TASKS)

        with respx.mock(assert_all_called=True) as upstream:
            upstream.get(self.RUNS_URL).respond(
                json={"run_id": "run-sse-1", "status": "COMPLETED", "num_of_steps": 2, "result": "ok"}
            )
            received = []
            async for chunk in PassThroughStreamingHandler.chunk_processor(
                response=_make_streaming_response(chunks),
                request_body={"url": "https://scrapeme.live/shop", "goal": "extract"},
                litellm_logging_obj=logging_obj,
                endpoint_type=EndpointType.TINYFISH,
                start_time=datetime.now(),
                passthrough_success_handler_obj=MagicMock(),
                url_route=self.SSE_ROUTE,
                route_streaming_logging=AsyncMock(),
            ):
                received.append(chunk)

            assert received == chunks
            assert sse_poller_spawned(logging_obj)
            spawned = self._spawned_since(tasks_before)
            assert len(spawned) == 1
            await asyncio.gather(*spawned)

        logging_obj.dispatch_success_handlers.assert_awaited_once()
        assert logging_obj.dispatch_success_handlers.await_args.kwargs["response_cost"] == pytest.approx(0.032)

    @pytest.mark.asyncio
    async def test_poller_survives_client_disconnect_and_bills(self, tinyfish_env):
        chunks = [
            b'data: {"run_id": "run-sse-1", "event": "INITIALIZED"}\n\n',
            b'data: {"run_id": "run-sse-1", "event": "ACTION"}\n\n',
        ]
        logging_obj = self._tinyfish_logging_obj()
        tasks_before = set(tinyfish_handler_module._BACKGROUND_BILLING_TASKS)

        with respx.mock(assert_all_called=True) as upstream:
            upstream.get(self.RUNS_URL).respond(
                json={"run_id": "run-sse-1", "status": "COMPLETED", "num_of_steps": 2, "result": "ok"}
            )
            gen = PassThroughStreamingHandler.chunk_processor(
                response=_make_streaming_response(chunks),
                request_body={"url": "https://scrapeme.live/shop", "goal": "extract"},
                litellm_logging_obj=logging_obj,
                endpoint_type=EndpointType.TINYFISH,
                start_time=datetime.now(),
                passthrough_success_handler_obj=MagicMock(),
                url_route=self.SSE_ROUTE,
                route_streaming_logging=AsyncMock(),
            )
            await gen.__anext__()
            spawned = self._spawned_since(tasks_before)
            assert len(spawned) == 1
            await gen.aclose()

            task = next(iter(spawned))
            assert not task.cancelled()
            await task

        logging_obj.dispatch_success_handlers.assert_awaited_once()
        assert logging_obj.dispatch_success_handlers.await_args.kwargs["response_cost"] == pytest.approx(0.032)

    @pytest.mark.asyncio
    async def test_stream_without_run_id_spawns_nothing(self, tinyfish_env):
        logging_obj = self._tinyfish_logging_obj()
        tasks_before = set(tinyfish_handler_module._BACKGROUND_BILLING_TASKS)

        async for _ in PassThroughStreamingHandler.chunk_processor(
            response=_make_streaming_response([b": keepalive\n\n", b'data: {"event": "HEARTBEAT"}\n\n']),
            request_body={},
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.TINYFISH,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(),
            url_route=self.SSE_ROUTE,
            route_streaming_logging=AsyncMock(),
        ):
            pass

        assert not sse_poller_spawned(logging_obj)
        assert self._spawned_since(tasks_before) == set()

    @pytest.mark.asyncio
    async def test_stream_end_skips_dispatch_when_poller_owns_billing(self, tinyfish_env):
        logging_obj = self._tinyfish_logging_obj()
        mark_sse_poller_spawned(logging_obj)

        await PassThroughStreamingHandler._route_streaming_logging_to_handler(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route=self.SSE_ROUTE,
            request_body={},
            endpoint_type=EndpointType.TINYFISH,
            start_time=datetime.now(),
            raw_bytes=[b'data: {"run_id": "run-sse-1", "event": "COMPLETE"}\n\n'],
            end_time=datetime.now(),
        )

        logging_obj.dispatch_success_handlers.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_stream_end_fallback_still_logs_when_no_poller_spawned(self, tinyfish_env):
        logging_obj = self._tinyfish_logging_obj()

        await PassThroughStreamingHandler._route_streaming_logging_to_handler(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route=self.SSE_ROUTE,
            request_body={},
            endpoint_type=EndpointType.TINYFISH,
            start_time=datetime.now(),
            raw_bytes=[b": keepalive\n\n"],
            end_time=datetime.now(),
        )

        logging_obj.dispatch_success_handlers.assert_awaited_once()
        assert logging_obj.dispatch_success_handlers.await_args.kwargs["response_cost"] is None

    @pytest.mark.asyncio
    async def test_upstream_error_after_spawn_skips_failure_dispatch(self, tinyfish_env):
        logging_obj = self._tinyfish_logging_obj()
        logging_obj.dispatch_failure_handlers = MagicMock()
        tasks_before = set(tinyfish_handler_module._BACKGROUND_BILLING_TASKS)

        async def _aiter_bytes():
            yield b'data: {"run_id": "run-sse-1", "event": "INITIALIZED"}\n\n'
            raise httpx.ReadTimeout("upstream died")

        response = MagicMock(spec=httpx.Response)
        response.status_code = 200
        response.aiter_bytes = _aiter_bytes

        async def _consume():
            async for _ in PassThroughStreamingHandler.chunk_processor(
                response=response,
                request_body={},
                litellm_logging_obj=logging_obj,
                endpoint_type=EndpointType.TINYFISH,
                start_time=datetime.now(),
                passthrough_success_handler_obj=MagicMock(),
                url_route=self.SSE_ROUTE,
                route_streaming_logging=AsyncMock(),
            ):
                pass

        with pytest.raises(httpx.ReadTimeout):
            await _consume()

        spawned = self._spawned_since(tasks_before)
        assert len(spawned) == 1
        # the poller owns the single row; a failure dispatch would collide on its request_id
        logging_obj.dispatch_failure_handlers.assert_not_called()
        for task in spawned:
            task.cancel()

    @pytest.mark.asyncio
    async def test_unterminated_run_id_frame_late_spawns_poller(self, tinyfish_env):
        logging_obj = self._tinyfish_logging_obj()
        tasks_before = set(tinyfish_handler_module._BACKGROUND_BILLING_TASKS)

        await PassThroughStreamingHandler._route_streaming_logging_to_handler(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route=self.SSE_ROUTE,
            request_body={},
            endpoint_type=EndpointType.TINYFISH,
            start_time=datetime.now(),
            raw_bytes=[b'data: {"run_id": "run-sse-1", "event": "INITIALIZED"}'],
            end_time=datetime.now(),
        )

        spawned = self._spawned_since(tasks_before)
        assert len(spawned) == 1
        assert sse_poller_spawned(logging_obj)
        # the poller polls to terminal instead of the old single fetch that mispriced a RUNNING run at $0
        logging_obj.dispatch_success_handlers.assert_not_awaited()
        for task in spawned:
            task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deferred_dispatch_armed",
    [False, True],
    ids=["enqueued-at-end-of-stream", "parked-for-deferred-dispatch"],
)
async def test_chunk_processor_claims_the_budget_reservation_before_handing_it_to_the_cost_callback(
    deferred_dispatch_armed: bool,
):
    reservation = {"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": False}
    response = _make_streaming_response([b"event-1", b"event-2"])
    logging_obj = _unarmed_logging_obj()
    logging_obj.litellm_params = {"metadata": {"user_api_key_budget_reservation": reservation}}
    if deferred_dispatch_armed:
        logging_obj._on_deferred_stream_complete = AsyncMock()
    claimed_when_the_callback_ran = []

    async def cost_callback(**kwargs):
        claimed_when_the_callback_ran.append(reservation["callback_bound"])

    async for _ in PassThroughStreamingHandler.chunk_processor(
        response=response,
        request_body={"model": "claude-3-haiku"},
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.GENERIC,
        start_time=datetime.now(),
        passthrough_success_handler_obj=MagicMock(),
        url_route="/bedrock/model/claude/invoke-with-response-stream",
        route_streaming_logging=cost_callback,
    ):
        pass

    if deferred_dispatch_armed:
        (parked_cost_callback,) = logging_obj._deferred_stream_complete_args
        await parked_cost_callback
    else:
        await GLOBAL_LOGGING_WORKER.flush()

    assert reservation["callback_bound"] is True
    assert claimed_when_the_callback_ran == [True]


@pytest.mark.asyncio
async def test_chunk_processor_leaves_the_budget_reservation_for_the_request_end_release_when_the_cost_callback_cannot_be_enqueued():
    reservation = {"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": False}
    response = _make_streaming_response([b"event-1", b"event-2"])
    logging_obj = _unarmed_logging_obj()
    logging_obj.litellm_params = {"metadata": {"user_api_key_budget_reservation": reservation}}

    def refuse_to_enqueue(async_coroutine):
        async_coroutine.close()
        raise RuntimeError("logging worker is shutting down")

    with patch.object(GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue", side_effect=refuse_to_enqueue):
        async for _ in PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "claude-3-haiku"},
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.GENERIC,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/bedrock/model/claude/invoke-with-response-stream",
            route_streaming_logging=AsyncMock(),
        ):
            pass

    assert reservation["callback_bound"] is False


def _frame(event: str, payload: dict, line_break: bytes) -> bytes:
    """One SSE frame whose lines and closing blank line use ``line_break`` (CRLF, LF or CR), so the last-frame
    decision can be exercised under each SSE line ending."""
    body: Final = b"event: " + event.encode() + line_break + b"data: " + json.dumps(payload).encode()
    return body + line_break + line_break


def _message_opening(input_tokens: int) -> bytes:
    return _anthropic_sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_opening",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 1},
            },
        },
    ) + _anthropic_sse("ping", {"type": "ping"})


_MESSAGE_OPENING: Final = _message_opening(10)
_CONTENT_STARTED: Final = _anthropic_sse(
    "content_block_start",
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
) + _anthropic_sse(
    "content_block_delta",
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
)
_WHOLE_MESSAGE: Final = b"".join(
    (
        _CONTENT_STARTED,
        _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
        _anthropic_sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
        ),
        _anthropic_sse("message_stop", {"type": "message_stop"}),
    )
)
_REDACTED_THINKING_BLOCK: Final = _anthropic_sse(
    "content_block_start",
    {"type": "content_block_start", "index": 0, "content_block": {"type": "redacted_thinking", "data": "opaque"}},
) + _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": 0})


def _error_frame(error_type: str) -> bytes:
    return _anthropic_sse(
        "error", {"type": "error", "error": {"type": error_type, "message": f"the deployment answered {error_type}"}}
    )


_API_ERROR_FRAME: Final = _error_frame("api_error")
_API_ERROR_HEAD, _API_ERROR_TAIL = _API_ERROR_FRAME[:24], _API_ERROR_FRAME[24:]

_Heard = tuple[str, str | None, int | None]
_Read = bytes | Exception
_Answer = bytes | tuple[_Read, ...] | int


class _StreamOutcomes(CustomLogger):
    """What the logging callbacks heard: (outcome, deployment id, status) per event."""

    def __init__(self) -> None:
        super().__init__()
        self.heard: tuple[_Heard, ...] = ()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.heard = (*self.heard, ("success", kwargs["standard_logging_object"]["model_id"], None))

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        status: Final = getattr(kwargs.get("exception"), "status_code", None)
        self.heard = (*self.heard, ("failure", kwargs["standard_logging_object"]["model_id"], status))


class _RequestFailures(CustomLogger):
    """The status of each failure the proxy's request failure hook reported."""

    def __init__(self) -> None:
        super().__init__()
        self.statuses: tuple[int | None, ...] = ()

    async def async_post_call_failure_hook(
        self, request_data, original_exception, user_api_key_dict, traceback_str=None
    ):
        self.statuses = (*self.statuses, getattr(original_exception, "status_code", None))


class _FailureHookStatuses:
    """Stands in for a logging object's detached stream failure hook: the status of each failure handed to it."""

    def __init__(self) -> None:
        self.statuses: tuple[int | None, ...] = ()

    async def __call__(self, error: Exception) -> None:
        self.statuses = (*self.statuses, getattr(error, "status_code", None))


class _HeldLoggingTasks:
    """Stands in for the logging worker's queue: holds each logging task it is handed instead of running it, so a test
    runs them in the order it chooses."""

    def __init__(self) -> None:
        self.tasks: tuple[Coroutine[None, None, None], ...] = ()

    def __call__(self, async_coroutine: Coroutine[None, None, None]) -> None:
        self.tasks = (*self.tasks, async_coroutine)


@dataclass(frozen=True, slots=True)
class _SpendRow:
    request_id: str
    model_id: str | None
    status: str
    error_code: object
    error_class: object
    error_message: object
    spend: float
    total_tokens: int


class _SpendRows:
    """Stands in for the proxy's spend writer: each row its DB logger wrote, as the spend log serializes it."""

    def __init__(self) -> None:
        self.rows: tuple[_SpendRow, ...] = ()

    async def update_database(
        self,
        *,
        kwargs: dict[str, object],
        completion_response: object,
        start_time: datetime,
        end_time: datetime,
        **_: object,
    ) -> None:
        from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

        spend_log: Final = get_logging_payload(
            kwargs=kwargs, response_obj=completion_response, start_time=start_time, end_time=end_time
        )
        error_information: Final = json.loads(spend_log["metadata"]).get("error_information") or {}
        row: Final = _SpendRow(
            request_id=spend_log["request_id"],
            model_id=spend_log["model_id"],
            status=spend_log["status"],
            error_code=error_information.get("error_code"),
            error_class=error_information.get("error_class"),
            error_message=error_information.get("error_message"),
            spend=round(spend_log["spend"], 12),
            total_tokens=spend_log["total_tokens"],
        )
        self.rows = (*self.rows, row)


@dataclass(frozen=True, slots=True)
class _ProxiedCall:
    heard: tuple[_Heard, ...]
    reached: tuple[str, ...]
    failures_counted: Mapping[str, int]
    request_failures: tuple[int | None, ...]
    rows: tuple[_SpendRow, ...]
    delivered: bytes


async def _reads(reads: tuple[_Read, ...]) -> AsyncIterator[bytes]:
    for read in reads:
        if isinstance(read, Exception):
            raise read
        yield read


def _proxy_request() -> dict[str, object]:
    """A streamed /v1/messages request as the proxy hands it to the router, with the logging object its attempts share."""
    logging_obj, request_data = litellm.utils.function_setup(
        original_function="anthropic_messages",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="claude",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16,
        stream=True,
        litellm_call_id=str(uuid.uuid4()),
        litellm_metadata={"user_api_key": "sk-test-stream-outcome", "user_api_key_user_id": "stream-outcome-user"},
    )
    request_data["litellm_logging_obj"] = logging_obj
    return request_data


async def _deliver_to_client(
    stream: object, request_data: dict[str, object], proxy_logging: ProxyLogging, user: UserAPIKeyAuth
) -> bytes:
    """The proxy's client-facing /v1/messages generator in front of the routed stream, wired as the proxy wires it."""
    logging_obj: Final = request_data["litellm_logging_obj"]
    assert isinstance(logging_obj, LiteLLMLoggingObj)
    ProxyBaseLLMRequestProcessing(request_data)._arm_detached_stream_failure_hook(
        logging_obj=logging_obj, user_api_key_dict=user, proxy_logging_obj=proxy_logging
    )
    client_stream: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        response=stream, user_api_key_dict=user, request_data=request_data, proxy_logging_obj=proxy_logging
    )
    delivered: Final = [chunk if isinstance(chunk, bytes) else chunk.encode() async for chunk in client_stream]
    return b"".join(delivered)


async def _route_and_deliver(
    router: Router, request_data: dict[str, object], proxy_logging: ProxyLogging, user: UserAPIKeyAuth
) -> bytes:
    """Route the request and deliver its stream; a failure the router raises goes to the proxy's request failure hook,
    as the proxy sends it, and delivers nothing."""
    try:
        stream: Final = await router.aanthropic_messages(**request_data)
    except Exception as failure:  # noqa: BLE001  # the proxy hands any routed failure to its failure hook
        await proxy_logging.post_call_failure_hook(
            request_data=request_data, original_exception=failure, user_api_key_dict=user
        )
        return b""
    return await _deliver_to_client(stream, request_data, proxy_logging, user)


def _anthropic_deployment(deployment: str, model_group: str, order: int | None) -> dict[str, object]:
    return {
        "model_name": model_group,
        "litellm_params": {
            "model": "anthropic/claude-sonnet-4-5",
            "api_key": "test-key",
            "api_base": f"http://{deployment}.anthropic.test",
            **({"order": order} if order is not None else {}),
        },
        "model_info": {"id": deployment},
    }


async def _stream_through_proxy(
    monkeypatch: pytest.MonkeyPatch,
    answers: Mapping[str, Sequence[_Answer]],
    num_retries: int,
    router_settings: Mapping[str, object] = MappingProxyType({}),
    ordered: bool = False,
    fallback_answers: Mapping[str, Sequence[_Answer]] = MappingProxyType({}),
    extra_callbacks: Sequence[CustomLogger] = (),
    request_route: str | None = None,
    last_queued_logging_runs_first: bool = False,
) -> _ProxiedCall:
    """Stream one /v1/messages call through the proxy's client-facing generator and the public Router, with Anthropic
    stood in at the HTTP transport: the n-th request a deployment gets reads answers[deployment][n] as its SSE body
    (raising any exception among its reads), or answers with that HTTP status when it is one. ``ordered`` gives the
    deployments the order they have in ``answers``; ``fallback_answers`` are a second model group the first falls back
    to. ``extra_callbacks`` join the logging callbacks. ``request_route`` is the route the caller's key authenticated
    on, which the proxy's handling of its own errors reads. ``last_queued_logging_runs_first`` holds the logging tasks
    the request queues and runs them last-queued first, instead of leaving their order to the logging worker. The
    spend rows are read where the base writes them: a failure an error frame marks is billed on the success path through
    ``proxy_logging_obj.db_spend_update_writer``, and a failure the router raised is billed through the request failure
    hook's own writer. Returns what the logging callbacks, the request failure hook and the spend writer saw, and the
    deployment each request reached."""
    from litellm.llms.custom_httpx import llm_http_handler
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy import proxy_server
    from litellm.router_utils.router_callbacks.track_deployment_metrics import (
        get_deployment_failures_for_current_minute,
    )

    reached: Final[list[str]] = []  # mutable-ok: the stand-in transport records each request it answers
    all_answers: Final = MappingProxyType({**answers, **fallback_answers})

    def anthropic(request: httpx.Request) -> httpx.Response:
        deployment: Final = request.url.host.removesuffix(".anthropic.test")
        reached.append(deployment)
        answer: Final = all_answers[deployment][reached.count(deployment) - 1]
        if isinstance(answer, int):
            return httpx.Response(
                answer,
                headers={"retry-after": "13"},
                json={"type": "error", "error": {"type": "rate_limit_error", "message": f"answered {answer}"}},
                request=request,
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=answer if isinstance(answer, bytes) else _reads(answer),
            request=request,
        )

    outcomes: Final = _StreamOutcomes()
    request_failures: Final = _RequestFailures()
    spend_rows: Final = _SpendRows()
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [outcomes, *extra_callbacks, request_failures, _ProxyDBLogger(spend_writer=lambda: spend_rows)],
    )
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        vars(proxy_server.proxy_logging_obj.db_spend_update_writer), "update_database", spend_rows.update_database
    )
    deployments: Final = (
        *((deployment, "claude") for deployment in answers),
        *((deployment, "claude-fallback") for deployment in fallback_answers),
    )
    router: Final = Router(
        model_list=[
            _anthropic_deployment(deployment, model_group, order if ordered else None)
            for order, (deployment, model_group) in enumerate(deployments, start=1)
        ],
        num_retries=num_retries,
        **({"fallbacks": [{"claude": ["claude-fallback"]}]} if fallback_answers else {}),
        **router_settings,
    )
    request_data: Final = _proxy_request()
    user: Final = UserAPIKeyAuth(api_key="sk-test-stream-outcome", request_route=request_route)
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    held_logging: Final = _HeldLoggingTasks()
    with (
        patch.object(
            llm_http_handler,
            "get_async_httpx_client",
            return_value=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        ),
        patch.object(GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue", held_logging)
        if last_queued_logging_runs_first
        else nullcontext(),
    ):
        delivered: Final = await _route_and_deliver(router, request_data, proxy_logging, user)
        for task in reversed(held_logging.tasks):
            await task
        await GLOBAL_LOGGING_WORKER.flush()
    return _ProxiedCall(
        heard=outcomes.heard,
        reached=tuple(reached),
        failures_counted=MappingProxyType(
            {deployment: get_deployment_failures_for_current_minute(router, deployment) for deployment in all_answers}
        ),
        request_failures=request_failures.statuses,
        rows=spend_rows.rows,
        delivered=delivered,
    )


def _messages_logging_obj(
    outcomes: _StreamOutcomes,
    call_type: str,
    metadata: Mapping[str, object],
    request_failure_hook: Callable[[Exception], Awaitable[None]] | None,
    callbacks: Sequence[CustomLogger] = (),
) -> LiteLLMLoggingObj:
    """The logging object of an Anthropic messages stream, reporting to `outcomes` and `callbacks`, with `metadata`
    as its call's metadata and `request_failure_hook`, when there is one, armed as the proxy arms it."""
    call_id: Final = str(uuid.uuid4())
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type=call_type,
        start_time=datetime.now(),
        litellm_call_id=call_id,
        function_id=call_id,
        dynamic_async_success_callbacks=[outcomes, *callbacks],
        dynamic_async_failure_callbacks=[outcomes, *callbacks],
    )
    logging_obj.update_environment_variables(
        model="claude-sonnet-4-5",
        user=None,
        optional_params={},
        litellm_params={"metadata": dict(metadata)},
        custom_llm_provider="anthropic",
    )
    logging_obj.on_detached_stream_failure = request_failure_hook
    return logging_obj


def _isolate_global_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the global success callbacks a prior routed call registered out of a hand-built logging object's dispatch,
    so only the dynamic callback on the object writes a row. ``function_setup`` registers the proxy cost callback into
    litellm's module-level lists, and a monkeypatch of ``litellm.callbacks`` does not undo that registration."""
    for name in (
        "callbacks",
        "success_callback",
        "_async_success_callback",
        "failure_callback",
        "_async_failure_callback",
    ):
        monkeypatch.setattr(litellm, name, [], raising=False)
    ProxyLogging._callback_capabilities_cache.clear()


async def _base_success_row(monkeypatch: pytest.MonkeyPatch, body: bytes) -> _SpendRow:
    """The spend row the base's success path writes for an Anthropic pass-through stream of ``body`` with no detached
    failure hook armed. The member never marks an unarmed stream, so this is the base's own row for the stream, the
    row an error-ended stream is logged as today."""
    from litellm.proxy import proxy_server

    _isolate_global_callbacks(monkeypatch)
    spend_rows: Final = _SpendRows()
    monkeypatch.setitem(
        vars(proxy_server.proxy_logging_obj.db_spend_update_writer), "update_database", spend_rows.update_database
    )
    logging_obj: Final = _messages_logging_obj(
        _StreamOutcomes(),
        call_type="pass_through_endpoint",
        metadata={"model_info": {"id": "hdo"}, "user_api_key": "sk-test-stream-outcome", "user_api_key_user_id": "u"},
        request_failure_hook=None,
        callbacks=(_ProxyDBLogger(),),
    )
    async for _ in PassThroughStreamingHandler.chunk_processor(
        response=_make_streaming_response([body]),
        request_body={"model": "claude-sonnet-4-5"},
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        start_time=datetime.now(),
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route="/anthropic/v1/messages",
    ):
        pass
    await GLOBAL_LOGGING_WORKER.flush()
    assert len(spend_rows.rows) == 1, "the base success path writes one row for the stream"
    return spend_rows.rows[0]


@pytest.mark.parametrize("line_break", [b"\n", b"\r\n", b"\r"], ids=["lf", "crlf", "cr"])
@pytest.mark.parametrize(
    ("error_type", "status"),
    [("api_error", 500), ("overloaded_error", 503), ("mystery_error", 500)],
    ids=["api_error", "overloaded_error", "undocumented"],
)
def test_the_decision_reads_the_last_whole_error_frame_under_any_line_break(
    line_break: bytes, error_type: str, status: int
):
    from litellm.proxy.common_utils.sse_keepalive import split_complete_sse_frames

    opening: Final = _frame("message_start", {"type": "message_start"}, line_break)
    error: Final = _frame("error", {"type": "error", "error": {"type": error_type, "message": "boom"}}, line_break)
    complete_frames, _ = split_complete_sse_frames(opening + error)

    assert PassThroughStreamingHandler._anthropic_error_ending(complete_frames) == (error_type, "boom", status)


@pytest.mark.parametrize("line_break", [b"\n", b"\r\n", b"\r"], ids=["lf", "crlf", "cr"])
def test_a_stream_that_went_past_its_error_frame_to_message_stop_has_no_error_ending(line_break: bytes):
    from litellm.proxy.common_utils.sse_keepalive import split_complete_sse_frames

    opening: Final = _frame("message_start", {"type": "message_start"}, line_break)
    error: Final = _frame("error", {"type": "error", "error": {"type": "api_error", "message": "boom"}}, line_break)
    stop: Final = _frame("message_stop", {"type": "message_stop"}, line_break)
    complete_frames, _ = split_complete_sse_frames(opening + error + stop)

    assert PassThroughStreamingHandler._anthropic_error_ending(complete_frames) is None


@pytest.mark.parametrize(
    ("line_break", "blank_line"),
    [(b"\n", b"\r\n"), (b"\n", b"\r"), (b"\r\n", b"\r")],
    ids=["lf-line-crlf-blank", "lf-line-cr-blank", "crlf-line-cr-blank"],
)
def test_a_stream_whose_frames_mix_line_endings_still_ends_on_its_last_frame(line_break: bytes, blank_line: bytes):
    """A frame whose own line ending differs from the blank line that closes it is still a whole frame: the blank line
    is any SSE line break followed by any other. Otherwise an error frame the stream went past reads as its ending."""
    from litellm.proxy.common_utils.sse_keepalive import split_complete_sse_frames

    error: Final = (
        b"event: error"
        + line_break
        + b'data: {"type": "error", "error": {"type": "api_error", "message": "boom"}}'
        + line_break
        + blank_line
    )
    stop: Final = _frame("message_stop", {"type": "message_stop"}, b"\n")
    complete_frames, _ = split_complete_sse_frames(error + stop)

    assert error in complete_frames, "the error frame is whole inside the complete frames"
    assert PassThroughStreamingHandler._anthropic_error_ending(complete_frames) is None


@pytest.mark.parametrize(
    "echoed",
    [
        "rejected input_value='SECRET-PROMPT-TEXT'",
        "rejected request {'messages': [{'content': 'SECRET-PROMPT-TEXT'}]}",
        'rejected request {"messages": [{"content": "SECRET-PROMPT-TEXT"}]}',
    ],
    ids=["pydantic-input-value", "single-quoted-messages-key", "double-quoted-messages-key"],
)
def test_the_mark_redacts_an_echoed_prompt_out_of_the_frames_message(monkeypatch: pytest.MonkeyPatch, echoed: str):
    """A provider's error message can echo the request body. The spend log must store it the way the proxy's own
    failure writer stores one: the provider's message, as sent, through the spend-log sanitizer, which redacts the
    echoed input when prompts are not stored in spend logs. Wrapping the message in JSON first would escape the double
    quotes of a ``"messages"`` key and slip it past the sanitizer."""
    from litellm.proxy.spend_tracking import spend_tracking_utils

    monkeypatch.setattr(spend_tracking_utils, "should_store_prompts_and_responses_in_spend_logs", lambda: False)
    logging_obj: Final = _messages_logging_obj(_StreamOutcomes(), "anthropic_messages", {}, None)
    logging_obj.model_call_details["litellm_params"] = {"metadata": {"user_api_key": "sk"}}

    PassThroughStreamingHandler._mark_stream_failure(logging_obj, ("invalid_request_error", echoed, 400))

    error_information: Final = logging_obj.model_call_details["litellm_params"]["metadata"]["error_information"]
    assert "SECRET-PROMPT-TEXT" not in json.dumps(error_information), "the echoed prompt is redacted"
    assert error_information["error_code"] == "400"
    assert error_information["error_class"] == "invalid_request_error"


def test_an_error_frame_missing_its_closing_blank_line_is_not_a_whole_frame():
    from litellm.proxy.common_utils.sse_keepalive import split_complete_sse_frames

    complete_frames, tail = split_complete_sse_frames(_MESSAGE_OPENING + _API_ERROR_FRAME.rstrip(b"\n"))

    assert _API_ERROR_FRAME.rstrip(b"\n") in tail
    assert PassThroughStreamingHandler._anthropic_error_ending(complete_frames) is None


@pytest.mark.parametrize("blank_line", [b"\r\n", b"\r"], ids=["lf-line-crlf-blank", "lf-line-cr-blank"])
def test_a_final_error_frame_closed_by_a_mixed_blank_line_is_the_ending(blank_line: bytes):
    """The stream's own last frame, closed by a blank line that mixes endings, is whole, though the shared frame split
    leaves it in its unfinished tail; and a partial frame after an error frame leaves the error frame the last whole
    one."""
    opening: Final = _frame("message_start", {"type": "message_start"}, b"\n")
    error: Final = (
        b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}\n'
        + blank_line
    )

    assert PassThroughStreamingHandler._anthropic_error_ending(opening + error) == ("overloaded_error", "busy", 503)
    assert PassThroughStreamingHandler._anthropic_error_ending(opening + error + b"event: mess") == (
        "overloaded_error",
        "busy",
        503,
    )


@pytest.mark.parametrize("extra", [b"\n\n", b"\r\n\r\n"], ids=["two-lf-blank-lines", "two-crlf-blank-lines"])
def test_an_error_frame_followed_by_extra_blank_lines_is_still_the_ending(extra: bytes):
    """Blank lines after the frame's own closing blank line close no frame of their own, so the error frame before
    them stays the last whole frame."""
    opening: Final = _frame("message_start", {"type": "message_start"}, b"\n")
    error: Final = _frame("error", {"type": "error", "error": {"type": "api_error", "message": "boom"}}, b"\n")

    assert PassThroughStreamingHandler._anthropic_error_ending(opening + error + extra) == ("api_error", "boom", 500)


@pytest.mark.parametrize("bucket_name", ["litellm_metadata", "metadata"])
def test_the_mark_writes_the_frames_status_and_type_into_the_spend_bucket(bucket_name: str):
    logging_obj: Final = _messages_logging_obj(_StreamOutcomes(), "anthropic_messages", {}, None)
    logging_obj.model_call_details["litellm_params"] = {bucket_name: {"user_api_key": "sk"}}

    PassThroughStreamingHandler._mark_stream_failure(logging_obj, ("overloaded_error", "boom", 503))

    bucket: Final = logging_obj.model_call_details["litellm_params"][bucket_name]
    assert bucket["status"] == "failure"
    assert bucket["error_information"]["error_code"] == "503"
    assert bucket["error_information"]["error_class"] == "overloaded_error"
    assert bucket["error_information"]["llm_provider"] == logging_obj.model_call_details["custom_llm_provider"], (
        "the mark names the provider of the stream that sent the frame"
    )


def test_the_mark_lands_in_the_litellm_metadata_bucket_the_spend_log_reads_first():
    logging_obj: Final = _messages_logging_obj(_StreamOutcomes(), "anthropic_messages", {}, None)
    logging_obj.model_call_details["litellm_params"] = {
        "litellm_metadata": {"user_api_key": "sk"},
        "metadata": {"user_api_key": "sk"},
    }

    PassThroughStreamingHandler._mark_stream_failure(logging_obj, ("api_error", "boom", 500))

    params: Final = logging_obj.model_call_details["litellm_params"]
    assert params["litellm_metadata"]["status"] == "failure", "the bucket get_litellm_metadata_from_kwargs reads"
    assert "status" not in params["metadata"]


def test_a_stream_that_ends_on_another_error_frame_logs_the_failure_of_its_last_frame() -> None:
    forwarded: Final = anthropic_error_frame_exception(
        "overloaded_error", "the router read this", 503, "claude-test", llm_provider="bedrock"
    )

    ending: Final = PassThroughStreamingHandler.anthropic_stream_ending_failure(
        forwarded, (_MESSAGE_OPENING, _API_ERROR_FRAME)
    )

    assert anthropic_error_frame_of(ending) == ("api_error", "the deployment answered api_error", 500)
    assert getattr(ending, "llm_provider", None) == "bedrock", "the last frame's failure keeps the serving provider"


def test_a_stream_that_ends_on_the_forwarded_frame_logs_the_forwarded_failure_itself() -> None:
    forwarded: Final = anthropic_error_frame_exception(
        "api_error", "the deployment answered api_error", 500, "claude-test"
    )

    ending: Final = PassThroughStreamingHandler.anthropic_stream_ending_failure(
        forwarded, (_MESSAGE_OPENING, _API_ERROR_FRAME)
    )

    assert ending is forwarded


@pytest.mark.parametrize(("error_type", "status"), [("api_error", 500), ("overloaded_error", 503)])
def test_an_error_framed_attempts_own_row_carries_its_frames_status_and_type(error_type: str, status: int) -> None:
    failure: Final = anthropic_error_frame_exception(error_type, "boom", status, "claude-test")

    row: Final = _failed_attempt_row({"litellm_params": {"metadata": {"user_api_key": "sk"}}}, failure)

    error_information: Final = row["litellm_params"]["metadata"]["error_information"]
    mapped: Final = StandardLoggingPayloadSetup.get_error_information(original_exception=failure)
    assert (error_information["error_code"], error_information["error_class"]) == (str(status), error_type)
    assert mapped["llm_provider"], "the mapped exception names the provider that sent the frame"
    assert error_information["llm_provider"] == mapped["llm_provider"], "the row keeps the failure's provider"
    assert type(failure).__name__ == "InternalServerError", "the exception stays the class a retry policy reads"


@pytest.mark.asyncio
async def test_a_deferred_stream_past_its_forwarded_error_frame_parks_its_success_and_keeps_no_failure() -> None:
    logging_obj: Final = _messages_logging_obj(
        _StreamOutcomes(), "anthropic_messages", {"user_api_key": "sk"}, AsyncMock()
    )
    logging_obj.forward_stream_failure(
        anthropic_error_frame_exception("api_error", "the deployment answered api_error", 500, "claude-sonnet-4-5")
    )
    stream: Final = PassThroughStreamingHandler.chunk_processor(
        response=_make_streaming_response([_MESSAGE_OPENING, _API_ERROR_FRAME, _WHOLE_MESSAGE]),
        request_body={"model": "claude-sonnet-4-5"},
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        start_time=datetime.now(timezone.utc),
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        route_streaming_logging=AsyncMock(),
    )
    ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
        response=stream, route_type="anthropic_messages", user_api_key_dict=MagicMock(), logging_obj=logging_obj
    )

    delivered: Final = [chunk async for chunk in stream]

    assert delivered == [_MESSAGE_OPENING, _API_ERROR_FRAME, _WHOLE_MESSAGE]
    (parked_success,) = logging_obj._deferred_stream_complete_args
    parked_success.close()
    assert logging_obj.take_forwarded_stream_failure() is None, "no failure is left for the router to log"


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred_dispatch_armed", [False, True], ids=["unarmed", "armed"])
async def test_a_non_anthropic_stream_logs_the_failure_forwarded_to_it(deferred_dispatch_armed: bool) -> None:
    """The last-frame decision reads Anthropic `event: error` frames, so it decides only an Anthropic stream's ending.
    Another endpoint's stream logs the failure forwarded to it, and not a success."""
    hook: Final = _FailureHookStatuses()
    logging_obj: Final = _messages_logging_obj(_StreamOutcomes(), "aresponses", {"user_api_key": "sk"}, hook)
    logging_obj.forward_stream_failure(
        litellm.ServiceUnavailableError(message="the deployment went away", llm_provider="openai", model="gpt-test")
    )
    route: Final = _LoggedStreams()
    stream: Final = PassThroughStreamingHandler.chunk_processor(
        response=_make_streaming_response(_openai_passthrough_stream_chunks()),
        request_body={"model": "gpt-test"},
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.OPENAI,
        start_time=datetime.now(timezone.utc),
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route="/v1/responses",
        route_streaming_logging=route,
    )
    if deferred_dispatch_armed:
        ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
            response=stream, route_type="aresponses", user_api_key_dict=MagicMock(), logging_obj=logging_obj
        )

    delivered: Final = [chunk async for chunk in stream]
    await GLOBAL_LOGGING_WORKER.flush()

    assert delivered == _openai_passthrough_stream_chunks()
    assert hook.statuses == (503,), "the forwarded failure is logged"
    assert route.streams == (), "and the stream is not logged a success"


@pytest.mark.asyncio
@pytest.mark.parametrize(("error_type", "status"), [("api_error", 500), ("overloaded_error", 503)])
async def test_an_error_ended_stream_is_a_failure_row_billed_as_the_base_success_row(
    monkeypatch: pytest.MonkeyPatch, error_type: str, status: int
):
    body: Final = _MESSAGE_OPENING + _error_frame(error_type)
    call: Final = await _stream_through_proxy(monkeypatch, {"hdo": [body]}, num_retries=0)
    base: Final = await _base_success_row(monkeypatch, body)

    assert _error_frame(error_type) in call.delivered, "the client got the deployment's error frame"
    assert [(row.status, row.error_code, row.error_class) for row in call.rows] == [
        ("failure", str(status), error_type)
    ]
    assert (call.rows[0].spend, call.rows[0].total_tokens) == (base.spend, base.total_tokens), (
        "billed exactly as the base's own success row for the same stream"
    )
    assert (base.status, base.error_code) == ("success", None), "the defect: the base logs this very stream a success"


@pytest.mark.asyncio
async def test_a_redacted_thinking_stream_that_ends_on_an_error_frame_is_a_failure_row(monkeypatch: pytest.MonkeyPatch):
    body: Final = _MESSAGE_OPENING + _REDACTED_THINKING_BLOCK + _API_ERROR_FRAME
    call: Final = await _stream_through_proxy(monkeypatch, {"hdo": [body]}, num_retries=0)
    base: Final = await _base_success_row(monkeypatch, body)

    assert [(row.status, row.error_code) for row in call.rows] == [("failure", "500")]
    assert (call.rows[0].spend, call.rows[0].total_tokens) == (base.spend, base.total_tokens)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("before_the_frame", "num_retries"),
    [(_MESSAGE_OPENING, 0), (_MESSAGE_OPENING + _CONTENT_STARTED, 1)],
    ids=["no-retry-left", "after-content"],
)
async def test_an_error_frame_split_across_transport_reads_is_still_the_ending(
    monkeypatch: pytest.MonkeyPatch, before_the_frame: bytes, num_retries: int
) -> None:
    """A stream the router can no longer retry reads an error frame whose data line two transport reads split. The
    frame still ends the stream, so its callbacks hear the failure event its spend row records."""
    call: Final = await _stream_through_proxy(
        monkeypatch, {"hdo": [(before_the_frame + _API_ERROR_HEAD, _API_ERROR_TAIL)]}, num_retries=num_retries
    )

    assert [(row.status, row.error_code) for row in call.rows] == [("failure", "500")]
    assert call.heard == (("failure", "hdo", 500),), "the callbacks hear the failure the row records"


@pytest.mark.asyncio
async def test_a_committed_stream_carries_a_bounded_unfinished_line_and_still_hears_a_split_error_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stream the router can no longer retry sends one content line longer than the router's carry limit across many
    transport reads, then an error frame whose data line two reads split. What the router carries from one read into
    the next stays within the limit, and the split frame still ends the stream."""
    from litellm import router as router_module

    parse_window: Final = router_module._anthropic_stream_parse_window
    carried: Final[list[int]] = []  # mutable-ok: the spy records the line each read had carried in

    def recording_parse_window(
        chunk: object, buffered_chunks: tuple[object, ...], unfinished_line: bytes, has_generated_content: bool
    ) -> object:
        carried.append(len(unfinished_line))
        return parse_window(chunk, buffered_chunks, unfinished_line, has_generated_content)

    monkeypatch.setattr(router_module, "_anthropic_stream_parse_window", recording_parse_window)
    limit: Final = router_module.MAX_UNFINISHED_ANTHROPIC_SSE_LINE_BYTES
    long_delta: Final = _anthropic_sse(
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "y" * (4 * limit)}},
    )
    reads: Final = tuple(long_delta[start : start + 4096] for start in range(0, len(long_delta), 4096))

    call: Final = await _stream_through_proxy(
        monkeypatch,
        {"hdo": [(_MESSAGE_OPENING + _CONTENT_STARTED, *reads, _API_ERROR_HEAD, _API_ERROR_TAIL)]},
        num_retries=0,
    )

    assert len(carried) >= len(reads), "each transport read reached the router's parse"
    assert 0 < max(carried) <= limit, "the router carries unfinished lines, and never more than its limit"
    assert [(row.status, row.error_code) for row in call.rows] == [("failure", "500")]
    assert call.heard == (("failure", "hdo", 500),), "the split error frame after the long line still ends the stream"


@pytest.mark.asyncio
async def test_an_error_frame_the_stream_went_past_to_message_stop_stays_a_success(monkeypatch: pytest.MonkeyPatch):
    call: Final = await _stream_through_proxy(
        monkeypatch, {"hdo": [_MESSAGE_OPENING + _API_ERROR_FRAME + _WHOLE_MESSAGE]}, num_retries=0
    )

    assert call.heard == (("success", "hdo", None),), "the stream ended on message_stop, not the error frame"
    assert [row.status for row in call.rows] == ["success"]


@pytest.mark.asyncio
async def test_a_message_stop_stream_stays_a_success_with_no_failure_row(monkeypatch: pytest.MonkeyPatch):
    call: Final = await _stream_through_proxy(monkeypatch, {"hdo": [_MESSAGE_OPENING + _WHOLE_MESSAGE]}, num_retries=0)

    assert call.heard == (("success", "hdo", None),)
    assert [row.status for row in call.rows] == ["success"]
    assert call.request_failures == ()


@pytest.mark.asyncio
async def test_an_error_frame_missing_its_closing_blank_line_leaves_the_stream_a_success(
    monkeypatch: pytest.MonkeyPatch,
):
    call: Final = await _stream_through_proxy(
        monkeypatch, {"hdo": [_MESSAGE_OPENING + _API_ERROR_FRAME.rstrip(b"\n")]}, num_retries=0
    )

    assert call.heard == (("success", "hdo", None),), "a partial last frame leaves the opening as the last whole event"
    assert [row.status for row in call.rows] == ["success"]


@pytest.mark.asyncio
async def test_an_error_ended_stream_settles_the_reservation_once_on_the_success_path(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy import proxy_server

    outcomes: Final = _StreamOutcomes()
    hook: Final = _FailureHookStatuses()
    reservation: Final = {"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": False}
    _isolate_global_callbacks(monkeypatch)
    spend_rows: Final = _SpendRows()
    monkeypatch.setitem(
        vars(proxy_server.proxy_logging_obj.db_spend_update_writer), "update_database", spend_rows.update_database
    )
    logging_obj: Final = _messages_logging_obj(
        outcomes,
        call_type="pass_through_endpoint",
        metadata={
            "model_info": {"id": "hdo"},
            "user_api_key": "sk-test-stream-outcome",
            "user_api_key_user_id": "u",
            "user_api_key_budget_reservation": reservation,
        },
        request_failure_hook=hook,
        callbacks=(_ProxyDBLogger(),),
    )
    async for _ in PassThroughStreamingHandler.chunk_processor(
        response=_make_streaming_response([_MESSAGE_OPENING, _API_ERROR_FRAME]),
        request_body={"model": "claude-sonnet-4-5"},
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        start_time=datetime.now(),
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route="/v1/messages",
    ):
        pass
    await GLOBAL_LOGGING_WORKER.flush()

    assert [row.status for row in spend_rows.rows] == ["failure"], "the error frame makes the request a failure"
    assert outcomes.heard == (("success", "hdo", None),), "the per-attempt callbacks still hear the success event"
    assert hook.statuses == (), "the request failure hook does not run, so nothing settles the reservation twice"
    assert reservation["finalized"] is True, "the success path settled the reservation once"
    assert reservation["callback_bound"] is True


@pytest.mark.asyncio
async def test_an_anthropic_pass_through_stream_that_ends_on_an_error_frame_stays_a_success(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.proxy import proxy_server

    outcomes: Final = _StreamOutcomes()
    _isolate_global_callbacks(monkeypatch)
    spend_rows: Final = _SpendRows()
    monkeypatch.setitem(
        vars(proxy_server.proxy_logging_obj.db_spend_update_writer), "update_database", spend_rows.update_database
    )
    logging_obj: Final = _messages_logging_obj(
        outcomes,
        call_type="pass_through_endpoint",
        metadata={"model_info": {"id": "hdo"}, "user_api_key": "sk-test-stream-outcome", "user_api_key_user_id": "u"},
        request_failure_hook=None,
        callbacks=(_ProxyDBLogger(),),
    )
    async for _ in PassThroughStreamingHandler.chunk_processor(
        response=_make_streaming_response([_MESSAGE_OPENING, _API_ERROR_FRAME]),
        request_body={"model": "claude-sonnet-4-5"},
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        start_time=datetime.now(),
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route="/anthropic/v1/messages",
    ):
        pass
    await GLOBAL_LOGGING_WORKER.flush()

    assert outcomes.heard == (("success", "hdo", None),), "the pass-through route logs its stream as it always did"
    assert [row.status for row in spend_rows.rows] == ["success"], "no detached failure hook is armed, so no mark"


class _LoggedStreams:
    """Stands in for the end-of-stream logging route: the bytes of each stream whose logging ran."""

    def __init__(self) -> None:
        self.streams: tuple[bytes, ...] = ()

    async def __call__(
        self,
        *,
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: Mapping[str, object],
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: Sequence[bytes],
        end_time: datetime,
    ) -> None:
        self.streams = (*self.streams, b"".join(raw_bytes))


_SERVED_MESSAGE: Final = _message_opening(40) + _WHOLE_MESSAGE
_RECOVERY_PING: Final = _anthropic_sse("ping", {"type": "ping"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("armed", "later_stream", "recovery_prefix", "logged"),
    [
        (True, True, (), (_SERVED_MESSAGE,)),
        (True, True, (_SERVED_MESSAGE,), (_SERVED_MESSAGE,)),
        (True, True, (_SERVED_MESSAGE[:20], _SERVED_MESSAGE[20:]), (_SERVED_MESSAGE,)),
        (True, True, (_RECOVERY_PING,), (_MESSAGE_OPENING + _API_ERROR_FRAME, _RECOVERY_PING)),
        (True, True, (_RECOVERY_PING[:6], _RECOVERY_PING[6:]), (_MESSAGE_OPENING + _API_ERROR_FRAME, _RECOVERY_PING)),
        (True, False, (), (_MESSAGE_OPENING + _API_ERROR_FRAME,)),
        (False, True, (), (_SERVED_MESSAGE, _MESSAGE_OPENING + _API_ERROR_FRAME)),
    ],
    ids=[
        "routed-later-stream",
        "routed-client-disconnect",
        "routed-client-disconnect-split-message",
        "routed-client-disconnect-after-ping",
        "routed-client-disconnect-after-split-ping",
        "routed-params-rebuilt-without-a-later-stream",
        "unrouted-later-stream",
    ],
)
async def test_a_routed_requests_stream_leaves_its_logging_to_a_later_stream_on_the_same_logging_object(
    armed: bool, later_stream: bool, recovery_prefix: tuple[bytes, ...], logged: tuple[bytes, ...]
) -> None:
    """A recovery and its framed predecessor share a Logging object. If the client disconnects while the recovery
    is yielding, the router can close the framed stream first. A recovery that has read a message owns the one
    success-path bill. Keepalives, rebuilt proxy parameters with no recovery, and unarmed streams do not claim it."""
    logging_obj: Final = _messages_logging_obj(
        _StreamOutcomes(),
        "anthropic_messages",
        {"model_info": {"id": "hdo"}},
        _FailureHookStatuses() if armed else None,
    )
    route: Final = _LoggedStreams()

    def relay(reads: Sequence[bytes]) -> AsyncGenerator[bytes, None]:
        return PassThroughStreamingHandler.chunk_processor(
            response=_make_streaming_response(list(reads)),
            request_body={"model": "claude-sonnet-4-5"},
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(timezone.utc),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/v1/messages",
            route_streaming_logging=route,
        )

    framed: Final = relay((_MESSAGE_OPENING, _API_ERROR_FRAME))
    assert [await anext(framed), await anext(framed)] == [_MESSAGE_OPENING, _API_ERROR_FRAME]
    logging_obj.update_environment_variables(
        model="claude-sonnet-4-5",
        user=None,
        optional_params={},
        litellm_params={"metadata": {"model_info": {"id": "hdo-2"}}},
        custom_llm_provider="anthropic",
    )
    if recovery_prefix:
        recovery: Final = relay((*recovery_prefix, _CONTENT_STARTED))
        for chunk in recovery_prefix:
            assert await anext(recovery) == chunk
        await framed.aclose()
        await recovery.aclose()
    else:
        if later_stream:
            assert [chunk async for chunk in relay((_SERVED_MESSAGE,))] == [_SERVED_MESSAGE]
        await framed.aclose()
    await GLOBAL_LOGGING_WORKER.flush()

    assert sorted(route.streams) == sorted(logged)


@pytest.mark.asyncio
@pytest.mark.parametrize(("error_type", "status"), [("api_error", 500), ("overloaded_error", 503)])
@pytest.mark.parametrize(("recovery", "served_by"), [("retry", "hdo"), ("fallback", "recovery")])
async def test_an_attempt_that_serves_the_request_after_an_error_framed_attempt_writes_its_own_success_row(
    monkeypatch: pytest.MonkeyPatch, recovery: str, served_by: str, error_type: str, status: int
) -> None:
    """A router retry or fallback on an error frame before content serves the request. The serving attempt writes the
    request's row, billed at the 42 tokens the serving stream reported, and the framed attempt writes its own
    -attempt-0 failure row under its frame's status and type, billed at its own 11."""
    framed: Final = (_MESSAGE_OPENING, _error_frame(error_type))
    call: Final = (
        await _stream_through_proxy(monkeypatch, {"hdo": [framed, _SERVED_MESSAGE]}, num_retries=1, ordered=True)
        if recovery == "retry"
        else await _stream_through_proxy(
            monkeypatch, {"hdo": [framed]}, num_retries=0, fallback_answers={"recovery": [_SERVED_MESSAGE]}
        )
    )
    served: Final = await _base_success_row(monkeypatch, _SERVED_MESSAGE)
    framed_alone: Final = await _base_success_row(monkeypatch, b"".join(framed))

    assert call.reached == ("hdo", served_by)
    assert _WHOLE_MESSAGE in call.delivered, "the client got the served stream"
    assert _error_frame(error_type) not in call.delivered, "and not the framed attempt's error frame"
    assert [(row.model_id, row.status, row.error_code, row.error_class) for row in call.rows] == [
        ("hdo", "failure", str(status), error_type),
        (served_by, "success", None, None),
    ]
    assert [(row.spend, row.total_tokens) for row in call.rows] == [
        (framed_alone.spend, framed_alone.total_tokens),
        (served.spend, served.total_tokens),
    ], "each attempt billed at its own stream's usage"
    request_id: Final = call.rows[1].request_id
    assert [row.request_id for row in call.rows] == [f"{request_id}-attempt-0", request_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(("recovery", "served_by"), [("retry", "hdo"), ("fallback", "recovery")])
@pytest.mark.parametrize("frame_end", [b"\n\n", b"\n\r\n"], ids=["lf", "mixed"])
async def test_a_served_request_bills_the_serving_stream_when_the_framed_attempts_logging_would_run_first(
    monkeypatch: pytest.MonkeyPatch, recovery: str, served_by: str, frame_end: bytes
) -> None:
    """v1.106.3 queues the framed attempt's logging after the serving stream's and lets whichever task runs first write
    the request's one row. Running them last-queued first forces the order in which the framed attempt's 11 tokens win.
    The serving stream's task is the only one queued here, so the request's row bills the serving stream's 12 tokens,
    and the framed attempt's 11 go to its own -attempt-0 failure row."""
    framed: Final = (_MESSAGE_OPENING, _error_frame("overloaded_error"))
    served_body: Final = (_MESSAGE_OPENING + _WHOLE_MESSAGE).replace(b"\n\n", frame_end)
    call: Final = (
        await _stream_through_proxy(
            monkeypatch,
            {"hdo": [framed, served_body]},
            num_retries=1,
            ordered=True,
            last_queued_logging_runs_first=True,
        )
        if recovery == "retry"
        else await _stream_through_proxy(
            monkeypatch,
            {"hdo": [framed]},
            num_retries=0,
            fallback_answers={"recovery": [served_body]},
            last_queued_logging_runs_first=True,
        )
    )
    served: Final = await _base_success_row(monkeypatch, served_body)
    framed_alone: Final = await _base_success_row(monkeypatch, b"".join(framed))

    assert served.total_tokens != framed_alone.total_tokens, "the two streams report different usage"
    assert [(row.model_id, row.status, row.spend, row.total_tokens) for row in call.rows] == [
        ("hdo", "failure", framed_alone.spend, framed_alone.total_tokens),
        (served_by, "success", served.spend, served.total_tokens),
    ]
    request_id: Final = call.rows[1].request_id
    assert [row.request_id for row in call.rows] == [f"{request_id}-attempt-0", request_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(("error_type", "status"), [("api_error", 500), ("overloaded_error", 503)])
async def test_a_request_whose_retries_run_out_on_error_frames_writes_the_last_attempts_failure_row(
    monkeypatch: pytest.MonkeyPatch, error_type: str, status: int
) -> None:
    """Each error-framed attempt writes a failure row under its frame's status and type. The request's row bills the
    last attempt's 41 tokens, and the first attempt's 11 go to its own -attempt-0 row."""
    first: Final = (_MESSAGE_OPENING, _error_frame(error_type))
    last_reads: Final = (_message_opening(40), _error_frame(error_type))
    call: Final = await _stream_through_proxy(monkeypatch, {"hdo": [first, last_reads]}, num_retries=1, ordered=True)
    last: Final = await _base_success_row(monkeypatch, b"".join(last_reads))
    first_alone: Final = await _base_success_row(monkeypatch, b"".join(first))

    assert call.reached == ("hdo", "hdo")
    assert _error_frame(error_type) in call.delivered, "the last attempt's error frame reached the client"
    assert [(row.model_id, row.status, row.error_code, row.error_class) for row in call.rows] == [
        ("hdo", "failure", str(status), error_type),
        ("hdo", "failure", str(status), error_type),
    ]
    assert [(row.spend, row.total_tokens) for row in call.rows] == [
        (last.spend, last.total_tokens),
        (first_alone.spend, first_alone.total_tokens),
    ], "the request's row billed at the last attempt's 41 tokens, the first attempt's own row at its 11"
    request_id: Final = call.rows[0].request_id
    assert [row.request_id for row in call.rows] == [request_id, f"{request_id}-attempt-0"]


@pytest.mark.asyncio
async def test_a_framed_attempt_whose_fallback_fails_before_its_stream_logs_its_own_row_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fallback opened on the request's Logging object and failed before its stream, so no later stream took over:
    the framed attempt logs its own row, billed at its usage as v1.106.3 bills it and marked a failure under its
    frame's status. The router then raises the framed attempt's error, not the fallback's 401, and the proxy's request
    failure hook writes it as a $0 failure row under the same frame."""
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server, "general_settings", {**proxy_server.general_settings, "store_prompts_in_spend_logs": True}
    )
    call: Final = await _stream_through_proxy(
        monkeypatch,
        {"hdo": [(_MESSAGE_OPENING, _error_frame("overloaded_error"))]},
        num_retries=0,
        fallback_answers={"recovery": [401]},
    )
    framed: Final = await _base_success_row(monkeypatch, _MESSAGE_OPENING + _error_frame("overloaded_error"))
    framed_rows: Final = [row for row in call.rows if row.spend]
    raised_rows: Final = [row for row in call.rows if not row.spend]

    assert call.reached == ("hdo", "recovery")
    assert [(row.status, row.error_code, row.error_class, row.spend, row.total_tokens) for row in framed_rows] == [
        ("failure", "503", "overloaded_error", framed.spend, framed.total_tokens)
    ]
    assert [(row.status, row.error_code, row.error_class) for row in raised_rows] == [
        ("failure", "503", "overloaded_error")
    ], "the router raises the framed attempt's frame, not the fallback's 401"
    assert "the deployment answered overloaded_error" in str(raised_rows[0].error_message)


@pytest.mark.asyncio
@pytest.mark.parametrize(("recovery", "next_deployment"), [("retry", "hdo"), ("fallback", "recovery")])
@pytest.mark.parametrize("sends_content", [False, True], ids=["first-read", "after-content"])
async def test_a_later_stream_read_error_does_not_drop_the_framed_attempts_bill(
    monkeypatch: pytest.MonkeyPatch, recovery: str, next_deployment: str, sends_content: bool
) -> None:
    framed: Final = (_MESSAGE_OPENING, _API_ERROR_FRAME)
    prefix: Final = (_message_opening(40), _CONTENT_STARTED) if sends_content else ()
    failed: Final = (*prefix, httpx.ReadError("peer reset"))
    call: Final = (
        await _stream_through_proxy(monkeypatch, {"hdo": [framed, failed]}, num_retries=1, ordered=True)
        if recovery == "retry"
        else await _stream_through_proxy(
            monkeypatch, {"hdo": [framed]}, num_retries=0, fallback_answers={"recovery": [failed]}
        )
    )
    original_bill: Final = await _base_success_row(monkeypatch, b"".join(framed))

    assert call.reached == ("hdo", next_deployment)
    assert len(call.rows) == 2
    first: Final = [row for row in call.rows if row.error_class == "api_error"]
    later: Final = [row for row in call.rows if row.error_class != "api_error"]
    assert original_bill.spend > 0
    assert [(r.status, r.error_code, r.total_tokens, r.spend) for r in first] == [
        ("failure", "500", 11, original_bill.spend)
    ]
    [read_error] = later
    assert read_error.status == "failure"
    if sends_content:
        assert read_error.total_tokens == 41
        assert read_error.spend > 0
    else:
        assert read_error.spend == 0


class _RejectingStreamHook(CustomLogger):
    """A proxy streaming hook that rejects the stream with the proxy's own error once content arrives."""

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[bytes], request_data: Mapping[str, object]
    ) -> AsyncGenerator[bytes, None]:
        async for chunk in response:
            if b"content_block_delta" in chunk:
                raise ProxyException(message="guardrail refused", type="policy", param="none", code=400)
            yield chunk


@pytest.mark.asyncio
async def test_a_stream_the_proxy_rejects_with_its_own_error_keeps_the_row_that_bills_its_provider_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The proxy's handling of its own error writes new litellm_params on the request's Logging object, as a later
    attempt does, but opens no later stream, so the stream that read the provider still logs its row."""
    reads: Final = (_MESSAGE_OPENING, _CONTENT_STARTED, _anthropic_sse("message_stop", {"type": "message_stop"}))
    call: Final = await _stream_through_proxy(
        monkeypatch,
        {"hdo": [reads]},
        num_retries=0,
        extra_callbacks=(_RejectingStreamHook(),),
        request_route="/v1/messages",
    )
    read: Final = await _base_success_row(monkeypatch, _MESSAGE_OPENING + _CONTENT_STARTED)

    assert call.reached == ("hdo",)
    assert sorted((row.status, row.error_code, row.spend, row.total_tokens) for row in call.rows) == [
        ("failure", "400", 0, 0),
        ("success", None, read.spend, read.total_tokens),
    ]


class _SloStatuses(CustomLogger):
    """The status on the standard logging object each success or failure event carried, which LiteLLM's own
    prometheus callback reads to count the request."""

    def __init__(self) -> None:
        super().__init__()
        self.statuses: tuple[object, ...] = ()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record(kwargs)

    def _record(self, kwargs: Mapping[str, object]) -> None:
        standard_logging_object: Final = kwargs.get("standard_logging_object")
        status: Final = standard_logging_object.get("status") if isinstance(standard_logging_object, Mapping) else None
        self.statuses = (*self.statuses, status)


_ERROR_ENDED_ANSWERS: Final = pytest.mark.parametrize(
    "answer",
    [_MESSAGE_OPENING + _API_ERROR_FRAME, (_MESSAGE_OPENING + _API_ERROR_HEAD, _API_ERROR_TAIL)],
    ids=["one-read", "split-read"],
)


@pytest.mark.asyncio
@_ERROR_ENDED_ANSWERS
async def test_an_error_ended_streams_per_attempt_callbacks_hear_its_failure_event(
    monkeypatch: pytest.MonkeyPatch, answer: _Answer
) -> None:
    call: Final = await _stream_through_proxy(monkeypatch, {"hdo": [answer]}, num_retries=0)

    assert call.heard == (("failure", "hdo", 500),)


@pytest.mark.asyncio
@_ERROR_ENDED_ANSWERS
async def test_an_error_ended_streams_standard_logging_object_status_is_failure(
    monkeypatch: pytest.MonkeyPatch, answer: _Answer
) -> None:
    slo: Final = _SloStatuses()
    await _stream_through_proxy(monkeypatch, {"hdo": [answer]}, num_retries=0, extra_callbacks=(slo,))

    assert slo.statuses == ("failure",)


@pytest.mark.asyncio
async def test_an_error_frame_after_content_adds_no_router_failure_count(monkeypatch: pytest.MonkeyPatch):
    # Known limit, unchanged from the base: the router stops counting a stream's failures at the first content delta,
    # so an error frame after content counts zero, and the member adds nothing. Green on v1.106.3's handler and the head.
    call: Final = await _stream_through_proxy(
        monkeypatch, {"hdo": [_MESSAGE_OPENING + _CONTENT_STARTED + _API_ERROR_FRAME]}, num_retries=0
    )

    assert call.failures_counted == {"hdo": 0}


@pytest.mark.asyncio
async def test_an_error_ended_stream_does_not_run_the_proxy_request_failure_hook(monkeypatch: pytest.MonkeyPatch):
    # Known limit, unchanged from the base: an error-framed stream that raised nothing never reaches the proxy's
    # request failure hook, so the hook does not run. Green on v1.106.3's handler and on the member head.
    _isolate_global_callbacks(monkeypatch)
    hook: Final = _FailureHookStatuses()
    logging_obj: Final = _messages_logging_obj(
        _StreamOutcomes(), "anthropic_messages", {"model_info": {"id": "hdo"}}, hook
    )
    async for _ in PassThroughStreamingHandler.chunk_processor(
        response=_make_streaming_response([_MESSAGE_OPENING, _API_ERROR_FRAME]),
        request_body={"model": "claude-sonnet-4-5"},
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        start_time=datetime.now(),
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
    ):
        pass
    await GLOBAL_LOGGING_WORKER.flush()

    assert hook.statuses == ()
