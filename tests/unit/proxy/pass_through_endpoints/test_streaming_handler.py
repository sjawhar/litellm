import json
import logging
from collections.abc import Iterator
from datetime import datetime
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.anthropic.common_utils import anthropic_error_frame_exception
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
    VertexPassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.streaming_handler import (
    PassThroughStreamContext,
    PassThroughStreamingHandler,
)
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType

MODEL = "gemini-stream-pricing-probe"
PROMPT_TOKENS = 1000
COMPLETION_TOKENS = 1000
GEMINI_INPUT_RATE = 1e-07
GEMINI_OUTPUT_RATE = 4e-07
VERTEX_INPUT_RATE = 1.5e-07
VERTEX_OUTPUT_RATE = 6e-07
GEMINI_COST = PROMPT_TOKENS * GEMINI_INPUT_RATE + COMPLETION_TOKENS * GEMINI_OUTPUT_RATE
VERTEX_COST = PROMPT_TOKENS * VERTEX_INPUT_RATE + COMPLETION_TOKENS * VERTEX_OUTPUT_RATE


@pytest.fixture(autouse=True)
def divergent_rate_cards(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setitem(
        litellm.model_cost,
        f"gemini/{MODEL}",
        {
            "input_cost_per_token": GEMINI_INPUT_RATE,
            "output_cost_per_token": GEMINI_OUTPUT_RATE,
            "litellm_provider": "gemini",
            "mode": "chat",
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        f"vertex_ai/{MODEL}",
        {
            "input_cost_per_token": VERTEX_INPUT_RATE,
            "output_cost_per_token": VERTEX_OUTPUT_RATE,
            "litellm_provider": "vertex_ai",
            "mode": "chat",
        },
    )
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


def _chunks() -> list[str]:
    payload = {
        "candidates": [
            {
                "content": {"parts": [{"text": "hi"}], "role": "model"},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": PROMPT_TOKENS,
            "candidatesTokenCount": COMPLETION_TOKENS,
            "totalTokenCount": PROMPT_TOKENS + COMPLETION_TOKENS,
        },
        "modelVersion": MODEL,
    }
    return [f"data: {json.dumps(payload)}"]


def _logging_obj() -> LiteLLMLoggingObj:
    logging_obj = MagicMock(spec=LiteLLMLoggingObj)
    logging_obj.model_call_details = {}
    logging_obj.optional_params = {}
    logging_obj.litellm_call_id = "test-call-id"
    return logging_obj


@pytest.mark.parametrize(
    "endpoint_type, expected_provider, expected_cost",
    [
        (EndpointType.GEMINI, "gemini", GEMINI_COST),
        (EndpointType.VERTEX_AI, "vertex_ai", VERTEX_COST),
    ],
)
def test_streaming_generate_content_bills_against_the_requested_provider(
    endpoint_type, expected_provider, expected_cost
):
    logging_obj = _logging_obj()

    _, kwargs = PassThroughStreamingHandler._build_passthrough_logging_result(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route="/v1/generateContent",
        request_body={},
        endpoint_type=endpoint_type,
        start_time=datetime.now(),
        raw_bytes=[chunk.encode("utf-8") for chunk in _chunks()],
        end_time=datetime.now(),
        model=MODEL,
    )

    assert kwargs["response_cost"] == pytest.approx(expected_cost)
    assert logging_obj.model_call_details["custom_llm_provider"] == expected_provider


def test_vertex_generate_content_payload_prices_gemini_urls_at_gemini_rates():
    logging_obj = _logging_obj()

    result = VertexPassthroughLoggingHandler._handle_logging_vertex_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route=f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:streamGenerateContent",
        request_body={},
        endpoint_type=EndpointType.VERTEX_AI,
        start_time=datetime.now(),
        all_chunks=_chunks(),
        model=MODEL,
        end_time=datetime.now(),
    )

    assert result["kwargs"]["response_cost"] == pytest.approx(GEMINI_COST)
    assert logging_obj.model_call_details["custom_llm_provider"] == "gemini"


def _interrupted_anthropic_stream(model: str, output_text: str) -> list[bytes]:
    def sse(event: str, data: dict) -> bytes:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    message_start = {
        "type": "message_start",
        "message": {
            "id": "msg_interrupted",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 29, "output_tokens": 2},
        },
    }
    block_start = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    delta = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": output_text}}
    return [
        sse("message_start", message_start),
        sse("content_block_start", block_start),
        sse("content_block_delta", delta),
    ]


@pytest.mark.asyncio
async def test_interrupted_anthropic_stream_recovers_output_tokens_off_the_event_loop(caplog):
    from unittest.mock import AsyncMock

    from tests.large_text import text
    from tests.unit.litellm_core_utils.event_loop_lag import (
        assert_loop_stayed_free,
        timed_with_loop_lags,
        warm_tokenizer,
    )

    caplog.set_level(logging.WARNING, logger="LiteLLM")
    caplog.set_level(logging.WARNING, logger="LiteLLM Proxy")
    model = "claude-fable-5"
    warm_tokenizer(model)
    logging_obj = _logging_obj()
    logging_obj.model_call_details = {"model": model, "stream": True}
    logging_obj.litellm_params = {}
    logging_obj.get_router_model_id.return_value = None
    logging_obj.dispatch_success_handlers = AsyncMock()

    _, took, lags = await timed_with_loop_lags(
        lambda: PassThroughStreamingHandler._route_streaming_logging_to_handler(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=PassThroughEndpointLogging(),
            url_route="/anthropic/v1/messages",
            request_body={"model": model, "stream": True},
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            raw_bytes=_interrupted_anthropic_stream(model, text * 100),
            end_time=datetime.now(),
            model=model,
        )
    )

    logging_obj.dispatch_success_handlers.assert_awaited_once()
    logged_usage = logging_obj.dispatch_success_handlers.await_args.kwargs["result"].usage
    assert logged_usage.completion_tokens > 100_000
    assert_loop_stayed_free(took, lags)


@pytest.mark.asyncio
async def test_failed_anthropic_stream_records_partial_usage_off_the_event_loop(caplog):
    from unittest.mock import AsyncMock

    from tests.large_text import text
    from tests.unit.litellm_core_utils.event_loop_lag import (
        assert_loop_stayed_free,
        timed_with_loop_lags,
        warm_tokenizer,
    )

    caplog.set_level(logging.WARNING, logger="LiteLLM")
    caplog.set_level(logging.WARNING, logger="LiteLLM Proxy")
    model = "claude-fable-5"
    warm_tokenizer(model)
    logging_obj = _logging_obj()
    logging_obj.model_call_details = {"model": model, "stream": True}
    logging_obj.litellm_params = {}
    logging_obj.get_router_model_id.return_value = None
    logging_obj.dispatch_failure_handlers = AsyncMock()

    _, took, lags = await timed_with_loop_lags(
        lambda: PassThroughStreamingHandler.schedule_stream_failure_logging(
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            request_body={"model": model, "stream": True},
            raw_bytes=_interrupted_anthropic_stream(model, text * 100),
            exception=RuntimeError("upstream closed the stream"),
        )
    )
    await GLOBAL_LOGGING_WORKER.flush()

    logging_obj.dispatch_failure_handlers.assert_awaited_once()
    partial_usage = logging_obj.record_partial_usage_for_failure.call_args.kwargs["usage"]
    assert partial_usage.completion_tokens > 100_000
    assert_loop_stayed_free(took, lags)


def test_failed_anthropic_stream_split_across_transport_reads_bills_the_input_message_start_reported():
    """Transport reads split SSE events anywhere, and the failure row still bills the input message_start reported"""
    model = "claude-haiku-4-5"
    stream = b"".join(_interrupted_anthropic_stream(model, "a partial reply relayed before the upstream broke"))
    reads = [stream[start : start + 7] for start in range(0, len(stream), 7)]
    logging_obj = LiteLLMLoggingObj(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id="test-split-transport-reads",
        function_id="test-split-transport-reads",
    )

    PassThroughStreamingHandler._record_partial_usage_for_failure(
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        request_body={"model": model, "stream": True, "messages": [{"role": "user", "content": "hello"}]},
        raw_bytes=reads,
        relayed_to_client=True,
        stream_context=None,
    )

    assert logging_obj.model_call_details["combined_usage_object"].prompt_tokens == 29


@pytest.mark.asyncio
@pytest.mark.parametrize("reader_closes_early", [False, True])
async def test_a_stream_its_reader_ended_with_a_forwarded_failure_logs_that_failure_with_its_usage(
    monkeypatch: pytest.MonkeyPatch, reader_closes_early: bool
):
    from collections.abc import Coroutine
    from unittest.mock import AsyncMock

    import httpx

    model = "claude-fable-5"
    logging_obj = _logging_obj()
    logging_obj.model_call_details = {"model": model, "stream": True}
    logging_obj.litellm_params = {}
    logging_obj.completion_start_time = None
    logging_obj._on_deferred_stream_complete = None
    logging_obj.get_router_model_id.return_value = None
    forwarded: Final = anthropic_error_frame_exception("overloaded_error", "the provider ended the stream", 503, model)
    error_frame: Final = json.dumps(
        {"type": "error", "error": {"type": "overloaded_error", "message": "the provider ended the stream"}}
    )
    logging_obj.take_forwarded_stream_failure.return_value = forwarded
    logging_obj.log_forwarded_stream_failure = AsyncMock()
    success_logging = AsyncMock()
    held: list[Coroutine[object, object, object]] = []

    def hold(async_coroutine: Coroutine[object, object, object]) -> None:
        held.append(async_coroutine)

    monkeypatch.setattr(GLOBAL_LOGGING_WORKER, "ensure_initialized_and_enqueue", hold)
    stream = PassThroughStreamingHandler.chunk_processor(
        response=httpx.Response(
            200,
            content=b"".join(
                (
                    *_interrupted_anthropic_stream(model, "partial reply"),
                    f"event: error\ndata: {error_frame}\n\n".encode(),
                )
            ),
        ),
        request_body={"model": model, "stream": True},
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.ANTHROPIC,
        start_time=datetime.now(),
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route="/v1/messages",
        route_streaming_logging=success_logging,
    )
    if reader_closes_early:
        await anext(stream)
        await stream.aclose()
    else:
        assert [chunk async for chunk in stream]
    for coroutine in held:
        await coroutine

    success_logging.assert_not_called()
    logging_obj.log_forwarded_stream_failure.assert_awaited_once_with(forwarded)
    assert logging_obj.record_partial_usage_for_failure.call_args.kwargs["usage"].prompt_tokens == 29


_UNPRICED_MODEL = "model-without-a-price"
_OPENAI_INPUT_RATE = 2e-07
_OPENAI_OUTPUT_RATE = 8e-07


def _chat_completion_chunks(model: str) -> list[bytes]:
    chunk = {
        "id": "chatcmpl-partial",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}],
        "usage": {
            "prompt_tokens": PROMPT_TOKENS,
            "completion_tokens": COMPLETION_TOKENS,
            "total_tokens": PROMPT_TOKENS + COMPLETION_TOKENS,
        },
    }
    return [f"data: {json.dumps(chunk)}\n\n".encode()]


def _generate_content_chunks(model: str) -> list[bytes]:
    return [f"{_chunks()[0].replace(MODEL, model)}\n\n".encode()]


@pytest.mark.parametrize(
    ("endpoint_type", "model", "expected_cost"),
    [
        (EndpointType.GEMINI, _UNPRICED_MODEL, None),
        (EndpointType.VERTEX_AI, _UNPRICED_MODEL, None),
        (EndpointType.OPENAI, _UNPRICED_MODEL, None),
        (EndpointType.GEMINI, MODEL, GEMINI_COST),
        (EndpointType.VERTEX_AI, MODEL, VERTEX_COST),
        (EndpointType.OPENAI, MODEL, PROMPT_TOKENS * _OPENAI_INPUT_RATE + COMPLETION_TOKENS * _OPENAI_OUTPUT_RATE),
    ],
    ids=["gemini-unpriced", "vertex-unpriced", "openai-unpriced", "gemini-priced", "vertex-priced", "openai-priced"],
)
def test_a_failed_pass_through_stream_keeps_its_usage_and_an_unknown_price_stays_unknown(
    monkeypatch: pytest.MonkeyPatch, endpoint_type: EndpointType, model: str, expected_cost: float | None
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        f"openai/{MODEL}",
        {
            "input_cost_per_token": _OPENAI_INPUT_RATE,
            "output_cost_per_token": _OPENAI_OUTPUT_RATE,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    url_route, raw_bytes = {
        EndpointType.GEMINI: (f"/v1beta/models/{model}:streamGenerateContent", _generate_content_chunks(model)),
        EndpointType.VERTEX_AI: (
            f"/v1/projects/p/locations/us-central1/publishers/google/models/{model}:streamGenerateContent",
            _generate_content_chunks(model),
        ),
        EndpointType.OPENAI: ("/v1/chat/completions", _chat_completion_chunks(model)),
    }[endpoint_type]
    logging_obj = LiteLLMLoggingObj(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="failed-pass-through-stream",
        function_id="failed-pass-through-stream",
    )
    logging_obj.optional_params = {}

    PassThroughStreamingHandler._record_partial_usage_for_failure(
        litellm_logging_obj=logging_obj,
        endpoint_type=endpoint_type,
        request_body={"model": model},
        raw_bytes=raw_bytes,
        stream_context=PassThroughStreamContext(
            passthrough_success_handler_obj=PassThroughEndpointLogging(),
            url_route=url_route,
            start_time=datetime.now(),
        ),
        relayed_to_client=True,
    )

    usage = logging_obj.model_call_details["combined_usage_object"]
    assert (usage.prompt_tokens, usage.completion_tokens) == (PROMPT_TOKENS, COMPLETION_TOKENS)
    assert logging_obj.model_call_details["response_cost"] == (
        None if expected_cost is None else pytest.approx(expected_cost)
    )


_ERROR_FRAME = b'data: {"error": {"code": 500, "message": "backend error", "status": "INTERNAL"}}\n\n'


class _StreamThatFailsAfter:
    def __init__(self, frames: list[bytes], failure: Exception) -> None:
        self.status_code = 200
        self._frames = frames
        self._failure = failure

    async def aiter_bytes(self):
        for frame in self._frames:
            yield frame
        raise self._failure


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint_type", "url_route"),
    [
        (EndpointType.GEMINI, f"/v1beta/models/{MODEL}:streamGenerateContent"),
        (
            EndpointType.VERTEX_AI,
            f"/v1/projects/p/locations/us-central1/publishers/google/models/{MODEL}:streamGenerateContent",
        ),
    ],
    ids=["gemini", "vertex"],
)
async def test_a_stream_whose_buffered_frames_cannot_be_recovered_still_logs_one_failure_and_raises_its_own_error(
    endpoint_type: EndpointType, url_route: str
) -> None:
    from unittest.mock import AsyncMock

    transport_failure: Final = httpx.ReadError("connection reset by peer")
    logging_obj: Final = LiteLLMLoggingObj(
        model=MODEL,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="unrecoverable-pass-through-stream",
        function_id="unrecoverable-pass-through-stream",
    )
    logging_obj.optional_params = {}
    logging_obj.dispatch_failure_handlers = AsyncMock()
    relayed: Final = []

    with pytest.raises(httpx.ReadError) as raised:
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=_StreamThatFailsAfter([_ERROR_FRAME], transport_failure),
            request_body={"model": MODEL},
            litellm_logging_obj=logging_obj,
            endpoint_type=endpoint_type,
            start_time=datetime.now(),
            passthrough_success_handler_obj=PassThroughEndpointLogging(),
            url_route=url_route,
        ):
            relayed.append(chunk)
    await GLOBAL_LOGGING_WORKER.flush()

    assert raised.value is transport_failure
    assert relayed == [_ERROR_FRAME]
    logging_obj.dispatch_failure_handlers.assert_awaited_once()


def test_a_failed_stream_whose_handler_returns_no_numeric_price_records_its_usage_at_an_unknown_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "completion_cost", lambda *args, **kwargs: None)
    logging_obj: Final = LiteLLMLoggingObj(
        model=MODEL,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="unpriced-handler-result",
        function_id="unpriced-handler-result",
    )
    logging_obj.optional_params = {}

    PassThroughStreamingHandler._record_partial_usage_for_failure(
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.GEMINI,
        request_body={"model": MODEL},
        raw_bytes=_generate_content_chunks(MODEL),
        stream_context=PassThroughStreamContext(
            passthrough_success_handler_obj=PassThroughEndpointLogging(),
            url_route=f"/v1beta/models/{MODEL}:streamGenerateContent",
            start_time=datetime.now(),
        ),
        relayed_to_client=True,
    )

    usage: Final = logging_obj.model_call_details["combined_usage_object"]
    assert (usage.prompt_tokens, usage.completion_tokens) == (PROMPT_TOKENS, COMPLETION_TOKENS)
    assert logging_obj.model_call_details["response_cost"] is None
