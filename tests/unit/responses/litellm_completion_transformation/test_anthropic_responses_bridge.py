import json
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from pydantic import BaseModel

import litellm
from litellm.exceptions import MidStreamFallbackError
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.responses.litellm_completion_transformation.handler import (
    LiteLLMCompletionTransformationHandler,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.types.utils import ModelResponse

if TYPE_CHECKING:
    from tests.unit.conftest import AnthropicUpstream, StallAfterPing


def test_response_api_handler_merges_metadata_and_service_tier_without_error():
    """Sync path must merge kwargs like async; double-splat raises TypeError."""
    handler = LiteLLMCompletionTransformationHandler()

    with patch("litellm.completion", new_callable=MagicMock) as mock_completion:
        mock_completion.return_value = ModelResponse(
            id="id", created=0, model="test", object="chat.completion", choices=[]
        )
        handler.response_api_handler(
            model="test",
            input="hi",
            responses_api_request={},
            metadata={"trace": "abc"},
            service_tier="auto",
        )
        assert mock_completion.call_count == 1
        assert mock_completion.call_args.kwargs["metadata"] == {"trace": "abc"}
        assert mock_completion.call_args.kwargs["service_tier"] == "auto"


@pytest.mark.asyncio
async def test_async_response_api_handler_merges_trace_id_without_error():
    handler = LiteLLMCompletionTransformationHandler()

    async def fake_session_handler(
        previous_response_id: str, litellm_completion_request: dict[str, object], instructions: str | None = None
    ) -> dict[str, object]:
        litellm_completion_request["litellm_trace_id"] = "session-trace"
        return litellm_completion_request

    with patch.object(
        LiteLLMCompletionResponsesConfig,
        "async_responses_api_session_handler",
        side_effect=fake_session_handler,
    ):
        with patch("litellm.acompletion", new_callable=AsyncMock) as mock_acompletion:
            mock_acompletion.return_value = ModelResponse(
                id="id", created=0, model="test", object="chat.completion", choices=[]
            )
            await handler.async_response_api_handler(
                litellm_completion_request={"model": "test"},
                request_input="hi",
                responses_api_request={"previous_response_id": "123"},
                litellm_trace_id="original-trace",
            )

            assert mock_acompletion.call_count == 1
            assert mock_acompletion.call_args.kwargs["litellm_trace_id"] == "session-trace"


@pytest.mark.asyncio
async def test_aresponses_forwards_timeout_to_acompletion():
    """Regression test: timeout passed to aresponses() must reach acompletion()
    on the completion transformation path (Anthropic, Bedrock, Vertex etc.).

    Previously, `timeout` was a named param of `responses()` but was NOT
    forwarded to `litellm_completion_transformation_handler.response_api_handler`,
    so it was silently dropped — `Router(timeout=N)` was a no-op for Anthropic
    and similar providers, with calls falling back to the provider SDK default
    (~600s for Anthropic).
    """
    with patch("litellm.acompletion", new_callable=AsyncMock) as mock_acompletion:
        mock_acompletion.return_value = ModelResponse(
            id="id",
            created=0,
            model="anthropic/claude-sonnet-4-5",
            object="chat.completion",
            choices=[],
        )

        await litellm.aresponses(
            model="anthropic/claude-sonnet-4-5",
            input="hello",
            timeout=42,
            api_key="sk-ant-fake",
        )

    assert mock_acompletion.call_count == 1
    forwarded_timeout = mock_acompletion.call_args.kwargs.get("timeout")
    assert forwarded_timeout == 42, (
        f"timeout was not forwarded to acompletion (got {forwarded_timeout!r}); "
        "this means Router(timeout=N) silently fails for providers on the "
        "completion transformation path."
    )


class _FakeSpendLogsDB:
    def __init__(self, spend_logs: Sequence[Mapping[str, object]]) -> None:
        self._spend_logs = spend_logs

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        return self._spend_logs


class _FakePrismaClient:
    def __init__(self, spend_logs: Sequence[Mapping[str, object]]) -> None:
        self.db = _FakeSpendLogsDB(spend_logs)


class _AnthropicBlock(BaseModel, frozen=True):
    type: str
    id: str | None = None
    tool_use_id: str | None = None
    text: str | None = None


class _AnthropicMessage(BaseModel, frozen=True):
    role: str
    content: tuple[_AnthropicBlock, ...]


class _AnthropicRequest(BaseModel, frozen=True):
    messages: tuple[_AnthropicMessage, ...]
    system: tuple[_AnthropicBlock, ...]


class _RecordingAnthropicMessages:
    def __init__(self) -> None:
        self.request: _AnthropicRequest | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.request = _AnthropicRequest.model_validate_json(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_second_turn",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "Il fait 47C."}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
            request=request,
        )


_MODEL: Final = "anthropic/claude-sonnet-5-5"
_FIRST_TURN_INSTRUCTIONS: Final = "Be terse."
_FIRST_TURN: Final = {
    "request_id": "chatcmpl-first-turn",
    "call_type": "aresponses",
    "session_id": "session-1",
    "proxy_server_request": {
        "model": _MODEL,
        "input": "What is the weather in Tokyo?",
        "instructions": _FIRST_TURN_INSTRUCTIONS,
    },
    "response": {
        "id": "chatcmpl-first-turn",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "toolu_weather",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
                        }
                    ],
                },
            }
        ],
    },
}
_EXPECTED_MESSAGES: Final = [
    ("user", [("text", "What is the weather in Tokyo?")]),
    ("assistant", [("tool_use", "toolu_weather")]),
    ("user", [("tool_result", "toolu_weather")]),
]


async def _continue_first_turn_with_tool_output(instructions: str | None) -> _AnthropicRequest:
    anthropic: Final = _RecordingAnthropicMessages()
    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([_FIRST_TURN])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-first-turn",
            input=[{"type": "function_call_output", "call_id": "toolu_weather", "output": "47C"}],
            instructions=instructions,
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            ],
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )
    assert anthropic.request is not None
    return anthropic.request


def _message_shapes(request: _AnthropicRequest) -> list[tuple[str, list[tuple[str, str | None]]]]:
    return [
        (message.role, [(block.type, block.id or block.tool_use_id or block.text) for block in message.content])
        for message in request.messages
    ]


@pytest.mark.asyncio
async def test_previous_response_id_tool_output_with_new_instructions_builds_valid_anthropic_request() -> None:
    """
    A continuation that resends `instructions` must not land a system message between the replayed
    tool_use and its tool_result, and the previous turn's instructions do not carry over (OpenAI semantics)
    """
    request: Final = await _continue_first_turn_with_tool_output(instructions="Answer in French.")

    assert _message_shapes(request) == _EXPECTED_MESSAGES
    assert [block.text for block in request.system] == ["Answer in French."]


@pytest.mark.asyncio
async def test_previous_response_id_tool_output_without_instructions_keeps_the_previous_turns() -> None:
    """
    A continuation that sends no `instructions` keeps the previous turn's instructions as the system prompt
    """
    request: Final = await _continue_first_turn_with_tool_output(instructions=None)

    assert _message_shapes(request) == _EXPECTED_MESSAGES
    assert [block.text for block in request.system] == [_FIRST_TURN_INSTRUCTIONS]


def _second_turn(instructions: str | None) -> Mapping[str, object]:
    return {
        "request_id": "chatcmpl-second-turn",
        "call_type": "aresponses",
        "session_id": "session-1",
        "proxy_server_request": {
            "model": _MODEL,
            "input": [{"type": "function_call_output", "call_id": "toolu_weather", "output": "47C"}],
            **({"instructions": instructions} if instructions else {}),
        },
        "response": {
            "id": "chatcmpl-second-turn",
            "object": "chat.completion",
            "created": 0,
            "model": _MODEL,
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "47C in Tokyo."}}
            ],
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_turn_instructions", "expected_system"),
    [("Answer in French.", "Answer in French."), (None, _FIRST_TURN_INSTRUCTIONS)],
)
async def test_previous_response_id_without_instructions_carries_the_latest_ones_ahead_of_a_tool_roundtrip(
    second_turn_instructions: str | None, expected_system: str
) -> None:
    anthropic: Final = _RecordingAnthropicMessages()
    with patch(
        "litellm.proxy.proxy_server.prisma_client",
        _FakePrismaClient([_FIRST_TURN, _second_turn(second_turn_instructions)]),
    ):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-second-turn",
            input="What about Osaka?",
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )

    assert anthropic.request is not None
    assert _message_shapes(anthropic.request) == [
        *_EXPECTED_MESSAGES,
        ("assistant", [("text", "47C in Tokyo.")]),
        ("user", [("text", "What about Osaka?")]),
    ]
    assert [block.text for block in anthropic.request.system] == [expected_system]


async def _anthropic_responses_stream_errors(
    upstream: httpx.AsyncBaseTransport, **request: float
) -> tuple[Exception, Exception]:
    """What a consumed Responses stream of an Anthropic model raises, and the provider error inside the fallback
    envelope."""
    with pytest.raises(openai.APIError) as raised:
        stream: Final = await litellm.aresponses(
            model="anthropic/claude-sonnet-4-5",
            input="hi",
            stream=True,
            api_key="sk-ant-test",
            client=AsyncHTTPHandler(transport=upstream),
            **request,
        )
        async for _ in stream:
            pass
    error: Final = raised.value
    if isinstance(error, MidStreamFallbackError) and error.original_exception is not None:
        return error, error.original_exception
    return error, error


def _error_data(error_type: str) -> bytes:
    return json.dumps(
        {"type": "error", "error": {"type": error_type, "message": "the upstream refused this request"}}
    ).encode()


# The status Anthropic answers each error type with before a stream opens, from
# https://platform.claude.com/docs/en/api/errors (read 2026-12-17). An undocumented type gets 500. The public status
# is the one LiteLLM's exception carries: it normalizes 413 to 400 and an overloaded 529 to the InternalServerError 500.
_RESPONSES_STREAM_ERROR_FRAMES: Final = (
    pytest.param("rate_limit_error", 429, litellm.RateLimitError, 429, True, id="rate_limit_error"),
    pytest.param("overloaded_error", 529, litellm.InternalServerError, 500, True, id="overloaded_error"),
    pytest.param("api_error", 500, litellm.InternalServerError, 500, True, id="api_error"),
    pytest.param("billing_error", 402, litellm.PaymentRequiredError, 402, False, id="billing_error"),
    pytest.param("conflict_error", 409, litellm.BadRequestError, 409, False, id="conflict_error"),
    pytest.param("request_too_large", 413, litellm.BadRequestError, 400, False, id="request_too_large"),
    pytest.param("never_documented_error", 500, litellm.InternalServerError, 500, True, id="unknown_type"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_type", "answered_status", "expected_class", "expected_status", "falls_back"),
    _RESPONSES_STREAM_ERROR_FRAMES,
)
async def test_responses_stream_error_frame_raises_what_the_same_error_answered_before_the_stream_raises(
    anthropic_upstream: Callable[..., "AnthropicUpstream"],
    anthropic_error_event: Callable[[bytes], bytes],
    error_type: str,
    answered_status: int,
    expected_class: type[Exception],
    expected_status: int,
    falls_back: bool,
) -> None:
    raised, frame_error = await _anthropic_responses_stream_errors(
        anthropic_upstream(200, anthropic_error_event(_error_data(error_type)))
    )
    _, answered_error = await _anthropic_responses_stream_errors(
        anthropic_upstream(answered_status, _error_data(error_type))
    )

    assert type(answered_error) is expected_class, answered_error
    assert type(frame_error) is expected_class, frame_error
    assert getattr(answered_error, "status_code", None) == expected_status
    assert getattr(frame_error, "status_code", None) == expected_status
    assert type(raised) is (MidStreamFallbackError if falls_back else expected_class), raised
    assert "the upstream refused this request" in str(frame_error)


@pytest.mark.asyncio
async def test_responses_stream_that_stalls_after_its_ping_raises_timeout(
    stalled_anthropic_upstream: "StallAfterPing",
) -> None:
    read_timeout: Final = 0.25

    raised, error = await _anthropic_responses_stream_errors(stalled_anthropic_upstream, timeout=read_timeout)

    assert type(raised) is MidStreamFallbackError, raised
    assert type(error) is litellm.Timeout, error
    assert getattr(error, "status_code", None) == 408
    assert stalled_anthropic_upstream.read_timeouts == (read_timeout,)
