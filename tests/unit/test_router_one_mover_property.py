"""
A pooled model group whose retry loop is the only mover: weighted failover off, every move a retry whose pick runs
the filter callbacks. Two deployments in two accounts, the provider stood in at the HTTP transport, so every attempt
goes through the router's real call path, on Chat, Messages and Responses, streamed to the end or not. A session pin
callback chooses each attempt's deployment from the RoutingPass record alone
"""

import asyncio
import datetime
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Iterator, Mapping
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import litellm
from litellm import Router
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import ROUTER_STREAM_FAILURE_CONTEXT, RouterStreamFailureContext
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.router import (
    _chat_chunk_carries_output,
    _ReadBoundToRouterOwner,
    _weighted_failover_tried_ids,
)
from litellm.router_utils.cooldown_handlers import get_cooldown_deployments
from litellm.router_utils.routing_pass import (
    POOL_ATTEMPTS_KWARG,
    POOL_HISTORY_ATTR,
    POOLED_ROUTE_KEY,
    PROVIDER_ATTEMPT_ATTR,
    ROUTING_PASS_KWARG,
    RoutingPass,
)
from litellm.types.router import AllowedFailsPolicy, RetryPolicy, RouterGeneralSettings
from litellm.utils import Rules, function_setup

HOME: Final = "acct-a"
OTHER: Final = "acct-b"
SPARE: Final = "spare"
SOLO: Final = "solo"
POOL: Final = "claude-opus-5-5"
SOLO_GROUP: Final = "claude-fable-5-2"
HOSTS: Final = {f"{account}.test": account for account in (HOME, OTHER, SPARE, SOLO)}
POOLED: Final = RetryPolicy(
    RateLimitErrorRetries=1,
    TimeoutErrorRetries=0,
    InternalServerErrorRetries=2,
    ServiceUnavailableErrorRetries=2,
    AuthenticationErrorRetries=1,
)
ROUTER_WIDE: Final = RetryPolicy(RateLimitErrorRetries=0, TimeoutErrorRetries=0)
OPTED_IN: Final = (POOL, "anthropic/claude-opus-5-5", "anthropic/*", SOLO_GROUP)
ERROR_TYPES: Final = {401: "authentication_error", 429: "rate_limit_error", 500: "api_error", 503: "api_error"}
MESSAGES: Final = [{"role": "user", "content": "hi"}]
RETRY_AFTER: Final = "7"
APIS: Final = ("chat", "messages", "responses")
REFUSALS: Final = (429, 401, "frame")


def _deployment(group: str, model: str, model_id: str, blocked: bool = False) -> dict[str, object]:
    return {
        "model_name": group,
        "litellm_params": {"model": model, "api_key": f"key-{model_id}", "api_base": f"https://{model_id}.test"},
        "model_info": {"id": model_id, **({"blocked": True} if blocked else {})},
    }


def _router(
    group: str = POOL,
    model: str = "anthropic/claude-opus-5-5",
    ids: tuple[str, ...] = (HOME, OTHER),
    blocked: tuple[str, ...] = (),
    retry_policy: RetryPolicy = ROUTER_WIDE,
    **settings_: object,
) -> Router:
    return Router(
        model_list=[_deployment(group, model, model_id, model_id in blocked) for model_id in ids],
        model_group_retry_policy={POOL: POOLED, "anthropic/claude-opus-5-5": POOLED, "anthropic/*": POOLED},
        retry_policy=retry_policy,
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
        cooldown_time=60,
        enable_health_check_routing=True,
        allowed_fails_policy=AllowedFailsPolicy(
            RateLimitErrorAllowedFails=0, InternalServerErrorAllowedFails=0, TimeoutErrorAllowedFails=0
        ),
        allowed_fails=1000,
        **settings_,
    )


class _Pin(CustomLogger):
    """
    The session pin: its home account, else an account this request has not tried, else one that did not refuse it
    (429 or 401), else whatever is offered. A held account (a long call kept home, a call tagged to one account) is
    returned whenever it is offered. A drained account is never offered, and with drain_failing an account that just
    failed with a server error is drained for the rest of the request
    """

    def __init__(self, hold: str | None = None, drained: frozenset[str] = frozenset(), drain_failing: bool = False):
        super().__init__()
        self.hold: Final = hold
        self.drained: Final = drained
        self.drain_failing: Final = drain_failing
        self.choices: list[str] = []
        self.records: list[RoutingPass] = []
        self.offers: list[tuple[str, ...]] = []
        self.passed_offers: list[tuple[str, ...]] = []

    async def async_filter_deployments(
        self, model, healthy_deployments, messages, request_kwargs=None, parent_otel_span=None
    ):
        record: Final = (request_kwargs or {}).get(ROUTING_PASS_KWARG)
        if record is not None:
            assert isinstance(record, RoutingPass), "the pass handed the pin something that is not a RoutingPass"
            self.records.append(record)
        attempts: Final = record.tried if isinstance(record, RoutingPass) else ()
        failing: Final = {a.deployment_id for a in attempts if self.drain_failing and (a.status_code or 0) >= 500}
        deployments: Final = cast(  # cast-ok: the router's deployment dicts
            "list[Mapping[str, Mapping[str, object]]]", healthy_deployments
        )
        self.offers.append(tuple(str(d["model_info"]["id"]) for d in deployments))
        if record is not None:
            self.passed_offers.append(self.offers[-1])
        offered: Final = [d for d in deployments if d["model_info"]["id"] not in self.drained | failing]
        tried: Final = {attempt.deployment_id for attempt in attempts}
        refused: Final = {attempt.deployment_id for attempt in attempts if attempt.status_code in (401, 429)}
        candidates: Final = (
            [d for d in offered if d["model_info"]["id"] == self.hold]
            or [d for d in offered if d["model_info"]["id"] not in tried]
            or [d for d in offered if d["model_info"]["id"] not in refused]
            or offered
        )
        if not candidates:
            return []
        chosen: Final = next((d for d in candidates if d["model_info"]["id"] == HOME), candidates[0])
        self.choices.append(str(chosen["model_info"]["id"]))
        return [chosen]


def _sse(events: tuple[tuple[str, dict[str, object]], ...]) -> bytes:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


def _stream(account: str, kind: object) -> bytes:
    start: Final = (
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": f"msg_{account}",
                "type": "message",
                "role": "assistant",
                "model": POOL,
                "content": [],
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        },
    )
    block: Final = (
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    )
    delta: Final = (
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f"ok-{account}"}},
    )
    end: Final = (
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        ),
        ("message_stop", {"type": "message_stop"}),
    )

    def error(error_type: str, message: str = "refused mid-stream") -> tuple[str, dict[str, object]]:
        return ("error", {"type": "error", "error": {"type": error_type, "message": message}})

    tool_block: Final = (
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": f"toolu_{account}", "name": "lookup", "input": {}},
        },
    )
    tool_arguments: Final = (
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"x":1}'}},
    )
    thinking_block: Final = (
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
    )
    thinking_delta: Final = (
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "weighing it"}},
    )
    redacted_block: Final = (
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "redacted_thinking", "data": "EmwKAhgB"}},
    )
    citation_delta: Final = (
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "citations_delta",
                "citation": {
                    "type": "web_search_result_location",
                    "url": "https://example.test/a",
                    "title": "a",
                    "cited_text": "cited",
                    "encrypted_index": "x",
                },
            },
        },
    )

    match kind:
        case "ok":
            return _sse((start, block, delta, *end))
        case "frame":
            return _sse((error("rate_limit_error"),))
        case "frame401":
            return _sse((error("authentication_error"),))
        case "frame400":
            return _sse((error("invalid_request_error"),))
        case "frame500":
            return _sse((error("api_error"),))
        case "cwframe":
            return _sse((error("invalid_request_error", "prompt is too long: 300000 tokens > 200000"),))
        case "start500":
            return _sse((start, error("api_error")))
        case "text500" | "content500":
            return _sse((start, block, delta, error("api_error")))
        case "tool500":
            return _sse((start, tool_block, tool_arguments, error("api_error")))
        case "thinking500":
            return _sse((start, thinking_block, thinking_delta, error("api_error")))
        case "citation500":
            return _sse((start, block, delta, citation_delta, error("api_error")))
        case "redacted500":
            return _sse((start, redacted_block, error("api_error")))
        case "toolstart500":
            return _sse((start, tool_block, error("api_error")))
        case "finish500":
            return _sse((start, end[1], error("api_error")))
        case "emptytext500":
            return _sse(
                (
                    start,
                    block,
                    ("content_block_delta", {**delta[1], "delta": {"type": "text_delta", "text": ""}}),
                    error("api_error"),
                )
            )
        case _:
            raise AssertionError(kind)


def _message(account: str) -> httpx.Response:
    body: Final = {
        "id": f"msg_{account}",
        "type": "message",
        "role": "assistant",
        "model": POOL,
        "content": [{"type": "text", "text": f"ok-{account}"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    return httpx.Response(200, json=body)


_EMBEDDING: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.5]}],
    "model": "text-embedding-3-small",
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}


_IMAGE: Final = {"created": 1, "data": [{"url": "https://example.test/image.png"}]}
_TEXT_COMPLETION: Final = {
    "id": "cmpl-1",
    "object": "text_completion",
    "created": 1,
    "model": "gpt-3.5-turbo-instruct",
    "choices": [{"text": "ok", "index": 0, "logprobs": None, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


async def _stalled(request: httpx.Request) -> AsyncIterator[bytes]:
    """A stream that sends its keepalive ping, then stalls until the read times out, before any content"""
    yield _sse((("ping", {"type": "ping"}),))
    raise httpx.ReadTimeout("stalled after a ping", request=request)


async def _pieces(chunks: tuple[bytes, ...]) -> AsyncIterator[bytes]:
    """A body the transport delivers in these separate reads"""
    for chunk in chunks:
        yield chunk


@contextmanager
def _upstream(outcomes: tuple[object, ...], bodies: list[bytes] | None = None) -> Iterator[list[tuple[str, object]]]:
    """Answer each provider request with the next outcome, recording which account it reached, what it got, and,
    where the row asks for them, the request bodies the provider received"""
    calls: Final[list[tuple[str, object]]] = []

    async def send(client: object, request: httpx.Request, *args: object, **kwargs: object) -> httpx.Response:
        outcome: Final = outcomes[min(len(calls), len(outcomes) - 1)]
        account: Final = HOSTS[request.url.host]
        calls.append((account, outcome))
        if bodies is not None:
            bodies.append(request.content)
        stream: Final = b'"stream":true' in request.content or b'"stream": true' in request.content
        if outcome == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if outcome == "ok" and not stream:
            response = _message(account)
        elif outcome == "stall":
            response = httpx.Response(200, content=_stalled(request), headers={"content-type": "text/event-stream"})
        elif outcome == "cw400":
            response = httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": "prompt is too long: 300000 tokens > 200000"},
                },
            )
        elif outcome == "embedding":
            response = httpx.Response(200, json=_EMBEDDING)
        elif outcome == "speech":
            response = httpx.Response(200, content=b"audio", headers={"content-type": "audio/mpeg"})
        elif outcome == "image":
            response = httpx.Response(200, json=_IMAGE)
        elif outcome == "completion":
            response = httpx.Response(200, json=_TEXT_COMPLETION)
        elif isinstance(outcome, tuple):
            kind, cut_from_end = outcome
            body = _stream(account, kind)
            response = httpx.Response(
                200,
                content=_pieces((body[:-cut_from_end], body[-cut_from_end:])),
                headers={"content-type": "text/event-stream"},
            )
        elif isinstance(outcome, str):
            response = httpx.Response(
                200, content=_stream(account, outcome), headers={"content-type": "text/event-stream"}
            )
        elif isinstance(outcome, bytes):
            response = httpx.Response(200, content=_pieces((outcome,)), headers={"content-type": "text/event-stream"})
        else:
            response = httpx.Response(
                outcome,
                json={"type": "error", "error": {"type": ERROR_TYPES[outcome], "message": "refused"}},
                headers={"retry-after": RETRY_AFTER} if outcome == 429 else {},
            )
        response.request = request
        return response

    with patch.object(httpx.AsyncClient, "send", send):
        yield calls


@pytest.mark.asyncio
@pytest.mark.parametrize("outcomes,expected", [(("stall", "ok"), [HOME]), (("frame500", "stall", "ok"), [HOME, OTHER])])
async def test_a_messages_stream_read_timeout_before_content_is_not_sent_again(outcomes, expected):
    router: Final = _router()
    with _pinned(), _upstream(outcomes) as calls:
        _, error = await _consume(router, POOL, "messages", stream=True)
    assert isinstance(error, litellm.Timeout), error
    assert _accounts(calls) == expected
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_a_chat_or_responses_stream_read_timeout_moves_as_the_adapter_classifies_it(api):
    router: Final = _router()
    with _pinned(), _upstream(("stall", "ok")) as calls:
        _, error = await _consume(router, POOL, api, stream=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@contextmanager
def _pinned(*callbacks: CustomLogger, pin: _Pin | None = None) -> Iterator[_Pin]:
    installed: Final = pin or _Pin()
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(litellm, "callbacks", [*litellm.callbacks, *callbacks, installed])
        yield installed


def _cool(router: Router, model_ids: tuple[str, ...]) -> None:
    for model_id in model_ids:
        router.cooldown_cache.add_deployment_to_cooldown(
            model_id=model_id, original_exception=Exception("cooling"), exception_status=429, cooldown_time=60
        )


def _sse_events(raw: bytes) -> tuple[tuple[object, ...], ...]:
    def event(block: str) -> tuple[object, ...]:
        fields: Final = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        data: Final = json.loads(fields.get("data", "{}"))
        delta: Final = data.get("delta") if isinstance(data, dict) else None
        error: Final = data.get("error") if isinstance(data, dict) else None
        detail: Final = (delta or {}).get("text") or (error or {}).get("type")
        return (fields.get("event"), detail)

    return tuple(event(block) for block in raw.decode().split("\n\n") if block.strip())


async def _consume(
    router: Router, model: str, api: str, stream: bool = False, close_after: int | None = None, **kwargs: object
) -> tuple[tuple[tuple[object, ...], ...], Exception | None]:
    """The request's transcript, protocol by protocol (each chunk's role and text, each SSE event and its text, each
    Responses event and its delta), read to the end or to close_after items, and the error it ended with"""
    seen: Final[list[tuple[object, ...]]] = []
    raw: Final[list[bytes]] = []
    try:
        if api == "chat":
            response = await router.acompletion(model=model, messages=MESSAGES, stream=stream, **kwargs)
        elif api == "messages":
            response = await router.aanthropic_messages(
                model=model, messages=MESSAGES, max_tokens=8, stream=stream, **kwargs
            )
        else:
            response = await router.aresponses(model=model, input="hi", stream=stream, **kwargs)
        if not stream:
            return (("response",),), None
        async for item in response:
            if api == "chat":
                delta = item.choices[0].delta if item.choices else None
                seen.append(("chunk", getattr(delta, "role", None), getattr(delta, "content", None)))
            elif api == "messages":
                raw.append(item)
            else:
                seen.append((str(item.type), getattr(item, "delta", None)))
            if close_after is not None and len(seen) + len(raw) >= close_after:
                await response.aclose()
                break
    except Exception as error:  # noqa: BLE001  # the transcript up to the error is part of what the rows assert
        return (*seen, *_sse_events(b"".join(raw))), error
    return (*seen, *_sse_events(b"".join(raw))), None


def _accounts(calls: list[tuple[str, object]]) -> list[str]:
    return [account for account, _ in calls]


def _pooled() -> dict[str, dict[str, object]]:
    """The route fact a pooled pick writes into the request's metadata bucket, for a row that calls a stream wrapper
    directly: the wrapper runs the pool's own recovery only for a stream opened on a pooled route"""
    return {"metadata": {POOLED_ROUTE_KEY: HOME}}


def _retry_after(error: BaseException | None) -> str | None:
    response: Final = getattr(error, "response", None)
    headers: Final = getattr(response, "headers", None) or getattr(error, "litellm_response_headers", None) or {}
    return headers.get("retry-after")


def _text(transcript: tuple[tuple[object, ...], ...]) -> str:
    return "".join(part for item in transcript for part in item[1:] if isinstance(part, str) and part.startswith("ok-"))


async def _clean_transcript(api: str, account: str) -> tuple[tuple[object, ...], ...]:
    """What one clean stream from ``account`` reads like, for a recovered stream to be compared against"""
    router: Final = _router()
    with _pinned(pin=_Pin(hold=account)), _upstream(("ok",)):
        transcript, error = await _consume(router, POOL, api, stream=True)
    router.discard()
    assert error is None, error
    return transcript


def _calls_after_a_refusal(calls: list[tuple[str, object]]) -> list[tuple[int, str]]:
    refused_at: Final = {
        account: index for index, (account, outcome) in reversed(list(enumerate(calls))) if outcome in REFUSALS
    }
    return [(index, account) for index, (account, _) in enumerate(calls) if refused_at.get(account, index) < index]


@st.composite
def _scenarios(draw: st.DrawFn) -> tuple[str, bool, tuple[object, ...], tuple[str, ...], str | None]:
    api: Final = draw(st.sampled_from(APIS))
    stream: Final = draw(st.booleans())
    frames: Final = ("frame500", *(("frame",) if api == "messages" else ())) if stream else ()
    outcomes: Final = draw(
        st.lists(st.sampled_from(("ok", 429, 500, 503, 401, "timeout", *frames)), min_size=1, max_size=4)
    )
    cooling: Final = draw(st.sampled_from(((), (HOME,), (HOME, OTHER))))
    hold: Final = draw(st.sampled_from((None, HOME, OTHER)))
    return api, stream, tuple(outcomes), cooling, hold


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(scenario=_scenarios())
@pytest.mark.asyncio
async def test_every_attempt_goes_where_the_pin_sent_it(scenario):
    api, stream, outcomes, cooling, hold = scenario
    router: Final = _router()
    _cool(router, cooling)
    with _pinned(pin=_Pin(hold)) as pin, _upstream(outcomes) as calls:
        _, error = await _consume(router, POOL, api, stream=stream)
    called: Final = _accounts(calls)
    assert called, ("the request reached no provider", error)
    assert error is None or isinstance(error, openai.APIError), ("an internal signal reached the caller", error)
    assert called == pin.choices[: len(called)], (called, pin.choices)
    timed_out: Final = [index for index, (_, outcome) in enumerate(calls) if outcome == "timeout"]
    assert all(index == len(calls) - 1 for index in timed_out), ("a timeout was sent again", calls)
    assert _calls_after_a_refusal(calls) == [], ("a deployment got a second call after refusing", calls)
    assert len(calls) <= 3, calls
    assert router.enable_weighted_failover is False
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("stream", [False, True], ids=["opening", "stream"])
@pytest.mark.parametrize(
    "outcomes", [(429, 429, "ok"), (401, 429, "ok"), (429, 500, "ok", "ok")], ids=["429-429", "401-429", "429-500"]
)
async def test_weighted_failover_left_on_never_surfaces_the_internal_signal(api, stream, outcomes):
    """A pooled group whose operator keeps weighted failover on still ends on a provider's own error or a served
    answer, never on the router's internal signal that only refusers are left"""
    router: Final = _router(enable_weighted_failover=True)
    with _pinned(), _upstream(outcomes) as calls:
        _, error = await _consume(router, POOL, api, stream=stream)
    assert _accounts(calls), ("the request reached no provider", error)
    assert error is None or isinstance(error, openai.APIError), ("an internal signal reached the caller", error)
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_server_error_after_a_pooled_429_keeps_its_own_budget_on_the_opening_loop(api):
    """The opening loop judges each failure by its own grant: a 500 after a 429 gets the 500's two retries, not the
    429's one"""
    router: Final = _router()
    with _pinned(), _upstream((429, 500, "ok")) as calls:
        _, error = await _consume(router, POOL, api)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER, OTHER]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_server_error_frame_after_a_pooled_429_keeps_its_own_budget(api):
    router: Final = _router()
    with _pinned(), _upstream((429, "frame500", "ok")) as calls:
        transcript, error = await _consume(router, POOL, api, stream=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER, OTHER]
    assert _text(transcript) == f"ok-{OTHER}", transcript
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_timeout_after_a_server_error_frame_ends_the_stream(api):
    router: Final = _router()
    with _pinned(), _upstream(("frame500", "timeout", "ok")) as calls:
        _, error = await _consume(router, POOL, api, stream=True)
    assert isinstance(error, litellm.Timeout), error
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_held_refusal_ends_the_opening_loop_with_its_own_429(api):
    router: Final = _router()
    with _pinned(pin=_Pin(drain_failing=True)), _upstream((429, 500, "ok")) as calls:
        _, error = await _consume(router, POOL, api)
    assert isinstance(error, litellm.RateLimitError), error
    assert _retry_after(error) == RETRY_AFTER, error
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_held_refusal_ends_stream_recovery_with_its_own_429(api):
    router: Final = _router()
    with _pinned(pin=_Pin(drain_failing=True)), _upstream((429, "frame500", "ok")) as calls:
        _, error = await _consume(router, POOL, api, stream=True)
    assert isinstance(error, litellm.RateLimitError), error
    assert _retry_after(error) == RETRY_AFTER, error
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@contextmanager
def _failure_contexts_at_reads() -> Iterator[list[tuple[str, RouterStreamFailureContext | None]]]:
    """Inside _upstream: for each provider stream the router reads, in order, the account and the stream failure
    context bound to its first read, which is the context a reporter or logger inside the stream's reads is handed.
    Two streams to one account are two entries"""
    seen: Final[list[tuple[str, RouterStreamFailureContext | None]]] = []
    answer: Final = httpx.AsyncClient.send

    async def send(client: object, request: httpx.Request, *args: object, **kwargs: object) -> httpx.Response:
        response: Final = await answer(client, request, *args, **kwargs)
        if response.headers.get("content-type") != "text/event-stream":
            return response
        account: Final = HOSTS[request.url.host]
        source: Final = cast("AsyncIterator[bytes]", response.stream)  # cast-ok: the stand-in's own byte stream

        async def pieces() -> AsyncIterator[bytes]:
            recorded = False  # rebind-ok: one entry per provider stream, at its first read
            async for piece in source:
                if not recorded:
                    seen.append((account, ROUTER_STREAM_FAILURE_CONTEXT.get()))
                    recorded = True
                yield piece

        read: Final = httpx.Response(response.status_code, headers=response.headers, content=pieces())
        read.request = request
        return read

    with patch.object(httpx.AsyncClient, "send", send):
        yield seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pin,outcomes,asked,abandoned",
    [
        (_Pin(drain_failing=True), (429, "frame500", "ok"), {}, {OTHER: True}),
        (_Pin(drained=frozenset({OTHER}), drain_failing=True), ("frame500", "ok"), {}, {HOME: True}),
        (_Pin(), ("frame400",), {"num_retries": 0}, {HOME: False}),
        (_Pin(), ("stall", "ok"), {}, {HOME: False}),
    ],
    ids=["held-refusal", "no-deployment-left", "forwarded-frame", "own-failure-raised"],
)
async def test_an_attempt_the_router_abandons_is_marked_where_logging_reads_it(pin, outcomes, asked, abandoned):
    """The stream failure context bound to an attempt's reads is the one the router hands to logging. When the router
    closes the attempt and ends the request with another deployment's held refusal, or because no deployment is left,
    the context says the attempt was abandoned; a frame the router forwards, or the attempt's own failure reaching the
    client, leaves it unmarked"""
    router: Final = _router()
    with _pinned(pin=pin), _upstream(outcomes), _failure_contexts_at_reads() as seen:
        await _messages_bytes(router, **asked)
    assert all(context is not None for _, context in seen), seen
    assert {account: context.abandoned for account, context in seen if context is not None} == abandoned, seen
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize(
    "refusal,expected",
    [(429, litellm.RateLimitError), (401, litellm.AuthenticationError), ("timeout", litellm.Timeout)],
)
async def test_a_deployment_id_request_ends_on_its_own_refusal(api, refusal, expected):
    router: Final = _router()
    with _pinned() as pin, _upstream((refusal, "ok")) as calls:
        _, error = await _consume(router, HOME, api)
    assert isinstance(error, expected), error
    assert _accounts(calls) == [HOME]
    assert pin.choices == [], "a deployment id request ran the filter callbacks"
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_deployment_id_retries_its_server_error_where_the_router_policy_names_it(api):
    router: Final = _router(
        retry_policy=RetryPolicy(RateLimitErrorRetries=0, TimeoutErrorRetries=0, InternalServerErrorRetries=1)
    )
    with _pinned() as pin, _upstream((500, "ok")) as calls:
        _, error = await _consume(router, HOME, api)
    assert error is None, error
    assert _accounts(calls) == [HOME, HOME]
    assert pin.choices == [], "a deployment id request ran the filter callbacks"
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_deployment_id_requests_server_error_is_terminal_when_no_policy_names_it(api):
    router: Final = _router()
    with _pinned(), _upstream((500, "ok")) as calls:
        _, error = await _consume(router, HOME, api)
    assert isinstance(error, litellm.InternalServerError), error
    assert _accounts(calls) == [HOME]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("stream,failure", [(False, 500), (True, "frame500")], ids=["opening", "stream-frame"])
async def test_a_pooled_server_error_gets_the_policys_retries_on_the_deployment_the_pin_offers_again(
    api, stream, failure
):
    router: Final = _router(disable_cooldowns=True)
    with _pinned(pin=_Pin(hold=HOME)), _upstream((failure, failure, failure, "ok")) as calls:
        transcript, error = await _consume(router, POOL, api, stream=stream)
    assert _accounts(calls) == [HOME, HOME, HOME]
    sent_as_a_frame: Final = (
        api == "messages" and stream and error is None and transcript[-1:] == (("error", "api_error"),)
    )
    assert sent_as_a_frame or isinstance(error, litellm.InternalServerError), (error, transcript)
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_hop_into_the_pool_reads_every_attempt_the_request_already_made(api):
    """A request that spent two attempts outside the pool before its hop lands in the pool hands the pin both of
    them, so the pool's first pick reads the whole request, not only the failure that sent it there"""
    router: Final = Router(
        model_list=[
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
        ],
        model_group_retry_policy={POOL: POOLED, "anthropic/claude-opus-5-5": POOLED},
        retry_policy=RetryPolicy(RateLimitErrorRetries=0, TimeoutErrorRetries=0),
        fallbacks=[{SOLO_GROUP: [POOL]}],
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned() as pin, _upstream((500, 500, 500, 500, "ok")) as calls:
        _, error = await _consume(router, SOLO_GROUP, api)
    assert error is None, error
    assert _accounts(calls)[:4] == [SOLO, SOLO, SOLO, HOME], calls
    pool_passes: Final = [record for record, offer in zip(pin.records, pin.passed_offers) if OTHER in offer]
    assert [attempt.deployment_id for attempt in pool_passes[0].tried] == [SOLO, SOLO, SOLO], pin.records
    assert [attempt.deployment_id for attempt in pool_passes[1].tried] == [SOLO, SOLO, SOLO, HOME], pin.records
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_callers_skip_list_does_not_move_a_pooled_request(api):
    """The deployments a retry skips are the router's own history to write, so a skip list a caller sends with the
    request changes no pick"""
    router: Final = _router()
    with _pinned(), _upstream(("ok",)) as calls:
        _, error = await _consume(router, POOL, api, _retry_skipped_deployment_ids=(HOME,))
    assert error is None, error
    assert _accounts(calls) == [HOME], calls
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_fallback_to_specific_deployments_runs_the_pin_with_the_requests_history(api):
    router: Final = Router(
        model_list=[
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
        ],
        model_group_retry_policy={POOL: POOLED, "anthropic/claude-opus-5-5": POOLED},
        retry_policy=RetryPolicy(RateLimitErrorRetries=0, TimeoutErrorRetries=0),
        fallbacks=[{SOLO_GROUP: [{"model": "anthropic/claude-opus-5-5", "specific_deployment": True}]}],
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned() as pin, _upstream((401, 429, "ok")) as calls:
        _, error = await _consume(router, SOLO_GROUP, api)
    assert error is None, error
    assert _accounts(calls) == [SOLO, HOME, OTHER]
    hop_first_pass: Final = next(record for record, offer in zip(pin.records, pin.passed_offers) if HOME in offer)
    assert [attempt.deployment_id for attempt in hop_first_pass.tried] == [SOLO], pin.records
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_model_group_alias_moves_by_its_pools_policy(api):
    router: Final = _router(model_group_alias={"opus": POOL})
    with _pinned(), _upstream((429, "ok")) as calls:
        _, error = await _consume(router, "opus", api)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("refusal", [429, 401, 500])
async def test_a_wildcard_refusal_moves_by_the_resolved_groups_policy(api, refusal):
    router: Final = _router("anthropic/*", "anthropic/*")
    with _pinned(), _upstream((refusal, "ok")) as calls:
        _, error = await _consume(router, "anthropic/claude-pick-both", api)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_drained_siblings_pool_ends_on_its_429(api):
    router: Final = _router()
    _cool(router, (HOME, OTHER))
    with _pinned(pin=_Pin(drained=frozenset({OTHER}))), _upstream((429, "ok")) as calls:
        _, error = await _consume(router, POOL, api)
    assert isinstance(error, litellm.RateLimitError), error
    assert _retry_after(error) == RETRY_AFTER, error
    assert _accounts(calls) == [HOME]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_drained_siblings_pool_retries_a_server_error_at_home(api):
    router: Final = _router()
    _cool(router, (HOME, OTHER))
    with _pinned(pin=_Pin(drained=frozenset({OTHER}))), _upstream((500, "ok")) as calls:
        _, error = await _consume(router, POOL, api)
    assert error is None, error
    assert _accounts(calls) == [HOME, HOME]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("hold", [HOME, OTHER], ids=["u3-held-home", "x3-tagged-other"])
async def test_a_429_is_not_sent_again_to_the_account_the_pin_holds(api, hold):
    router: Final = _router()
    _cool(router, (HOME, OTHER))
    with _pinned(pin=_Pin(hold)), _upstream((429, "ok")) as calls:
        _, error = await _consume(router, POOL, api)
    assert isinstance(error, litellm.RateLimitError), error
    assert _retry_after(error) == RETRY_AFTER, error
    assert _accounts(calls) == [hold]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("hold", [HOME, OTHER], ids=["u3-held-home", "x3-tagged-other"])
async def test_a_stream_frame_429_is_not_sent_again_to_the_account_the_pin_holds(hold):
    router: Final = _router()
    _cool(router, (HOME, OTHER))
    with _pinned(pin=_Pin(hold)), _upstream(("frame", "ok")) as calls:
        _, error = await _consume(router, POOL, "messages", stream=True)
    assert isinstance(error, litellm.RateLimitError), error
    assert _accounts(calls) == [hold]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_pooled_429_moves_when_every_account_cools(api):
    router: Final = _router()
    _cool(router, (HOME, OTHER))
    with _pinned(), _upstream((429, "ok")) as calls:
        _, error = await _consume(router, POOL, api)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_warm_blocked_sibling_leaves_the_cooling_pool_offered(api):
    router: Final = _router(ids=(HOME, OTHER, SPARE), blocked=(SPARE,))
    _cool(router, (HOME, OTHER))
    with _pinned() as pin, _upstream((429, "ok")) as calls:
        _, error = await _consume(router, POOL, api)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    assert all(SPARE not in offer for offer in pin.offers), pin.offers
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["simple-shuffle", "usage-based-routing"])
@pytest.mark.parametrize("api", APIS)
async def test_a_paused_deployment_is_never_offered_even_when_every_deployment_cools(api, strategy):
    """A paused deployment is never a pooled pick's candidate, also when every deployment of the group cools and
    health-check routing offers the cooling ones, under the async selector and the legacy sync one alike"""
    router: Final = _router(ids=(HOME, OTHER, SPARE), blocked=(SPARE,), routing_strategy=strategy)
    _cool(router, (HOME, OTHER, SPARE))
    with _pinned() as pin, _upstream((429, "ok")) as calls:
        await _consume(router, POOL, api)
    assert calls, "no provider call: the cooling pool was not offered"
    assert SPARE not in _accounts(calls), calls
    assert all(SPARE not in offer for offer in pin.offers), pin.offers
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_401_moves_once_when_both_accounts_cool(api):
    router: Final = _router()
    _cool(router, (HOME, OTHER))
    with _pinned(), _upstream((401, "ok")) as calls:
        _, error = await _consume(router, POOL, api)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_the_sole_usable_deployment_is_not_called_again_after_its_401(api):
    router: Final = _router(ids=(SOLO,))
    with _pinned(), _upstream((401, "ok")) as calls:
        _, error = await _consume(router, POOL, api)
    assert isinstance(error, litellm.AuthenticationError), error
    assert _accounts(calls) == [SOLO]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_single_deployment_groups_429_is_not_retried(api):
    router: Final = _router(SOLO_GROUP, "anthropic/claude-fable-5-2", ids=(SOLO,))
    with _pinned(), _upstream((429, "ok")) as calls:
        _, error = await _consume(router, SOLO_GROUP, api)
    assert isinstance(error, litellm.RateLimitError), error
    assert _accounts(calls) == [SOLO]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_single_deployment_retries_its_own_server_error(api):
    router: Final = _router(SOLO_GROUP, "anthropic/claude-fable-5-2", ids=(SOLO,))
    with _pinned(), _upstream((500, "ok")) as calls:
        _, error = await _consume(router, SOLO_GROUP, api)
    assert error is None, error
    assert _accounts(calls) == [SOLO, SOLO]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_callers_cross_group_fallback_still_runs_after_the_pool_is_spent(api):
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
        ],
        model_group_retry_policy={POOL: POOLED},
        retry_policy=RetryPolicy(RateLimitErrorRetries=0, TimeoutErrorRetries=0),
        fallbacks=[{POOL: [SOLO_GROUP]}],
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(), _upstream((429, 429, "ok")) as calls:
        _, error = await _consume(router, POOL, api)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER, SOLO]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_pre_content_stream_drop_is_retried_in_the_group_before_the_fallback_chain(api):
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
        ],
        model_group_retry_policy={POOL: POOLED},
        retry_policy=ROUTER_WIDE,
        fallbacks=[{POOL: [SOLO_GROUP]}],
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(), _upstream(("frame500", "frame500", "frame500", "ok")) as calls:
        transcript, error = await _consume(router, POOL, api, stream=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER, HOME, SOLO]
    assert _text(transcript) == f"ok-{SOLO}", transcript
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "group,model", [(POOL, "anthropic/claude-opus-5-5"), ("anthropic/*", "anthropic/*")], ids=["pool", "wildcard"]
)
async def test_a_stream_frame_429_before_content_moves_once(group, model):
    router: Final = _router(group, model)
    requested: Final = POOL if group == POOL else "anthropic/claude-pick-both"
    with _pinned(), _upstream(("frame", "ok")) as calls:
        _, error = await _consume(router, requested, "messages", stream=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_stream_that_failed_after_content_is_not_restarted(api):
    router: Final = _router()
    with _pinned(), _upstream(("content500", "ok")) as calls:
        transcript, _ = await _consume(router, POOL, api, stream=True)
    assert _accounts(calls) == [HOME]
    assert _text(transcript) == f"ok-{HOME}", transcript
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_stream_recovered_before_content_reads_like_one_clean_stream(api):
    router: Final = _router()
    with _pinned(), _upstream(("start500", "ok")) as calls:
        transcript, error = await _consume(router, POOL, api, stream=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    assert transcript == await _clean_transcript(api, OTHER)
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_client_closing_a_recovered_stream_sends_nothing_more(api):
    router: Final = _router()
    with _pinned(), _upstream(("frame500", "ok", "ok")) as calls:
        transcript, error = await _consume(router, POOL, api, stream=True, close_after=1)
    assert error is None, error
    assert transcript, "the recovered stream yielded nothing before the client closed it"
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


class _RefuseLocally(CustomLogger):
    """A local rate limiter that refuses one account before the provider is called"""

    def __init__(self, account: str) -> None:
        super().__init__()
        self.account: Final = account

    async def async_pre_call_check(self, deployment, parent_otel_span):
        if deployment["model_info"]["id"] == self.account:
            raise litellm.RateLimitError(message="local rpm limit", llm_provider="anthropic", model=POOL)


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_local_pre_call_refusal_is_not_a_provider_attempt(api):
    router: Final = _router()
    with _pinned(_RefuseLocally(HOME)) as pin, _upstream(("ok",)) as calls:
        _, error = await _consume(router, POOL, api)
    assert error is None, error
    assert _accounts(calls) == [OTHER]
    assert [record.tried for record in pin.records] == [(), ()], pin.records
    router.discard()


@pytest.mark.asyncio
async def test_a_reused_metadata_dict_starts_each_request_with_no_history():
    router: Final = _router()
    shared: Final[dict[str, object]] = {}
    with _pinned(), _upstream((429, "ok")):
        _, first_error = await _consume(router, POOL, "chat", metadata=shared)
    with _pinned() as pin, _upstream(("ok",)) as calls:
        _, error = await _consume(router, POOL, "chat", metadata=shared)
    assert first_error is None and error is None, (first_error, error)
    assert _accounts(calls) == [OTHER]
    assert [record.tried for record in pin.records] == [()], pin.records
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_stream_that_sent_tool_arguments_is_not_restarted(api):
    router: Final = _router()
    with _pinned(), _upstream(("tool500", "ok")) as calls:
        transcript, _ = await _consume(router, POOL, api, stream=True)
    assert _accounts(calls) == [HOME], transcript
    assert f"ok-{OTHER}" not in repr(transcript), transcript
    router.discard()


def _responses_created(transcript: tuple[tuple[object, ...], ...]) -> int:
    return sum(1 for item in transcript if item[:1] == ("ResponsesAPIStreamEvents.RESPONSE_CREATED",))


async def _open(router: Router, model: str, api: str, **kwargs: object) -> object:
    """The streamed response object itself, for a row that reads what the router attached to it"""
    if api == "chat":
        return await router.acompletion(model=model, messages=MESSAGES, stream=True, **kwargs)
    if api == "messages":
        return await router.aanthropic_messages(model=model, messages=MESSAGES, max_tokens=8, stream=True, **kwargs)
    return await router.aresponses(model=model, input="hi", stream=True, **kwargs)


def _response_headers(response: object) -> Mapping[str, str]:
    hidden: Final = getattr(response, "_hidden_params", None)
    headers: Final = hidden.get("additional_headers") if isinstance(hidden, Mapping) else None
    return headers if isinstance(headers, Mapping) else {}


def _pool_with_fallback(num_retries: int = 2) -> Router:
    return Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
        ],
        model_group_retry_policy={POOL: POOLED},
        retry_policy=ROUTER_WIDE,
        fallbacks=[{POOL: [SOLO_GROUP]}],
        num_retries=num_retries,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )


@pytest.mark.asyncio
async def test_a_responses_client_holding_an_empty_message_item_gets_no_restart():
    """A stream that announced its finish before it failed has already handed the client an empty message item, so a
    restart would hand it a second response"""
    router: Final = _router()
    with _pinned(), _upstream(("finish500", "ok")) as calls:
        transcript, _ = await _consume(router, POOL, "responses", stream=True)
    assert _accounts(calls) == [HOME], transcript
    assert _responses_created(transcript) == 1, transcript
    router.discard()


@pytest.mark.asyncio
async def test_a_committed_tool_call_is_not_replayed_through_a_callers_fallback():
    router: Final = _pool_with_fallback()
    with _pinned(), _upstream(("tool500", "ok")) as calls:
        transcript, error = await _consume(router, POOL, "responses", stream=True)
    assert _accounts(calls) == [HOME], transcript
    assert _responses_created(transcript) == 1, transcript
    assert isinstance(error, litellm.InternalServerError), (error, transcript)
    router.discard()


@pytest.mark.asyncio
async def test_committed_text_still_takes_the_callers_fallback_as_a_continuation(tmp_path):
    """A text-only committed stream keeps the continuation fallback, which carries the text so far and adds to it.
    The transcript the client receives is written out, so a reader can judge the second announcement that the
    continuation's own contract makes"""
    router: Final = _pool_with_fallback()
    bodies: Final[list[bytes]] = []
    with _pinned(), _upstream(("content500", "ok"), bodies) as calls:
        transcript, error = await _consume(router, POOL, "responses", stream=True)
    (tmp_path / "committed-text-continuation.txt").write_text(
        "\n".join(f"{item[0]} {item[1:]}" for item in transcript), encoding="utf-8"
    )
    assert error is None, transcript
    assert _accounts(calls) == [HOME, SOLO], transcript
    assert _responses_created(transcript) == 2, transcript
    assert f"ok-{HOME}".encode() in bodies[1], bodies[1]
    router.discard()


OUTPUT_SHAPES: Final = ("text500", "tool500", "thinking500", "citation500")
TEXT_ONLY_SHAPES: Final = ("text500",)
# The Anthropic-to-Responses bridge drops citation deltas, so that shape reaches a Responses client as plain text;
# it is covered on Chat and Messages, where the client does receive it
SHAPE_CASES: Final = tuple(
    (api, shape) for api in APIS for shape in OUTPUT_SHAPES if (api, shape) != ("responses", "citation500")
)


@settings(max_examples=24, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(case=st.sampled_from(SHAPE_CASES))
@pytest.mark.asyncio
async def test_output_the_client_received_is_never_produced_twice(case):
    """Whatever field carries it, output the client already has commits the attempt. A second send is only the
    Responses continuation, which may carry text it already sent and add to it, and never other output"""
    api, shape = case
    router: Final = _pool_with_fallback()
    bodies: Final[list[bytes]] = []
    with _pinned(), _upstream((shape, "ok"), bodies) as calls:
        transcript, _ = await _consume(router, POOL, api, stream=True)
    router.discard()
    if _accounts(calls) == [HOME]:
        return
    assert (api, shape) == ("responses", *TEXT_ONLY_SHAPES), (api, shape, transcript)
    assert f"ok-{HOME}".encode() in bodies[1], (api, shape, bodies[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_stream_that_yielded_nothing_yet_is_still_recovered(api):
    router: Final = _pool_with_fallback()
    with _pinned(), _upstream(("start500", "ok")) as calls:
        transcript, error = await _consume(router, POOL, api, stream=True)
    assert error is None, (error, transcript)
    assert _accounts(calls) == [HOME, OTHER], transcript
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_recovered_stream_carries_the_headers_of_the_deployment_that_served_it(api):
    router: Final = _router()
    with _pinned(), _upstream(("frame500", "ok")) as calls:
        response: Final = await _open(router, POOL, api)
        consumed: Final = [item async for item in response]
    assert consumed, "the recovered stream yielded nothing"
    assert _accounts(calls) == [HOME, OTHER]
    hidden: Final = getattr(response, "_hidden_params", None) or {}
    assert hidden.get("model_id") == OTHER, hidden
    assert _response_headers(response).get("x-litellm-model-group") == POOL, _response_headers(response)
    router.discard()


class _CallRecorder(CustomLogger):
    """What the request's loggers were told: every success and failure, with the deployment it names"""

    def __init__(self) -> None:
        super().__init__()
        self.successes: list[str | None] = []
        self.failures: list[str | None] = []

    @staticmethod
    def _deployment(kwargs: object) -> str | None:
        params: Final = kwargs.get("litellm_params") if isinstance(kwargs, Mapping) else None
        info: Final = params.get("model_info") if isinstance(params, Mapping) else None
        model_id: Final = info.get("id") if isinstance(info, Mapping) else None
        return model_id if isinstance(model_id, str) else None

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.successes.append(self._deployment(kwargs))

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.failures.append(self._deployment(kwargs))


@pytest.mark.asyncio
async def test_a_stream_abandoned_on_a_held_refusal_is_never_logged_as_a_success():
    """A stream that opened and then failed before content, with the request ending on another deployment's
    refusal, is that deployment's failure. Logging it as a success bills the abandoned attempt and hides the error"""
    control_router: Final = _router()
    control: Final = _CallRecorder()
    with _pinned(control), _upstream(("ok",)):
        _, control_error = await _consume(control_router, POOL, "messages", stream=True)
    await asyncio.sleep(0.2)
    control_router.discard()
    assert control_error is None, control_error
    assert control.successes == [HOME], (
        "the logger cannot see a success here, so its silence proves nothing",
        control.successes,
    )

    router: Final = _router()
    recorder: Final = _CallRecorder()
    with _pinned(recorder, pin=_Pin(drain_failing=True)), _upstream((429, "frame500", "ok")) as calls:
        _, error = await _consume(router, POOL, "messages", stream=True)
    await asyncio.sleep(0.2)
    assert isinstance(error, litellm.RateLimitError), error
    assert _retry_after(error) == RETRY_AFTER, error
    assert _accounts(calls) == [HOME, OTHER]
    assert recorder.successes == [], recorder.successes
    router.discard()


class _ResponsesEvents:
    """A Responses stream of plain events, which fails with ``failure`` after yielding them"""

    def __init__(self, events: tuple[object, ...], failure: Exception) -> None:
        self._events: Final = iter(events)
        self._failure: Final = failure
        self._hidden_params: Final[dict[str, object]] = {}
        self.completed_response: Final = None

    def __aiter__(self) -> "_ResponsesEvents":
        return self

    async def __anext__(self) -> object:
        event: Final = next(self._events, None)
        if event is None:
            raise self._failure
        return event


def _responses_event(event_type: str, **fields: object) -> SimpleNamespace:
    return SimpleNamespace(type=event_type, **fields)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events,claims_output,recovers",
    [
        (
            (_responses_event("response.output_item.added", item=SimpleNamespace(type="function_call")),),
            False,
            False,
        ),
        ((_responses_event("response.created"), _responses_event("response.in_progress")), True, True),
    ],
    ids=["yielded-output-claimed-none", "yielded-none-claimed-output"],
)
async def test_responses_commitment_follows_what_the_client_received(events, claims_output, recovers):
    """What the client received decides, not what the failure says about itself: a provider that under-reports its
    output must not have it produced twice, and one that over-reports must not lose a clean recovery"""
    from litellm.exceptions import MidStreamFallbackError

    router: Final = _pool_with_fallback()
    original: Final = litellm.InternalServerError(message="boom", llm_provider="anthropic", model=POOL)
    failure: Final = MidStreamFallbackError(
        message="dropped",
        model=POOL,
        llm_provider="anthropic",
        original_exception=original,
        generated_content="ok-partial" if claims_output else "",
        is_pre_first_chunk=not claims_output,
    )
    fallback_answer: Final = _ResponsesEvents(
        (_responses_event("response.output_text.delta", delta=f"ok-{SOLO}"),), StopAsyncIteration()
    )
    received: Final[list[object]] = []
    raised: Final[list[BaseException]] = []
    with patch.object(
        router, "async_function_with_fallbacks_common_utils", new=AsyncMock(return_value=fallback_answer)
    ):
        wrapped: Final = await router._aresponses_streaming_iterator(
            response=_ResponsesEvents(tuple(events), failure),
            initial_kwargs={"model": POOL, "stream": True, "input": "hi", "num_retries": 0, **_pooled()},
        )
        try:
            async for item in wrapped:
                received.append(getattr(item, "delta", None))
        except Exception as error:  # noqa: BLE001  # what the client gets is what the row asserts
            raised.append(error)

    if recovers:
        assert raised == [] and received[-1:] == [f"ok-{SOLO}"], (raised, received)
    else:
        assert raised == [original] and f"ok-{SOLO}" not in received, (raised, received)
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["cw400", "cwframe"])
@pytest.mark.parametrize(
    "chains,asked,expected",
    [
        ({"context_window_fallbacks": [{POOL: [SOLO_GROUP]}]}, {}, [HOME, SOLO]),
        ({"fallbacks": [{POOL: [SOLO_GROUP]}]}, {}, [HOME, SOLO]),
        ({"content_policy_fallbacks": [{POOL: [SOLO_GROUP]}]}, {}, [HOME]),
        ({"context_window_fallbacks": [{"unrelated": [SOLO_GROUP]}]}, {"fallbacks": [SOLO_GROUP]}, [HOME, SOLO]),
    ],
    ids=["context-window-chain", "generic-chain", "only-another-class's-chain", "client-list-before-typed-list"],
)
async def test_a_context_window_refusal_takes_the_chain_the_dispatcher_would(refusal, chains, asked, expected):
    """A context-window refusal takes the chain the dispatcher takes, in its order: a client-format generic list
    first, then the context-window chain, else the generic one, and never another class's chain, whether it
    arrives as a status or as a pre-content frame: one predicate answers for both"""
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
        ],
        retry_policy=ROUTER_WIDE,
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
        **chains,
    )
    with _pinned(), _upstream((refusal, "ok")) as calls:
        transcript, error = await _consume(router, POOL, "messages", stream=True, **asked)
    assert _accounts(calls) == expected, (error, transcript)
    assert (_text(transcript) == f"ok-{SOLO}") is (expected == [HOME, SOLO]), (error, transcript)
    router.discard()


NOT_OPTED: Final = "claude-plain"


def _plain_router() -> Router:
    """A two-deployment group no stream recovery is configured for, the way stock LiteLLM ships"""
    return Router(
        model_list=[_deployment(NOT_OPTED, "anthropic/claude-plain", model_id) for model_id in (HOME, OTHER)],
        num_retries=2,
        retry_after=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_a_group_not_opted_into_stream_recovery_keeps_the_releases_stream_handling(api):
    """A pre-content stream failure in a group the router was not configured to recover goes where it went before
    stream recovery existed: one send, no retry in the group, the provider's error to the client"""
    router: Final = _plain_router()
    with _pinned(), _upstream(("frame500", "ok")) as calls:
        transcript, error = await _consume(router, NOT_OPTED, api, stream=True)
    assert _accounts(calls) == [HOME], (error, transcript)
    assert isinstance(error, litellm.InternalServerError), error
    assert transcript == (), transcript
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("stream", [False, True], ids=["opening", "stream-opening"])
async def test_a_group_not_opted_in_resends_its_429_the_way_the_release_does(api, stream):
    """The refusal hold is pool behaviour: a single-deployment group outside the switch, whose group policy names
    no class count, spends its plain budget on a 429 the way the release does and sends to that deployment again"""
    router: Final = Router(
        model_list=[_deployment(NOT_OPTED, "anthropic/claude-plain", HOME)],
        model_group_retry_policy={NOT_OPTED: {}},
        retry_policy=ROUTER_WIDE,
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(), _upstream((429, "ok")) as calls:
        _, error = await _consume(router, NOT_OPTED, api, stream=stream)
    assert error is None, error
    assert _accounts(calls) == [HOME, HOME]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api,stream,failure,expected",
    [
        ("chat", False, 500, litellm.InternalServerError),
        ("messages", False, 500, litellm.InternalServerError),
        ("responses", False, 500, litellm.InternalServerError),
        ("chat", False, "timeout", litellm.Timeout),
        ("messages", False, "timeout", litellm.Timeout),
        ("responses", False, "timeout", litellm.Timeout),
        ("messages", True, 500, litellm.InternalServerError),
        ("messages", True, "frame500", litellm.InternalServerError),
    ],
)
async def test_a_cooled_deployment_outside_the_switch_is_not_sent_again(api, stream, failure, expected):
    """Offering a cooled deployment to the retry gate is pool behaviour: a single-deployment group outside the switch
    that cooled on its own failure stops there, as the release's gate does"""
    router: Final = Router(
        model_list=[_deployment(NOT_OPTED, "anthropic/claude-plain", HOME)],
        model_group_retry_policy={NOT_OPTED: {}},
        retry_policy=ROUTER_WIDE,
        num_retries=2,
        retry_after=0,
        enable_health_check_routing=True,
        allowed_fails_policy=AllowedFailsPolicy(
            RateLimitErrorAllowedFails=0, InternalServerErrorAllowedFails=0, TimeoutErrorAllowedFails=0
        ),
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(), _upstream((failure, "ok")) as calls:
        _, error = await _consume(router, NOT_OPTED, api, stream=stream)
    assert isinstance(error, expected), error
    assert _accounts(calls) == [HOME]
    router.discard()


@pytest.mark.asyncio
async def test_a_non_retriable_frame_outside_the_switch_reaches_the_client_despite_a_fallback():
    """Outside the switch a pre-content frame whose status is neither 429 nor 5xx reaches the client as the provider
    sent it, as the release's frame-time rule has it, even with a caller fallback configured"""
    router: Final = Router(
        model_list=[
            _deployment(NOT_OPTED, "anthropic/claude-plain", HOME),
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
        ],
        retry_policy=ROUTER_WIDE,
        fallbacks=[{NOT_OPTED: [SOLO_GROUP]}],
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(), _upstream(("frame400", "ok")) as calls:
        raw, error = await _messages_bytes(router, model=NOT_OPTED)
    assert error is None, error
    assert _accounts(calls) == [HOME]
    assert _whole_sse_events(raw)[-1:] == (("error", "invalid_request_error"),), raw
    router.discard()


@pytest.mark.asyncio
async def test_a_context_window_only_chain_does_not_take_a_server_frame_over_outside_the_switch():
    """Outside the switch a context-window chain arms nothing for a server error, as the release's predicate has it:
    with no retry left, the provider's 500 frame reaches the client behind its message_start, unbuffered"""
    router: Final = Router(
        model_list=[
            _deployment(NOT_OPTED, "anthropic/claude-plain", HOME),
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
        ],
        retry_policy=ROUTER_WIDE,
        context_window_fallbacks=[{NOT_OPTED: [SOLO_GROUP]}],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(), _upstream(("start500", "ok")) as calls:
        raw, error = await _messages_bytes(router, model=NOT_OPTED)
    assert error is None, error
    assert _accounts(calls) == [HOME]
    assert [event[0] for event in _whole_sse_events(raw)] == ["message_start", "error"], raw
    router.discard()


@pytest.mark.asyncio
async def test_the_switch_set_in_router_settings_reaches_the_router(tmp_path, caplog):
    """The switch is a field of router_general_settings. Set through the proxy's own config load, only
    pool_model_groups reaches the router, on top of the proxy's async-only default: another field the file sets, such
    as pass_through_all_models, changes nothing. No warning says the key is ignored, and a stream then recovers
    through a pooled group and not through a non-pooled one"""
    import yaml

    from litellm.proxy.proxy_server import ProxyConfig

    model_list: Final = [
        *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
        *(_deployment(NOT_OPTED, "anthropic/claude-plain", model_id) for model_id in (SPARE, SOLO)),
    ]
    settings: Final = {
        "num_retries": 2,
        "retry_after": 0,
        "router_general_settings": {"pool_model_groups": [POOL], "pass_through_all_models": True},
    }
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump({"model_list": model_list, "router_settings": settings}))
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        router, _, _ = await ProxyConfig().load_config(router=None, config_file_path=str(config_file))
    assert not [record for record in caplog.records if "router_general_settings" in record.getMessage()]

    assert router.router_general_settings == RouterGeneralSettings(async_only_mode=True, pool_model_groups=(POOL,))
    with _pinned(), _upstream(("frame500", "ok")) as pooled_calls:
        _, pooled_error = await _consume(router, POOL, "chat", stream=True)
    with _pinned(), _upstream(("frame500", "ok")) as plain_calls:
        _, plain_error = await _consume(router, NOT_OPTED, "chat", stream=True)
    assert pooled_error is None and _accounts(pooled_calls) == [HOME, OTHER], (pooled_error, pooled_calls)
    assert isinstance(plain_error, litellm.InternalServerError) and len(plain_calls) == 1, (plain_error, plain_calls)
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("file_names_it", "expected_groups"),
    [(False, ()), (True, (POOL,))],
    ids=["only-the-database-names-it", "the-file-names-it"],
)
async def test_the_config_load_takes_router_general_settings_from_the_config_file_alone(
    tmp_path, file_names_it, expected_groups
):
    """A stored router_settings row fills every key the config file leaves out, but router_general_settings is the
    file's alone: a row that names it does not reach the router the config load builds"""
    import yaml

    from litellm.proxy.proxy_server import ProxyConfig

    stored: Final = {"router_general_settings": {"async_only_mode": False, "pool_model_groups": [NOT_OPTED]}}

    async def merged_from_database(self, config, prisma_client, store_model_in_db):
        self._settings_stores["router_settings"].apply_db_row(
            "router_settings", self._prepared_db_settings_values("router_settings", stored)
        )
        return config

    file_settings: Final = {"router_general_settings": {"pool_model_groups": [POOL]}} if file_names_it else {}
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "model_list": [_deployment(POOL, "anthropic/claude-opus-5-5", HOME)],
                "router_settings": {"num_retries": 0, **file_settings},
            }
        )
    )
    with (
        patch.object(ProxyConfig, "_update_config_from_db", new=merged_from_database),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),  # test-quality-ok: reads module global
        patch("litellm.proxy.proxy_server.store_model_in_db", True),  # test-quality-ok: reads module global
    ):
        router, _, _ = await ProxyConfig().load_config(router=None, config_file_path=str(config_file))
    assert router.router_general_settings == RouterGeneralSettings(
        async_only_mode=True, pool_model_groups=expected_groups
    )
    router.discard()


@pytest.mark.asyncio
async def test_a_database_row_naming_router_general_settings_is_dropped_as_the_release_drops_it(tmp_path):
    """router_general_settings is not a runtime-updatable router setting in the release (and /config/update refuses
    it), so the database settings path drops a row that names it: the router keeps what its config load gave it"""
    import yaml

    from litellm.proxy.proxy_server import ProxyConfig

    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "model_list": [_deployment(POOL, "anthropic/claude-opus-5-5", HOME)],
                "router_settings": {"router_general_settings": {"pool_model_groups": [POOL]}},
            }
        )
    )
    router, _, _ = await ProxyConfig().load_config(router=None, config_file_path=str(config_file))
    ProxyConfig._apply_router_settings(
        router, {"router_general_settings": {"pool_model_groups": [], "pass_through_all_models": True}}
    )
    assert router.router_general_settings == RouterGeneralSettings(async_only_mode=True, pool_model_groups=(POOL,))
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_a_stream_requested_by_an_alias_of_an_opted_in_group_is_recovered(api):
    """Callers reach the pool under an alias the router resolves to the pooled group, so the switch matches the
    group the request routes to as well as the name it asked for"""
    router: Final = Router(
        model_list=[_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)],
        model_group_alias={"anthropic/claude-opus-5-5": POOL},
        model_group_retry_policy={POOL: POOLED, "anthropic/claude-opus-5-5": POOLED},
        retry_policy=ROUTER_WIDE,
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    with _pinned(), _upstream(("frame500", "ok")) as calls:
        transcript, error = await _consume(router, "anthropic/claude-opus-5-5", api, stream=True)
    assert error is None, (error, transcript)
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "group,configured,asked_for,expected",
    [
        (NOT_OPTED, (), [NOT_OPTED], [HOME]),
        (POOL, (POOL,), [], [HOME, OTHER]),
    ],
    ids=["caller-asks-to-turn-it-on", "caller-asks-to-turn-it-off"],
)
async def test_a_caller_cannot_switch_stream_recovery_for_its_request(group, configured, asked_for, expected):
    """The switch is the router's own configuration: a request that names it, or router_general_settings, at the top
    level and in router_settings_override changes nothing"""
    from litellm.proxy.route_llm_request import route_request

    router: Final = Router(
        model_list=[_deployment(group, f"anthropic/{group}", model_id) for model_id in (HOME, OTHER)],
        model_group_retry_policy={POOL: POOLED},
        retry_policy=ROUTER_WIDE,
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=configured),
    )
    data: Final = {
        "model": group,
        "messages": MESSAGES,
        "stream": True,
        "pool_model_groups": asked_for,
        "router_general_settings": {"pool_model_groups": asked_for},
        "router_settings_override": {
            "pool_model_groups": asked_for,
            "router_general_settings": {"pool_model_groups": asked_for},
        },
    }
    received: Final[list[object]] = []
    raised: Final[list[BaseException]] = []
    with _pinned(), _upstream(("frame500", "ok")) as calls:
        try:
            routed = await route_request(data=data, llm_router=router, user_model=None, route_type="acompletion")
            response = await routed
            async for chunk in response:
                received.append(chunk)
        except Exception as error:  # noqa: BLE001  # what the client gets is what the row asserts
            raised.append(error)
    assert _accounts(calls) == expected, (raised, received)
    assert bool(raised) is (expected == [HOME]), (raised, received)
    router.discard()


def _whole_sse_events(raw: bytes) -> tuple[tuple[object, ...], ...]:
    """The events an SSE client decodes: only frames that reached their terminating blank line"""
    blocks: Final = raw.replace(b"\r\n", b"\n").split(b"\n\n")
    return _sse_events(b"\n\n".join(blocks[:-1]) + b"\n\n") if len(blocks) > 1 else ()


async def _messages_bytes(router: Router, model: str = POOL, **kwargs: object) -> tuple[bytes, Exception | None]:
    try:
        response: Final = await router.aanthropic_messages(
            model=model, messages=MESSAGES, max_tokens=8, stream=True, **kwargs
        )
        return b"".join([chunk async for chunk in response]), None
    except Exception as error:  # noqa: BLE001  # what the client gets is what the row asserts
        return b"", error


@pytest.mark.asyncio
@pytest.mark.parametrize("cut_from_end", [1, 2], ids=["split-before-last-newline", "split-before-both-newlines"])
async def test_a_terminal_frame_split_before_its_delimiter_still_decodes_on_the_client(cut_from_end):
    """The client gets the provider's last error frame as one decoded event, whichever read its blank line came in"""
    router: Final = _router()
    with _pinned(), _upstream(("frame500", "frame500", ("frame500", cut_from_end))) as calls:
        raw, error = await _messages_bytes(router)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER, HOME]
    assert _whole_sse_events(raw)[-1:] == (("error", "api_error"),), raw
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame,chains,expected_type",
    [
        ("cwframe", {"content_policy_fallbacks": [{POOL: [SOLO_GROUP]}]}, "invalid_request_error"),
        ("frame400", {"context_window_fallbacks": [{POOL: [SOLO_GROUP]}]}, "invalid_request_error"),
    ],
    ids=["context-window-frame-with-only-a-policy-chain", "plain-400-frame-with-only-a-context-window-chain"],
)
async def test_a_frame_no_chain_takes_over_reaches_the_client_as_sent(frame, chains, expected_type):
    """A chain configured for another class of failure is no fallback for this one, so the client gets the
    provider's own frame, not an error the fallback chain raises for a list it cannot use"""
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
        ],
        retry_policy=ROUTER_WIDE,
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
        **chains,
    )
    with _pinned(), _upstream((frame, "ok")) as calls:
        raw, error = await _messages_bytes(router)
    assert error is None, error
    assert _accounts(calls) == [HOME]
    assert _whole_sse_events(raw)[-1:] == (("error", expected_type),), raw
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event",
    [
        _responses_event("response.refusal.delta", delta="declined"),
        _responses_event("response.output_text.annotation.added", annotation={"type": "url_citation"}),
        _responses_event("response.content_part.done", part={"type": "refusal", "refusal": "declined"}),
    ],
    ids=["refusal-delta", "annotation-added", "refusal-part-done"],
)
async def test_a_refusal_or_annotation_the_client_received_is_not_followed_by_a_backup_response(event):
    """The continuation input holds only output text, so after a refusal or an annotation the client received,
    the failure reaches the client instead of a second response that drops them"""
    router: Final = _pool_with_fallback()
    original: Final = litellm.InternalServerError(message="boom", llm_provider="openai", model=POOL)
    failure: Final = MidStreamFallbackError(
        message="dropped", model=POOL, llm_provider="openai", original_exception=original, generated_content=""
    )
    backup: Final = _ResponsesEvents(
        (_responses_event("response.output_text.delta", delta=f"ok-{SOLO}"),), StopAsyncIteration()
    )
    received: Final[list[object]] = []
    raised: Final[list[BaseException]] = []
    with patch.object(router, "async_function_with_fallbacks_common_utils", new=AsyncMock(return_value=backup)):
        wrapped: Final = await router._aresponses_streaming_iterator(
            response=_ResponsesEvents((_responses_event("response.created"), event), failure),
            initial_kwargs={"model": POOL, "stream": True, "input": "hi", "num_retries": 0, **_pooled()},
        )
        try:
            async for item in wrapped:
                received.append(getattr(item, "type", None))
        except Exception as error:  # noqa: BLE001  # what the client gets is what the row asserts
            raised.append(error)

    assert raised == [original], (raised, received)
    assert received == ["response.created", event.type], received
    router.discard()


@pytest.mark.asyncio
async def test_a_last_attempt_messages_read_stall_surfaces_as_a_timeout():
    router: Final = _router()
    with _pinned(), _upstream(("stall", "ok")) as calls:
        _, error = await _consume(router, POOL, "messages", stream=True, num_retries=0)
    assert isinstance(error, litellm.Timeout), error
    assert _accounts(calls) == [HOME]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_every_pre_content_frame_of_a_request_is_in_the_history_its_last_hop_reads(api):
    router: Final = _pool_with_fallback()
    with _pinned() as pin, _upstream(("frame500", "frame500", "frame500", "ok")) as calls:
        transcript, error = await _consume(router, POOL, api, stream=True)
    assert error is None, (error, transcript)
    assert _accounts(calls) == [HOME, OTHER, HOME, SOLO]
    assert [(a.deployment_id, a.status_code) for a in pin.records[-1].tried] == [
        (HOME, 500),
        (OTHER, 500),
        (HOME, 500),
    ], pin.records
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["frame400", "frame401"])
async def test_a_frame_no_retry_covers_still_reaches_the_callers_fallback(refusal):
    """A request that spends no intra-pool retry still gets the caller's cross-group fallback, as it does for the
    same refusal before a stream opens"""
    router: Final = _pool_with_fallback()
    with _pinned(), _upstream((refusal, "ok")) as calls:
        transcript, error = await _consume(router, POOL, "messages", stream=True, num_retries=0)
    assert error is None, (error, transcript)
    assert _accounts(calls) == [HOME, SOLO], transcript
    assert _text(transcript) == f"ok-{SOLO}", transcript
    router.discard()


@pytest.mark.asyncio
async def test_an_opening_refusal_and_a_frame_refusal_take_the_same_callers_fallback():
    opening_router: Final = _pool_with_fallback()
    frame_router: Final = _pool_with_fallback()
    with _pinned(), _upstream((401, "ok")) as opening_calls:
        _, opening_error = await _consume(opening_router, POOL, "messages", stream=True, num_retries=0)
    with _pinned(), _upstream(("frame401", "ok")) as frame_calls:
        _, frame_error = await _consume(frame_router, POOL, "messages", stream=True, num_retries=0)
    assert opening_error is None and frame_error is None, (opening_error, frame_error)
    assert _accounts(opening_calls) == _accounts(frame_calls) == [HOME, SOLO]
    opening_router.discard()
    frame_router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal,expected", [(401, [HOME, OTHER]), ("frame401", [HOME, OTHER])])
async def test_a_stream_retry_skips_the_refusing_deployment_as_an_opening_retry_does(refusal, expected):
    router: Final = _router()
    _cool(router, (HOME, OTHER))
    with _pinned() as pin, _upstream((refusal, "ok")) as calls:
        _, error = await _consume(router, POOL, "messages", stream=True)
    assert error is None, error
    assert _accounts(calls) == expected
    assert [(a.deployment_id, a.status_code) for a in pin.records[-1].tried] == [(HOME, 401)], pin.records
    router.discard()


class _RetryCountWriter(CustomLogger):
    """Writes a retry count into the request's metadata on every pass, as another request sharing the caller's
    metadata dict would"""

    def __init__(self, count: int) -> None:
        super().__init__()
        self.count: Final = count

    async def async_filter_deployments(
        self, model, healthy_deployments, messages, request_kwargs=None, parent_otel_span=None
    ):
        for key in ("metadata", "litellm_metadata"):
            bucket = (request_kwargs or {}).get(key)
            if isinstance(bucket, dict):
                bucket["attempted_retries"] = self.count
        return healthy_deployments


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("stream,failure", [(False, 500), (True, "frame500")], ids=["opening", "stream-frame"])
@pytest.mark.parametrize("planted", [0, 2], ids=["metadata-reset", "metadata-spent"])
async def test_the_retries_a_request_spent_are_its_own_whatever_its_metadata_says(api, stream, failure, planted):
    router: Final = _router(disable_cooldowns=True)
    with (
        _pinned(_RetryCountWriter(planted), pin=_Pin(hold=HOME)),
        _upstream((failure, failure, failure, "ok")) as calls,
    ):
        transcript, error = await _consume(router, POOL, api, stream=stream)
    assert _accounts(calls) == [HOME, HOME, HOME]
    sent_as_a_frame: Final = (
        api == "messages" and stream and error is None and transcript[-1:] == (("error", "api_error"),)
    )
    assert sent_as_a_frame or isinstance(error, litellm.InternalServerError), (error, transcript)
    router.discard()


class _ModelInfoOverwriter(CustomLogger):
    """Rewrites the routed deployment in the request's metadata after selection, as another request sharing the
    caller's metadata dict would"""

    async def async_pre_call_deployment_hook(self, kwargs, call_type):
        for key in ("metadata", "litellm_metadata"):
            bucket = kwargs.get(key)
            if isinstance(bucket, dict) and isinstance(bucket.get("model_info"), dict):
                bucket["model_info"] = {**bucket["model_info"], "id": SPARE}


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_streams_failure_is_charged_to_the_deployment_it_opened_on(api):
    router: Final = _router()
    with _pinned(_ModelInfoOverwriter()) as pin, _upstream(("frame500", "ok")) as calls:
        _, error = await _consume(router, POOL, api, stream=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    assert [(a.deployment_id, a.status_code) for a in pin.records[1].tried] == [(HOME, 500)], pin.records
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_context_window_refusal_on_a_stream_retry_takes_the_callers_context_window_fallback(api):
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
        ],
        model_group_retry_policy={POOL: POOLED},
        retry_policy=ROUTER_WIDE,
        context_window_fallbacks=[{POOL: [SOLO_GROUP]}],
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(), _upstream(("frame500", "cw400", "ok")) as calls:
        transcript, error = await _consume(router, POOL, api, stream=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER, SOLO]
    assert _text(transcript) == f"ok-{SOLO}", transcript
    router.discard()


class _ByteStream:
    """A provider stream of raw SSE bytes, the shape the Messages pass-through router wraps"""

    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._chunks: Final = iter(chunks)
        self._hidden_params: Final[dict[str, object]] = {}

    def __aiter__(self) -> "_ByteStream":
        return self

    async def __anext__(self) -> bytes:
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration from None


class _ProviderBoundary(CustomLogger):
    """Records which router-owned keys reach a provider function (at its deployment hook) and the deployment failure
    hook"""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[frozenset[str]] = []

    def _router_keys(self, kwargs: object) -> frozenset[str]:
        keys: Final = (ROUTING_PASS_KWARG, POOL_ATTEMPTS_KWARG)
        return frozenset(key for key in keys if isinstance(kwargs, Mapping) and key in kwargs)

    async def async_pre_call_deployment_hook(self, kwargs, call_type):
        self.seen.append(self._router_keys(kwargs))

    async def async_post_call_failure_deployment_hook(self, request_data, exception, call_type):
        self.seen.append(self._router_keys(request_data))


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_router_owned_keys_never_reach_a_provider_function_or_its_failure_hook(api):
    boundary: Final = _ProviderBoundary()
    router: Final = _router()
    with _pinned(boundary), _upstream(("frame500", "ok")) as calls:
        _, error = await _consume(router, POOL, api, stream=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    assert len(boundary.seen) >= 2 and set(boundary.seen) == {frozenset()}, boundary.seen
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_router_owned_keys_a_caller_plants_never_reach_a_provider_function(api):
    """A caller that sends the router's own key names on a request outside the pool, where the router neither sets nor
    takes them back, still never hands them to a provider"""
    boundary: Final = _ProviderBoundary()
    router: Final = _plain_router()
    planted: Final = {ROUTING_PASS_KWARG: RoutingPass(tried=()), POOL_ATTEMPTS_KWARG: ()}
    with _pinned(boundary), _upstream(("ok",)) as calls:
        _, error = await _consume(router, NOT_OPTED, api, **planted)
    assert error is None, error
    assert len(calls) == 1, calls
    assert boundary.seen, "no provider function ran"
    assert not frozenset().union(*boundary.seen), boundary.seen
    router.discard()


@pytest.mark.asyncio
async def test_router_owned_keys_never_reach_the_embedding_provider_function():
    boundary: Final = _ProviderBoundary()
    router: Final = Router(
        model_list=[_deployment("embed", "openai/text-embedding-3-small", SPARE)],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=("embed",)),
    )
    with _pinned(boundary), _upstream(("embedding",)) as calls:
        embedded: Final = await router.aembedding(model="embed", input="hi")
    assert embedded.data[0]["embedding"] == [0.5]
    assert _accounts(calls) == [SPARE]
    assert boundary.seen == [frozenset()], boundary.seen
    router.discard()


class _PlantedAtProvider(CustomLogger):
    """Records the values a caller planted under the router's own key names, as a provider function receives them"""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[object, object]] = []

    async def async_pre_call_deployment_hook(self, kwargs, call_type):
        metadata: Final = kwargs.get("metadata") or {}
        self.seen.append(
            (
                kwargs.get(ROUTING_PASS_KWARG),
                kwargs.get(POOL_ATTEMPTS_KWARG),
                metadata.get(POOLED_ROUTE_KEY),
                metadata.get("caller_note"),
            )
        )


async def _pass_through_call(router: Router, kind: str, planted: Mapping[str, object]) -> object:
    match kind:
        case "embedding":
            return (await router.aembedding(model=kind, input="hi", **planted)).data[0]["embedding"]
        case "speech":
            return (await router.aspeech(model=kind, input="hi", voice="alloy", **planted)).content
        case "image":
            return (await router.aimage_generation(model=kind, prompt="hi", **planted)).data[0].url
        case "text_completion":
            return (await router.atext_completion(model=kind, prompt="hi", **planted)).choices[0].text
        case _:
            raise AssertionError(kind)


_PASS_THROUGH_PATHS: Final = (
    ("embedding", "openai/text-embedding-3-small", "embedding", [0.5]),
    ("speech", "openai/tts-1", "speech", b"audio"),
    ("image", "openai/dall-e-3", "image", "https://example.test/image.png"),
    ("text_completion", "text-completion-openai/gpt-3.5-turbo-instruct", "completion", "ok"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "model", "outcome", "answer"), _PASS_THROUGH_PATHS, ids=[row[0] for row in _PASS_THROUGH_PATHS]
)
async def test_a_request_outside_the_pool_reaches_the_provider_as_sent_less_the_router_reserved_keys(
    kind, model, outcome, answer
):
    """A request outside the pool is the release's request unless it carries a router-reserved key, which is removed:
    the provider function gets the caller's own metadata, never _routing_pass, _pool_attempts or _pooled_route, and
    the provider's answer comes back"""
    seen_at_provider: Final = _PlantedAtProvider()
    router: Final = Router(model_list=[_deployment(kind, model, SPARE)], num_retries=0, retry_after=0)
    planted: Final = {
        ROUTING_PASS_KWARG: "planted-pass",
        POOL_ATTEMPTS_KWARG: "planted-attempts",
        "metadata": {POOLED_ROUTE_KEY: HOME, "caller_note": "kept"},
    }
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(litellm, "callbacks", [seen_at_provider])
        with _upstream((outcome,)) as calls:
            got: Final = await _pass_through_call(router, kind, planted)
    assert got == answer
    assert _accounts(calls) == [SPARE]
    assert seen_at_provider.seen, "no provider function ran"
    assert set(seen_at_provider.seen) == {(None, None, None, "kept")}, seen_at_provider.seen
    router.discard()


class _CallKeys(CustomLogger):
    """Records the keys of each provider call's kwargs, at the deployment hook"""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[frozenset[str]] = []

    async def async_pre_call_deployment_hook(self, kwargs, call_type):
        self.seen.append(frozenset(kwargs))


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_callers_route_fact_in_metadata_changes_nothing_outside_the_pool(api):
    """A caller that writes the router's own route fact into its metadata gets the release's handling for its
    non-pooled group, the same calls and the same stream as a request that wrote nothing"""
    planted: Final[dict[str, object]] = {"metadata": {POOLED_ROUTE_KEY: HOME}}
    outcomes: Final = ("frame500", "ok")
    stock_accounts: Final = [HOME, HOME] if api == "messages" else [HOME]
    results: Final[list[tuple[list[str], object, str]]] = []
    for extra in ({}, planted):
        router: Final = _plain_router()
        with _pinned(), _upstream(outcomes) as calls:
            transcript, error = await _consume(router, NOT_OPTED, api, stream=True, **extra)
        assert _accounts(calls) == stock_accounts, (extra, calls, error)
        assert (error is None) == (api == "messages"), (extra, error)
        results.append((_accounts(calls), type(error).__name__, repr(transcript)))
        router.discard()
    assert results[0] == results[1], results


@pytest.mark.asyncio
async def test_a_pooled_chat_stream_retry_sends_no_caller_fallback_controls_to_the_provider():
    """The per-request fallback controls belong to the router's own chain, so a pooled stream's retry hands the
    provider the same kwargs an opening attempt does"""
    keys: Final = _CallKeys()
    router: Final = _router()
    controls: Final = {"fallbacks": [{POOL: [SOLO_GROUP]}], "context_window_fallbacks": [{POOL: [SOLO_GROUP]}]}
    with _pinned(keys), _upstream(("frame500", "ok")) as calls:
        _, error = await _consume(router, POOL, "chat", stream=True, **controls)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    assert len(keys.seen) == 2, keys.seen
    assert keys.seen[1] - keys.seen[0] == frozenset(), (keys.seen[0], keys.seen[1])
    assert not any(key in keys.seen[1] for key in ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks"))
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_a_pooled_stream_retrys_own_failure_cools_the_deployment_it_ran_on(api):
    """A retry that fails before content is an attempt of its own deployment, so it reaches the failure path and
    cools that deployment, as an opening attempt's failure does"""
    from litellm.router_utils.cooldown_handlers import get_cooldown_deployments

    router: Final = _router()
    with _pinned(), _upstream(("frame500", "frame500", "frame500")) as calls:
        _, error = await _consume(router, POOL, api, stream=True)
    assert error is not None
    assert _accounts(calls) == [HOME, OTHER, HOME], calls
    assert set(get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)) == {HOME, OTHER}
    router.discard()


@pytest.mark.asyncio
async def test_a_pre_content_authentication_frame_moves_once_where_the_policy_names_it():
    router: Final = _router()
    with _pinned(), _upstream(("frame401", "ok")) as calls:
        transcript, error = await _consume(router, POOL, "messages", stream=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    assert _text(transcript) == f"ok-{OTHER}", transcript
    router.discard()


_SSE_BLANK_LINES: Final = (b"\n\n", b"\r\n\r\n", b"\n\r\n", b"\r\n\n", b"\r\r", b"\r\n\r")


@contextmanager
def _streams_read_to_their_end() -> Iterator[list[tuple[str, RouterStreamFailureContext | None, list[bool]]]]:
    """Inside _upstream: for each provider stream, in order, the account, the stream failure context bound to its
    reads, and a one-item list that turns True once the router has read the stream to its end"""
    streams: Final[list[tuple[str, RouterStreamFailureContext | None, list[bool]]]] = []
    answer: Final = httpx.AsyncClient.send

    async def send(client: object, request: httpx.Request, *args: object, **kwargs: object) -> httpx.Response:
        response: Final = await answer(client, request, *args, **kwargs)
        if response.headers.get("content-type") != "text/event-stream":
            return response
        account: Final = HOSTS[request.url.host]
        source: Final = cast("AsyncIterator[bytes]", response.stream)  # cast-ok: the stand-in's own byte stream
        ended: Final = [False]

        async def pieces() -> AsyncIterator[bytes]:
            async for piece in source:
                if not any(entry[2] is ended for entry in streams):
                    streams.append((account, ROUTER_STREAM_FAILURE_CONTEXT.get(), ended))
                yield piece
            ended[0] = True  # rebind-ok: the router read this stream to its end

        read: Final = httpx.Response(response.status_code, headers=response.headers, content=pieces())
        read.request = request
        return read

    with patch.object(httpx.AsyncClient, "send", send):
        yield streams


@pytest.mark.asyncio
@pytest.mark.parametrize("blank_line", _SSE_BLANK_LINES, ids=[repr(b)[2:-1] for b in _SSE_BLANK_LINES])
async def test_an_abandoned_attempt_is_recognised_before_its_stream_ends_whatever_line_ends_its_frame(blank_line):
    """The SSE spec ends a line with CRLF, LF or CR in any mix, and a blank line ends an event. However the second account's
    pre-content error frame ends, the router recognises it in the read that carries it and never reads on to the
    stream's end, where a logger inside the reads would act before the router decides; the context bound to the second account's
    reads says abandoned once the router ends the request on the first account's held 429"""
    opening: Final = _sse((("message_start", {"type": "message_start", "message": {"id": "m", "content": []}}),))
    framed: Final = (
        opening + b'event: error\ndata: {"type": "error", "error": {"type": "api_error", "message": "x"}}' + blank_line
    )
    router: Final = _router()
    with (
        _pinned(pin=_Pin(drain_failing=True)),
        _upstream((429, framed, "ok")) as calls,
        _streams_read_to_their_end() as streams,
    ):
        _, error = await _messages_bytes(router)
    assert isinstance(error, litellm.RateLimitError), error
    assert _accounts(calls) == [HOME, OTHER]
    seen: Final = [
        (account, context is not None and context.abandoned, ended[0]) for account, context, ended in streams
    ]
    assert seen == [(OTHER, True, False)], seen
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize(
    "outcome,expected",
    [(429, litellm.RateLimitError), (401, litellm.AuthenticationError), ("timeout", litellm.Timeout)],
)
async def test_a_deployment_id_request_is_single_target_and_takes_the_router_wide_zeros(api, outcome, expected):
    """A deployment id resolves to one deployment, so it is no pooled route and runs as the release runs it, with the
    router-wide retry values the operator sets: its 429, 401 and timeout end the request after one call, and it is
    never widened to the deployment's group"""
    router: Final = _router(retry_policy=ROUTER_WIDE)
    with _pinned() as pin, _upstream((outcome, "ok")) as calls:
        _, error = await _consume(router, HOME, api)
    assert isinstance(error, expected), error
    assert _accounts(calls) == [HOME]
    assert outcome != 429 or _retry_after(error) == RETRY_AFTER, error
    assert pin.records == [], pin.records
    router.discard()


def _ids(deployments: object) -> list[str]:
    return [d["model_info"]["id"] for d in deployments]  # pyright: ignore[reportIndexIssue, reportGeneralTypeIssues]  # router deployment dicts


def _refused(account: str) -> litellm.RateLimitError:
    refusal: Final = litellm.RateLimitError(message="refused", llm_provider="anthropic", model=POOL)
    refusal.failed_deployment_id = account  # pyright: ignore[reportAttributeAccessIssue]  # the router stamps any error
    return refusal


def _server_error(account: str) -> litellm.InternalServerError:
    error: Final = litellm.InternalServerError(message="boom", llm_provider="anthropic", model=POOL)
    error.failed_deployment_id = account  # pyright: ignore[reportAttributeAccessIssue]  # the router stamps any error
    return error


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_an_alias_named_in_the_switch_takes_pool_behaviour_at_every_gate(api):
    """One resolution decides the request: a group the switch names, reached under its alias, gets the pool's gates
    too, so the deployment that refused with 429 is not sent to again"""
    router: Final = Router(
        model_list=[_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)],
        model_group_alias={"anthropic/claude-opus-5-5": POOL},
        model_group_retry_policy={"anthropic/claude-opus-5-5": POOLED, POOL: POOLED},
        retry_policy=ROUTER_WIDE,
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
        cooldown_time=60,
        enable_health_check_routing=True,
        allowed_fails_policy=AllowedFailsPolicy(
            RateLimitErrorAllowedFails=0, InternalServerErrorAllowedFails=0, TimeoutErrorAllowedFails=0
        ),
        allowed_fails=1000,
    )
    with _pinned(pin=_Pin(drain_failing=True)), _upstream((429, 500, "ok")) as calls:
        _, error = await _consume(router, "anthropic/claude-opus-5-5", api)
    assert isinstance(error, litellm.RateLimitError), error
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_group_outside_the_switch_keeps_the_releases_first_failure_grant(api):
    """Outside the switch the opening loop is the release's own: the grant the first failure's class committed to
    is kept for the next failure, so a 500 then a 429 still leaves a retry the release would have spent"""
    router: Final = Router(
        model_list=[_deployment(NOT_OPTED, "anthropic/claude-plain", model_id) for model_id in (HOME, OTHER)],
        model_group_retry_policy={NOT_OPTED: RetryPolicy(InternalServerErrorRetries=2, RateLimitErrorRetries=0)},
        retry_policy=ROUTER_WIDE,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(), _upstream((500, 429, "ok")) as calls:
        _, error = await _consume(router, NOT_OPTED, api)
    assert error is None, error
    assert len(calls) == 3, _accounts(calls)
    router.discard()


@pytest.mark.asyncio
async def test_a_messages_read_stall_outside_the_switch_is_retried_the_way_the_release_does():
    """Under the operator's router-wide policy (TimeoutErrorRetries 0) a body that stalls after message_start is the
    release's to handle outside the switch: the release spends its plain budget on it and the retry's stream reaches
    the client, where a pooled request ends on its Timeout after one send"""
    router: Final = Router(
        model_list=[
            *(_deployment(NOT_OPTED, "anthropic/claude-plain", model_id) for model_id in (HOME, OTHER)),
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (SPARE, SOLO)),
        ],
        retry_policy=ROUTER_WIDE,
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(), _upstream(("stall", "ok")) as calls:
        transcript, error = await _consume(router, NOT_OPTED, "messages", stream=True)
    with _pinned(), _upstream(("stall", "ok")) as pooled_calls:
        _, pooled_error = await _consume(router, POOL, "messages", stream=True)
    assert error is None, (error, transcript)
    assert len(calls) == 2, _accounts(calls)
    assert isinstance(pooled_error, litellm.Timeout), pooled_error
    assert len(pooled_calls) == 1, _accounts(pooled_calls)
    router.discard()


class _ExcludeEverything(CustomLogger):
    """A filter callback that excludes every offered deployment through the request's own kwargs, and notes the
    RoutingPass it was handed"""

    def __init__(self) -> None:
        super().__init__()
        self.passes: list[object] = []

    async def async_filter_deployments(
        self, model, healthy_deployments, messages, request_kwargs=None, parent_otel_span=None
    ):
        if request_kwargs is not None:
            view: Final = cast("dict[str, object]", request_kwargs)  # cast-ok: the request's own kwargs
            self.passes.append(view.get(ROUTING_PASS_KWARG))
            offered: Final = cast("list[dict[str, object]]", healthy_deployments)  # cast-ok: the offered deployments
            view["_excluded_deployment_ids"] = _ids(offered)
        return healthy_deployments


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_callback_written_exclusion_outside_the_switch_is_honoured_the_way_the_release_does(api: str):
    """Outside the switch, selection reads the request's exclusions after the filter callbacks, as the release does,
    and the callbacks are handed no RoutingPass: a callback that excludes the group's only deployment leaves nothing
    to send to"""
    excluder: Final = _ExcludeEverything()
    router: Final = Router(
        model_list=[_deployment(NOT_OPTED, "anthropic/claude-plain", HOME)],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(excluder), _upstream(("ok",)) as calls:
        _, error = await _consume(router, NOT_OPTED, api)
    assert error is not None
    assert calls == []
    assert excluder.passes and all(handed is None for handed in excluder.passes), excluder.passes
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_an_exact_group_outside_the_switch_beats_a_pooled_wildcard(api: str):
    """Entry decides by the resolution selection uses, where an exact group wins over a wildcard: a request to an
    exact group outside the switch runs the release loop even when a pooled wildcard also matches its name, and so
    keeps the first failure's grant for a 429 that follows a 500"""
    router: Final = Router(
        model_list=[
            _deployment("anthropic/exact", "anthropic/claude-exact", SPARE),
            _deployment("anthropic/*", "anthropic/*", HOME),
        ],
        retry_policy=ROUTER_WIDE,
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=("anthropic/*",)),
    )
    with _pinned(), _upstream((500, 429, "ok")) as calls:
        _, error = await _consume(router, "anthropic/exact", api)
    assert error is None, error
    assert _accounts(calls) == [SPARE, SPARE, SPARE]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("spelling", ["anthropic/claude-opus-5-5", POOL])
async def test_every_spelling_of_a_pooled_group_takes_the_pool(api: str, spelling: str):
    """The switch names the configured group, and both of its spellings, its alias and the group itself, resolve to
    the same deployment: both are pooled routes, and neither is sent again to the deployment that refused"""
    router: Final = Router(
        model_list=[_deployment(POOL, "anthropic/claude-opus-5-5", HOME)],
        model_group_alias={"anthropic/claude-opus-5-5": POOL},
        model_group_retry_policy={POOL: POOLED, "anthropic/claude-opus-5-5": POOLED},
        retry_policy=RetryPolicy(RateLimitErrorRetries=1, TimeoutErrorRetries=0),
        num_retries=1,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    with _pinned(), _upstream((429, "ok")) as calls:
        _, error = await _consume(router, spelling, api)
    assert isinstance(error, litellm.RateLimitError), error
    assert _accounts(calls) == [HOME]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_callers_model_info_metadata_does_not_opt_a_group_into_the_pool(api: str):
    """No deployment is picked when a request enters, so metadata naming a pooled deployment is not a pick: the
    request to a group outside the switch keeps the release loop"""
    router: Final = Router(
        model_list=[
            _deployment(NOT_OPTED, "anthropic/claude-plain", SPARE),
            _deployment(POOL, "anthropic/claude-opus-5-5", HOME),
        ],
        retry_policy=ROUTER_WIDE,
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    metadata: Final = {"model_info": {"id": HOME}}
    with _pinned(), _upstream((500, 429, "ok")) as calls:
        _, error = (
            await _consume(router, NOT_OPTED, api, metadata=metadata)
            if api == "chat"
            else await _consume(router, NOT_OPTED, api, litellm_metadata=metadata)
        )
    assert error is None, error
    assert _accounts(calls) == [SPARE, SPARE, SPARE]
    router.discard()


@pytest.mark.asyncio
async def test_a_configured_fallback_input_does_not_replace_a_committed_streams_continuation():
    """A configured dict target that names its own input would turn the continuation into a restart, so the
    continuation keeps the text the client already has"""
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
        ],
        model_group_retry_policy={POOL: POOLED},
        retry_policy=ROUTER_WIDE,
        fallbacks=[{POOL: [{"model": SOLO_GROUP, "input": "replacement, no prior text"}]}],
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    bodies: Final[list[bytes]] = []
    with _pinned(), _upstream(("content500", "ok"), bodies) as calls:
        transcript, error = await _consume(router, POOL, "responses", stream=True)
    assert error is None, transcript
    assert _accounts(calls) == [HOME, SOLO], transcript
    assert f"ok-{HOME}".encode() in bodies[1], bodies[1]
    assert b"replacement, no prior text" not in bodies[1], bodies[1]
    router.discard()


@pytest.mark.asyncio
async def test_a_continuation_ignores_an_unrelated_fallback_targets_extra_key():
    router: Final = _pool_with_fallback()
    bodies: Final[list[bytes]] = []
    fallbacks: Final = [
        {"unrelated": [{"model": SOLO_GROUP, 1: "unused"}]},
        {POOL: [SOLO_GROUP]},
    ]
    with _pinned(), _upstream(("content500", "ok"), bodies) as calls:
        transcript, error = await _consume(router, POOL, "responses", stream=True, fallbacks=fallbacks)
    assert error is None, (error, transcript)
    assert _accounts(calls) == [HOME, SOLO]
    assert f"ok-{HOME}".encode() in bodies[1]
    router.discard()


@pytest.mark.asyncio
async def test_an_attempt_ended_on_its_own_refusal_is_not_marked_abandoned():
    """The pin holds the first account, which answers with a 429 frame and nothing else refused: the request ends on that attempt's
    own refusal, so its context is not marked abandoned"""
    router: Final = _router()
    _cool(router, (HOME, OTHER))
    with _pinned(pin=_Pin(hold=HOME)), _upstream(("frame", "ok")) as calls, _failure_contexts_at_reads() as seen:
        _, error = await _messages_bytes(router)
    assert isinstance(error, litellm.RateLimitError), error
    assert _accounts(calls) == [HOME]
    assert [(account, context.abandoned) for account, context in seen if context is not None] == [(HOME, False)], seen
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policies", [{"model_group_retry_policy": {POOL: POOLED}, "retry_policy": ROUTER_WIDE}], ids=["pool-policy"]
)
async def test_an_attempt_closed_before_no_deployment_is_left_is_marked_abandoned(policies):
    """The first account refuses the opening with a 429 and the second sends a 500 frame. With no cooldown bypass both are cooling, so
    the request ends because no deployment is left, whether the stream's retry or the fallback path's selection finds
    that. The second account's attempt, which the router closed before, reads abandoned, so a logger inside its reads leaves it to
    the router's own row"""
    router: Final = Router(
        model_list=[*(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER))],
        num_retries=2,
        retry_after=0,
        allowed_fails=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
        **policies,
    )
    with _pinned(), _upstream((429, "frame500", "ok", "ok")) as calls, _failure_contexts_at_reads() as seen:
        _, error = await _messages_bytes(router)
    assert "No deployments available" in str(error), error
    assert _accounts(calls) == [HOME, OTHER]
    assert [(account, context.abandoned) for account, context in seen if context is not None] == [(OTHER, True)], seen
    router.discard()


class _NestedStreamOpener(CustomLogger):
    """A filter callback that, at a pooled request's first pick, opens and consumes a non-pooled Messages stream with a
    fallback of its own, and notes the RoutingPass, if any, each pick was handed"""

    def __init__(self, router: Router) -> None:
        super().__init__()
        self.router: Final = router
        self.passes: list[tuple[str, RoutingPass | None]] = []

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list,
        messages: list | None,
        request_kwargs: dict | None = None,
        parent_otel_span: object = None,
    ) -> list:
        handed: Final = (request_kwargs or {}).get(ROUTING_PASS_KWARG)
        self.passes.append((model, handed if isinstance(handed, RoutingPass) else None))
        if model == POOL and len(self.passes) == 1:
            nested: Final = await self.router.aanthropic_messages(
                model="side", messages=MESSAGES, max_tokens=8, stream=True, fallbacks=["side2"], num_retries=0
            )
            try:
                async for _ in nested:
                    pass
            except Exception:  # noqa: BLE001  # the nested request's own outcome is not this row's subject
                pass
        return healthy_deployments


@pytest.mark.asyncio
async def test_a_nested_streams_fallback_is_its_own_requests_and_not_the_pooled_parents():
    """A request a callback makes inside a pooled request reads its own kwargs for its whole life, the consumption of
    its stream and that stream's fallback included: its picks get no pass, and nothing it sends is in the pooled
    parent's history, which the parent's next pick reads"""
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment("side", "anthropic/claude-plain", SPARE),
            _deployment("side2", "anthropic/claude-plain", SOLO),
        ],
        model_group_retry_policy={POOL: POOLED},
        retry_policy=ROUTER_WIDE,
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    opener: Final = _NestedStreamOpener(router)
    with _pinned(opener), _upstream(("start500", 429, 500, "ok")) as calls:
        _, error = await _consume(router, POOL, "chat")
    assert error is None, error
    assert _accounts(calls) == [SPARE, SOLO, HOME, OTHER]
    assert [handed for model, handed in opener.passes if model != POOL] == [None, None], opener.passes
    pooled: Final = [handed for model, handed in opener.passes if model == POOL]
    assert [[(a.deployment_id, a.status_code) for a in p.tried] for p in pooled if p] == [[], [(HOME, 500)]], pooled
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "general_settings",
    [{"async_only_mode": True}, {"pool_model_groups": [NOT_OPTED]}],
    ids=["without-the-switch", "naming-the-switch"],
)
async def test_a_user_config_router_built_from_a_settings_mapping_serves_as_the_release_does(general_settings):
    """An allowed user_config builds a router of its own and hands router_general_settings over as the plain mapping
    the request carried. Only a RouterGeneralSettings the operator configured is the switch, so the request is served
    as the release serves it, even when the mapping names pool_model_groups: its 429 is retried on the same account"""
    from litellm.proxy.route_llm_request import route_request

    deployment: Final = _deployment(NOT_OPTED, "anthropic/claude-plain", SPARE)
    main_router: Final = Router(
        model_list=[deployment], router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,))
    )
    data: Final = {
        "model": NOT_OPTED,
        "messages": MESSAGES,
        "user_config": {
            "model_list": [deployment],
            "num_retries": 1,
            "retry_after": 0,
            "retry_policy": {"RateLimitErrorRetries": 1},
            "router_general_settings": general_settings,
        },
    }
    with _pinned(), _upstream((429, "ok")) as calls:
        routed: Final = await route_request(
            data=data, llm_router=main_router, user_model=None, route_type="acompletion"
        )
        response: Final = await routed
    assert _accounts(calls) == [SPARE, SPARE]
    assert isinstance(response, litellm.ModelResponse), response
    main_router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("pooled", [False, True], ids=["release-control", "pooled"])
async def test_saved_key_retry_policy_as_a_mapping_reaches_the_router(pooled):
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.proxy.route_llm_request import route_request

    policy: Final = {"model_group_retry_policy": {POOL: {"RateLimitErrorRetries": 1, "TimeoutErrorRetries": 0}}}
    key: Final = UserAPIKeyAuth(router_settings=policy)
    saved: Final = await ProxyConfig().get_hierarchical_router_settings(key, None)
    assert saved == policy
    router: Final = Router(
        model_list=[_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)],
        retry_policy=ROUTER_WIDE,
        num_retries=2,
        retry_after=0,
        disable_cooldowns=True,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,) if pooled else ()),
    )
    data: Final = {"model": POOL, "messages": MESSAGES, "router_settings_override": saved}
    with _pinned(), _upstream((429, "ok")) as calls:
        routed: Final = await route_request(data=data, llm_router=router, user_model=None, route_type="acompletion")
        response: Final = await routed
    assert isinstance(response, litellm.ModelResponse), response
    assert _accounts(calls) == ([HOME, OTHER] if pooled else [HOME, HOME])
    router.discard()


async def _standalone_pick(router: Router) -> tuple[str, int]:
    """What a standalone pick of the pool's group gets: the deployment, or the error class, and the passes handed"""
    with _pinned() as pin:
        try:
            picked: Final = await router.async_get_available_deployment(model=POOL, request_kwargs={})
        except Exception as error:  # noqa: BLE001  # the release's own verdict is what the pick is compared with
            return type(error).__name__, len(pin.records)
    return str(picked["model_info"]["id"]), len(pin.records)


EXACT_GROUP: Final = "anthropic/claude-exact"


TEAM_PUBLIC_NAME: Final = "anthropic/claude-team"


def _membership_router() -> Router:
    team_deployment: Final = {
        "model_name": "team-t1-claude",
        "litellm_params": {"model": "anthropic/claude-team-model", "api_key": "key-team", "api_base": "https://t.test"},
        "model_info": {"id": "team-1", "team_id": "t1", "team_public_model_name": TEAM_PUBLIC_NAME},
    }
    return Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(POOL, "anthropic/claude-shared", "shared-in"),
            _deployment(EXACT_GROUP, "anthropic/claude-exact-model", SPARE),
            _deployment("anthropic/*", "anthropic/*", SOLO),
            _deployment(NOT_OPTED, "anthropic/claude-plain", "plain-1"),
            _deployment(NOT_OPTED, "anthropic/claude-shared", "shared-out"),
            team_deployment,
        ],
        model_group_alias={"opus-alias": POOL, "plain-alias": NOT_OPTED},
        routing_groups=[
            {"group_name": "anthropic/control", "models": [NOT_OPTED], "routing_strategy": "simple-shuffle"}
        ],
        fallbacks=[{"*": [POOL]}],
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL, "anthropic/*")),
    )


_TEAM_T1: Final = {"metadata": {"user_api_key_team_id": "t1"}}
_SPECIFIC: Final = {"specific_deployment": True}


@pytest.mark.parametrize(
    "name,request_kwargs,pooled",
    [
        (POOL, None, True),
        ("opus-alias", None, True),
        (HOME, None, False),
        ("anthropic/claude-other", None, True),
        ("claude-haiku-4-5", None, True),
        (EXACT_GROUP, None, False),
        (NOT_OPTED, None, False),
        ("plain-alias", None, False),
        ("plain-1", None, False),
        ("anthropic/control", None, False),
        (TEAM_PUBLIC_NAME, _TEAM_T1, False),
        (TEAM_PUBLIC_NAME, None, True),
        ("never-configured", None, True),
        ("anthropic/claude-opus-5-5", _SPECIFIC, True),
        ("anthropic/claude-plain", _SPECIFIC, False),
        ("anthropic/claude-shared", _SPECIFIC, False),
    ],
    ids=[
        "exact",
        "alias",
        "deployment-id-is-single-target",
        "wildcard",
        "wildcard-by-the-inferred-provider",
        "exact-beats-pooled-wildcard",
        "exact-outside",
        "alias-outside",
        "deployment-id-outside",
        "routing-group-beats-pooled-wildcard",
        "team-scope-beats-pooled-wildcard",
        "no-team-takes-the-wildcard",
        "default-fallback-to-a-pooled-group",
        "specific-deployment",
        "specific-deployment-outside",
        "specific-deployment-with-a-candidate-outside",
    ],
)
@pytest.mark.asyncio
async def test_membership_is_the_release_resolvers_own_answer(name, request_kwargs, pooled):
    """Membership is decided after normal resolution: a pick is the pool's, and its filter callbacks get the router's
    pass, only when every deployment the resolver resolved this request's name to sits in a pooled group. A
    deployment id is a single-target request, as the release has it, and is never pooled"""
    router: Final = _membership_router()
    asked: Final = dict(request_kwargs or {})
    with _pinned() as pin:
        await router.async_get_available_deployment(
            model=name, request_kwargs=asked, specific_deployment=asked.get("specific_deployment") is True
        )
    assert bool(pin.records) is pooled, pin.records
    router.discard()


@pytest.mark.asyncio
async def test_a_team_name_outside_the_pool_is_served_as_the_release_serves_it():
    """A caller's team deployment shadows a pooled wildcard under its public name, so the request is the release's:
    its 429 takes the release's retry on the same deployment and the request succeeds"""
    team_deployment: Final = _deployment("team-t1-claude", "anthropic/claude-team-model", SPARE)
    router: Final = Router(
        model_list=[
            {
                **team_deployment,
                "model_info": {"id": SPARE, "team_id": "t1", "team_public_model_name": TEAM_PUBLIC_NAME},
            },
            _deployment("anthropic/*", "anthropic/*", SOLO),
        ],
        model_group_retry_policy={"anthropic/*": POOLED},
        retry_policy=RetryPolicy(RateLimitErrorRetries=1),
        num_retries=1,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=("anthropic/*",)),
    )
    with _pinned(), _upstream((429, "ok")) as calls:
        _, error = await _consume(router, TEAM_PUBLIC_NAME, "chat", metadata={"user_api_key_team_id": "t1"})
    assert error is None, error
    assert _accounts(calls) == [SPARE, SPARE]
    router.discard()


@pytest.mark.asyncio
async def test_a_specific_deployment_request_for_pooled_deployments_is_pooled():
    """A specific_deployment request names a provider model, and selection picks the deployments serving it, even
    where a group of the same name exists. The entry resolves membership the same way, so when those deployments
    are pooled the request's picks are the pool's"""
    provider_model: Final = "anthropic/claude-opus-5-5"
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, provider_model, model_id) for model_id in (HOME, OTHER)),
            _deployment(provider_model, "anthropic/claude-plain", SPARE),
        ],
        model_group_retry_policy={POOL: POOLED, provider_model: POOLED},
        retry_policy=ROUTER_WIDE,
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    with _pinned() as pin, _upstream((429, "ok")) as calls:
        _, error = await _consume(router, provider_model, "chat", specific_deployment=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    assert [[attempt.deployment_id for attempt in record.tried] for record in pin.records] == [[], [HOME]], pin.records
    router.discard()


class _FailurePayload(CustomLogger):
    """What each deployment failure hook call was handed: whether the request asked for fallback errors, and whether
    the error carries the router's provider-attempt mark"""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[bool, bool]] = []

    async def async_post_call_failure_deployment_hook(
        self, request_data: Mapping[str, object], exception: Exception, call_type: object
    ) -> None:
        self.seen.append(
            (request_data.get("include_fallback_errors") is True, hasattr(exception, "_litellm_provider_attempt"))
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_request_outside_the_switch_hands_its_failure_hook_the_releases_payload(api: str):
    """Outside the switch the deployment failure hook sees what the release hands it: an error the router has not
    marked, and the request's own fields, where include_fallback_errors reaches the Messages and Responses calls but
    not Chat's, whose release path drops the router's own options before the provider call"""
    payload: Final = _FailurePayload()
    router: Final = Router(
        model_list=[_deployment(NOT_OPTED, "anthropic/claude-plain", model_id) for model_id in (HOME, OTHER)],
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(payload), _upstream((500, "ok")) as calls:
        _, error = await _consume(router, NOT_OPTED, api, include_fallback_errors=True)
    assert error is None, error
    assert len(calls) == 2, _accounts(calls)
    assert payload.seen, payload.seen
    assert not any(marked for _, marked in payload.seen), payload.seen
    assert any(asked for asked, _ in payload.seen) is (api != "chat"), payload.seen
    router.discard()


@pytest.mark.asyncio
async def test_a_tool_block_start_the_client_received_commits_a_pooled_stream():
    """A tool_use block start already names the tool, so it is output the client holds: a 500 frame before any
    argument delta is not sent again on the pooled path, and the client keeps the block and gets the provider's frame"""
    router: Final = _router()
    with _pinned(), _upstream(("toolstart500", "ok")) as calls:
        raw, error = await _messages_bytes(router)
    assert error is None, error
    assert _accounts(calls) == [HOME]
    events: Final = _whole_sse_events(raw)
    assert [event[0] for event in events] == ["message_start", "content_block_start", "error"], raw
    assert events[-1][:2] == ("error", "api_error"), raw
    router.discard()


@pytest.mark.asyncio
async def test_a_redacted_thinking_block_the_client_received_commits_a_pooled_stream():
    """A redacted_thinking block arrives whole in content_block_start, so the client already holds output when a 500
    frame follows it: the pooled stream is not sent again, though the policy grants a 5xx retry, and the client keeps
    the block and gets the provider's frame"""
    router: Final = _router()
    with _pinned(), _upstream(("redacted500", "ok")) as calls:
        raw, error = await _messages_bytes(router)
    assert error is None, error
    assert _accounts(calls) == [HOME]
    events: Final = _whole_sse_events(raw)
    assert [event[0] for event in events] == ["message_start", "content_block_start", "error"], raw
    assert events[-1][:2] == ("error", "api_error"), raw
    router.discard()


async def _decline_every_target(**_: object) -> bool:
    """An operator's fallback access or budget check that declines every target"""
    return False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings,asked,shape",
    [
        ({}, {"fallbacks": [POOL]}, "frame400"),
        ({}, {"fallbacks": [{"model": POOL}]}, "frame400"),
        ({}, {"fallbacks": [{POOL: [POOL]}]}, "frame400"),
        ({}, {"fallbacks": [{POOL: []}]}, "frame400"),
        ({"max_fallbacks": 0}, {"fallbacks": [SOLO_GROUP]}, "frame400"),
        ({}, {"context_window_fallbacks": [{POOL: [POOL]}]}, "cwframe"),
        ({}, {"context_window_fallbacks": [{POOL: []}]}, "cwframe"),
        ({"fallback_access_check": _decline_every_target}, {"fallbacks": [SOLO_GROUP]}, "frame400"),
        ({"fallback_budget_check": _decline_every_target}, {"fallbacks": [SOLO_GROUP]}, "frame400"),
    ],
    ids=[
        "bare-self",
        "dict-self",
        "chain-to-self",
        "empty-chain",
        "depth-limit",
        "typed-to-self",
        "typed-empty",
        "access-declines-every-target",
        "budget-declines-every-target",
    ],
)
async def test_a_fallback_list_dispatch_cannot_try_forwards_the_held_frame(settings, asked, shape):
    """A fallback list from which the dispatcher would try nothing (only the failed group, by any spelling, an empty
    chain, or a walk already at its depth limit), generic or typed for the frame's own class, gives the chain
    nothing, so a pooled frame no retry covers reaches the client as the provider sent it"""
    router: Final = _router(**settings)
    with _pinned(), _upstream((shape,)) as calls:
        raw, error = await _messages_bytes(router, num_retries=0, **asked)
    assert error is None, error
    assert _accounts(calls) == [HOME]
    assert _whole_sse_events(raw)[-1][:2] == ("error", "invalid_request_error"), raw
    router.discard()


@pytest.mark.asyncio
async def test_a_held_frame_whose_fallback_is_tried_and_fails_raises_the_fallbacks_failure():
    """When the walk does try a target and it fails too, the request raises as the opening path does: the held frame
    is not handed to the client in place of the fallback's own failure"""
    router: Final = _pool_with_fallback(num_retries=0)
    with _pinned(), _upstream(("frame400", 500)) as calls:
        raw, error = await _messages_bytes(router, num_retries=0)
    assert _accounts(calls) == [HOME, SOLO]
    assert error is not None, raw
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shape,inside",
    [("redacted500", b'"EmwKAhgB"'), ("toolstart500", b'"lookup"')],
    ids=["redacted-thinking-data", "tool-use-name"],
)
async def test_a_block_split_between_reads_still_commits_a_pooled_stream(shape, inside):
    """The transport can split an SSE data line between reads. A block start split inside its JSON string is the
    same output once whole, so the stream commits: one send, the block and the provider's frame forwarded"""
    body: Final = _stream(HOME, shape)
    cut_from_end: Final = len(body) - (body.index(inside) + 4)
    router: Final = _router()
    with _pinned(), _upstream(((shape, cut_from_end), "ok")) as calls:
        raw, error = await _messages_bytes(router)
    assert error is None, error
    assert _accounts(calls) == [HOME]
    events: Final = _whole_sse_events(raw)
    assert [event[0] for event in events] == ["message_start", "content_block_start", "error"], raw
    assert events[-1][:2] == ("error", "api_error"), raw
    router.discard()


class _ChatChunks:
    """A Chat stream as the router's iterator reads it: its chunks, then a failure"""

    def __init__(self, chunks: tuple[litellm.ModelResponseStream, ...], failure: BaseException | None) -> None:
        self.model: Final = POOL
        self.custom_llm_provider: Final = "anthropic"
        self.logging_obj: Final = MagicMock()
        self.chunks: Final[list[litellm.ModelResponseStream]] = []
        self._pending: Final = iter(chunks)
        self._failure: Final = failure

    def __aiter__(self) -> "_ChatChunks":
        return self

    async def __anext__(self) -> litellm.ModelResponseStream:
        chunk: Final = next(self._pending, None)
        if chunk is not None:
            self.chunks.append(chunk)
            return chunk
        raise self._failure if self._failure is not None else StopAsyncIteration()


@pytest.mark.asyncio
async def test_a_pooled_chat_stream_commits_on_output_in_a_later_choice():
    """A Chat chunk carries a choice per completion, and the client keeps output from any of them: text in the second
    choice, after a role-only first, commits the stream, so its failure reaches the client and nothing is sent again"""
    from litellm.types.utils import Delta, StreamingChoices

    router: Final = _pool_with_fallback()
    original: Final = litellm.InternalServerError(message="boom", llm_provider="anthropic", model=POOL)
    failure: Final = MidStreamFallbackError(
        message="dropped", model=POOL, llm_provider="anthropic", original_exception=original, generated_content=""
    )
    visible: Final = litellm.ModelResponseStream(
        id="c",
        model=POOL,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(index=0, delta=Delta(role="assistant")),
            StreamingChoices(index=1, delta=Delta(content="VISIBLE")),
        ],
    )
    backup: Final = _ChatChunks(
        (
            litellm.ModelResponseStream(
                id="b", model=POOL, choices=[StreamingChoices(index=0, delta=Delta(content=f"ok-{SOLO}"))]
            ),
        ),
        None,
    )
    received: Final[list[object]] = []
    raised: Final[list[BaseException]] = []
    with patch.object(
        router, "async_function_with_fallbacks_common_utils", new=AsyncMock(return_value=backup)
    ) as fallback:
        wrapped: Final = await router._acompletion_streaming_iterator(
            model_response=cast("CustomStreamWrapper", _ChatChunks((visible,), failure)),  # cast-ok: the stand-in
            messages=MESSAGES,
            initial_kwargs={"model": POOL, "stream": True, "messages": MESSAGES, "num_retries": 0, **_pooled()},
        )
        try:
            async for item in wrapped:
                received.append(item)
        except Exception as error:  # noqa: BLE001  # what the client gets is what the row asserts
            raised.append(error)
    assert raised == [original], (raised, received)
    assert received == [visible], received
    fallback.assert_not_awaited()
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "choice_fields",
    [{"finish_reason": "stop"}, {"logprobs": {"content": [{"token": "VISIBLE", "logprob": -0.1, "top_logprobs": []}]}}],
    ids=["finish-reason", "logprobs"],
)
async def test_a_pooled_chat_choice_with_output_outside_its_delta_commits_the_stream(choice_fields):
    """A yielded choice whose delta is role-only still carries output in its other fields, which the client keeps, so
    the stream commits: its failure reaches the client and nothing is sent again"""
    from litellm.types.utils import Delta, StreamingChoices

    router: Final = _pool_with_fallback()
    original: Final = litellm.InternalServerError(message="boom", llm_provider="anthropic", model=POOL)
    failure: Final = MidStreamFallbackError(
        message="dropped", model=POOL, llm_provider="anthropic", original_exception=original, generated_content=""
    )
    visible: Final = litellm.ModelResponseStream(
        id="c", model=POOL, choices=[StreamingChoices(index=0, delta=Delta(role="assistant"), **choice_fields)]
    )
    with patch.object(router, "async_function_with_fallbacks_common_utils", new=AsyncMock()) as fallback:
        wrapped: Final = await router._acompletion_streaming_iterator(
            model_response=cast("CustomStreamWrapper", _ChatChunks((visible,), failure)),  # cast-ok: the stand-in
            messages=MESSAGES,
            initial_kwargs={"model": POOL, "stream": True, "messages": MESSAGES, "num_retries": 0, **_pooled()},
        )
        received: Final[list[object]] = []
        with pytest.raises(litellm.InternalServerError):
            async for item in wrapped:
                received.append(item)
    assert received == [visible], received
    fallback.assert_not_awaited()
    router.discard()


@pytest.mark.asyncio
async def test_a_responses_continuation_carries_the_text_the_client_received():
    """The continuation carries the output text the client received, read from the events it was handed, even when
    the failure reports none"""
    router: Final = _pool_with_fallback()
    original: Final = litellm.InternalServerError(message="boom", llm_provider="anthropic", model=POOL)
    failure: Final = MidStreamFallbackError(
        message="dropped",
        model=POOL,
        llm_provider="anthropic",
        original_exception=original,
        generated_content="",
        is_pre_first_chunk=False,
    )
    fallback_answer: Final = _ResponsesEvents(
        (_responses_event("response.output_text.delta", delta=f"ok-{SOLO}"),), StopAsyncIteration()
    )
    with patch.object(
        router, "async_function_with_fallbacks_common_utils", new=AsyncMock(return_value=fallback_answer)
    ) as fallback:
        wrapped: Final = await router._aresponses_streaming_iterator(
            response=_ResponsesEvents((_responses_event("response.output_text.delta", delta="VISIBLE"),), failure),
            initial_kwargs={"model": POOL, "stream": True, "input": "hi", "num_retries": 0, **_pooled()},
        )
        received: Final = [getattr(item, "delta", None) async for item in wrapped]
    assert received == ["VISIBLE", f"ok-{SOLO}"], received
    handed: Final = fallback.await_args.kwargs["kwargs"]["input"]
    assert "VISIBLE" in json.dumps(handed, default=str), handed
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handed_events",
    [
        (("response.output_text.done", {"text": "VISIBLE"}),),
        (("response.output_text.delta", {"delta": "VIS"}), ("response.output_text.done", {"text": "VISIBLE"})),
    ],
    ids=["done-without-deltas", "done-after-deltas"],
)
async def test_a_responses_continuation_carries_text_stated_outside_a_delta_once(handed_events):
    """A done event states a part's whole text. The continuation carries that text whether or not deltas came
    first, and never counts the deltas and the final text twice"""
    router: Final = _pool_with_fallback()
    original: Final = litellm.InternalServerError(message="boom", llm_provider="anthropic", model=POOL)
    failure: Final = MidStreamFallbackError(
        message="dropped",
        model=POOL,
        llm_provider="anthropic",
        original_exception=original,
        generated_content="",
        is_pre_first_chunk=False,
    )
    fallback_answer: Final = _ResponsesEvents(
        (_responses_event("response.output_text.delta", delta=f"ok-{SOLO}"),), StopAsyncIteration()
    )
    events: Final = tuple(_responses_event(kind, **fields) for kind, fields in handed_events)
    with patch.object(
        router, "async_function_with_fallbacks_common_utils", new=AsyncMock(return_value=fallback_answer)
    ) as fallback:
        wrapped: Final = await router._aresponses_streaming_iterator(
            response=_ResponsesEvents(events, failure),
            initial_kwargs={"model": POOL, "stream": True, "input": "hi", "num_retries": 0, **_pooled()},
        )
        _ = [item async for item in wrapped]
    handed: Final = json.dumps(fallback.await_args.kwargs["kwargs"]["input"], default=str)
    assert handed.count("VISIBLE") == 1, handed
    assert "VISVISIBLE" not in handed, handed
    router.discard()


@pytest.mark.parametrize("field", [{"logprobs": 0}, {"logprobs": False}])
def test_a_pooled_chat_choice_field_serialized_as_zero_or_false_is_output(field):
    """A provider can serialize a choice field the client keeps as 0 or False, which is output all the same"""
    from litellm.types.utils import Delta, StreamingChoices

    chunk: Final = litellm.ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(role="assistant"), **field)]
    )
    role_only: Final = litellm.ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(role="assistant"))])
    assert _chat_chunk_carries_output(chunk)
    assert not _chat_chunk_carries_output(role_only)


@pytest.mark.asyncio
@pytest.mark.parametrize("reads_before_close", [1, 0], ids=["after-a-chunk", "before-the-first-read"])
async def test_a_closed_pooled_chat_stream_gives_its_deployment_slot_back(reads_before_close):
    """A pooled Chat stream holds its deployment's max_parallel_requests slot only until the client is done with it:
    after a close, whether or not the client read a chunk first, the next stream gets the slot"""
    router: Final = Router(
        model_list=[
            {
                "model_name": POOL,
                "litellm_params": {
                    "model": "anthropic/claude-opus-5-5",
                    "api_key": f"key-{HOME}",
                    "api_base": f"https://{HOME}.test",
                    "max_parallel_requests": 1,
                },
                "model_info": {"id": HOME},
            }
        ],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    with _pinned(), _upstream(("ok", "ok")) as calls:
        opened: Final = await router.acompletion(model=POOL, messages=MESSAGES, stream=True)
        first: Final = cast("CustomStreamWrapper", opened)  # cast-ok: a stream was asked for
        if reads_before_close:
            async for _ in first:
                break
        await first.aclose()
        _, error = await _consume(router, POOL, "chat", stream=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, HOME]
    router.discard()


@pytest.mark.asyncio
async def test_a_fallback_dict_input_does_not_replace_a_committed_streams_continuation():
    """After text reached the client, the fallback carries it as a continuation. A dict fallback target that names its
    own input would turn that into a restart, so the continuation keeps the text the client already has"""
    router: Final = _pool_with_fallback()
    bodies: Final[list[bytes]] = []
    with _pinned(), _upstream(("content500", "ok"), bodies) as calls:
        transcript, error = await _consume(
            router,
            POOL,
            "responses",
            stream=True,
            fallbacks=[{"model": SOLO_GROUP, "input": "replacement, no prior text"}],
        )
    assert error is None, transcript
    assert _accounts(calls) == [HOME, SOLO], transcript
    assert f"ok-{HOME}".encode() in bodies[1], bodies[1]
    assert b"replacement, no prior text" not in bodies[1], bodies[1]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [["pool"], "typo", None], ids=["list", "scalar", "null"])
async def test_a_router_general_settings_that_is_not_a_mapping_fails_the_config_load(value, tmp_path):
    """A present router_general_settings that is not a mapping is a broken config, not an absent one: the config load
    fails instead of starting without the switch"""
    import yaml

    from litellm.proxy.proxy_server import ProxyConfig

    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "model_list": [_deployment(POOL, "anthropic/claude-opus-5-5", HOME)],
                "router_settings": {"router_general_settings": value},
            }
        )
    )
    with pytest.raises(TypeError, match="router_general_settings"):
        await ProxyConfig().load_config(router=None, config_file_path=str(config_file))


@pytest.mark.asyncio
async def test_a_config_without_router_general_settings_keeps_the_async_only_default(tmp_path):
    import yaml

    from litellm.proxy.proxy_server import ProxyConfig

    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "model_list": [_deployment(POOL, "anthropic/claude-opus-5-5", HOME)],
                "router_settings": {"retry_after": 0},
            }
        )
    )
    router, _, _ = await ProxyConfig().load_config(router=None, config_file_path=str(config_file))
    assert router.router_general_settings == RouterGeneralSettings(async_only_mode=True)
    router.discard()


@pytest.mark.asyncio
async def test_a_router_general_settings_field_resolved_from_the_environment_is_still_not_read(tmp_path, monkeypatch):
    """A field other than pool_model_groups, written as an os.environ/ reference the proxy resolves, changes nothing"""
    import yaml

    from litellm.proxy.proxy_server import ProxyConfig

    monkeypatch.setenv("POOL_ROW_PASS_THROUGH", "true")
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "model_list": [_deployment(POOL, "anthropic/claude-opus-5-5", HOME)],
                "router_settings": {
                    "router_general_settings": {
                        "pass_through_all_models": "os.environ/POOL_ROW_PASS_THROUGH",
                        "pool_model_groups": [POOL],
                    }
                },
            }
        )
    )
    router, _, _ = await ProxyConfig().load_config(router=None, config_file_path=str(config_file))
    assert router.router_general_settings == RouterGeneralSettings(async_only_mode=True, pool_model_groups=(POOL,))
    router.discard()


def test_a_pooled_chat_chunk_commits_on_any_output_field():
    """A pooled Chat stream commits once a chunk it yielded carries output in any field: provider citations and
    compaction summaries arrive in provider_specific_fields, and only a bare `role` announces without output"""
    from litellm.types.utils import ChatCompletionDeltaToolCall, Delta, Function, StreamingChoices

    def chunk(delta: Delta) -> litellm.ModelResponseStream:
        return litellm.ModelResponseStream(
            id="c", model=POOL, object="chat.completion.chunk", choices=[StreamingChoices(index=0, delta=delta)]
        )

    tool_call: Final = ChatCompletionDeltaToolCall(
        id="t", function=Function(name="f", arguments="{}"), type="function", index=0
    )
    assert _chat_chunk_carries_output(chunk(Delta(role="assistant"))) is False
    assert _chat_chunk_carries_output(chunk(Delta(content="Hello"))) is True
    assert _chat_chunk_carries_output(chunk(Delta(reasoning_content="Thinking"))) is True
    assert _chat_chunk_carries_output(chunk(Delta(tool_calls=[tool_call]))) is True
    assert _chat_chunk_carries_output(chunk(Delta(provider_specific_fields={"citation": {"url": "u"}}))) is True


def test_every_cooling_candidate_is_offered_only_while_health_check_routing_drives_cooldown():
    """A pooled route's offer keeps a warm deployment that has not refused, and offers the cooling ones only when
    every warm one already refused and health-check routing drives cooldown"""
    router: Final = _router()
    deployments: Final = list(router.get_model_list(model_name=POOL) or ())
    assert _ids(router._pool_offer(deployments, [HOME], {})) == [OTHER]
    assert _ids(router._pool_offer(deployments, [OTHER], frozenset({HOME}))) == [HOME, OTHER]
    router.enable_health_check_routing = False  # test-quality-ok: the same router with health-check routing off
    assert _ids(router._pool_offer(deployments, [OTHER], frozenset({HOME}))) == [HOME]
    router.discard()


@pytest.mark.asyncio
async def test_the_weighted_failover_and_failure_accounting_helpers_read_the_request_they_are_given():
    router: Final = _router()
    deployments: Final = router.get_model_list(model_name=POOL) or ()
    assert _weighted_failover_tried_ids({"metadata": {"_failover_excluded_ids": [HOME, 1]}}) == frozenset({HOME})
    assert _weighted_failover_tried_ids({"metadata": "not a dict"}) is None
    assert await router._weighted_failover_remaining_ids(deployments, {HOME}) == frozenset({OTHER})
    assert _ids(router._anthropic_messages_group_deployments(POOL, {})) == [HOME, OTHER]
    routed: Final = {"model": POOL, "metadata": {"model_info": {"id": HOME}}}
    assert await router._anthropic_messages_weighted_failover_can_take_over(POOL, routed) is True
    assert list(_ReadBoundToRouterOwner(iter((1, 2)), "owner").__iter__()) == [1, 2]
    unrouted: Final = router._routed_stream_failure_context({"model": POOL}, "acompletion")
    assert unrouted.report is not None
    assert await unrouted.report(_server_error(HOME), None) is False
    unstamped: Final = litellm.InternalServerError(message="boom", llm_provider="anthropic", model=POOL)
    router._stamp_selected_failed_deployment_id(unstamped, None, {"model_info": {"id": OTHER}})
    assert getattr(unstamped, "failed_deployment_id", None) is None
    router._stamp_selected_failed_deployment_id(unstamped, {"model_info": {"id": HOME}}, {})
    assert unstamped.failed_deployment_id == HOME
    owned: Final = _server_error(HOME)
    owned._litellm_router_owner_token = "owner-token"  # pyright: ignore[reportAttributeAccessIssue]  # router stamp
    assert Router._failure_owner_token(owned) == "owner-token"
    router._tally_failed_call("anthropic/claude-opus-5-5", owned)
    assert router.fail_calls["anthropic/claude-opus-5-5"] == 1
    router._count_pre_call_rate_limit(_refused(HOME), HOME, object())
    assert HOME in get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
    router.discard()


def test_the_pool_switch_is_not_a_runtime_updatable_router_setting():
    """The pooled-group set is read once, when a Router is built, and reload never changes it because the release
    cannot update router_general_settings at runtime. A release change that made it updatable fails here"""
    from litellm.constants import RUNTIME_UPDATABLE_ROUTER_SETTINGS

    assert "router_general_settings" not in RUNTIME_UPDATABLE_ROUTER_SETTINGS
    assert "pool_model_groups" not in RUNTIME_UPDATABLE_ROUTER_SETTINGS
    router: Final = Router(
        model_list=[_deployment(POOL, "anthropic/claude-opus-5-5", HOME)],
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    router.update_settings(router_general_settings=RouterGeneralSettings(), pool_model_groups=())
    assert router.router_general_settings == RouterGeneralSettings(pool_model_groups=(POOL,))
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_deployment_id_a_pooled_group_also_uses_does_not_pool_another_group(api: str):
    """Membership reads each candidate's configured group, never its deployment id: a group outside the switch whose
    deployment shares an id with a pooled one is served as the release serves it, and its pick gets no pass"""
    router: Final = Router(
        model_list=[
            _deployment(POOL, "anthropic/claude-opus-5-5", HOME),
            _deployment(NOT_OPTED, "anthropic/claude-plain", HOME),
        ],
        model_group_retry_policy={POOL: POOLED},
        retry_policy=ROUTER_WIDE,
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    with _pinned() as pin, _upstream((429, "ok")) as calls:
        _, error = await _consume(router, NOT_OPTED, api)
    assert isinstance(error, litellm.RateLimitError), error
    assert _accounts(calls) == [HOME]
    assert pin.records == [], pin.records
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_fallback_into_a_pooled_group_takes_the_pools_policy(api: str):
    """Membership is decided for each resolved route: a request to a group outside the switch that falls back into
    a pooled group gets the pool there, so the refusing account is not sent again and the next pick has a pass"""
    router: Final = Router(
        model_list=[
            _deployment(NOT_OPTED, "anthropic/claude-plain", SPARE),
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
        ],
        model_group_retry_policy={POOL: POOLED},
        retry_policy=ROUTER_WIDE,
        fallbacks=[{NOT_OPTED: [POOL]}],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    with _pinned() as pin, _upstream((500, 429, "ok")) as calls:
        _, error = await _consume(router, NOT_OPTED, api)
    assert error is None, error
    assert _accounts(calls) == [SPARE, HOME, OTHER]
    assert [[attempt.deployment_id for attempt in record.tried] for record in pin.records] == [[], [HOME]]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_fallback_out_of_a_pooled_group_restores_the_releases_policy(api: str):
    """Leaving a pooled group restores the release: the fallback group outside the switch is retried by the release's
    policy, and its pick gets no pass"""
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(NOT_OPTED, "anthropic/claude-plain", SPARE),
        ],
        model_group_retry_policy={POOL: POOLED},
        retry_policy=ROUTER_WIDE,
        fallbacks=[{POOL: [NOT_OPTED]}],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    with _pinned() as pin, _upstream((401, 401, 429, "ok")) as calls:
        _, error = await _consume(router, POOL, api)
    assert isinstance(error, litellm.AuthenticationError), error
    assert _accounts(calls) == [HOME, OTHER, SPARE]
    assert pin.choices == [HOME, OTHER, SPARE], pin.choices
    assert [[attempt.deployment_id for attempt in record.tried] for record in pin.records] == [[], [HOME]], pin.records
    router.discard()


@pytest.mark.asyncio
async def test_a_route_whose_candidates_are_not_all_pooled_is_the_releases():
    """A route is pooled only when every candidate normal routing resolved is in a pooled group: a routing group
    whose members come from a pooled and an unpooled group is served as the release serves it"""
    router: Final = Router(
        model_list=[
            _deployment(POOL, "anthropic/claude-opus-5-5", HOME),
            _deployment(NOT_OPTED, "anthropic/claude-plain", SPARE),
        ],
        routing_groups=[{"group_name": "mixed", "models": [POOL, NOT_OPTED], "routing_strategy": "simple-shuffle"}],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    with _pinned() as pin, _upstream(("ok",)):
        _, error = await _consume(router, "mixed", "chat")
    assert error is None, error
    assert pin.records == [], pin.records
    router.discard()


_FORGED_HISTORY: Final = [{"ordinal": 0, "deployment_id": HOME, "model_group": POOL, "status_code": 429}]


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_callers_forged_history_and_pass_are_no_history_and_no_membership(api: str):
    """A caller can put the router's two key names in a request as plain JSON, but neither forges anything: a pooled
    route's first pick hands the pin an empty history in the router's own pass, which replaces the caller's, and still
    offers the deployment the forgery calls refused; a forged history makes a route outside the pool no pooled one"""
    forged: Final = {"_pool_attempts": _FORGED_HISTORY, "_routing_pass": {"tried": _FORGED_HISTORY}}
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(NOT_OPTED, "anthropic/claude-plain", SPARE),
        ],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    with _pinned() as pin, _upstream(("ok",)) as calls:
        _, error = await _consume(router, POOL, api, **forged)
    assert error is None, error
    assert _accounts(calls) == [HOME]
    assert [record.tried for record in pin.records] == [()], pin.records
    with _pinned() as outside, _upstream(("ok",)):
        _, outside_error = await _consume(router, NOT_OPTED, api, _pool_attempts=_FORGED_HISTORY)
    assert outside_error is None, outside_error
    assert outside.records == [], outside.records
    router.discard()


_STREAM_ITERATORS: Final = {
    "messages": "_aanthropic_messages_streaming_iterator",
    "chat": "_acompletion_streaming_iterator",
    "responses": "_aresponses_streaming_iterator",
}


def _route_in(initial_kwargs: object) -> object:
    """The route fact the kwargs a stream iterator is handed carry in their metadata bucket"""
    if not isinstance(initial_kwargs, Mapping):
        return None
    for name in ("litellm_metadata", "metadata"):
        bucket = initial_kwargs.get(name)
        if isinstance(bucket, Mapping) and POOLED_ROUTE_KEY in bucket:
            return bucket[POOLED_ROUTE_KEY]
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_pooled_streams_iterator_knows_its_route_and_a_release_streams_does_not(api: str):
    """A stream's pre-content recovery runs after the opening attempt returned, so the iterator must be told whether
    its route was pooled: a pooled pick's metadata bucket carries the router's route fact, beside the deployment it
    routed to, a pick outside the pool carries nothing new, and the fact reaches no provider call"""
    seen: Final[list[object]] = []
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(NOT_OPTED, "anthropic/claude-plain", SPARE),
        ],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    name: Final = _STREAM_ITERATORS[api]
    opened: Final = getattr(router, name)

    async def watched(*args: object, **kwargs: object) -> object:
        seen.append(_route_in(kwargs.get("initial_kwargs")))
        return await opened(*args, **kwargs)

    setattr(router, name, watched)  # test-quality-ok: reads what the router hands its own iterator
    bodies: Final[list[bytes]] = []
    served: Final[list[str]] = []
    for group in (POOL, NOT_OPTED):
        with _pinned(), _upstream(("ok",), bodies=bodies) as calls:
            _, error = await _consume(router, group, api, stream=True)
        assert error is None, error
        served.extend(_accounts(calls))
    assert seen == [served[0], None], (seen, served)
    assert not any(POOLED_ROUTE_KEY.encode() in body for body in bodies), bodies
    router.discard()


class _LoggedMetadata(CustomLogger):
    """The metadata bucket a success event's logging payload carries"""

    def __init__(self) -> None:
        super().__init__()
        self.buckets: list[Mapping[str, object]] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        params: Final = kwargs.get("litellm_params") or {}
        bucket: Final = params.get("metadata") if isinstance(params, Mapping) else None
        self.buckets.append(dict(bucket) if isinstance(bucket, Mapping) else {})


async def _logged_metadata(pooled_groups: tuple[str, ...], group: str, api: str) -> Mapping[str, object]:
    router: Final = Router(
        model_list=[
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
            _deployment(NOT_OPTED, "anthropic/claude-plain", SPARE),
        ],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=pooled_groups),
    )
    logged: Final = _LoggedMetadata()
    with (
        _pinned(logged, pin=_Pin(hold=HOME)),
        _upstream(("ok",)),
        pytest.MonkeyPatch.context() as patched,
    ):
        patched.setattr(litellm, "_async_success_callback", [*litellm._async_success_callback, logged])
        _, error = await _consume(router, group, api)
        for _ in range(50):
            if logged.buckets:
                break
            await asyncio.sleep(0.05)
    assert error is None, error
    router.discard()
    assert logged.buckets, "no success event was logged"
    return logged.buckets[-1]


# Per-run values of a logged metadata bucket: a wall-clock window, an elapsed time and a fresh call id. Everything
# else is compared
_TIMING_METADATA_KEYS: Final = frozenset({"llm_api_timing_windows"})
_TIMING_HIDDEN_PARAMS: Final = frozenset({"_response_ms", "litellm_call_id", "litellm_overhead_time_ms"})


def _stable(bucket: Mapping[str, object]) -> Mapping[str, str]:
    def value_of(key: str, value: object) -> object:
        if key == "hidden_params" and isinstance(value, Mapping):
            return {name: item for name, item in value.items() if name not in _TIMING_HIDDEN_PARAMS}
        return value

    return {
        key: json.dumps(value_of(key, value), default=str, sort_keys=True)
        for key, value in bucket.items()
        if key not in _TIMING_METADATA_KEYS
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_request_outside_the_pool_logs_the_metadata_the_release_logs(api: str):
    """Mitigation 1 of the metadata carrier: a request whose route is outside the pool logs the same metadata bucket,
    key for key and value for value, whether or not the router pools another group"""
    without_switch: Final = await _logged_metadata((), NOT_OPTED, api)
    with_switch: Final = await _logged_metadata((POOL,), NOT_OPTED, api)
    assert POOLED_ROUTE_KEY not in with_switch
    assert _stable(with_switch) == _stable(without_switch)


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_pooled_requests_logged_metadata_carries_the_route_fact_and_nothing_else_new(api: str):
    """Mitigation 2: a pooled request's logged metadata differs from the same request on a router that pools nothing
    by exactly the route fact, and it carries no history and no pass"""
    without_switch: Final = await _logged_metadata((), POOL, api)
    with_switch: Final = await _logged_metadata((POOL,), POOL, api)
    assert set(with_switch) - set(without_switch) == {POOLED_ROUTE_KEY}
    assert with_switch[POOLED_ROUTE_KEY] == with_switch["model_info"]["id"], with_switch
    assert set(without_switch) - set(with_switch) == set()
    assert {key: value for key, value in _stable(with_switch).items() if key != POOLED_ROUTE_KEY} == _stable(
        without_switch
    )


def test_the_route_fact_never_reaches_a_spend_row():
    """Mitigation 3: the spend row's metadata is built from SpendLogsMetadata's own fields, so a pooled request's
    route fact leaves the row the same shape and the same values as a request without it."""
    from litellm.proxy.spend_tracking.spend_tracking_utils import _get_spend_logs_metadata

    base: Final = {"user_api_key_alias": "k", "spend_logs_metadata": {"project": "p1"}, "model_group": POOL}
    without: Final = _get_spend_logs_metadata(metadata=dict(base))
    with_fact: Final = _get_spend_logs_metadata(metadata={**base, POOLED_ROUTE_KEY: HOME})
    assert POOLED_ROUTE_KEY not in with_fact
    assert with_fact == without


@pytest.mark.asyncio
async def test_a_router_is_built_from_one_config_read_whose_switch_it_keeps(tmp_path):
    """The config load reads the config once, and the Router it builds takes its pooled groups from that read alone,
    an immutable set"""
    import yaml

    from litellm.proxy.proxy_server import ProxyConfig

    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "model_list": [_deployment(POOL, "anthropic/claude-opus-5-5", HOME)],
                "router_settings": {"router_general_settings": {"pool_model_groups": [POOL]}},
            }
        )
    )
    proxy_config: Final = ProxyConfig()
    reads: Final[list[object]] = []
    read_file: Final = proxy_config._get_config_from_file

    async def counted(*args: object, **kwargs: object) -> object:
        reads.append(kwargs.get("config_file_path"))
        return await read_file(*args, **kwargs)

    with patch.object(proxy_config, "_get_config_from_file", new=counted):
        router, _, _ = await proxy_config.load_config(router=None, config_file_path=str(config_file))
    assert len(reads) == 1, reads
    assert router.router_general_settings.pool_model_groups == (POOL,)
    assert isinstance(router.router_general_settings.pool_model_groups, tuple)
    router.discard()


def _mixed_router() -> Router:
    """The pooled group beside one group outside the pool, on one router"""
    return Router(
        model_list=[
            _deployment(NOT_OPTED, "anthropic/claude-plain", SPARE),
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
        ],
        model_group_retry_policy={POOL: POOLED, "anthropic/claude-opus-5-5": POOLED},
        retry_policy=ROUTER_WIDE,
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )


def _planted_router_metadata() -> dict[str, object]:
    """Every name the router keeps for itself, as a caller could write them into its own metadata"""
    return {
        POOLED_ROUTE_KEY: HOME,
        POOL_ATTEMPTS_KWARG: "planted-attempts",
        ROUTING_PASS_KWARG: "planted-pass",
        PROVIDER_ATTEMPT_ATTR: True,
        POOL_HISTORY_ATTR: "planted-history",
        "_retry_skipped_deployment_ids": (SPARE,),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
async def test_a_route_fact_in_a_callers_chat_metadata_neither_pools_nor_unpools_a_stream(bucket):
    """A Chat caller's own value under the route fact's name, in either metadata bucket, turns no pooled handling on
    for a group outside the pool and takes none away from the pooled group"""
    router: Final = _mixed_router()
    with _pinned(), _upstream(("frame500", "ok")) as outside_calls:
        _, outside_error = await _consume(router, NOT_OPTED, "chat", stream=True, **{bucket: {POOLED_ROUTE_KEY: HOME}})
    assert _accounts(outside_calls) == [SPARE], (outside_calls, outside_error)
    assert isinstance(outside_error, litellm.InternalServerError), outside_error
    with _pinned(), _upstream(("frame500", "ok")) as pooled_calls:
        _, pooled_error = await _consume(router, POOL, "chat", stream=True, **{bucket: {POOLED_ROUTE_KEY: SPARE}})
    assert pooled_error is None, pooled_error
    assert _accounts(pooled_calls) == [HOME, OTHER], pooled_calls
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses", "messages"])
async def test_router_owned_names_in_a_callers_metadata_change_no_stream_outside_the_pool(api):
    """A stream to a group outside the pool, on a router that pools another group, that plants every name the router
    keeps for itself in both of its metadata buckets gets the release's handling: the same sends and the same outcome
    as the same request with nothing planted"""
    results: Final[list[tuple[list[str], str, int]]] = []
    for planted in (False, True):
        router = _mixed_router()
        extra = (
            {"metadata": _planted_router_metadata(), "litellm_metadata": _planted_router_metadata()} if planted else {}
        )
        with _pinned(), _upstream(("frame500", "ok")) as calls:
            transcript, error = await _consume(router, NOT_OPTED, api, stream=True, **extra)
        results.append((_accounts(calls), type(error).__name__, len(transcript)))
        router.discard()
    assert results[0][0] == ([SPARE, SPARE] if api == "messages" else [SPARE]), results
    assert results[0] == results[1], results


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "model", "outcome", "answer"), _PASS_THROUGH_PATHS, ids=[row[0] for row in _PASS_THROUGH_PATHS]
)
async def test_router_owned_names_in_a_callers_metadata_change_no_call_outside_the_pool(kind, model, outcome, answer):
    """Embedding, speech, image and text completion on a router that pools another group: a caller that plants every
    name the router keeps for itself in its metadata gets the provider's answer from the one deployment it asked for"""
    router: Final = Router(
        model_list=[
            _deployment(kind, model, SPARE),
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
        ],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _upstream((outcome,)) as calls:
        got: Final = await _pass_through_call(router, kind, {"metadata": _planted_router_metadata()})
    assert got == answer
    assert _accounts(calls) == [SPARE]
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_a_429_raised_while_reopening_a_pooled_stream_reaches_the_failure_path(api):
    """A retry the second account refuses with a 429 as it opens is that account's own attempt: it reaches the
    failure path and cools the account, though the request's one logging object, shared by every attempt as the
    proxy shares it, already logged the first account's failure"""
    router: Final = _router()
    logging_obj, _ = function_setup(
        "acompletion" if api == "chat" else "aresponses",
        Rules(),
        datetime.datetime.now(),  # noqa: DTZ005  # matches the logger's naive clock
        model=POOL,
        messages=MESSAGES,
        litellm_call_id="shared-request",
    )
    with _pinned(), _upstream(("frame500", 429, "ok")) as calls:
        await _consume(router, POOL, api, stream=True, litellm_logging_obj=logging_obj)
    assert _accounts(calls)[:2] == [HOME, OTHER], calls
    assert OTHER in set(get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)), calls
    router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_a_pooled_stream_after_a_hop_gets_its_own_groups_retries(api):
    """Retries a request spent in the group it fell back from are that group's: a group that spent two retries and
    falls back to the pool leaves the pool's stream its own grant for a 500 before content"""
    router: Final = Router(
        model_list=[
            _deployment(SOLO_GROUP, "anthropic/claude-fable-5-2", SOLO),
            *(_deployment(POOL, "anthropic/claude-opus-5-5", model_id) for model_id in (HOME, OTHER)),
        ],
        model_group_retry_policy={POOL: POOLED, "anthropic/claude-opus-5-5": POOLED},
        retry_policy=ROUTER_WIDE,
        fallbacks=[{SOLO_GROUP: [POOL]}],
        num_retries=2,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=OPTED_IN),
    )
    with _pinned(), _upstream((500, 500, 500, "frame500", "ok")) as calls:
        _, error = await _consume(router, SOLO_GROUP, api, stream=True)
    assert error is None, error
    assert _accounts(calls) == [SOLO, SOLO, SOLO, HOME, OTHER], calls
    router.discard()


@pytest.mark.asyncio
async def test_an_exception_a_provider_raises_again_carries_no_earlier_requests_pool_marks():
    """A provider that raises one exception object on two requests hands the second request's failure hook an error
    without the marks the first, pooled request put on it"""
    reused: Final = litellm.NotFoundError(message="gone", model=POOL, llm_provider="anthropic")
    pooled_payload: Final = _FailurePayload()
    with _pinned(pooled_payload):
        await _consume(_router(), POOL, "chat", mock_response=reused)
    assert any(marked for _, marked in pooled_payload.seen), pooled_payload.seen
    plain_payload: Final = _FailurePayload()
    with _pinned(plain_payload):
        await _consume(_plain_router(), NOT_OPTED, "chat", mock_response=reused)
    assert plain_payload.seen, plain_payload.seen
    assert not any(marked for _, marked in plain_payload.seen), plain_payload.seen


@pytest.mark.asyncio
async def test_the_pool_switch_is_read_once_when_the_router_is_built():
    """Replacing the router's settings object after construction changes no pooled route"""
    router: Final = _router()
    router.router_general_settings = RouterGeneralSettings()
    with _pinned(), _upstream(("frame500", "ok")) as calls:
        _, error = await _consume(router, POOL, "chat", stream=True)
    assert error is None, error
    assert _accounts(calls) == [HOME, OTHER]
    router.discard()


@pytest.mark.asyncio
async def test_a_stream_recovered_twice_names_the_deployment_that_served_it_on_every_chunk():
    """A retried stream that recovers again keeps the identity of the deployment its chunks came from"""
    router: Final = _router()
    with _pinned(), _upstream(("frame500", "frame500", "ok")) as calls:
        response: Final = await _open(router, POOL, "chat")
        consumed: Final = [item async for item in response]
    assert _accounts(calls) == [HOME, OTHER, HOME], calls
    assert consumed, "the recovered stream yielded nothing"
    served_by: Final = {(getattr(item, "_hidden_params", None) or {}).get("model_id") for item in consumed}
    assert served_by == {HOME}, served_by
    router.discard()


@pytest.mark.asyncio
async def test_a_pooled_group_under_usage_based_routing_moves_by_the_pools_policy():
    """The legacy usage-based selector applies the same membership: a pooled group's Chat stream that fails before
    content is retried in the group, where a stream outside the pool ends on the provider's error"""
    router: Final = _router(routing_strategy="usage-based-routing")
    with _pinned(), _upstream(("frame500", "ok")) as calls:
        _, error = await _consume(router, POOL, "chat", stream=True)
    assert error is None, error
    assert len(calls) == 2, calls
    router.discard()


async def _raised(call: Awaitable[object]) -> BaseException | None:
    try:
        await call
    except Exception as error:  # noqa: BLE001  # the row reads whatever the call raised
        return error
    return None


@pytest.mark.asyncio
async def test_a_callers_skip_list_on_a_pooled_moderation_is_no_refusal():
    """A moderation request skips the retry loop, so a skip list its caller sends naming every pooled deployment is no
    refusal of this request: the provider is called, and the router's internal signal never reaches the caller"""
    from litellm.router_utils.routing_pass import OnlyRefusedDeploymentsLeft

    router: Final = Router(
        model_list=[_deployment(POOL, "openai/omni-moderation-latest", model_id) for model_id in (HOME, OTHER)],
        num_retries=0,
        retry_after=0,
        router_general_settings=RouterGeneralSettings(pool_model_groups=(POOL,)),
    )
    with _upstream(("ok",)) as calls:
        error: Final = await _raised(
            router.amoderation(model=POOL, input="hi", _retry_skipped_deployment_ids=(HOME, OTHER))
        )
    assert not isinstance(error, OnlyRefusedDeploymentsLeft), error
    assert calls, "no provider call"
    router.discard()


class _PlantsAfterSelection(CustomLogger):
    """A filter callback that writes the router's history key back into the request after selection took it off,
    the one place a reserved key can come back once selection ran"""

    async def async_filter_deployments(
        self, model, healthy_deployments, messages, request_kwargs=None, parent_otel_span=None
    ):
        if request_kwargs is not None:
            request_kwargs[POOL_ATTEMPTS_KWARG] = "planted-after-selection"
        return healthy_deployments


@pytest.mark.asyncio
@pytest.mark.parametrize("api", APIS)
async def test_a_reserved_key_written_after_selection_never_reaches_the_provider(api):
    """The call path's own strip holds on its own: a reserved key a filter callback writes back after selection took
    the keys off still never reaches the provider call, on the Chat path and on the generic path"""
    keys: Final = _CallKeys()
    router: Final = _plain_router()
    with _pinned(_PlantsAfterSelection(), keys), _upstream(("ok",)) as calls:
        _, error = await _consume(router, NOT_OPTED, api)
    assert error is None, error
    assert _accounts(calls) == [HOME], calls
    assert keys.seen, "no provider call reached the boundary"
    assert not any(POOL_ATTEMPTS_KWARG in seen or ROUTING_PASS_KWARG in seen for seen in keys.seen), keys.seen
    router.discard()
