import asyncio, importlib, os
import contextlib
import json
from collections.abc import Generator, Mapping
from typing import Final
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
import openai
from openai import AsyncOpenAI, OpenAI
from openai.auth import WorkloadIdentityAuth

import litellm
from litellm._internal_context import single_attempt
from litellm.llms.openai.common_utils import OpenAIError, SingleAttemptAsyncOpenAI
from litellm.llms.openai.openai import (
    AssistantEventHandler,
    AsyncAssistantEventHandler,
    AsyncCursorPage,
    MessageData,
    OpenAIChatCompletion,
    OpenAIMessage as Message,
    Run,
    SyncCursorPage,
    Thread,
)
from litellm.types.utils import ImageResponse, ModelResponse
from litellm import create_thread, get_thread
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.utils import _invalidate_model_cost_lowercase_map
from openai.types.beta.assistant import Assistant
from openai.types.beta.assistant_deleted import AssistantDeleted
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


@pytest.mark.parametrize(
    "api_base",
    [
        None,
        "https://api.openai.com/v1",
        "https://api.openai.com:443/v1",
        "https://southcentralus.privatelink.api.openai.com/v1",
        "https://eu.api.openai.com/v1",
        "https://us.api.openai.com/v1",
        "HTTPS://API.OPENAI.COM/v1/",
    ],
)
def test_get_stream_options_defaults_include_usage_on_every_openai_backed_host(api_base):
    """
    PrivateLink and regional hostnames reach the real OpenAI backend, so a stream with no caller
    stream_options must ask for the usage chunk exactly as the default base does. Regression guard
    for LIT-6875: spend for those deployments fell back to local token counting.
    """
    assert OpenAIChatCompletion().get_stream_options(stream_options=None, api_base=api_base) == {
        "stream_options": {"include_usage": True}
    }


@pytest.mark.parametrize(
    "api_base",
    [
        "https://my-gateway.example/v1",
        "https://api.openai.com.evil.example/v1",
        "https://notapi.openai.com/v1",
        "https://gateway.example/v1?upstream=api.openai.com",
        "https://openai.internal.example/api.openai.com/v1",
    ],
)
def test_get_stream_options_leaves_foreign_hosts_without_a_usage_default(api_base):
    """Only the host decides: an OpenAI-compatible backend elsewhere may not support stream_options at all."""
    assert OpenAIChatCompletion().get_stream_options(stream_options=None, api_base=api_base) == {}


@pytest.mark.parametrize(
    "api_base",
    ["https://southcentralus.privatelink.api.openai.com/v1", "https://my-gateway.example/v1"],
)
def test_get_stream_options_passes_caller_stream_options_through_on_any_host(api_base):
    caller_options = {"include_usage": False}
    assert OpenAIChatCompletion().get_stream_options(stream_options=caller_options, api_base=api_base) == {
        "stream_options": caller_options
    }


@pytest.mark.asyncio
async def test_acompletion_returns_json_reply_over_injected_transport():
    outbound: Final = asyncio.Queue()

    def respond(request: httpx.Request) -> httpx.Response:
        outbound.put_nowait(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-smoke",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-5.6",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "smoke-json-reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        client: Final = AsyncOpenAI(api_key="transport-only", http_client=http_client)
        response: Final = await asyncio.wait_for(
            litellm.acompletion(
                model="openai/gpt-5.6",
                api_key="transport-only",
                client=client,
                messages=[{"role": "user", "content": "smoke-json-request"}],
                num_retries=0,
                max_retries=0,
            ),
            timeout=10,
        )
        request: Final = await asyncio.wait_for(outbound.get(), timeout=10)
        assert request["model"] == "gpt-5.6"
        assert request["messages"] == [{"role": "user", "content": "smoke-json-request"}]
        assert not request.get("stream")
        assert outbound.empty()
        assert response.choices[0].message.content == "smoke-json-reply"
        assert response.choices[0].finish_reason == "stop"
        assert response.usage.total_tokens == 15


@pytest.mark.asyncio
async def test_acompletion_streams_text_deltas_over_injected_transport():
    outbound: Final = asyncio.Queue()

    def chunk(delta: dict, finish: str | None) -> bytes:
        body: Final = {
            "id": "chatcmpl-smoke",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-5.6",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(body)}\n\n".encode()

    def respond(request: httpx.Request) -> httpx.Response:
        outbound.put_nowait(json.loads(request.content))
        usage: Final = {
            "id": "chatcmpl-smoke",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-5.6",
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        content: Final = b"".join(
            (
                chunk({"role": "assistant", "content": "Hel"}, None),
                chunk({"content": "lo"}, "stop"),
                f"data: {json.dumps(usage)}\n\n".encode(),
                b"data: [DONE]\n\n",
            )
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        client: Final = AsyncOpenAI(api_key="transport-only", http_client=http_client)
        stream: Final = await litellm.acompletion(
            model="openai/gpt-5.6",
            api_key="transport-only",
            client=client,
            messages=[{"role": "user", "content": "smoke-stream-request"}],
            stream=True,
            num_retries=0,
            max_retries=0,
        )
        chunks: Final = []

        async def drain() -> None:
            async for part in stream:
                chunks.append(part)

        await asyncio.wait_for(drain(), timeout=10)
        request: Final = await asyncio.wait_for(outbound.get(), timeout=10)
        assert request["stream"] is True
        assert outbound.empty()
        assert (
            "".join(part.choices[0].delta.content or "" for part in chunks if part.choices and part.choices[0].delta)
            == "Hello"
        )
        last_finish: Final = next(
            part.choices[0].finish_reason for part in reversed(chunks) if part.choices and part.choices[0].finish_reason
        )
        assert last_finish == "stop"


@pytest.mark.asyncio
async def test_acompletion_streams_tool_call_arguments_over_injected_transport():
    outbound: Final = asyncio.Queue()
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]

    def chunk(delta: dict, finish: str | None) -> bytes:
        body: Final = {
            "id": "chatcmpl-smoke",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-5.6",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(body)}\n\n".encode()

    def respond(request: httpx.Request) -> httpx.Response:
        outbound.put_nowait(json.loads(request.content))
        content: Final = b"".join(
            (
                chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": ""},
                            }
                        ]
                    },
                    None,
                ),
                chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"city":'}}]}, None),
                chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}, "tool_calls"),
                b"data: [DONE]\n\n",
            )
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        client: Final = AsyncOpenAI(api_key="transport-only", http_client=http_client)
        messages: Final = [{"role": "user", "content": "weather in Paris"}]
        stream: Final = await litellm.acompletion(
            model="openai/gpt-4o",
            api_key="transport-only",
            client=client,
            messages=messages,
            tools=tools,
            stream=True,
            num_retries=0,
            max_retries=0,
        )
        chunks: Final = []

        async def drain() -> None:
            async for part in stream:
                chunks.append(part)

        await asyncio.wait_for(drain(), timeout=10)
        request: Final = await asyncio.wait_for(outbound.get(), timeout=10)
        assert request["stream"] is True
        assert request["tools"][0]["function"]["name"] == "get_weather"
        assert outbound.empty()
        rebuilt: Final = litellm.stream_chunk_builder(chunks, messages=messages)
        tool_call: Final = rebuilt.choices[0].message.tool_calls[0]
        assert tool_call.id == "call-1"
        assert tool_call.function.name == "get_weather"
        assert json.loads(tool_call.function.arguments) == {"city": "Paris"}
        assert rebuilt.choices[0].finish_reason == "tool_calls"


_EXTRA_INPUTS_422: Final = {
    "error": {
        "message": json.dumps(
            {
                "detail": [
                    {
                        "type": "extra_forbidden",
                        "loc": ["body", "frequency_penalty"],
                        "msg": "Extra inputs are not permitted",
                    }
                ]
            }
        )
    }
}
_ROLES_MUST_ALTERNATE_400: Final = {"error": {"message": "Conversation roles must alternate user/assistant"}}


def _chat_reply(stream: bool) -> httpx.Response:
    message: Final = {"role": "assistant", "content": "ok"}
    if not stream:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )
    chunk: Final = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-4o",
        "choices": [{"index": 0, "delta": message, "finish_reason": "stop"}],
    }
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
    )


def _rejecting_first_send(
    status: int, error: Mapping[str, object], sends: list[httpx.Request], stream: bool = False
) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        sends.append(request)
        if len(sends) == 1:
            return httpx.Response(status, json=error)
        return _chat_reply(stream)

    return httpx.MockTransport(respond)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
@pytest.mark.parametrize("enabled, expected_sends", [(False, 2), (True, 1)], ids=["default", "single_attempt"])
async def test_the_async_openai_422_param_drop_resend_honours_single_attempt(
    monkeypatch: pytest.MonkeyPatch, stream: bool, enabled: bool, expected_sends: int
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    sends: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    transport: Final = _rejecting_first_send(422, _EXTRA_INPUTS_422, sends, stream)
    async with httpx.AsyncClient(transport=transport) as http_client:
        with single_attempt(enabled), contextlib.suppress(litellm.BadRequestError):
            await litellm.acompletion(
                model="openai/gpt-4o",
                api_key="transport-only",
                client=AsyncOpenAI(api_key="transport-only", http_client=http_client, max_retries=0),
                messages=[{"role": "user", "content": "hi"}],
                frequency_penalty=0.5,
                stream=stream,
            )

    assert len(sends) == expected_sends


@pytest.mark.parametrize(
    "status, error",
    [(422, _EXTRA_INPUTS_422), (400, _ROLES_MUST_ALTERNATE_400)],
    ids=["extra_inputs_422", "roles_must_alternate_400"],
)
@pytest.mark.parametrize("enabled, expected_sends", [(False, 2), (True, 1)], ids=["default", "single_attempt"])
def test_the_sync_openai_reformat_resends_honour_single_attempt(
    monkeypatch: pytest.MonkeyPatch, status: int, error: Mapping[str, object], enabled: bool, expected_sends: int
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    sends: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    with httpx.Client(transport=_rejecting_first_send(status, error, sends)) as http_client:
        with single_attempt(enabled), contextlib.suppress(litellm.BadRequestError):
            litellm.completion(
                model="openai/gpt-4o",
                api_key="transport-only",
                client=OpenAI(api_key="transport-only", http_client=http_client, max_retries=0),
                messages=[{"role": "user", "content": "hi"}, {"role": "user", "content": "again"}],
                frequency_penalty=0.5,
            )

    assert len(sends) == expected_sends


_SYNTHETIC_EXCHANGE_TOKEN: Final = "synthetic"


class _SyntheticTokenExchange(WorkloadIdentityAuth):
    def _fetch_token_from_exchange(self) -> dict[str, object]:
        return {"access_token": _SYNTHETIC_EXCHANGE_TOKEN, "expires_in": 3600}


def _always_unauthorized(sends: list[httpx.Request]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        sends.append(request)
        return httpx.Response(401, json={"error": {"message": "token rejected"}})

    return httpx.MockTransport(respond)


def _workload_identity_client(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, service_account: str, transport: httpx.MockTransport
) -> OpenAI | AsyncOpenAI:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    sdk: Final = OpenAIChatCompletion()._get_openai_client(
        is_async=is_async,
        api_base="https://api.openai.com/v1",
        max_retries=0,
        litellm_params={
            "openai_identity_provider_id": "idp",
            "openai_service_account_id": service_account,
            "openai_identity_token_file": "/dev/null",
        },
    )
    assert isinstance(sdk, (OpenAI, AsyncOpenAI))
    sdk._client._transport = transport
    sdk._workload_identity_auth = _SyntheticTokenExchange(workload_identity=sdk.workload_identity)
    return sdk


_STREAMS: Final = pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
_SENDS: Final = pytest.mark.parametrize(
    "enabled, expected_sends", [(False, 2), (True, 1)], ids=["default", "single_attempt"]
)


@pytest.mark.asyncio
@_STREAMS
@_SENDS
async def test_the_async_workload_identity_401_resend_honours_single_attempt(
    monkeypatch: pytest.MonkeyPatch, stream: bool, enabled: bool, expected_sends: int
) -> None:
    sends: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    sdk: Final = _workload_identity_client(monkeypatch, True, f"async-{stream}-{enabled}", _always_unauthorized(sends))
    assert isinstance(sdk, AsyncOpenAI)

    with single_attempt(enabled), pytest.raises(openai.AuthenticationError):
        await sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}], stream=stream)

    assert len(sends) == expected_sends


@_STREAMS
@_SENDS
def test_the_sync_workload_identity_401_resend_honours_single_attempt(
    monkeypatch: pytest.MonkeyPatch, stream: bool, enabled: bool, expected_sends: int
) -> None:
    sends: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    sdk: Final = _workload_identity_client(monkeypatch, False, f"sync-{stream}-{enabled}", _always_unauthorized(sends))
    assert isinstance(sdk, OpenAI)

    with single_attempt(enabled), pytest.raises(openai.AuthenticationError):
        sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}], stream=stream)

    assert len(sends) == expected_sends


def _redirecting_then_replying(status: int, paths: list[str]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if len(paths) == 1:
            return httpx.Response(status, headers={"location": f"{request.url.scheme}://{request.url.host}/v1/moved"})
        return _chat_reply(stream=False)

    return httpx.MockTransport(respond)


_REDIRECT_STATUSES: Final = pytest.mark.parametrize("status", [307, 308])
_PATHS_SENT: Final = pytest.mark.parametrize(
    "enabled, expected_paths",
    [(False, ["/v1/chat/completions", "/v1/moved"]), (True, ["/v1/chat/completions"])],
    ids=["default", "single_attempt"],
)


@pytest.mark.asyncio
@_REDIRECT_STATUSES
@_PATHS_SENT
async def test_a_caller_async_session_follows_a_redirect_only_outside_single_attempt(
    monkeypatch: pytest.MonkeyPatch, status: int, enabled: bool, expected_paths: list[str]
) -> None:
    paths: Final[list[str]] = []  # mutable-ok: the mock upstream records every send
    session: Final = httpx.AsyncClient(transport=_redirecting_then_replying(status, paths), follow_redirects=True)
    monkeypatch.setattr(litellm, "aclient_session", session)
    sdk: Final = OpenAIChatCompletion()._get_openai_client(
        is_async=True, api_key="k", api_base=f"https://async-session-{status}-{enabled}.example/v1", max_retries=0
    )
    assert isinstance(sdk, AsyncOpenAI)
    try:
        with single_attempt(enabled), contextlib.suppress(openai.APIStatusError):
            await sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    finally:
        await session.aclose()

    assert paths == expected_paths


@_REDIRECT_STATUSES
@_PATHS_SENT
def test_a_caller_sync_session_follows_a_redirect_only_outside_single_attempt(
    monkeypatch: pytest.MonkeyPatch, status: int, enabled: bool, expected_paths: list[str]
) -> None:
    paths: Final[list[str]] = []  # mutable-ok: the mock upstream records every send
    session: Final = httpx.Client(transport=_redirecting_then_replying(status, paths), follow_redirects=True)
    monkeypatch.setattr(litellm, "client_session", session)
    sdk: Final = OpenAIChatCompletion()._get_openai_client(
        is_async=False, api_key="k", api_base=f"https://sync-session-{status}-{enabled}.example/v1", max_retries=0
    )
    assert isinstance(sdk, OpenAI)
    try:
        with single_attempt(enabled), contextlib.suppress(openai.APIStatusError):
            sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    finally:
        session.close()

    assert paths == expected_paths


_CHALLENGE_ANSWER_HEADER: Final = "x-challenge-answer"


class _AnswersChallenges(httpx.Auth):
    """A two-step auth flow, like digest auth: it answers a 401 challenge by sending the request again"""

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        response: Final = yield request
        if response.status_code == 401:
            request.headers[_CHALLENGE_ANSWER_HEADER] = "answered"
            yield request


def _always_challenging(answers: list[bool]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        answers.append(_CHALLENGE_ANSWER_HEADER in request.headers)
        return httpx.Response(401, json={"error": {"message": "challenge"}})

    return httpx.MockTransport(respond)


_CHALLENGE_ANSWERS: Final = pytest.mark.parametrize(
    "enabled, expected_answers", [(False, [False, True]), (True, [False])], ids=["default", "single_attempt"]
)


@pytest.mark.asyncio
@_CHALLENGE_ANSWERS
async def test_a_caller_async_session_answers_an_auth_challenge_only_outside_single_attempt(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, expected_answers: list[bool]
) -> None:
    answers: Final[list[bool]] = []  # mutable-ok: the mock upstream records every send
    session: Final = httpx.AsyncClient(transport=_always_challenging(answers), auth=_AnswersChallenges())
    monkeypatch.setattr(litellm, "aclient_session", session)
    sdk: Final = OpenAIChatCompletion()._get_openai_client(
        is_async=True, api_key="k", api_base=f"https://async-challenge-{enabled}.example/v1", max_retries=0
    )
    assert isinstance(sdk, AsyncOpenAI)
    try:
        with single_attempt(enabled), pytest.raises(openai.AuthenticationError):
            await sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    finally:
        await session.aclose()

    assert answers == expected_answers


@_CHALLENGE_ANSWERS
def test_a_caller_sync_session_answers_an_auth_challenge_only_outside_single_attempt(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, expected_answers: list[bool]
) -> None:
    answers: Final[list[bool]] = []  # mutable-ok: the mock upstream records every send
    session: Final = httpx.Client(transport=_always_challenging(answers), auth=_AnswersChallenges())
    monkeypatch.setattr(litellm, "client_session", session)
    sdk: Final = OpenAIChatCompletion()._get_openai_client(
        is_async=False, api_key="k", api_base=f"https://sync-challenge-{enabled}.example/v1", max_retries=0
    )
    assert isinstance(sdk, OpenAI)
    try:
        with single_attempt(enabled), pytest.raises(openai.AuthenticationError):
            sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    finally:
        session.close()

    assert answers == expected_answers


@pytest.mark.asyncio
@_REDIRECT_STATUSES
@_PATHS_SENT
async def test_a_supplied_async_sdk_client_follows_a_redirect_only_outside_single_attempt(
    status: int, enabled: bool, expected_paths: list[str]
) -> None:
    paths: Final[list[str]] = []  # mutable-ok: the mock upstream records every send
    http_client: Final = httpx.AsyncClient(transport=_redirecting_then_replying(status, paths), follow_redirects=True)
    supplied: Final = AsyncOpenAI(
        api_key="k", base_url="https://upstream.example/v1", http_client=http_client, max_retries=0
    )
    try:
        with single_attempt(enabled), contextlib.suppress(openai.APIStatusError):
            sdk = OpenAIChatCompletion()._get_openai_client(is_async=True, client=supplied, max_retries=0)
            assert isinstance(sdk, AsyncOpenAI)
            await sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    finally:
        await http_client.aclose()

    assert paths == expected_paths
    assert type(supplied) is AsyncOpenAI


@_REDIRECT_STATUSES
@_PATHS_SENT
def test_a_supplied_sync_sdk_client_follows_a_redirect_only_outside_single_attempt(
    status: int, enabled: bool, expected_paths: list[str]
) -> None:
    paths: Final[list[str]] = []  # mutable-ok: the mock upstream records every send
    with httpx.Client(transport=_redirecting_then_replying(status, paths), follow_redirects=True) as http_client:
        supplied: Final = OpenAI(
            api_key="k", base_url="https://upstream.example/v1", http_client=http_client, max_retries=0
        )
        with single_attempt(enabled), contextlib.suppress(openai.APIStatusError):
            sdk = OpenAIChatCompletion()._get_openai_client(is_async=False, client=supplied, max_retries=0)
            assert isinstance(sdk, OpenAI)
            sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])

    assert paths == expected_paths
    assert type(supplied) is OpenAI


class _EmptyAsyncSubclass(AsyncOpenAI):
    pass


class _OverridesPost(AsyncOpenAI):
    async def post(self, *args, **kwargs):
        return await super().post(*args, **kwargs)


class _OverridesPrepareRequest(AsyncOpenAI):
    async def _prepare_request(self, request):
        await super()._prepare_request(request)


class _OverridesSendWithAuthRetry(AsyncOpenAI):
    async def _send_with_auth_retry(self, request, *, stream, retried=False, **kwargs):
        return await super()._send_with_auth_retry(request, stream=stream, retried=retried, **kwargs)


class _SubclassOfSingleAttempt(SingleAttemptAsyncOpenAI):
    pass


class _EmptySyncSubclass(OpenAI):
    pass


async def _resolve_and_send(supplied: AsyncOpenAI) -> None:
    sdk: Final = OpenAIChatCompletion()._get_openai_client(is_async=True, client=supplied, max_retries=0)
    assert isinstance(sdk, AsyncOpenAI)
    await sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])


def _resolve_and_send_sync(supplied: OpenAI) -> None:
    sdk: Final = OpenAIChatCompletion()._get_openai_client(is_async=False, client=supplied, max_retries=0)
    assert isinstance(sdk, OpenAI)
    sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_class",
    [
        _EmptyAsyncSubclass,
        _OverridesPost,
        _OverridesPrepareRequest,
        _OverridesSendWithAuthRetry,
        _SubclassOfSingleAttempt,
    ],
)
async def test_a_single_attempt_request_refuses_a_supplied_sdk_subclass_before_any_send(
    client_class: type[AsyncOpenAI],
) -> None:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    http_client: Final = httpx.AsyncClient(transport=_replying_with(_chat_reply(stream=False).json(), sent))
    supplied: Final = client_class(api_key="k", base_url="https://upstream.example/v1", http_client=http_client)
    try:
        await _resolve_and_send(supplied)
        sent_by_an_ordinary_call: Final = len(sent)
        with single_attempt(True), pytest.raises(OpenAIError) as refused:
            await _resolve_and_send(supplied)
    finally:
        await http_client.aclose()

    assert refused.value.status_code == 400
    assert client_class.__name__ in refused.value.message
    assert "plain SDK client classes" in refused.value.message
    assert [sent_by_an_ordinary_call, len(sent)] == [1, 1]


def test_a_single_attempt_request_refuses_a_supplied_sync_sdk_subclass_before_any_send() -> None:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    with httpx.Client(transport=_replying_with(_chat_reply(stream=False).json(), sent)) as http_client:
        supplied: Final = _EmptySyncSubclass(
            api_key="k", base_url="https://upstream.example/v1", http_client=http_client
        )
        _resolve_and_send_sync(supplied)
        sent_by_an_ordinary_call: Final = len(sent)
        with single_attempt(True), pytest.raises(OpenAIError) as refused:
            _resolve_and_send_sync(supplied)

    assert "_EmptySyncSubclass" in refused.value.message
    assert [sent_by_an_ordinary_call, len(sent)] == [1, 1]


def _redirecting_chat_completions(paths: list[str]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(307, headers={"location": f"{request.url.scheme}://{request.url.host}/v1/moved"})
        return _chat_reply(stream=False)

    return httpx.MockTransport(respond)


@pytest.mark.asyncio
async def test_a_copy_sends_through_its_own_resources_and_the_caller_keeps_its_own() -> None:
    paths: Final[list[str]] = []  # mutable-ok: the mock upstream records every send
    http_client: Final = httpx.AsyncClient(transport=_redirecting_chat_completions(paths), follow_redirects=True)
    supplied: Final = AsyncOpenAI(
        api_key="k", base_url="https://upstream.example/v1", http_client=http_client, max_retries=0
    )
    callers_chat: Final = supplied.chat
    try:
        with single_attempt(True), contextlib.suppress(openai.APIStatusError):
            await _resolve_and_send(supplied)
        sent_by_the_copy: Final = list(paths)
        await supplied.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    finally:
        await http_client.aclose()

    assert sent_by_the_copy == ["/v1/chat/completions"]
    assert paths[1:] == ["/v1/chat/completions", "/v1/moved"]
    assert supplied.chat is callers_chat


_REQUEST_TAG_HEADER: Final = "x-request-tag"


async def _tagged_opted_in_call(supplied: AsyncOpenAI, tag: str, both_tagged: asyncio.Barrier) -> None:
    with single_attempt(True):
        sdk: Final = OpenAIChatCompletion()._get_openai_client(
            is_async=True, client=supplied, max_retries=0, organization=f"org-{tag}"
        )
        assert isinstance(sdk, AsyncOpenAI)
        sdk._custom_headers[_REQUEST_TAG_HEADER] = tag
        sdk._custom_query["tag"] = tag
        await both_tagged.wait()
        await sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_concurrent_opted_in_requests_on_one_supplied_client_each_keep_their_own_options() -> None:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    http_client: Final = httpx.AsyncClient(transport=_replying_with(_chat_reply(stream=False).json(), sent))
    supplied: Final = AsyncOpenAI(
        api_key="k",
        base_url="https://upstream.example/v1",
        http_client=http_client,
        max_retries=0,
        organization="org-caller",
        default_headers={"x-caller-header": "kept"},
        default_query={"caller-query": "kept"},
    )
    both_tagged: Final = asyncio.Barrier(2)
    try:
        await asyncio.gather(
            _tagged_opted_in_call(supplied, "first", both_tagged),
            _tagged_opted_in_call(supplied, "second", both_tagged),
        )
    finally:
        await http_client.aclose()

    assert sorted(
        (
            request.headers[_REQUEST_TAG_HEADER],
            request.url.params["tag"],
            request.headers["openai-organization"],
            request.headers["x-caller-header"],
            request.url.params["caller-query"],
        )
        for request in sent
    ) == [("first", "first", "org-first", "kept", "kept"), ("second", "second", "org-second", "kept", "kept")]
    assert [supplied._custom_headers, supplied._custom_query, supplied.organization] == [
        {"x-caller-header": "kept"},
        {"caller-query": "kept"},
        "org-caller",
    ]


def _always_overloaded(sent: list[httpx.Request]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(503, headers={"retry-after-ms": "1"}, json={"error": {"message": "overloaded"}})

    return httpx.MockTransport(respond)


@pytest.mark.asyncio
async def test_an_opted_in_call_leaves_a_supplied_client_its_retries_and_organization() -> None:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    http_client: Final = httpx.AsyncClient(transport=_always_overloaded(sent))
    supplied: Final = AsyncOpenAI(
        api_key="k",
        base_url="https://upstream.example/v1",
        http_client=http_client,
        max_retries=1,
        organization="org-caller",
    )
    try:
        with single_attempt(True):
            sdk = OpenAIChatCompletion()._get_openai_client(
                is_async=True, client=supplied, max_retries=0, organization="org-request"
            )
            with pytest.raises(openai.InternalServerError):
                await sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
        with pytest.raises(openai.InternalServerError):
            await supplied.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    finally:
        await http_client.aclose()

    assert [request.headers["openai-organization"] for request in sent] == ["org-request", "org-caller", "org-caller"]


def _replying_with(body: Mapping[str, object], sent: list[httpx.Request]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=body)

    return httpx.MockTransport(respond)


_EITHER_MODE: Final = pytest.mark.parametrize("enabled", [False, True], ids=["default", "single_attempt"])


@pytest.mark.asyncio
@_EITHER_MODE
async def test_a_supplied_client_keeps_strict_response_validation_in_either_mode(enabled: bool) -> None:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    http_client: Final = httpx.AsyncClient(transport=_replying_with({"id": 1}, sent))
    supplied: Final = AsyncOpenAI(
        api_key="k",
        base_url="https://upstream.example/v1",
        http_client=http_client,
        max_retries=0,
        _strict_response_validation=True,
    )
    try:
        with single_attempt(enabled):
            sdk = OpenAIChatCompletion()._get_openai_client(is_async=True, client=supplied, max_retries=0)
            with pytest.raises(openai.APIResponseValidationError):
                await sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    finally:
        await http_client.aclose()

    assert len(sent) == 1


_SDK_OPTIONS: Final = (
    "_strict_response_validation",
    "_custom_headers",
    "_custom_query",
    "timeout",
    "base_url",
    "websocket_base_url",
    "organization",
    "project",
    "webhook_secret",
)


@pytest.mark.asyncio
@_EITHER_MODE
async def test_a_supplied_client_keeps_its_options_in_either_mode(enabled: bool) -> None:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: the mock upstream records every send
    http_client: Final = httpx.AsyncClient(transport=_replying_with(_chat_reply(stream=False).json(), sent))
    supplied: Final = AsyncOpenAI(
        api_key="k",
        base_url="https://upstream.example/v1",
        websocket_base_url="wss://upstream.example/v1",
        http_client=http_client,
        max_retries=0,
        timeout=httpx.Timeout(7.0),
        default_headers={"x-caller-header": "kept"},
        default_query={"caller-query": "kept"},
        organization="org-caller",
        project="project-caller",
        webhook_secret="webhook-value-for-tests",
        _strict_response_validation=True,
    )
    try:
        with single_attempt(enabled):
            sdk = OpenAIChatCompletion()._get_openai_client(is_async=True, client=supplied, max_retries=0)
            await sdk.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    finally:
        await http_client.aclose()

    assert [getattr(sdk, option) for option in _SDK_OPTIONS] == [getattr(supplied, option) for option in _SDK_OPTIONS]
    assert [
        sent[0].headers["x-caller-header"],
        sent[0].url.params["caller-query"],
        sent[0].headers["openai-project"],
        sent[0].extensions["timeout"],
    ] == ["kept", "kept", "project-caller", httpx.Timeout(7.0).as_dict()]


_PROVIDER_HEADERS: Final = {"x-request-id": "req_openai", "x-ratelimit-remaining-requests": "41"}


def _image_generation_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200, json={"created": 1, "data": [{"b64_json": "abc"}]}, headers=_PROVIDER_HEADERS
        )
    )


def _speech_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=b"audio-bytes", headers={**_PROVIDER_HEADERS, "content-type": "audio/mpeg"}
        )
    )


def _assert_provider_headers_recorded(response) -> None:
    assert response._hidden_params["headers"]["x-request-id"] == "req_openai"
    assert response._hidden_params["additional_headers"]["llm_provider-x-request-id"] == "req_openai"
    assert response._hidden_params["additional_headers"]["x-ratelimit-remaining-requests"] == "41"


def _image_generation_kwargs() -> dict:
    return {
        "model": "gpt-image-2",
        "prompt": "a cat",
        "timeout": 10,
        "optional_params": {},
        "logging_obj": Mock(),
        "api_key": "transport-only",
        "model_response": ImageResponse(),
    }


def test_image_generation_records_provider_response_headers():
    with httpx.Client(transport=_image_generation_transport()) as http_client:
        response = OpenAIChatCompletion().image_generation(
            client=OpenAI(api_key="transport-only", http_client=http_client), **_image_generation_kwargs()
        )

    _assert_provider_headers_recorded(response)


@pytest.mark.asyncio
async def test_aimage_generation_records_provider_response_headers():
    async with httpx.AsyncClient(transport=_image_generation_transport()) as http_client:
        response = await OpenAIChatCompletion().image_generation(
            client=AsyncOpenAI(api_key="transport-only", http_client=http_client),
            aimg_generation=True,
            **_image_generation_kwargs(),
        )

    _assert_provider_headers_recorded(response)


def _audio_speech_kwargs() -> dict:
    return {
        "model": "gpt-4o-mini-tts",
        "input": "hello",
        "voice": "alloy",
        "optional_params": {},
        "api_key": "transport-only",
        "api_base": None,
        "organization": None,
        "project": None,
        "max_retries": 0,
        "timeout": 10,
        "logging_obj": Mock(),
    }


def test_audio_speech_records_provider_response_headers():
    with httpx.Client(transport=_speech_transport()) as http_client:
        response = OpenAIChatCompletion().audio_speech(
            client=OpenAI(api_key="transport-only", http_client=http_client), **_audio_speech_kwargs()
        )

    _assert_provider_headers_recorded(response)


@pytest.mark.asyncio
async def test_async_audio_speech_records_provider_response_headers():
    async with httpx.AsyncClient(transport=_speech_transport()) as http_client:
        response = await OpenAIChatCompletion().audio_speech(
            client=AsyncOpenAI(api_key="transport-only", http_client=http_client),
            aspeech=True,
            **_audio_speech_kwargs(),
        )

    _assert_provider_headers_recorded(response)


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm globals to their true defaults before each test and
    restores them afterward, so tests don't leak side effects.
    Works safely under pytest-xdist parallel execution.
    """
    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in ("pre_call_rules", "post_call_rules"):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "pre_call_rules",
        "post_call_rules",
    ):
        if hasattr(litellm, attr):
            setattr(litellm, attr, [])
    for attr, default_val in _SCALAR_DEFAULTS.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, default_val)
    yield
    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    _invalidate_model_cost_lowercase_map()


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "num_retries_per_request": getattr(litellm, "num_retries_per_request", None),
    "request_timeout": getattr(litellm, "request_timeout", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "default_fallbacks": getattr(litellm, "default_fallbacks", None),
    "enable_azure_ad_token_refresh": getattr(litellm, "enable_azure_ad_token_refresh", None),
    "tag_budget_config": getattr(litellm, "tag_budget_config", None),
    "model_cost": getattr(litellm, "model_cost", None),
    "token_counter": getattr(litellm, "token_counter", None),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
}


@pytest.fixture(scope="module")
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception:
            pass
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


ASSISTANT_INSTRUCTIONS = (
    "You are a personal math tutor. When asked a question, write and run Python code to answer the question."
)

ASSISTANT_ID = "asst_test"

THREAD_ID = "thread_test"

MESSAGE_ID = "msg_test"

RUN_ID = "run_test"


def _assistant(**overrides):
    data = {
        "id": ASSISTANT_ID,
        "object": "assistant",
        "created_at": 1,
        "name": "Math Tutor",
        "description": None,
        "model": "gpt-4.1",
        "instructions": ASSISTANT_INSTRUCTIONS,
        "tools": [],
        "metadata": {},
        "top_p": 1.0,
        "temperature": 1.0,
        "response_format": "auto",
    }
    data.update(overrides)
    return Assistant(**data)


def _thread(thread_id=THREAD_ID):
    return Thread(id=thread_id, object="thread", created_at=1, metadata={})


def _message(thread_id=THREAD_ID):
    return Message(
        id=MESSAGE_ID,
        object="thread.message",
        created_at=1,
        thread_id=thread_id,
        role="user",
        content=[
            {
                "type": "text",
                "text": {"value": "Hey, how's it going?", "annotations": []},
            }
        ],
        assistant_id=None,
        run_id=None,
        attachments=[],
        metadata={},
        status="completed",
    )


def _run(thread_id=THREAD_ID, assistant_id=ASSISTANT_ID):
    return Run(
        id=RUN_ID,
        object="thread.run",
        created_at=1,
        assistant_id=assistant_id,
        thread_id=thread_id,
        status="completed",
        started_at=1,
        expires_at=None,
        cancelled_at=None,
        failed_at=None,
        completed_at=1,
        last_error=None,
        model="gpt-4.1",
        instructions=ASSISTANT_INSTRUCTIONS,
        tools=[],
        metadata={},
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        required_action=None,
        incomplete_details=None,
        temperature=1.0,
        top_p=1.0,
        max_prompt_tokens=None,
        max_completion_tokens=None,
        truncation_strategy={"type": "auto", "last_messages": None},
        response_format="auto",
        tool_choice="auto",
        parallel_tool_calls=True,
    )


def _sync_page(data):
    first_id = data[0].id if data else None
    return SyncCursorPage(
        data=data,
        object="list",
        first_id=first_id,
        last_id=first_id,
        has_more=False,
    )


def _async_page(data):
    first_id = data[0].id if data else None
    return AsyncCursorPage(
        data=data,
        object="list",
        first_id=first_id,
        last_id=first_id,
        has_more=False,
    )


class _FakeAssistantEventHandler(AssistantEventHandler):
    def until_done(self):
        return None


class _FakeAsyncAssistantEventHandler(AsyncAssistantEventHandler):
    async def until_done(self):
        return None


class _FakeAssistantStream:
    def __enter__(self):
        return _FakeAssistantEventHandler()

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeAsyncAssistantStream:
    async def __aenter__(self):
        return _FakeAsyncAssistantEventHandler()

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _SyncAssistants:
    def list(self, **_kwargs):
        return _sync_page([_assistant()])

    def create(self, **kwargs):
        return _assistant(**kwargs)

    def delete(self, assistant_id):
        return AssistantDeleted(id=assistant_id, object="assistant.deleted", deleted=True)


class _AsyncAssistants:
    async def list(self, **_kwargs):
        return _async_page([_assistant()])

    async def create(self, **kwargs):
        return _assistant(**kwargs)

    async def delete(self, assistant_id):
        return AssistantDeleted(id=assistant_id, object="assistant.deleted", deleted=True)


class _SyncMessages:
    def create(self, thread_id, **_kwargs):
        return _message(thread_id)

    def list(self, thread_id):
        return _sync_page([_message(thread_id)])


class _AsyncMessages:
    async def create(self, thread_id, **_kwargs):
        return _message(thread_id)

    async def list(self, thread_id):
        return _async_page([_message(thread_id)])


class _SyncRuns:
    def create_and_poll(self, thread_id, assistant_id, **_kwargs):
        return _run(thread_id=thread_id, assistant_id=assistant_id)

    def stream(self, **_kwargs):
        return _FakeAssistantStream()


class _AsyncRuns:
    async def create_and_poll(self, thread_id, assistant_id, **_kwargs):
        return _run(thread_id=thread_id, assistant_id=assistant_id)

    def stream(self, **_kwargs):
        return _FakeAsyncAssistantStream()


class _SyncThreads:
    def __init__(self):
        self.messages = _SyncMessages()
        self.runs = _SyncRuns()

    def create(self, **_kwargs):
        return _thread()

    def retrieve(self, thread_id):
        return _thread(thread_id)


class _AsyncThreads:
    def __init__(self):
        self.messages = _AsyncMessages()
        self.runs = _AsyncRuns()

    async def create(self, **_kwargs):
        return _thread()

    async def retrieve(self, thread_id):
        return _thread(thread_id)


class _FakeBeta:
    def __init__(self, *, async_mode):
        self.assistants = _AsyncAssistants() if async_mode else _SyncAssistants()
        self.threads = _AsyncThreads() if async_mode else _SyncThreads()


class _FakeAssistantClient:
    def __init__(self, *, async_mode):
        self.beta = _FakeBeta(async_mode=async_mode)


@pytest.fixture
def assistant_client(sync_mode):
    return _FakeAssistantClient(async_mode=not sync_mode)


def _request_data(provider, assistant_client, **kwargs):
    data = {"custom_llm_provider": provider, "client": assistant_client, **kwargs}
    if provider == "azure":
        data.update(
            {
                "api_version": "2024-02-15-preview",
                "api_base": "https://example.azure.test",
                "api_key": "test-key",
            }
        )
    return data


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("provider", ["openai", "azure"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_get_assistants(provider, sync_mode, assistant_client):
    data = _request_data(provider, assistant_client)

    if sync_mode:
        assistants = litellm.get_assistants(**data)
        assert isinstance(assistants, SyncCursorPage)
    else:
        assistants = await litellm.aget_assistants(**data)
        assert isinstance(assistants, AsyncCursorPage)


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("provider", ["azure", "openai"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio()
async def test_create_delete_assistants(provider, sync_mode, assistant_client):
    data = _request_data(
        provider,
        assistant_client,
        model="gpt-4.1",
        instructions=ASSISTANT_INSTRUCTIONS,
        name="Math Tutor",
        tools=[{"type": "code_interpreter"}],
    )

    if sync_mode:
        assistant = litellm.create_assistants(**data)
        assert isinstance(assistant, Assistant)
        assert assistant.instructions == ASSISTANT_INSTRUCTIONS
        assert assistant.id is not None

        response = litellm.delete_assistant(
            **_request_data(
                provider,
                assistant_client,
                assistant_id=assistant.id,
            )
        )
        assert response.id == assistant.id
    else:
        assistant = await litellm.acreate_assistants(**data)
        assert isinstance(assistant, Assistant)
        assert assistant.instructions == ASSISTANT_INSTRUCTIONS
        assert assistant.id is not None

        response = await litellm.adelete_assistant(
            **_request_data(
                provider,
                assistant_client,
                assistant_id=assistant.id,
            )
        )
        assert response.id == assistant.id


async def _create_thread_litellm(sync_mode, provider, assistant_client) -> Thread:
    message: MessageData = {"role": "user", "content": "Hey, how's it going?"}  # type: ignore
    data = _request_data(provider, assistant_client, message=[message])

    if sync_mode:
        new_thread = create_thread(**data)
    else:
        new_thread = await litellm.acreate_thread(**data)

    assert isinstance(new_thread, Thread)
    return new_thread


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("provider", ["openai", "azure"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_create_thread_litellm(sync_mode, provider, assistant_client):
    await _create_thread_litellm(sync_mode, provider, assistant_client)


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("provider", ["openai", "azure"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_get_thread_litellm(provider, sync_mode, assistant_client):
    new_thread = await _create_thread_litellm(sync_mode, provider, assistant_client)
    data = _request_data(provider, assistant_client, thread_id=new_thread.id)

    if sync_mode:
        received_thread = get_thread(**data)
    else:
        received_thread = await litellm.aget_thread(**data)

    assert isinstance(received_thread, Thread)


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("provider", ["openai", "azure"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_add_message_litellm(sync_mode, provider, assistant_client):
    new_thread = await _create_thread_litellm(sync_mode, provider, assistant_client)
    message: MessageData = {"role": "user", "content": "Hey, how's it going?"}  # type: ignore
    data = _request_data(provider, assistant_client, thread_id=new_thread.id, **message)

    if sync_mode:
        added_message = litellm.add_message(**data)
    else:
        added_message = await litellm.a_add_message(**data)

    assert isinstance(added_message, Message)


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("provider", ["azure", "openai"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("is_streaming", [True, False])
@pytest.mark.asyncio
async def test_aarun_thread_litellm(sync_mode, provider, is_streaming, assistant_client):
    get_assistants_data = _request_data(provider, assistant_client)
    if sync_mode:
        assistants = litellm.get_assistants(**get_assistants_data)
    else:
        assistants = await litellm.aget_assistants(**get_assistants_data)

    assistant_id = assistants.data[0].id
    new_thread = await _create_thread_litellm(sync_mode, provider, assistant_client)
    message: MessageData = {"role": "user", "content": "Hey, how's it going?"}  # type: ignore
    thread_data = _request_data(provider, assistant_client, thread_id=new_thread.id)
    message_data = _request_data(provider, assistant_client, thread_id=new_thread.id, **message)

    if sync_mode:
        added_message = litellm.add_message(**message_data)
        assert isinstance(added_message, Message)

        if is_streaming:
            run = litellm.run_thread_stream(assistant_id=assistant_id, **thread_data)
            with run as run:
                assert isinstance(run, AssistantEventHandler)
                run.until_done()
        else:
            run = litellm.run_thread(assistant_id=assistant_id, stream=is_streaming, **thread_data)
            assert run.status == "completed"
            messages = litellm.get_messages(**thread_data)
            assert isinstance(messages.data[0], Message)
    else:
        added_message = await litellm.a_add_message(**message_data)
        assert isinstance(added_message, Message)

        if is_streaming:
            run = litellm.arun_thread_stream(assistant_id=assistant_id, **thread_data)
            async with run as run:
                assert isinstance(run, AsyncAssistantEventHandler)
                await run.until_done()
        else:
            run = await litellm.arun_thread(
                custom_llm_provider=provider,
                thread_id=new_thread.id,
                assistant_id=assistant_id,
                client=assistant_client,
            )
            assert run.status == "completed"
            messages = await litellm.aget_messages(**thread_data)
            assert isinstance(messages.data[0], Message)


@pytest.mark.asyncio
async def test_openai_prediction_param_mock():
    """
    Tests that prediction parameter is correctly passed to the API
    """
    litellm.set_verbose = True

    code = """
    /// <summary>
    /// Represents a user with a first name, last name, and username.
    /// </summary>
    public class User
    {
        /// <summary>
        /// Gets or sets the user's first name.
        /// </summary>
        public string FirstName { get; set; }

        /// <summary>
        /// Gets or sets the user's last name.
        /// </summary>
        public string LastName { get; set; }

        /// <summary>
        /// Gets or sets the user's username.
        /// </summary>
        public string Username { get; set; }
    }
    """
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key="fake-api-key")

    with patch.object(
        client.chat.completions.with_raw_response, "create"
    ) as mock_client:
        try:
            await litellm.acompletion(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": "Replace the Username property with an Email property. Respond only with code, and with no markdown formatting.",
                    },
                    {"role": "user", "content": code},
                ],
                prediction={"type": "content", "content": code},
                client=client,
            )
        except Exception as e:
            print(f"Error: {e}")

        mock_client.assert_called_once()
        request_body = mock_client.call_args.kwargs

        # Verify the request contains the prediction parameter
        assert "prediction" in request_body
        # verify prediction is correctly sent to the API
        assert request_body["prediction"] == {"type": "content", "content": code}


@patch("litellm.main.openai_chat_completions._get_openai_client")
def test_openai_max_retries_0(mock_get_openai_client):
    import litellm

    mock_get_openai_client.return_value.chat.completions.with_raw_response.create.return_value.headers = {}
    mock_get_openai_client.return_value.chat.completions.with_raw_response.create.return_value.parse.return_value = (
        ModelResponse(choices=[{"message": {"role": "assistant", "content": "Hello"}}])
    )
    litellm.set_verbose = True
    response = litellm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        max_retries=0,
        api_key="fake-key",
    )

    mock_get_openai_client.assert_called_once()
    assert mock_get_openai_client.call_args.kwargs["max_retries"] == 0
    assert response.choices[0].message.content == "Hello"


@patch("litellm.main.openai_chat_completions._get_openai_client")
def test_openai_image_generation_forwards_organization(mock_get_openai_client):
    """Ensure organization flows to OpenAI client for image generation."""

    class _DummyRawImages:
        def generate(self, **kwargs):  # type: ignore
            class _Resp:
                def model_dump(self_inner):  # minimal OpenAI ImagesResponse shape
                    return {
                        "created": 123,
                        "data": [{"url": "http://example.com/image.png"}],
                        "usage": {
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "total_tokens": 0,
                        },
                    }

            class _RawResp:
                headers = {}

                def parse(self_inner):
                    return _Resp()

            return _RawResp()

    class _DummyImages:
        with_raw_response = _DummyRawImages()

    class _DummyClient:
        def __init__(self):
            self.api_key = "sk-test"

            class _BaseURL:
                _uri_reference = "https://api.openai.com/v1"

            self._base_url = _BaseURL()
            self.images = _DummyImages()

    mock_get_openai_client.return_value = _DummyClient()

    org = "org_test_123"
    resp = litellm.image_generation(
        model="gpt-image-1",
        prompt="A cute baby sea otter",
        organization=org,
    )

    # Assert organization forwarded into OpenAI client factory
    assert mock_get_openai_client.call_args.kwargs.get("organization") == org

    # Basic sanity on response shape
    assert hasattr(resp, "data") and len(resp.data) == 1


def test_openai_chat_completion_streaming_handler_reasoning_content():
    from litellm.llms.openai.chat.gpt_transformation import (
        OpenAIChatCompletionStreamingHandler,
    )
    from unittest.mock import MagicMock

    streaming_handler = OpenAIChatCompletionStreamingHandler(
        streaming_response=MagicMock(),
        sync_stream=True,
    )
    response = streaming_handler.chunk_parser(
        chunk={
            "id": "e89b6501-8ac2-464c-9550-7cd3daf94350",
            "object": "chat.completion.chunk",
            "created": 1741037890,
            "model": "deepseek-reasoner",
            "system_fingerprint": "fp_5417b77867_prod0225",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": None, "reasoning_content": "."},
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
        }
    )

    assert response.choices[0].delta.reasoning_content == "."


@pytest.mark.asyncio
async def test_openai_safety_identifier_parameter():
    """Test that safety_identifier parameter is correctly passed to the OpenAI API."""
    from openai import AsyncOpenAI

    litellm.set_verbose = True
    client = AsyncOpenAI(api_key="fake-api-key")

    with patch.object(
        client.chat.completions.with_raw_response, "create"
    ) as mock_client:
        try:
            await litellm.acompletion(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                safety_identifier="user_code_123456",
                client=client,
            )
        except Exception as e:
            print(f"Error: {e}")

        mock_client.assert_called_once()
        request_body = mock_client.call_args.kwargs

        # Verify the request contains the safety_identifier parameter
        assert "safety_identifier" in request_body
        # Verify safety_identifier is correctly sent to the API
        assert request_body["safety_identifier"] == "user_code_123456"


def test_openai_safety_identifier_parameter_sync():
    """Test that safety_identifier parameter is correctly passed to the OpenAI API."""
    from openai import OpenAI

    litellm.set_verbose = True
    client = OpenAI(api_key="fake-api-key")

    with patch.object(
        client.chat.completions.with_raw_response, "create"
    ) as mock_client:
        try:
            litellm.completion(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                safety_identifier="user_code_123456",
                client=client,
            )
        except Exception as e:
            print(f"Error: {e}")

        mock_client.assert_called_once()
        request_body = mock_client.call_args.kwargs

        # Verify the request contains the safety_identifier parameter
        assert "safety_identifier" in request_body
        # Verify safety_identifier is correctly sent to the API
        assert request_body["safety_identifier"] == "user_code_123456"


@pytest.mark.asyncio
async def test_openai_service_tier_parameter():
    """Test that service_tier parameter is correctly passed to the OpenAI API."""
    from openai import AsyncOpenAI

    litellm.set_verbose = True
    client = AsyncOpenAI(api_key="fake-api-key")

    with patch.object(
        client.chat.completions.with_raw_response, "create"
    ) as mock_client:
        try:
            await litellm.acompletion(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                service_tier="priority",
                client=client,
            )
        except Exception as e:
            print(f"Error: {e}")

        mock_client.assert_called_once()
        request_body = mock_client.call_args.kwargs

        # Verify the request contains the service_tier parameter
        assert "service_tier" in request_body, "service_tier should be in request body"
        # Verify service_tier is correctly sent to the API
        assert (
            request_body["service_tier"] == "priority"
        ), "service_tier should be 'priority'"


def test_openai_service_tier_parameter_sync():
    """Test that service_tier parameter is correctly passed to the OpenAI API."""
    from openai import OpenAI

    litellm.set_verbose = True
    client = OpenAI(api_key="fake-api-key")

    with patch.object(
        client.chat.completions.with_raw_response, "create"
    ) as mock_client:
        try:
            litellm.completion(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                service_tier="priority",
                client=client,
            )
        except Exception as e:
            print(f"Error: {e}")

        mock_client.assert_called_once()
        request_body = mock_client.call_args.kwargs

        # Verify the request contains the service_tier parameter
        assert "service_tier" in request_body, "service_tier should be in request body"
        # Verify service_tier is correctly sent to the API
        assert (
            request_body["service_tier"] == "priority"
        ), "service_tier should be 'priority'"


def test_responses_gpt54_with_xhigh_reasoning():
    """
    Ensure chat->responses bridge sends the correct request payload for
    openai/responses/gpt-5.4 with reasoning_effort="xhigh".
    """
    with patch("litellm.responses") as mock_responses:
        mock_responses.side_effect = RuntimeError("stop_after_request_build")

        with pytest.raises(litellm.APIConnectionError):
            litellm.completion(
                model="openai/responses/gpt-5.4",
                messages=[{"role": "user", "content": "What is 2+2?"}],
                reasoning_effort="xhigh",
                max_tokens=100,
            )

        mock_responses.assert_called_once()
        request_body = mock_responses.call_args.kwargs

        assert request_body["model"] == "openai/gpt-5.4"

        assert request_body["reasoning"] == {"effort": "xhigh"}
