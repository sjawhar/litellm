import asyncio
import importlib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import litellm
from litellm.types.utils import TextCompletionResponse
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


def test_convert_dict_to_text_completion_response():
    input_dict = {
        "id": "cmpl-ALVLPJgRkqpTomotoOMi3j0cAaL4L",
        "choices": [
            {
                "finish_reason": "length",
                "index": 0,
                "logprobs": {
                    "text_offset": [0, 5],
                    "token_logprobs": [None, -12.203847],
                    "tokens": ["hello", " crisp"],
                    "top_logprobs": [None, {",": -2.1568563}],
                },
                "text": "hello crisp",
            }
        ],
        "created": 1729688739,
        "model": "davinci-002",
        "object": "text_completion",
        "system_fingerprint": None,
        "usage": {
            "completion_tokens": 1,
            "prompt_tokens": 1,
            "total_tokens": 2,
            "completion_tokens_details": None,
            "prompt_tokens_details": None,
        },
    }

    response = TextCompletionResponse(**input_dict)

    assert response.id == "cmpl-ALVLPJgRkqpTomotoOMi3j0cAaL4L"
    assert len(response.choices) == 1
    assert response.choices[0].finish_reason == "length"
    assert response.choices[0].index == 0
    assert response.choices[0].text == "hello crisp"
    assert response.created == 1729688739
    assert response.model == "davinci-002"
    assert response.object == "text_completion"
    assert response.system_fingerprint is None
    assert response.usage.completion_tokens == 1
    assert response.usage.prompt_tokens == 1
    assert response.usage.total_tokens == 2
    assert response.usage.completion_tokens_details is None
    assert response.usage.prompt_tokens_details is None

    # Test logprobs
    assert response.choices[0].logprobs.text_offset == [0, 5]
    assert response.choices[0].logprobs.token_logprobs == [None, -12.203847]
    assert response.choices[0].logprobs.tokens == ["hello", " crisp"]
    assert response.choices[0].logprobs.top_logprobs == [None, {",": -2.1568563}]


@pytest.mark.asyncio
async def test_acompletion_uses_optimized_http_client():
    """
    Test that OpenAITextCompletion.acompletion uses BaseOpenAILLM.get_async_http_client()
    instead of litellm.aclient_session directly.

    Related issue: https://github.com/BerriAI/litellm/issues/17676
    """
    from litellm.llms.openai.common_utils import BaseOpenAILLM
    from litellm.llms.openai.completion.handler import OpenAITextCompletion

    mock_http_client = MagicMock()
    mock_async_openai = AsyncMock()
    mock_async_openai.completions.with_raw_response.create = AsyncMock(
        return_value=MagicMock(
            parse=MagicMock(
                return_value=MagicMock(
                    model_dump=MagicMock(
                        return_value={
                            "id": "test-id",
                            "object": "text_completion",
                            "created": 1234567890,
                            "model": "gpt-3.5-turbo-instruct",
                            "choices": [
                                {
                                    "text": "test response",
                                    "index": 0,
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 5,
                                "completion_tokens": 10,
                                "total_tokens": 15,
                            },
                        }
                    )
                )
            )
        )
    )

    with patch.object(BaseOpenAILLM, "_get_async_http_client", return_value=mock_http_client) as mock_get_client:
        with patch(
            "litellm.llms.openai.completion.handler.AsyncOpenAI",
            return_value=mock_async_openai,
        ) as mock_openai_class:
            handler = OpenAITextCompletion()
            logging_obj = MagicMock()
            logging_obj.post_call = MagicMock()

            await handler.acompletion(
                logging_obj=logging_obj,
                api_base="https://api.openai.com/v1",
                data={"prompt": "test", "model": "gpt-3.5-turbo-instruct"},
                headers={},
                model_response=MagicMock(),
                api_key="test-key",
                model="gpt-3.5-turbo-instruct",
                timeout=30.0,
                max_retries=2,
            )

            # Verify _get_async_http_client was called
            mock_get_client.assert_called_once()

            # Verify AsyncOpenAI was initialized with the http_client from _get_async_http_client
            mock_openai_class.assert_called_once()
            call_kwargs = mock_openai_class.call_args.kwargs
            assert call_kwargs["http_client"] == mock_http_client


_TEXT_COMPLETION = {
    "id": "cmpl-1",
    "object": "text_completion",
    "created": 0,
    "model": "gpt-3.5-turbo-instruct",
    "choices": [{"text": "ok", "index": 0, "logprobs": None, "finish_reason": "stop"}],
}


async def _status_of_a_chat_to_a_text_model(client) -> int:
    import openai

    try:
        await litellm.acompletion(
            model="text-completion-openai/gpt-3.5-turbo-instruct",
            api_base="https://text.example/v1",
            api_key="k",
            messages=[{"role": "user", "content": "hi"}],
            client=client,
        )
    except openai.APIStatusError as error:
        return error.status_code
    return 200


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled, expected", [(False, [200, 1]), (True, [400, 0])], ids=["default", "single_attempt"])
async def test_a_chat_to_a_text_model_refuses_a_supplied_client_only_under_single_attempt(enabled, expected):
    import httpx
    from openai import AsyncOpenAI

    from litellm._internal_context import single_attempt

    sends = []  # mutable-ok: the mock upstream records every send

    def respond(request: httpx.Request) -> httpx.Response:
        sends.append(request)
        return httpx.Response(200, json=_TEXT_COMPLETION)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        supplied = AsyncOpenAI(api_key="k", base_url="https://text.example/v1", http_client=http_client, max_retries=0)
        with single_attempt(enabled):
            status = await _status_of_a_chat_to_a_text_model(supplied)

    assert [status, len(sends)] == expected


async def _bridge_completion(client=None) -> TextCompletionResponse:
    from litellm.llms.openai.completion.handler import OpenAITextCompletion

    return await OpenAITextCompletion().acompletion(
        logging_obj=MagicMock(),
        api_base="https://text.example/v1",
        data={"prompt": "hi", "model": "gpt-3.5-turbo-instruct"},
        headers={},
        model_response=MagicMock(),
        api_key="k",
        model="gpt-3.5-turbo-instruct",
        timeout=30.0,
        max_retries=2,
        client=client,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled, expected", [(False, [200, 1]), (True, [400, 0])], ids=["default", "single_attempt"])
async def test_the_text_bridge_refuses_a_supplied_client_only_under_single_attempt(enabled, expected):
    import httpx
    from openai import AsyncOpenAI

    from litellm._internal_context import single_attempt
    from litellm.llms.openai.common_utils import OpenAIError

    sends = []  # mutable-ok: the mock upstream records every send

    def respond(request: httpx.Request) -> httpx.Response:
        sends.append(request)
        return httpx.Response(200, json=_TEXT_COMPLETION)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        supplied = AsyncOpenAI(api_key="k", base_url="https://text.example/v1", http_client=http_client, max_retries=0)
        with single_attempt(enabled):
            try:
                status = 200 if isinstance(await _bridge_completion(supplied), TextCompletionResponse) else 0
            except OpenAIError as refused:
                status = refused.status_code

    assert [status, len(sends)] == expected


@pytest.mark.asyncio
async def test_opted_in_text_completions_share_litellms_own_client(litellm_http_upstream, single_attempt_client_cache):
    import httpx

    from litellm._internal_context import single_attempt
    from litellm.llms.openai.common_utils import SingleAttemptAsyncOpenAI

    sends = []  # mutable-ok: the mock upstream records every send

    def respond(request: httpx.Request) -> httpx.Response:
        sends.append(request)
        return httpx.Response(200, json=_TEXT_COMPLETION)

    litellm_http_upstream.route().mock(side_effect=respond)
    with single_attempt(True):
        responses = [await _bridge_completion(), await _bridge_completion()]

    private_clients = [
        client for client in single_attempt_client_cache.cache_dict.values() if isinstance(client, SingleAttemptAsyncOpenAI)
    ]
    assert [type(response) for response in responses] == [TextCompletionResponse, TextCompletionResponse]
    assert [len(sends), len(private_clients)] == [2, 1]


@pytest.fixture(autouse=True)
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="session")
def event_loop():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="function", autouse=True)
def setup_and_teardown(event_loop):
    import litellm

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
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    asyncio.set_event_loop(event_loop)
    yield
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    pending = asyncio.all_tasks(event_loop)
    for task in pending:
        task.cancel()
    if pending:
        event_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
    "cohere_key": getattr(litellm, "cohere_key", None),
}
