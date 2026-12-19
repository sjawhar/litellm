from collections.abc import Callable
from types import SimpleNamespace
from typing import Final, NoReturn

import httpx
import pytest
from google.api_core.exceptions import NotFound, ServiceUnavailable
from google.auth.credentials import AnonymousCredentials
from google.auth.exceptions import DefaultCredentialsError
from google.cloud.aiplatform import gapic

import litellm

LANGUAGE_MODELS_WITHOUT_GEMINI_IN_THEIR_ID: Final = ("medlm-large", "medlm-medium", "deep-research-pro-preview-12-2025")
VERTEX_PLACE: Final = {"vertex_project": "test-project", "vertex_location": "us-central1"}
MESSAGES: Final = [{"role": "user", "content": "hi"}]
ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID: Final = "1403456789"
MISSING_ENDPOINT: Final = f"Endpoint ID {ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID} not found"
MISSING_TEXT_MODEL: Final = "Publisher Model text-unicorn was not found"


def _no_google_credentials(*args: object, **kwargs: object) -> NoReturn:
    raise DefaultCredentialsError("no credentials in this test")


@pytest.fixture(autouse=True)
def google_credentials_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("google.auth.default", _no_google_credentials)


@pytest.fixture(params=LANGUAGE_MODELS_WITHOUT_GEMINI_IN_THEIR_ID)
def language_model(request: pytest.FixtureRequest) -> str:
    model: Final[str] = request.param
    assert model in litellm.vertex_language_models, (
        f"{model} left vertex_language_models (the price map listed it as vertex_ai-language-models on 2026-12-19), "
        "so it no longer tests the vision mode"
    )
    return model


@pytest.mark.parametrize("stream", [False, True])
def test_a_language_model_the_legacy_handler_has_no_mode_for_fails_naming_the_model_and_mode(
    language_model: str, stream: bool
) -> None:
    with pytest.raises(litellm.NotFoundError, match=rf"vertex_ai/{language_model}\b.*'vision'"):
        litellm.completion(model=f"vertex_ai/{language_model}", messages=MESSAGES, stream=stream, **VERTEX_PLACE)


@pytest.mark.parametrize("stream", [False, True])
async def test_an_async_call_of_a_language_model_the_legacy_handler_has_no_mode_for_fails(
    language_model: str, stream: bool
) -> None:
    with pytest.raises(litellm.NotFoundError, match=rf"vertex_ai/{language_model}\b.*'vision'"):
        await litellm.acompletion(model=f"vertex_ai/{language_model}", messages=MESSAGES, stream=stream, **VERTEX_PLACE)


def test_a_vision_model_whose_id_holds_a_status_code_still_fails_as_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "vertex_vision_models", {*litellm.vertex_vision_models, "legacy-vision-403"})

    with pytest.raises(litellm.NotFoundError, match=r"vertex_ai/legacy-vision-403\b.*'vision'"):
        litellm.completion(model="vertex_ai/legacy-vision-403", messages=MESSAGES, **VERTEX_PLACE)


def test_a_model_outside_the_vision_lists_reaches_credential_setup_and_not_the_refusal() -> None:
    assert "chat-bison" not in litellm.vertex_language_models

    with pytest.raises(litellm.APIConnectionError) as raised:
        litellm.completion(model="vertex_ai/chat-bison", messages=MESSAGES, **VERTEX_PLACE)

    assert "no credentials in this test" in str(raised.value)
    assert "'vision'" not in str(raised.value)


@pytest.fixture
def custom_endpoint(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[object]], None]:
    monkeypatch.setattr("google.auth.default", lambda *args, **kwargs: (AnonymousCredentials(), "test-project"))
    monkeypatch.setattr("vertexai.init", lambda **kwargs: None)

    def answers(predictions: list[object]) -> None:
        async def predict(self: object, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(predictions=predictions)

        monkeypatch.setattr(
            gapic.PredictionServiceClient, "predict", lambda self, **kwargs: SimpleNamespace(predictions=predictions)
        )
        monkeypatch.setattr(gapic.PredictionServiceAsyncClient, "predict", predict)

    return answers


@pytest.mark.parametrize("predictions", [[None], []])
@pytest.mark.parametrize("stream", [False, True])
def test_an_endpoint_that_returns_no_prediction_fails_as_a_server_error(
    custom_endpoint: Callable[[list[object]], None], predictions: list[object], stream: bool
) -> None:
    custom_endpoint(predictions)

    with pytest.raises(
        litellm.InternalServerError, match=rf"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}\b.*no pred"
    ):
        litellm.completion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, stream=stream, **VERTEX_PLACE
        )


@pytest.mark.parametrize("predictions", [[None], []])
@pytest.mark.parametrize("stream", [False, True])
async def test_an_async_call_of_an_endpoint_that_returns_no_prediction_fails_as_a_server_error(
    custom_endpoint: Callable[[list[object]], None], predictions: list[object], stream: bool
) -> None:
    custom_endpoint(predictions)

    with pytest.raises(
        litellm.InternalServerError, match=rf"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}\b.*no pred"
    ):
        await litellm.acompletion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, stream=stream, **VERTEX_PLACE
        )


@pytest.mark.parametrize(("prediction", "content"), [("control", "control"), (False, "False"), ("", "")])
def test_an_endpoint_prediction_is_the_answer_even_when_it_is_falsy(
    custom_endpoint: Callable[[list[object]], None], prediction: object, content: str
) -> None:
    custom_endpoint([prediction])

    response: Final = litellm.completion(
        model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, **VERTEX_PLACE
    )

    assert response.choices[0].message.content == content


@pytest.mark.parametrize(("prediction", "content"), [("control", "control"), (False, "False"), ("", "")])
async def test_an_async_endpoint_prediction_is_the_answer_even_when_it_is_falsy(
    custom_endpoint: Callable[[list[object]], None], prediction: object, content: str
) -> None:
    custom_endpoint([prediction])

    response: Final = await litellm.acompletion(
        model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, **VERTEX_PLACE
    )

    assert response.choices[0].message.content == content


async def test_a_mode_provider_option_does_not_replace_the_handlers_own_mode(
    custom_endpoint: Callable[[list[object]], None],
) -> None:
    custom_endpoint(["control"])

    response: Final = await litellm.acompletion(
        model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, mode="bogus", **VERTEX_PLACE
    )

    assert response.choices[0].message.content == "control"


async def test_the_router_counts_the_call_as_one_failure_of_its_deployment_and_cools_it_down() -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "medlm-large",
                "litellm_params": {"model": "vertex_ai/medlm-large", **VERTEX_PLACE},
                "model_info": {"id": "legacy-route-medlm-large"},
            }
        ],
        cooldown_time=60,
        num_retries=2,
    )

    with pytest.raises(litellm.NotFoundError):
        await router.acompletion(model="medlm-large", messages=MESSAGES)

    assert (router.fail_calls["vertex_ai/medlm-large"], router.success_calls["vertex_ai/medlm-large"]) == (1, 0)
    active: Final = router.cooldown_cache.get_active_cooldowns(
        model_ids=["legacy-route-medlm-large"], parent_otel_span=None
    )
    assert [entry[0] for entry in active] == ["legacy-route-medlm-large"]


class _StreamThatFailsOnFirstRead:
    def __init__(self, error: Exception) -> None:
        self.error: Final = error

    def __iter__(self) -> "_StreamThatFailsOnFirstRead":
        return self

    def __next__(self) -> NoReturn:
        raise self.error

    def __aiter__(self) -> "_StreamThatFailsOnFirstRead":
        return self

    async def __anext__(self) -> NoReturn:
        raise self.error


@pytest.fixture
def custom_endpoint_raises(monkeypatch: pytest.MonkeyPatch) -> Callable[[Exception], None]:
    monkeypatch.setattr("google.auth.default", lambda *args, **kwargs: (AnonymousCredentials(), "test-project"))
    monkeypatch.setattr("vertexai.init", lambda **kwargs: None)

    def raises(error: Exception) -> None:
        def predict(self: object, **kwargs: object) -> NoReturn:
            raise error

        async def apredict(self: object, **kwargs: object) -> NoReturn:
            raise error

        monkeypatch.setattr(gapic.PredictionServiceClient, "predict", predict)
        monkeypatch.setattr(gapic.PredictionServiceAsyncClient, "predict", apredict)

    return raises


@pytest.fixture
def text_model_whose_stream_fails(monkeypatch: pytest.MonkeyPatch) -> Callable[[Exception], None]:
    monkeypatch.setattr("google.auth.default", lambda *args, **kwargs: (AnonymousCredentials(), "test-project"))
    monkeypatch.setattr("vertexai.init", lambda **kwargs: None)

    def fails(error: Exception) -> None:
        model: Final = SimpleNamespace(
            predict_streaming=lambda prompt, **kwargs: _StreamThatFailsOnFirstRead(error),
            predict_streaming_async=lambda prompt, **kwargs: _StreamThatFailsOnFirstRead(error),
        )
        monkeypatch.setattr("vertexai.language_models.TextGenerationModel.from_pretrained", lambda name: model)

    return fails


@pytest.mark.parametrize("stream", [False, True])
def test_a_missing_endpoint_fails_as_not_found_with_the_vertex_message(
    custom_endpoint_raises: Callable[[Exception], None], stream: bool
) -> None:
    custom_endpoint_raises(NotFound(MISSING_ENDPOINT))

    with pytest.raises(litellm.NotFoundError, match=f"404 {MISSING_ENDPOINT}"):
        litellm.completion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, stream=stream, **VERTEX_PLACE
        )


@pytest.mark.parametrize("stream", [False, True])
async def test_an_async_call_of_a_missing_endpoint_fails_as_not_found_with_the_vertex_message(
    custom_endpoint_raises: Callable[[Exception], None], stream: bool
) -> None:
    custom_endpoint_raises(NotFound(MISSING_ENDPOINT))

    with pytest.raises(litellm.NotFoundError, match=f"404 {MISSING_ENDPOINT}"):
        await litellm.acompletion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, stream=stream, **VERTEX_PLACE
        )


def test_a_text_stream_that_fails_as_not_found_on_its_first_read_fails_as_not_found(
    text_model_whose_stream_fails: Callable[[Exception], None],
) -> None:
    assert "text-unicorn" in litellm.vertex_text_models, (
        "text-unicorn left the price map's vertex_ai-text-models rows (the only one there on 2026-12-20)"
    )
    text_model_whose_stream_fails(NotFound(MISSING_TEXT_MODEL))

    with pytest.raises(litellm.NotFoundError, match=f"404 {MISSING_TEXT_MODEL}"):
        for _ in litellm.completion(model="vertex_ai/text-unicorn", messages=MESSAGES, stream=True, **VERTEX_PLACE):
            pass


async def test_an_async_text_stream_that_fails_as_not_found_on_its_first_read_fails_as_not_found(
    text_model_whose_stream_fails: Callable[[Exception], None],
) -> None:
    text_model_whose_stream_fails(NotFound(MISSING_TEXT_MODEL))

    with pytest.raises(litellm.NotFoundError, match=f"404 {MISSING_TEXT_MODEL}"):
        async for _ in await litellm.acompletion(
            model="vertex_ai/text-unicorn", messages=MESSAGES, stream=True, **VERTEX_PLACE
        ):
            pass


def test_a_missing_endpoint_message_keeps_its_secret_redaction(
    custom_endpoint_raises: Callable[[Exception], None],
) -> None:
    api_key: Final = "AIza" + "Q" * 35
    custom_endpoint_raises(NotFound(f"{MISSING_ENDPOINT} at https://example.invalid/predict?key={api_key}"))

    with pytest.raises(litellm.NotFoundError, match=f"404 {MISSING_ENDPOINT}") as raised:
        litellm.completion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, **VERTEX_PLACE
        )

    assert api_key not in str(raised.value)


@pytest.fixture
def private_endpoint_raises(monkeypatch: pytest.MonkeyPatch) -> Callable[[Exception], None]:
    monkeypatch.setattr("google.auth.default", lambda *args, **kwargs: (AnonymousCredentials(), "test-project"))
    monkeypatch.setattr("vertexai.init", lambda **kwargs: None)

    def raises(error: Exception) -> None:
        class _PrivateEndpoint:
            def __init__(self, **kwargs: object) -> None:
                pass

            def predict(self, **kwargs: object) -> NoReturn:
                raise error

        monkeypatch.setattr("google.cloud.aiplatform.PrivateEndpoint", _PrivateEndpoint)

    return raises


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError(f"404 - Failed to make request, see response: {MISSING_ENDPOINT}"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_a_private_endpoint_whose_sdk_reports_404_in_its_error_text_fails_as_not_found(
    private_endpoint_raises: Callable[[Exception], None], error: Exception, stream: bool
) -> None:
    private_endpoint_raises(error)

    with pytest.raises(litellm.NotFoundError, match=MISSING_ENDPOINT):
        litellm.completion(
            model="vertex_ai/private",
            model_id=ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID,
            messages=MESSAGES,
            stream=stream,
            **VERTEX_PLACE,
        )


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("503 - Failed to make request, see response: the endpoint is busy"),
        ValueError("404 - Failed to make request, see response: a value error in the network format"),
        RuntimeError("Failed to make prediction request. Status code:404, response: another 404 text."),
    ],
)
def test_a_private_endpoint_error_that_is_not_the_sdks_404_keeps_its_connection_error(
    private_endpoint_raises: Callable[[Exception], None], error: Exception
) -> None:
    private_endpoint_raises(error)

    with pytest.raises(litellm.APIConnectionError, match=str(error)[:20]):
        litellm.completion(
            model="vertex_ai/private", model_id=ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID, messages=MESSAGES, **VERTEX_PLACE
        )


def test_a_not_found_whose_text_mentions_a_timeout_still_fails_as_not_found(
    text_model_whose_stream_fails: Callable[[Exception], None],
) -> None:
    text_model_whose_stream_fails(NotFound("Request timed out waiting for text-unicorn, which was not found"))

    with pytest.raises(litellm.NotFoundError, match="404 Request timed out waiting for text-unicorn"):
        for _ in litellm.completion(model="vertex_ai/text-unicorn", messages=MESSAGES, stream=True, **VERTEX_PLACE):
            pass


def test_a_first_read_not_found_keeps_the_provider_headers_and_the_request_details(
    text_model_whose_stream_fails: Callable[[Exception], None],
) -> None:
    text_model_whose_stream_fails(
        NotFound(MISSING_TEXT_MODEL, response=httpx.Response(404, headers={"x-request-id": "first-read-404"}))
    )

    with pytest.raises(litellm.NotFoundError) as raised:
        for _ in litellm.completion(model="vertex_ai/text-unicorn", messages=MESSAGES, stream=True, **VERTEX_PLACE):
            pass

    headers: Final[object] = getattr(raised.value, "litellm_response_headers", None)
    assert isinstance(headers, httpx.Headers)
    assert headers.get("x-request-id") == "first-read-404"
    assert "text-unicorn" in str(getattr(raised.value, "litellm_debug_info", None) or "")


def test_a_public_endpoint_error_in_the_private_sdk_text_keeps_its_connection_error(
    custom_endpoint_raises: Callable[[Exception], None],
) -> None:
    error: Final = RuntimeError(f"404 - Failed to make request, see response: {MISSING_ENDPOINT}")
    custom_endpoint_raises(error)

    with pytest.raises(litellm.APIConnectionError, match="404 - Failed to make request"):
        litellm.completion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, **VERTEX_PLACE
        )


@pytest.mark.parametrize(
    "error", [ServiceUnavailable("the endpoint is busy"), RuntimeError("404 Client Error: Not Found for url")]
)
def test_an_error_that_is_not_a_typed_not_found_keeps_its_connection_error(
    custom_endpoint_raises: Callable[[Exception], None], error: Exception
) -> None:
    custom_endpoint_raises(error)

    with pytest.raises(litellm.APIConnectionError, match=str(error)):
        litellm.completion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, **VERTEX_PLACE
        )


@pytest.mark.parametrize(
    ("stream", "expected"), [(False, litellm.InternalServerError), (True, litellm.APIConnectionError)]
)
async def test_an_async_call_with_another_vertex_error_keeps_its_class(
    custom_endpoint_raises: Callable[[Exception], None], stream: bool, expected: type[Exception]
) -> None:
    custom_endpoint_raises(ServiceUnavailable("the endpoint is busy"))

    with pytest.raises(expected, match="503 the endpoint is busy") as raised:
        await litellm.acompletion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, stream=stream, **VERTEX_PLACE
        )

    assert type(raised.value) is expected


@pytest.mark.parametrize(
    ("error", "expected", "cooled"),
    [
        (NotFound(MISSING_ENDPOINT), litellm.NotFoundError, True),
        (RuntimeError("the connection was reset"), litellm.APIConnectionError, False),
    ],
)
async def test_the_router_cools_down_a_deployment_whose_endpoint_is_missing_and_no_other(
    custom_endpoint_raises: Callable[[Exception], None], error: Exception, expected: type[Exception], cooled: bool
) -> None:
    custom_endpoint_raises(error)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "custom-endpoint",
                "litellm_params": {"model": f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", **VERTEX_PLACE},
                "model_info": {"id": "custom-endpoint"},
            }
        ],
        cooldown_time=3600,
        num_retries=2,
    )

    with pytest.raises(expected):
        await router.acompletion(model="custom-endpoint", messages=MESSAGES, stream=True)

    active: Final = router.cooldown_cache.get_active_cooldowns(model_ids=["custom-endpoint"], parent_otel_span=None)
    assert [entry[0] for entry in active] == (["custom-endpoint"] if cooled else [])


async def _read_text_completion(stream: bool) -> None:
    response: Final = await litellm.atext_completion(
        model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", prompt="hi", stream=stream, **VERTEX_PLACE
    )
    if stream:
        async for _ in response:
            pass


@pytest.mark.parametrize("stream", [False, True])
async def test_an_async_text_completion_of_a_missing_endpoint_fails_as_not_found_with_the_vertex_message(
    custom_endpoint_raises: Callable[[Exception], None], stream: bool
) -> None:
    custom_endpoint_raises(NotFound(MISSING_ENDPOINT))

    with pytest.raises(litellm.NotFoundError, match=f"404 {MISSING_ENDPOINT}"):
        await _read_text_completion(stream)
