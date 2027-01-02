import asyncio
import itertools
import json
from typing import Final

import httpx
import openai
import pytest
import respx
from google.oauth2.credentials import Credentials

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler import GoogleBatchEmbeddings
from litellm.main import google_batch_embeddings
from litellm.types.utils import EmbeddingResponse

FILES_URI: Final = "https://generativelanguage.googleapis.com/v1beta/files/clip123"
FILE_METADATA_URL: Final = "https://generativelanguage.googleapis.com/v1beta/files/clip123"
ERROR_TEST_PROJECT: Final = "embedding-error-tests"
ERROR_TEST_CREDENTIALS: Final = "embedding-error-test-credentials"
VERTEX_EMBED_CONTENT_URL: Final = (
    f"https://us-central1-aiplatform.googleapis.com/v1/projects/{ERROR_TEST_PROJECT}/"
    "locations/us-central1/publishers/google/models/gemini-embedding-2:embedContent"
)
VERTEX_BATCH_EMBED_CONTENTS_URL: Final = VERTEX_EMBED_CONTENT_URL.replace(":embedContent", ":batchEmbedContents")


def _files_api_metadata(request: httpx.Request) -> httpx.Response:
    if str(request.url) != FILE_METADATA_URL or request.headers.get("x-goog-api-key") != "gemini-key":
        return httpx.Response(404, json={"error": {"message": "no such file"}})
    return httpx.Response(200, json={"mimeType": "video/mp4", "uri": FILES_URI})


@pytest.mark.parametrize("reference", ["files/clip123", FILES_URI])
def test_resolve_file_references_fetches_the_file_metadata_for_both_reference_forms(reference: str) -> None:
    resolved: Final = GoogleBatchEmbeddings()._resolve_file_references(
        input=[reference, "a red bus"],
        api_key="gemini-key",
        sync_handler=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_files_api_metadata))),
    )
    assert resolved == {reference: {"mime_type": "video/mp4", "uri": FILES_URI}}


@pytest.mark.asyncio
@pytest.mark.parametrize("reference", ["files/clip123", FILES_URI])
async def test_async_resolve_file_references_fetches_the_file_metadata_for_both_reference_forms(
    reference: str,
) -> None:
    resolved: Final = await GoogleBatchEmbeddings()._async_resolve_file_references(
        input=[reference, "a red bus"],
        api_key="gemini-key",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(_files_api_metadata)),
    )
    assert resolved == {reference: {"mime_type": "video/mp4", "uri": FILES_URI}}


@pytest.fixture
def error_test_vertex_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        google_batch_embeddings._credentials_project_mapping,
        (ERROR_TEST_CREDENTIALS, ERROR_TEST_PROJECT),
        (Credentials(token="test-vertex-token"), ERROR_TEST_PROJECT),
    )


def _vertex_params(model: str) -> dict[str, str]:
    if not model.startswith("vertex_ai/"):
        return {}
    return {
        "vertex_project": ERROR_TEST_PROJECT,
        "vertex_location": "us-central1",
        "vertex_credentials": ERROR_TEST_CREDENTIALS,
    }


async def _embed(model: str, sync_mode: bool, embedding_input: list[object]) -> EmbeddingResponse:
    if sync_mode:
        return litellm.embedding(model=model, input=embedding_input, api_key="gemini-test-key", **_vertex_params(model))
    return await litellm.aembedding(
        model=model, input=embedding_input, api_key="gemini-test-key", **_vertex_params(model)
    )


FAN_OUT_TEXTS: Final = ("alpha", "a longer beta", "the longest gamma of all")


def _vector_for(parts: list[dict[str, str]]) -> list[float]:
    return [float(len(parts)), float(len(json.dumps(parts)))]


def _embed_each_request(request: httpx.Request) -> httpx.Response:
    requests: Final = json.loads(request.content)["requests"]
    parts: Final = [embed_request["content"]["parts"] for embed_request in requests]
    if any({"text": "unembeddable"} in request_parts for request_parts in parts):
        return httpx.Response(400, json={"error": {"message": "this input cannot be embedded"}})
    return httpx.Response(
        200,
        json={
            "embeddings": [{"values": _vector_for(request_parts)} for request_parts in parts],
            "usageMetadata": {"promptTokenCount": len(requests), "totalTokenCount": len(requests)},
        },
    )


async def _embed_on_vertex(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool, embedding_input: list[object]
) -> tuple[EmbeddingResponse, list[list[list[dict[str, str]]]]]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    route: Final = respx_mock.post(VERTEX_BATCH_EMBED_CONTENTS_URL).mock(side_effect=_embed_each_request)
    response: Final = await _embed("vertex_ai/gemini-embedding-2", sync_mode, embedding_input)
    return response, [
        [embed_request["content"]["parts"] for embed_request in json.loads(call.request.content)["requests"]]
        for call in route.calls
    ]


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_list_input_gets_one_embedding_per_element_in_input_order(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    response, calls = await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, list(FAN_OUT_TEXTS))

    one_part_each: Final = [[{"text": text}] for text in FAN_OUT_TEXTS]
    assert calls == [one_part_each]
    assert [row["index"] for row in response.data] == [0, 1, 2]
    assert [row["embedding"] for row in response.data] == [_vector_for(parts) for parts in one_part_each]
    assert response.usage.prompt_tokens == len(FAN_OUT_TEXTS)


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_nested_list_gets_one_combined_embedding_per_inner_list(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    combined, alone = [FAN_OUT_TEXTS[0], FAN_OUT_TEXTS[1]], FAN_OUT_TEXTS[2]
    response, calls = await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, [combined, alone])

    expected_parts: Final = [[{"text": text} for text in combined], [{"text": alone}]]
    assert calls == [expected_parts]
    assert [row["embedding"] for row in response.data] == [_vector_for(parts) for parts in expected_parts]


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_list_above_250_inputs_is_sent_in_chunks_of_250_and_answered_in_order(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    texts: Final = [f"chunk text {position}" for position in range(251)]
    response, calls = await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, texts)

    assert [len(call) for call in calls] == [250, 1]
    assert list(itertools.chain.from_iterable(calls)) == [[{"text": text}] for text in texts]
    assert [row["index"] for row in response.data] == list(range(251))
    assert [row["embedding"] for row in response.data] == [_vector_for([{"text": text}]) for text in texts]
    assert response.usage.prompt_tokens == len(texts)


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_list_input_fails_as_a_whole_when_vertex_rejects_one_element(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    with pytest.raises(litellm.BadRequestError, match="this input cannot be embedded"):
        await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, ["alpha", "unembeddable", "a longer beta"])


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_empty_list_answers_400_before_any_request(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    with pytest.raises(litellm.BadRequestError, match="must not be empty"):
        await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, [])
    assert not respx_mock.calls


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_list_input_keeps_the_api_base_query_string_after_batch_embed_contents(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    route: Final = respx_mock.post(url__regex=r"^https://gateway\.example/").mock(side_effect=_embed_each_request)
    params: Final = {
        "model": "vertex_ai/gemini-embedding-2",
        "input": list(FAN_OUT_TEXTS),
        "api_base": "https://gateway.example/v1?tenant=embedding-tests",
        **_vertex_params("vertex_ai/gemini-embedding-2"),
    }

    response: Final = litellm.embedding(**params) if sync_mode else await litellm.aembedding(**params)

    assert [str(call.request.url) for call in route.calls] == [
        f"https://gateway.example/v1/projects/{ERROR_TEST_PROJECT}/locations/us-central1"
        "/publishers/google/models/gemini-embedding-2:batchEmbedContents?tenant=embedding-tests"
    ]
    assert len(response.data) == len(FAN_OUT_TEXTS)


IMAGE_DATA_URL: Final = "data:image/png;base64,aW1hZ2U="


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_image_in_a_later_chunk_is_counted_as_image_tokens_when_vertex_gives_no_token_details(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    texts: Final = [f"chunk text {position}" for position in range(250)]
    response, calls = await _embed_on_vertex(respx_mock, monkeypatch, sync_mode, [*texts, IMAGE_DATA_URL])

    assert [len(call) for call in calls] == [250, 1]
    assert (response.usage.prompt_tokens, response.usage.total_tokens) == (251, 251)
    assert response.usage.prompt_tokens_details.image_tokens == 1


class _FailureSpend(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.billed: Final[list[tuple[int, float]]] = []

    def _record(self, kwargs: dict[str, object]) -> None:
        self.billed.append((kwargs["combined_usage_object"].prompt_tokens, kwargs["response_cost"]))

    def log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record(kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record(kwargs)


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_chunks_answered_before_a_failed_chunk_are_billed_on_the_failure_log(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    spend: Final = _FailureSpend()
    monkeypatch.setattr(litellm, "callbacks", [spend])
    respx_mock.post(VERTEX_BATCH_EMBED_CONTENTS_URL).mock(side_effect=_embed_each_request)
    params: Final = {
        "model": "vertex_ai/gemini-embedding-2",
        "input": [*(f"chunk text {position}" for position in range(250)), "unembeddable"],
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.0,
        **_vertex_params("vertex_ai/gemini-embedding-2"),
    }

    with pytest.raises(litellm.BadRequestError, match="this input cannot be embedded"):
        _ = litellm.embedding(**params) if sync_mode else await litellm.aembedding(**params)

    for _ in range(50):
        if spend.billed:
            break
        await asyncio.sleep(0.05)
    assert spend.billed[0] == (250, pytest.approx(250 * 0.001))


VECTOR_BY_TEXT: Final = {"a": [1.0, 0.0, 0.0], "b": [0.0, 2.0, 0.0], "c": [0.0, 0.0, 3.0]}


def _summed_vector(parts: list[dict[str, str]]) -> list[float]:
    vectors: Final = [VECTOR_BY_TEXT[part["text"]] for part in parts]
    return [sum(column) for column in zip(*vectors)] if vectors else [0.0, 0.0, 0.0]


def _one_embedding_per_content(request: httpx.Request) -> httpx.Response:
    body: Final = json.loads(request.content)
    if str(request.url).endswith(":embedContent"):
        return httpx.Response(200, json={"embedding": {"values": _summed_vector(body["content"]["parts"])}})
    return httpx.Response(
        200, json={"embeddings": [{"values": _summed_vector(item["content"]["parts"])} for item in body["requests"]]}
    )


def _contents_in(body: dict) -> list[list[dict[str, str]]]:
    if "content" in body:
        return [body["content"]["parts"]]
    return [item["content"]["parts"] for item in body["requests"]]


def _sent_endpoints_and_contents(calls: respx.models.CallList) -> tuple[list[str], list[list[dict[str, str]]]]:
    endpoints: Final = [str(call.request.url).rsplit(":", 1)[1] for call in calls]
    contents: Final = list(
        itertools.chain.from_iterable(_contents_in(json.loads(call.request.content)) for call in calls)
    )
    return endpoints, contents


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("texts", [["a", "b", "c"], ["a"]], ids=["three-inputs", "one-input"])
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_vertex_gemini_embedding_2_list_input_gets_one_vector_per_input(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool, texts: list[str]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    respx_mock.post(VERTEX_EMBED_CONTENT_URL).mock(side_effect=_one_embedding_per_content)
    respx_mock.post(VERTEX_BATCH_EMBED_CONTENTS_URL).mock(side_effect=_one_embedding_per_content)

    response: Final = await _embed("vertex_ai/gemini-embedding-2", sync_mode, texts)

    endpoints, contents = _sent_endpoints_and_contents(respx_mock.calls)
    assert {
        "vectors": [(row["index"], row["embedding"]) for row in response.data],
        "sent_contents": contents,
    } == {
        "vectors": [(index, VECTOR_BY_TEXT[text]) for index, text in enumerate(texts)],
        "sent_contents": [[{"text": text}] for text in texts],
    }, f"endpoints={endpoints}"
    assert endpoints in (["embedContent"] * len(texts), ["batchEmbedContents"])


def _position_of(text: str) -> float:
    return float(text.rsplit(" ", 1)[1])


def _embed_each_position(request: httpx.Request) -> httpx.Response:
    requests: Final = json.loads(request.content)["requests"]
    return httpx.Response(
        200,
        json={
            "embeddings": [
                {"values": [_position_of(embed_request["content"]["parts"][0]["text"])]} for embed_request in requests
            ],
            "usageMetadata": {"promptTokenCount": len(requests), "totalTokenCount": len(requests)},
        },
    )


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize("input_count", [250, 251])
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_vertex_list_of_250_or_251_inputs_gets_each_input_its_own_vector(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool, input_count: int
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    route: Final = respx_mock.post(VERTEX_BATCH_EMBED_CONTENTS_URL).mock(side_effect=_embed_each_position)
    texts: Final = [f"chunk text {position}" for position in range(input_count)]

    response: Final = await _embed("vertex_ai/gemini-embedding-2", sync_mode, list(texts))

    assert [len(json.loads(call.request.content)["requests"]) for call in route.calls] == [250, 1][
        : 1 + (input_count > 250)
    ]
    assert [(row["index"], row["embedding"]) for row in response.data] == [
        (position, [float(position)]) for position in range(input_count)
    ]
    assert response.usage.prompt_tokens == input_count


class _FailureUsage(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: Final[list[tuple[int | None, object]]] = []

    def _record(self, kwargs: dict[str, object]) -> None:
        usage: Final = kwargs.get("combined_usage_object")
        self.events.append((getattr(usage, "prompt_tokens", None), kwargs.get("response_cost")))

    def log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record(kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record(kwargs)


def _chunk_reply(embedding_count: int, prompt_tokens: int) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "embeddings": [{"values": [float(position)]} for position in range(embedding_count)],
            "usageMetadata": {"promptTokenCount": prompt_tokens, "totalTokenCount": prompt_tokens},
        },
    )


async def _embed_251_inputs_with_replies(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool, replies: list[httpx.Response]
) -> tuple[openai.APIError, int, list[tuple[int | None, object]]]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    usage_log: Final = _FailureUsage()
    monkeypatch.setattr(litellm, "callbacks", [usage_log])
    route: Final = respx_mock.post(VERTEX_BATCH_EMBED_CONTENTS_URL).mock(side_effect=replies)
    params: Final = {
        "model": "vertex_ai/gemini-embedding-2",
        "input": [f"chunk text {position}" for position in range(251)],
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.0,
        **_vertex_params("vertex_ai/gemini-embedding-2"),
    }

    with pytest.raises(openai.APIError) as caught:
        _ = litellm.embedding(**params) if sync_mode else await litellm.aembedding(**params)

    return caught.value, route.call_count, usage_log.events


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize(
    ("first_chunk_embeddings", "second_chunk_embeddings"),
    [(249, 1), (251, 1), (249, 2)],
    ids=["first-chunk-short", "first-chunk-long", "total-matches-but-boundary-is-wrong"],
)
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_vertex_chunk_reply_with_the_wrong_embedding_count_fails_before_the_next_chunk_is_sent(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    first_chunk_embeddings: int,
    second_chunk_embeddings: int,
) -> None:
    error, posts, usage_events = await _embed_251_inputs_with_replies(
        respx_mock,
        monkeypatch,
        sync_mode,
        [_chunk_reply(first_chunk_embeddings, 250), _chunk_reply(second_chunk_embeddings, 1)],
    )

    assert posts == 1
    assert usage_events == [(None, 0.0)]
    assert type(error) is litellm.APIConnectionError
    assert f"Vertex batchEmbedContents reply has {first_chunk_embeddings} embeddings for 250 requests" in str(error)


@pytest.mark.usefixtures("error_test_vertex_credentials")
@pytest.mark.parametrize(
    ("second_reply", "expected_type", "expected_message"),
    [
        (
            _chunk_reply(0, 1),
            litellm.APIConnectionError,
            "Vertex batchEmbedContents reply has 0 embeddings for 1 requests",
        ),
        (
            _chunk_reply(2, 1),
            litellm.APIConnectionError,
            "Vertex batchEmbedContents reply has 2 embeddings for 1 requests",
        ),
        (
            httpx.Response(200, json={"usageMetadata": {"promptTokenCount": 1}}),
            litellm.APIConnectionError,
            "Vertex batchEmbedContents reply is malformed: embeddings:",
        ),
        (
            httpx.Response(200, json={"embeddings": [{"value": [1.0]}]}),
            litellm.APIConnectionError,
            "Vertex batchEmbedContents reply is malformed: embeddings.0.values:",
        ),
        (httpx.Response(200, content=b"not json"), litellm.APIConnectionError, None),
        (
            httpx.Response(500, json={"error": {"message": "backend unavailable"}}),
            litellm.InternalServerError,
            "backend unavailable",
        ),
    ],
    ids=["short", "long", "no-embeddings", "entry-missing-values", "not-json", "transport-failure"],
)
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_vertex_bad_second_chunk_reply_bills_the_answered_first_chunk_once(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
    second_reply: httpx.Response,
    expected_type: type[openai.APIError],
    expected_message: str | None,
) -> None:
    error, posts, usage_events = await _embed_251_inputs_with_replies(
        respx_mock, monkeypatch, sync_mode, [_chunk_reply(250, 250), second_reply]
    )

    assert posts == 2
    assert usage_events == [(250, pytest.approx(250 * 0.001))]
    assert type(error) is expected_type
    assert expected_message is None or expected_message in str(error)
