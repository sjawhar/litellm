from collections.abc import Mapping
from typing import Final

import pytest
import respx
from httpx import Response

import litellm
from litellm import atext_completion, text_completion
from tests.unit.llms.conftest import UsageSourceCapture

COMPLETIONS_URL: Final = (
    "https://example-resource.openai.azure.com/openai/deployments/gpt-35-turbo-instruct/completions"
)
AZURE_TEXT_CALL: Final = {
    "model": "azure_text/gpt-35-turbo-instruct",
    "prompt": "hello",
    "api_base": "https://example-resource.openai.azure.com",
    "api_version": "2024-02-01",
    "api_key": "azure-test-key",
}


@pytest.fixture
def rejected_completions_endpoint():
    return respx.post(url__startswith=COMPLETIONS_URL).mock(
        return_value=Response(
            400,
            json={"error": {"message": "bad prompt", "code": "invalid_prompt"}},
            headers={"x-request-id": "req-1"},
        )
    )


@respx.mock
def test_completion_surfaces_the_status_and_headers_of_a_rejected_request(rejected_completions_endpoint):
    with pytest.raises(litellm.BadRequestError) as rejected:
        text_completion(**AZURE_TEXT_CALL)

    assert rejected.value.status_code == 400
    assert rejected.value.litellm_response_headers["x-request-id"] == "req-1"


@respx.mock
@pytest.mark.parametrize("stream", [False, True])
async def test_acompletion_surfaces_the_status_and_headers_of_a_rejected_request(
    rejected_completions_endpoint, monkeypatch, stream: bool
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with pytest.raises(litellm.BadRequestError) as rejected:
        await atext_completion(**AZURE_TEXT_CALL, stream=stream)

    assert rejected.value.status_code == 400
    assert rejected.value.litellm_response_headers["x-request-id"] == "req-1"


@respx.mock
@pytest.mark.parametrize("sync_mode", [True, False], ids=["text_completion", "atext_completion"])
async def test_text_completion_row_says_none_when_azure_sent_no_usage(
    sync_mode: bool, monkeypatch: pytest.MonkeyPatch, usage_source_capture: UsageSourceCapture
) -> None:
    """An Azure text completion without usage writes the 0/0 row of explicit zeros, saying the provider sent none"""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    async def logged_row(call_id: str, usage: Mapping[str, int] | None) -> tuple[object, object, object] | None:
        body: Final = {
            "id": "cmpl-azure-usage-source",
            "object": "text_completion",
            "created": 1677652288,
            "model": "gpt-35-turbo-instruct",
            "choices": [{"text": "hi", "index": 0, "logprobs": None, "finish_reason": "stop"}],
            **({"usage": dict(usage)} if usage is not None else {}),
        }
        respx.post(url__startswith=COMPLETIONS_URL).mock(return_value=Response(200, json=body))
        if sync_mode:
            text_completion(**AZURE_TEXT_CALL, litellm_call_id=call_id)
        else:
            await atext_completion(**AZURE_TEXT_CALL, litellm_call_id=call_id)
        return await usage_source_capture.logged_row(call_id)

    explicit_zeros: Final = await logged_row(
        "azure-explicit-zeros", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    without_usage: Final = await logged_row("azure-without-usage", None)

    assert explicit_zeros == (0, 0, "provider")
    assert without_usage == (0, 0, "none")
