import httpx
import pytest
import respx

from litellm import embedding
from litellm.llms.azure_ai.embed.handler import _foundry_models_route_base

EMBEDDING_PAYLOAD = {
    "object": "list",
    "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
    "model": "text-embedding-3-small",
    "usage": {"prompt_tokens": 2, "total_tokens": 2},
}


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        (
            "https://my-foundry.services.ai.azure.com",
            "https://my-foundry.services.ai.azure.com/models",
        ),
        (
            "https://my-foundry.services.ai.azure.com/",
            "https://my-foundry.services.ai.azure.com/models",
        ),
        (
            "https://my-foundry.services.ai.azure.com?api-version=2024-05-01-preview",
            "https://my-foundry.services.ai.azure.com/models?api-version=2024-05-01-preview",
        ),
        (
            "https://my-foundry.services.ai.azure.com/models",
            "https://my-foundry.services.ai.azure.com/models",
        ),
        (
            "https://my-foundry.services.ai.azure.com/openai/deployments/text-embedding-3-small",
            "https://my-foundry.services.ai.azure.com/openai/deployments/text-embedding-3-small",
        ),
        (
            "https://my-resource.openai.azure.com",
            "https://my-resource.openai.azure.com",
        ),
        (
            "https://Mistral-serverless.eastus2.models.ai.azure.com",
            "https://Mistral-serverless.eastus2.models.ai.azure.com",
        ),
        (None, None),
    ],
)
def test_foundry_models_route_base(api_base, expected):
    assert _foundry_models_route_base(api_base) == expected


@respx.mock
def test_azure_ai_embedding_calls_foundry_models_route():
    route = respx.post("https://my-foundry.services.ai.azure.com/models/embeddings").mock(
        return_value=httpx.Response(200, json=EMBEDDING_PAYLOAD)
    )

    response = embedding(
        model="azure_ai/text-embedding-3-small",
        input=["hello world"],
        api_base="https://my-foundry.services.ai.azure.com",
        api_key="fake-key",
    )

    assert route.called
    assert response.data is not None
    assert len(response.data) == 1


def test_cohere_embed_usage_counted_by_the_provider_header_is_the_providers() -> None:
    """The prompt count Azure AI sends in its token header is the provider's report, on the usage the response holds"""
    from typing import Final

    from litellm.llms.azure_ai.embed.cohere_transformation import AzureAICohereConfig
    from litellm.types.utils import EmbeddingResponse, Usage

    response: Final = EmbeddingResponse(
        model="cohere-embed",
        usage=Usage(),
        hidden_params={"additional_headers": {"llm_provider-num_tokens": "7"}},
    )

    usage: Final = AzureAICohereConfig()._transform_response(response).usage

    assert usage is not None
    assert usage.prompt_tokens == 7
    assert not usage.is_unreported("prompt_tokens")
    assert usage.usage_source == "provider"
