"""completion_cost_rows.py: litellm.completion_cost for one reply of 1,000 input and 100 output tokens, with and without one
web search, on each Claude Haiku 4.5 row the PR prices. Run with PYTHONPATH set to the tree under test."""

from pathlib import Path

import litellm
from litellm.types.utils import Choices, Message, ModelResponse, ServerToolUse, Usage

ROWS = (
    ("claude-haiku-4-5", "anthropic"),
    ("claude-haiku-4-5-20251001", "anthropic"),
    ("azure_ai/claude-haiku-4-5", "azure_ai"),
    ("bedrock/claude_platform/claude-haiku-4-5", "bedrock"),
    ("anthropic_google_cloud/claude-haiku-4-5-20251001", "anthropic_google_cloud"),
)

print("litellm imported from:", Path(litellm.__file__).parent)
for model, provider in ROWS:
    row_price = litellm.model_cost[model].get("search_context_cost_per_query")
    costs = []
    for searches in (0, 1):
        usage = Usage(
            prompt_tokens=1000,
            completion_tokens=100,
            total_tokens=1100,
            server_tool_use=ServerToolUse(web_search_requests=searches) if searches else None,
        )
        response = ModelResponse(
            model="claude-haiku-4-5-20251001",
            choices=[Choices(index=0, finish_reason="stop", message=Message(role="assistant", content="ok"))],
            usage=usage,
        )
        costs.append(litellm.completion_cost(completion_response=response, model=model, custom_llm_provider=provider))
    print(
        f"{model} ({provider}): row search price {row_price}, no search {costs[0]:.6f}, one search {costs[1]:.6f},"
        f" search part {costs[1] - costs[0]:.6f}"
    )
