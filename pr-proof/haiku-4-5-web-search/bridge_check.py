import hashlib
import json
import sys
from pathlib import Path

import litellm
from litellm.rust_bridge import _rust

ROWS = (
    "claude-haiku-4-5",
    "claude-haiku-4-5-20251001",
    "azure_ai/claude-haiku-4-5",
    "bedrock/claude_platform/claude-haiku-4-5",
    "anthropic_google_cloud/claude-haiku-4-5-20251001",
)

tree = Path(sys.argv[1])
embedded = bytes(_rust.bundled_model_cost_map())
root_map = (tree / "model_prices_and_context_window.json").read_bytes()
print("litellm imported from:", Path(litellm.__file__).parent)
print("bridge imported from:", _rust.__file__)
print("embedded map sha256:", hashlib.sha256(embedded).hexdigest())
print("tree root map sha256:", hashlib.sha256(root_map).hexdigest())
print("embedded map == tree root map:", embedded == root_map)
rows = json.loads(embedded)
for key in ROWS:
    row = rows[key]
    print(
        f"  {key}: search_context_cost_per_query={json.dumps(row.get('search_context_cost_per_query'))}"
        f" supports_web_search={row.get('supports_web_search')}"
    )
