import os
import subprocess
import sys
from pathlib import Path
from typing import Final


def test_base64_embedding_response_serializes_dict_rows_in_a_fresh_interpreter() -> None:
    source_root: Final = Path(__file__).resolve().parents[2]
    probe: Final = """
import sys
from typing import Final

sys.path.insert(0, sys.argv[1])

from litellm.llms.base_llm.embedding.transformation import with_base64_embeddings
from litellm.types.utils import EmbeddingResponse

response: Final = EmbeddingResponse(
    data=[{"object": "embedding", "index": 0, "embedding": [0.5, -1.25]}],
)
dumped: Final = with_base64_embeddings(response).model_dump()
assert dumped["data"] == [{"object": "embedding", "index": 0, "embedding": "AAAAPwAAoL8="}], dumped
"""
    result: Final = subprocess.run(
        (sys.executable, "-I", "-B", "-c", probe, str(source_root)),
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYTHON_DOTENV_DISABLED": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
