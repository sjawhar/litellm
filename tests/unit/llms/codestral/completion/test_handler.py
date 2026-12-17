from collections.abc import Mapping
from typing import Final

import pytest
import respx
from httpx import Response

import litellm
from litellm import atext_completion, text_completion
from tests.unit.llms.conftest import UsageSourceCapture


@respx.mock
@pytest.mark.parametrize("sync_mode", [True, False], ids=["text_completion", "atext_completion"])
async def test_text_completion_row_says_none_when_codestral_sent_no_usage(
    sync_mode: bool, monkeypatch: pytest.MonkeyPatch, usage_source_capture: UsageSourceCapture
) -> None:
    """A Codestral FIM answer without usage writes the 0/0 row of explicit zeros, saying the provider sent none"""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    async def logged_row(call_id: str, usage: Mapping[str, int] | None) -> tuple[object, object, object] | None:
        body: Final = {
            "id": "cmpl-codestral-usage-source",
            "object": "chat.completion",
            "created": 1677652288,
            "model": "codestral-latest",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            **({"usage": dict(usage)} if usage is not None else {}),
        }
        respx.post(url__startswith="https://codestral.mistral.ai").mock(return_value=Response(200, json=body))
        request: Final = {
            "model": "text-completion-codestral/codestral-latest",
            "prompt": "def f(",
            "api_key": "codestral-test-key",
            "litellm_call_id": call_id,
        }
        if sync_mode:
            text_completion(**request)
        else:
            await atext_completion(**request)
        return await usage_source_capture.logged_row(call_id)

    explicit_zeros: Final = await logged_row(
        "codestral-explicit-zeros", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    without_usage: Final = await logged_row("codestral-without-usage", None)

    assert explicit_zeros == (0, 0, "provider")
    assert without_usage == (0, 0, "none")
