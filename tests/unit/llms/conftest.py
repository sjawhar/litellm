import asyncio
import time
from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.integrations.custom_logger import CustomLogger


class UsageSourceCapture(CustomLogger):
    """The (prompt tokens, completion tokens, usage_source) of each call's standard logging payload, by call id"""

    def __init__(self) -> None:
        super().__init__()
        self.rows: Final[dict[object, tuple[object, object, object]]] = {}

    def _record(self, kwargs: Mapping[str, object]) -> None:
        payload: Final = kwargs["standard_logging_object"]
        assert isinstance(payload, dict)
        self.rows[payload["litellm_call_id"]] = (
            payload["prompt_tokens"],
            payload["completion_tokens"],
            payload["metadata"]["usage_source"],
        )

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record(kwargs)

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record(kwargs)

    async def logged_row(self, call_id: str) -> tuple[object, object, object] | None:
        """The row the call logged, once its success logging has run, or None when it logged none"""
        deadline: Final = time.monotonic() + 10
        while call_id not in self.rows and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        return self.rows.get(call_id)


@pytest.fixture
def usage_source_capture(monkeypatch: pytest.MonkeyPatch) -> UsageSourceCapture:
    """A capture installed as the only callback, so each call's logged row can be read back by its call id"""
    capture: Final = UsageSourceCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    return capture
