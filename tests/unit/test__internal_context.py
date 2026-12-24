import asyncio
from typing import Final

import pytest

from litellm._internal_context import in_single_attempt, single_attempt


def test_single_attempt_ends_with_its_block() -> None:
    with single_attempt(True):
        assert in_single_attempt() is True

    assert in_single_attempt() is False


@pytest.mark.asyncio
async def test_a_task_started_inside_single_attempt_keeps_it_after_the_block_ends() -> None:
    release: Final = asyncio.Event()

    async def provider_call() -> bool:
        await release.wait()
        return in_single_attempt()

    with single_attempt(True):
        call: Final = asyncio.create_task(provider_call())
    release.set()

    assert await call is True
    assert in_single_attempt() is False
