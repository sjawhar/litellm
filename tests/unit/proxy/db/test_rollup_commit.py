import asyncio
import logging
from collections.abc import Callable, Sequence
from typing import Final
from unittest.mock import MagicMock

import pytest
from prisma.errors import DataError, FieldNotFoundError

from litellm.proxy.db.model_usage_rollup import ModelUsageKey, ModelUsageTransaction, flush_model_usage_transactions
from litellm.proxy.db.rollup_commit import (
    UsageRollupQueue,
    enqueue_usage_transactions,
    flush_usage_rollup,
)
from tests.unit.proxy.db.fake_rollup_database import Fault, FakeRollupDatabase, FaultStep


def _transaction(model: str) -> ModelUsageTransaction:
    return ModelUsageTransaction(
        key=ModelUsageKey(
            date="2026-12-20", model_group=model, model=model, custom_llm_provider="openai", task_type="chat"
        ),
        spend=0.5,
        prompt_tokens=3,
        completion_tokens=4,
        successful=True,
    )


def _queue(
    *transactions: ModelUsageTransaction, max_transactions: int = 100
) -> UsageRollupQueue[ModelUsageTransaction]:
    return UsageRollupQueue(
        label="model usage",
        lock=asyncio.Lock(),
        transactions=list(transactions),
        unconfirmed=[],
        max_transactions=max_transactions,
    )


async def _flush(database: FakeRollupDatabase, queue: UsageRollupQueue[ModelUsageTransaction]) -> None:
    prisma_client: Final = MagicMock()
    database.attach(prisma_client.db)

    async def write(
        batch: Sequence[ModelUsageTransaction],
        batch_id: str,
        on_commit_starting: Callable[[str], None] | None,
    ) -> None:
        await flush_model_usage_transactions(
            prisma_client=prisma_client,
            transactions=batch,
            batch_id=batch_id,
            on_commit_starting=on_commit_starting,
        )

    await flush_usage_rollup(prisma_client.db.query_raw, queue, write, None)


def _numeric_value_out_of_range() -> DataError:
    return DataError(data={"user_facing_error": {"message": "numeric field overflow", "meta": {"code": "22003"}}})


def _server_closed_the_connection() -> Exception:
    return ConnectionResetError("Server has closed the connection.")


@pytest.mark.asyncio
async def test_rows_postgres_rejects_on_their_content_are_dropped_rather_than_retried_forever() -> None:
    database: Final = FakeRollupDatabase([Fault("batch", _numeric_value_out_of_range())])
    queue: Final = _queue(_transaction("gpt-4o"))

    await _flush(database, queue)

    assert {"queue": queue.transactions, "unconfirmed": queue.unconfirmed, "rows": database.rows} == {
        "queue": [],
        "unconfirmed": [],
        "rows": {},
    }


@pytest.mark.asyncio
async def test_a_failed_commit_stays_held_while_postgres_cannot_say_whether_it_committed() -> None:
    database: Final = FakeRollupDatabase(
        [Fault("commit_before_apply", _server_closed_the_connection())],
        status_errors=[ConnectionRefusedError("the database system is starting up")],
    )
    first: Final = _transaction("gpt-4o")
    queue: Final = _queue(first)

    await _flush(database, queue)
    await _flush(database, queue)
    held_after_unreadable_status: Final = (
        len(queue.unconfirmed) == 1
        and queue.unconfirmed[0].txid == "1001"
        and queue.unconfirmed[0].transactions == (first,)
    )
    await _flush(database, queue)

    assert {
        "held_after_unreadable_status": held_after_unreadable_status,
        "requests_counted": database.total("litellm_dailymodelusage", "request_count"),
        "unconfirmed": queue.unconfirmed,
    } == {"held_after_unreadable_status": True, "requests_counted": 1, "unconfirmed": []}


@pytest.mark.asyncio
async def test_a_batch_whose_ledger_row_is_absent_is_requeued_and_written() -> None:
    database: Final = FakeRollupDatabase([Fault("commit_never_arrives", _server_closed_the_connection())])
    queue: Final = _queue(_transaction("gpt-4o"))

    await _flush(database, queue)
    database.statuses.clear()
    await _flush(database, queue)

    assert {
        "queue": queue.transactions,
        "unconfirmed": queue.unconfirmed,
        "requests_counted": database.total("litellm_dailymodelusage", "request_count"),
    } == {"queue": [], "unconfirmed": [], "requests_counted": 1}


def test_a_full_queue_drops_its_oldest_transactions() -> None:
    first, second, third = _transaction("a"), _transaction("b"), _transaction("c")
    transactions: Final = [first, second]

    enqueue_usage_transactions(transactions, (third,), "model usage", max_transactions=2)

    assert transactions == [second, third]


def test_a_full_queue_logs_at_most_once_per_interval(caplog: pytest.LogCaptureFixture) -> None:
    transactions: Final = [_transaction("first")]

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        for name in ("second", "third", "fourth"):
            enqueue_usage_transactions(transactions, (_transaction(name),), "cap logging test", max_transactions=1)

    assert [row.key.model for row in transactions] == ["fourth"]
    assert len([record for record in caplog.records if "cap logging test" in record.message]) == 1


def test_a_requeued_batch_past_the_cap_loses_its_oldest_transactions_first() -> None:
    first, second, third = _transaction("a"), _transaction("b"), _transaction("c")
    transactions: Final = [third]

    enqueue_usage_transactions(transactions, (first, second), "model usage", at_head=True, max_transactions=2)

    assert transactions == [second, third]


@pytest.mark.asyncio
async def test_a_write_cancelled_before_its_commit_is_written_once_by_the_next_flush() -> None:
    """A pod that stops mid-write cancels the flush; nothing was committed yet, so the batch goes back to the queue."""
    database: Final = FakeRollupDatabase([Fault("batch", asyncio.CancelledError())])
    first: Final = _transaction("gpt-4o")
    queue: Final = _queue(first)

    with pytest.raises(asyncio.CancelledError):
        await _flush(database, queue)
    queue_after_cancel: Final = list(queue.transactions)
    await _flush(database, queue)

    assert {
        "queue_after_cancel": queue_after_cancel,
        "requests_counted": database.total("litellm_dailymodelusage", "request_count"),
    } == {"queue_after_cancel": [first], "requests_counted": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["commit_before_apply", "commit_after_apply"], ids=["not-applied", "applied"])
async def test_a_write_cancelled_during_its_commit_is_counted_once(step: FaultStep) -> None:
    """A cancel that lands on the COMMIT leaves its outcome unknown, so the batch is held and settled like a failed
    COMMIT instead of being sent again."""
    database: Final = FakeRollupDatabase([Fault(step, asyncio.CancelledError())])
    queue: Final = _queue(_transaction("gpt-4o"))

    with pytest.raises(asyncio.CancelledError):
        await _flush(database, queue)
    await _flush(database, queue)

    assert {
        "requests_counted": database.total("litellm_dailymodelusage", "request_count"),
        "queue": queue.transactions,
        "unconfirmed": queue.unconfirmed,
    } == {"requests_counted": 1, "queue": [], "unconfirmed": []}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        _numeric_value_out_of_range(),
        FieldNotFoundError(data={"user_facing_error": {"message": "invalid value", "meta": {}}}),
    ],
    ids=["postgres-rejection", "engine-validation"],
)
async def test_rejected_batch_writes_good_entries_once(error: Exception) -> None:
    first, bad, last = _transaction("first"), _transaction("bad"), _transaction("last")
    queue: Final = _queue(first, bad, last)
    database: Final = FakeRollupDatabase()
    written: Final[list[ModelUsageTransaction]] = []

    async def write(
        batch: Sequence[ModelUsageTransaction],
        batch_id: str,
        on_commit_starting: Callable[[str], None] | None,
    ) -> None:
        if bad in batch:
            raise error
        written.extend(batch)

    await flush_usage_rollup(database.query_raw, queue, write, None)

    assert written == [first, last]
    assert queue.transactions == []
    assert queue.unconfirmed == []


@pytest.mark.asyncio
async def test_failure_after_commit_does_not_replay_applied_batch() -> None:
    database: Final = FakeRollupDatabase()
    prisma_client: Final = MagicMock()
    database.attach(prisma_client.db)
    queue: Final = _queue(_transaction("good"))
    failures: Final = [RuntimeError("failure after commit")]

    async def write(
        batch: Sequence[ModelUsageTransaction],
        batch_id: str,
        on_commit_starting: Callable[[str], None] | None,
    ) -> None:
        await flush_model_usage_transactions(
            prisma_client=prisma_client,
            transactions=batch,
            batch_id=batch_id,
            on_commit_starting=on_commit_starting,
        )
        if failures:
            raise failures.pop()

    await flush_usage_rollup(prisma_client.db.query_raw, queue, write, None)
    await flush_usage_rollup(prisma_client.db.query_raw, queue, write, None)

    assert database.total("litellm_dailymodelusage", "request_count") == 1
    assert queue.transactions == []
    assert queue.unconfirmed == []
