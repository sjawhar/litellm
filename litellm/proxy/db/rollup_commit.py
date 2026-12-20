"""Exactly-once delivery of the usage rollup batches drained from the request-time queues.

A rollup batch adds to counters, so it must apply once. Its statements run in one interactive
transaction that also writes a ledger row keyed by a batch UUID. A failure before the COMMIT
applied nothing, so the batch goes back to its queue unless Postgres refused the rows. A failed
COMMIT may have applied, so the batch is held until its ledger row is checked: present means
committed; absent and txid_status "in progress" means wait; absent and any other status means
the batch did not apply and is requeued. The ledger row is the durable witness, so a crash that
reuses the transaction id cannot produce a false positive.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Final, Generic, Literal, Protocol, TypeVar

from pydantic import TypeAdapter
from typing_extensions import LiteralString, ReadOnly, TypedDict  # noqa: UP035  # ReadOnly needs typing_extensions on 3.12

from litellm._logging import verbose_proxy_logger
from litellm.constants import USAGE_ROLLUP_QUEUE_MAX_TRANSACTIONS
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler, db_rejected_the_data, db_write_never_sent

ROLLUP_TRANSACTION_TIMEOUT: Final = timedelta(seconds=60)
_CURRENT_TRANSACTION_ID_SQL: Final = "SELECT txid_current()::text AS txid"
_TRANSACTION_STATUS_SQL: Final = "SELECT txid_status($1::bigint) AS status"
_INSERT_BATCH_LEDGER_SQL: Final = (
    'INSERT INTO "LiteLLM_RollupBatchLedger" ("batch_id", "created_at") VALUES ($1, NOW())'
)
_CHECK_BATCH_LEDGER_SQL: Final = 'SELECT 1 AS found FROM "LiteLLM_RollupBatchLedger" WHERE "batch_id" = $1'
_CLEANUP_BATCH_LEDGER_SQL: Final = (
    'DELETE FROM "LiteLLM_RollupBatchLedger" WHERE "created_at" < NOW() - INTERVAL \'7 days\''
)
_CAP_LOG_INTERVAL_SECONDS: Final = 60.0
_last_cap_log: Final[dict[str, float]] = {}  # mutable-ok: module-level rate-limit state

TransactionStatus = Literal["committed", "aborted", "in progress"]  # rebind-ok: a type alias stays bare


class _TransactionIdRow(TypedDict):
    txid: ReadOnly[str]


class _TransactionStatusRow(TypedDict):
    status: ReadOnly[TransactionStatus | None]


_TRANSACTION_ID_ROWS: Final = TypeAdapter(tuple[_TransactionIdRow])
_TRANSACTION_STATUS_ROWS: Final = TypeAdapter(tuple[_TransactionStatusRow])

_BatchT_co = TypeVar("_BatchT_co", covariant=True)  # rebind-ok: a TypeVar stays bare so the checker reads it as one
_BatchT = TypeVar("_BatchT")  # rebind-ok: a TypeVar stays bare so the checker reads it as one
_RollupT = TypeVar("_RollupT")  # rebind-ok: a TypeVar stays bare so the checker reads it as one


class _BatchManager(Protocol[_BatchT_co]):
    async def __aenter__(self) -> _BatchT_co: ...

    async def __aexit__(self, exc_type: object, exc_value: object, traceback: object) -> bool | None: ...


class RawQuery(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> object: ...


class QueryRaw(Protocol):
    def __call__(self, query: LiteralString, *args: object) -> Awaitable[object]: ...


class RollupTransaction(RawQuery, Protocol[_BatchT_co]):
    def batch_(self) -> _BatchManager[_BatchT_co]: ...


class RollupTransactionManager(Protocol[_BatchT_co]):
    async def start(self) -> RollupTransaction[_BatchT_co]: ...

    async def commit(self) -> None: ...

    async def rollback(self) -> None: ...


class RollupCommitOutcomeUnknown(Exception):
    """The COMMIT of a rollup batch failed, so the server may or may not have applied it."""

    def __init__(self, batch_id: str, txid: str) -> None:
        super().__init__(f"the COMMIT of rollup batch {batch_id} (transaction {txid}) failed")
        self.batch_id: Final = batch_id
        self.txid: Final = txid


async def write_rollup_batch(
    manager: RollupTransactionManager[_BatchT],
    write: Callable[[_BatchT], None],
    batch_id: str,
    on_commit_starting: Callable[[str], None] | None = None,
) -> None:
    """Run ``write``'s statements in one transaction with a ledger row for ``batch_id``.
    Calls ``on_commit_starting`` with the transaction id just before the COMMIT.
    Raises ``RollupCommitOutcomeUnknown`` when the COMMIT fails."""
    transaction: Final = await manager.start()
    try:
        async with db_span("rollup_transaction_id", None):
            rows: Final = _TRANSACTION_ID_ROWS.validate_python(await transaction.query_raw(_CURRENT_TRANSACTION_ID_SQL))
        async with transaction.batch_() as batcher:
            write(batcher)
        async with db_span("rollup_batch_ledger_insert", "LiteLLM_RollupBatchLedger"):
            await transaction.query_raw(_INSERT_BATCH_LEDGER_SQL, batch_id)
    except BaseException:
        with suppress(Exception):
            await manager.rollback()
        raise
    if on_commit_starting is not None:
        on_commit_starting(rows[0]["txid"])
    try:
        await manager.commit()
    except Exception as e:
        raise RollupCommitOutcomeUnknown(batch_id, rows[0]["txid"]) from e


async def rollup_transaction_status(query_raw: QueryRaw, txid: str) -> TransactionStatus | None:
    """What Postgres knows of transaction ``txid``, or None once it has discarded that transaction's status."""
    async with db_span("rollup_transaction_status", None):
        rows: Final = _TRANSACTION_STATUS_ROWS.validate_python(await query_raw(_TRANSACTION_STATUS_SQL, txid))
    return rows[0]["status"]


async def _batch_ledger_row_exists(query_raw: QueryRaw, batch_id: str) -> bool:
    async with db_span("rollup_batch_ledger_check", None):
        rows: Final = await query_raw(_CHECK_BATCH_LEDGER_SQL, batch_id)
    return bool(rows)


async def _cleanup_batch_ledger(query_raw: QueryRaw) -> None:
    try:
        await query_raw(_CLEANUP_BATCH_LEDGER_SQL)
    except Exception as e:  # noqa: BLE001  # cleanup is best-effort but should not be silent
        verbose_proxy_logger.warning("Spend tracking - rollup batch ledger cleanup failed: %s", e)


@dataclass(frozen=True, slots=True)
class UnconfirmedRollup(Generic[_RollupT]):
    batch_id: str
    txid: str
    transactions: tuple[_RollupT, ...]


@dataclass(frozen=True, slots=True)
class UsageRollupQueue(Generic[_RollupT]):
    """One rollup's request-time queue and its batches whose COMMIT failed, shared with the request-time producers,
    so both lists change in place under ``lock``."""

    label: str
    lock: asyncio.Lock
    transactions: list[_RollupT]  # mutable-ok: the queue is shared with the request-time producers
    unconfirmed: list[UnconfirmedRollup[_RollupT]]  # mutable-ok: shared with the flush that settles it
    max_transactions: int = field(default=USAGE_ROLLUP_QUEUE_MAX_TRANSACTIONS)


def enqueue_usage_transactions(
    transactions: list[_RollupT],  # mutable-ok: the queue is shared with the request-time producers
    added: Sequence[_RollupT],
    label: str,
    *,
    at_head: bool = False,
    max_transactions: int = USAGE_ROLLUP_QUEUE_MAX_TRANSACTIONS,
) -> None:
    """Add to a usage queue under the caller's lock. Past ``max_transactions`` the oldest entries are dropped, which
    keeps a long outage from growing the queue until the pod dies."""
    if at_head:
        transactions[:0] = added  # rebind-ok: the queue is shared with the request-time producers
    else:
        transactions.extend(added)
    overflow: Final = len(transactions) - max_transactions
    if overflow <= 0:
        return
    del transactions[:overflow]  # rebind-ok: the queue is shared with the request-time producers
    now: Final = time.monotonic()
    if now - _last_cap_log.get(label, 0.0) >= _CAP_LOG_INTERVAL_SECONDS:
        _last_cap_log[label] = now
        verbose_proxy_logger.error(
            "Spend tracking - %s queue is at its %d transaction cap; dropped the %d oldest transactions",
            label,
            max_transactions,
            overflow,
        )


async def _settle_unconfirmed(query_raw: QueryRaw, queue: UsageRollupQueue[_RollupT]) -> None:
    async with queue.lock:
        held: Final = tuple(queue.unconfirmed)
    if not held:
        await _cleanup_batch_ledger(query_raw)
        return
    for batch in held:
        try:
            if await _batch_ledger_row_exists(query_raw, batch.batch_id):
                async with queue.lock:
                    queue.unconfirmed.remove(batch)
                verbose_proxy_logger.info(
                    "Spend tracking - %s rollup batch %s committed (ledger row present); its %d "
                    "transactions are counted",
                    queue.label,
                    batch.batch_id,
                    len(batch.transactions),
                )
                continue
            status = await rollup_transaction_status(query_raw, batch.txid)
            if status == "in progress":
                continue
            if await _batch_ledger_row_exists(query_raw, batch.batch_id):
                async with queue.lock:
                    queue.unconfirmed.remove(batch)
                verbose_proxy_logger.info(
                    "Spend tracking - %s rollup batch %s committed (ledger row appeared after transaction settled); "
                    "its %d transactions are counted",
                    queue.label,
                    batch.batch_id,
                    len(batch.transactions),
                )
                continue
        except Exception as e:  # noqa: BLE001  # the batch stays held and is asked about on the next flush
            verbose_proxy_logger.warning(
                "Spend tracking - could not read whether %s rollup batch %s committed, holding its %d "
                "transactions for the next flush: %s",
                queue.label,
                batch.batch_id,
                len(batch.transactions),
                e,
            )
            return
        async with queue.lock:
            queue.unconfirmed.remove(batch)
            enqueue_usage_transactions(
                queue.transactions,
                batch.transactions,
                queue.label,
                at_head=True,
                max_transactions=queue.max_transactions,
            )
        verbose_proxy_logger.warning(
            "Spend tracking - %s rollup batch %s did not commit (no ledger row, txid_status=%s), "
            "requeued its %d transactions",
            queue.label,
            batch.batch_id,
            status,
            len(batch.transactions),
        )


def _stops_the_job(e: Exception) -> bool:
    """True when the database cannot take any write (57P03, P1001, 53300, P2024), so the job stops
    instead of draining the queues after this one into the same failure."""
    return PrismaDBExceptionHandler.is_database_capacity_error(e) or db_write_never_sent(e)


def _is_rejection(e: Exception) -> bool:
    if db_rejected_the_data(e):
        return True
    from prisma.errors import FieldNotFoundError

    return isinstance(e, FieldNotFoundError)


async def _write_splitting_rejections(
    flush: Callable[[Sequence[_RollupT], str, Callable[[str], None] | None], Awaitable[None]],
    batch: Sequence[_RollupT],
    label: str,
    query_raw: QueryRaw,
    unconfirmed: list[UnconfirmedRollup[_RollupT]],  # mutable-ok: shared with the queue
    lock: asyncio.Lock,
) -> None:
    batch_id: Final = str(uuid.uuid4())
    commit_txid: str | None = None  # rebind-ok: set by the callback

    def on_commit_starting(txid: str) -> None:
        nonlocal commit_txid
        commit_txid = txid  # noqa: LIT010  # rebind-ok: set by the on_commit_starting callback

    try:
        await flush(batch, batch_id, on_commit_starting)
    except asyncio.CancelledError:
        async with lock:
            if commit_txid is not None:
                unconfirmed.append(UnconfirmedRollup(batch_id=batch_id, txid=commit_txid, transactions=tuple(batch)))
        raise
    except RollupCommitOutcomeUnknown as unknown:
        async with lock:
            unconfirmed.append(
                UnconfirmedRollup(batch_id=unknown.batch_id, txid=unknown.txid, transactions=tuple(batch))
            )
        verbose_proxy_logger.warning(
            "Spend tracking - %s rollup split-write batch %s COMMIT outcome unknown, holding %d transactions: %s",
            label,
            unknown.batch_id,
            len(batch),
            unknown.__cause__,
        )
    except Exception as e:
        if _is_rejection(e):
            if len(batch) <= 1:
                verbose_proxy_logger.error(
                    "Spend tracking - Postgres rejected a single %s rollup transaction, dropped: %s",
                    label,
                    e,
                )
                return
            verbose_proxy_logger.debug(
                "Spend tracking - %s rollup batch of %d rejected, splitting: %s",
                label,
                len(batch),
                e,
            )
            mid: Final = len(batch) // 2
            await _write_splitting_rejections(flush, batch[:mid], label, query_raw, unconfirmed, lock)
            await _write_splitting_rejections(flush, batch[mid:], label, query_raw, unconfirmed, lock)
            return
        if commit_txid is not None:
            async with lock:
                unconfirmed.append(UnconfirmedRollup(batch_id=batch_id, txid=commit_txid, transactions=tuple(batch)))
            verbose_proxy_logger.warning(
                "Spend tracking - %s rollup split-write failed after COMMIT started (batch %s), "
                "holding %d transactions: %s",
                label,
                batch_id,
                len(batch),
                e,
            )
            return
        if _stops_the_job(e):
            raise
        verbose_proxy_logger.warning(
            "Spend tracking - %s rollup split-write failed before COMMIT, dropped %d transactions: %s",
            label,
            len(batch),
            e,
        )


async def flush_usage_rollup(
    query_raw: QueryRaw,
    queue: UsageRollupQueue[_RollupT],
    flush: Callable[[Sequence[_RollupT], str, Callable[[str], None] | None], Awaitable[None]],
    max_batch: int | None,
) -> None:
    """Write the oldest ``max_batch`` queued transactions (all of them for None) once a batch whose COMMIT failed is
    settled. Raises the error of a write the database could not take at all, after requeueing the batch."""
    await _settle_unconfirmed(query_raw, queue)
    async with queue.lock:
        if queue.unconfirmed:
            return
        batch: Final = tuple(queue.transactions[:max_batch])
        del queue.transactions[: len(batch)]  # rebind-ok: the queue is shared with the request-time producers
    if not batch:
        return
    batch_id: Final = str(uuid.uuid4())
    commit_txid: str | None = None  # rebind-ok: set by the on_commit_starting callback

    def on_commit_starting(txid: str) -> None:
        nonlocal commit_txid
        commit_txid = txid  # noqa: LIT010  # rebind-ok: set by the on_commit_starting callback

    try:
        await flush(batch, batch_id, on_commit_starting)
    except asyncio.CancelledError:
        async with queue.lock:
            if commit_txid is not None:
                queue.unconfirmed.append(UnconfirmedRollup(batch_id=batch_id, txid=commit_txid, transactions=batch))
            else:
                enqueue_usage_transactions(
                    queue.transactions, batch, queue.label, at_head=True, max_transactions=queue.max_transactions
                )
        verbose_proxy_logger.warning(
            "Spend tracking - %s rollup write cancelled %s its COMMIT, kept its %d transactions for the next flush",
            queue.label,
            "during" if commit_txid is not None else "before",
            len(batch),
        )
        raise
    except RollupCommitOutcomeUnknown as unknown:
        async with queue.lock:
            queue.unconfirmed.append(
                UnconfirmedRollup(batch_id=unknown.batch_id, txid=unknown.txid, transactions=batch)
            )
        verbose_proxy_logger.warning(
            "Spend tracking - the COMMIT of %s rollup batch %s (transaction %s) failed, holding its %d "
            "transactions until the ledger row is checked: %s",
            queue.label,
            unknown.batch_id,
            unknown.txid,
            len(batch),
            unknown.__cause__,
        )
    except Exception as e:
        if _is_rejection(e):
            if len(batch) <= 1:
                verbose_proxy_logger.error(
                    "Spend tracking - Postgres rejected the %s rollup rows; %d transactions dropped: %s",
                    queue.label,
                    len(batch),
                    e,
                )
                return
            verbose_proxy_logger.warning(
                "Spend tracking - %s rollup batch of %d rejected, splitting to write good entries: %s",
                queue.label,
                len(batch),
                e,
            )
            mid: Final = len(batch) // 2
            for sub in (batch[:mid], batch[mid:]):
                try:
                    await _write_splitting_rejections(
                        flush,
                        sub,
                        queue.label,
                        query_raw,
                        queue.unconfirmed,
                        queue.lock,
                    )
                except (asyncio.CancelledError, KeyboardInterrupt):
                    raise
                except Exception as split_err:
                    if _stops_the_job(split_err):
                        raise
                    verbose_proxy_logger.error(
                        "Spend tracking - %s rollup split-write failed, dropped %d transactions: %s",
                        queue.label,
                        len(sub),
                        split_err,
                    )
            return
        if commit_txid is not None:
            async with queue.lock:
                queue.unconfirmed.append(UnconfirmedRollup(batch_id=batch_id, txid=commit_txid, transactions=batch))
            verbose_proxy_logger.warning(
                "Spend tracking - %s rollup write failed after COMMIT started (batch %s, transaction %s), "
                "holding its %d transactions: %s",
                queue.label,
                batch_id,
                commit_txid,
                len(batch),
                e,
            )
            return
        async with queue.lock:
            enqueue_usage_transactions(
                queue.transactions, batch, queue.label, at_head=True, max_transactions=queue.max_transactions
            )
        verbose_proxy_logger.warning(
            "Spend tracking - %s rollup write failed before its COMMIT, requeued %d transactions for the next flush: "
            "%s",
            queue.label,
            len(batch),
            e,
        )
        if _stops_the_job(e):
            raise
