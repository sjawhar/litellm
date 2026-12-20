"""An in-memory stand-in for the Postgres side of a usage rollup write: transactions that read their own txid, batched
upserts that add to rollup rows only when their transaction commits, the batch ledger, ``txid_status``, and the tool
index's skip_duplicates insert. A planned ``Fault`` fails one step the way a database restart does."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Final, Literal
from unittest.mock import MagicMock

FaultStep = Literal[
    "index",
    "start",
    "batch",
    "commit_before_apply",
    "commit_after_apply",
    "commit_never_arrives",
]

RowKey = tuple[str, tuple[tuple[str, object], ...]]


@dataclass(frozen=True)
class Fault:
    step: FaultStep
    error: BaseException


@dataclass(frozen=True)
class _Upsert:
    table: str
    where: Mapping[str, Mapping[str, object]]
    data: Mapping[str, Mapping[str, object]]


class _Table:
    def __init__(self, name: str, queued: list[_Upsert]) -> None:
        self._name = name
        self._queued = queued

    def upsert(self, *, where: Mapping[str, Mapping[str, object]], data: Mapping[str, Mapping[str, object]]) -> None:
        self._queued.append(_Upsert(table=self._name, where=where, data=data))


class _Batch:
    """``batch_()`` on a transaction queues its statements into that transaction. ``batch_()`` on the database is a
    transaction of its own that commits when the batch exits."""

    def __init__(self, transaction: "_Transaction", commits: bool) -> None:
        self._transaction = transaction
        self._commits = commits
        self._queued: list[_Upsert] = []
        self.litellm_dailytoolspend = _Table("litellm_dailytoolspend", self._queued)
        self.litellm_dailymodelusage = _Table("litellm_dailymodelusage", self._queued)

    def execute_raw(self, query: str, *args: object) -> None:
        self._transaction.statements.append(query)

    async def __aenter__(self) -> "_Batch":
        return self

    async def __aexit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        if exc_type is not None:
            return
        self._transaction.database.fail_at("batch")
        self._transaction.upserts.extend(self._queued)
        if self._commits:
            self._transaction.database.finish(self._transaction)


class _Transaction:
    def __init__(self, database: "FakeRollupDatabase", txid: str) -> None:
        self.database = database
        self.txid = txid
        self.statements: list[str] = []
        self.upserts: list[_Upsert] = []
        self.ledger_entries: list[str] = []  # mutable-ok: collects batch_ids written in this transaction

    async def query_raw(self, query: str, *args: object) -> list[dict[str, object]]:
        if "txid_current()" in query:
            return [{"txid": self.txid}]
        if "RollupBatchLedger" in query and "INSERT" in query:
            self.ledger_entries.append(str(args[0]))
            return []
        raise AssertionError(f"unexpected transaction query: {query}")

    def batch_(self) -> _Batch:
        return _Batch(self, commits=False)


class _TransactionManager:
    def __init__(self, database: "FakeRollupDatabase") -> None:
        self._database = database
        self._transaction: _Transaction | None = None

    async def start(self) -> _Transaction:
        self._database.fail_at("start")
        self._transaction = self._database.begin()
        return self._transaction

    async def commit(self) -> None:
        assert self._transaction is not None
        self._database.finish(self._transaction)

    async def rollback(self) -> None:
        assert self._transaction is not None
        self._database.statuses[self._transaction.txid] = "aborted"


class _ToolIndexTable:
    def __init__(self, database: "FakeRollupDatabase") -> None:
        self._database = database

    async def create_many(self, *, data: Sequence[Mapping[str, object]], skip_duplicates: bool) -> int:
        assert skip_duplicates
        self._database.fail_at("index")
        before: Final = len(self._database.index_rows)
        self._database.index_rows.update((str(row["request_id"]), str(row["tool_name"])) for row in data)
        return len(self._database.index_rows) - before


class FakeRollupDatabase:
    def __init__(self, faults: Sequence[Fault] = (), status_errors: Sequence[Exception] = ()) -> None:
        self.rows: dict[RowKey, dict[str, float]] = {}
        self.statuses: dict[str, str] = {}
        self.index_rows: set[tuple[str, str]] = set()
        self.batch_ledger: set[str] = set()  # mutable-ok: tracks committed batch IDs
        self.transactions_started = 0
        self._faults = list(faults)
        self._status_errors = list(status_errors)
        self.litellm_spendlogtoolindex = _ToolIndexTable(self)

    def attach(self, db: MagicMock) -> None:
        db.tx = self.tx
        db.batch_ = self.batch_
        db.query_raw = self.query_raw
        db.litellm_spendlogtoolindex = self.litellm_spendlogtoolindex

    def tx(self, *, timeout: timedelta) -> _TransactionManager:
        return _TransactionManager(self)

    def batch_(self) -> _Batch:
        return _Batch(self.begin(), commits=True)

    def begin(self) -> _Transaction:
        self.transactions_started += 1
        txid: Final = str(1000 + self.transactions_started)
        self.statuses[txid] = "in progress"
        return _Transaction(self, txid)

    def fail_at(self, step: FaultStep) -> None:
        if self._faults and self._faults[0].step == step:
            raise self._faults.pop(0).error

    def finish(self, transaction: _Transaction) -> None:
        if self._faults and self._faults[0].step == "commit_never_arrives":
            raise self._faults.pop(0).error
        if self._faults and self._faults[0].step == "commit_before_apply":
            self.statuses[transaction.txid] = "aborted"
            raise self._faults.pop(0).error
        for upsert in transaction.upserts:
            self._apply(upsert)
        for batch_id in transaction.ledger_entries:
            self.batch_ledger.add(batch_id)
        self.statuses[transaction.txid] = "committed"
        self.fail_at("commit_after_apply")

    def end_open_transactions(self) -> None:
        """The engine rolls back a transaction whose COMMIT never reached it once the transaction times out."""
        self.statuses = {
            txid: "aborted" if status == "in progress" else status for txid, status in self.statuses.items()
        }

    async def query_raw(self, query: str, *args: object) -> list[dict[str, object]]:
        if "txid_status" in query:
            if self._status_errors:
                raise self._status_errors.pop(0)
            return [{"status": self.statuses.get(str(args[0]))}]
        if "RollupBatchLedger" in query:
            if "SELECT" in query:
                batch_id: Final = str(args[0])
                if batch_id in self.batch_ledger:
                    return [{"found": 1}]
                return []
            if "DELETE" in query:
                return []
        raise AssertionError(f"unexpected database query: {query}")

    def _apply(self, upsert: _Upsert) -> None:
        ((_, key_fields),) = upsert.where.items()
        key: Final = (upsert.table, tuple(sorted(key_fields.items())))
        existing: Final = self.rows.get(key)
        if existing is None:
            self.rows[key] = {
                name: float(value)
                for name, value in upsert.data["create"].items()
                if isinstance(value, (int, float)) and name not in key_fields
            }
            return
        for name, change in upsert.data["update"].items():
            assert isinstance(change, Mapping)
            existing[name] += float(change["increment"])

    def total(self, table: str, field: str) -> float:
        return sum(row[field] for (row_table, _), row in self.rows.items() if row_table == table)
