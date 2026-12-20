from __future__ import annotations

import asyncio
import math
import random
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter, ValidationError
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    MODEL_INSIGHTS_DEFAULT_TASK,
    MODEL_INSIGHTS_TASK_TAG_PREFIX,
)
from litellm.proxy._types import DB_RETRY_SAFE_ERROR_TYPES, SpendLogsPayload
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.model_insights_tasks import load_model_insight_tasks
from litellm.proxy.db.rollup_commit import ROLLUP_TRANSACTION_TIMEOUT, RollupTransactionManager, write_rollup_batch
from litellm.proxy.db.rollup_lock_timeout import ROLLUP_LOCK_TIMEOUT_SQL, rollup_lock_timeout_setting

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

_METADATA: Final = TypeAdapter(dict[str, object])
_TAGS: Final = TypeAdapter(list[object])


class _UpsertTable(Protocol):
    def upsert(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> None: ...


class _ModelUsageBatch(Protocol):
    litellm_dailymodelusage: _UpsertTable

    def execute_raw(self, query: LiteralString, *args: object) -> None: ...


@dataclass(frozen=True, slots=True)
class ModelUsageKey:
    date: str
    model_group: str
    model: str
    custom_llm_provider: str
    task_type: str


@dataclass(frozen=True, slots=True)
class ModelUsageTransaction:
    key: ModelUsageKey
    spend: float
    prompt_tokens: int
    completion_tokens: int
    successful: bool


def model_usage_task_type(request_tags: str) -> str:
    try:
        tags: Final = _TAGS.validate_json(request_tags)
    except ValidationError:
        return MODEL_INSIGHTS_DEFAULT_TASK
    return next(
        (
            task
            for tag in tags
            if isinstance(tag, str)
            and tag.startswith(MODEL_INSIGHTS_TASK_TAG_PREFIX)
            and (task := tag.removeprefix(MODEL_INSIGHTS_TASK_TAG_PREFIX)) in load_model_insight_tasks()
        ),
        MODEL_INSIGHTS_DEFAULT_TASK,
    )


def _is_internal_call(metadata: str) -> bool:
    try:
        decoded: Final = _METADATA.validate_json(metadata)
    except ValidationError:
        return False
    return bool(decoded.get(INTERNAL_CALL_ORIGIN_METADATA_KEY))


def _date_from_start_time(start_time: datetime | str) -> str | None:
    if isinstance(start_time, datetime):
        return start_time.date().isoformat()
    return start_time[:10] if len(start_time) >= 10 else None


def build_model_usage_transaction(payload: SpendLogsPayload) -> ModelUsageTransaction | None:
    date: Final = _date_from_start_time(payload["startTime"])
    if date is None or _is_internal_call(payload["metadata"]):
        return None
    model: Final = payload["model"] or "unknown"
    key: Final = ModelUsageKey(
        date=date,
        model_group=payload["model_group"] or model,
        model=model,
        custom_llm_provider=payload["custom_llm_provider"] or "unknown",
        task_type=model_usage_task_type(payload["request_tags"]),
    )
    if not math.isfinite(payload["spend"]) or any(
        "\x00" in value for value in (key.date, key.model_group, key.model, key.custom_llm_provider, key.task_type)
    ):
        verbose_proxy_logger.warning("Spend tracking - rejected invalid model usage transaction")
        return None
    return ModelUsageTransaction(
        key=key,
        spend=payload["spend"],
        prompt_tokens=payload["prompt_tokens"],
        completion_tokens=payload["completion_tokens"],
        successful=payload["status"] == "success",
    )


def _model_usage_transaction(prisma_client: PrismaClient) -> RollupTransactionManager[_ModelUsageBatch]:
    manager: Final[RollupTransactionManager[_ModelUsageBatch]] = prisma_client.db.tx(timeout=ROLLUP_TRANSACTION_TIMEOUT)
    return manager


def _sort_key(transaction: ModelUsageTransaction) -> tuple[str, str, str, str, str]:
    key: Final = transaction.key
    return (key.date, key.model_group, key.model, key.custom_llm_provider, key.task_type)


def _upsert_model_usage(batcher: _ModelUsageBatch, ordered: Sequence[ModelUsageTransaction]) -> None:
    batcher.execute_raw(ROLLUP_LOCK_TIMEOUT_SQL, rollup_lock_timeout_setting())
    for key, grouped in groupby(ordered, key=lambda transaction: transaction.key):
        entries = tuple(grouped)
        spend = sum(entry.spend for entry in entries)
        prompt_tokens = sum(entry.prompt_tokens for entry in entries)
        completion_tokens = sum(entry.completion_tokens for entry in entries)
        successful = sum(1 for entry in entries if entry.successful)
        failed = len(entries) - successful
        key_fields = {
            "date": key.date,
            "model_group": key.model_group,
            "model": key.model,
            "custom_llm_provider": key.custom_llm_provider,
            "task_type": key.task_type,
        }
        batcher.litellm_dailymodelusage.upsert(
            where={"date_model_group_model_custom_llm_provider_task_type": key_fields},
            data={
                "create": {
                    **key_fields,
                    "spend": spend,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "request_count": len(entries),
                    "successful_requests": successful,
                    "failed_requests": failed,
                },
                "update": {
                    "spend": {"increment": spend},
                    "prompt_tokens": {"increment": prompt_tokens},
                    "completion_tokens": {"increment": completion_tokens},
                    "request_count": {"increment": len(entries)},
                    "successful_requests": {"increment": successful},
                    "failed_requests": {"increment": failed},
                },
            },
        )


async def flush_model_usage_transactions(
    prisma_client: PrismaClient,
    transactions: Sequence[ModelUsageTransaction],
    batch_id: str = "",
    on_commit_starting: Callable[[str], None] | None = None,
    n_retry_times: int = 3,
) -> None:
    """One upsert per rollup row for the whole drained batch, in one transaction (``write_rollup_batch``) and in
    key order so concurrent pods take row locks in the same order. Only ConnectError is retried: it proves nothing
    reached the database. A failed COMMIT raises ``RollupCommitOutcomeUnknown``, which the caller settles."""
    if not transactions:
        return
    resolved_batch_id: Final = batch_id or str(uuid.uuid4())
    ordered: Final = sorted(transactions, key=_sort_key)
    for attempt in range(n_retry_times + 1):
        try:
            async with db_span("commit_daily_model_usage", "LiteLLM_DailyModelUsage"):
                await write_rollup_batch(
                    _model_usage_transaction(prisma_client),
                    lambda batcher: _upsert_model_usage(batcher, ordered),
                    resolved_batch_id,
                    on_commit_starting,
                )
            return
        except DB_RETRY_SAFE_ERROR_TYPES:
            if attempt >= n_retry_times:
                raise
            await asyncio.sleep(2.0**attempt + random.uniform(0, 1))
