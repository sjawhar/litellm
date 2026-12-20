from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, cast  # noqa: TID251  # widen checked containers without changing their contents

from litellm.exceptions import RateLimitError

ROUTING_PASS_KWARG: Final = "_routing_pass"
POOL_ATTEMPTS_KWARG: Final = "_pool_attempts"
POOLED_ROUTE_KEY: Final = "_pooled_route"
ROUTER_OWNED_KWARGS: Final = frozenset({ROUTING_PASS_KWARG, POOL_ATTEMPTS_KWARG})
POOL_HISTORY_ATTR: Final = "_litellm_pool_history"
REFUSAL_STATUS_CODES: Final = frozenset({401, 429})
PROVIDER_ATTEMPT_ATTR: Final = "_litellm_provider_attempt"


@dataclass(frozen=True, slots=True)
class TriedAttempt:
    ordinal: int
    deployment_id: str
    model_group: str | None
    status_code: int | None
    error: BaseException | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class RoutingPass:
    """What the router hands each filter callback of a pooled route's pick: the route's failed attempts so far"""

    tried: tuple[TriedAttempt, ...]


class OnlyRefusedDeploymentsLeft(Exception):
    """A pooled route's retry pick left only deployments that already refused this request with 401 or 429"""

    def __init__(self, deployment_ids: frozenset[str]) -> None:
        super().__init__(f"only deployments that refused this request are left: {sorted(deployment_ids)}")
        self.deployment_ids: Final = deployment_ids


def attempt_status_code(exception: BaseException) -> int | None:
    if isinstance(exception, RateLimitError):
        return 429
    status: Final = getattr(exception, "status_code", None)
    if type(status) is int:
        return status
    return int(status) if isinstance(status, str) and status.isdigit() else None


def mapping_field(value: object, key: str) -> object:
    """A key's value in a mapping read from untyped router state, or None when ``value`` is no mapping"""
    if not isinstance(value, Mapping):
        return None
    return cast("Mapping[object, object]", value).get(key)  # cast-ok: every checked mapping key and value is an object


def is_pooled_route(candidates: object, pool_groups: frozenset[str]) -> bool:
    """A route is pooled when normal routing resolved candidates and every one sits in a pooled group"""
    if not pool_groups or not isinstance(candidates, list) or not candidates:
        return False
    checked: Final = cast("list[object]", candidates)  # cast-ok: every checked list element is an object
    return all(mapping_field(candidate, "model_name") in pool_groups for candidate in checked)


def pooled_route_failure(exception: BaseException) -> bool:
    """Whether the attempt that raised ``exception`` ran on a pooled route"""
    return getattr(exception, POOLED_ROUTE_KEY, False) is True


METADATA_BUCKETS: Final = ("metadata", "litellm_metadata")


def record_pooled_route(kwargs: Mapping[str, object], bucket_name: str, deployment_id: str | None) -> None:
    """Write a pooled pick's route, the deployment it sent to, into ``bucket_name``, the bucket the router writes this
    call's metadata to, and clear it from every other metadata bucket the request carries, on every pick. A caller's
    own value under the key is gone after the pick, so the only route fact a routed request can hold is the router's,
    whichever bucket a reader finds it in"""
    for name in METADATA_BUCKETS:
        bucket = kwargs.get(name)
        if not isinstance(bucket, dict):
            continue
        live = cast("dict[str, object]", bucket)  # cast-ok: the same live metadata dict, widened to its key type
        if name == bucket_name and deployment_id is not None:
            live[POOLED_ROUTE_KEY] = deployment_id
        else:
            live.pop(POOLED_ROUTE_KEY, None)


def pooled_route_deployment(bucket: object) -> str | None:
    """The deployment a pooled route's pick sent to, when ``bucket`` holds the router's route fact"""
    deployment_id: Final = mapping_field(bucket, POOLED_ROUTE_KEY)
    return deployment_id if isinstance(deployment_id, str) else None


def _holds_route_fact(bucket: object) -> bool:
    """Whether a bucket the router can write holds a route fact: the pick writes and clears only a dict"""
    return pooled_route_deployment(bucket) is not None and isinstance(bucket, dict)


def pooled_route_bucket(kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    """The metadata bucket holding the router's route fact, the one the pick wrote; None off the pool"""
    held: Final = (kwargs.get(name) for name in METADATA_BUCKETS)
    found: Final = next((bucket for bucket in held if _holds_route_fact(bucket)), None)
    return cast("Mapping[str, object] | None", found)  # cast-ok: a mapping, checked by pooled_route_deployment


def pooled_call_deployment(kwargs: Mapping[str, object]) -> str | None:
    """The deployment a pooled route's pick sent a provider call to"""
    return pooled_route_deployment(pooled_route_bucket(kwargs))


def pooled_call_kwargs(kwargs: Mapping[str, object]) -> bool:
    """Whether a provider call's kwargs belong to a pooled route's pick, read from its metadata bucket"""
    return pooled_call_deployment(kwargs) is not None


def mark_provider_attempt(exception: BaseException) -> None:
    """Mark an error the provider call of a pooled pick itself raised: an attempt that reached the provider. A
    local check that refuses before the call, such as a pre-call hook's 429, carries no mark"""
    setattr(exception, PROVIDER_ATTEMPT_ATTR, True)


def reached_provider(exception: BaseException) -> bool:
    return getattr(exception, PROVIDER_ATTEMPT_ATTR, False) is True


def attempts_of(value: object) -> tuple[TriedAttempt, ...]:
    """The pooled route's history the retry loop wrote, or none: a value the router did not write is no history"""
    if not isinstance(value, tuple):
        return ()
    checked: Final = cast("tuple[object, ...]", value)  # cast-ok: every checked tuple element is an object
    return tuple(attempt for attempt in checked if isinstance(attempt, TriedAttempt))


def with_attempt(
    tried: tuple[TriedAttempt, ...], exception: BaseException, model_group: str | None
) -> tuple[TriedAttempt, ...]:
    """The route's history with the attempt that raised ``exception`` appended, when it ran on a pooled route and
    reached a deployment. The attempt keeps its own error, so a later loop can end the request with it"""
    deployment_id: Final = getattr(exception, "failed_deployment_id", None)
    if not pooled_route_failure(exception) or not reached_provider(exception) or not isinstance(deployment_id, str):
        return tried
    return (*tried, TriedAttempt(len(tried), deployment_id, model_group, attempt_status_code(exception), exception))


def refused_ids(tried: Sequence[TriedAttempt]) -> tuple[str, ...]:
    """The deployments that already refused this request with 401 or 429, which no pooled retry sends to again"""
    return tuple(sorted({attempt.deployment_id for attempt in tried if attempt.status_code in REFUSAL_STATUS_CODES}))


def held_refusal(signal: OnlyRefusedDeploymentsLeft, tried: Sequence[TriedAttempt]) -> BaseException | None:
    """The latest refusal one of the deployments the pick was left with gave, which the request ends with"""
    held: Final = (
        attempt
        for attempt in reversed(tried)
        if attempt.deployment_id in signal.deployment_ids and attempt.status_code in REFUSAL_STATUS_CODES
    )
    return next((attempt.error for attempt in held if attempt.error is not None), None)


def carry_history(error: BaseException, tried: tuple[TriedAttempt, ...]) -> None:
    """Stamp a pooled request's history on the failure that leaves its loop, so a caller fallback hop continues it"""
    if tried:
        setattr(error, POOL_HISTORY_ATTR, tried)


def history_of(error: BaseException) -> tuple[TriedAttempt, ...]:
    return attempts_of(getattr(error, POOL_HISTORY_ATTR, None))
