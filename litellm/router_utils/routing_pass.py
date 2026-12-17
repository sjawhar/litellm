import weakref
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm.exceptions import RateLimitError

ROUTING_PASS_KWARG: Final = "_routing_pass"
ROUTED_ATTEMPTS_KWARG: Final = "_routed_attempts"
ROUTER_STATE_KWARGS: Final = frozenset({ROUTING_PASS_KWARG, ROUTED_ATTEMPTS_KWARG})
REFUSAL_STATUS_CODES: Final = frozenset({401, 429})
_PROVIDER_ATTEMPT_ATTR: Final = "_litellm_provider_attempt"


@dataclass(frozen=True, slots=True)
class TriedAttempt:
    ordinal: int
    deployment_id: str
    model_group: str | None
    status_code: int | None


class OnlyRefusedDeploymentsLeft(Exception):
    """
    A retry's pass, after the filter callbacks, left only deployments that already refused this request (429 or 401).
    It carries the latest of those refusals, which the retry loop that sent it answers with instead of sending the
    request to the same refusal again
    """

    def __init__(self, refusal: Exception) -> None:
        super().__init__(f"only deployments that refused this request are left: {refusal}")
        self.refusal: Final = refusal


def attempt_status_code(exception: BaseException) -> int | None:
    if isinstance(exception, RateLimitError):
        return 429
    status: Final = getattr(exception, "status_code", None)
    if type(status) is int:
        return status
    return int(status) if isinstance(status, str) and status.isdigit() else None


class RequestAttempts:
    """
    The provider attempts of one request that failed, in order, each with its own error; the deployment its latest
    pick routed to; and, for the hop the request is on, the retries it spent and the plain retry budget it committed
    to at the hop's first failure. The router creates it when the request enters it and hands it by reference to
    every retry, fallback hop and stream snapshot of that request; nothing outside the router writes it, and it
    travels in neither caller metadata nor a filter callback's kwargs
    """

    __slots__ = ("__weakref__", "_failures", "_plain_budget", "_retries_spent", "_routed_to")

    def __init__(self) -> None:
        self._failures: tuple[tuple[TriedAttempt, Exception], ...] = ()
        self._plain_budget: int | None = None
        self._retries_spent: int = 0
        self._routed_to: str | None = None

    def start_hop(self) -> None:
        """A hop of the request begins its own retries: none spent and no plain budget committed yet"""
        self._plain_budget = None
        self._retries_spent = 0

    def committed_plain_budget(self) -> int | None:
        return self._plain_budget

    def commit_plain_budget(self, first_failure_budget: int) -> int:
        """The plain budget the hop committed to, committing ``first_failure_budget`` when it has none yet"""
        if self._plain_budget is None:
            self._plain_budget = first_failure_budget
        return self._plain_budget

    def retries_spent(self) -> int:
        return self._retries_spent

    def spend_retry(self) -> int:
        self._retries_spent += 1
        return self._retries_spent

    @property
    def routed_to(self) -> str | None:
        """The deployment the request's latest pick routed to: the one a stream that fails now opened on"""
        return self._routed_to

    def route(self, deployment_id: str | None) -> None:
        self._routed_to = deployment_id

    @property
    def tried(self) -> tuple[TriedAttempt, ...]:
        return tuple(attempt for attempt, _ in self._failures)

    def record(self, error: Exception, deployment_id: str | None, model_group: str | None) -> None:
        if deployment_id is None:
            return
        attempt: Final = TriedAttempt(len(self._failures), deployment_id, model_group, attempt_status_code(error))
        self._failures = (*self._failures, (attempt, error))

    def refused_ids(self) -> frozenset[str]:
        return frozenset(attempt.deployment_id for attempt in self.tried if attempt.status_code in REFUSAL_STATUS_CODES)

    def refusal(self, deployment_ids: frozenset[str]) -> Exception | None:
        """The latest refusal one of ``deployment_ids`` answered this request with"""
        refusals: Final = (
            error
            for attempt, error in reversed(self._failures)
            if attempt.status_code in REFUSAL_STATUS_CODES and attempt.deployment_id in deployment_ids
        )
        return next(refusals, None)


_ROUTER_CREATED: Final[weakref.WeakSet[RequestAttempts]] = weakref.WeakSet()


def new_request_attempts() -> RequestAttempts:
    """A fresh history for one pooled request. The router creates it, so it is the router's own: a history a caller
    puts in the kwargs is never taken for one"""
    attempts: Final = RequestAttempts()
    _ROUTER_CREATED.add(attempts)
    return attempts


def request_attempts(kwargs: Mapping[str, object] | None) -> RequestAttempts | None:
    """The router's own history in a request's kwargs; None for a request outside the pool, whatever a caller put
    under the same name"""
    attempts: Final = kwargs.get(ROUTED_ATTEMPTS_KWARG) if kwargs is not None else None
    return attempts if isinstance(attempts, RequestAttempts) and attempts in _ROUTER_CREATED else None


def fallback_chain_without(
    chain: object, keys: frozenset[str], is_client_format: Callable[[Sequence[object]], bool]
) -> object:
    """A fallback chain with ``keys`` taken out of every dict target in it. ``is_client_format`` is the dispatcher's own
    decision for a whole chain: every dict of a client-format chain is a target a hop merges into its kwargs, and every
    dict of another chain maps a group to targets. A value that is not a list is returned as it is"""
    try:
        entries: Final = _CHAIN.validate_python(chain, strict=True)
    except ValidationError:
        return chain
    if is_client_format(entries):
        return [_fallback_target_without(entry, keys, is_client_format) for entry in entries]
    return [_fallback_entry_without(entry, keys, is_client_format) for entry in entries]


_CHAIN: Final = TypeAdapter(list[object])
_GROUP_CHAINS: Final = TypeAdapter(dict[str, list[object]])
_DICT_TARGET: Final = TypeAdapter(dict[str, object])
FALLBACK_CHAIN_FIELDS: Final = ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks")


def _fallback_entry_without(
    entry: object, keys: frozenset[str], is_client_format: Callable[[Sequence[object]], bool]
) -> object:
    try:
        chains: Final = _GROUP_CHAINS.validate_python(entry, strict=True)
    except ValidationError:
        return _fallback_target_without(entry, keys, is_client_format)
    return {
        group: [_fallback_target_without(target, keys, is_client_format) for target in targets]
        for group, targets in chains.items()
    }


def _fallback_target_without(
    target: object, keys: frozenset[str], is_client_format: Callable[[Sequence[object]], bool]
) -> object:
    try:
        fields: Final = _DICT_TARGET.validate_python(target, strict=True)
    except ValidationError:
        return target
    return {
        key: fallback_chain_without(value, keys, is_client_format) if key in FALLBACK_CHAIN_FIELDS else value
        for key, value in fields.items()
        if key not in keys
    }


def take_router_state(
    kwargs: MutableMapping[str, object],  # mutable-ok: the provider call's own kwargs, which must not carry the state
) -> bool:
    """Take the router's own state out of a provider call's kwargs and say whether the call belongs to a pooled
    request. A value a caller put under one of the router's names is not the router's, so it stays where it was"""
    owned: Final = request_attempts(kwargs) is not None
    if owned:
        kwargs.pop(ROUTED_ATTEMPTS_KWARG)
    if isinstance(kwargs.get(ROUTING_PASS_KWARG), RoutingPass):
        kwargs.pop(ROUTING_PASS_KWARG)
    return owned


def mark_provider_attempt(exception: BaseException) -> None:
    """Mark an error the provider call itself raised: a failed attempt that reached the provider"""
    setattr(exception, _PROVIDER_ATTEMPT_ATTR, True)


def take_provider_attempt(exception: BaseException) -> bool:
    """Whether the provider call raised ``exception`` since it was last recorded; reading it clears the mark, so a
    reused exception object a local check raises later is not taken for another provider attempt"""
    reached: Final = getattr(exception, _PROVIDER_ATTEMPT_ATTR, False) is True
    if reached:
        setattr(exception, _PROVIDER_ATTEMPT_ATTR, False)
    return reached


@dataclass(frozen=True, slots=True)
class RoutingPass:
    """
    The router's own view of one routing pass, handed to each filter callback under ROUTING_PASS_KWARG so they act
    on it instead of reading router state again: the candidates before the cooldown filter, those offered to the
    callbacks, the pass's one cooldown read and its time, the ids the weighted failover and the retry loop leave out
    after the callbacks, and each provider attempt of the request that failed
    """

    eligible_ids: tuple[str, ...]
    offered_ids: frozenset[str]
    cooldown_ids: frozenset[str]
    cooldown_read_at: float
    excluded_ids: frozenset[str]
    retry_skipped_ids: frozenset[str]
    tried: tuple[TriedAttempt, ...]


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def deployment_id_of(deployment: object) -> str | None:
    model_id: Final = _mapping(_mapping(deployment).get("model_info")).get("id")
    return str(model_id) if model_id is not None else None


def deployment_ids(deployments: Iterable[object]) -> tuple[str, ...]:
    return tuple(model_id for model_id in map(deployment_id_of, deployments) if model_id is not None)


def deployment_id_set(value: object) -> frozenset[str]:
    """The deployment ids an exclusion carries, from any iterable of them; a string is one id, not its letters"""
    if isinstance(value, str):
        return frozenset({value})
    if not isinstance(value, Iterable):
        return frozenset()
    return frozenset(item for item in value if isinstance(item, str))


def build_routing_pass(
    *,
    eligible: Iterable[object],
    offered: Iterable[object],
    cooldown_ids: Iterable[str],
    cooldown_read_at: float,
    excluded: frozenset[str],
    retry_skipped: Iterable[str],
    attempts: RequestAttempts | None,
) -> RoutingPass:
    return RoutingPass(
        eligible_ids=deployment_ids(eligible),
        offered_ids=frozenset(deployment_ids(offered)),
        cooldown_ids=frozenset(cooldown_ids),
        cooldown_read_at=cooldown_read_at,
        excluded_ids=excluded,
        retry_skipped_ids=frozenset(retry_skipped),
        tried=attempts.tried if attempts is not None else (),
    )
