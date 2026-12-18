import hashlib
import json
from collections.abc import AsyncGenerator, Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, suppress
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType, TracebackType
from typing import TYPE_CHECKING, Any, Final, Generic, NamedTuple, TypeVar

import litellm
from litellm._logging import verbose_router_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import get_metadata_variable_name_from_kwargs, safe_deep_copy
from litellm.litellm_core_utils.get_llm_provider_logic import inferred_provider
from litellm.litellm_core_utils.sensitive_data_masker import mask_sensitive_structure
from litellm.router_utils.add_retry_fallback_headers import (
    add_fallback_headers_to_response,
    get_fallback_error_info,
)
from litellm.router_utils.batch_utils import get_router_metadata_variable_name
from litellm.router_utils.cooldown_handlers import (
    _first_present,  # pyright: ignore[reportPrivateUsage] - shared internal helper, used across router_utils
    cast_exception_status_to_int,
    is_advisor_orchestration_failure,
    is_caller_timeout_408,
    set_cooldown_deployments,
)
from litellm.router_utils.router_callbacks.track_deployment_metrics import (
    increment_deployment_failures_for_current_minute,
)
from litellm.types.router import LiteLLMParamsTypedDict, reject_server_owned_wif_params

if TYPE_CHECKING:
    from litellm.router import Router as _Router

    LitellmRouter = _Router
else:
    LitellmRouter = Any

# Status codes a generic API call's caller-supplied resource id can trigger on its own
# (e.g. a nonexistent file/batch/thread id), independent of the selected deployment's health.
_REQUEST_SCOPED_STATUS_CODES: Final = frozenset((404,))
_NO_MODEL_CALL_DETAILS: Final[Mapping[str, object]] = MappingProxyType({})


def _trigger_cooldown_for_failed_deployment(
    litellm_router: LitellmRouter,
    kwargs: Mapping[str, object],
    exception: Exception,
    model_call_details: Mapping[str, object] = _NO_MODEL_CALL_DETAILS,
) -> None:
    """
    Trigger cooldown for a failed fallback deployment.

    In the fallback path the normal failure-callback cooldown is skipped because the
    Logging object sets has_logged_async_failure=True after the first failure and
    blocks all subsequent failure callbacks. This helper ensures every failed
    fallback deployment is evaluated for cooldown regardless.
    """
    try:
        if is_advisor_orchestration_failure(exception):
            verbose_router_logger.debug(
                "Not triggering cooldown for fallback deployment: failure originated "
                "from advisor orchestration, not the selected deployment."
            )
            return

        exception_status: Final[str | int] = getattr(exception, "status_code", "")

        # Generic API calls (files, batches, threads, rerank, ...) take a caller-supplied
        # resource id, so a 404 there usually means "that id doesn't exist" rather than
        # "this deployment is unhealthy". Left unguarded, one bad id would 404 every
        # deployment in the fallback chain and cool all of them down from a single request.
        if (
            kwargs.get("original_generic_function") is not None
            and cast_exception_status_to_int(exception_status) in _REQUEST_SCOPED_STATUS_CODES
        ):
            verbose_router_logger.debug(
                "Not triggering cooldown for fallback deployment: status %s on a generic API "
                "call is caller-attributable, not a deployment health signal.",
                exception_status,
            )
            return

        # The proxy's `x-litellm-timeout` header lets a caller set an arbitrarily short
        # timeout, which litellm.Timeout reports as status 408 regardless of the deployment's
        # actual health. Left unguarded, a caller could force a 408 on every deployment in
        # the fallback chain from a single request with a near-zero timeout.
        if is_caller_timeout_408(
            model_call_details,
            exception_status,
            ended=datetime.now(),  # noqa: DTZ005  # naive to match the logging pipeline's api_call_start_time
        ):
            verbose_router_logger.debug(
                "Not triggering cooldown for fallback deployment: a caller-supplied "
                "x-litellm-timeout caused this 408, not deployment health."
            )
            return

        # Only Router._set_failed_deployment_id_on_exception()'s server-stamped id is
        # trusted here: a metadata-bucket lookup (e.g. "metadata"/"litellm_metadata")
        # can't reliably tell a caller-supplied bucket from a router-authored one
        # without knowing this call's function_name, so a client with permission to
        # set metadata could otherwise get an arbitrary deployment cooled down.
        deployment_id: Final[str | None] = getattr(exception, "failed_deployment_id", None)

        if deployment_id is None:
            verbose_router_logger.debug("Cannot trigger cooldown for fallback: no failed_deployment_id on exception")
            return

        # Priority: deployment config > response header > router default, matching
        # Router.deployment_callback_on_failure's precedence for the primary path.
        deployment_dict: Final = litellm_router.get_model_info(id=deployment_id)
        deployment_cooldown: Final = (
            _first_present(
                deployment_dict.get("model_info"), deployment_dict.get("litellm_params"), key="cooldown_time"
            )
            if deployment_dict is not None
            else None
        )
        exception_headers: Final = litellm.litellm_core_utils.exception_mapping_utils._get_response_headers(
            original_exception=exception
        )
        _get_retry_after: Final = (
            litellm.utils._get_retry_after_from_exception_header  # pyright: ignore[reportPrivateUsage] - as router.py
        )
        header_cooldown: Final = (
            _get_retry_after(response_headers=exception_headers) if exception_headers is not None else None
        )
        time_to_cooldown: Final = (
            deployment_cooldown
            if deployment_cooldown is not None and deployment_cooldown >= 0
            else (
                header_cooldown
                if header_cooldown is not None and header_cooldown >= 0
                else litellm_router.cooldown_time
            )
        )

        increment_deployment_failures_for_current_minute(
            litellm_router_instance=litellm_router,
            deployment_id=deployment_id,
        )
        set_cooldown_deployments(
            litellm_router_instance=litellm_router,
            exception_status=exception_status,
            original_exception=exception,
            deployment=deployment_id,
            time_to_cooldown=time_to_cooldown,
        )

        verbose_router_logger.debug("Triggered cooldown for fallback deployment %s", deployment_id)
    except Exception as e:  # noqa: BLE001 - best-effort cooldown trigger must never break the fallback response itself
        verbose_router_logger.debug("Error triggering cooldown for fallback deployment: %s", e)


def fallback_attempt_key(fallback_target: object) -> str | None:
    """
    Identity of one fallback attempt, so the same attempt is never made twice per request.

    A bare model group name and a `{"model": name}` entry describe the same attempt. An
    entry carrying anything else describes a different one and keeps its own identity: a
    client-side fallback list overrides request params such as `messages`, and the router
    re-targets the group that just failed by attaching `_target_order` to select a different
    order level inside it. A weighted-failover retry gets no key here: run_async_fallback
    tells it apart by identity (RequestRoutingState.is_weighted_retry). The payload is hashed
    rather than kept, so a large `messages` override does not make the request hold a second
    copy of itself.

    Returns None for a shape with no usable identity, which is never skipped.
    """
    if isinstance(fallback_target, str):
        return fallback_target
    if not isinstance(fallback_target, dict):
        return None
    model: Final = fallback_target.get("model")
    if tuple(fallback_target) == ("model",) and isinstance(model, str):
        return model
    serialized: Final = json.dumps(fallback_target, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()


@dataclass(slots=True)
class AttemptedFallbackTargets:
    """
    The fallback attempts a single request has already made.

    One instance is created on the first fallback hop and shared by reference for the rest
    of the walk, so an attempt made in one branch is not repeated in a sibling branch.
    Without it the walk enumerates paths rather than attempts: a fallback graph containing
    a cycle retries one deterministic failure once per path through the cycle, and a
    client-side fallback list is re-walked at every level of the recursion.
    """

    keys: frozenset[str] = frozenset()

    def __contains__(self, key: str) -> bool:
        return key in self.keys

    def record(self, key: str) -> None:
        self.keys = self.keys | frozenset((key,))


def has_unattempted_fallback_target(
    fallback_model_group: Sequence[object] | None, kwargs: Mapping[str, object]
) -> bool:
    """Whether a resolved chain still holds an entry this request has not tried."""
    if fallback_model_group is None:
        return False
    attempted: Final = kwargs.get("attempted_targets")
    if not isinstance(attempted, AttemptedFallbackTargets):
        return True
    return any((key := fallback_attempt_key(target)) is None or key not in attempted for target in fallback_model_group)


def _check_stripped_model_group(model_group: str, fallback_key: str) -> bool:
    """
    Handles wildcard routing scenario

    where fallbacks set like:
    [{"gpt-3.5-turbo": ["claude-3-haiku"]}]

    but model_group is like:
    "openai/gpt-3.5-turbo"

    Returns:
    - True if the stripped model group == fallback_key
    """
    for provider in litellm.provider_list:
        if isinstance(provider, Enum):
            _provider = provider.value
        else:
            _provider = provider
        if model_group.startswith(f"{_provider}/"):
            stripped_model_group = model_group.replace(f"{_provider}/", "")
            if stripped_model_group == fallback_key:
                return True
    return False


def _provider_prefixed_model_group(model_group: str, fallback_keys: Sequence[str]) -> str | None:
    if "/" in model_group or not any(key.endswith(f"/{model_group}") for key in fallback_keys):
        return None
    provider: Final = inferred_provider(model_group)
    return f"{provider}/{model_group}" if provider else None


_ROUTER_METADATA_BUCKETS: Final = ("metadata", "litellm_metadata")


MID_STREAM_FALLBACK_CONTROLS_KEY: Final = "_mid_stream_fallback_controls"
_PER_REQUEST_FALLBACK_CONTROL_KEYS: Final = (
    "fallbacks",
    "context_window_fallbacks",
    "content_policy_fallbacks",
    "num_retries",
    "model_group_retry_policy",
)


@dataclass(frozen=True, slots=True)
class MidStreamFallbackControls:
    """
    The per-request fallback and retry overrides every streaming attempt must see again.

    async_function_with_retries pops them before the attempt function runs, so without this
    carrier a fallback hop's own mid-stream re-entry would fall back to the router-level settings.
    """

    overrides: Mapping[str, object]


_NO_FALLBACK_CONTROLS: Final = MidStreamFallbackControls(MappingProxyType({}))


def per_request_fallback_controls(kwargs: Mapping[str, object]) -> MidStreamFallbackControls:
    return MidStreamFallbackControls(
        MappingProxyType({key: kwargs[key] for key in _PER_REQUEST_FALLBACK_CONTROL_KEYS if key in kwargs})
    )


def mid_stream_fallback_snapshot_kwargs(
    model: str,
    controls: object,
    kwargs: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: the streaming iterators rewrite it in place when they re-enter the chain
    """
    The kwargs a completion attempt's stream re-enters the fallback chain with if it fails.

    async_function_with_retries popped the per-request fallback lists before the attempt ran, so
    the carrier restores them here and rides along into every hop this re-entry opens. A shallow
    copy keeps the metadata buckets shared with the live kwargs, the way the attempt's own
    in-place bucket writes expect.
    """
    hop_controls: Final = controls if isinstance(controls, MidStreamFallbackControls) else _NO_FALLBACK_CONTROLS
    return {
        **kwargs,
        **hop_controls.overrides,
        MID_STREAM_FALLBACK_CONTROLS_KEY: hop_controls,
        "model": model,
    }


def mid_stream_fallback_hop_kwargs(
    model: str,
    original_generic_function: Callable[..., object],
    controls: object,
    kwargs: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: the streaming iterators rewrite it in place when they re-enter the chain
    """
    The kwargs one generic-endpoint streaming attempt re-enters the fallback chain with if its stream fails.

    A shallow copy keeps ``attempted_targets`` shared with the outer chain, so entries this
    request already tried are never retried; the metadata buckets are copied key by key because
    the attempt writes deployment-specific fields into them in place.
    """
    copied_buckets: Final = MappingProxyType(
        {name: safe_deep_copy(kwargs[name]) for name in _ROUTER_METADATA_BUCKETS if isinstance(kwargs.get(name), dict)}
    )
    return {
        **mid_stream_fallback_snapshot_kwargs(model=model, controls=controls, kwargs=kwargs),
        **copied_buckets,
        "original_generic_function": original_generic_function,
    }


_MID_STREAM_RETRY_STRIPPED_KEYS: Final = (*_PER_REQUEST_FALLBACK_CONTROL_KEYS, "original_function")
_MID_STREAM_RETRY_ATTEMPTED_KEY: Final = "attempted_retries"
_MID_STREAM_RETRY_BUDGET_KEY: Final = "max_retries"


def mid_stream_retry_kwargs(
    hop_kwargs: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: unpacked as **kwargs into the attempt function, which pops its controls carrier
    """
    The kwargs a same-group retry re-enters the attempt function with. async_function_with_retries
    pops the per-request controls and the chain's original_function before any attempt runs, and
    the controls carrier the snapshot still holds restores the overrides into the retry's own hop.
    """
    return {key: value for key, value in hop_kwargs.items() if key not in _MID_STREAM_RETRY_STRIPPED_KEYS}


def _request_metadata_bucket(kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    bucket: Final = kwargs.get(get_metadata_variable_name_from_kwargs(kwargs))
    return bucket if isinstance(bucket, Mapping) else None


def attempted_retries_for_request(kwargs: Mapping[str, object]) -> int:
    """How many same-group retries async_function_with_retries, or a mid-stream retry, already spent on this request."""
    bucket: Final = _request_metadata_bucket(kwargs)
    attempted: Final = bucket.get(_MID_STREAM_RETRY_ATTEMPTED_KEY) if bucket is not None else None
    return attempted if type(attempted) is int and attempted > 0 else 0


def committed_retry_budget_for_request(kwargs: Mapping[str, object]) -> int | None:
    """The budget the first retry of this request committed to, kept by every later attempt the way the
    pre-stream retry loop keeps its own; None until a retry has run."""
    if attempted_retries_for_request(kwargs) == 0:
        return None
    bucket: Final = _request_metadata_bucket(kwargs)
    budget: Final = bucket.get(_MID_STREAM_RETRY_BUDGET_KEY) if bucket is not None else None
    return budget if type(budget) is int else None


def record_retry_attempt(kwargs: Mapping[str, object], attempted_retries: int, max_retries: int) -> None:
    """Stamp the attempt about to run the way async_function_with_retries does before each of its retries."""
    bucket: Final = kwargs.get(get_metadata_variable_name_from_kwargs(kwargs))
    if not isinstance(bucket, dict):
        return
    bucket[_MID_STREAM_RETRY_ATTEMPTED_KEY] = attempted_retries
    bucket[_MID_STREAM_RETRY_BUDGET_KEY] = max_retries


def _routed_model_info(kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    bucket: Final = _request_metadata_bucket(kwargs)
    model_info: Final = bucket.get("model_info") if bucket is not None else None
    return model_info if isinstance(model_info, Mapping) else None


class RoutedDeployment(NamedTuple):
    """
    The deployment an attempt picked, written only by Router._update_kwargs_with_deployment. A
    client-credential call gives the attempt a dynamic ``effective_id`` while the deployment it was
    picked from keeps its ``configured_id``; request-local exclusion needs the configured one.
    """

    configured_id: str
    effective_id: str


@dataclass(slots=True)
class RequestRoutingState:
    """
    The router's own routing state for one request: the deployment its current attempt picked and, per model group,
    the deployments weighted failover already excluded there. A deployment id names a deployment, not a model group:
    a wildcard deployment keeps its one id for every model it serves, so a fallback into another group starts with
    none of the first group's exclusions. It lives only in a context variable that the request's fallback wrapper
    scopes (fallback_entry_routing_scope), never in kwargs, so nothing a caller sends, and no hook, strategy or
    callback handed the router's kwargs, can see or steer it. The request's retries, fallback hops and mid-stream
    re-entries share it. It also holds the fallback entry a weighted failover is dispatching, so the dispatcher tells
    that retry apart from any entry naming the same group by identity, never by what the entry carries.
    """

    routed: RoutedDeployment | None = None
    failover_excluded: Mapping[str, frozenset[str]] = field(default_factory=lambda: MappingProxyType({}))
    weighted_retry_entry: Mapping[str, object] | None = None

    def record_pick(self, configured_id: object, effective_id: object) -> None:
        self.routed = (
            RoutedDeployment(configured_id, effective_id)
            if isinstance(configured_id, str) and isinstance(effective_id, str) and configured_id and effective_id
            else None
        )

    def clear_pick(self) -> None:
        self.routed = None

    def failover_excluded_in(self, model_group: str) -> frozenset[str]:
        return self.failover_excluded.get(model_group, frozenset())

    def exclude(self, model_group: str, deployment_ids: frozenset[str]) -> None:
        self.failover_excluded = MappingProxyType(
            {**self.failover_excluded, model_group: self.failover_excluded_in(model_group) | deployment_ids}
        )

    def pin_weighted_retry(self, entry: Mapping[str, object]) -> None:
        self.weighted_retry_entry = entry

    def release_weighted_retry(self, entry: Mapping[str, object]) -> None:
        if self.weighted_retry_entry is entry:
            self.weighted_retry_entry = None

    def is_weighted_retry(self, entry: object) -> bool:
        return self.weighted_retry_entry is not None and entry is self.weighted_retry_entry


@dataclass(frozen=True, slots=True)
class RoutingRecord:
    """
    What one fallback level routed to: the group its picks resolved, after the pre-routing hook, one hop of
    `model_group_alias` and the default fallback model, the hook's tier parameters, the groups whose configured
    fallbacks apply, in order, the name the level was asked for, which a weighted-failover retry names again so the
    retry policy keyed by it still applies, and the name the pick resolved from, which the retry's picks resolve again.
    """

    resolved_group: str
    tier_params: Mapping[str, object] | None
    lookup_groups: tuple[str, ...]
    requested_name: str
    selected_name: str


@dataclass(slots=True)
class RoutingLevel:
    """
    The router's own cell for one fallback level of a request, scoped by its fallback wrapper
    (fallback_entry_routing_scope): the group the wrapper was entered with and the level's routing record. A
    weighted-failover retry's level starts pinned to the record it retries, so its picks reuse that record.
    """

    entry_group: str | None = None
    record: RoutingRecord | None = None
    pinned: bool = False


_REQUEST_ROUTING_STATE: Final = ContextVar[RequestRoutingState | None](
    "litellm_router_request_routing_state", default=None
)
_HOP_ROUTING_STATE: Final = ContextVar[RequestRoutingState | None]("litellm_router_hop_routing_state", default=None)
_ROUTING_LEVEL: Final = ContextVar[RoutingLevel | None]("litellm_router_routing_level", default=None)
_HOP_PINNED_RECORD: Final = ContextVar[RoutingRecord | None]("litellm_router_hop_pinned_record", default=None)
_IN_DEPLOYMENT_FILTER: Final = ContextVar[bool]("litellm_router_in_deployment_filter", default=False)

_T = TypeVar("_T")


@dataclass(slots=True)
class _ContextBinding(Generic[_T]):
    """
    Holds ``variable`` at ``value`` inside the block and gives it back its earlier value on exit. A coroutine the
    GC closes from another context has no earlier value there to give back.
    """

    variable: ContextVar[_T]
    value: _T
    token: Token[_T] | None = None

    def __enter__(self) -> None:
        self.token = self.variable.set(self.value)

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self.token is None:
            return
        with suppress(ValueError):
            self.variable.reset(self.token)


@dataclass(slots=True)
class _ContextBindings:
    """Enters ``bindings`` in order and leaves them in reverse."""

    bindings: tuple[AbstractContextManager[None], ...]

    def __enter__(self) -> None:
        for binding in self.bindings:
            binding.__enter__()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        for binding in reversed(self.bindings):
            binding.__exit__(exc_type, exc, tb)


def request_routing_scope(state: RequestRoutingState | None) -> AbstractContextManager[None]:
    """Runs the router code inside the block as part of the request that owns ``state``."""
    return _ContextBinding(_REQUEST_ROUTING_STATE, state)


def fallback_entry_routing_scope(entry_group: str | None = None) -> AbstractContextManager[None]:
    """
    The scope a fallback wrapper runs its request in: the state the hop or mid-stream re-entry calling it handed
    over, a hand-over this consumes, else a fresh one, and a fallback level of its own, pinned to the record a
    weighted-failover retry handed over. So a new request never shares or replaces another request's state, and no
    level's record becomes another's.
    """
    inherited: Final = _HOP_ROUTING_STATE.get()
    _HOP_ROUTING_STATE.set(None)
    pinned_record: Final = _HOP_PINNED_RECORD.get()
    _HOP_PINNED_RECORD.set(None)
    return _ContextBindings(
        (
            request_routing_scope(inherited if inherited is not None else RequestRoutingState()),
            routing_level_scope(
                RoutingLevel(entry_group=entry_group, record=pinned_record, pinned=pinned_record is not None)
            ),
        )
    )


def hand_over_request_routing_state(pinned_record: RoutingRecord | None = None) -> AbstractContextManager[None]:
    """
    Hands the current request's state, and for a weighted-failover retry the record it reuses, to the fallback
    wrapper call made inside the block, which continues it.
    """
    return _ContextBindings(
        (
            _ContextBinding(_HOP_ROUTING_STATE, _REQUEST_ROUTING_STATE.get()),
            _ContextBinding(_HOP_PINNED_RECORD, pinned_record),
        )
    )


def separate_request_routing_scope() -> AbstractContextManager[None]:
    """
    The scope of a deployment pick made outside the fallback wrappers, which no failover reads: the pick lands in a
    state of its own, never in the state or the fallback level of a request whose hook made the call.
    """
    return _ContextBindings((request_routing_scope(RequestRoutingState()), routing_level_scope(None)))


def current_request_routing_state() -> RequestRoutingState | None:
    return _REQUEST_ROUTING_STATE.get()


def rebind_routing_entry_group(group: str) -> None:
    """A Claude Code subagent's concrete model is remapped to the router its session is bound to; that router's
    fallback chain is the level's, so it becomes the level's entry group."""
    level: Final = _recording_level()
    if level is not None:
        level.entry_group = group


def deployment_filter_scope() -> AbstractContextManager[None]:
    """
    Runs a deployment filter. A pick the filter makes, such as looking up another group, neither writes the level's
    record nor reuses a weighted retry's pinned record.
    """
    return _ContextBinding(_IN_DEPLOYMENT_FILTER, True)


def _recording_level() -> RoutingLevel | None:
    level: Final = _ROUTING_LEVEL.get()
    return None if level is None or level.pinned or _IN_DEPLOYMENT_FILTER.get() else level


def stage_routing_selection(
    requested_name: str, hook_group: str | None, tier_params: Mapping[str, object] | None
) -> None:
    """Start the current level's record for a pick, with what its pre-routing hook returned; a pinned level keeps its."""
    level: Final = _recording_level()
    if level is None:
        return
    level.record = RoutingRecord(
        resolved_group=hook_group or requested_name,
        tier_params=tier_params,
        lookup_groups=(hook_group,) if hook_group else (),
        requested_name=requested_name,
        selected_name=hook_group or requested_name,
    )


def resolve_routing_group(pick_name: str, resolved_group: str) -> None:
    """Finish the current level's record with the group its pick resolved; a pinned level keeps its record."""
    level: Final = _recording_level()
    if level is None:
        return
    staged: Final = level.record
    lookup: Final = (*(staged.lookup_groups if staged else ()), resolved_group, level.entry_group)
    level.record = RoutingRecord(
        resolved_group=resolved_group,
        tier_params=staged.tier_params if staged else None,
        lookup_groups=tuple(dict.fromkeys(group for group in lookup if group)),
        requested_name=staged.requested_name if staged else pick_name,
        selected_name=staged.selected_name if staged else pick_name,
    )


def current_routing_record() -> RoutingRecord | None:
    level: Final = _ROUTING_LEVEL.get()
    return level.record if level is not None else None


def current_routing_group() -> str | None:
    record: Final = current_routing_record()
    return record.resolved_group if record is not None else None


def pinned_routing_record() -> RoutingRecord | None:
    """The record a weighted-failover retry reuses: its picks take it without running the pre-routing hook again."""
    level: Final = _ROUTING_LEVEL.get()
    return level.record if level is not None and level.pinned and not _IN_DEPLOYMENT_FILTER.get() else None


def snapshot_routing_level() -> RoutingLevel | None:
    """A copy of the current fallback level, for a stream to run its steps in."""
    level: Final = _ROUTING_LEVEL.get()
    return RoutingLevel(entry_group=level.entry_group, record=level.record, pinned=level.pinned) if level else None


def routing_level_scope(level: RoutingLevel | None) -> AbstractContextManager[None]:
    """Runs the router code inside the block in the fallback level ``level``."""
    return _ContextBinding(_ROUTING_LEVEL, level)


def _stream_step_scope(state: RequestRoutingState | None, level: RoutingLevel | None) -> AbstractContextManager[None]:
    return _ContextBindings((request_routing_scope(state), routing_level_scope(level)))


async def stream_in_request_routing_scope(
    stream: AsyncGenerator[_T, None], state: RequestRoutingState | None, level: RoutingLevel | None
) -> AsyncGenerator[_T, None]:
    """
    ``stream`` with each of its steps run as part of the request that owns ``state``, in the fallback level
    ``level``. A router stream iterator's generator runs in the context of whatever consumes it, after the request's
    own scope ended, so the router binds the request's state and a copy of its level where it creates the iterator;
    between steps the consumer's context stays as it was.
    """
    try:
        while True:
            with _stream_step_scope(state, level):
                try:
                    item = await anext(stream)
                except StopAsyncIteration:
                    return
            yield item
    finally:
        with _stream_step_scope(state, level):
            await stream.aclose()


def sync_stream_in_request_routing_scope(
    stream: Generator[_T, None, None], state: RequestRoutingState | None, level: RoutingLevel | None
) -> Generator[_T, None, None]:
    """stream_in_request_routing_scope for a sync stream iterator."""
    try:
        while True:
            with _stream_step_scope(state, level):
                try:
                    item = next(stream)
                except StopIteration:
                    return
            yield item
    finally:
        with _stream_step_scope(state, level):
            stream.close()


def record_routed_deployment(configured_id: object, effective_id: object) -> None:
    state: Final = _REQUEST_ROUTING_STATE.get()
    if state is not None:
        state.record_pick(configured_id, effective_id)


def clear_routed_deployment() -> None:
    state: Final = _REQUEST_ROUTING_STATE.get()
    if state is not None:
        state.clear_pick()


def _routed_deployment() -> RoutedDeployment | None:
    state: Final = _REQUEST_ROUTING_STATE.get()
    return state.routed if state is not None else None


def routed_deployment_id() -> str | None:
    routed: Final = _routed_deployment()
    return routed.effective_id if routed is not None else None


def routed_configured_deployment_id() -> str | None:
    routed: Final = _routed_deployment()
    return routed.configured_id if routed is not None else None


def carry_over_routed_deployment(live_kwargs: Mapping[str, object], snapshot: Mapping[str, object]) -> None:
    """
    Make the snapshot's metadata bucket, taken before routing, carry the model_info of the deployment this
    attempt picked, or none when it picked none: the hop a later failure opens reads it as the deployment that
    just failed. The pick itself needs no copy, because the request's routing state holds it.
    """
    snapshot_bucket: Final = snapshot.get(get_metadata_variable_name_from_kwargs(snapshot))
    if not isinstance(snapshot_bucket, dict):
        return
    model_info: Final = _routed_model_info(live_kwargs)
    if _routed_deployment() is None or model_info is None:
        snapshot_bucket.pop("model_info", None)
        return
    snapshot_bucket["model_info"] = dict(model_info)


DISABLE_FALLBACKS_METADATA_KEY: Final = "_disable_fallbacks"


def record_disable_fallbacks(request_kwargs: Mapping[str, object] | None, disabled: bool) -> None:
    """
    Write-or-clear the request's disable_fallbacks verdict into the router-internal metadata
    bucket. The wrapper pops the raw kwarg before any downstream frame runs, so the refusal
    gate (which decides whether to convert a refusal into a recoverable error) needs this
    carrier to know recovery is impossible.
    """
    from litellm.litellm_core_utils.core_helpers import get_metadata_variable_name_from_kwargs

    if request_kwargs is None:
        return
    bucket: Final = request_kwargs.get(get_metadata_variable_name_from_kwargs(request_kwargs))
    if not isinstance(bucket, dict):
        return
    if disabled:
        bucket[DISABLE_FALLBACKS_METADATA_KEY] = True
    else:
        bucket.pop(DISABLE_FALLBACKS_METADATA_KEY, None)


def fallbacks_disabled_for_request(kwargs: Mapping[str, object]) -> bool:
    """True when this request opted out of fallbacks, read from the raw kwarg (pre-pop
    snapshots keep it) or the router-internal bucket the wrapper stamps after popping it."""
    if kwargs.get("disable_fallbacks") is True:
        return True
    buckets: Final = (kwargs.get(name) for name in _ROUTER_METADATA_BUCKETS)
    return any(isinstance(bucket, dict) and bucket.get(DISABLE_FALLBACKS_METADATA_KEY) is True for bucket in buckets)


def fallback_lookup_groups(kwargs: Mapping[str, object], model_group: str | None) -> tuple[str, ...]:
    """
    Ordered keys for resolving a fallback chain: the current level's routing record (the tier a pre-routing hook
    selected, the group the pick resolved, the group the fallback wrapper was entered with), else the wrapper's entry
    group, then the requested group, then the group the request was originally for. The entry group differs when
    Claude Code session affinity remaps a subagent's concrete model to its bound router. The original group differs
    on a fallback hop that fails after `run_async_fallback` already returned its stream: the hop has no chain of its
    own, so it resumes the original group's chain, and `attempted_targets` keeps the entries already tried from being
    repeated. The caller's metadata `model_group` is written for logging and never read here.
    """
    level: Final = _ROUTING_LEVEL.get()
    record: Final = level.record if level is not None else None
    record_groups: Final = record.lookup_groups if record is not None else ()
    entry_group: Final = level.entry_group if level is not None else None
    metadata: Final = kwargs.get(get_metadata_variable_name_from_kwargs(kwargs))
    original_group_value: Final = metadata.get("original_model_group") if isinstance(metadata, Mapping) else None
    original_group: Final = original_group_value if isinstance(original_group_value, str) else None
    ordered: Final = (*record_groups, entry_group, model_group, original_group)
    return tuple(dict.fromkeys(group for group in ordered if group))


def _resolved_a_specific_chain(
    fallbacks: list[Any],  # mutable-ok: mirrors get_fallback_model_group's contract
    result: tuple[list[str] | None, int | None],  # mutable-ok: mirrors get_fallback_model_group's contract
) -> bool:
    resolved, generic_idx = result
    if resolved is None:
        return False
    return generic_idx is None or resolved is not fallbacks[generic_idx]["*"]


def get_fallback_model_group_for_lookup_groups(
    fallbacks: list[Any],  # mutable-ok: mirrors get_fallback_model_group's contract
    lookup_groups: tuple[str, ...],
) -> tuple[list[str] | None, int | None]:  # mutable-ok: mirrors get_fallback_model_group's contract
    """
    First lookup group with a specifically-keyed chain wins; the generic "*" chain applies
    only after every group missed, so a catch-all cannot shadow a later group's own chain.
    """
    results: Final = tuple(get_fallback_model_group(fallbacks=fallbacks, model_group=group) for group in lookup_groups)
    specific: Final = next((result for result in results if _resolved_a_specific_chain(fallbacks, result)), None)
    if specific is not None:
        return specific
    return next((result for result in results if result[0] is not None), (None, None))


def get_fallback_model_group(fallbacks: list[Any], model_group: str) -> tuple[list[str] | None, int | None]:
    """
    Returns:
    - fallback_model_group: List[str] of fallback model groups. example: ["gpt-4", "gpt-3.5-turbo"]
    - generic_fallback_idx: int of the index of the generic fallback in the fallbacks list.

    Checks:
    - exact match
    - stripped model group match
    - provider-prefixed model group match
    - generic fallback
    """
    generic_fallback_idx: int | None = None
    stripped_model_fallback: list[str] | None = None
    fallback_model_group: list[str] | None = None
    fallback_keys: Final = tuple(next(iter(item)) for item in fallbacks if isinstance(item, dict) and item)
    prefixed_model_group: Final = _provider_prefixed_model_group(model_group, fallback_keys)
    ## check for specific model group-specific fallbacks
    for idx, item in enumerate(fallbacks):
        if isinstance(item, dict):
            fallback_key = next(iter(item))
            if fallback_key == model_group:  # check exact match
                fallback_model_group = item[model_group]
                break
            elif fallback_key == prefixed_model_group or _check_stripped_model_group(
                model_group=model_group, fallback_key=fallback_key
            ):  # check generic fallback
                stripped_model_fallback = item[fallback_key]
            elif fallback_key == "*":  # check generic fallback
                generic_fallback_idx = idx
        elif isinstance(item, str):
            fallback_model_group = [item]
    ## if none, check for generic fallback
    if fallback_model_group is None:
        if stripped_model_fallback is not None:
            fallback_model_group = stripped_model_fallback
        elif generic_fallback_idx is not None:
            fallback_model_group = fallbacks[generic_fallback_idx]["*"]

    return fallback_model_group, generic_fallback_idx


PROVIDER_SCOPED_RESOURCE_KEYS: Final = ("input_file_id", "training_file", "batch_id", "file_id", "fine_tuning_job_id")
PROVIDER_SCOPED_RESOURCE_FUNCTION_NAMES: Final = frozenset(
    {
        "_acreate_batch",
        "_acancel_batch",
        "acreate_fine_tuning_job",
        "acancel_fine_tuning_job",
        "aretrieve_fine_tuning_job",
        "afile_content",
        "afile_delete",
    }
)
PROVIDER_SCOPED_CREATION_FUNCTION_NAMES: Final = frozenset({"_acreate_file"})


def _get_fallback_target_model_group(fallback_entry: str | Mapping[str, object]) -> str | None:
    if isinstance(fallback_entry, str):
        return fallback_entry
    target: Final = fallback_entry.get("model")
    return target if isinstance(target, str) else None


async def _is_fallback_target_authorized(
    litellm_router: LitellmRouter,
    fallback_entry: str | Mapping[str, object],
    original_model_group: str,
    kwargs: Mapping[str, object],
) -> bool:
    access_check: Final = litellm_router.fallback_access_check
    target: Final = _get_fallback_target_model_group(fallback_entry)
    if access_check is None or target is None or target == original_model_group or target == current_routing_group():
        return True
    if await access_check(model=target, request_kwargs=kwargs, llm_router=litellm_router):
        return True
    verbose_router_logger.info(
        "Skipping fallback to model_group = %s: caller is not authorized to call it",
        mask_sensitive_structure(fallback_entry),
    )
    return False


async def _is_fallback_target_within_budget(
    litellm_router: LitellmRouter,
    fallback_entry: str | Mapping[str, object],
    original_model_group: str,
    kwargs: Mapping[str, object],
) -> bool:
    budget_check: Final = litellm_router.fallback_budget_check
    target: Final = _get_fallback_target_model_group(fallback_entry)
    if budget_check is None or target is None or target == original_model_group:
        return True
    if await budget_check(model=target, request_kwargs=kwargs, llm_router=litellm_router):
        return True
    verbose_router_logger.info(
        "Skipping fallback to model_group = %s: caller is over budget",
        mask_sensitive_structure(fallback_entry),
    )
    return False


def references_provider_scoped_resource(kwargs: Mapping[str, object]) -> bool:
    """
    True when a file, batch, or fine-tuning job operation names an id that only exists
    under one provider's credentials.

    Each of those ids lives in the account of the deployment that issued it. Handing it to
    a different model group asks a provider about an id it never issued, which costs an
    extra round trip that can only answer not-found. Generic calls dispatched through
    `Router._ageneric_api_call_with_fallbacks` carry the real handler in
    `original_generic_function`, so both slots are checked. Gating on the handler name
    keeps completion-style requests eligible for cross-group fallback even when a caller
    passes a stray extra body field that happens to share one of these key names.
    """
    handler_names: Final = tuple(
        getattr(kwargs.get(function_key), "__name__", None)
        for function_key in ("original_function", "original_generic_function")
    )
    if all(name not in PROVIDER_SCOPED_RESOURCE_FUNCTION_NAMES for name in handler_names):
        return False
    return any(kwargs.get(key) for key in PROVIDER_SCOPED_RESOURCE_KEYS)


def creates_provider_scoped_resource(kwargs: Mapping[str, object]) -> bool:
    """
    True when the request creates a resource that will live under one provider's credentials.

    A file uploaded for batches or fine-tuning is stored in the account of the deployment
    that handled it, and its id is only usable against the model group the caller named.
    Letting the upload fall back to a different model group silently stores the file with
    the wrong provider, and every later use of the returned id fails.
    """
    return getattr(kwargs.get("original_function"), "__name__", None) in PROVIDER_SCOPED_CREATION_FUNCTION_NAMES


async def run_async_fallback(
    *args: object,
    litellm_router: LitellmRouter,
    fallback_model_group: list[str],
    original_model_group: str,
    original_exception: Exception,
    max_fallbacks: int,
    fallback_depth: int,
    include_fallback_errors: bool = False,
    **kwargs,
) -> Any:
    """
    Loops through all the fallback model groups and calls kwargs["original_function"] with the arguments and keyword arguments provided.

    If the call is successful, it logs the success and returns the response.
    If the call fails, it logs the failure and continues to the next fallback model group.
    If all fallback model groups fail, it raises the most recent exception.

    Args:
        litellm_router: The litellm router instance.
        *args: Positional arguments.
        fallback_model_group: List[str] of fallback model groups. example: ["gpt-4", "gpt-3.5-turbo"]
        original_model_group: The original model group. example: "gpt-3.5-turbo"
        original_exception: The original exception.
        **kwargs: Keyword arguments. `attempted_targets` carries the fallback attempts
            already made for this request, created on the first hop and shared by reference
            for the rest of the walk. A target already in it is skipped, so neither a
            fallback graph that loops back on itself nor a client-side fallback list
            re-walked at each level can repeat an attempt that has already failed. Identity
            comes from `fallback_attempt_key`, so an entry that overrides request params or
            re-targets the failed group with a different deployment selection stays distinct
            from a bare name.

    Returns:
        The response from the successful fallback model group.
    Raises:
        The most recent exception if all fallback model groups fail.
    """

    ### BASE CASE ### MAX FALLBACK DEPTH REACHED
    if fallback_depth >= max_fallbacks:
        raise original_exception

    error_from_fallbacks = original_exception
    fallback_errors = (get_fallback_error_info(original_exception),)
    metadata_variable_name: Final = get_router_metadata_variable_name(
        function_name=getattr(kwargs.get("original_function"), "__name__", None)
    )
    same_model_group_only: Final = references_provider_scoped_resource(kwargs) or creates_provider_scoped_resource(
        kwargs
    )
    # Read out of kwargs and narrowed here rather than declared as a parameter: every caller
    # reaches this function by spreading a loosely-typed kwargs dict, so a declared parameter
    # would carry an annotation that no call site can actually be checked against.
    carried_targets: Final = kwargs.get("attempted_targets")
    attempted: Final = (
        carried_targets if isinstance(carried_targets, AttemptedFallbackTargets) else AttemptedFallbackTargets()
    )
    failed_model_group: Final = current_routing_group() or original_model_group
    attempted.record(failed_model_group)
    routing_state: Final = _REQUEST_ROUTING_STATE.get()

    # A dict target is merged straight into kwargs below, and kwargs win over the deployment's own
    # params, so a stored key/team/global fallback could otherwise set a federation field that the
    # request itself is forbidden to carry. Checked here rather than at the merge: inside the loop
    # the refusal would be caught as a per-target failure and quietly skipped to the next one.
    for target in fallback_model_group:
        if isinstance(target, dict):
            reject_server_owned_wif_params(target)

    for mg in fallback_model_group:
        if mg == failed_model_group:
            continue
        weighted_retry = routing_state is not None and routing_state.is_weighted_retry(mg)
        if same_model_group_only and _get_fallback_target_model_group(mg) != original_model_group:
            verbose_router_logger.info(
                "Skipping fallback to model_group = %s: request names a resource owned by model_group = %s",
                mask_sensitive_structure(mg),
                original_model_group,
            )
            continue
        if not await _is_fallback_target_authorized(litellm_router, mg, original_model_group, kwargs):
            continue
        if not await _is_fallback_target_within_budget(litellm_router, mg, original_model_group, kwargs):
            continue
        attempt_key = None if weighted_retry else fallback_attempt_key(mg)
        if attempt_key is not None:
            if attempt_key in attempted:
                verbose_router_logger.info(
                    "Skipping fallback to model_group = %s, already attempted for this request",
                    mask_sensitive_structure(mg),
                )
                continue
            attempted.record(attempt_key)
        try:
            # LOGGING
            kwargs = litellm_router.log_retry(kwargs=kwargs, e=original_exception)
            verbose_router_logger.info("Falling back to model_group = %s", mask_sensitive_structure(mg))
            kwargs.pop("_target_order", None)
            kwargs.pop("_excluded_deployment_ids", None)
            if isinstance(mg, str):
                kwargs["model"] = mg
            elif isinstance(mg, dict):
                kwargs.update(mg)
            fallback_depth = fallback_depth + 1
            _hop_metadata = dict(kwargs.get(metadata_variable_name) or {})
            _original_model_group_stamp = _hop_metadata.pop("original_model_group", original_model_group)
            _hop_metadata.pop("model_group", None)
            _hop_metadata.pop("attempted_fallbacks", None)
            _hop_metadata["original_model_group"] = _original_model_group_stamp
            _hop_metadata["model_group"] = kwargs.get("model", None)
            _hop_metadata["attempted_fallbacks"] = fallback_depth
            kwargs[metadata_variable_name] = _hop_metadata
            kwargs["fallback_depth"] = fallback_depth
            kwargs["max_fallbacks"] = max_fallbacks
            kwargs["attempted_targets"] = attempted
            if include_fallback_errors:
                kwargs["include_fallback_errors"] = include_fallback_errors
            with hand_over_request_routing_state(current_routing_record() if weighted_retry else None):
                response = await litellm_router.async_function_with_fallbacks(*args, **kwargs)
            verbose_router_logger.info("Successful fallback b/w models.")
            response = add_fallback_headers_to_response(
                response=response,
                attempted_fallbacks=fallback_depth,
                fallback_errors=(list(fallback_errors) if include_fallback_errors else None),
            )
            # callback for successfull_fallback_event():
            await log_success_fallback_event(
                original_model_group=original_model_group,
                kwargs=kwargs,
                original_exception=original_exception,
            )
            return response
        except Exception as e:
            error_from_fallbacks = e
            fallback_errors = fallback_errors + (get_fallback_error_info(e),)
            await log_failure_fallback_event(
                original_model_group=original_model_group,
                kwargs=kwargs,
                original_exception=original_exception,
            )
            logging_obj = kwargs.get("litellm_logging_obj")
            if logging_obj is not None and logging_obj.model_call_details.get("has_logged_async_failure", False):
                _trigger_cooldown_for_failed_deployment(
                    litellm_router=litellm_router,
                    kwargs=kwargs,
                    exception=e,
                    model_call_details=logging_obj.model_call_details,
                )
    raise error_from_fallbacks


async def log_success_fallback_event(original_model_group: str, kwargs: dict, original_exception: Exception):
    """
    Log a successful fallback event to all registered callbacks.

    Uses LoggingCallbackManager.get_custom_loggers_for_type() to get deduplicated
    CustomLogger instances from all callback lists.

    Args:
        original_model_group (str): The original model group before fallback.
        kwargs (dict): kwargs for the request

    Note:
        Errors during logging are caught and reported but do not interrupt the process.
    """
    # Get deduplicated CustomLogger instances from all callback lists
    custom_loggers: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(CustomLogger)

    for _callback_custom_logger in custom_loggers:
        try:
            await _callback_custom_logger.log_success_fallback_event(
                original_model_group=original_model_group,
                kwargs=kwargs,
                original_exception=original_exception,
            )
        except Exception as e:
            verbose_router_logger.error("Error in log_success_fallback_event: %s", e)


async def log_failure_fallback_event(original_model_group: str, kwargs: dict, original_exception: Exception):
    """
    Log a failed fallback event to all registered callbacks.

    Uses LoggingCallbackManager.get_custom_loggers_for_type() to get deduplicated
    CustomLogger instances from all callback lists.

    Args:
        original_model_group (str): The original model group before fallback.
        kwargs (dict): kwargs for the request

    Note:
        Errors during logging are caught and reported but do not interrupt the process.
    """
    # Get deduplicated CustomLogger instances from all callback lists
    custom_loggers: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(CustomLogger)

    for _callback_custom_logger in custom_loggers:
        try:
            await _callback_custom_logger.log_failure_fallback_event(
                original_model_group=original_model_group,
                kwargs=kwargs,
                original_exception=original_exception,
            )
        except Exception as e:
            verbose_router_logger.error("Error in log_failure_fallback_event: %s", e)


def check_non_standard_fallback_format(fallbacks: Sequence[object] | None) -> bool:
    """
    Checks if the fallbacks list is a list of strings or a list of dictionaries.

    If
    - List[str]: e.g. ["claude-3-haiku", "openai/o-1"]
    - List[Dict[<LiteLLMParamsTypedDict>, Any]]: e.g. [{"model": "claude-3-haiku", "messages": [{"role": "user", "content": "Hey, how's it going?"}]}]

    If [{"gpt-3.5-turbo": ["claude-3-haiku"]}] then standard format.
    """
    if fallbacks is None or not isinstance(fallbacks, list) or len(fallbacks) == 0:
        return False
    if all(isinstance(item, str) for item in fallbacks):
        return True
    dict_entries: Final = tuple(item for item in fallbacks if isinstance(item, dict))
    if len(dict_entries) == len(fallbacks):
        for item in dict_entries:
            for key in LiteLLMParamsTypedDict.__annotations__:
                if key in item:
                    # If the value is a list, it's likely a standard fallback model group mapping
                    # (e.g. {"model": ["backup"]}) rather than a parameter override.
                    if not isinstance(item[key], list):
                        return True

    return False


_check_non_standard_fallback_format = check_non_standard_fallback_format


def run_non_standard_fallback_format(fallbacks: Sequence[str] | Sequence[Mapping[str, object]], model_group: str):
    pass
