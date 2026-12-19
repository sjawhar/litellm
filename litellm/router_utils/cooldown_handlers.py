"""
Router cooldown handlers
- _set_cooldown_deployments: puts a deployment in the cooldown list
- get_cooldown_deployments: returns the list of deployments in the cooldown list
- async_get_cooldown_deployments: ASYNC: returns the list of deployments in the cooldown list

"""

import asyncio
import math
from collections.abc import Awaitable, Callable, Collection, Coroutine, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

import litellm
from litellm._internal_context import service_target
from litellm._logging import verbose_router_logger
from litellm.caching.dual_cache import DualCache
from litellm.constants import (
    DEFAULT_COOLDOWN_TIME_SECONDS,
    DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS,
    DEFAULT_FAILURE_THRESHOLD_PERCENT,
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    SINGLE_DEPLOYMENT_TRAFFIC_FAILURE_THRESHOLD,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, get_metadata_variable_name_from_kwargs
from litellm.router_utils.cooldown_cache import (
    ROUTER_COOLDOWNS_TARGET,
    CooldownCacheValue,
    CooldownId,
    ModelCooldownId,
    cooldown_owner,
    soonest_retry,
)
from litellm.router_utils.cooldown_callbacks import router_cooldown_event_callback
from litellm.types.router import RouterRateLimitError
from litellm.types.utils import BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN

from .router_callbacks.track_deployment_metrics import (
    get_deployment_failures_for_current_minute,
    get_deployment_successes_for_current_minute,
)

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    from litellm.router import Router as _Router

    LitellmRouter = _Router
    Span = _Span | Any
else:
    LitellmRouter = Any
    Span = Any

_ADVISOR_ORCHESTRATION_FAILURE_ATTR: Final = "_litellm_advisor_orchestration_failure"
_FAILURE_COUNT_LOCK: Final = Lock()


def claim_deployment_failure_count(
    exception: object, router_owner_token: str, deployment_identity: object = None
) -> bool:
    """Claim the one-per-failure count for (this exception, this owning Router, this deployment identity).

    The key tuple is ``(router_owner_token, deployment_identity)`` stored in the set
    ``exception._litellm_router_failure_counted_by``. ``deployment_identity`` is the deployment id for the
    deployment-scoped count; a model-scoped consumer (wildcard) passes its model id as a distinct identity,
    so it gets its own bucket in the same set rather than a second dedup layer, counted once by the owning
    Router."""
    if not isinstance(exception, BaseException):
        return True
    key: Final = (router_owner_token, deployment_identity)
    with _FAILURE_COUNT_LOCK:
        claimed: Final = getattr(exception, "_litellm_router_failure_counted_by", frozenset())
        if key in claimed:
            return False
        setattr(exception, "_litellm_router_failure_counted_by", claimed | {key})  # noqa: B010  # one count per (owner, deployment identity)
        return True


def mark_advisor_orchestration_failure(exception: BaseException) -> None:
    """Tag an exception as originating from advisor orchestration rather than the
    health of the router-selected deployment.

    Advisor orchestration failures (an advisor sub-call that targets different
    provider/credentials, or the orchestration loop exceeding max_uses) are not
    caused by the selected deployment, so they must not be attributed to (and
    cool down) that otherwise-healthy deployment. The exception object is tagged
    rather than wrapped so its type is preserved and the router's retry/fallback
    classification and the client-facing error are unchanged.
    """
    setattr(exception, _ADVISOR_ORCHESTRATION_FAILURE_ATTR, True)


def is_advisor_orchestration_failure(exception: BaseException | None) -> bool:
    """Whether ``exception`` was tagged by ``mark_advisor_orchestration_failure``."""
    return bool(getattr(exception, _ADVISOR_ORCHESTRATION_FAILURE_ATTR, False))


def is_background_response_cost_poll_not_found(exception: Exception, litellm_params: Mapping[str, object]) -> bool:
    """Whether a background response cost poll failed with a provider 404."""
    return getattr(exception, "status_code", None) == 404 and any(
        isinstance(candidate, Mapping)
        and candidate.get(INTERNAL_CALL_ORIGIN_METADATA_KEY) == BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN
        for candidate in (litellm_params.get("metadata"), litellm_params.get("litellm_metadata"))
    )


_EXCEPTION_POLICY_FIELDS: Final[tuple[tuple[type, str], ...]] = (
    # ContentPolicyViolationError subclasses BadRequestError, so it must be checked first.
    (litellm.ContentPolicyViolationError, "ContentPolicyViolationErrorAllowedFails"),
    (litellm.BadRequestError, "BadRequestErrorAllowedFails"),
    (litellm.AuthenticationError, "AuthenticationErrorAllowedFails"),
    (litellm.Timeout, "TimeoutErrorAllowedFails"),
    (litellm.RateLimitError, "RateLimitErrorAllowedFails"),
    (litellm.InternalServerError, "InternalServerErrorAllowedFails"),
    (litellm.ServiceUnavailableError, "ServiceUnavailableErrorAllowedFails"),
    (litellm.BadGatewayError, "BadGatewayErrorAllowedFails"),
    (litellm.NotFoundError, "NotFoundErrorAllowedFails"),
)


def _first_present(*sources: Mapping[str, Any] | None, key: str) -> int | float | None:
    """Return *key* from the first source mapping where it's set, so callers can
    support a setting living in more than one deployment config location. Sources
    are checked in order from most to least specific to that setting."""
    for source in sources:
        if source is None:
            continue
        value = source.get(key)
        if value is not None:
            return value
    return None


def _get_deployment_cooldown_policy(
    litellm_router_instance: LitellmRouter,
    deployment: str,
) -> tuple[Mapping[str, int] | None, int | None]:
    """Return (allowed_fails_policy, allowed_fails) from deployment model_info, or (None, None).

    `model_info` is the only supported location for these two fields (unlike
    `cooldown_time`, they have no pre-existing `litellm_params` precedent): `litellm_params`
    gets copied wholesale into the actual provider call kwargs (see e.g.
    Router._image_generation's `data = deployment["litellm_params"].copy()`), so a new
    field placed there would leak into the outgoing LLM request instead of staying
    router-internal.
    """
    dep: Final = litellm_router_instance.get_model_info(id=deployment)
    if dep is None:
        return None, None
    mi: Final[Mapping[str, Any]] = dep.get("model_info") or MappingProxyType({})
    raw: Final = mi.get("allowed_fails_policy")
    policy: Final[Mapping[str, int] | None] = raw if isinstance(raw, dict) else None
    allowed: Final[int | None] = mi.get("allowed_fails")
    return policy, allowed


def _resolve_allowed_fails_from_policy(
    policy: Mapping[str, int] | None,
    exception: Exception,
) -> int | None:
    """Match *exception* against *policy* and return the configured allowed-fail count, or None."""
    if policy is None:
        return None
    for exc_type, field in _EXCEPTION_POLICY_FIELDS:
        if isinstance(exception, exc_type):
            value = policy.get(field)
            if value is not None:
                return value
    return None


def _should_cooldown_based_on_deployment_policy(
    litellm_router_instance: LitellmRouter,
    deployment: str,
    original_exception: Exception,
    dep_policy: Mapping[str, int] | None,
    dep_allowed_fails: int | None,
    is_single_deployment_model_group: bool,
) -> bool:
    """Resolve deployment-level allowed-fails and delegate to the shared counting logic.

    When the deployment's policy doesn't cover *original_exception*'s type and no
    deployment-wide `allowed_fails` is set either, defer to router-level behavior
    instead of forcing an immediate cooldown.

    A generic, deployment-wide `allowed_fails` predates this feature's per-exception-type
    policy and is a much less deliberate opt-in, so on a single-deployment model group it
    still defers to the "avoid cooldowns on single deployment model groups" safety net
    (see `_should_cooldown_deployment`'s BASE CASE) rather than silently disabling it. An
    explicit, named-exception-type `allowed_fails_policy` entry is unambiguous enough to
    override that safety net, matching `_has_explicit_allowed_fails_policy_for_exception`.
    """
    allowed_fails_from_policy: Final = _resolve_allowed_fails_from_policy(dep_policy, original_exception)
    if allowed_fails_from_policy is None and dep_allowed_fails is not None and is_single_deployment_model_group:
        return False

    allowed_fails_override: Final[int | None] = (
        allowed_fails_from_policy if allowed_fails_from_policy is not None else dep_allowed_fails
    )
    cache_key_suffix: Final[str | None] = (
        type(original_exception).__name__
        if allowed_fails_from_policy is not None
        else ("generic" if dep_allowed_fails is not None else None)
    )

    dep: Final = litellm_router_instance.get_model_info(id=deployment)
    cooldown_time_override: Final = (
        _first_present(dep.get("model_info"), dep.get("litellm_params"), key="cooldown_time")
        if dep is not None
        else None
    )

    return should_cooldown_based_on_allowed_fails_policy(
        litellm_router_instance=litellm_router_instance,
        deployment=deployment,
        original_exception=original_exception,
        allowed_fails_override=allowed_fails_override,
        cooldown_time_override=cooldown_time_override,
        cache_key_suffix=cache_key_suffix,
    )


def _has_explicit_allowed_fails_policy_for_exception(
    litellm_router_instance: LitellmRouter,
    deployment: str | None,
    original_exception: Exception,
) -> bool:
    """True if this deployment has an explicit, deployment-level allowed_fails_policy
    entry matching *original_exception*'s type.

    `_is_cooldown_required` skips cooldown evaluation for most 4XX errors (BadRequestError,
    ContentPolicyViolationError) by default, since a generic client error is usually not the
    deployment's fault. A deployment-level allowed_fails_policy entry naming that exact
    exception type is this PR's own per-deployment opt-in, so it overrides that default.

    Deliberately scoped to the deployment level only, and to the named-exception-type
    policy dict rather than a plain `allowed_fails` integer: a pre-existing router-wide
    `allowed_fails_policy` (or a deployment's generic `allowed_fails`) predates this
    feature and must keep its existing behavior for 4XX types `_is_cooldown_required`
    already excludes, rather than silently start cooling down deployments whose configs
    never opted into this specific override.
    """
    if deployment is None:
        return False
    dep_policy, _ = _get_deployment_cooldown_policy(litellm_router_instance, deployment)
    return _resolve_allowed_fails_from_policy(dep_policy, original_exception) is not None


def _is_cooldown_required(
    litellm_router_instance: LitellmRouter,
    model_id: str,
    exception_status: str | int,
    exception_str: str | None = None,
) -> bool:
    """
    A function to determine if a cooldown is required based on the exception status.

    Parameters:
        model_id (str) The id of the model in the model list
        exception_status (Union[str, int]): The status of the exception.

    Returns:
        bool: True if a cooldown is required, False otherwise.
    """
    try:
        ignored_strings: Final = ["APIConnectionError"]
        if exception_str is not None:  # don't cooldown on litellm api connection errors errors
            for ignored_string in ignored_strings:
                if ignored_string in exception_str:
                    return False

        if isinstance(exception_status, str):
            if len(exception_status) == 0:
                return False
            exception_status = int(exception_status)

        if exception_status >= 400 and exception_status < 500:
            if exception_status == 429:
                # Cool down 429 Rate Limit Errors
                return True

            elif exception_status in (401, 402, 408, 404):
                return True

            else:
                # Do NOT cool down all other 4XX Errors
                return False

        else:
            # should cool down for all other errors
            return True

    except Exception:
        # Catch all - if any exceptions default to cooling down
        return True


@dataclass(frozen=True, slots=True)
class Attempt:
    """One routed attempt: the deployment the router sent a request to, and the model it asked that deployment for."""

    deployment_id: str
    served_model: str


def attempt_of(deployment: object) -> Attempt | None:
    """The attempt the router makes when it sends a request to `deployment`, a routed copy: its model_info.id names
    the deployment, and its litellm_params.model is the model the request asks upstream for, a wildcard template
    already resolved for the request."""
    entry: Final = as_str_mapping(deployment)
    model_info: Final = None if entry is None else as_str_mapping(entry.get("model_info"))
    litellm_params: Final = None if entry is None else as_str_mapping(entry.get("litellm_params"))
    deployment_id: Final = None if model_info is None else model_info.get("id")
    served_model: Final = None if litellm_params is None else litellm_params.get("model")
    if deployment_id is None or not isinstance(served_model, str):
        return None
    return Attempt(str(deployment_id), served_model)


def has_wildcard_template(litellm_router_instance: LitellmRouter, deployment_id: str) -> bool:
    """Whether the deployment registered now under `deployment_id` has a wildcard upstream template, so it serves
    every model the template matches."""
    registered: Final = as_str_mapping(litellm_router_instance.get_model_info(id=deployment_id))
    litellm_params: Final = None if registered is None else as_str_mapping(registered.get("litellm_params"))
    template: Final = None if litellm_params is None else litellm_params.get("model")
    return isinstance(template, str) and "*" in template


def cooldown_scope(litellm_router_instance: LitellmRouter, deployment_id: str, served_model: str | None) -> CooldownId:
    """What a failure of `deployment_id` serving `served_model` cools: that one model, when the deployment has a
    wildcard upstream template and `served_model` is a model it resolved to, otherwise the whole deployment."""
    if served_model is None or "*" in served_model or not has_wildcard_template(litellm_router_instance, deployment_id):
        return deployment_id
    return ModelCooldownId(deployment_id, served_model)


def _should_run_cooldown_logic(
    litellm_router_instance: LitellmRouter,
    deployment: str | None,
    exception_status: str | int,
    original_exception: Exception,
    time_to_cooldown: float | None = None,
    scope: CooldownId | None = None,
) -> bool:
    """
    Helper that decides if cooldown logic should be run
    Returns False if cooldown logic should not be run

    Does not run cooldown logic when:
    - router.disable_cooldowns is True
    - deployment is None
    - _is_cooldown_required() returns False
    - the cooldown `scope` covers the whole deployment and the deployment has a wildcard upstream template, so it
      would cover every model the deployment serves
    - exception_status is not one that should be immediately retried (e.g. 401)
    """
    if deployment is None or litellm_router_instance.get_model_group(id=deployment) is None:
        verbose_router_logger.debug(
            "Should Not Run Cooldown Logic: deployment id is none or model group can't be found."
        )
        return False

    #########################################################
    # If time_to_cooldown is 0 or 0.0000000, don't run cooldown logic
    #########################################################
    if time_to_cooldown is not None and math.isclose(a=time_to_cooldown, b=0.0, abs_tol=1e-9):
        verbose_router_logger.debug("Should Not Run Cooldown Logic: time_to_cooldown is effectively 0")
        return False

    if litellm_router_instance.disable_cooldowns:
        verbose_router_logger.debug("Should Not Run Cooldown Logic: disable_cooldowns is True")
        return False

    if deployment is None:
        verbose_router_logger.debug("Should Not Run Cooldown Logic: deployment is None")
        return False

    if not _is_cooldown_required(
        litellm_router_instance=litellm_router_instance,
        model_id=deployment,
        exception_status=exception_status,
        exception_str=str(original_exception),
    ) and not _has_explicit_allowed_fails_policy_for_exception(
        litellm_router_instance=litellm_router_instance,
        deployment=deployment,
        original_exception=original_exception,
    ):
        verbose_router_logger.debug("Should Not Run Cooldown Logic: _is_cooldown_required returned False")
        return False

    if not isinstance(scope, ModelCooldownId) and has_wildcard_template(litellm_router_instance, deployment):
        verbose_router_logger.debug("Should Not Run Cooldown Logic: a whole wildcard deployment never cools")
        return False

    return True


def _should_cooldown_deployment(
    litellm_router_instance: LitellmRouter,
    deployment: str,
    exception_status: str | int,
    original_exception: Exception,
    requested_model_group: str | None = None,
) -> bool:
    """
    Helper that decides if a deployment should be put in cooldown

    Returns True if the deployment should be put in cooldown
    Returns False if the deployment should not be put in cooldown


    Deployment is put in cooldown when:
    - v2 logic (Current):
    cooldown if:
        - got a 429 error from LLM API
        - if %fails/%(successes + fails) > ALLOWED_FAILURE_RATE_PER_MINUTE
        - got 401 Auth error, 404 NotFounder - checked by litellm._should_retry()



    - v1 logic (Legacy): if allowed fails or allowed fail policy set, coolsdown if num fails in this minute > allowed fails
    """
    model_group: Final = litellm_router_instance.get_model_group(id=deployment)
    is_single_deployment_model_group = False
    if model_group is not None and len(model_group) == 1:
        is_single_deployment_model_group = not (
            litellm_router_instance.routing_group_has_alternatives(requested_model_group)
            or litellm_router_instance.team_model_has_alternatives(deployment)
        )

    exception_status_int: Final = cast_exception_status_to_int(exception_status)
    dep_policy, dep_allowed_fails = _get_deployment_cooldown_policy(litellm_router_instance, deployment)
    if (
        is_single_deployment_model_group
        and exception_status_int == 402
        and _resolve_allowed_fails_from_policy(dep_policy, original_exception) is None
        and litellm_router_instance.get_allowed_fails_from_policy(original_exception) is None
    ):
        return False

    ## CHECK DEPLOYMENT-LEVEL POLICY FIRST (overrides router-level)
    if dep_policy is not None or dep_allowed_fails is not None:
        return _should_cooldown_based_on_deployment_policy(
            litellm_router_instance,
            deployment,
            original_exception,
            dep_policy,
            dep_allowed_fails,
            is_single_deployment_model_group,
        )

    ## BASE CASE - single deployment
    if (
        litellm_router_instance.allowed_fails_policy is None
        and _is_allowed_fails_set_on_router(litellm_router_instance=litellm_router_instance) is False
    ):
        num_successes_this_minute: Final = get_deployment_successes_for_current_minute(
            litellm_router_instance=litellm_router_instance, deployment_id=deployment
        )
        num_fails_this_minute: Final = get_deployment_failures_for_current_minute(
            litellm_router_instance=litellm_router_instance, deployment_id=deployment
        )

        total_requests_this_minute: Final = num_successes_this_minute + num_fails_this_minute
        percent_fails = 0.0
        if total_requests_this_minute > 0:
            percent_fails = num_fails_this_minute / (num_successes_this_minute + num_fails_this_minute)
        verbose_router_logger.debug(
            "percent fails for deployment = %s, percent fails = %s, num successes = %s, num fails = %s",
            deployment,
            percent_fails,
            num_successes_this_minute,
            num_fails_this_minute,
        )

        if exception_status_int == 429 and not is_single_deployment_model_group:
            return True
        elif percent_fails == 1.0 and total_requests_this_minute >= SINGLE_DEPLOYMENT_TRAFFIC_FAILURE_THRESHOLD:
            # Cooldown if all requests failed and we have reasonable traffic
            return True
        elif (
            percent_fails > DEFAULT_FAILURE_THRESHOLD_PERCENT
            and total_requests_this_minute >= DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS
            and not is_single_deployment_model_group  # by default we should avoid cooldowns on single deployment model groups
        ):
            # Only apply error rate cooldown when we have enough requests to make the percentage meaningful
            return True

        elif litellm.should_retry(status_code=exception_status_int) is False:
            return True

        return False
    else:
        return should_cooldown_based_on_allowed_fails_policy(
            litellm_router_instance=litellm_router_instance,
            deployment=deployment,
            original_exception=original_exception,
        )

    return False


def set_cooldown_deployments(
    litellm_router_instance: LitellmRouter,
    original_exception: Exception,
    exception_status: str | int,
    deployment: str | None = None,
    time_to_cooldown: float | None = None,
    requested_model_group: str | None = None,
    served_model: str | None = None,
) -> bool:
    """
    Add a model to the list of models being cooled down for that minute, if it exceeds the allowed fails / minute

    or

    the exception is not one that should be immediately retried (e.g. 401)

    The cooldown covers `cooldown_scope(deployment, served_model)`: one model of a wildcard deployment, the one the
    failed attempt served, or the whole deployment. The fail counts it reads stay the deployment's.

    Returns:
    - True if the deployment should be put in cooldown
    - False if the deployment should not be put in cooldown
    """
    scope: Final = None if deployment is None else cooldown_scope(litellm_router_instance, deployment, served_model)
    if isinstance(original_exception, BaseException):
        setattr(original_exception, "_litellm_router_failure_reported", True)  # noqa: B010  # deduplicate pre-call cooldowns
        # One cooldown evaluation per (owning Router, cooled scope), to avoid double-incrementing the allowed-fails
        # counter and double-cooling. The pre-call path counts the failure before this evaluation, so a pre-count
        # evaluation never declines on a stale count here.
        cooldown_key: Final = (getattr(litellm_router_instance, "_owner_token", None), scope)
        evaluated: Final = getattr(original_exception, "_litellm_router_cooldown_evaluated_by", frozenset())
        if cooldown_key in evaluated and getattr(original_exception, "_litellm_router_failure_counted_by", None):
            return False
        setattr(  # noqa: B010  # one cooldown evaluation per (owner, cooled scope)
            original_exception, "_litellm_router_cooldown_evaluated_by", evaluated | {cooldown_key}
        )
    verbose_router_logger.debug("checks 'should_run_cooldown_logic'")

    if (
        _should_run_cooldown_logic(
            litellm_router_instance=litellm_router_instance,
            deployment=deployment,
            exception_status=exception_status,
            original_exception=original_exception,
            time_to_cooldown=time_to_cooldown,
            scope=scope,
        )
        is False
        or deployment is None
        or scope is None
    ):
        verbose_router_logger.debug("should_run_cooldown_logic returned False")
        return False

    exception_status_int: Final = cast_exception_status_to_int(exception_status)
    verbose_router_logger.debug("Attempting to add %s to cooldown list", scope)

    if _should_cooldown_deployment(
        litellm_router_instance=litellm_router_instance,
        deployment=deployment,
        exception_status=exception_status,
        original_exception=original_exception,
        requested_model_group=requested_model_group,
    ):
        litellm_router_instance.cooldown_cache.add_deployment_to_cooldown(
            model_id=scope,
            original_exception=original_exception,
            exception_status=exception_status_int,
            cooldown_time=time_to_cooldown,
        )

        _emit_cooldown_event(
            router_cooldown_event_callback(
                litellm_router_instance=litellm_router_instance,
                deployment_id=deployment,
                exception_status=exception_status,
                cooldown_time=time_to_cooldown,
                deployment_down=not isinstance(scope, ModelCooldownId),
            )
        )
        return True
    return False


_set_cooldown_deployments = set_cooldown_deployments


def _emit_cooldown_event(event: Coroutine[object, object, None]) -> None:
    """Schedule the cooldown `event` on the running event loop, or, for a caller that runs none (a sync call, a
    logging thread), run it to completion on a private loop, so the event is never dropped."""
    try:
        running_loop: Final = asyncio.get_running_loop()
    except RuntimeError:
        private_loop: Final = asyncio.new_event_loop()
        try:
            private_loop.run_until_complete(event)
        except Exception as event_error:  # noqa: BLE001  # the cooldown is set; a failing metrics update must not undo it
            verbose_router_logger.exception("The cooldown event callback raised: %s", event_error)
        finally:
            private_loop.close()
        return
    running_loop.create_task(event)


def model_cooldown_ids(
    litellm_router_instance: LitellmRouter, deployments: Iterable[object]
) -> tuple[ModelCooldownId, ...]:
    """The per-model cooldown each of `deployments`, the routed candidates of one request, would carry for the
    model the request asks it for: what a failure of that attempt cools, by the same `cooldown_scope`."""
    attempts: Final = (attempt_of(deployment) for deployment in deployments)
    scopes: Final = (
        cooldown_scope(litellm_router_instance, attempt.deployment_id, attempt.served_model)
        for attempt in attempts
        if attempt is not None
    )
    return tuple(dict.fromkeys(scope for scope in scopes if isinstance(scope, ModelCooldownId)))


def cooling_deployment_ids(active_cooldowns: Iterable[tuple[CooldownId, CooldownCacheValue]]) -> list[str]:
    """The deployments `active_cooldowns` bench: each whole cooldown's deployment, and each per-model cooldown's
    deployment, which a read asks for only for a candidate serving that model."""
    return list(dict.fromkeys(cooldown_owner(cooldown_id) for cooldown_id, _ in active_cooldowns))


def _cooling_ids_in(cooldown_models: object) -> list[str]:
    if not isinstance(cooldown_models, list) or not cooldown_models or not isinstance(cooldown_models[0], tuple):
        return []
    return cooling_deployment_ids(cooldown_models)  # pyright: ignore[reportUnknownArgumentType]  # a cache read's list


async def async_get_cooldown_deployments(
    litellm_router_instance: LitellmRouter,
    parent_otel_span: Span | None,
    deployments: Iterable[object] = (),
) -> list[str]:
    """
    Async implementation of 'get_cooldown_deployments'
    """
    cooldown_models: Final = await litellm_router_instance.cooldown_cache.async_get_active_cooldowns(
        model_ids=[
            *litellm_router_instance.get_model_ids(),
            *model_cooldown_ids(litellm_router_instance, deployments),
        ],
        parent_otel_span=parent_otel_span,
    )
    verbose_router_logger.debug("retrieve cooldown models: %s", cooldown_models)
    return _cooling_ids_in(cooldown_models)


_async_get_cooldown_deployments = async_get_cooldown_deployments


async def async_get_cooldown_deployments_with_debug_info(
    litellm_router_instance: LitellmRouter,
    parent_otel_span: Span | None,
    deployments: Iterable[object] = (),
) -> list[tuple[CooldownId, CooldownCacheValue]]:
    """
    Async implementation of 'get_cooldown_deployments'
    """
    cooldown_models: Final = await litellm_router_instance.cooldown_cache.async_get_active_cooldowns(
        model_ids=[
            *litellm_router_instance.get_model_ids(),
            *model_cooldown_ids(litellm_router_instance, deployments),
        ],
        parent_otel_span=parent_otel_span,
    )

    verbose_router_logger.debug("retrieve cooldown models: %s", cooldown_models)
    return cooldown_models


_async_get_cooldown_deployments_with_debug_info = async_get_cooldown_deployments_with_debug_info


def get_cooldown_deployments(
    litellm_router_instance: LitellmRouter,
    parent_otel_span: Span | None,
    deployments: Iterable[object] = (),
) -> list[str]:
    """
    Get the list of models being cooled down for this minute. `deployments`, the routed candidates of one request,
    adds each wildcard deployment cooling for the model that request asks it for.
    """
    cooldown_models: Final = litellm_router_instance.cooldown_cache.get_active_cooldowns(
        model_ids=[
            *litellm_router_instance.get_model_ids(),
            *model_cooldown_ids(litellm_router_instance, deployments),
        ],
        parent_otel_span=parent_otel_span,
    )
    return _cooling_ids_in(cooldown_models)


_get_cooldown_deployments = get_cooldown_deployments


def _deployment_id_of(deployment: Mapping[str, object]) -> str | None:
    model_info: Final = as_str_mapping(deployment.get("model_info"))
    deployment_id: Final = None if model_info is None else model_info.get("id")
    return deployment_id if isinstance(deployment_id, str) else None


def _uses_pass_through(deployment: Mapping[str, object]) -> bool:
    litellm_params: Final = as_str_mapping(deployment.get("litellm_params"))
    return litellm_params is not None and bool(litellm_params.get("use_in_pass_through"))


def _litellm_model_of(deployment: Mapping[str, object]) -> object:
    litellm_params: Final = as_str_mapping(deployment.get("litellm_params"))
    return None if litellm_params is None else litellm_params.get("model")


@dataclass(frozen=True, slots=True)
class CandidateSnapshot:
    """What a refusal answers for, captured from the live selection: the name the request resolved to, and the copies
    the selection's own rules leave it before a pause, health or cooldown filter drops any."""

    model: str
    candidates: tuple[Mapping[str, object], ...]


def candidate_snapshot(
    model: str,
    candidates: Iterable[Mapping[str, object]],
    *,
    plugin_models: Collection[object] | None,
    target_order: int | None,
    excluded_ids: Collection[str],
    retry_skipped_ids: Collection[str],
) -> CandidateSnapshot:
    """`candidates`, the copies `model` resolved to before any availability filter, narrowed by the rules the live
    selection applies after those filters: the routing plugins' candidate models, an explicit target order, the
    weighted-failover exclusions, and the retry skips unless they leave nothing. An order the request does not target
    is not applied, since it picks among whichever copies are available."""
    in_scope: Final = tuple(
        candidate
        for candidate in candidates
        if (plugin_models is None or _litellm_model_of(candidate) in plugin_models)
        and (target_order is None or litellm.utils.get_deployment_order(candidate) == target_order)
        and _deployment_id_of(candidate) not in excluded_ids
    )
    unskipped: Final = tuple(
        candidate for candidate in in_scope if _deployment_id_of(candidate) not in retry_skipped_ids
    )
    return CandidateSnapshot(model, unskipped or in_scope)


_active_refusal_scope: Final[ContextVar["RefusalScope | None"]] = ContextVar("refusal_scope", default=None)


class RefusalScope:
    """One async routing pass's answer to a request no deployment can serve: whether the pass routes pass-through
    traffic, and how to build the snapshot of what `Router.async_get_healthy_deployments` selected, which the pass's
    later refusal exits answer for. The snapshot is built only when the pass refuses. Carried on a context variable,
    so a subclass overriding that method keeps its signature."""

    def __init__(self, pass_through: bool) -> None:
        self.pass_through: Final = pass_through
        self.snapshot: Callable[[], Awaitable[CandidateSnapshot]] | None = None

    @staticmethod
    @contextmanager
    def scoped(scope: "RefusalScope") -> Generator[None, None, None]:
        token: Final = _active_refusal_scope.set(scope)
        try:
            yield
        finally:
            _active_refusal_scope.reset(token)

    @staticmethod
    def active() -> "RefusalScope | None":
        return _active_refusal_scope.get()


def no_deployment_cooldown_ids(
    litellm_router_instance: LitellmRouter, candidates: Sequence[Mapping[str, object]]
) -> tuple[CooldownId, ...]:
    """Every cooldown a refusal of `candidates` reads: each candidate's own and, at a wildcard copy, the one for the
    model the request asks it for."""
    own_ids: Final = (_deployment_id_of(candidate) for candidate in candidates)
    return (
        *dict.fromkeys(deployment_id for deployment_id in own_ids if deployment_id is not None),
        *model_cooldown_ids(litellm_router_instance, candidates),
    )


def no_deployment_refusal(
    model: str,
    candidates: Sequence[Mapping[str, object]],
    active_cooldowns: Sequence[tuple[CooldownId, CooldownCacheValue]],
    *,
    pass_through: bool,
    default_cooldown_time: float,
    enable_pre_call_checks: bool,
    now: float,
) -> RouterRateLimitError | litellm.BadRequestError:
    """
    The refusal of a request no deployment can serve, the one answer the sync and async routing paths give.

    `candidates` are the copies of the live selection's `CandidateSnapshot`, and `active_cooldowns` what a read of
    `no_deployment_cooldown_ids(candidates)` found at `now`. A pass-through request answers for its pass-through
    copies alone, and is a bad request when it has none. The refusal lists the copies that are cooling, says whether
    all of them are, and waits until the soonest copy can serve again.
    """
    pool: Final = tuple(candidate for candidate in candidates if not pass_through or _uses_pass_through(candidate))
    if pass_through and not pool:
        return litellm.BadRequestError(
            message=f"Model {model} has no deployments configured with use_in_pass_through=True. Please add "
            "use_in_pass_through: true to the deployment configuration",
            model=model,
            llm_provider="",
        )
    pool_ids: Final = frozenset(
        deployment_id for deployment_id in map(_deployment_id_of, pool) if deployment_id is not None
    )
    cooling: Final = tuple(entry for entry in active_cooldowns if cooldown_owner(entry[0]) in pool_ids)
    return RouterRateLimitError(
        model=model,
        cooldown_time=soonest_retry(cooling, default_cooldown_time, now),
        enable_pre_call_checks=enable_pre_call_checks,
        cooldown_list=cooling_deployment_ids(cooling),
        model_ids=tuple(pool_ids),
    )


def should_cooldown_based_on_allowed_fails_policy(
    litellm_router_instance: LitellmRouter,
    deployment: str,
    original_exception: Exception,
    allowed_fails_override: int | None = None,
    cooldown_time_override: float | None = None,
    cache_key_suffix: str | None = None,
) -> bool:
    """
    Check if fails are within the allowed limit and update the number of fails.

    When *allowed_fails_override* / *cooldown_time_override* are supplied they
    take precedence over the router-level values (used by deployment-level overrides).

    The counter lives in the router's shared ``DualCache`` (Redis when configured), so
    every worker process increments the same key and the threshold applies fleet-wide.

    When *cache_key_suffix* is supplied the fail counter is keyed as
    ``deployment:{deployment}:allowed_fails:{cache_key_suffix}`` so that different
    exception types are tracked independently per deployment.

    Returns:
    - True if fails exceed the allowed limit (should cooldown)
    - False if fails are within the allowed limit (should not cooldown)
    """
    allowed_fails_from_policy: Final = litellm_router_instance.get_allowed_fails_from_policy(
        exception=original_exception
    )
    allowed_fails: Final = (
        allowed_fails_override
        if allowed_fails_override is not None
        else (
            allowed_fails_from_policy
            if allowed_fails_from_policy is not None
            else litellm_router_instance.allowed_fails
        )
    )
    cooldown_time: Final = (
        cooldown_time_override
        if cooldown_time_override is not None
        else (litellm_router_instance.cooldown_time or DEFAULT_COOLDOWN_TIME_SECONDS)
    )

    base_key: Final = f"deployment:{deployment}:allowed_fails"
    cache_key: Final = f"{base_key}:{cache_key_suffix}" if cache_key_suffix else base_key
    updated_fails: Final = _increment_allowed_fails(
        cache=litellm_router_instance.cache, cache_key=cache_key, ttl=cooldown_time
    )
    return updated_fails > allowed_fails


def _increment_allowed_fails(cache: DualCache, cache_key: str, ttl: float) -> int:
    """
    Return the fleet-wide fail count. ``DualCache.increment_cache`` bumps the in-memory tier
    before Redis and re-raises a Redis error, so a Redis outage degrades to this worker's own count.
    """
    with service_target(ROUTER_COOLDOWNS_TARGET):
        try:
            return cache.increment_cache(key=cache_key, value=1, ttl=ttl)
        except Exception as e:  # noqa: BLE001  # a Redis outage must not stop failing deployments from cooling down
            verbose_router_logger.warning("allowed_fails counter fell back to this worker's in-memory count: %s", e)
            local_fails: Final = cache.get_cache(key=cache_key, local_only=True)
            return local_fails if isinstance(local_fails, int) else 0


def _is_allowed_fails_set_on_router(
    litellm_router_instance: LitellmRouter,
) -> bool:
    """
    Check if Router.allowed_fails is set or is Non-default Value

    Returns:
    - True if Router.allowed_fails is set or is Non-default Value
    - False if Router.allowed_fails is None or is Default Value
    """
    if litellm_router_instance.allowed_fails is None:
        return False
    if litellm_router_instance.allowed_fails != litellm.allowed_fails:
        return True
    return False


def cast_exception_status_to_int(exception_status: str | int) -> int:
    if isinstance(exception_status, str):
        try:
            exception_status = int(exception_status)
        except Exception:
            verbose_router_logger.debug(
                "Unable to cast exception status to int %s. Defaulting to status=500.", exception_status
            )
            exception_status = 500
    return exception_status


def is_caller_timeout_408(
    model_call_details: Mapping[str, object], exception_status: str | int, ended: datetime | None = None
) -> bool:
    """A 408 that arrives before the caller-set timeout could have fired came from the provider.

    ``ended`` overrides ``model_call_details["end_time"]`` for callers that run before the
    failure logger has stamped the current API call's end time."""
    if cast_exception_status_to_int(exception_status) != 408:
        return False
    litellm_params: Final = model_call_details.get("litellm_params")
    if not isinstance(litellm_params, Mapping) or not litellm_params.get("client_side_timeout"):
        return False
    timeout: Final = litellm_params.get("timeout")
    started: Final = model_call_details.get("api_call_start_time") or model_call_details.get("start_time")
    finished: Final = ended if ended is not None else model_call_details.get("end_time")
    if not isinstance(timeout, (int, float)) or not isinstance(started, datetime) or not isinstance(finished, datetime):
        return False
    return (finished - started).total_seconds() >= timeout


def failure_logging_already_completed(request_kwargs: Mapping[str, object]) -> bool:
    details: Final = getattr(request_kwargs.get("litellm_logging_obj"), "model_call_details", None)
    return isinstance(details, Mapping) and details.get("has_logged_sync_failure") is True


def failure_logging_skipped_attempt(
    request_kwargs: Mapping[str, object], exception: Exception, previously_logged: bool = False
) -> bool:
    """Whether the request's logging object reported another attempt's failure in place of this one.

    A ``Logging`` object runs its failure callbacks, the cooldown accounting among them, once: every
    later attempt of a request that shares one, as a proxy request does, is dropped. A caller that
    passes no logging object gets a fresh one per attempt, which reports each of them.
    """
    details: Final = getattr(request_kwargs.get("litellm_logging_obj"), "model_call_details", None)
    return isinstance(details, Mapping) and (previously_logged or details.get("exception") is not exception)


def failed_attempt_call_details(
    litellm_router_instance: LitellmRouter,
    deployment_id: str,
    exception: Exception,
    request_kwargs: Mapping[str, object],
) -> Mapping[str, object]:
    """The call details ``Router.deployment_callback_on_failure`` reads for one failed attempt: the
    deployment this attempt ran on and the request it ran for, not the attempt the request's logging
    object reported."""
    logged: Final = getattr(request_kwargs.get("litellm_logging_obj"), "model_call_details", None)
    details: Final = dict(logged) if isinstance(logged, Mapping) else {}
    logged_params: Final = details.get("litellm_params")
    deployment: Final = litellm_router_instance.get_model_info(id=deployment_id) or {}
    metadata_key: Final = get_metadata_variable_name_from_kwargs(request_kwargs)
    attempt_start: Final = getattr(exception, "_litellm_attempt_start_time", None)
    return {
        **details,
        **({"api_call_start_time": attempt_start} if isinstance(attempt_start, datetime) else {}),
        "_litellm_router_direct_failure": True,
        "exception": exception,
        "end_time": getattr(exception, "_litellm_attempt_end_time", datetime.now()),  # noqa: DTZ005  # matches the logger's naive clock
        "litellm_params": {
            **(dict(logged_params) if isinstance(logged_params, Mapping) else {}),
            "cooldown_time": (deployment.get("litellm_params") or {}).get("cooldown_time"),
            **{key: request_kwargs[key] for key in ("timeout", "client_side_timeout") if key in request_kwargs},
            "model_info": deployment.get("model_info"),
            metadata_key: request_kwargs.get(metadata_key),
        },
    }
