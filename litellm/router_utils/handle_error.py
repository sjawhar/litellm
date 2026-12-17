from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import litellm
from litellm._logging import redact_secrets, verbose_router_logger
from litellm.constants import MAX_EXCEPTION_MESSAGE_LENGTH
from litellm.router_utils.cooldown_cache import CooldownCacheValue, CooldownId
from litellm.router_utils.cooldown_handlers import no_deployment_cooldown_ids, no_deployment_refusal
from litellm.types.integrations.slack_alerting import AlertType
from litellm.types.router import RouterRateLimitError

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    from litellm.router import Router as _Router

    LitellmRouter = _Router
    Span = _Span | Any
else:
    LitellmRouter = Any
    Span = Any


async def send_llm_exception_alert(
    litellm_router_instance: LitellmRouter,
    request_kwargs: dict,
    error_traceback_str: str,
    original_exception,
):
    """
    Only runs if router.slack_alerting_logger is set
    Sends a Slack / MS Teams alert for the LLM API call failure. Only if router.slack_alerting_logger is set.

    Parameters:
        litellm_router_instance (_Router): The LitellmRouter instance.
        original_exception (Any): The original exception that occurred.

    Returns:
        None
    """
    if litellm_router_instance is None:
        return

    if not hasattr(litellm_router_instance, "slack_alerting_logger"):
        return

    if litellm_router_instance.slack_alerting_logger is None:
        return

    if "proxy_server_request" in request_kwargs:
        # Do not send any alert if it's a request from litellm proxy server request
        # the proxy is already instrumented to send LLM API call failures
        return

    litellm_debug_info: Final = getattr(original_exception, "litellm_debug_info", None)
    exception_str = str(original_exception)
    if litellm_debug_info is not None:
        exception_str += litellm_debug_info
    exception_str += f"\n\n{error_traceback_str[:MAX_EXCEPTION_MESSAGE_LENGTH]}"

    # Redact secrets before sending to external service (Slack / MS Teams)
    exception_str = redact_secrets(exception_str)

    await litellm_router_instance.slack_alerting_logger.send_alert(
        message=f"LLM API call failed: `{exception_str}`",
        level="High",
        alert_type=AlertType.llm_exceptions,
        alerting_metadata={},
    )


def _no_deployment_refusal(
    litellm_router_instance: LitellmRouter,
    model: str,
    deployments: Sequence[Mapping[str, object]],
    active_cooldowns: Sequence[tuple[CooldownId, CooldownCacheValue]],
    pass_through: bool,
) -> RouterRateLimitError | litellm.BadRequestError:
    verbose_router_logger.info(
        "No deployment found for model: %s, cooldown_list with debug info: %s", model, active_cooldowns
    )
    return no_deployment_refusal(
        model,
        deployments,
        active_cooldowns,
        pass_through=pass_through,
        default_cooldown_time=litellm_router_instance.cooldown_cache.default_cooldown_time,
        enable_pre_call_checks=litellm_router_instance.enable_pre_call_checks,
        now=litellm_router_instance.cooldown_cache.clock(),
    )


def raise_no_deployment_exception(
    litellm_router_instance: LitellmRouter,
    model: str,
    parent_otel_span: Span | None,
    deployments: Sequence[Mapping[str, object]],
    pass_through: bool = False,
) -> RouterRateLimitError | litellm.BadRequestError:
    """The refusal of a request none of `deployments`, its candidates, can serve: see `no_deployment_refusal`."""
    return _no_deployment_refusal(
        litellm_router_instance,
        model,
        deployments,
        litellm_router_instance.cooldown_cache.get_active_cooldowns(
            no_deployment_cooldown_ids(litellm_router_instance, deployments), parent_otel_span
        ),
        pass_through,
    )


async def async_raise_no_deployment_exception(
    litellm_router_instance: LitellmRouter,
    model: str,
    parent_otel_span: Span | None,
    deployments: Sequence[Mapping[str, object]],
    pass_through: bool = False,
) -> RouterRateLimitError | litellm.BadRequestError:
    """`raise_no_deployment_exception` with an async cooldown read."""
    return _no_deployment_refusal(
        litellm_router_instance,
        model,
        deployments,
        await litellm_router_instance.cooldown_cache.async_get_active_cooldowns(
            no_deployment_cooldown_ids(litellm_router_instance, deployments), parent_otel_span
        ),
        pass_through,
    )
