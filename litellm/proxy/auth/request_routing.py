"""The one preparation of a request's routing inputs, run at sign-in before the first model check reads them.

Sign-in merges the request's tags with the key's, team's and project's tags and selects the account before resolving
models. Preflight checks explicit targets with that account in force. For native token-count routes it runs after
the route's identity check. Request setup and the router consume the prepared context without reading tags again.
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from typing import Final

from fastapi import Request, status
from pydantic import ConfigDict, TypeAdapter

from litellm import Router
from litellm.litellm_core_utils.core_helpers import string_tags
from litellm.proxy._types import LiteLLMRoutes, ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import (
    get_model_from_request,
    key_fallback_model_names,
    request_dispatched_to_adapter_pass_through,
    request_dispatched_to_pass_through_endpoint,
    request_dispatched_to_provider_pass_through,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.common_utils.http_parsing_utils import (
    get_form_data,
    safe_get_request_headers,
    safe_get_request_query_params,
)
from litellm.proxy.types_utils.utils import get_instance_fn
from litellm.router_utils.pattern_match_deployments import provider_hint_scope
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.request_routing import (
    AccountRefusal,
    AccountSelection,
    PreflightTarget,
    PreflightTargetKind,
    RequestRoutingContext,
    RequestRoutingHooks,
)
from litellm.types.router import Deployment, DeploymentTypedDict

_CHAT_ROUTE: Final = re.compile(r"^(?:/v1)?/chat/completions$|^/(?:engines|openai/deployments)/.+/chat/completions$")
_COMPLETION_ROUTES: Final = frozenset(
    f"{prefix}/{operation}"
    for prefix, operation in product(
        ("", "/v1"), ("completions", "embeddings", "responses", "responses/compact", "ocr", "decisions", "systemone")
    )
) | frozenset(
    {
        "/v1/messages",
        "/claude_code_gateway/v1/messages",
        "/cursor/chat/completions",
        "/openai/v1/responses",
        "/openai/v1/responses/compact",
    }
)
_DEPLOYMENT_COMPLETION_ROUTE: Final = re.compile(r"/(?:engines|openai/deployments)/[\s\S]+/(?:completions|embeddings)")
_GOOGLE_GENERATION_ROUTE: Final = re.compile(r"(?:/v1beta)?/models/[\s\S]+:(?:generateContent|streamGenerateContent)")
_COUNT_ROUTES: Final = frozenset(
    {
        "/v1/messages/count_tokens",
        "/claude_code_gateway/v1/messages/count_tokens",
        "/utils/token_counter",
        "/responses/input_tokens",
        "/v1/responses/input_tokens",
        "/openai/v1/responses/input_tokens",
    }
)
_GOOGLE_COUNT_ROUTE: Final = re.compile(r"(?:/v1beta)?/models/[\s\S]+:countTokens")
_TRANSCRIPTION_ROUTES: Final = frozenset({"/v1/audio/transcriptions", "/audio/transcriptions"})
_ROUTING_CONTEXT_MISSING_MESSAGE: Final = "litellm prepared no routing context for this request"
_LIST_AND_INFORMATION_ROUTES: Final = frozenset(
    (*LiteLLMRoutes.info_routes.value, *LiteLLMRoutes.model_info_routes.value)
)
_MODEL_READ_PREFIXES: Final = ("/models/", "/v1/models/")
_MODEL_ACTION: Final = re.compile(r":[A-Za-z]+$")


class RequestRoutingRegistry:
    def __init__(self) -> None:
        self._hooks: RequestRoutingHooks = RequestRoutingHooks()

    def set(self, hooks: RequestRoutingHooks) -> None:
        self._hooks = hooks

    def get(self) -> RequestRoutingHooks:
        return self._hooks


REQUEST_ROUTING_REGISTRY: Final = RequestRoutingRegistry()


class RequestRoutingSettings(LiteLLMBaseModel):
    """``general_settings.request_routing``: the import paths of the two callables, loaded like ``custom_auth``"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    account_policy: str | None = None
    preflight: str | None = None


def load_request_routing_hooks(settings: object, config_file_path: str | None) -> RequestRoutingHooks:
    if settings is None:
        return RequestRoutingHooks()
    parsed: Final = RequestRoutingSettings.model_validate(settings)
    return RequestRoutingHooks(
        account_policy=(
            get_instance_fn(value=parsed.account_policy, config_file_path=config_file_path)
            if parsed.account_policy is not None
            else None
        ),
        preflight=(
            get_instance_fn(value=parsed.preflight, config_file_path=config_file_path)
            if parsed.preflight is not None
            else None
        ),
    )


class RoutingContextMissing(ProxyException):
    def __init__(self) -> None:
        super().__init__(
            message=_ROUTING_CONTEXT_MISSING_MESSAGE,
            type="routing_context_missing",
            param=None,
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    def to_dict(self) -> dict[str, str]:
        return {"type": self.type, "code": self.code, "message": self.message}


def require_routing_context(user_api_key_dict: UserAPIKeyAuth) -> RequestRoutingContext:
    context: Final = user_api_key_dict.routing_context
    if context is None:
        raise RoutingContextMissing()
    return context


@dataclass(frozen=True, slots=True)
class PreparedRouting:
    context: RequestRoutingContext
    caller_tags: tuple[str, ...]


def with_routing(user_api_key_dict: UserAPIKeyAuth, prepared: PreparedRouting) -> UserAPIKeyAuth:
    """A request-scoped copy of ``user_api_key_dict`` carrying ``prepared``, so a cached auth object never holds it"""
    return user_api_key_dict.model_copy(
        update={"routing_context": prepared.context, "routing_caller_tags": prepared.caller_tags}
    )


def _metadata_object(value: object) -> Mapping[str, object]:
    from litellm.proxy.litellm_pre_call_utils import (  # noqa: PLC0415  # the request setup imports this module
        normalized_metadata_object,
    )

    if value is None:
        return {}
    try:
        return normalized_metadata_object("metadata", value)
    except ProxyException:
        return {}


async def _route_body(request: Request | None, request_data: Mapping[str, object], route: str) -> Mapping[str, object]:
    """The body the route's handler gives the request setup"""
    if (
        request is not None
        and route in _TRANSCRIPTION_ROUTES
        and "multipart/form-data" in str(safe_get_request_headers(request).get("content-type", ""))
    ):
        form: Final[Mapping[str, object]] = await get_form_data(request)
        return {key: value for key, value in form.items() if key != "file"}
    if _CHAT_ROUTE.match(route) and not isinstance(request_data.get("metadata"), dict):
        return {**request_data, "metadata": {}}
    return request_data


def _header_tags(request: Request | None, header: str) -> tuple[str, ...]:
    value: Final = safe_get_request_headers(request).get(header)
    return tuple(tag for tag in (part.strip() for part in value.split(",")) if tag) if isinstance(value, str) else ()


def _forwards_body_as_sent(request: Request | None) -> bool:
    return (
        request is not None
        and not request_dispatched_to_adapter_pass_through(request)
        and (
            request_dispatched_to_pass_through_endpoint(request) or request_dispatched_to_provider_pass_through(request)
        )
    )


def _caller_request_tags(request: Request | None, body: Mapping[str, object]) -> tuple[str, ...]:
    """A pass-through that forwards its body as it is takes its caller tags from the `tags` header the Google and
    Vertex JS SDKs send, and from `x-litellm-tags`. Every other route, an adapter pass-through included, reads the
    root `tags` list, else `x-litellm-tags`"""
    if _forwards_body_as_sent(request):
        return (*_header_tags(request, "tags"), *_header_tags(request, "x-litellm-tags"))
    root_tags: Final = body.get("tags")
    if isinstance(root_tags, list):
        return tuple(tag for tag in string_tags(root_tags) if tag)
    return _header_tags(request, "x-litellm-tags")


def _metadata_tags(metadata: Mapping[str, object] | None) -> tuple[str, ...]:
    return string_tags(metadata.get("tags")) if metadata is not None else ()


def _selection(hooks: RequestRoutingHooks, routing_tags: tuple[str, ...]) -> AccountSelection:
    if hooks.account_policy is None:
        return AccountSelection(account=None)
    selection: Final = hooks.account_policy(routing_tags)
    match selection:
        case AccountSelection():
            return selection
        case AccountRefusal(message=message):
            raise ProxyException(
                message=message, type=ProxyErrorTypes.bad_request_error, param="tags", code=status.HTTP_400_BAD_REQUEST
            )


_OWNER_METADATA: Final = TypeAdapter(
    tuple[dict[str, object] | None, dict[str, object] | None, dict[str, object] | None]
)


def _owner_metadata(
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple[dict[str, object] | None, dict[str, object] | None, dict[str, object] | None]:
    """The key's, team's and project's metadata the identity carries, in that order"""
    return _OWNER_METADATA.validate_python(
        (user_api_key_dict.metadata, user_api_key_dict.team_metadata, user_api_key_dict.project_metadata)
    )


def _request_object(request_data: object) -> Mapping[str, object]:
    """The request body as a JSON object: a JSON-array body (an MCP batch, a pass-through's own payload) names no tags
    and no model here"""
    return request_data if isinstance(request_data, Mapping) else MappingProxyType({})


async def prepare_request_routing(
    *,
    request: Request | None,
    request_data: Mapping[str, object],
    route: str,
    user_api_key_dict: UserAPIKeyAuth,
    hooks: RequestRoutingHooks,
) -> PreparedRouting:
    from litellm.proxy.litellm_pre_call_utils import (  # noqa: PLC0415  # the request setup imports this module
        metadata_variable_name_for_route,
    )

    body: Final = await _route_body(request, _request_object(request_data), route)
    metadata: Final = _metadata_object(body.get("metadata"))
    litellm_metadata: Final = _metadata_object(body.get("litellm_metadata"))
    bucket_is_metadata: Final = metadata_variable_name_for_route(route) == "metadata"
    key_metadata, team_metadata, project_metadata = _owner_metadata(user_api_key_dict)
    inherited_tags: Final = tuple(
        dict.fromkeys(
            (
                *_metadata_tags(key_metadata),
                *_metadata_tags(team_metadata),
                *_metadata_tags(project_metadata),
            )
        )
    )
    caller_tags: Final = tuple(
        dict.fromkeys((*_caller_request_tags(request, body), *(() if bucket_is_metadata else _metadata_tags(metadata))))
    )
    routing_tags: Final = tuple(
        dict.fromkeys(
            (
                *_metadata_tags(metadata if bucket_is_metadata else litellm_metadata),
                *(_metadata_tags(litellm_metadata) if bucket_is_metadata else ()),
                *inherited_tags,
                *caller_tags,
            )
        )
    )
    selection: Final = _selection(hooks, routing_tags)
    return PreparedRouting(
        context=RequestRoutingContext(
            selected_account=selection.account,
            routing_tags=routing_tags,
            inherited_tags=inherited_tags,
            provider_hint=selection.provider_hint,
        ),
        caller_tags=caller_tags,
    )


def _target(kind: PreflightTargetKind, model: str, llm_router: Router | None) -> PreflightTarget:
    if llm_router is None:
        return PreflightTarget(kind=kind, model=model, deployment=None)
    resolved, deployment = llm_router.resolve_deployment_or_group(model)
    return PreflightTarget(kind=kind, model=resolved, deployment=deployment)


def _lists_or_describes_models(route: str) -> bool:
    """A list or a single-model read: `/v1/models/{id}` reads a model, `/models/{name}:generateContent` calls one"""
    return route in _LIST_AND_INFORMATION_ROUTES or (
        route.startswith(_MODEL_READ_PREFIXES) and _MODEL_ACTION.search(route) is None
    )


def is_body_model_count_route(route: str) -> bool:
    return route in _COUNT_ROUTES


def _is_native_token_count_route(route: str) -> bool:
    return is_body_model_count_route(route) or _GOOGLE_COUNT_ROUTE.fullmatch(route) is not None


def _uses_completion_default(route: str, request: Request | None, model: str | list[str] | None) -> bool:
    uses_default: Final = (
        route in _COMPLETION_ROUTES
        or _CHAT_ROUTE.fullmatch(route) is not None
        or _DEPLOYMENT_COMPLETION_ROUTE.fullmatch(route) is not None
        or _GOOGLE_GENERATION_ROUTE.fullmatch(route) is not None
    )
    return (
        uses_default
        and (model is not None or RouteChecks.get_request_method(request) in (None, "POST"))
        and not _forwards_body_as_sent(request)
    )


def _requested_models(
    model: str | list[str] | None, body_model: object, request: Request | None, route: str, auth: UserAPIKeyAuth
) -> str | list[str] | None:
    from litellm.proxy.litellm_pre_call_utils import (
        apply_request_setup_model_aliases,
        resolve_request_dispatch_model,
    )
    from litellm.proxy.proxy_server import general_settings_view, user_model

    completion: Final = _uses_completion_default(route, request, model)
    if isinstance(model, list) and not completion:
        return model
    requested: Final = body_model if completion and isinstance(body_model, str) else model
    data: Final[dict[str, object]] = {"model": None if isinstance(requested, list) else requested}
    apply_request_setup_model_aliases(data, auth)
    path_model: Final[object] = (
        (request.path_params.get("model") or request.path_params.get("model_name"))
        if completion and request is not None
        else None
    )
    dispatch_name: Final = resolve_request_dispatch_model(
        data["model"],
        general_settings_view() if completion else {},
        user_model if completion else None,
        path_model,
        auth,
    )
    if not isinstance(dispatch_name, str):
        return model if isinstance(model, list) else None
    if isinstance(model, list) and dispatch_name == requested:
        return model
    if completion and _CHAT_ROUTE.fullmatch(route) is not None and "," in dispatch_name:
        return [member for part in dispatch_name.split(",") if (member := part.strip())]
    return dispatch_name


def _request_targets(
    request: Request | None,
    request_data: Mapping[str, object],
    route: str,
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router | None,
    resolved_model: str | None = None,
) -> tuple[PreflightTarget, ...]:
    if _lists_or_describes_models(route) or not (
        RouteChecks.is_llm_api_route(route=route) or _is_native_token_count_route(route)
    ):
        return ()
    request_object: Final = _request_object(request_data)
    model: Final = (
        resolved_model
        if resolved_model is not None
        else _requested_models(
            get_model_from_request(
                request_data=dict(request_object),
                route=route,
                request_headers=safe_get_request_headers(request),
                request_query_params=safe_get_request_query_params(request),
                llm_router=llm_router,
                request=request,
            ),
            request_object.get("model"),
            request,
            route,
            user_api_key_dict,
        )
    )
    fallbacks: Final = key_fallback_model_names(request_object, route=route, request=request, llm_router=llm_router)
    primary: Final = (
        tuple(_target("batch_member", member, llm_router) for member in model)
        if isinstance(model, list)
        else tuple(
            target
            for target in ((_target("deployment_id", model, llm_router),) if model is not None else ())
            if target.deployment is not None
        )
    )
    return (
        *primary,
        *(_target("fallback", name, llm_router) for name in (*fallbacks.litellm, *fallbacks.anthropic)),
    )


def account_candidate_policy(
    caller: UserAPIKeyAuth,
) -> Callable[[str, DeploymentTypedDict], bool] | None:
    """Ask the registered account policy to admit a real routing candidate, not a tag spelling."""
    context: Final = caller.routing_context
    preflight: Final = REQUEST_ROUTING_REGISTRY.get().preflight
    if context is None or context.selected_account is None or preflight is None:
        return None
    route: Final = caller.request_route or ""
    decisions: Final[dict[tuple[str, int], tuple[DeploymentTypedDict, bool]]] = {}  # mutable-ok: request-local cache

    def allowed(model: str, candidate: DeploymentTypedDict) -> bool:
        key: Final = (model, id(candidate))
        memoized: Final = decisions.get(key)
        if memoized is not None:
            return memoized[1]
        decision: Final = (
            preflight(
                context,
                PreflightTarget(kind="account_candidate", model=model, deployment=Deployment.model_validate(candidate)),
                route,
            )
            is None
        )
        decisions[key] = (candidate, decision)
        return decision

    return allowed


def run_preflight(
    context: RequestRoutingContext, targets: tuple[PreflightTarget, ...], route: str, hooks: RequestRoutingHooks
) -> None:
    preflight: Final = hooks.preflight
    if preflight is None:
        return
    refusal: Final = next(
        (found for target in targets if (found := preflight(context, target, route)) is not None),
        None,
    )
    if refusal is not None:
        raise ProxyException(
            message=refusal.message,
            type=ProxyErrorTypes.routing_preflight_denied,
            param="model",
            code=status.HTTP_403_FORBIDDEN,
        )


def saved_fallback_targets(names: tuple[str, ...], llm_router: Router | None) -> tuple[PreflightTarget, ...]:
    return tuple(_target("saved_fallback", name, llm_router) for name in names)


def preflight_request(
    *,
    request: Request | None,
    request_data: Mapping[str, object],
    route: str,
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router | None,
    resolved_model: str | None = None,
) -> None:
    """Check named targets for a signed-in request. A supplied primary model is already resolved for dispatch."""
    hooks: Final = REQUEST_ROUTING_REGISTRY.get()
    if hooks.preflight is None:
        return
    context: Final = require_routing_context(user_api_key_dict)
    with provider_hint_scope(context.provider_hint):
        run_preflight(
            context,
            _request_targets(request, request_data, route, user_api_key_dict, llm_router, resolved_model),
            route,
            hooks,
        )


def preflight_at_sign_in(
    *,
    request: Request | None,
    request_data: Mapping[str, object],
    route: str,
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router | None,
    context: RequestRoutingContext,
    hooks: RequestRoutingHooks,
) -> None:
    if hooks.preflight is None or _is_native_token_count_route(route):
        return
    run_preflight(context, _request_targets(request, request_data, route, user_api_key_dict, llm_router), route, hooks)


async def sign_in_routing(
    *,
    request: Request | None,
    request_data: Mapping[str, object],
    route: str,
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router | None,
) -> PreparedRouting:
    hooks: Final = REQUEST_ROUTING_REGISTRY.get()
    prepared: Final = await prepare_request_routing(
        request=request,
        request_data=request_data,
        route=route,
        user_api_key_dict=user_api_key_dict,
        hooks=hooks,
    )
    with provider_hint_scope(prepared.context.provider_hint):
        preflight_at_sign_in(
            request=request,
            request_data=request_data,
            route=route,
            user_api_key_dict=user_api_key_dict,
            llm_router=llm_router,
            context=prepared.context,
            hooks=hooks,
        )
    return prepared


async def with_sign_in_routing(
    identity: UserAPIKeyAuth, request: Request, request_data: Mapping[str, object], route: str
) -> UserAPIKeyAuth:
    """``identity`` with a routing context, for a caller admitted outside user_api_key_auth: the one it carries, else
    the one sign-in prepares for this request"""
    if identity.routing_context is not None:
        return identity
    from litellm.proxy.proxy_server import llm_router  # noqa: PLC0415  # the proxy server imports this module

    prepared: Final = await sign_in_routing(
        request=request,
        request_data=request_data,
        route=route,
        user_api_key_dict=identity,
        llm_router=llm_router,
    )
    return with_routing(identity, prepared)
