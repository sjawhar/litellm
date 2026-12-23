"""The listing context a model-listing route builds once per request, and the list callbacks' hooks run with it.

The route decides the surface (a public model list, or deployment information) and the shape (the Anthropic rule
`/v1/models` applies to its own response), so a callback infers neither. With no list callback registered, nothing
reads the context and every listing is LiteLLM's own.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import reduce
from typing import TYPE_CHECKING, Final, Literal, NoReturn, TypeAlias

from fastapi import Request
from pydantic import TypeAdapter, ValidationError

from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.request_routing import require_routing_context
from litellm.types.proxy.model_listing import ModelInfoResponse
from litellm.types.proxy.request_routing import RequestRoutingContext
from litellm.types.router import Deployment

if TYPE_CHECKING:
    from litellm.router import Router

ListingSurface: TypeAlias = Literal["public_list", "deployment_info"]
ListingShape: TypeAlias = Literal["anthropic", "openai", "google"]

LISTING_HOOKS: Final = (
    "async_filter_listed_models",
    "async_filter_listed_models_in_context",
    "listing_public_names",
    "listing_model_row",
    "listing_deployment",
)
_LISTED_MODEL_NAMES: Final = TypeAdapter(tuple[str, ...])


def listing_shape(request: Request | None) -> ListingShape:
    return "anthropic" if request is not None and request.headers.get("anthropic-version") is not None else "openai"


@dataclass(frozen=True, eq=False)
class ListingContext:
    """One listing request: a callback may key its own per-request memo on the object, which compares by identity"""

    caller: UserAPIKeyAuth
    surface: ListingSurface
    shape: ListingShape

    @property
    def routing(self) -> RequestRoutingContext:
        return require_routing_context(self.caller)


@dataclass(frozen=True, slots=True)
class MalformedListingFilterReturn:
    callback: str
    tag: Literal["malformed_listing_filter_return"] = "malformed_listing_filter_return"


async def _names_kept(
    callbacks: tuple[CustomLogger, ...], context: ListingContext, model_names: tuple[str, ...]
) -> tuple[str, ...] | MalformedListingFilterReturn:
    if not callbacks or not model_names:
        return model_names
    returned: Final = await callbacks[0].async_filter_listed_models_in_context(context, model_names)
    try:
        kept: Final = frozenset(_LISTED_MODEL_NAMES.validate_python(returned))
    except ValidationError:
        return MalformedListingFilterReturn(callback=type(callbacks[0]).__name__)
    return await _names_kept(callbacks[1:], context, tuple(name for name in model_names if name in kept))


def _raise_malformed_listing_filter_return(error: MalformedListingFilterReturn) -> NoReturn:
    raise ProxyException(
        message=f"{error.callback}.async_filter_listed_models must return a sequence of model names",
        type=ProxyErrorTypes.internal_server_error,
        param=None,
        code=500,
    )


@dataclass(slots=True)
class ListingCallbacks:
    """A request's listing context with the registered list callbacks, each hook run in registration order"""

    context: ListingContext
    callbacks: tuple[CustomLogger, ...]
    filters: tuple[CustomLogger, ...] = ()
    _public_names: Mapping[str, str] | None = field(default=None, init=False, repr=False)

    async def hidden(self, model_names: Sequence[str]) -> frozenset[str]:
        if not self.filters:
            return frozenset()
        candidates: Final = tuple(model_names)
        kept: Final = await _names_kept(self.filters, self.context, candidates)
        if isinstance(kept, MalformedListingFilterReturn):
            _raise_malformed_listing_filter_return(kept)
        return frozenset(candidates).difference(kept)

    def public_names(
        self, llm_router: "Router | None", base_names: Callable[[], Mapping[str, str]]
    ) -> Mapping[str, str]:
        if self._public_names is None:
            self._public_names = reduce(
                lambda names, callback: callback.listing_public_names(self.context, llm_router, names),
                self.callbacks,
                base_names(),
            )
        return self._public_names

    def row(self, model_id: str, llm_router: "Router | None", row: ModelInfoResponse) -> ModelInfoResponse:
        return reduce(
            lambda current, callback: callback.listing_model_row(self.context, model_id, llm_router, current),
            self.callbacks,
            row,
        )

    def deployment(self, model_name: str, llm_router: "Router", deployment: Deployment | None) -> Deployment | None:
        return reduce(
            lambda current, callback: callback.listing_deployment(self.context, model_name, llm_router, current),
            self.callbacks,
            deployment,
        )
