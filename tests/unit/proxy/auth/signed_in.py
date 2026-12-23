"""The routing context sign-in prepares, for tests that hand an auth object straight to code that runs after it"""

from collections.abc import Awaitable, Callable, Mapping
from typing import Final

from fastapi import Request

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import get_request_route
from litellm.proxy.auth.request_routing import prepare_request_routing, with_routing
from litellm.proxy.auth.user_api_key_auth import (
    _read_request_body_deferring_parse_failure,  # pyright: ignore[reportPrivateUsage]  # the body sign-in itself reads
)
from litellm.types.proxy.request_routing import RequestRoutingHooks


async def signed_in(
    user_api_key_dict: UserAPIKeyAuth,
    request: Request | None = None,
    request_data: Mapping[str, object] | None = None,
    route: str | None = None,
    hooks: RequestRoutingHooks = RequestRoutingHooks(),
) -> UserAPIKeyAuth:
    """``user_api_key_dict`` as sign-in returns it for ``request`` and its body: carrying the routing context of the
    request's, key's, team's and project's tags"""
    request_route: Final = route if route is not None else (get_request_route(request) if request is not None else "/")
    prepared: Final = await prepare_request_routing(
        request=request,
        request_data=request_data if request_data is not None else {},
        route=request_route,
        user_api_key_dict=user_api_key_dict,
        hooks=hooks,
    )
    return with_routing(user_api_key_dict, prepared)


def signed_in_override(caller: UserAPIKeyAuth) -> Callable[[Request], Awaitable[UserAPIKeyAuth]]:
    """A ``user_api_key_auth`` override returning ``caller`` as sign-in does, for the request and the body sign-in
    reads"""

    async def sign_in(request: Request) -> UserAPIKeyAuth:
        body, _ = await _read_request_body_deferring_parse_failure(request=request)
        return await signed_in(caller, request, body)

    return sign_in
