"""Importable routing callables, so a test can load them through general_settings.request_routing like custom_auth"""

from typing import Final

from litellm.types.proxy.request_routing import (
    AccountPolicyResult,
    AccountSelection,
    PreflightRefusal,
    PreflightTarget,
    RequestRoutingContext,
)

seen: Final[list[str]] = []

_PROVIDERS: Final = {"account:astra-preview": "openai", "account:hdo": "anthropic"}


def account_policy(routing_tags: tuple[str, ...]) -> AccountPolicyResult:
    seen.append("account_policy")
    for tag in routing_tags:
        if tag in _PROVIDERS:
            return AccountSelection(account=tag.removeprefix("account:"), provider_hint=_PROVIDERS[tag])
    return AccountSelection(account=None)


def preflight(context: RequestRoutingContext, target: PreflightTarget, route: str) -> PreflightRefusal | None:
    seen.append("preflight")
    return None
