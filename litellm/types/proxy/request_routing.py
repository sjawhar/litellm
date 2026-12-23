"""The routing inputs sign-in prepares once for a request, and the two callables a deployment registers for them.

``RequestRoutingContext`` sits on the request-scoped ``UserAPIKeyAuth`` (never the cached key object). Every model
check, the request setup and the router read it, and nothing writes it after sign-in.
"""

from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from pydantic import ConfigDict

from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.router import Deployment


class RequestRoutingContext(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    selected_account: str | None
    routing_tags: tuple[str, ...]
    inherited_tags: tuple[str, ...]
    provider_hint: str | None


@dataclass(frozen=True, slots=True)
class AccountSelection:
    account: str | None
    provider_hint: str | None = None


@dataclass(frozen=True, slots=True)
class AccountRefusal:
    message: str


AccountPolicyResult: TypeAlias = AccountSelection | AccountRefusal


class AccountPolicy(Protocol):
    def __call__(self, routing_tags: tuple[str, ...], /) -> AccountPolicyResult: ...


PreflightTargetKind: TypeAlias = Literal[
    "deployment_id", "batch_member", "fallback", "saved_fallback", "account_candidate"
]


@dataclass(frozen=True, slots=True)
class PreflightTarget:
    kind: PreflightTargetKind
    model: str
    deployment: Deployment | None


@dataclass(frozen=True, slots=True)
class PreflightRefusal:
    message: str


class Preflight(Protocol):
    """Check a named target or a candidate; a candidate refusal removes that deployment from the pool."""

    def __call__(
        self, context: RequestRoutingContext, target: PreflightTarget, route: str, /
    ) -> PreflightRefusal | None: ...


@dataclass(frozen=True, slots=True)
class RequestRoutingHooks:
    account_policy: AccountPolicy | None = None
    preflight: Preflight | None = None
