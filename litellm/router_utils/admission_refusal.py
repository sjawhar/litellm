"""A refusal a router callback raises when it declines the deployment the router picked, before the provider call.

The decision is about the request, not the deployment's health, so the router passes it straight to the caller: it
does not cool the deployment down, retry the call, fall back to another model group, or log it as a deployment
failure. The exception is tagged rather than wrapped so its type and the client-facing error stay unchanged.
"""

from itertools import chain
from typing import Final

_ADMISSION_REFUSAL_ATTR: Final = "_litellm_deployment_admission_refusal"
# How many wrapping links is_admission_refusal follows from the exception it is given.
_MAX_WRAPPING_LINKS: Final = 8


def mark_admission_refusal(exception: BaseException) -> None:
    setattr(exception, _ADMISSION_REFUSAL_ATTR, True)


def is_admission_refusal(exception: BaseException) -> bool:
    """Whether ``exception`` is a marked refusal, or wraps one.

    The router carries a failure on in wrappers -- a MidStreamFallbackError's ``original_exception``, or an
    exception raised from it (``__cause__``) -- so a refusal stays a refusal however it was wrapped. An exception
    merely raised while a refusal was being handled (``__context__``) is its own failure, not the refusal. The walk
    follows at most _MAX_WRAPPING_LINKS links and visits each exception once, so a cyclic chain ends.
    """
    return _marked_within((exception,), frozenset(), _MAX_WRAPPING_LINKS)


def _marked_within(frontier: tuple[BaseException, ...], seen: frozenset[int], links_left: int) -> bool:
    if any(getattr(candidate, _ADMISSION_REFUSAL_ATTR, False) is True for candidate in frontier):
        return True
    if links_left == 0:
        return False
    seen_now: Final = seen | frozenset(map(id, frontier))
    wrapped: Final = tuple(
        {
            id(candidate): candidate
            for candidate in chain.from_iterable(map(_wrapped_by, frontier))
            if id(candidate) not in seen_now
        }.values()
    )
    return bool(wrapped) and _marked_within(wrapped, seen_now, links_left - 1)


def _wrapped_by(exception: BaseException) -> tuple[BaseException, ...]:
    links: Final = (getattr(exception, "original_exception", None), exception.__cause__)
    return tuple(link for link in links if isinstance(link, BaseException))
