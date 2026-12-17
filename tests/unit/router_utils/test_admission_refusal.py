import asyncio
import logging
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Final
from uuid import uuid4

import pytest

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.exceptions import MidStreamFallbackError
from litellm.router_utils.admission_refusal import is_admission_refusal, mark_admission_refusal
from litellm.router_utils.cooldown_handlers import get_cooldown_deployments

REFUSED_DEPLOYMENT = "org-a"
OTHER_DEPLOYMENT = "org-b"


class _RefusesOneDeployment(CustomLogger):
    def __init__(self, refusal: Callable[[], Exception]) -> None:
        super().__init__()
        self.refusal = refusal
        self.attempts: tuple[str, ...] = ()
        self.raised: tuple[Exception, ...] = ()

    async def async_pre_call_check(self, deployment: Mapping[str, object], parent_otel_span: object) -> None:
        match deployment:
            case {"model_info": {"id": str() as deployment_id}}:
                self.attempts = (*self.attempts, deployment_id)
            case _:
                raise AssertionError(f"router passed a deployment without an id: {deployment}")
        if deployment_id != REFUSED_DEPLOYMENT:
            return None
        refusal = self.refusal()
        self.raised = (*self.raised, refusal)
        raise refusal


class _AdmitsOnlyTheFirstAttempt(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.attempts: tuple[str, ...] = ()
        self.raised: tuple[Exception, ...] = ()

    async def async_pre_call_check(self, deployment: Mapping[str, object], parent_otel_span: object) -> None:
        match deployment:
            case {"model_info": {"id": str() as deployment_id}}:
                self.attempts = (*self.attempts, deployment_id)
            case _:
                raise AssertionError(f"router passed a deployment without an id: {deployment}")
        if len(self.attempts) == 1:
            return None
        refusal = _marked(litellm.RateLimitError(message="bucket full", llm_provider="openai", model="gpt-5.6"))
        self.raised = (*self.raised, refusal)
        raise refusal


def _mock_deployment(model_name: str, deployment_id: str, mock_response: str, weight: int = 1) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": "openai/gpt-5.6",
            "api_key": "sk-fake",
            "mock_response": mock_response,
            "weight": weight,
        },
        "model_info": {"id": deployment_id},
    }


def _router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "claude",
                "litellm_params": {"model": "openai/gpt-5.6", "api_key": "sk-fake", "weight": 1, "mock_response": "a"},
                "model_info": {"id": REFUSED_DEPLOYMENT},
            },
            {
                "model_name": "claude",
                "litellm_params": {"model": "openai/gpt-5.6", "api_key": "sk-fake", "weight": 0, "mock_response": "b"},
                "model_info": {"id": OTHER_DEPLOYMENT},
            },
            {
                "model_name": "claude-fallback",
                "litellm_params": {"model": "openai/gpt-5.6", "api_key": "sk-fake", "mock_response": "fallback"},
                "model_info": {"id": "fallback"},
            },
        ],
        num_retries=2,
        retry_after=0,
        fallbacks=[{"claude": ["claude-fallback"]}],
    )


def _marked(exception: Exception) -> Exception:
    mark_admission_refusal(exception)
    return exception


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    (
        pytest.param(
            lambda: _marked(litellm.RateLimitError(message="bucket full", llm_provider="openai", model="gpt-5.6")),
            id="rate_limit",
        ),
        pytest.param(
            lambda: _marked(
                litellm.ServiceUnavailableError(message="limiter unverifiable", llm_provider="openai", model="gpt-5.6")
            ),
            id="service_unavailable",
        ),
    ),
)
async def test_marked_admission_refusal_is_final_with_no_retry_fallback_or_cooldown(
    monkeypatch: pytest.MonkeyPatch, refusal: Callable[[], Exception]
):
    admission = _RefusesOneDeployment(refusal)
    monkeypatch.setattr(litellm, "callbacks", [admission])
    router = _router()

    with pytest.raises(type(refusal())) as refused:
        await router.acompletion(model="claude", messages=[{"role": "user", "content": "hi"}])

    assert admission.raised == (refused.value,)
    assert admission.attempts == (REFUSED_DEPLOYMENT,)
    assert get_cooldown_deployments(router, parent_otel_span=None) == []


class _TracebackCounter(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.tracebacks = 0

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith("Traceback"):
            self.tracebacks += 1


@pytest.mark.asyncio
async def test_marked_admission_refusal_logs_no_router_traceback_at_debug(monkeypatch: pytest.MonkeyPatch):
    from litellm._logging import verbose_router_logger

    admission = _RefusesOneDeployment(
        lambda: _marked(litellm.RateLimitError(message="bucket full", llm_provider="openai", model="gpt-5.6"))
    )
    monkeypatch.setattr(litellm, "callbacks", [admission])
    counter = _TracebackCounter()
    previous_level = verbose_router_logger.level
    verbose_router_logger.addHandler(counter)
    verbose_router_logger.setLevel(logging.DEBUG)
    try:
        with pytest.raises(litellm.RateLimitError):
            await _router().acompletion(model="claude", messages=[{"role": "user", "content": "hi"}])
    finally:
        verbose_router_logger.removeHandler(counter)
        verbose_router_logger.setLevel(previous_level)

    assert counter.tracebacks == 0


@pytest.mark.asyncio
async def test_unmarked_pre_call_rate_limit_still_cools_down_and_moves_to_another_deployment(
    monkeypatch: pytest.MonkeyPatch,
):
    admission = _RefusesOneDeployment(
        lambda: litellm.RateLimitError(message="deployment rpm", llm_provider="openai", model="gpt-5.6")
    )
    monkeypatch.setattr(litellm, "callbacks", [admission])
    router = _router()

    response = await router.acompletion(model="claude", messages=[{"role": "user", "content": "hi"}])

    assert response.choices[0].message.content == "b"
    assert admission.attempts == (REFUSED_DEPLOYMENT, OTHER_DEPLOYMENT)
    assert get_cooldown_deployments(router, parent_otel_span=None) == [REFUSED_DEPLOYMENT]


@pytest.mark.asyncio
async def test_refusal_on_a_retry_after_an_upstream_failure_ends_the_request_with_no_further_attempt(
    monkeypatch: pytest.MonkeyPatch,
):
    admission = _AdmitsOnlyTheFirstAttempt()
    monkeypatch.setattr(litellm, "callbacks", [admission])
    router = Router(
        model_list=[
            _mock_deployment("claude", "upstream-fails", "litellm.InternalServerError"),
            _mock_deployment("claude-fallback", "fallback", "fallback"),
        ],
        num_retries=2,
        retry_after=0,
        fallbacks=[{"claude": ["claude-fallback"]}],
    )

    with pytest.raises(litellm.RateLimitError) as refused:
        await router.acompletion(model="claude", messages=[{"role": "user", "content": "hi"}])

    assert admission.raised == (refused.value,)
    assert admission.attempts == ("upstream-fails", "upstream-fails")


@pytest.mark.asyncio
async def test_refusal_on_a_fallback_hop_ends_the_request_with_no_further_fallback_or_cooldown(
    monkeypatch: pytest.MonkeyPatch,
):
    admission = _RefusesOneDeployment(
        lambda: _marked(litellm.RateLimitError(message="bucket full", llm_provider="openai", model="gpt-5.6"))
    )
    monkeypatch.setattr(litellm, "callbacks", [admission])
    router = Router(
        model_list=[
            _mock_deployment("claude", "upstream-fails", "litellm.InternalServerError"),
            _mock_deployment("claude-fallback", REFUSED_DEPLOYMENT, "fallback"),
            _mock_deployment("claude-last", "last-resort", "last"),
        ],
        num_retries=0,
        fallbacks=[{"claude": ["claude-fallback", "claude-last"]}],
    )

    with pytest.raises(litellm.RateLimitError) as refused:
        await router.acompletion(model="claude", messages=[{"role": "user", "content": "hi"}])

    assert admission.raised == (refused.value,)
    assert admission.attempts == ("upstream-fails", REFUSED_DEPLOYMENT)
    assert REFUSED_DEPLOYMENT not in get_cooldown_deployments(router, parent_otel_span=None)


@pytest.mark.asyncio
async def test_refusal_on_a_weighted_failover_pick_ends_the_request_with_no_cross_group_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    admission = _RefusesOneDeployment(
        lambda: _marked(litellm.RateLimitError(message="bucket full", llm_provider="openai", model="gpt-5.6"))
    )
    monkeypatch.setattr(litellm, "callbacks", [admission])
    router = Router(
        model_list=[
            _mock_deployment("claude", "upstream-fails", "litellm.InternalServerError"),
            _mock_deployment("claude", REFUSED_DEPLOYMENT, "never served", weight=0),
            _mock_deployment("claude-fallback", "fallback", "fallback"),
        ],
        num_retries=0,
        enable_weighted_failover=True,
        fallbacks=[{"claude": ["claude-fallback"]}],
    )

    with pytest.raises(litellm.RateLimitError) as refused:
        await router.acompletion(model="claude", messages=[{"role": "user", "content": "hi"}])

    assert admission.raised == (refused.value,)
    assert admission.attempts == ("upstream-fails", REFUSED_DEPLOYMENT)


class _FailureSpy(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: tuple[BaseException, ...] = ()

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        exception: Final = kwargs.get("exception")
        if isinstance(exception, BaseException):
            self.failures = (*self.failures, exception)


async def _drain_background_tasks() -> None:
    pending: Final = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    if pending:
        await asyncio.wait(pending, timeout=10)


@pytest.mark.asyncio
@pytest.mark.parametrize(("marked", "dispatched"), ((True, ()), (False, ("refusal",))), ids=("marked", "unmarked"))
async def test_pre_call_admission_refusal_on_a_logged_request_dispatches_no_failure(
    monkeypatch: pytest.MonkeyPatch, marked: bool, dispatched: tuple[str, ...]
):
    def refusal() -> Exception:
        error: Final = litellm.ServiceUnavailableError(
            message="limiter unverifiable", llm_provider="openai", model="gpt-5.6"
        )
        return _marked(error) if marked else error

    admission: Final = _RefusesOneDeployment(refusal)
    spy: Final = _FailureSpy()
    monkeypatch.setattr(litellm, "callbacks", [admission, spy])
    router: Final = Router(
        model_list=[
            _mock_deployment("claude", REFUSED_DEPLOYMENT, "never served"),
            _mock_deployment("claude", OTHER_DEPLOYMENT, "never served", weight=0),
        ],
        num_retries=0,
    )
    logging_obj, data = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="claude",
        messages=[{"role": "user", "content": "hi"}],
        litellm_call_id=uuid4().hex,
        metadata={},
    )

    with pytest.raises(litellm.ServiceUnavailableError) as refused:
        await router.acompletion(**data, litellm_logging_obj=logging_obj)
    await _drain_background_tasks()

    assert admission.raised == (refused.value,)
    assert tuple("refusal" for failure in spy.failures if failure is refused.value) == dispatched


def _refusal(marked: bool) -> Exception:
    refusal: Final = litellm.RateLimitError(message="bucket full", model="glm", llm_provider="anthropic")
    if marked:
        mark_admission_refusal(refusal)
    return refusal


def _carried_by_a_stream_fallback(inner: Exception) -> Exception:
    return MidStreamFallbackError(
        message="stream fallback", model="glm", llm_provider="anthropic", original_exception=inner
    )


def _raised_from(inner: Exception) -> Exception:
    outer: Final = RuntimeError("raised from")
    outer.__cause__ = inner
    return outer


def _raised_while_handling(inner: Exception) -> Exception:
    outer: Final = ValueError("raised while handling")
    outer.__context__ = inner
    return outer


def _unrelated_503_raised_from_none_while_handling(inner: Exception) -> Exception:
    try:
        raise inner
    except Exception:
        try:
            raise litellm.ServiceUnavailableError(
                message="upstream down", model="glm", llm_provider="anthropic"
            ) from None
        except litellm.ServiceUnavailableError as unrelated:
            return unrelated


@pytest.mark.parametrize(
    ("wrap", "marked", "expected"),
    [
        (lambda refusal: _raised_from(_carried_by_a_stream_fallback(refusal)), True, True),
        (lambda refusal: _carried_by_a_stream_fallback(_raised_from(refusal)), True, True),
        (lambda refusal: _raised_from(_carried_by_a_stream_fallback(refusal)), False, False),
        (lambda refusal: _raised_while_handling(_carried_by_a_stream_fallback(refusal)), True, False),
        (_unrelated_503_raised_from_none_while_handling, True, False),
    ],
    ids=[
        "marked-under-stream-fallback-under-cause",
        "marked-under-cause-under-stream-fallback",
        "unmarked-under-stream-fallback-under-cause",
        "marked-only-as-the-error-being-handled",
        "marked-only-as-the-error-being-handled-from-none",
    ],
)
def test_a_refusal_wrapped_two_levels_deep_is_still_a_refusal(
    wrap: Callable[[Exception], Exception], marked: bool, expected: bool
) -> None:
    """The router carries a failure on in wrappers of different types: a stream fallback error's original
    exception, or an exception raised from it. A marked refusal under two such wrappers is still a refusal, and an
    unmarked error under the same wrappers is not. A new error raised while a refusal was being handled is its own
    failure, not the refusal."""
    assert is_admission_refusal(wrap(_refusal(marked))) is expected


def test_an_unmarked_cyclic_exception_chain_is_not_a_refusal() -> None:
    """Two errors each raised from the other form a cycle; the refusal check ends on it and finds no mark."""
    first: Final = ValueError("first")
    second: Final = ValueError("second")
    first.__cause__ = second
    second.__cause__ = first

    assert is_admission_refusal(first) is False
