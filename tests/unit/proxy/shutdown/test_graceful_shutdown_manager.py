"""
Tests for GracefulShutdownManager.

These verify the drain logic that lets a pod terminate as soon as its real
in-flight work is done (bounded by GRACEFUL_SHUTDOWN_TIMEOUT) rather than
sleeping for a fixed worst-case duration.
"""

import asyncio
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Final

import httpx
import pytest
from starlette.types import Message, Receive, Scope, Send

from litellm._logging import verbose_proxy_logger
from litellm.proxy.shutdown.graceful_shutdown_manager import (
    DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT,
    GracefulShutdownManager,
)

_POLL = 0.25


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("GRACEFUL_SHUTDOWN_MIN_SECONDS", raising=False)
    GracefulShutdownManager.reset()
    yield
    GracefulShutdownManager.reset()


def _counter_that_drains_after(calls_before_zero: int):
    """Return a count_fn that reports N in-flight until it has been polled
    `calls_before_zero` times, then reports 0."""
    state = {"polls": 0}

    def count_fn() -> int:
        state["polls"] += 1
        return 0 if state["polls"] > calls_before_zero else 3

    return count_fn


class _Clock:
    """Fake monotonic clock: sleep() advances it and runs the actions scheduled up to the new time."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now
        self._due: dict[float, Callable[[], Awaitable[None]]] = {}

    def __call__(self) -> float:
        return self.now

    def at(self, when: float, action: Callable[[], Awaitable[None]]) -> None:
        self._due[when] = action

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        for due in sorted(t for t in self._due if t <= self.now):
            await self._due.pop(due)()
        await asyncio.sleep(0)


def _http_scope(http_version: str = "1.1") -> Scope:
    return {"type": "http", "http_version": http_version, "method": "GET", "path": "/", "headers": []}


async def _receive() -> Message:
    return {"type": "http.request", "body": b"", "more_body": False}


async def _discard(message: Message) -> None:
    return None


def _recording_send() -> tuple[list[Message], Send]:
    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    return sent, send


def _start(*headers: tuple[bytes, bytes]) -> Message:
    return {"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain"), *headers]}


def _body(data: bytes, *, more_body: bool) -> Message:
    return {"type": "http.response.body", "body": data, "more_body": more_body}


def _connection_headers(message: Message) -> list[tuple[bytes, bytes]]:
    return [(name.lower(), value) for name, value in message["headers"] if name.lower() == b"connection"]


async def _send_through_middleware(
    messages: Sequence[Message], *, http_version: str = "1.1", clock: Callable[[], float] = time.monotonic
) -> list[Message]:
    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

    sent, record = _recording_send()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        for message in messages:
            await send(message)

    await DrainConnectionCloseMiddleware(app, clock=clock)(_http_scope(http_version), _receive, record)
    return sent


class _HeldResponse:
    """A response sent through DrainConnectionCloseMiddleware whose last body message waits for finish()."""

    def __init__(self, clock: _Clock, http_version: str = "1.1") -> None:
        self._clock = clock
        self._http_version = http_version
        self._started = asyncio.Event()
        self._release = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def open(self) -> None:
        from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

        middleware = DrainConnectionCloseMiddleware(self._app, clock=self._clock)
        self._task = asyncio.create_task(middleware(_http_scope(self._http_version), _receive, _discard))
        await self._started.wait()

    async def finish(self) -> None:
        assert self._task is not None, "finish() called before open()"
        self._release.set()
        await self._task

    def is_open(self) -> bool:
        return self._task is not None and not self._task.done()

    async def _app(self, scope: Scope, receive: Receive, send: Send) -> None:
        await send(_start())
        self._started.set()
        await self._release.wait()
        await send(_body(b"done", more_body=False))


async def _drain(
    clock: _Clock,
    count_fn: Callable[[], int],
    *,
    exclude_self: bool = False,
    timeout: float | None = 10,
    min_seconds: float = 0.0,
) -> int:
    return await asyncio.wait_for(
        GracefulShutdownManager.wait_for_drain(
            timeout=timeout,
            exclude_self=exclude_self,
            count_fn=count_fn,
            poll_interval=_POLL,
            min_seconds=min_seconds,
            clock=clock,
            sleep=clock.sleep,
        ),
        timeout=5,
    )


# ── shutdown flag ───────────────────────────────────────────────────────────


def test_not_shutting_down_by_default():
    assert GracefulShutdownManager.is_shutting_down() is False


def test_start_shutdown_sets_flag():
    GracefulShutdownManager.start_shutdown()
    assert GracefulShutdownManager.is_shutting_down() is True


def test_start_shutdown_is_idempotent_and_does_not_reset_clock():
    GracefulShutdownManager.start_shutdown()
    first = GracefulShutdownManager._shutdown_started_at
    time.sleep(0.01)
    GracefulShutdownManager.start_shutdown()
    assert GracefulShutdownManager._shutdown_started_at == first


def test_reset_clears_flag():
    GracefulShutdownManager.start_shutdown()
    GracefulShutdownManager.reset()
    assert GracefulShutdownManager.is_shutting_down() is False


# ── timeout config ────────────────────────────────────────────────────────────


def test_timeout_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("GRACEFUL_SHUTDOWN_TIMEOUT", raising=False)
    assert GracefulShutdownManager.get_timeout() == DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT


def test_timeout_reads_env(monkeypatch):
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "5")
    assert GracefulShutdownManager.get_timeout() == 5.0


def test_timeout_falls_back_on_garbage(monkeypatch):
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "not-a-number")
    assert GracefulShutdownManager.get_timeout() == DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT


def test_min_seconds_is_zero_when_unset():
    assert GracefulShutdownManager.get_min_seconds() == 0.0


def test_min_seconds_reads_env_on_each_call(monkeypatch):
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_MIN_SECONDS", "2")
    assert GracefulShutdownManager.get_min_seconds() == 2.0
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_MIN_SECONDS", "0.5")
    assert GracefulShutdownManager.get_min_seconds() == 0.5


@pytest.mark.parametrize("raw", ["abc", "nan", "inf", "-1"])
def test_min_seconds_falls_back_to_zero_and_warns_on_invalid_value(monkeypatch, raw):
    logged: list[tuple[object, ...]] = []
    monkeypatch.setattr(verbose_proxy_logger, "warning", lambda *args, **kwargs: logged.append(args))
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_MIN_SECONDS", raw)
    assert GracefulShutdownManager.get_min_seconds() == 0.0
    assert len(logged) == 1, logged


# ── wait_for_drain ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_returns_immediately_when_already_drained():
    start = time.monotonic()
    drained = await GracefulShutdownManager.wait_for_drain(
        timeout=10, count_fn=lambda: 0
    )
    assert drained == 0
    assert time.monotonic() - start < 0.5


@pytest.mark.asyncio
async def test_waits_until_counter_reaches_zero_then_returns_drained_count():
    count_fn = _counter_that_drains_after(calls_before_zero=3)
    drained = await GracefulShutdownManager.wait_for_drain(
        timeout=10, count_fn=count_fn
    )
    assert drained == 3


@pytest.mark.asyncio
async def test_times_out_when_counter_never_drains():
    start = time.monotonic()
    drained = await GracefulShutdownManager.wait_for_drain(
        timeout=0.3, count_fn=lambda: 2
    )
    elapsed = time.monotonic() - start
    assert 0.3 <= elapsed < 2.0
    assert drained == 0


@pytest.mark.asyncio
async def test_zero_timeout_does_not_block():
    start = time.monotonic()
    drained = await GracefulShutdownManager.wait_for_drain(
        timeout=0, count_fn=lambda: 5
    )
    assert time.monotonic() - start < 0.2
    assert drained == 5


@pytest.mark.asyncio
async def test_exclude_self_treats_one_inflight_as_drained():
    """The /health/drain request counts itself, so a steady count of 1 must be
    treated as fully drained rather than timing out."""
    start = time.monotonic()
    drained = await GracefulShutdownManager.wait_for_drain(
        timeout=5, exclude_self=True, count_fn=lambda: 1
    )
    assert time.monotonic() - start < 0.5
    assert drained == 0


@pytest.mark.asyncio
async def test_without_exclude_self_one_inflight_blocks_until_timeout():
    start = time.monotonic()
    await GracefulShutdownManager.wait_for_drain(timeout=0.3, count_fn=lambda: 1)
    assert time.monotonic() - start >= 0.3


@pytest.mark.asyncio
async def test_drain_by_default_waits_for_a_request_open_inside_the_drain_middleware(monkeypatch):
    monkeypatch.delenv("GRACEFUL_SHUTDOWN_TIMEOUT", raising=False)
    clock: Final = _Clock()
    response: Final = _HeldResponse(clock)
    await response.open()
    clock.at(3.0, response.finish)
    drained: Final = await asyncio.wait_for(
        GracefulShutdownManager.wait_for_drain(poll_interval=_POLL, clock=clock, sleep=clock.sleep), timeout=5
    )
    assert drained == 1
    assert 3.0 <= clock.now < 3.0 + _POLL


@pytest.mark.asyncio
async def test_second_drain_is_a_noop_so_window_is_not_doubled():
    """preStop /health/drain and the lifespan SIGTERM handler both drain; the
    second call must return immediately rather than waiting another full
    timeout (which would require doubling terminationGracePeriodSeconds)."""
    await GracefulShutdownManager.wait_for_drain(timeout=0.2, count_fn=lambda: 1)

    start = time.monotonic()
    drained = await GracefulShutdownManager.wait_for_drain(
        timeout=5, count_fn=lambda: 1
    )
    assert time.monotonic() - start < 0.1
    assert drained == 0


@pytest.mark.asyncio
async def test_emits_periodic_drain_waiting_log_while_waiting():
    """With a zero log interval, the periodic drain_waiting branch runs on each
    poll until the counter finally drains."""
    count_fn = _counter_that_drains_after(calls_before_zero=2)
    drained = await GracefulShutdownManager.wait_for_drain(
        timeout=10, count_fn=count_fn, poll_interval=0, log_interval=0
    )
    assert drained == 3


@pytest.mark.asyncio
async def test_drain_without_min_seconds_returns_at_once_on_the_injected_clock():
    clock = _Clock()
    drained = await _drain(clock, count_fn=lambda: 0)
    assert drained == 0
    assert clock.now == 0.0


@pytest.mark.asyncio
async def test_drain_holds_until_min_seconds_since_shutdown_started():
    clock = _Clock()
    GracefulShutdownManager.start_shutdown(clock=clock)
    await _drain(clock, count_fn=lambda: 0, min_seconds=2)
    assert 2.0 <= clock.now < 2.0 + _POLL


@pytest.mark.asyncio
async def test_drain_holds_until_min_seconds_after_the_last_kept_alive_response_ends():
    clock = _Clock()
    response = _HeldResponse(clock)
    await response.open()
    GracefulShutdownManager.start_shutdown(clock=clock)
    clock.at(3.0, response.finish)
    await _drain(clock, count_fn=lambda: 2 if response.is_open() else 1, exclude_self=True, min_seconds=2)
    assert 5.0 <= clock.now < 5.0 + _POLL


@pytest.mark.asyncio
async def test_drain_holds_while_a_kept_alive_response_is_open_with_no_other_request_in_flight():
    clock: Final = _Clock()
    response: Final = _HeldResponse(clock)
    await response.open()
    GracefulShutdownManager.start_shutdown(clock=clock)
    clock.at(3.0, response.finish)
    await _drain(clock, count_fn=lambda: 1, exclude_self=True, min_seconds=2)
    assert 5.0 <= clock.now < 5.0 + _POLL


@pytest.mark.asyncio
async def test_drain_min_seconds_hold_is_capped_by_the_shutdown_timeout(monkeypatch):
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "4")
    clock = _Clock()
    response = _HeldResponse(clock)
    await response.open()
    GracefulShutdownManager.start_shutdown(clock=clock)
    clock.at(3.0, response.finish)
    await _drain(
        clock, count_fn=lambda: 2 if response.is_open() else 1, exclude_self=True, timeout=None, min_seconds=2
    )
    assert 4.0 <= clock.now < 4.0 + _POLL


@pytest.mark.asyncio
async def test_drain_with_a_nan_timeout_times_out_at_the_default_and_warns(monkeypatch):
    logged: list[tuple[object, ...]] = []
    monkeypatch.setattr(verbose_proxy_logger, "warning", lambda *args, **kwargs: logged.append(args))
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "nan")
    clock = _Clock()
    GracefulShutdownManager.start_shutdown(clock=clock)
    await _drain(clock, count_fn=lambda: 1, timeout=None)
    assert DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT <= clock.now < DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT + _POLL
    assert any("'nan'" in repr(args) for args in logged), logged


@pytest.mark.asyncio
async def test_drain_with_min_seconds_still_waits_for_in_flight_requests():
    clock = _Clock()
    GracefulShutdownManager.start_shutdown(clock=clock)
    await _drain(clock, count_fn=lambda: 1 if clock.now < 6.0 else 0, min_seconds=2)
    assert 6.0 <= clock.now < 6.0 + _POLL


@pytest.mark.asyncio
async def test_drain_does_not_hold_after_a_response_that_closed_its_connection():
    clock = _Clock()
    GracefulShutdownManager.start_shutdown(clock=clock)
    response = _HeldResponse(clock)
    await response.open()
    clock.at(3.0, response.finish)
    await _drain(clock, count_fn=lambda: 1 if response.is_open() else 0, min_seconds=2)
    assert 3.0 <= clock.now < 3.0 + _POLL


@pytest.mark.asyncio
async def test_drain_counts_min_seconds_from_shutdown_when_the_last_kept_alive_response_ended_earlier():
    clock = _Clock(now=-1.0)
    await _send_through_middleware([_start(), _body(b"done", more_body=False)], clock=clock)
    assert GracefulShutdownManager.last_kept_alive_response_ended_at() == -1.0
    clock.now = 0.0
    GracefulShutdownManager.start_shutdown(clock=clock)
    await _drain(clock, count_fn=lambda: 0, min_seconds=2)
    assert 2.0 <= clock.now < 2.0 + _POLL


@pytest.mark.asyncio
async def test_drain_with_min_seconds_and_zero_timeout_returns_at_once():
    clock = _Clock()
    GracefulShutdownManager.start_shutdown(clock=clock)
    drained = await _drain(clock, count_fn=lambda: 0, timeout=0, min_seconds=2)
    assert drained == 0
    assert clock.now == 0.0


@pytest.mark.asyncio
async def test_drain_holds_after_an_http2_response_started_during_the_drain():
    clock = _Clock()
    GracefulShutdownManager.start_shutdown(clock=clock)
    response = _HeldResponse(clock, http_version="2")
    await response.open()
    clock.at(3.0, response.finish)
    await _drain(clock, count_fn=lambda: 1 if response.is_open() else 0, min_seconds=2)
    assert 5.0 <= clock.now < 5.0 + _POLL


@pytest.mark.asyncio
async def test_lifespan_drain_does_not_hold_the_minimum_from_the_environment(monkeypatch):
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_MIN_SECONDS", "2")
    clock = _Clock()
    GracefulShutdownManager.start_shutdown(clock=clock)
    drained = await asyncio.wait_for(
        GracefulShutdownManager.wait_for_drain(count_fn=lambda: 0, clock=clock, sleep=clock.sleep), timeout=5
    )
    assert drained == 0
    assert clock.now == 0.0


def _drain_call_at(clock: _Clock, at: float, *, exclude_self: bool) -> asyncio.Task[tuple[int, float]]:
    """A drain call that starts once the injected clock reaches ``at``, with the clock reading at its return."""
    started: Final = asyncio.Event()

    async def start() -> None:
        started.set()
        await asyncio.sleep(0)

    async def call() -> tuple[int, float]:
        await started.wait()
        drained: Final = await _drain(clock, count_fn=lambda: 99, exclude_self=exclude_self, timeout=0)
        return drained, clock.now

    clock.at(at, start)
    return asyncio.create_task(call())


@pytest.mark.asyncio
async def test_a_second_exclude_self_drain_joins_the_running_wait_and_returns_the_same_count():
    clock: Final = _Clock()
    GracefulShutdownManager.start_shutdown(clock=clock)
    second_call: Final = _drain_call_at(clock, 1.0, exclude_self=True)

    def count_fn() -> int:
        other_requests: Final = 2 if clock.now < 3.0 else 0
        drain_calls: Final = 1 if clock.now < 1.0 else 2
        return other_requests + drain_calls

    first: Final = await _drain(clock, count_fn=count_fn, exclude_self=True)
    first_at: Final = clock.now
    second, second_at = await asyncio.wait_for(second_call, timeout=5)

    assert first == 2
    assert second == 2
    assert 3.0 <= first_at < 3.0 + _POLL
    assert second_at == first_at


@pytest.mark.asyncio
async def test_lifespan_drain_returns_zero_at_once_while_a_drain_is_running():
    clock: Final = _Clock()
    GracefulShutdownManager.start_shutdown(clock=clock)
    lifespan_call: Final = _drain_call_at(clock, 1.0, exclude_self=False)

    def count_fn() -> int:
        other_requests: Final = 1 if clock.now < 3.0 else 0
        return other_requests + 1

    drained: Final = await _drain(clock, count_fn=count_fn, exclude_self=True)

    assert await asyncio.wait_for(lifespan_call, timeout=5) == (0, 1.0)
    assert drained == 1
    assert 3.0 <= clock.now < 3.0 + _POLL


@pytest.mark.asyncio
async def test_cancelling_one_waiting_drain_caller_does_not_cancel_the_others():
    clock: Final = _Clock()
    GracefulShutdownManager.start_shutdown(clock=clock)
    second_call: Final = _drain_call_at(clock, 1.0, exclude_self=True)

    def count_fn() -> int:
        other_requests: Final = 1 if clock.now < 3.0 else 0
        drain_calls: Final = 2 if 1.0 <= clock.now < 2.0 else 1
        return other_requests + drain_calls

    first_call: Final = asyncio.create_task(_drain(clock, count_fn=count_fn, exclude_self=True))

    async def cancel_first_call() -> None:
        first_call.cancel()
        await asyncio.sleep(0)

    clock.at(2.0, cancel_first_call)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first_call, timeout=5)
    second, second_at = await asyncio.wait_for(second_call, timeout=5)

    assert second == 1
    assert 3.0 <= second_at < 3.0 + _POLL


@pytest.mark.asyncio
@pytest.mark.skipif(sys.version_info < (3, 12), reason="asyncio.eager_task_factory is new in Python 3.12")
async def test_exclude_self_drain_returns_at_once_when_its_drain_task_starts_eagerly():
    clock: Final = _Clock()
    loop: Final = asyncio.get_running_loop()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        drained: Final = await _drain(clock, count_fn=lambda: 1, exclude_self=True)
    finally:
        loop.set_task_factory(None)
    assert drained == 0
    assert clock.now == 0.0


# ── remaining budget ──────────────────────────────────────────────────────────


def test_remaining_is_the_whole_timeout_before_shutdown_starts(monkeypatch):
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "30")
    assert GracefulShutdownManager.remaining() == 30.0


def test_remaining_counts_down_while_the_teardown_runs(monkeypatch):
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "30")
    elapsed = [0.0]
    GracefulShutdownManager.start_shutdown(clock=lambda: elapsed[0])

    elapsed[0] = 12.0
    assert GracefulShutdownManager.remaining(clock=lambda: elapsed[0]) == 18.0
    assert GracefulShutdownManager.remaining(5.0, clock=lambda: elapsed[0]) == 5.0

    elapsed[0] = 45.0
    assert GracefulShutdownManager.remaining(clock=lambda: elapsed[0]) == 0.0
    assert GracefulShutdownManager.remaining(5.0, clock=lambda: elapsed[0]) == 0.0


# ── drain connection close middleware ─────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("http_version", ["1.1", "1.0"])
async def test_response_started_during_drain_carries_a_single_connection_close(http_version):
    GracefulShutdownManager.start_shutdown()
    sent = await _send_through_middleware([_start(), _body(b"done", more_body=False)], http_version=http_version)
    assert _connection_headers(sent[0]) == [(b"connection", b"close")]


@pytest.mark.asyncio
async def test_streamed_response_during_drain_forwards_its_body_messages_unchanged():
    GracefulShutdownManager.start_shutdown()
    chunk, last = _body(b"a", more_body=True), _body(b"b", more_body=False)
    sent = await _send_through_middleware([_start(), chunk, last])
    assert _connection_headers(sent[0]) == [(b"connection", b"close")]
    assert len(sent) == 3
    assert sent[1] is chunk
    assert sent[2] is last


@pytest.mark.asyncio
async def test_response_started_before_drain_keeps_its_headers_when_it_ends_during_drain():
    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

    start = _start()
    sent, record = _recording_send()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await send(start)
        GracefulShutdownManager.start_shutdown()
        await send(_body(b"done", more_body=False))

    await DrainConnectionCloseMiddleware(app)(_http_scope(), _receive, record)
    assert sent[0] is start
    assert _connection_headers(sent[0]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([_start(), _body(b"ab", more_body=False)], id="plain"),
        pytest.param([_start(), _body(b"a", more_body=True), _body(b"b", more_body=False)], id="streamed"),
    ],
)
async def test_response_before_drain_forwards_every_message_unchanged(messages):
    sent = await _send_through_middleware(messages)
    assert len(sent) == len(messages)
    assert all(got is expected for got, expected in zip(sent, messages))


@pytest.mark.asyncio
async def test_drain_replaces_app_set_connection_headers_with_a_single_close():
    start = _start((b"connection", b"keep-alive"), (b"Connection", b"upgrade"))
    GracefulShutdownManager.start_shutdown()
    sent = await _send_through_middleware([start, _body(b"done", more_body=False)])
    assert [tuple(header) for header in sent[0]["headers"]] == [
        (b"content-type", b"text/plain"),
        (b"connection", b"close"),
    ]
    assert start["headers"] == [
        (b"content-type", b"text/plain"),
        (b"connection", b"keep-alive"),
        (b"Connection", b"upgrade"),
    ]


@pytest.mark.asyncio
async def test_http2_response_during_drain_keeps_its_headers_and_counts_as_kept_alive():
    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

    GracefulShutdownManager.start_shutdown()
    clock = _Clock(now=1.0)
    start = _start()
    observed: list[int] = []
    sent, record = _recording_send()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        observed.append(GracefulShutdownManager.open_kept_alive_responses())
        await send(start)
        observed.append(GracefulShutdownManager.open_kept_alive_responses())
        await send(_body(b"a", more_body=True))
        observed.append(GracefulShutdownManager.open_kept_alive_responses())
        clock.now = 4.0
        await send(_body(b"b", more_body=False))
        observed.append(GracefulShutdownManager.open_kept_alive_responses())

    await DrainConnectionCloseMiddleware(app, clock=clock)(_http_scope("2"), _receive, record)
    assert sent[0] is start
    assert _connection_headers(start) == []
    assert observed == [0, 1, 1, 0]
    assert GracefulShutdownManager.last_kept_alive_response_ended_at() == 4.0


@pytest.mark.asyncio
async def test_kept_alive_response_is_open_until_its_last_body_message():
    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

    clock = _Clock(now=1.0)
    observed: list[int] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        observed.append(GracefulShutdownManager.open_kept_alive_responses())
        await send(_start())
        observed.append(GracefulShutdownManager.open_kept_alive_responses())
        await send(_body(b"a", more_body=True))
        observed.append(GracefulShutdownManager.open_kept_alive_responses())
        clock.now = 7.5
        await send(_body(b"b", more_body=False))
        observed.append(GracefulShutdownManager.open_kept_alive_responses())

    await DrainConnectionCloseMiddleware(app, clock=clock)(_http_scope(), _receive, _discard)
    assert observed == [0, 1, 1, 0]
    assert GracefulShutdownManager.open_kept_alive_responses() == 0
    assert GracefulShutdownManager.last_kept_alive_response_ended_at() == 7.5


@pytest.mark.asyncio
async def test_kept_alive_response_whose_app_raises_mid_response_ends_once():
    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

    clock = _Clock(now=1.0)
    open_before_raise: list[int] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await send(_start())
        open_before_raise.append(GracefulShutdownManager.open_kept_alive_responses())
        clock.now = 2.5
        raise RuntimeError("app failed mid-response")

    with pytest.raises(RuntimeError, match="app failed mid-response"):
        await DrainConnectionCloseMiddleware(app, clock=clock)(_http_scope(), _receive, _discard)
    assert open_before_raise == [1]
    assert GracefulShutdownManager.open_kept_alive_responses() == 0
    assert GracefulShutdownManager.last_kept_alive_response_ended_at() == 2.5


@pytest.mark.asyncio
async def test_response_that_closes_its_own_connection_is_not_counted_as_kept_alive():
    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

    observed: list[int] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        observed.append(GracefulShutdownManager.open_kept_alive_responses())
        await send(_start((b"connection", b"close")))
        observed.append(GracefulShutdownManager.open_kept_alive_responses())
        await send(_body(b"done", more_body=False))
        observed.append(GracefulShutdownManager.open_kept_alive_responses())

    await DrainConnectionCloseMiddleware(app, clock=_Clock())(_http_scope(), _receive, _discard)
    assert observed == [0, 0, 0]
    assert GracefulShutdownManager.last_kept_alive_response_ended_at() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_scope",
    [pytest.param(_http_scope(), id="http"), pytest.param({"type": "websocket"}, id="websocket-never-answered")],
)
@pytest.mark.parametrize("raises", [False, True], ids=["app-returns", "app-raises"])
async def test_request_is_open_while_its_app_runs_and_stops_counting_once_the_app_ends(request_scope, raises):
    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        entered.set()
        await release.wait()
        if raises:
            raise RuntimeError("app failed")

    request: Final = asyncio.create_task(DrainConnectionCloseMiddleware(app)(request_scope, _receive, _discard))
    await entered.wait()
    open_while_running: Final = GracefulShutdownManager.open_requests()
    release.set()
    await asyncio.gather(request, return_exceptions=True)
    assert open_while_running == 1
    assert GracefulShutdownManager.open_requests() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["websocket.accept", "websocket.close"])
async def test_websocket_stops_counting_once_its_app_answers_the_handshake_while_the_app_keeps_running(answer):
    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

    entered: Final = asyncio.Event()
    send_answer: Final = asyncio.Event()
    answered: Final = asyncio.Event()
    release: Final = asyncio.Event()
    message: Final[Message] = {"type": answer}
    sent, record = _recording_send()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        entered.set()
        await send_answer.wait()
        await send(message)
        answered.set()
        await release.wait()

    connection: Final = asyncio.create_task(
        DrainConnectionCloseMiddleware(app)({"type": "websocket"}, _receive, record)
    )
    await entered.wait()
    open_while_pending: Final = GracefulShutdownManager.open_requests()
    send_answer.set()
    await answered.wait()
    open_after_answer: Final = GracefulShutdownManager.open_requests()
    release.set()
    await connection
    assert open_while_pending == 1
    assert open_after_answer == 0
    assert GracefulShutdownManager.open_requests() == 0
    assert len(sent) == 1
    assert sent[0] is message


@pytest.mark.asyncio
@pytest.mark.parametrize("last_body_end", [{"more_body": False}, {}], ids=["more-body-false", "more-body-missing"])
async def test_drain_waits_for_a_websocket_denied_with_a_response_until_its_last_body_message_is_sent(
    monkeypatch, last_body_end
):
    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

    monkeypatch.delenv("GRACEFUL_SHUTDOWN_TIMEOUT", raising=False)
    clock: Final = _Clock()
    app_send: Final[asyncio.Future[Send]] = asyncio.get_running_loop().create_future()
    release: Final = asyncio.Event()
    last_body_reached_downstream: Final = asyncio.Event()
    release_last_body: Final = asyncio.Event()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        app_send.set_result(send)
        await release.wait()

    async def downstream_send(message: Message) -> None:
        if message["type"] == "websocket.http.response.body" and not message.get("more_body", False):
            last_body_reached_downstream.set()
            await release_last_body.wait()

    connection: Final = asyncio.create_task(
        DrainConnectionCloseMiddleware(app)({"type": "websocket"}, _receive, downstream_send)
    )
    send: Final = await app_send
    await send({"type": "websocket.http.response.start", "status": 403, "headers": []})
    open_after_start: Final = GracefulShutdownManager.open_requests()
    await send({"type": "websocket.http.response.body", "body": b"denied", "more_body": True})
    open_after_first_body: Final = GracefulShutdownManager.open_requests()
    last_body: Final = asyncio.ensure_future(
        send({"type": "websocket.http.response.body", "body": b"", **last_body_end})
    )
    await last_body_reached_downstream.wait()
    open_while_last_body_is_sent: Final = GracefulShutdownManager.open_requests()

    async def finish_last_body() -> None:
        release_last_body.set()
        await last_body

    clock.at(3.0, finish_last_body)
    drained: Final = await asyncio.wait_for(
        GracefulShutdownManager.wait_for_drain(poll_interval=_POLL, clock=clock, sleep=clock.sleep), timeout=5
    )
    open_after_drain: Final = GracefulShutdownManager.open_requests()
    release.set()
    await connection
    assert open_after_start == 1
    assert open_after_first_body == 1
    assert open_while_last_body_is_sent == 1
    assert drained == 1
    assert 3.0 <= clock.now < 3.0 + _POLL
    assert open_after_drain == 0


@pytest.mark.asyncio
async def test_drain_does_not_wait_for_an_accepted_websocket_whose_app_keeps_running(monkeypatch):
    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

    monkeypatch.delenv("GRACEFUL_SHUTDOWN_TIMEOUT", raising=False)
    clock: Final = _Clock()
    accepted: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "websocket.accept"})
        accepted.set()
        await release.wait()

    connection: Final = asyncio.create_task(
        DrainConnectionCloseMiddleware(app)({"type": "websocket"}, _receive, _discard)
    )
    await accepted.wait()
    drained: Final = await asyncio.wait_for(
        GracefulShutdownManager.wait_for_drain(poll_interval=_POLL, clock=clock, sleep=clock.sleep), timeout=5
    )
    release.set()
    await connection
    assert drained == 0
    assert clock.now == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("draining", [False, True])
async def test_lifespan_scope_passes_through_with_the_same_objects_and_is_not_counted(draining):
    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainConnectionCloseMiddleware

    if draining:
        GracefulShutdownManager.start_shutdown()
    lifespan_scope: Scope = {"type": "lifespan"}
    seen: list[tuple[Scope, Receive, Send, int]] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        seen.append((scope, receive, send, GracefulShutdownManager.open_requests()))

    await DrainConnectionCloseMiddleware(app)(lifespan_scope, _receive, _discard)
    assert len(seen) == 1
    assert seen[0][0] is lifespan_scope
    assert seen[0][1] is _receive
    assert seen[0][2] is _discard
    assert seen[0][3] == 0


@pytest.mark.asyncio
async def test_drain_closes_the_connection_on_an_instrumented_app_error_response():
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import SpanKind

    from litellm.proxy.shutdown.graceful_shutdown_manager import DrainingFastAPI

    app = DrainingFastAPI()

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"error": "internal"})

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("boom")

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)
    try:
        GracefulShutdownManager.start_shutdown()
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/boom")
    finally:
        FastAPIInstrumentor.uninstrument_app(app)
    assert response.status_code == 500, response.text
    assert response.headers.get("connection") == "close"
    assert len([span for span in exporter.get_finished_spans() if span.kind is SpanKind.SERVER]) == 1
