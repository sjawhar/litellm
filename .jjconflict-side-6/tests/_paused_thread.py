"""Run code on a worker thread that stops at a chosen point, so a test can act on another thread while it waits."""

import sys
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import CodeType, FrameType
from typing import Final, Literal, TypeAlias

TraceFunction: TypeAlias = Callable[[FrameType, str, object], "TraceFunction | None"]
TIMEOUT_S: Final = 30.0


def _always(_frame: FrameType) -> bool:
    return True


@dataclass(frozen=True, slots=True)
class StopAt:
    """The first ``event`` ("call", "line" or "return") of a frame running ``code`` for which ``when`` holds."""

    code: CodeType
    event: Literal["call", "line", "return"]
    when: Callable[[FrameType], bool] = _always


def called_from(code: CodeType) -> Callable[[FrameType], bool]:
    """A ``StopAt.when`` that holds for a frame with a frame running ``code`` anywhere below it on the stack."""

    def below(frame: FrameType) -> bool:
        caller: Final = frame.f_back
        return caller is not None and (caller.f_code is code or below(caller))

    return below


@dataclass(slots=True)
class _Stop:
    at: StopAt
    reached: threading.Event = field(default_factory=threading.Event)
    go_on: threading.Event = field(default_factory=threading.Event)

    def check(self, frame: FrameType, event: str) -> None:
        if event != self.at.event or self.reached.is_set() or not self.at.when(frame):
            return
        self.reached.set()
        assert self.go_on.wait(TIMEOUT_S), "the test never let the worker go on"

    def in_frame(self, frame: FrameType, event: str, arg: object) -> TraceFunction | None:
        self.check(frame, event)
        return self.in_frame

    def trace(self, frame: FrameType, event: str, arg: object) -> TraceFunction | None:
        if frame.f_code is not self.at.code:
            return None
        self.check(frame, event)
        return None if self.at.event == "call" else self.in_frame


@dataclass(slots=True)
class _EveryLine:
    code: CodeType
    stopped: threading.Event = field(default_factory=threading.Event)
    go_on: threading.Event = field(default_factory=threading.Event)

    def in_frame(self, frame: FrameType, event: str, arg: object) -> TraceFunction | None:
        if event == "line":
            self.stopped.set()
            assert self.go_on.wait(TIMEOUT_S), "the test never let the worker go on"
            self.go_on.clear()
        return self.in_frame

    def trace(self, frame: FrameType, event: str, arg: object) -> TraceFunction | None:
        return self.in_frame if frame.f_code is self.code else None


@dataclass(slots=True)
class BackgroundCall:
    """``action`` running on its own thread under ``trace``; ``result`` joins it and re-raises what it raised."""

    action: Callable[[], object]
    trace: TraceFunction | None = None
    outcome: list[object] = field(default_factory=list)
    failure: list[BaseException] = field(default_factory=list)
    thread: threading.Thread = field(init=False)

    def __post_init__(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        if self.trace is not None:
            sys.settrace(self.trace)
        try:
            self.outcome.append(self.action())
        except BaseException as error:  # noqa: BLE001  # handed back to the test thread by result()
            self.failure.append(error)
        finally:
            sys.settrace(None)

    def finished_within(self, timeout_s: float) -> bool:
        self.thread.join(timeout_s)
        return not self.thread.is_alive()

    def result(self) -> object:
        assert self.finished_within(TIMEOUT_S), "the worker did not finish"
        if self.failure:
            raise self.failure[0]
        return self.outcome[0]


def _wait_until_stopped(stop: _Stop, alive: Callable[[], bool], failures: list[BaseException]) -> None:
    deadline: Final = time.monotonic() + TIMEOUT_S
    while not stop.reached.wait(0.01):
        if not alive() or time.monotonic() > deadline:
            stop.go_on.set()
            raise AssertionError(f"the worker did not stop at {stop.at}", *failures)


@contextmanager
def stopped_at(action: Callable[[], object], at: StopAt) -> Generator[BackgroundCall]:
    """Run ``action`` on a worker and yield once it has stopped at ``at``; on exit let it go on and finish."""
    stop: Final = _Stop(at)
    call: Final = BackgroundCall(action, stop.trace)
    _wait_until_stopped(stop, call.thread.is_alive, call.failure)
    try:
        yield call
    finally:
        stop.go_on.set()
    call.result()


@contextmanager
def thread_stopped_at(name: str, start: Callable[[], object], at: StopAt) -> Generator[None]:
    """Run ``start``, which starts a thread called ``name``, and yield once that thread has stopped at ``at``; on exit
    let it go on. Joining the thread is the caller's."""
    stop: Final = _Stop(at)

    def trace(frame: FrameType, event: str, arg: object) -> TraceFunction | None:
        return stop.trace(frame, event, arg) if threading.current_thread().name == name else None

    threading.settrace(trace)
    try:
        start()
    finally:
        threading.settrace(None)  # pyright: ignore[reportArgumentType]  # None removes the hook, as the docs say
    _wait_until_stopped(stop, lambda: True, [])
    try:
        yield
    finally:
        stop.go_on.set()


def interleaved(action: Callable[[], object], code: CodeType, between: Callable[[], object]) -> object:
    """Run ``action`` on a worker that stops before every line of ``code``, run ``between`` on this thread at each stop,
    and return what ``action`` returned."""
    steps: Final = _EveryLine(code)
    call: Final = BackgroundCall(action, steps.trace)
    deadline: Final = time.monotonic() + TIMEOUT_S
    while call.thread.is_alive():
        assert time.monotonic() < deadline, "the worker did not finish"
        if steps.stopped.wait(0.01):
            steps.stopped.clear()
            between()
            steps.go_on.set()
    return call.result()
