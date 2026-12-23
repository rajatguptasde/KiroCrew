"""``KqueueChildWatcher`` asks ``waitpid`` only about the children that exited, off the loop.

The test with real children uses the host's kqueue on macOS and, on Linux, a stand-in that
gives the same one-shot exit events from pidfds. The others script the kqueue and
``waitpid`` for what a kernel does only now and then.
"""

from __future__ import annotations

import asyncio
import os
import select
import signal
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kiro_crew import kqueue_child_watcher as kcw
from kiro_crew.platform_compat_offloop_spawn import gateway_loop_factory
from kiro_crew.testing.wait import default_timeout, finished

pytestmark = pytest.mark.skipif(
    not hasattr(asyncio, "SafeChildWatcher"),
    reason="no child-watcher API (Windows, CPython 3.14+)",
)

_PID = 4242


class _PidfdKqueue:
    """One-shot exit events from pidfds on one epoll fd; ``error`` refuses a registration."""

    error: OSError | None = None

    def __init__(self) -> None:
        self._epoll = select.epoll()
        self._pids: dict[int, int] = {}
        self.fileno, self.close = self._epoll.fileno, self._epoll.close

    def control(self, changes: Any, max_events: int, _timeout: float | None = None) -> list[Any]:
        if self.error is not None:
            raise self.error
        for event in changes or ():
            fd = os.pidfd_open(event.ident)
            self._pids[fd] = event.ident
            self._epoll.register(fd, select.EPOLLIN)
        ended = []
        for fd, _mask in self._epoll.poll(0, max_events) if max_events else ():
            self._epoll.unregister(fd)
            os.close(fd)
            ended.append(SimpleNamespace(ident=self._pids.pop(fd)))
        return ended


def _use(monkeypatch: pytest.MonkeyPatch, *, waitpid: Any, error: OSError | None = None) -> None:
    """Give the watcher's module alone this ``waitpid``, and the stand-in where needed."""
    monkeypatch.setattr(
        kcw,
        "os",
        SimpleNamespace(
            waitpid=waitpid, WNOHANG=1, waitstatus_to_exitcode=os.waitstatus_to_exitcode
        ),
    )
    if error is None and hasattr(select, "kqueue"):
        return
    try:
        select.epoll().close()
        os.close(os.pidfd_open(os.getpid()))
    except (AttributeError, OSError):  # not built in, or the kernel refuses it
        pytest.skip("the stand-in needs epoll and pidfds")
    monkeypatch.setattr(_PidfdKqueue, "error", error)
    flags = dict.fromkeys(("KQ_FILTER_PROC", "KQ_EV_ADD", "KQ_EV_ONESHOT", "KQ_NOTE_EXIT"), 0)
    fake = SimpleNamespace(
        kqueue=_PidfdKqueue, kevent=lambda ident, **_: SimpleNamespace(ident=ident), **flags
    )
    monkeypatch.setattr(kcw, "_select", fake)


def test_an_ignored_sigchld_refuses_the_watcher() -> None:
    previous = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        with pytest.raises(RuntimeError, match="SIGCHLD is ignored"):
            kcw.KqueueChildWatcher()
    finally:
        signal.signal(signal.SIGCHLD, previous)


def test_an_exit_asks_waitpid_about_that_child_alone_and_off_the_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    asked: list[int] = []
    threads: set[int] = set()

    def counted(pid: int, options: int) -> tuple[int, int]:
        asked.append(pid)
        threads.add(threading.get_ident())
        return os.waitpid(pid, options)

    _use(monkeypatch, waitpid=counted)

    async def end(proc: asyncio.subprocess.Process) -> int:
        assert proc.stdin is not None
        proc.stdin.close()
        return await finished(proc.wait(), f"child {proc.pid}'s exit")

    async def body() -> None:
        watcher = kcw.KqueueChildWatcher()
        watcher.attach_loop(asyncio.get_running_loop())
        # Not set_child_watcher, which closes the watcher it replaces.
        monkeypatch.setattr(asyncio.get_event_loop_policy(), "_watcher", watcher)
        procs: list[asyncio.subprocess.Process] = []
        try:
            for _ in range(4):
                # Each child runs until its stdin closes, then exits with 3.
                code = "import sys; sys.stdin.read(); sys.exit(3)"
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-c", code, stdin=asyncio.subprocess.PIPE, cwd=tmp_path
                )
                procs.append(proc)
            assert await end(procs[0]) == 3
            # A set: a child still exiting may be asked about more than once.
            assert set(asked) == {procs[0].pid}
            assert threading.get_ident() not in threads
            assert [await end(proc) for proc in procs[1:]] == [3, 3, 3]
            assert not watcher._children and not watcher._exited
        finally:
            running = [proc for proc in procs if proc.returncode is None]
            for proc in running:
                proc.kill()
            for proc in running:
                await finished(proc.wait(), f"killed child {proc.pid}'s exit")
            watcher.close()

    with asyncio.Runner(loop_factory=gateway_loop_factory()) as runner:
        runner.run(body())


@pytest.mark.parametrize(
    ("error", "answers", "returncode", "logged"),
    [
        (ProcessLookupError(), [(0, 0), (0, 0), (_PID, 7 << 8)], 7, ""),
        (OSError("no room"), [(0, 0), (_PID, 7 << 8)], 7, "polling it"),
        (ProcessLookupError(), [(_PID, 7 << 8)], 7, ""),
        (ProcessLookupError(), [ChildProcessError()], 255, "already reaped"),
    ],
    ids=["exiting", "refused", "reaped-before-the-loop-changed", "reaped-elsewhere"],
)
def test_a_child_with_no_event_to_come_is_asked_about_until_waitpid_answers(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: OSError,
    answers: list[Any],
    returncode: int,
    logged: str,
) -> None:
    turn_over = threading.Event()

    def scripted(_pid: int, _options: int) -> tuple[int, int]:
        assert turn_over.wait(default_timeout())
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    answers = list(answers)
    _use(monkeypatch, waitpid=scripted, error=error)
    watcher = kcw.KqueueChildWatcher()
    first, second = asyncio.new_event_loop(), asyncio.new_event_loop()
    exited = second.create_future()
    try:
        with pytest.raises(RuntimeError, match="no event loop"):
            watcher.add_child_handler(_PID, exited.set_result)
        watcher.attach_loop(first)
        assert watcher._pool is None  # a gateway boot starts no thread for it
        watcher._start_worker()
        assert watcher._pool is not None
        watcher.add_child_handler(_PID, lambda *args: exited.set_result(args), "extra")
        watcher.add_child_handler(_PID + 1, exited.set_result)
        assert watcher.remove_child_handler(_PID + 1) is True
        assert watcher.remove_child_handler(_PID + 1) is False
        first.run_until_complete(asyncio.sleep(0))  # asks waitpid
        turn_over.set()
        watcher._pool.submit(int).result(timeout=default_timeout())  # it has answered
        watcher.attach_loop(second)
        first.run_until_complete(asyncio.sleep(0))  # the answer reaches the old loop
        assert not exited.done()
        assert second.run_until_complete(finished(exited, "the exit callback")) == (
            _PID,
            returncode,
            "extra",
        )
    finally:
        turn_over.set()
        watcher.close()
        first.close()
        second.close()
    assert not answers and not watcher.is_active()
    lines = [r.getMessage() for r in caplog.records if r.name == kcw.logger.name]
    assert bool(lines) is bool(logged) and all(logged in line for line in lines)


def test_a_child_that_reuses_a_reaped_pid_gets_its_own_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = [(_PID, 7 << 8), (_PID, 9 << 8)]
    _use(monkeypatch, waitpid=lambda *_: answers.pop(0), error=ProcessLookupError())
    watcher = kcw.KqueueChildWatcher()
    first, loop = asyncio.new_event_loop(), asyncio.new_event_loop()
    old, new = loop.create_future(), loop.create_future()
    try:
        watcher.attach_loop(first)
        watcher._start_worker()
        assert watcher._pool is not None
        watcher.add_child_handler(_PID, lambda _pid, code: old.set_result(code))
        watcher._reap(first, watcher._children[_PID])
        watcher._pool.submit(int).result(timeout=default_timeout())  # reaped, not delivered
        watcher.add_child_handler(_PID, lambda _pid, code: new.set_result(code))
        first.close()  # before either exit is delivered
        watcher.attach_loop(loop)
        both = asyncio.gather(old, new)
        assert loop.run_until_complete(finished(both, "both exits")) == [7, 9]
        assert not watcher._children and not watcher._exited
    finally:
        loop.close()
        watcher.close()
        first.close()


def test_a_worker_start_that_close_overtakes_leaves_no_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, waitpid=None, error=ProcessLookupError())
    watcher = kcw.KqueueChildWatcher()
    build = kcw.EnqueueOnlyThreadPoolExecutor

    def closed_meanwhile(*args: Any) -> Any:
        watcher.close()
        return build(*args)

    monkeypatch.setattr(kcw, "EnqueueOnlyThreadPoolExecutor", closed_meanwhile)
    watcher._start_worker()
    pool, watcher._pool = watcher._pool, None
    assert pool is not None and pool._shutdown
    watcher._start_worker()  # one still queued at the close
    assert watcher._pool is None
