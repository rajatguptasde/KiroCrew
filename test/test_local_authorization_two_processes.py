"""The grant record is changed by two processes: the gateway, and ``kirocrew app`` when it
reaches no gateway. Here the second one is a real process."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from chat_test_helpers import _make_state

import kiro_crew
from kiro_crew import platform_compat
from kiro_crew.dashboard import local_authorization as la
from kiro_crew.dashboard import local_authorization_installed as installed
from kiro_crew.dashboard.routes import crew_api
from kiro_crew.testing.wait import FALLBACK_TIMEOUT_SECS, async_wait_until

#: One worker, so the processes these tests start do not all start at once.
pytestmark = pytest.mark.xdist_group("local_authorization_two_processes")

KEY = b"k" * 32
#: Turns app "b" off as the CLI does. With "hold" it stops between reading the record and
#: writing it, says so, and goes on when told to.
OTHER = """
import sys
from pathlib import Path
from unittest.mock import Mock
from kiro_crew.dashboard import local_authorization as la
from kiro_crew.dashboard import local_authorization_installed as installed

installed.sel = lambda: Mock()
encode = la.LocalAuthorization._encode

def held(self, state, now):
    print("read", flush=True)
    sys.stdin.readline()
    return encode(self, state, now)

if sys.argv[2] == "hold":
    la.LocalAuthorization._encode = held
installed.turn_off(la.LocalAuthorization(Path(sys.argv[1]), b"k" * 32), "b", caller="cli")
"""


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> la.LocalAuthorization:
    monkeypatch.setattr(la, "sel", lambda: Mock())
    monkeypatch.setattr(installed, "sel", lambda: Mock())
    return la.LocalAuthorization(tmp_path / "local-grants" / "state.json", KEY)


@pytest.fixture
def grants(store: la.LocalAuthorization) -> dict[str, str]:
    """The working grant of app "a" and of app "b"."""
    terms = installed.InstalledTerms("Notes", ["responses:write"], "digest")
    made = {app: installed.turn_on(store, app, terms, caller="app_enable") for app in ("a", "b")}
    return {app: str(grant_id) for app, grant_id in made.items()}


@contextmanager
def _other(store: la.LocalAuthorization, how: str) -> Iterator[subprocess.Popen[str]]:
    source = str(Path(kiro_crew.__file__).parents[1])
    path = os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")]))
    with subprocess.Popen(
        [sys.executable, "-c", OTHER, str(store._path), how],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        env={**os.environ, "PYTHONPATH": path},
    ) as process:
        # A process that hangs is ended, so a read of its output ends too.
        limit = threading.Timer(FALLBACK_TIMEOUT_SECS, process.kill)
        limit.start()
        try:
            yield process
        finally:
            limit.cancel()
            process.kill()


def _status(store: la.LocalAuthorization, grant_id: str) -> str:
    with la._LOCK:
        return str(store._load()["grants"][grant_id]["status"])


def test_a_revoke_made_while_another_process_changes_the_record_is_kept(store, grants, monkeypatch):
    moved_on = threading.Event()  # the revoke waits for its turn, or is done
    open_lock_file = platform_compat.open_lock_file

    def waits(*args, **kwargs):
        moved_on.set()
        return open_lock_file(*args, **kwargs)

    def revoke() -> None:
        store.revoke_grant(grants["a"], caller="owner")
        moved_on.set()

    with _other(store, "hold") as other:
        assert other.stdout.readline() == "read\n"
        monkeypatch.setattr(platform_compat, "open_lock_file", waits)
        thread = threading.Thread(target=revoke)
        thread.start()
        assert moved_on.wait(FALLBACK_TIMEOUT_SECS)
        other.communicate("go\n", timeout=FALLBACK_TIMEOUT_SECS)
        thread.join(FALLBACK_TIMEOUT_SECS)
        assert other.returncode == 0 and not thread.is_alive()
    assert _status(store, grants["a"]) == "revoked"
    assert _status(store, grants["b"]) == la.PAUSED


def test_a_revoke_that_does_not_get_its_turn_fails_and_changes_nothing(store, grants, monkeypatch):
    with _other(store, "hold") as other, monkeypatch.context() as at_once:
        at_once.setattr(la, "RECORD_LOCK_SECS", 0, raising=False)
        assert other.stdout.readline() == "read\n"
        with pytest.raises(ValueError, match="lock could not be taken"):
            store.revoke_grant(grants["a"], caller="owner")
        assert _status(store, grants["a"]) == la.ACTIVE
        assert store.stopped_in_memory(grants["a"]) is False
    # The holder was killed: its lock went with it.
    assert store.revoke_grant(grants["a"], caller="owner") is True


@pytest.mark.asyncio
async def test_a_change_on_the_event_loop_never_waits_for_another_thread(store, grants):
    with la._WRITER:  # as a thread that waits for another process holds it
        with pytest.raises(la.RecordBusy, match="being changed"):
            store.revoke_grant(grants["a"], caller="owner")
    assert _status(store, grants["a"]) == la.ACTIVE


@pytest.mark.asyncio
async def test_the_gateway_answers_while_a_change_waits_for_another_process(
    store, grants, monkeypatch, tmp_path
):
    """The owner's revoke waits in a worker, so other requests are answered meanwhile."""
    monkeypatch.setattr(la, "gateway_local_authorization", lambda: store)
    waiting = threading.Event()
    take = platform_compat.open_lock_file

    def open_lock_file(path):
        waiting.set()
        return take(path)

    @web.middleware
    async def as_owner(request, handler):
        request["user"], request["app"] = "U_OWNER", ""
        return await handler(request)

    app = web.Application(middlewares=[as_owner])
    app["state"] = _make_state(tmp_path)
    app["state"].owner_id = "U_OWNER"
    crew_api.register(app)
    async with TestClient(TestServer(app)) as client:
        with _other(store, "hold") as other:
            assert await asyncio.to_thread(other.stdout.readline) == "read\n"
            monkeypatch.setattr(platform_compat, "open_lock_file", open_lock_file)
            url = "/v1/crew/owner/grants"
            revoke = asyncio.ensure_future(client.delete(f"{url}/{grants['a']}"))
            await async_wait_until(waiting.is_set)
            listed = await client.get(url)
            assert listed.status == 200 and not revoke.done()
            assert grants["a"] in await listed.text()
            await asyncio.to_thread(other.communicate, "go\n", FALLBACK_TIMEOUT_SECS)
            assert (await revoke).status == 200
    assert _status(store, grants["a"]) == "revoked"
    assert _status(store, grants["b"]) == la.PAUSED


def test_a_stop_another_process_wrote_is_in_memory_from_the_next_read(store, grants):
    with _other(store, "at once") as other:
        other.communicate(timeout=FALLBACK_TIMEOUT_SECS)
        assert other.returncode == 0
    assert store.works_now(grants["a"]) is True  # any read of the record
    assert store.stopped_in_memory(grants["b"]) is True
    assert store.stopped_in_memory(grants["a"]) is False


def test_a_grant_a_write_dropped_stays_stopped_in_memory_after_a_read(store, grants):
    later = la.LocalAuthorization(store._path, KEY, clock=lambda: 9e9)
    later.authorize(
        {
            "response_type": "code",
            "client_id": "notely",
            "redirect_uri": "http://127.0.0.1:53124/callback",
            "scope": "responses:write",
            "state": "s",
            "code_challenge": "c" * 43,
            "code_challenge_method": "S256",
        }
    )
    assert store.stopped_in_memory(grants["a"]) is True
    assert store.works_now(grants["a"]) is False
    assert store.stopped_in_memory(grants["a"]) is True
