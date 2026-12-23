"""The Ask Kiro Crew feature preview at the gateway: off by default, off when unread.

While it is off the desktop agent's routes take no new ask, and a run that was going
keeps its Pause, Resume and Stop. The switch is read from a real config file here; the
hold runs on fakes whose poll never starts.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from kiro_crew.computer_use.desktop_agent import hold as hold_mod
from kiro_crew.config import live
from kiro_crew.dashboard.handlers import computer_use_desktop_agent as mod

OWNER = "owner-subject"
NEW_ASKS = ("summon", "ask", "addressed")


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """Writes the config file the switch is read from, with no live snapshot over it."""
    monkeypatch.setattr(live, "snapshot", lambda: None)
    monkeypatch.setattr("kiro_crew.config.loader.config_path", lambda: tmp_path / "config.json")
    monkeypatch.setattr(
        "kiro_crew.config.loader.config_local_path", lambda: tmp_path / "config.local.json"
    )

    def write(text: str) -> None:
        (tmp_path / "config.json").write_text(text, encoding="utf-8")

    return write


def _switch(value: Any) -> str:
    return json.dumps({"dashboard": {"feature_previews": {mod.PREVIEW_NAME: value}}})


@pytest.mark.parametrize(
    ("text", "on"),
    [
        ("{}", False),
        (_switch(True), True),
        (_switch(False), False),
        (_switch("true"), False),
        (_switch(1), False),
        (json.dumps({"dashboard": {"feature_previews": "all"}}), False),
        ("{ not json", False),
    ],
)
def test_the_switch_is_on_only_for_a_stored_true(config: Any, text: str, on: bool) -> None:
    config(text)
    assert mod.preview_on() is on
    assert mod.read_facts().preview is on


@pytest.mark.parametrize(
    ("overlay", "on"),
    [(None, True), ("{}", True), ("{ not json", False), (_switch(False), False)],
)
def test_an_override_that_cannot_be_read_is_off(
    config: Any, tmp_path: Path, overlay: "str | None", on: bool
) -> None:
    config(_switch(True))
    if overlay is not None:
        (tmp_path / "config.local.json").write_text(overlay, encoding="utf-8")
    assert mod.preview_on() is on


def test_a_reload_that_fails_keeps_the_last_good_value(
    config: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    for stored in (True, False):
        config(_switch(stored))
        whole = live.load_last_valid(None)
        monkeypatch.setattr(live, "snapshot", lambda cfg=whole: cfg)
        assert mod.preview_on() is stored
        config("{ not json")
        torn = live.load_last_valid(whole)
        monkeypatch.setattr(live, "snapshot", lambda cfg=torn: cfg)
        assert mod.preview_on() is stored


@pytest.mark.parametrize("primed", [True, False])
def test_an_override_that_goes_unreadable_keeps_the_last_complete_answer(
    config: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, primed: bool
) -> None:
    overlay = tmp_path / "config.local.json"
    kept: Any = None

    def read(text: str) -> bool:
        nonlocal kept
        overlay.write_text(text, encoding="utf-8")
        kept = live.load_last_valid(kept)
        return mod.preview_on()

    if primed:
        monkeypatch.setattr(live, "snapshot", lambda: kept)
    config(_switch(True))
    assert read("{ not json") is False, "the first read was partial"
    assert read(_switch(False)) is False
    assert read("{ not json") is False, "the override said off"
    assert read("{}") is True, "repaired: the files decide"
    assert read("{ not json") is True


def test_a_config_that_cannot_be_read_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> Any:
        raise OSError("config unreadable")

    monkeypatch.setattr(live, "snapshot", broken)
    assert mod.preview_on() is False


class _State:
    owner_id = OWNER

    def __init__(self) -> None:
        self._slots: dict[str, Any] = {}
        self.made = 0

    def get_or_create_slot(self, _name: Any, *, origin: Any = None, **_: Any) -> Any:
        self.made += 1
        raise ValueError("no slot in this test")

    async def deliver_ws_host_owners(self, _msg_type: str, _data: Any) -> int:
        return 0


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> Any:
    fresh = hold_mod.Hold(
        idle_reader=lambda _event: 1_000.0, frontmost=lambda _pid: True, clock=lambda: 50.0
    )
    monkeypatch.setattr(fresh, "_start_poller_locked", lambda: None)
    monkeypatch.setattr(hold_mod, "_HOLD", fresh)
    yield fresh
    fresh.reset()


@pytest.fixture
def audits(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "kiro_crew.sel.sel", lambda: SimpleNamespace(log_api_access=lambda **kw: rows.append(kw))
    )
    return rows


def _app(state: _State) -> web.Application:
    @web.middleware
    async def owner(request: web.Request, handler: Any) -> web.StreamResponse:
        request["app"], request["user"], request["is_dashboard_user"] = "", OWNER, True
        return await handler(request)

    app = web.Application(middlewares=[owner])
    app["state"] = state
    app.router.add_get(mod.PATH, mod.api_desktop_agent_read)
    for name in (*NEW_ASKS, "stop", "pause", "resume", "panel_input"):
        path = f"{mod.PATH}/{name.replace('_', '-')}"
        app.router.add_post(path, getattr(mod, f"api_desktop_agent_{name}"))
    mod.bind_desktop_agent(app, is_macos=lambda: True)
    return app


@pytest.mark.asyncio
async def test_a_new_ask_is_refused_while_the_preview_is_off(
    monkeypatch: pytest.MonkeyPatch, config: Any, held: Any, audits: list[dict[str, Any]]
) -> None:
    monkeypatch.setattr(mod, "read_facts", lambda: mod.Facts(computer_use_on=True))
    reads: list[str] = []

    async def front() -> None:
        reads.append("front app")

    monkeypatch.setattr(mod, "_read_front_app", front)
    state = _State()
    async with TestClient(TestServer(_app(state))) as client:
        config(_switch(True))
        assert (await client.post(f"{mod.PATH}/summon")).status == 200
        assert reads == ["front app"]
        audits.clear()

        config("{}")
        for name in NEW_ASKS:
            resp = await client.post(f"{mod.PATH}/{name}", json={"text": "open Mail"})
            assert (resp.status, await resp.json()) == (
                409,
                {"error": "desktop_agent_off", "code": "desktop_agent_off"},
            )
        assert reads == ["front app"], "a refused summon reads no app"
        assert state.made == 0
        assert held.snapshot().state == hold_mod.RUN_IDLE
        assert [(row["operation"], row["outcome"]) for row in audits] == [
            (f"desktop_agent.{name}", "denied") for name in NEW_ASKS
        ]


@pytest.mark.asyncio
async def test_a_run_going_when_the_preview_goes_off_keeps_pause_resume_and_stop(
    config: Any, held: Any, audits: list[dict[str, Any]]
) -> None:
    config(_switch(True))
    async with TestClient(TestServer(_app(_State()))) as client:
        assert (await (await client.get(mod.PATH)).json())["preview"] is True
        held.start_run("dashboard:chat-1", stops_seen=held.snapshot().stops)
        config(_switch(False))
        body = await (await client.get(mod.PATH)).json()
        assert (body["preview"], body["run"]["state"]) == (False, "running")
        for name, state in (("pause", "paused"), ("resume", "running"), ("stop", "stopped")):
            resp = await client.post(f"{mod.PATH}/{name}")
            assert (resp.status, (await resp.json())["run"]["state"]) == (200, state)
