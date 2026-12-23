"""``POST /v1/crew/chats/{chat_id}/messages``: a message sent to one dashboard chat.

A real dashboard state, chat list, ``api_chat`` and turn runner; only the engine is a
double, which streams one reply once the test lets it. The relay tests run the gateway's
own relay ingress and token auth in front.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from chat_test_helpers import _make_state
from jsonschema import Draft202012Validator

from kiro_crew.acp.types import EVENT_COMPLETE, EVENT_TEXT_CHUNK, AcpEvent
from kiro_crew.config import KiroCrewConfig
from kiro_crew.config.paths import config_dir
from kiro_crew.config.sections import KiroCrewAgentConfig
from kiro_crew.dashboard import (
    chat_delivery,
    chat_handlers,
    chat_persistence,
    crew_api_auth,
    crew_api_chat_rows,
)
from kiro_crew.dashboard import crew_api_chat_send as send
from kiro_crew.dashboard import crew_api_chat_stream as stream
from kiro_crew.dashboard import crew_api_chat_stream_route as stream_route
from kiro_crew.dashboard import crew_api_idempotency as idem
from kiro_crew.dashboard import (
    route_access,
    slot_queue_repository,
)
from kiro_crew.dashboard.chat import restore_open_slots
from kiro_crew.dashboard.chat_utils_slots import slot_history_key
from kiro_crew.dashboard.crew_api_chat_names import MESSAGES_PATH
from kiro_crew.dashboard.crew_api_scopes import CREDENTIAL_KEY
from kiro_crew.dashboard.kiro_relay import ingress as relay_ingress
from kiro_crew.dashboard.kiro_relay.caller import RELAY_REMOTE, CrewKind, HostBinding
from kiro_crew.dashboard.origin import is_direct_local_request
from kiro_crew.dashboard.server_internal_paths import _STRICT_INTERNAL_API_PATHS
from kiro_crew.dashboard.token_auth import token_auth_middleware
from kiro_crew.testing.wait import async_wait_until, await_until, default_timeout

OWNER = "U_HOST_OWNER"
KEY = {"Idempotency-Key": "one-message"}
ROOT = Path(__file__).resolve().parents[1]
_SPEC = ROOT / "docs/request-for-change/assets/crew-api"


class _Engine:
    """The chat's agent: each turn streams ``ok`` and ends once :attr:`go` is set."""

    def __init__(self) -> None:
        self.go = asyncio.Event()
        self.go.set()
        self.prompts: list[str] = []
        self.steers: list[str] = []

    async def stream(self, message: Any):
        self.prompts.append(str(message))
        yield AcpEvent(kind=EVENT_TEXT_CHUNK, text="ok")
        await self.go.wait()
        yield AcpEvent(kind=EVENT_COMPLETE)


class _Crew:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.engine = _Engine()
        self.state = self.start()
        self.http: Any = None

    def start(self) -> Any:
        """A dashboard state over this test's data home, as a gateway start makes one."""
        state = _make_state(self.tmp_path)
        state.owner_id = OWNER
        state.context_builder = state.consolidator = state._hook_store = state.slack_client = None
        state.broadcast_ws = MagicMock()
        client = MagicMock()
        client.stream = self.engine.stream
        client.stream_command = self.engine.stream
        client.context_usage_pct = MagicMock(return_value=1.0)
        client.client = None
        state.sessions.get_or_create = AsyncMock(return_value=(client, True, False))
        return state

    def leave(self, copy: Path) -> None:
        """Keep in *copy* what a gateway that stops now leaves on disk."""
        shutil.copytree(self.tmp_path, copy, ignore=shutil.ignore_patterns("*.tmp"))

    def restart(self, copy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Start a new gateway state, with a new agent, on what :meth:`leave` kept."""
        self.tmp_path, self.engine = copy, _Engine()
        monkeypatch.setattr("kiro_crew.dashboard.state.config_dir", lambda: copy)
        self.state = self.start()

    def chat(self, key: str = "c1") -> tuple[Any, str]:
        slot = self.state.get_or_create_slot(key)
        slot._titled = True
        slot._auto_tagged = True
        return slot, self.id_of(slot)

    def bots_chat(self, monkeypatch: pytest.MonkeyPatch) -> Any:
        """The chat of a Bot named ``ada``, which the settings and its binding both name."""
        from kiro_crew.members import DM_SLOT_KEY_PREFIX, DM_SLOT_MODE

        key = DM_SLOT_KEY_PREFIX + "ada"
        config = KiroCrewConfig()
        config.agents = {"ada": KiroCrewAgentConfig()}
        monkeypatch.setattr(KiroCrewConfig, "load", lambda: config)
        binding = {"member": "ada", "slot_key": key, "memory_store": ""}
        monkeypatch.setattr(
            chat_handlers.members_mod, "read_dm_binding_for_slot", lambda _key: binding
        )
        slot = self.state.get_or_create_slot(key, agent="ada", mode=DM_SLOT_MODE)
        slot._titled = True
        slot._auto_tagged = True
        return slot

    def id_of(self, slot: Any) -> str:
        from kiro_crew.dashboard.chat_utils_slots import slot_history_key
        from kiro_crew.dashboard.token_secret import _get_secret

        return crew_api_chat_rows.chat_id(
            crew_api_chat_rows.id_key(_get_secret()), slot_history_key(slot)
        )

    async def post(
        self,
        chat: str,
        body: Any = None,
        *,
        status: int = 202,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        sent = {"text": "hello"} if body is None else body
        raw = sent if isinstance(sent, (bytes, str)) else json.dumps(sent)
        resp = await self.http.post(
            MESSAGES_PATH.replace("{chat_id}", chat), data=raw, headers=headers
        )
        answer = await resp.json()
        assert resp.status == status, answer
        return answer

    async def running(self, slot: Any) -> stream._Turn:
        """Start a turn typed in the dashboard and hold it running."""
        self.engine.go.clear()
        slot.append("user", "typed", "msg msg-u", meta={})
        slot.task = asyncio.ensure_future(
            chat_handlers._run_chat(self.state, slot, "typed", _directive_user_origin=True)
        )
        await async_wait_until(lambda: "typed" in "".join(self.engine.prompts))
        record = stream.running(self.state, slot.key)
        assert record is not None
        return record

    def takes_steers(self, slot: Any) -> None:
        client = MagicMock()
        client.supports_steer = True

        async def _steer(text: str) -> bool:
            self.engine.steers.append(text)
            return True

        client.steer = _steer
        slot._acp_client = client

    async def settle(self, *slots: Any) -> None:
        self.engine.go.set()
        for slot in slots:
            await async_wait_until(lambda s=slot: not s.running and not s._queue)


@web.middleware
async def _identity(request: web.Request, handler):
    request["app"] = request.headers.get("X-Test-App", "")
    request["user"] = request.headers.get("X-Test-User", OWNER)
    request["is_dashboard_user"] = True
    if request.headers.get("X-Test-Grant"):
        request["app"] = "local-grant:g1"
        request[CREDENTIAL_KEY] = SimpleNamespace(grant_id="g1")
    return await handler(request)


def _app(crew: _Crew, *chain: Any, store: str = "idem") -> web.Application:
    """The routes behind *chain*, or behind :func:`_identity` when none is given."""
    app = web.Application(middlewares=chain or [_identity])
    app["state"] = crew.state
    app["allowed_origins"] = set()
    app[idem.STORE_KEY] = idem.IdempotencyStore(directory=crew.tmp_path / store)
    app.router.add_post(MESSAGES_PATH, send.api_chat_message_send)
    app.router.add_get(stream_route.PATH, stream_route.api_chat_stream)
    app.router.add_post("/api/chat", chat_handlers.api_chat)
    return app


@pytest_asyncio.fixture
async def crew(tmp_path, monkeypatch):
    monkeypatch.setattr("kiro_crew.dashboard.state.config_dir", lambda: tmp_path)
    crew = _Crew(tmp_path)
    async with TestClient(TestServer(_app(crew))) as client:
        crew.http = client
        try:
            yield crew
        finally:
            await crew.settle(*crew.state._slots.values())


def _texts(slot: Any) -> list[str]:
    return [m["content"] for m in slot.messages if m["role"] == "user"]


async def _created(crew: _Crew, chat: str) -> dict[str, Any]:
    """The ``response.created`` response of the chat's running turn."""
    resp = await crew.http.get(stream_route.PATH.replace("{chat_id}", chat))
    assert resp.status == 200, await resp.text()
    try:
        while True:
            line = await await_until(
                asyncio.ensure_future(resp.content.readline()), what="the next stream line"
            )
            if line.startswith(b"data: "):
                return json.loads(line[6:])["response"]
    finally:
        resp.close()


# ── what becomes of a message ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_message_to_an_idle_chat_starts_its_turn(crew) -> None:
    slot, chat = crew.chat()
    crew.engine.go.clear()
    sent = await crew.post(chat)
    record = stream.running(crew.state, slot.key)
    assert sent == {
        "object": "chat.message",
        "id": sent["id"],
        "chat": chat,
        "status": "started",
        "response_id": record.response_id,
    }
    assert stream.MESSAGE_ID.fullmatch(sent["id"])
    created = await _created(crew, chat)
    assert created["id"] == sent["response_id"]
    assert created["metadata"]["message_ids"] == sent["id"]
    assert _texts(slot) == ["hello"]
    await async_wait_until(lambda: crew.engine.prompts)
    assert "hello" in crew.engine.prompts[0]


@pytest.mark.asyncio
async def test_a_turn_that_ends_at_once_is_still_named(crew) -> None:
    _slot, chat = crew.chat()
    sent = await crew.post(chat)
    assert sent["status"] == "started" and sent["response_id"].startswith("resp_")


@pytest.mark.asyncio
async def test_a_message_during_a_turn_joins_it(crew) -> None:
    slot, chat = crew.chat()
    record = await crew.running(slot)
    crew.takes_steers(slot)
    sent = await crew.post(chat, {"text": "go left"})
    assert (sent["status"], sent["response_id"]) == ("steered", record.response_id)
    assert crew.engine.steers == ["go left"] and not slot._queue


@pytest.mark.asyncio
async def test_messages_that_cannot_join_wait_and_the_turn_that_takes_them_names_them(
    crew, monkeypatch
) -> None:
    slot, chat = crew.chat()
    opened: list[stream._Turn] = []
    real = stream.open_turn

    def _open(state, found, *args) -> None:
        real(state, found, *args)
        opened.append(stream.running(state, found.key))

    first = await crew.running(slot)
    monkeypatch.setattr(stream, "open_turn", _open)
    sent = [await crew.post(chat, {"text": text}) for text in ("one", "two")]
    assert [(s["status"], s["response_id"]) for s in sent] == [("queued", None)] * 2
    assert [entry["content"] for entry in slot._queue] == ["one", "two"]
    await crew.settle(slot)
    assert [i for record in opened for i in record.message_ids] == [s["id"] for s in sent]
    assert first.message_ids == ()


@pytest.mark.asyncio
async def test_a_steer_the_turn_ends_before_taking_is_sent_once(crew) -> None:
    slot, chat = crew.chat()
    await crew.running(slot)
    client = MagicMock()
    client.supports_steer = True

    async def _steer(_text: str) -> bool:
        # The turn ends while the steer is on its way, and puts it back in the queue.
        crew.engine.go.set()
        await async_wait_until(lambda: not slot._pending_steers)
        return True

    client.steer = _steer
    slot._acp_client = client
    sent = await crew.post(chat, {"text": "late"})
    assert sent["status"] in ("queued", "started")
    await crew.settle(slot)
    assert sum("late" in prompt for prompt in crew.engine.prompts) == 1


@pytest.mark.asyncio
async def test_a_steer_the_engine_never_confirms_is_sent_again_and_a_retry_adds_none(crew) -> None:
    slot, chat = crew.chat()
    await crew.running(slot)
    crew.takes_steers(slot)
    sent = await crew.post(chat, {"text": "late"}, headers=KEY)
    assert sent["status"] == "steered"
    await crew.settle(slot)
    rows = [m for m in slot.messages if m["content"] == "late"]
    # The answer's id is that of the row of the message as it was sent.
    assert [send._names(row, sent["id"]) for row in rows] == [True, False]
    prompts = list(crew.engine.prompts)
    assert await crew.post(chat, {"text": "late"}, headers=KEY) == sent
    await crew.settle(slot)
    assert _texts(slot).count("late") == 2 and crew.engine.prompts == prompts


@pytest.mark.asyncio
async def test_a_bots_chat_keeps_one_row_of_a_steer_never_confirmed(crew, monkeypatch) -> None:
    slot = crew.bots_chat(monkeypatch)
    await crew.running(slot)
    crew.takes_steers(slot)
    sent = await crew.post(crew.id_of(slot), {"text": "late"})
    named: list[tuple[str, ...]] = []
    real = stream.open_turn

    def _open(*args: Any) -> None:
        named.append(args[4])
        real(*args)

    with patch.object(stream, "open_turn", _open):
        await crew.settle(slot)
    assert [send._names(m, sent["id"]) for m in slot.messages if m["content"] == "late"] == [True]
    assert named == [(sent["id"],)]


@pytest.mark.asyncio
async def test_a_text_already_on_its_way_from_the_dashboard_keeps_its_own_id(crew) -> None:
    slot, chat = crew.chat()
    await crew.running(slot)
    crew.takes_steers(slot)
    slot._pending_steers.append("same")
    slot._steer_delivery_ids["same"] = "d1"
    slot._steer_send_ids["same"] = "s-dashboard"
    sent = await crew.post(chat, {"text": "same"})
    assert (sent["status"], sent["response_id"]) == ("queued", None)
    assert slot._steer_send_ids == {"same": "s-dashboard"} and crew.engine.steers == []
    assert [send._names(entry, sent["id"]) for entry in slot._queue] == [True]
    slot._pending_steers.clear()
    slot._steer_delivery_ids.clear()
    slot._steer_send_ids.clear()


@pytest.mark.asyncio
async def test_a_turn_that_does_not_open_in_time_is_accepted(crew, monkeypatch) -> None:
    slot, chat = crew.chat()
    monkeypatch.setattr(send, "OPEN_WAIT_SECS", 0)
    held = asyncio.Event()
    made = crew.state.sessions.get_or_create.return_value

    async def _slow_start(*_args, **_kwargs):
        await held.wait()
        return made

    crew.state.sessions.get_or_create = _slow_start
    try:
        sent = await crew.post(chat)
        assert (sent["status"], sent["response_id"]) == ("accepted", None)
    finally:
        held.set()
    await crew.settle(slot)
    assert len(crew.engine.prompts) == 1


@pytest.mark.asyncio
async def test_a_command_that_opens_no_turn_is_accepted_and_no_wait_is_left(crew) -> None:
    _slot, chat = crew.chat()
    sent = await crew.post(chat, {"text": "/clear"})
    assert (sent["status"], sent["response_id"]) == ("accepted", None)
    assert crew.engine.prompts == []
    assert stream.book(crew.state).expected == {}


# ── the same key ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_same_key_sends_once_and_answers_the_same(crew) -> None:
    slot, chat = crew.chat()
    first = await crew.post(chat, headers=KEY)
    assert await crew.post(chat, headers=KEY) == first
    refused = await crew.post(chat, {"text": "other"}, status=422, headers=KEY)
    assert refused["error"]["code"] == "idempotency_key_reused"
    await crew.settle(slot)
    assert _texts(slot) == ["hello"] and len(crew.engine.prompts) == 1


@pytest.mark.asyncio
async def test_no_key_sends_each_time(crew) -> None:
    slot, chat = crew.chat()
    ids = set()
    for _ in range(2):
        ids.add((await crew.post(chat))["id"])
        await crew.settle(slot)
    assert len(ids) == 2 and _texts(slot) == ["hello", "hello"]


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["before the send", "after the send", "after a steer"])
async def test_a_retry_after_a_stop_tells_what_the_saved_chat_holds_and_sends_nothing(
    crew, monkeypatch, tmp_path_factory, where
) -> None:
    slot, chat = crew.chat()
    if where == "after a steer":
        await crew.running(slot)
        crew.takes_steers(slot)
    left = tmp_path_factory.mktemp("left") / "data"
    stopped, real_flush = threading.Event(), crew.state.flush_slot_now

    def _flush(saved: Any) -> bool:
        # Unless it is saved below, the gateway stops before the chat's file holds the message.
        assert stopped.wait(30)
        return real_flush(saved)

    class _Taken(list):
        def append(self, text: str) -> None:
            if where == "after the send":
                assert real_flush(slot)
            crew.leave(left)
            stopped.set()
            super().append(text)

    with monkeypatch.context() as during:
        during.setattr(crew.state, "flush_slot_now", _flush)
        if where == "before the send":
            real = send._through_the_dashboard

            async def _through(*args: Any) -> web.StreamResponse:
                crew.leave(left)
                stopped.set()
                return await real(*args)

            during.setattr(send, "_through_the_dashboard", _through)
        elif where == "after the send":
            crew.engine.prompts = _Taken()
        else:
            crew.engine.steers = _Taken()
        sent = await crew.post(chat, headers=KEY)
        await crew.settle(slot)

    crew.restart(left, monkeypatch)
    slot, chat_after = crew.chat()
    assert chat_after == chat
    async with TestClient(TestServer(_app(crew))) as client:
        crew.http = client
        for _ in range(2):
            if where == "after the send":
                again = await crew.post(chat, headers=KEY)
                assert (again["id"], again["status"]) == (sent["id"], "accepted")
            else:
                gone = await crew.post(chat, status=404, headers=KEY)
                assert gone["error"]["code"] == "idempotency_result_gone"
        refused = await crew.post(chat, {"text": "other"}, status=422, headers=KEY)
        assert refused["error"]["code"] == "idempotency_key_reused"
        assert crew.engine.prompts == [] and not slot._queue
        # The caller read the chat and chose to send again.
        new = await crew.post(chat, headers={"Idempotency-Key": "another"})
        assert new["status"] == "started"
        await crew.settle(slot)
    assert len(crew.engine.prompts) == 1


@pytest.mark.asyncio
async def test_a_key_that_cannot_be_kept_sends_nothing(crew, monkeypatch) -> None:
    slot, chat = crew.chat()

    def _full(*_args: Any) -> None:
        raise OSError("disk")

    monkeypatch.setattr(crew.http.app[idem.STORE_KEY], "save", _full)
    refused = await crew.post(chat, status=503, headers=KEY)
    assert refused["error"]["code"] == "instance_unavailable"
    assert _texts(slot) == [] and crew.engine.prompts == []


class _Saves:
    """The saves of one chat, held until :attr:`go` is set; other chats save as usual."""

    def __init__(self, crew: _Crew, slot: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self.asked, self.go = threading.Event(), threading.Event()
        real = crew.state.flush_slot_now

        def _flush(saved: Any) -> bool:
            if saved is slot:
                self.asked.set()
                assert self.go.wait(default_timeout())
            return real(saved)

        monkeypatch.setattr(crew.state, "flush_slot_now", _flush)


def _ids(slot: Any) -> list[str]:
    named = [entry.get("meta") for entry in [*slot.messages, *slot._queue]]
    return [i for meta in named for i in stream.meta_message_ids(meta)]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["started", "steered", "queued"])
async def test_an_answer_comes_after_the_message_is_on_disk(crew, monkeypatch, status) -> None:
    slot, chat = crew.chat()
    if status != "started":
        await crew.running(slot)
    if status == "steered":
        crew.takes_steers(slot)
    store = crew.http.app[idem.STORE_KEY]
    path = crew.state.conversation_log._path(slot_history_key(slot))
    real, on_disk = store.save, []

    def _save(caller: str, key: str, record: dict[str, Any]) -> None:
        if record["kind"] != idem.UNFINISHED:
            on_disk.append(path.read_text(encoding="utf-8") if path.exists() else "")
        real(caller, key, record)

    monkeypatch.setattr(store, "save", _save)
    # The dashboard path's own save is started and not awaited: here it never lands.
    monkeypatch.setattr(chat_delivery, "start_queue_persist", lambda *_args: None)
    sent = await crew.post(chat, headers=KEY)
    assert sent["status"] == status and len(on_disk) == 1
    assert sent["id"] in on_disk[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True])
async def test_a_message_saved_after_the_503_is_accepted_on_a_retry(
    crew, monkeypatch, busy
) -> None:
    slot, chat = crew.chat()
    if busy:
        await crew.running(slot)
    saves = _Saves(crew, slot, monkeypatch)
    monkeypatch.setattr(send, "STORE_WAIT_SECS", 0)
    try:
        refused = await crew.post(chat, status=503, headers=KEY)
        assert "read the chat before you decide" in refused["error"]["message"]
        if busy:
            unsure = await crew.post(chat, status=404, headers=KEY)
            assert unsure["error"]["code"] == "idempotency_result_gone"
        else:
            # The turn itself saves the chat: this route's own save, still held, adds nothing.
            path = crew.state.conversation_log._path(slot_history_key(slot))
            await async_wait_until(
                lambda: path.exists() and _ids(slot)[0] in path.read_text("utf-8")
            )
            assert (await crew.post(chat, headers=KEY))["status"] == "accepted"
    finally:
        saves.go.set()
    monkeypatch.setattr(send, "STORE_WAIT_SECS", default_timeout())
    for _ in range(2):
        again = await crew.post(chat, headers=KEY)
        assert (again["status"], [again["id"]]) == ("accepted", _ids(slot))
    await crew.settle(slot)
    assert _texts(slot).count("hello") == 1
    assert sum("hello" in prompt for prompt in crew.engine.prompts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["the save fails", "the save raises", "past the queue's bounds"])
async def test_a_message_never_saved_is_not_known_before_and_after_a_restart(
    crew, monkeypatch, tmp_path_factory, why
) -> None:
    slot, chat = crew.chat()
    await crew.running(slot)

    def _raise(_slot: Any) -> bool:
        raise OSError("disk")

    if why == "past the queue's bounds":
        monkeypatch.setattr(slot_queue_repository, "MAX_DURABLE_QUEUE_BYTES", 1)
    else:
        monkeypatch.setattr(send, "STORE_WAIT_SECS", 0.1)  # flake-ok: no save ever succeeds
        failing = _raise if why == "the save raises" else (lambda _slot: False)
        monkeypatch.setattr(crew.state, "flush_slot_now", failing)
    refused = await crew.post(chat, status=503, headers=KEY)
    assert refused["error"]["code"] == "instance_unavailable"
    unsure = await crew.post(chat, status=404, headers=KEY)
    assert unsure["error"]["code"] == "idempotency_result_gone"
    # A gateway that stops here leaves the key, and no message.
    left = tmp_path_factory.mktemp("left") / "data"
    crew.leave(left)
    await crew.settle(slot)
    assert _texts(slot).count("hello") == 1
    crew.restart(left, monkeypatch)
    slot, _chat = crew.chat()
    async with TestClient(TestServer(_app(crew))) as client:
        crew.http = client
        unsure = await crew.post(chat, status=404, headers=KEY)
    assert unsure["error"]["code"] == "idempotency_result_gone"
    assert crew.engine.prompts == [] and not slot._queue and _texts(slot) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["waiting", "at rest", "far back"])
async def test_a_message_saved_before_a_restart_is_accepted_on_a_retry(
    crew, monkeypatch, tmp_path_factory, where
) -> None:
    slot, chat = crew.chat()
    busy = where == "waiting"
    if busy:
        await crew.running(slot)
    real = send._became
    copy = tmp_path_factory.mktemp("left") / "data"

    async def _stop(*args: Any) -> Any:
        # The gateway stops once the message is saved, before its answer is kept: with
        # the message still waiting, or with its turn over.
        if not busy:
            await crew.settle(slot)
        if where == "far back":
            # The restarted gateway has only the newest 500 rows in memory.
            for n in range(501):
                slot.append("assistant", f"row {n}")
        await asyncio.to_thread(crew.state._flush_dirty_slots)
        crew.leave(copy)
        return await real(*args)

    monkeypatch.setattr(send, "_became", _stop)
    first = await crew.post(chat, headers=KEY)
    await crew.settle(slot)

    crew.restart(copy, monkeypatch)
    monkeypatch.setattr(chat_persistence, "EAGER_WINDOW_RESTORES", 0)
    (config_dir() / "open_slots.json").write_text(json.dumps({"keys": [slot.key], "ts": 0.0}))
    assert await asyncio.to_thread(restore_open_slots, crew.state) == 1
    slot = crew.state._slots[slot.key]
    # A chat with a waiting message is loaded at the start; one at rest is read later.
    assert slot.window_pending is not busy and crew.id_of(slot) == chat
    on_loop: list[bool] = []
    read = chat_persistence._PendingWindow.read
    log = crew.state.conversation_log
    read_back = log.read_newest_first

    def _read(*args: Any) -> Any:
        on_loop.append(threading.current_thread() is threading.main_thread())
        return read(*args)

    def _read_back(*args: Any, **kwargs: Any) -> Any:
        on_loop.append(threading.current_thread() is threading.main_thread())
        return read_back(*args, **kwargs)

    monkeypatch.setattr(chat_persistence._PendingWindow, "read", _read)
    monkeypatch.setattr(log, "read_newest_first", _read_back)
    if not busy:
        # The file holds the message already: a chat that cannot be saved now changes nothing.
        monkeypatch.setattr(crew.state, "flush_slot_now", lambda _slot: False)
    async with TestClient(TestServer(_app(crew))) as client:
        crew.http = client
        again = await crew.post(chat, headers=KEY)
    assert (again["status"], again["id"]) == ("accepted", first["id"])
    assert on_loop == [False]
    assert _ids(slot) == ([] if where == "far back" else [first["id"]])
    assert crew.engine.prompts == []
    slot._queue.clear()


@pytest.mark.asyncio
async def test_a_message_that_leaves_the_queue_during_the_save_is_saved_again(
    crew, monkeypatch
) -> None:
    slot, chat = crew.chat()
    await crew.running(slot)
    path = crew.state.conversation_log._path(slot_history_key(slot))
    real, taken, loop = crew.state.flush_slot_now, [], asyncio.get_running_loop()

    def _flush(saved: Any) -> bool:
        # The save reads the chat between the two steps of a turn that takes the message.
        if taken or not slot._queue:
            return real(saved)
        taken.append(slot._queue.pop())
        done = real(saved)
        meta = taken[0]["meta"]
        loop.call_soon_threadsafe(lambda: slot.append("user", "hello", "msg msg-u", meta=meta))
        return done

    monkeypatch.setattr(chat_delivery, "start_queue_persist", lambda *_args: None)
    monkeypatch.setattr(send, "OPEN_WAIT_SECS", 0)
    monkeypatch.setattr(crew.state, "flush_slot_now", _flush)
    sent = await crew.post(chat, headers=KEY)
    assert taken and sent["id"] in path.read_text(encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize("cancels", [False, True])
async def test_a_caller_that_leaves_during_the_save_loses_and_doubles_nothing(
    crew, monkeypatch, cancels
) -> None:
    slot, chat = crew.chat()
    other, others_chat = crew.chat("c2")
    await crew.running(slot)
    saves = _Saves(crew, slot, monkeypatch)
    monkeypatch.setattr(send, "STORE_WAIT_SECS", default_timeout())

    class _Server(TestServer):
        # The gateway lets a request whose caller left run on; a cancelled one is safe too.
        async def _make_runner(self, **kwargs: Any) -> web.AppRunner:
            return web.AppRunner(self.app, **{**kwargs, "handler_cancellation": cancels})

    async with TestClient(_Server(_app(crew, store="idem-leaves"))) as client:
        crew.http = client
        left = asyncio.ensure_future(crew.post(chat, headers=KEY))
        try:
            await async_wait_until(saves.asked.is_set)
            # Another request is answered while this one waits for its save.
            crew.engine.go.set()
            assert (await crew.post(others_chat))["status"] == "started"
            left.cancel()
            await asyncio.gather(left, return_exceptions=True)
            if cancels:
                claims = client.app[idem.STORE_KEY].claims
                await async_wait_until(lambda: not claims)
        finally:
            saves.go.set()
        await async_wait_until(lambda: not client.app[idem.STORE_KEY].claims)
        again = await crew.post(chat, headers=KEY)
        assert [again["id"]] == _ids(slot)
        await crew.settle(slot, other)
    assert _texts(slot).count("hello") == 1
    # The other chat's own message is the second.
    assert sum("hello" in prompt for prompt in crew.engine.prompts) == 2


@pytest.mark.asyncio
async def test_a_save_refused_once_is_tried_again(crew, monkeypatch) -> None:
    slot, chat = crew.chat()
    real, refusals = crew.state.flush_slot_now, [False]
    monkeypatch.setattr(
        crew.state, "flush_slot_now", lambda s: refusals.pop() if refusals else real(s)
    )
    assert (await crew.post(chat, headers=KEY))["status"] == "started"
    assert refusals == []
    await crew.settle(slot)


@pytest.mark.asyncio
async def test_a_refused_send_keeps_no_key(crew, monkeypatch) -> None:
    slot, chat = crew.chat()
    real = send._Target.gone
    monkeypatch.setattr(send._Target, "gone", lambda _self: True)
    await crew.post(chat, status=404, headers=KEY)
    monkeypatch.setattr(send._Target, "gone", real)
    assert (await crew.post(chat, headers=KEY))["status"] == "started"
    await crew.settle(slot)
    assert _texts(slot) == ["hello"]


@pytest.mark.asyncio
async def test_a_chat_closed_once_it_holds_the_message_does_not_take_it_again(
    crew, monkeypatch
) -> None:
    slot, chat = crew.chat()

    async def _close(state: Any, _slot: Any) -> None:
        # The await between the user row and the turn.
        del state._slots[slot.key]

    with monkeypatch.context() as during:
        during.setattr(chat_handlers, "maybe_auto_link_slack", _close)
        closed = await crew.post(chat, status=404, headers=KEY)
    assert closed["error"]["code"] == "not_found"
    assert _texts(slot) == ["hello"]
    # Opened again from the history, with its rows and its id.
    crew.state._slots[slot.key] = slot
    again = await crew.post(chat, headers=KEY)
    assert (again["status"], [again["id"]]) == ("accepted", _ids(slot))
    assert _texts(slot) == ["hello"] and crew.engine.prompts == []


# ── which chats ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_an_unknown_chat_is_404_and_none_is_made(crew) -> None:
    crew.chat()
    before = set(crew.state._slots)
    for chat in ("chat_" + "0" * 32, "c1", "chat-9"):
        refused = await crew.post(chat, status=404)
        assert refused["error"]["code"] == "not_found"
    assert set(crew.state._slots) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["closed", "replaced", "reset", "unlisted"])
async def test_a_chat_gone_during_the_send_is_404_and_none_is_made(crew, monkeypatch, how) -> None:
    slot, chat = crew.chat()
    real = chat_handlers.load_window_off_loop

    async def _leave(found: Any) -> None:
        # Among the last awaits before the send reads the slot.
        await real(found)
        if how == "reset":
            monkeypatch.setattr(
                "kiro_crew.dashboard.chat_utils_slots.slot_history_key", lambda _s: "dashboard:new"
            )
            return
        if how == "unlisted":
            monkeypatch.setattr(crew_api_chat_rows, "listed", lambda *_a, **_k: False)
            return
        del crew.state._slots[slot.key]
        if how == "replaced":
            crew.state.get_or_create_slot(slot.key)

    monkeypatch.setattr(chat_handlers, "load_window_off_loop", _leave)
    refused = await crew.post(chat, status=404)
    assert refused["error"]["code"] == "not_found"
    assert (slot.key in crew.state._slots) is (how != "closed")
    assert crew.engine.prompts == []
    assert all(_texts(s) == [] for s in [slot, *crew.state._slots.values()])


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["never there", "closed during the send"])
async def test_the_dashboards_own_send_still_makes_a_missing_chat(crew, monkeypatch, how) -> None:
    key = "chat-7"
    if how != "never there":
        crew.chat(key)
        real = chat_handlers.load_window_off_loop

        async def _leave(found: Any) -> None:
            await real(found)
            crew.state._slots.pop(key, None)

        monkeypatch.setattr(chat_handlers, "load_window_off_loop", _leave)
    before = crew.state._slots.get(key)
    resp = await crew.http.post("/api/chat?ws=1", json={"message": "hello", "slot": key})
    assert resp.status == 200, await resp.text()
    made = crew.state._slots[key]
    assert made is not before and _texts(made) == ["hello"]


@pytest.mark.asyncio
async def test_a_chat_under_a_name_the_send_would_change_is_404_and_none_is_made(crew) -> None:
    slot, chat = crew.chat()
    del crew.state._slots[slot.key]
    slot.key = "dashboard:c1"
    crew.state._slots[slot.key] = slot
    assert crew.id_of(slot) == chat
    await crew.post(chat, status=404)
    assert list(crew.state._slots) == [slot.key] and _texts(slot) == []


@pytest.mark.asyncio
async def test_a_bots_chat_gone_during_the_send_is_404(crew) -> None:
    from kiro_crew.members import DM_SLOT_KEY_PREFIX, DM_SLOT_MODE

    slot = crew.state.get_or_create_slot(DM_SLOT_KEY_PREFIX + "ada", mode=DM_SLOT_MODE)
    del crew.state._slots[slot.key]
    request = make_mocked_request("POST", "/", app=crew.http.app)
    request["user"], request["app"], request["is_dashboard_user"] = OWNER, "", True
    target = send._Target(crew.state, slot, "dashboard:" + slot.key, None)
    refused = await send._through_the_dashboard(request, target, "hello", "msg_" + "0" * 32)
    assert send._refused(request, refused).status == 404
    assert slot.key not in crew.state._slots


@pytest.mark.asyncio
@pytest.mark.parametrize(("mark", "value"), [("cron_run_read_only", True), ("executor", "remote")])
async def test_a_read_only_chat_takes_no_message(crew, mark, value) -> None:
    slot, chat = crew.chat()
    setattr(slot, mark, value)
    refused = await crew.post(chat, status=409)
    assert refused["error"]["code"] == "chat_read_only"
    assert _texts(slot) == [] and not slot._queue


# ── the body ─────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        "not json",
        b"\xff\xfe",
        "[" * 100_000,
        [],
        {},
        {"text": ""},
        {"text": "  \n"},
        {"text": 3},
        {"text": "hi", "agent": "other"},
        {"text": "hi", "slot": "c2"},
    ],
    ids=lambda body: repr(body)[:20],
)
async def test_a_body_that_is_not_one_text_is_400(crew, body) -> None:
    slot, chat = crew.chat()
    refused = await crew.post(chat, body, status=400)
    assert refused["error"]["code"] == "invalid_request"
    assert _texts(slot) == []


@pytest.mark.asyncio
async def test_a_body_past_its_bound_is_413(crew, monkeypatch) -> None:
    _slot, chat = crew.chat()
    monkeypatch.setattr(send, "BODY_MAX", 100)
    refused = await crew.post(chat, {"text": "x" * 200}, status=413)
    assert refused["error"]["code"] == "payload_too_large"


# ── who ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["X-Test-User", "X-Test-Grant"])
async def test_anyone_but_the_machine_owner_is_403(crew, header) -> None:
    slot, chat = crew.chat()
    refused = await crew.post(chat, status=403, headers={header: "someone-else"})
    assert refused["error"]["code"] == "owner_only"
    assert _texts(slot) == []


@pytest.fixture
def seen(monkeypatch) -> list[web.Request]:
    """The requests this route hands to the dashboard's own send."""
    requests: list[web.Request] = []
    real = chat_handlers.api_chat

    async def _api_chat(request: web.Request) -> web.StreamResponse:
        requests.append(request)
        return await real(request)

    monkeypatch.setattr(chat_handlers, "api_chat", _api_chat)
    return requests


@pytest.mark.asyncio
async def test_the_send_is_the_callers_own_request(crew, seen) -> None:
    _slot, chat = crew.chat()
    await crew.post(chat)
    [request] = seen
    assert request["user"] == OWNER and request["app"] == ""
    assert request.remote == "127.0.0.1" and request.query["ws"] == "1"


async def _relayed(crew: _Crew, kind: CrewKind, user: str, chat: str) -> tuple[int, Any]:
    ingress = relay_ingress.RelayIngress(enabled=True)
    owner = {"owner_user_id": OWNER} if kind is CrewKind.PERSONAL else {}
    ingress.bind_host(HostBinding(crew_kind=kind, **owner))
    app = _app(
        crew,
        relay_ingress.relay_ingress_middleware(strict_internal_paths=_STRICT_INTERNAL_API_PATHS),
        token_auth_middleware(port=5476),
    )
    app[relay_ingress.RELAY_INGRESS_APP_KEY] = ingress
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            MESSAGES_PATH.replace("{chat_id}", chat),
            data=json.dumps({"text": "hello"}),
            headers=ingress.stamp_headers([], relay_user=user),
        )
        return resp.status, await resp.json()


@pytest.mark.asyncio
async def test_a_personal_crews_owner_sends_through_the_relay_and_stays_remote(crew, seen) -> None:
    slot, chat = crew.chat()
    status, sent = await _relayed(crew, CrewKind.PERSONAL, OWNER, chat)
    assert (status, sent.get("status")) == (202, "started"), sent
    [request] = seen
    # The clone keeps the relay's peer name: read off the socket again it would be this
    # computer's own address.
    assert request.remote == RELAY_REMOTE and not is_direct_local_request(request)
    assert _texts(slot) == ["hello"]


@pytest.mark.asyncio
@pytest.mark.parametrize("user", ["kiro-user.teammate-0002", OWNER])
async def test_a_team_crews_caller_is_403_through_the_relay(crew, seen, user) -> None:
    slot, chat = crew.chat()
    status, refused = await _relayed(crew, CrewKind.TEAM, user, chat)
    assert (status, refused["error"]["code"]) == (403, "owner_only")
    assert seen == [] and _texts(slot) == []


# ── the tables and the contract ──────────────────────────────────────────────


def test_the_route_is_one_row_in_every_table() -> None:
    key = ("POST", MESSAGES_PATH)
    assert key not in crew_api_auth.APP_SERVED_ROUTES
    assert crew_api_auth.OWNER_ONLY_PUBLIC_ROUTES[MESSAGES_PATH] == send.OPERATION
    assert route_access.ROUTES[key].action == send.OPERATION
    public = yaml.safe_load((_SPEC / "crew-public.yaml").read_text(encoding="utf-8"))
    op = public["paths"][MESSAGES_PATH]["post"]
    assert op["x-crew-available-to"] in ("owner", ["owner"])


def test_an_id_passes_the_send_ids_own_check() -> None:
    from kiro_crew.dashboard.chat_delivery import normalize_send_id

    for n in range(500):
        made = "msg_" + idem._digest(str(n))[:32]
        assert normalize_send_id(made) == made


@pytest.mark.asyncio
async def test_the_answer_fits_the_contract(crew) -> None:
    _slot, chat = crew.chat()
    components = yaml.safe_load((_SPEC / "components.yaml").read_text(encoding="utf-8"))
    schema = {"$ref": "#/components/schemas/ChatMessage", "components": components["components"]}
    Draft202012Validator(schema).validate(await crew.post(chat))


def test_message_ids_are_whole_and_within_a_metadata_value() -> None:
    ids = tuple(f"msg_{n:032x}" for n in range(40))
    record = stream._Turn("c1", "h", 1, "resp_" + "0" * 32, 0, "", message_ids=ids)
    named = stream._Builder(record, "chat_x").response("in_progress")["metadata"]["message_ids"]
    assert named.split(",") == list(ids[:13]) and len(named) <= stream.MESSAGE_IDS_MAX


@pytest.mark.asyncio
@pytest.mark.parametrize(("app", "bot"), [("", False), ("some-app", False), ("", True)])
@pytest.mark.parametrize("busy", ["", "queue", "steer"])
@pytest.mark.parametrize("field", ["sendId", "sendIds"])
async def test_a_client_cannot_give_its_message_an_id_of_this_route(
    crew, monkeypatch, app, bot, busy, field
) -> None:
    slot = crew.bots_chat(monkeypatch) if bot else crew.chat()[0]
    slot._app = app
    theirs = "msg_" + "0" * 32
    waiting = stream.expect(crew.state, theirs)
    if busy:
        await crew.running(slot)
        crew.takes_steers(slot)
    resp = await crew.http.post(
        "/api/chat?ws=1",
        json={
            "message": "mine",
            "slot": slot.key,
            "steer": busy == "steer",
            "responsive": bot,
            "meta": {field: theirs if field == "sendId" else [theirs]},
        },
        headers={"X-Test-App": app},
    )
    assert resp.status == 200, await resp.text()
    assert not any(send._names(entry, theirs) for entry in slot._queue)
    await crew.settle(slot)
    assert "mine" in _texts(slot) and "mine" in "".join(crew.engine.prompts)
    assert not any(send._names(row, theirs) for row in slot.messages)
    assert not waiting.done()


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True])
async def test_the_dashboards_own_send_keeps_its_id(crew, busy) -> None:
    slot, _chat = crew.chat()
    if busy:
        await crew.running(slot)
    resp = await crew.http.post(
        "/api/chat?ws=1",
        json={"message": "mine", "slot": slot.key, "meta": {"sendId": "s-abc-123"}},
    )
    assert resp.status == 200, await resp.text()
    await crew.settle(slot)
    assert [m["meta"].get("sendId") for m in slot.messages if m["content"] == "mine"] == [
        "s-abc-123"
    ]


def test_a_clients_other_ids_stay() -> None:
    theirs = "msg_" + "0" * 32
    meta = {"sendId": "s-1", "sendIds": ["s-1", theirs, 3], "files": ["a"]}
    assert stream.without_message_ids(meta) == {**meta, "sendIds": ["s-1", 3]}
    assert stream.without_message_ids({"sendId": theirs, "files": ["a"]}) == {"files": ["a"]}


def test_a_long_list_of_ids_keeps_exactly_what_is_not_ours() -> None:
    ours = [f"msg_{n:032x}" for n in range(5000)]
    others = [f"s-{n}" for n in range(5000)] + [3, None, ["x"], "msg_short", ours[0] + "0"]
    mixed = [value for pair in zip(ours, others) for value in pair] + others[5000:]
    meta = {"sendId": ours[1], "sendIds": mixed, "files": ["a"]}
    assert stream.without_message_ids(meta) == {"sendIds": others, "files": ["a"]}


def test_only_this_routes_ids_are_named() -> None:
    mine = "msg_" + "a" * 32
    row = {"meta": {"sendId": "dashboard-id", "sendIds": ["dashboard-id", mine, 3]}}
    assert stream.sent_ids(SimpleNamespace(_current_message=row, _queued_entries=())) == (mine,)
    assert stream.sent_ids(MagicMock()) == ()
