"""``POST /v1/crew/chats``: the owner's client creates a dashboard chat.

A real dashboard state, conversation log, chat list and dashboard create; only the
engine is a double, and no chat here sends a message. The relay tests run the gateway's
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
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from chat_test_helpers import _make_state
from jsonschema import Draft202012Validator

from kiro_crew import model_registry
from kiro_crew.dashboard import chat_handlers, crew_api_auth
from kiro_crew.dashboard import crew_api_chat_create as create
from kiro_crew.dashboard import crew_api_chat_items
from kiro_crew.dashboard import crew_api_chat_names as names
from kiro_crew.dashboard import crew_api_chat_rows, crew_api_chat_stream_route
from kiro_crew.dashboard import crew_api_chats as chats
from kiro_crew.dashboard import crew_api_events
from kiro_crew.dashboard import crew_api_idempotency as idem
from kiro_crew.dashboard import crew_api_instance, crew_api_models, route_access
from kiro_crew.dashboard.chat import restore_open_slots
from kiro_crew.dashboard.chat_folders import CREATED_BY_SESSION, api_chat_folders
from kiro_crew.dashboard.crew_api_conversations import CONVERSATIONS_KEY, ConversationStore
from kiro_crew.dashboard.crew_api_scopes import CREDENTIAL_KEY
from kiro_crew.dashboard.handlers import sessions
from kiro_crew.dashboard.kiro_relay import ingress as relay_ingress
from kiro_crew.dashboard.kiro_relay.caller import RELAY_REMOTE, CrewKind, HostBinding
from kiro_crew.dashboard.origin import is_direct_local_request
from kiro_crew.dashboard.server_internal_paths import _STRICT_INTERNAL_API_PATHS
from kiro_crew.dashboard.token_auth import token_auth_middleware
from kiro_crew.dashboard.token_secret import _get_secret
from kiro_crew.history import ConversationLog
from kiro_crew.testing.wait import async_wait_until

OWNER = "U_HOST_OWNER"
KEY = {"Idempotency-Key": "one-chat"}
ROOT = Path(__file__).resolve().parents[1]
_SPEC = ROOT / "docs/request-for-change/assets/crew-api"
FOLDERS = [
    {"id": "f-mine", "name": "Mine"},
    {"id": "f-app", "name": "An app's", "owner_app": "notes"},
    {"id": "f-bot", "name": "A Bot's", "owner_app": "member:ada"},
]


class _Crew:
    #: The frames read so far (:func:`_frames`).
    sent: list[str]

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.state = self.start()
        self.http: Any = None

    def start(self) -> Any:
        """A dashboard state over this test's data home, as a gateway start makes one."""
        state = _make_state(self.tmp_path)
        state.owner_id = OWNER
        state.context_builder = state.consolidator = state._hook_store = state.slack_client = None
        state.broadcast_ws = MagicMock()
        state._folders = [dict(folder) for folder in FOLDERS]
        state.open_slots_restored = True
        # Where a gateway keeps it, beside what the create's agent pick writes.
        state.conversation_log = ConversationLog()
        # A gateway has its id from its start.
        crew_api_instance._instance_id()
        return state

    async def post(
        self, body: Any = None, *, status: int = 201, headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        sent = {} if body is None else body
        raw = sent if isinstance(sent, (bytes, str)) else json.dumps(sent)
        resp = await self.http.post(names.PATH, data=raw, headers=headers)
        answer = await resp.json()
        assert resp.status == status, answer
        return answer

    async def refused(self, body: Any, status: int, code: str, **sent: Any) -> None:
        """*body* is refused with *code*, and no chat is there after it."""
        answer = await self.post(body, status=status, **sent)
        assert answer["error"]["code"] == code
        assert self.state._slots == {} and self.lines() == []

    async def listed(self) -> list[dict[str, Any]]:
        resp = await self.http.get(names.PATH)
        return (await resp.json())["data"]

    def lines(self) -> list[dict[str, Any]]:
        """The saved metadata of every chat on disk."""
        rows = [
            json.loads(line)
            for path in self.tmp_path.rglob("*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        return [row for row in rows if row.get("_type") == "metadata"]


@web.middleware
async def _identity(request: web.Request, handler):
    request["app"] = request.headers.get("X-Test-App", "")
    request["user"] = request.headers.get("X-Test-User", OWNER)
    request["is_dashboard_user"] = True
    if request.headers.get("X-Test-Grant"):
        request["app"] = "local-grant:g1"
        request[CREDENTIAL_KEY] = SimpleNamespace(grant_id="g1")
    return await handler(request)


def _app(crew: _Crew, *chain: Any) -> web.Application:
    """The routes behind *chain*, or behind :func:`_identity` when none is given."""
    app = web.Application(middlewares=chain or [_identity])
    app["state"] = crew.state
    app["allowed_origins"] = set()
    app[idem.STORE_KEY] = idem.IdempotencyStore(directory=crew.tmp_path / "idem")
    app.router.add_post(names.PATH, create.api_chat_create)
    app.router.add_get(names.PATH, chats.api_chats)
    app[CONVERSATIONS_KEY] = ConversationStore(directory=crew.tmp_path / "conversations")
    app.router.add_get(names.ITEMS_PATH, crew_api_chat_items.api_chat_items)
    app.router.add_get(crew_api_chat_stream_route.PATH, crew_api_chat_stream_route.api_chat_stream)
    app.router.add_get("/v1/crew/events", crew_api_events.api_events)
    app.router.add_get("/api/chat/slots", chat_handlers.api_chat_slots)
    app.router.add_get("/api/chat/slots/{slot}", chat_handlers.api_chat_slot_detail)
    app.router.add_post("/api/chat/slots/{slot}/stop", chat_handlers.api_chat_slot_stop)
    app.router.add_post("/api/chat", chat_handlers.api_chat)
    app.router.add_get("/api/chat/folders", api_chat_folders)
    app.router.add_get("/api/sessions", sessions.api_sessions)
    app.router.add_get("/api/sessions/search", sessions.api_sessions_search)
    return app


@pytest_asyncio.fixture
async def crew(tmp_path, monkeypatch):
    monkeypatch.setenv("KIROCREW_HOME", str(tmp_path))
    monkeypatch.setattr(chat_handlers, "schedule_eager_spawn", lambda *a, **k: None)
    monkeypatch.setattr(
        crew_api_models,
        "usable_models",
        lambda: [
            crew_api_models._row("kirocrew", "agent", ""),
            crew_api_models._row("ada", "bot", ""),
        ],
    )
    crew = _Crew(tmp_path)
    async with TestClient(TestServer(_app(crew))) as client:
        crew.http = client
        yield crew


@pytest.fixture
def seen(monkeypatch) -> list[web.Request]:
    """The requests this route hands to the dashboard's own create."""
    requests: list[web.Request] = []
    real = chat_handlers.api_chat_slot_create

    async def _create(request: web.Request) -> web.StreamResponse:
        requests.append(request)
        return await real(request)

    monkeypatch.setattr(chat_handlers, "api_chat_slot_create", _create)
    return requests


# ── what is made ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_chat_is_the_list_row_with_what_was_chosen(crew) -> None:
    made = await crew.post(
        {"title": "Plan the week", "model": "auto", "agent": "kirocrew", "folder": "f-mine"}
    )
    assert await crew.listed() == [made]
    assert made["title"] == "Plan the week" and made["model"] == "kirocrew"
    assert made["status"] == "idle" and made["id"].startswith(names.ID_PREFIX)
    [slot] = crew.state._slots.values()
    assert (slot.title, slot.agent, slot.agent_kind, slot.folder_id) == (
        "Plan the week",
        "kirocrew",
        "template",
        "f-mine",
    )
    assert slot.model == "auto"
    # On disk before the answer, without a message.
    [line] = crew.lines()
    assert line["title"] == "Plan the week" and line["folder_id"] == "f-mine"


@pytest.mark.asyncio
async def test_an_empty_body_makes_a_plain_chat(crew) -> None:
    made = await crew.post({})
    assert made["title"] is None
    [slot] = crew.state._slots.values()
    assert slot.folder_id == "" and slot.agent_kind == "template"


@pytest.mark.asyncio
async def test_a_bots_name_is_sent_as_a_bot(crew, monkeypatch) -> None:
    bodies: list[Any] = []

    async def _create(request: web.Request) -> web.Response:
        bodies.append(await request.json())
        return web.json_response({"code": "agent_choice_unavailable"}, status=409)

    monkeypatch.setattr(chat_handlers, "api_chat_slot_create", _create)
    # The Bot went away between the check and the create.
    await crew.refused({"agent": "ada"}, 404, "agent_not_found")
    assert bodies == [{"refuse_unserved_model": True, "agent": "ada", "agent_kind": "member"}]


# ── what is refused, before anything is made ─────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        "not json",
        b"\xff\xfe",
        "[" * 50_000,
        [],
        {"title": ""},
        {"title": "  "},
        {"title": 3},
        {"title": None},
        {"title": "x" * 201},
        {"title": "\ud800"},
        {"model": ""},
        {"agent": ["kirocrew"]},
        {"folder": ""},
        {"model": "kirocrew"},
        {"name": "c1"},
        {"key": "c1"},
        {"project": "/tmp"},
        {"workspace": "default"},
        {"title": "ok", "memory_mode": "incognito"},
    ],
    ids=lambda body: repr(body)[:30],
)
async def test_a_wrong_body_is_400(crew, seen, body) -> None:
    await crew.refused(body, 400, "invalid_request")
    assert seen == []


@pytest.mark.asyncio
async def test_a_body_past_its_bound_is_413(crew, monkeypatch) -> None:
    monkeypatch.setattr(create, "BODY_MAX", 20)
    await crew.refused({"title": "x" * 40}, 413, "payload_too_large")


@pytest.mark.asyncio
async def test_an_unknown_agent_is_404(crew, seen) -> None:
    await crew.refused({"agent": "nobody"}, 404, "agent_not_found")
    assert seen == []


@pytest.mark.asyncio
async def test_a_model_the_harness_does_not_serve_is_refused(crew, monkeypatch) -> None:
    monkeypatch.setattr(model_registry, "advertised_models", lambda *_a: ["claude-sonnet-5"])
    await crew.refused({"model": "no-such-model"}, 400, "model_rejected")


@pytest.mark.asyncio
@pytest.mark.parametrize("folder", ["f-none", "f-app", "f-bot", "f-home"])
async def test_a_folder_that_is_not_the_persons_own_is_404(crew, seen, monkeypatch, folder) -> None:
    from kiro_crew.dashboard import mate_folders

    crew.state._folders.append({"id": "f-home", "name": "Ada"})
    monkeypatch.setattr(
        mate_folders, "home_owner_of", lambda _folders, fid: "ada" if fid == "f-home" else ""
    )
    await crew.refused({"folder": folder}, 404, "folder_not_found")
    assert seen == []


@pytest.mark.asyncio
async def test_a_folder_deleted_during_the_create_leaves_no_chat(crew, monkeypatch) -> None:
    async def _gone(*_args: Any, **_kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(chat_handlers, "_unhide_folder", _gone)
    await crew.refused({"folder": "f-mine", "title": "x"}, 404, "folder_not_found", headers=KEY)


@pytest.mark.asyncio
@pytest.mark.parametrize("part", ["key", "open chats", "chat"])
async def test_a_failed_write_leaves_no_chat_and_the_key_free(crew, monkeypatch, part) -> None:
    with monkeypatch.context() as broken:
        if part == "key":

            async def _raise(*_args: Any) -> None:
                raise OSError("disk")

            broken.setattr(idem, "keep_first", _raise)
        elif part == "open chats":
            # The start-up restore holds the file.
            broken.setattr(crew.state, "restoring_open_slots", True)
        else:

            async def _unsaved(*_args: Any) -> bool:
                return False

            broken.setattr(chat_handlers, "_persist_birth_line", _unsaved)
        await crew.refused({"title": "x"}, 503, "instance_unavailable", headers=KEY)
    made = await crew.post({"title": "x"}, headers=KEY)
    assert await crew.listed() == [made]


# ── when a chat can be seen ──────────────────────────────────────────────────

TITLE = "Quarterly plan"
#: Each way to a chat by a route: the request, and what the answer holds when it shows
#: the chat. ``{slot}`` is the chat's slot key and ``{id}`` its Crew API id.
WAYS = {
    "chat list": ("GET", names.PATH, "{id}"),
    "items": ("GET", names.PATH + "/{id}/items", '"object": "list"'),
    "stream": ("GET", names.PATH + "/{id}/stream", "turn_not_running"),
    "events": ("GET", "/v1/crew/events?chat={id}", '"latest_seq"'),
    "dashboard list": ("GET", "/api/chat/slots", "{slot}"),
    "dashboard detail": ("GET", "/api/chat/slots/{slot}", '"messages"'),
    "stop": ("POST", "/api/chat/slots/{slot}/stop", '"ok": true'),
    "older sessions": ("GET", "/api/sessions?user_only=1", "{slot}"),
    "session search": ("GET", "/api/sessions/search?q=quarterly", "{slot}"),
    "folder counts": ("GET", "/api/chat/folders", '"history_count": 1'),
}
#: The ways that need no knowledge of the chat's key.
LISTS = {name for name, (_m, url, _s) in WAYS.items() if "{" not in url}


def _frames(crew: _Crew) -> list[str]:
    """Every frame sent so far, to a socket or to an SSE reader."""
    [queue] = crew.state._sse_queues
    while not queue.empty():
        crew.sent.append(json.dumps(queue.get_nowait(), default=str))
    return crew.sent + [repr(call) for call in crew.state.broadcast_ws.call_args_list]


async def _seen_by(crew: _Crew, slot: Any) -> set[str]:
    """The ways that show *slot*'s chat now."""
    from kiro_crew.dashboard.chat_utils_slots import slot_history_key

    chat = crew_api_chat_rows.chat_id(
        crew_api_chat_rows.id_key(_get_secret()), slot_history_key(slot)
    )
    filled = {"{id}": chat, "{slot}": slot.key}
    shown = set()
    for name, way in WAYS.items():
        method, url, mark = way
        for hole, value in filled.items():
            url, mark = url.replace(hole, value), mark.replace(hole, value)
        resp = await crew.http.request(method, url)
        if mark in await resp.text():
            shown.add(name)
    # A frame sent at this moment, for whatever reason.
    crew.state._do_slots_broadcast()
    if any(slot.key in frame or chat in frame for frame in _frames(crew)):
        shown.add("frames")
    return shown


@pytest.fixture
def held(crew, monkeypatch):
    """Hold a create at one of its steps: ``await held(step)`` gives its slot, its
    running request and the event that lets it go on."""
    crew.sent = []
    crew.state._sse_queues.append(asyncio.Queue())
    slots: list[Any] = []
    real_minted = create._Birth.minted

    def _minted(self: Any, slot: Any, stack: Any) -> None:
        slots.append(slot)
        real_minted(self, slot, stack)

    monkeypatch.setattr(create._Birth, "minted", _minted)

    async def _hold(step: str) -> tuple[Any, asyncio.Task[Any], Any]:
        loop, reached = asyncio.get_running_loop(), asyncio.Event()
        # The last step runs in a thread, the others on the loop.
        go: Any = threading.Event() if step == "open chats" else asyncio.Event()
        owner, name = {
            "folder": (chat_handlers, "_unhide_folder"),
            "key": (idem, "keep_first"),
            "chat": (chat_handlers, "_persist_birth_line"),
            "open chats": (create, "_kept_open"),
        }[step]
        real = getattr(owner, name)

        async def _wait(*args: Any, **kwargs: Any) -> Any:
            reached.set()
            await go.wait()
            return await real(*args, **kwargs)

        def _wait_in_thread(*args: Any) -> Any:
            loop.call_soon_threadsafe(reached.set)
            assert go.wait(30), "the create was never let go on"
            return real(*args)

        monkeypatch.setattr(owner, name, _wait_in_thread if step == "open chats" else _wait)
        body = {"title": TITLE, "agent": "kirocrew", "folder": "f-mine"}
        request = asyncio.ensure_future(crew.http.post(names.PATH, json=body, headers=KEY))
        await asyncio.wait_for(reached.wait(), 30)
        return slots[-1], request, go

    return _hold


def _open_on_disk(crew: _Crew) -> list[str]:
    path = crew.tmp_path / "open_slots.json"
    return json.loads(path.read_text(encoding="utf-8"))["keys"] if path.exists() else []


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["folder", "key", "chat", "open chats"])
async def test_a_chat_is_seen_nowhere_until_it_is_kept_then_everywhere(crew, held, step) -> None:
    slot, request, go = await held(step)
    try:
        seen = await _seen_by(crew, slot)
        again = await crew.post(
            {"title": TITLE, "agent": "kirocrew", "folder": "f-mine"}, status=409, headers=KEY
        )
        sent = await crew.http.post("/api/chat", json={"slot": slot.key, "message": "hi"})
    finally:
        go.set()
    # Before the writes begin a caller that knows the key still finds the chat by it.
    assert seen & (LISTS | {"frames"} if step == "folder" else {*WAYS, "frames"}) == set()
    assert slot.key not in json.dumps(again) and names.ID_PREFIX not in json.dumps(again)
    assert sent.status == 409 and slot.messages == []
    resp = await request
    assert resp.status == 201, await resp.text()
    assert await _seen_by(crew, slot) == {*WAYS, "frames"}
    assert crew.state.get_or_create_slot(slot.key) is slot
    assert await crew.post(
        {"title": TITLE, "agent": "kirocrew", "folder": "f-mine"}, headers=KEY
    ) == (await resp.json())


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["write", "read back", "stopped"])
async def test_a_chat_that_was_not_kept_was_never_seen(crew, held, monkeypatch, fault) -> None:
    from kiro_crew.dashboard import chat_persistence

    tasks: list[Any] = []
    real = create._Birth.settle

    async def _settle(*args: Any) -> Any:
        tasks.append(asyncio.current_task())
        return await real(*args)

    monkeypatch.setattr(create._Birth, "settle", _settle)
    with monkeypatch.context() as broken:
        slot, request, go = await held("open chats")
        assert await _seen_by(crew, slot) == set()
        if fault == "write":
            broken.setattr(crew.state, "_persist_open_slots", lambda: None)
        elif fault == "read back":
            broken.setattr(chat_persistence, "_read_open_slots_snapshot", lambda: ([], {}, False))
        else:
            tasks[0].cancel()
        go.set()
        ended: Any = (await asyncio.gather(request, return_exceptions=True))[0]
        if fault != "stopped":
            assert ended.status == 503
    await async_wait_until(lambda: not crew.http.app[idem.STORE_KEY].claims)
    state = crew.state
    assert state._slots == {} and state._slots_under_construction == set()
    assert state._slots_settling == set() and state.conversation_log._unlisted == set()
    assert crew.lines() == [] and await _seen_by(crew, slot) == set()
    # A gateway that stops here opens nothing, whatever the file still names.
    restarted = crew.start()
    await asyncio.to_thread(restore_open_slots, restarted)
    assert restarted._slots == {}
    if fault == "read back":
        assert _open_on_disk(crew) == [slot.key]
    # The next periodic save takes the key out of the file.
    await asyncio.to_thread(state._persist_open_slots)
    assert _open_on_disk(crew) == []


@pytest.mark.asyncio
async def test_a_periodic_save_during_the_create_keeps_the_chat(crew, monkeypatch) -> None:
    after: list[list[str]] = []
    real = create._kept_open

    def _kept(state: Any, key: str) -> bool:
        kept = real(state, key)
        state._persist_open_slots()
        after.append(_open_on_disk(crew))
        return kept

    monkeypatch.setattr(create, "_kept_open", _kept)
    await crew.post({"title": "x"})
    [key] = crew.state._slots
    assert after == [[key]]


def test_a_save_that_overlaps_the_end_of_the_create_keeps_the_chat(crew) -> None:
    state = crew.state

    class _Slots(dict):
        def items(self) -> Any:
            """The create ends right after the save has read the live chats."""
            before = list(super().items())
            self["chat-1-1"] = SimpleNamespace(memory_mode="persistent")
            state._slots_settling.discard("chat-1-1")
            return before

    state._slots, state._slots_settling = _Slots(), {"chat-1-1"}
    state._persist_open_slots()
    assert _open_on_disk(crew) == ["chat-1-1"]


# ── before the start-up restore has ended ────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [("open_slots_restored", False), ("restoring_open_slots", True)])
async def test_a_create_before_the_restore_ended_touches_nothing(crew, monkeypatch, flag) -> None:
    root = crew.tmp_path / "chats"
    root.mkdir()
    (crew.tmp_path / "config.json").write_text(
        json.dumps({"dashboard": {"session_folder_root": str(root)}}), encoding="utf-8"
    )
    first = await crew.post({"title": "first"}, headers=KEY)
    made = list(root.iterdir())
    assert len(made) == 1
    folder = {"id": "f-hidden", "name": "Hidden", "hidden": True, CREATED_BY_SESSION: "chat-9"}
    crew.state._folders.append(dict(folder))
    sent = {"title": "x", "folder": "f-hidden"}
    with monkeypatch.context() as starting:
        starting.setattr(crew.state, *flag)
        refused = await crew.post(sent, status=503, headers={"Idempotency-Key": "other"})
        assert refused["error"]["code"] == "instance_unavailable"
        assert crew.state._folders[-1] == folder and list(root.iterdir()) == made
        assert len(crew.state._slots) == len(crew.lines()) == 1
        # A key already used is answered as at any other time.
        assert await crew.post({"title": "first"}, headers=KEY) == first
    # The same key runs once the restore has ended, and only now shows the folder.
    await crew.post(sent, headers={"Idempotency-Key": "other"})
    assert crew.state._folders[-1] == {"id": "f-hidden", "name": "Hidden", "hidden": False}
    assert len(list(root.iterdir())) == 2


# ── one key, one chat ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_retry_gets_the_first_chat(crew) -> None:
    first = await crew.post({"title": "x"}, headers=KEY)
    assert await crew.post({"title": "x"}, headers=KEY) == first
    other = await crew.post({"title": "y"}, status=422, headers=KEY)
    assert other["error"]["code"] == "idempotency_key_reused"
    assert await crew.listed() == [first]
    # Without the key it is another request.
    assert (await crew.post({"title": "x"}))["id"] != first["id"]


@pytest.mark.asyncio
async def test_two_at_once_make_one_chat(crew) -> None:
    sent = [crew.http.post(names.PATH, json={"title": "x"}, headers=KEY) for _ in range(4)]
    answers = await asyncio.gather(*sent)
    assert sorted({resp.status for resp in answers}) in ([201], [201, 409])
    assert len(crew.state._slots) == 1


@pytest.mark.asyncio
async def test_a_chat_closed_during_its_create_is_404_and_never_made_again(
    crew, monkeypatch
) -> None:
    real = create._Birth.settle

    async def _closed(self: Any, slot: Any, *args: Any) -> Any:
        settled = await real(self, slot, *args)
        crew.state._slots.pop(slot.key)
        return settled

    monkeypatch.setattr(create._Birth, "settle", _closed)
    gone = await crew.post({}, status=404, headers=KEY)
    assert gone["error"]["code"] == "not_found"
    monkeypatch.setattr(create._Birth, "settle", real)
    again = await crew.post({}, status=404, headers=KEY)
    assert again["error"]["code"] == "idempotency_result_gone"
    assert crew.state._slots == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", ["after the chat is saved", "before the chat is saved"])
async def test_a_retry_after_a_gateway_that_stopped_mid_create(
    crew, monkeypatch, tmp_path_factory, stopped
) -> None:
    copy = tmp_path_factory.mktemp("left") / "data"
    real = create._Birth.settle

    async def _settle(self: Any, slot: Any, applied: bool, persist: Any) -> Any:
        async def _persist() -> bool:
            if stopped.startswith("before"):
                shutil.copytree(crew.tmp_path, copy)
            return await persist()

        settled = await real(self, slot, applied, _persist)
        if stopped.startswith("after"):
            shutil.copytree(crew.tmp_path, copy)
        return settled

    monkeypatch.setattr(create._Birth, "settle", _settle)
    first = await crew.post({"title": "x"}, headers=KEY)

    crew.tmp_path = copy
    monkeypatch.setenv("KIROCREW_HOME", str(copy))
    crew.state = crew.start()
    crew.state.open_slots_restored = False
    async with TestClient(TestServer(_app(crew))) as client:
        crew.http = client
        # Start-up has not opened the saved chats again yet.
        early = await crew.post({"title": "x"}, status=503, headers=KEY)
        assert early["error"]["code"] == "instance_unavailable"
        await asyncio.to_thread(restore_open_slots, crew.state)
        crew.state.open_slots_restored = True
        if stopped.startswith("after"):
            assert await crew.post({"title": "x"}, headers=KEY) == first
            assert await crew.listed() == [first]
        else:
            gone = await crew.post({"title": "x"}, status=404, headers=KEY)
            assert gone["error"]["code"] == "idempotency_result_gone"
            assert crew.state._slots == {}


@pytest.mark.asyncio
async def test_no_save_or_list_has_the_chat_before_its_key_is_kept(crew, monkeypatch) -> None:
    before: list[Any] = []
    real = idem.keep_first

    async def _keep(*args: Any) -> None:
        # What the periodic save writes, and what a dashboard is sent, at this moment.
        await asyncio.to_thread(crew.state._persist_open_slots)
        before.append(json.loads((crew.tmp_path / "open_slots.json").read_text())["keys"])
        before.append(await crew.listed())
        await real(*args)

    monkeypatch.setattr(idem, "keep_first", _keep)
    made = await crew.post({}, headers=KEY)
    assert before == [[], []]
    assert await crew.listed() == [made] and crew.state._slots_under_construction == set()


@pytest.mark.asyncio
async def test_a_client_that_leaves_gets_its_chat_on_a_retry(crew, monkeypatch) -> None:
    entered, go = asyncio.Event(), asyncio.Event()
    real = create._through_the_dashboard

    async def _slow(*args: Any) -> Any:
        entered.set()
        await go.wait()
        return await real(*args)

    monkeypatch.setattr(create, "_through_the_dashboard", _slow)
    left = asyncio.ensure_future(crew.http.post(names.PATH, json={"title": "x"}, headers=KEY))
    await entered.wait()
    left.cancel()
    await asyncio.gather(left, return_exceptions=True)
    go.set()
    await async_wait_until(lambda: not crew.http.app[idem.STORE_KEY].claims)
    made = await crew.post({"title": "x"}, headers=KEY)
    assert await crew.listed() == [made]


# ── who ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["X-Test-User", "X-Test-Grant", "X-Test-App"])
async def test_anyone_but_the_machine_owner_is_403(crew, seen, header) -> None:
    await crew.refused({}, 403, "owner_only", headers={header: "someone-else"})
    assert seen == []


@pytest.mark.asyncio
async def test_the_create_is_the_callers_own_request(crew, seen) -> None:
    await crew.post({}, headers=KEY)
    [request] = seen
    assert request["user"] == OWNER and request["app"] == ""
    assert request.remote == "127.0.0.1" and idem.HEADER not in request.headers


async def _relayed(crew: _Crew, kind: CrewKind, user: str) -> tuple[int, Any]:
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
            names.PATH, json={"title": "x"}, headers=ingress.stamp_headers([], relay_user=user)
        )
        return resp.status, await resp.json()


@pytest.mark.asyncio
async def test_a_personal_crews_owner_creates_through_the_relay_and_stays_remote(
    crew, seen
) -> None:
    status, made = await _relayed(crew, CrewKind.PERSONAL, OWNER)
    assert (status, made.get("title")) == (201, "x"), made
    [request] = seen
    assert request.remote == RELAY_REMOTE and not is_direct_local_request(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("user", ["kiro-user.teammate-0002", OWNER])
async def test_a_team_crews_caller_is_403_through_the_relay(crew, seen, user) -> None:
    status, refused = await _relayed(crew, CrewKind.TEAM, user)
    assert (status, refused["error"]["code"]) == (403, "owner_only")
    assert seen == [] and crew.state._slots == {}


# ── the tables and the contract ──────────────────────────────────────────────


def test_the_route_is_one_row_in_every_table() -> None:
    key = ("POST", names.PATH)
    assert key not in crew_api_auth.APP_SERVED_ROUTES
    assert route_access.ROUTES[key].action == create.OPERATION
    assert route_access.ROUTES[key].tier == route_access.PREVIEW
    assert "chat_create" in crew_api_instance.SERVED_FEATURES
    public = yaml.safe_load((_SPEC / "crew-public.yaml").read_text(encoding="utf-8"))
    op = public["paths"][names.PATH]["post"]
    assert op["operationId"] == names.CREATE_OPERATION_ID
    assert op["x-crew-available-to"] in ("owner", ["owner"])


@pytest.mark.asyncio
async def test_the_answer_and_the_body_fit_the_contract(crew) -> None:
    parts = yaml.safe_load((_SPEC / "components.yaml").read_text(encoding="utf-8"))["components"]

    def schema(name: str) -> dict[str, Any]:
        return {"$ref": f"#/components/schemas/{name}", "components": parts}

    Draft202012Validator(schema(names.SCHEMA)).validate(await crew.post({"title": "x"}))
    asked = parts["schemas"]["ChatCreateRequest"]
    assert set(asked["properties"]) == set(create.FIELDS)
    assert asked["additionalProperties"] is False
    assert asked["properties"]["title"]["maxLength"] == create.TITLE_MAX
