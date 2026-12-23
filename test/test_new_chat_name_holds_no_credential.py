"""A new chat cannot take a name that holds a credential.

A slot key is answered as it is wherever a session is named by it and stays in the
transcript's file name, so the name is judged before the chat is made: 400
``slot_name_holds_credential``, no chat, and an answer that does not repeat the
name. A chat that already has such a key keeps working.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from chat_test_helpers import _make_state
from dashboard_owner_helpers import as_owner

from kiro_crew.config import KiroCrewConfig
from kiro_crew.dashboard import chat_handlers, openai_compat
from kiro_crew.platform.bootstrap import build_default_context
from kiro_crew.platform.context import set_context
from kiro_crew.platform.defaults import DefaultCredentialPolicy
from kiro_crew.testing.synthetic_credentials import SAMPLE_SLACK_BOT_TOKEN

#: Synthetic, and every character of it is one a slot key keeps.
TOKEN = SAMPLE_SLACK_BOT_TOKEN
CODE = "slot_name_holds_credential"


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr("kiro_crew.dashboard.state.config_dir", lambda: tmp_path)
    monkeypatch.setattr(chat_handlers, "schedule_eager_spawn", lambda *args, **kwargs: None)

    async def run_chat(_st, slot, _message, **_kwargs):
        slot.append("done", "", "done", broadcast=False)

    monkeypatch.setattr(chat_handlers, "_run_chat", run_chat)
    monkeypatch.setattr(openai_compat, "_run_chat", run_chat)
    return _make_state(tmp_path)


async def _post(state, path: str, body: dict, *, app_name: str = "") -> tuple[int, dict]:
    @web.middleware
    async def as_app(request, handler):
        request["app"] = app_name
        return await handler(request)

    app = web.Application(middlewares=[as_app] if app_name else [])
    app["state"] = state
    app.router.add_post("/api/chat/slots", chat_handlers.api_chat_slot_create)
    app.router.add_post("/api/chat/slots/{slot}/resume", chat_handlers.api_chat_slot_resume)
    app.router.add_post("/api/chat", chat_handlers.api_chat)
    app.router.add_post("/v1/chat/completions", openai_compat.api_completions)
    async with TestClient(TestServer(app if app_name else as_owner(app))) as client:
        resp = await client.post(path, json=body)
        return resp.status, await resp.json()


def _create(name: str) -> tuple[str, dict]:
    return "/api/chat/slots", {"name": name}


def _send(name: str) -> tuple[str, dict]:
    return "/api/chat?ws=1", {"slot": name, "message": "hi"}


def _complete(name: str) -> tuple[str, dict]:
    return "/v1/chat/completions", {
        "id": name,
        "model": "kirocrew",
        "messages": [{"role": "user", "content": "hi"}],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("request_of", [_create, _send, _complete])
async def test_a_new_name_with_a_credential_is_refused_and_makes_no_chat(state, request_of):
    status, body = await _post(state, *request_of(TOKEN))

    assert (status, body["code"]) == (400, CODE)
    assert "password, key or token" in str(body["error"])
    assert TOKEN not in str(body)
    assert not state._slots


@pytest.mark.asyncio
async def test_an_apps_completion_publishes_no_such_key(state, monkeypatch):
    """The app is refused before a slot is made, and as for a chat that is there."""
    made: list[object] = []
    with monkeypatch.context() as patched:
        patched.setattr(state, "get_or_create_slot", lambda *a, **k: made.append(a))
        absent = await _post(state, *_complete(TOKEN), app_name="probe-app")

    assert absent[0] == 403 and TOKEN not in str(absent[1])
    assert made == []
    state.get_or_create_slot(TOKEN, agent="kirocrew")
    assert await _post(state, *_complete(TOKEN), app_name="probe-app") == absent


@pytest.mark.asyncio
async def test_the_audit_row_of_a_refused_app_id_does_not_keep_the_id(state, monkeypatch):
    rows: list[dict] = []
    monkeypatch.setattr(
        openai_compat, "sel", lambda: SimpleNamespace(log_api_access=lambda **k: rows.append(k))
    )

    status, _ = await _post(state, *_complete(TOKEN), app_name="probe-app")

    assert status == 403
    (row,) = rows
    assert row["outcome"] == "denied" and TOKEN not in str(row)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["my-tulip-orchard", "member-tulip-orchard"])
async def test_no_audit_row_of_a_refused_app_keeps_a_value_an_added_rule_hides(
    state, monkeypatch, name
):
    """An app naming a chat that is there, a member's id, or a transcript not its own."""

    class Edition(DefaultCredentialPolicy):
        def redact(self, text: str) -> str:
            return super().redact(text).replace("tulip-orchard", "[REDACTED]")

    set_context(dataclasses.replace(build_default_context(KiroCrewConfig()), credentials=Edition()))
    rows: list[dict] = []
    audit = SimpleNamespace(log_api_access=lambda **k: rows.append(k))
    monkeypatch.setattr(openai_compat, "sel", lambda: audit)
    monkeypatch.setattr("kiro_crew.dashboard.handlers.sel", lambda: audit)
    if not name.startswith("member-"):
        state.get_or_create_slot(name, agent="kirocrew")

    status, _ = await _post(state, *_complete(name), app_name="probe-app")
    assert status in (403, 404)
    state.conversation_log._path(f"dashboard:{name}").write_text(
        '{"_type": "metadata", "title": "old"}\n', encoding="utf-8"
    )
    assert await chat_handlers._app_claim_refused(
        state, "probe-app", "chat_resume", (f"dashboard:{name}",)
    )

    assert len(rows) == 2 and all("[REDACTED]" in row["resources"] for row in rows)
    assert "tulip-orchard" not in str(rows)


@pytest.mark.asyncio
async def test_a_resume_under_a_new_name_with_a_credential_is_refused(state):
    path = f"/api/chat/slots/{TOKEN}/resume"
    log = state.conversation_log
    text = '{"_type": "metadata", "title": "old"}\n{"role": "user", "content": "hello"}\n'
    log._path("dashboard:plain").write_text(text, encoding="utf-8")

    for body in ({"key": "dashboard:plain"}, {}):
        status, answer = await _post(state, path, body)
        assert (status, answer["code"]) == (400, CODE) and TOKEN not in str(answer)
        assert not state._slots

    labelled = "/api/chat/slots/password: " + "hunter2hunter2" + "/resume"
    status, answer = await _post(state, labelled, {"key": "dashboard:plain"})
    assert (status, answer["code"]) == (400, CODE), "the fold to a key hides the label"
    log._path(f"dashboard:{TOKEN}").write_text(text, encoding="utf-8")
    assert (await _post(state, path, {}))[0] == 200


@pytest.mark.asyncio
async def test_a_name_check_never_outdates_the_creator_fence(state, monkeypatch):
    """A chat another scheduled run opens while the name is judged stays that run's."""
    real = chat_handlers._slot_name_refusal

    async def slow_check(st, name):
        refusal = await real(st, name)
        if name not in st._slots:
            st.get_or_create_slot(name)._created_by = "cron:other"
        return refusal

    async def creator(_request):
        return "cron:mine"

    monkeypatch.setattr(chat_handlers, "_slot_name_refusal", slow_check)
    monkeypatch.setattr(chat_handlers, "cron_slot_creator", creator)

    status, body = await _post(state, *_create("nightly"))

    assert (status, body["code"]) == (403, "not_creator")
    assert state._slots["nightly"]._created_by == "cron:other"


@pytest.mark.asyncio
async def test_the_name_is_read_as_given_and_as_the_key_made_of_it(state):
    """The fold to a key can part a label from its value; the name still shows both."""
    status, body = await _post(state, *_create("password: " + "hunter2hunter2"))

    assert (status, body["code"]) == (400, CODE)
    assert not state._slots


@pytest.mark.asyncio
async def test_an_added_rule_of_the_edition_refuses_a_name_too(state):
    class Edition(DefaultCredentialPolicy):
        def redact(self, text: str) -> str:
            return super().redact(text).replace("tulip-orchard", "[REDACTED]")

    assert (await _post(state, *_create("tulip-orchard")))[0] == 200
    set_context(dataclasses.replace(build_default_context(KiroCrewConfig()), credentials=Edition()))

    status, body = await _post(state, *_create("my-tulip-orchard"))

    assert (status, body["code"]) == (400, CODE)


@pytest.mark.asyncio
async def test_an_open_chat_with_such_a_key_keeps_working(state):
    state.get_or_create_slot(TOKEN)

    assert (await _post(state, *_create(TOKEN)))[0] == 200
    assert (await _post(state, *_send(TOKEN)))[0] == 200


@pytest.mark.asyncio
async def test_a_closed_chat_with_such_a_key_opens_again(state):
    log = state.conversation_log
    log._path(f"dashboard:{TOKEN}").write_text(
        '{"_type": "metadata", "title": "old"}\n{"role": "user", "content": "hello"}\n',
        encoding="utf-8",
    )

    status, body = await _post(state, *_create(TOKEN))

    assert (status, body.get("key")) == (200, TOKEN)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    [
        "chat-12-1766400000",
        "Artifact: Release notes, week 51",
        "mochi-7f3a9c01",
        "issue-57174-0f8fad5b-d9cb-469f-a165-70867728950e",
        "fix-b9a4850f950cbf1d7a7f8fd4ac1f6a1cf4ea9d10",
        "Reset the password page",
        "\u4f1a\u8bae\u8bb0\u5f55 12-22",
    ],
)
async def test_an_ordinary_name_is_taken(state, name):
    assert (await _post(state, *_create(name)))[0] == 200
