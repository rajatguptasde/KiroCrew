"""What an app's open request may still be sent, and may still change, once the owner takes
away what it was let in for.

The requests run on the real routes behind the real token auth, under a real grant record.
Each withdrawal is made on that record while the request is open: while a turn's caller
reads or waits, while a finished turn is replayed, while a read builds its answer, and
while a request's body is still on its way.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
import test_crew_api_installed_grant_routes as _routes
from aiohttp import web
from test_crew_api_app_credential import _bearer
from test_crew_api_installed_grant_routes import ALL, APP, OTHER_APP, OWNER, _on, _tok
from test_crew_api_response_withdrawal import UNVERIFIED, WITHDRAWN, _withdraw

from kiro_crew.dashboard import crew_api_auth, crew_api_owner
from kiro_crew.dashboard import crew_api_response_background as backgrounds
from kiro_crew.dashboard import crew_api_response_reads as reads
from kiro_crew.dashboard import local_authorization as la
from kiro_crew.dashboard import local_authorization_installed as installed
from kiro_crew.dashboard.crew_api_response_cancel import stop_ended_grant_turns
from kiro_crew.dashboard.crew_api_response_records import STORE_KEY
from kiro_crew.testing.wait import async_wait_until, await_until

_hermetic_home = _routes._hermetic_home
_a_real_install_of_each_app = _routes._a_real_install_of_each_app
audit = _routes.audit
clear_nonces = _routes.clear_nonces
clock = _routes.clock
enabled = _routes.enabled
real = _routes.real
rows = _routes.rows
store = _routes.store

PATH = "/v1/responses"
ASKED = {"model": "alpha", "input": "Tell me"}
#: What the caller's stream ends on for each withdrawal: its next request's own refusal.
REFUSED = {
    "bots_chat": "insufficient_scope",
    "responses_write": "insufficient_scope",
    "only_this_bot": "model_not_found",
    "bot_deleted": "model_not_found",
    "app_off": "grant_paused",
    "revoked": "token_revoked",
}


@pytest.fixture
def grant_id(real, store, monkeypatch) -> str:
    monkeypatch.setattr(la, "gateway_local_authorization", lambda: store)
    monkeypatch.setattr(backgrounds, "UNSETTLED_PAUSE_SECS", 0)

    async def _stop_turn(key: str, **_kwargs: Any) -> str:
        for entered in real.turn.entered:
            if entered["slot"].key in key or key in entered["slot"].key:
                entered["slot"].task.cancel()
        return "soft"

    real.state.sessions.stop_turn = _stop_turn
    real.state.sessions.compaction_in_flight = lambda _key: False
    return _on(store)


def _events(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


async def _next(answer: Any) -> dict[str, Any]:
    """The next event of a stream still being sent."""
    while True:
        line = (
            await await_until(asyncio.ensure_future(answer.content.readline()), what="an event")
        ).decode()
        assert line, "the stream ended"
        if line.startswith("data: {"):
            return json.loads(line[6:])


def _live(real) -> dict[str, dict[str, Any]]:
    return real.state._crew_api_response_store.live


async def _kept(real, response_id: str) -> dict[str, Any]:
    await async_wait_until(lambda: response_id not in _live(real))
    record = await asyncio.to_thread(real.app[STORE_KEY].load, response_id)
    assert record is not None
    return record["response"]


def _say(real, text: str) -> None:
    real.turn.entered[-1]["slot"].append("chunk", text, "chunk")


# -- a turn whose caller waits ------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [kind for kind, _ended in WITHDRAWN])
async def test_a_stream_ends_with_the_refusal_and_its_turn_stops(
    real, store, monkeypatch, grant_id, kind
) -> None:
    real.turn.release = asyncio.Event()  # never set: only a stop ends the turn
    answer = await real.post(PATH, headers=_bearer(_tok(store)), json={**ASKED, "stream": True})
    assert answer.status == 200
    response_id = (await _next(answer))["response"]["id"]
    assert (await _next(answer))["type"] == "response.in_progress"
    await await_until(real.turn.started, what="the turn")

    _withdraw(kind, monkeypatch, store, grant_id)
    _say(real, "text the owner no longer gives. ")
    rest = _events(
        (await await_until(asyncio.ensure_future(answer.read()), what="the end")).decode()
    )

    assert [event["type"] for event in rest] == ["error"]
    assert (rest[0]["code"], rest[0]["sequence_number"]) == (REFUSED[kind], 2)
    kept = await _kept(real, response_id)
    assert (kept["status"], kept["incomplete_details"]) == UNVERIFIED


@pytest.mark.asyncio
async def test_a_reader_that_leaves_on_the_refusal_keeps_the_turns_end(
    real, store, monkeypatch, grant_id
) -> None:
    """Closing on an ``error`` event is what a client does: the turn was still taken away."""
    from kiro_crew.dashboard import crew_api_response_answer as answers

    write = answers.write_sse_or_abort

    async def _write(request: web.Request, resp: web.StreamResponse, frame: bytes) -> None:
        await write(request, resp, frame)
        if b'"type": "error"' in frame or b'"type":"error"' in frame:
            raise ConnectionResetError

    monkeypatch.setattr(answers, "write_sse_or_abort", _write)
    real.turn.release = asyncio.Event()  # never set: only a stop ends the turn
    answer = await real.post(PATH, headers=_bearer(_tok(store)), json={**ASKED, "stream": True})
    response_id = (await _next(answer))["response"]["id"]
    await await_until(real.turn.started, what="the turn")
    _withdraw("only_this_bot", monkeypatch, store, grant_id)
    _say(real, "text the owner no longer gives. ")
    await await_until(asyncio.ensure_future(answer.read()), what="the end")
    kept = await _kept(real, response_id)
    assert (kept["status"], kept["incomplete_details"]) == UNVERIFIED


@pytest.mark.asyncio
async def test_what_a_stream_sent_before_the_withdrawal_stays_sent(
    real, store, monkeypatch, grant_id
) -> None:
    real.turn.release = asyncio.Event()
    answer = await real.post(PATH, headers=_bearer(_tok(store)), json={**ASKED, "stream": True})
    await await_until(real.turn.started, what="the turn")
    _say(real, "The first line is long enough to leave the redactor.\n" * 8)
    seen = []
    while not seen or seen[-1]["type"] != "response.output_text.delta":
        seen.append(await _next(answer))
    _withdraw("responses_write", monkeypatch, store, grant_id)
    _say(real, "SECOND " * 80)
    rest = _events(
        (await await_until(asyncio.ensure_future(answer.read()), what="the end")).decode()
    )
    assert rest[-1]["type"] == "error"
    assert "SECOND" not in json.dumps(rest)
    assert "response.completed" not in [event["type"] for event in rest]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [kind for kind, _ended in WITHDRAWN])
async def test_a_json_answer_keeps_its_id_and_not_the_output(
    real, store, monkeypatch, grant_id, kind
) -> None:
    """The turn ran: its caller is told so, or it would send the request again."""
    real.turn.release = asyncio.Event()
    asking = asyncio.ensure_future(
        real.post(PATH, headers=_bearer(_tok(store)), json={**ASKED, "metadata": {"k": "v"}})
    )
    await await_until(real.turn.started, what="the turn")
    _withdraw(kind, monkeypatch, store, grant_id)
    real.turn.release.set()
    answer = await await_until(asking, what="the answer")
    body = await answer.json()
    assert answer.status == 200, body
    assert (body["status"], body["incomplete_details"]) == UNVERIFIED
    assert (body["output"], body["metadata"]) == ([], {"k": "v"})
    # The record is what the turn was, for a caller that is given the grant back.
    kept = await _kept(real, body["id"])
    assert (kept["status"], kept["output"][0]["content"][0]["text"]) == ("completed", "Done.")


@pytest.mark.asyncio
async def test_a_token_that_ran_out_during_its_turn_takes_nothing_away(
    real, store, clock, grant_id
) -> None:
    real.turn.release = asyncio.Event()
    asking = asyncio.ensure_future(real.post(PATH, headers=_bearer(_tok(store)), json=ASKED))
    await await_until(real.turn.started, what="the turn")
    clock.now += la.ACCESS_TTL_SECS + 1
    real.turn.release.set()
    body = await (await await_until(asking, what="the answer")).json()
    assert (body["status"], body["output"][0]["content"][0]["text"]) == ("completed", "Done.")


@pytest.mark.asyncio
async def test_a_turn_is_not_refused_while_its_app_is_being_updated(
    real, store, monkeypatch, grant_id
) -> None:
    from kiro_crew.apps import crew_api_grant

    real.turn.release = asyncio.Event()
    asking = asyncio.ensure_future(real.post(PATH, headers=_bearer(_tok(store)), json=ASKED))
    await await_until(real.turn.started, what="the turn")
    unreadable = [None] * 6
    approved = crew_api_grant._approved_now
    monkeypatch.setattr(
        crew_api_grant,
        "_approved_now",
        lambda name: unreadable.pop() if unreadable else approved(name),
    )
    real.turn.release.set()
    body = await (await await_until(asking, what="the answer")).json()
    assert body["status"] == "completed", body
    assert not unreadable


@pytest.mark.asyncio
async def test_a_read_is_not_refused_while_its_app_is_being_updated(
    real, store, monkeypatch, grant_id
) -> None:
    from kiro_crew.apps import crew_api_grant

    token = _tok(store)
    done = await (await real.post(PATH, headers=_bearer(token), json=ASKED)).json()
    unreadable: list[None] = []
    approved = crew_api_grant._approved_now
    monkeypatch.setattr(
        crew_api_grant,
        "_approved_now",
        lambda name: unreadable.pop() if unreadable else approved(name),
    )
    judge = crew_api_owner.route_refusal_now

    async def _update_first(*args: Any, **kwargs: Any) -> web.Response | None:
        unreadable.extend([None] * 6)
        return await judge(*args, **kwargs)

    monkeypatch.setattr(crew_api_owner, "route_refusal_now", _update_first)
    read = await real.get(f"{PATH}/{done['id']}", headers=_bearer(token))
    assert (read.status, await read.json()) == (200, done)
    assert not unreadable


def test_a_no_read_while_an_update_was_ending_is_asked_again(monkeypatch) -> None:
    """The first read met the files mid-swap; the update ended before the second."""
    said = [False, True]
    monkeypatch.setattr(backgrounds, "_approval_settled", lambda _grant: True)
    assert backgrounds.told_once_settled(lambda: said.pop(0), "grt_a") is True
    assert backgrounds.told_once_settled(lambda: False, "grt_a") is False
    monkeypatch.setattr(backgrounds, "_approval_settled", lambda _grant: False)
    assert backgrounds.told_once_settled(lambda: False, "grt_a") is None


def test_a_turn_refused_between_two_attempts_starts_no_other() -> None:
    from kiro_crew.dashboard.crew_api_grant_turn import GrantTurn
    from kiro_crew.dashboard.crew_api_turn_withdrawal import TurnHold

    entry: dict[str, Any] = {}
    hold = TurnHold({}, None, None, GrantTurn("grt_a", "m-alpha", "read"), entry)  # type: ignore[arg-type]
    hold.stop(running=False)
    # ``STOP_ASKED`` is what the second attempt asks before it starts.
    assert entry == {backgrounds.STOP_ASKED: True, backgrounds.LEASE_LOST: True}
    kept = {"status": "cancelled", "incomplete_details": None}
    hold.mark(kept)
    assert kept == {"status": "incomplete", "incomplete_details": {"reason": "grant_unverified"}}


@pytest.mark.asyncio
async def test_the_owners_change_stops_that_grants_waiting_turn_alone(
    real, store, monkeypatch, grant_id
) -> None:
    async def _held(headers: dict[str, str]) -> "asyncio.Future[Any]":
        ran = len(real.turn.entered)
        asked = asyncio.ensure_future(real.post(PATH, headers=headers, json=ASKED))
        await async_wait_until(lambda: len(real.turn.entered) > ran)
        return asked

    real.turn.release = asyncio.Event()
    other_grant = _on(store, OTHER_APP)
    mine = await _held(_bearer(_tok(store)))
    theirs = await _held(_bearer(_tok(store, OTHER_APP)))
    # Every lease is past its first check: only the owner's change is left to stop a turn.
    asked_of: list[str] = []
    may_continue = backgrounds._may_continue
    monkeypatch.setattr(
        backgrounds,
        "_may_continue",
        lambda turn: asked_of.append(turn.grant_id) or may_continue(turn),
    )
    assert await stop_ended_grant_turns(real.state) == 0
    _withdraw("responses_write", monkeypatch, store, grant_id)
    assert await stop_ended_grant_turns(real.state) == 1
    body = await (await await_until(mine, what="the stopped turn")).json()
    assert (body["status"], body["output"]) == ("incomplete", [])
    assert not theirs.done()
    assert [entry[backgrounds.LEASED].grant_id for entry in _live(real).values()] == [other_grant]
    real.turn.release.set()
    body = await (await await_until(theirs, what="the other app's turn")).json()
    assert body["status"] == "completed"


# -- a finished turn sent again ------------------------------------------------------------


def _withdraw_after_a_frame(monkeypatch, store, grant_id: str, *kinds: str) -> None:
    sent = reads.write_sse_or_abort

    async def _write(request: Any, resp: Any, frame: bytes) -> None:
        await sent(request, resp, frame)
        if kinds:
            left, taken = [s for s in ALL if s not in kinds], tuple(kinds)
            if taken == ("revoked",):
                store.revoke_grant(grant_id, caller=OWNER)
            else:
                installed.narrow(store, APP, left, caller="app_lifecycle")

    monkeypatch.setattr(reads, "write_sse_or_abort", _write)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "taken, code",
    [
        (("responses:write",), ""),  # ``conversations:read`` still reads the turn
        (("conversations:read",), ""),  # and so does ``responses:write``
        (("responses:write", "conversations:read"), "insufficient_scope"),
        (("revoked",), "token_revoked"),
    ],
)
async def test_a_replay_stops_at_the_event_after_the_withdrawal(
    real, store, monkeypatch, grant_id, taken, code
) -> None:
    headers = _bearer(_tok(store))
    made = await (await real.post(PATH, headers=headers, json=ASKED)).json()
    whole = _events(
        await (await real.get(f"{PATH}/{made['id']}?stream=true", headers=headers)).text()
    )
    _withdraw_after_a_frame(monkeypatch, store, grant_id, *taken)
    answer = await real.get(f"{PATH}/{made['id']}?stream=true&starting_after=1", headers=headers)
    got = _events(await answer.text())
    if not code:
        assert got == whole[2:]
        return
    assert got[0] == whole[2]
    assert [(e["type"], e.get("code"), e["sequence_number"]) for e in got[1:]] == [
        ("error", code, 3)
    ]


@pytest.mark.asyncio
async def test_a_retried_stream_stops_at_the_event_after_the_withdrawal(
    real, store, monkeypatch, grant_id
) -> None:
    headers = {**_bearer(_tok(store)), "Idempotency-Key": "open-request-1"}
    asked = {**ASKED, "stream": True}
    first = _events(await (await real.post(PATH, headers=headers, json=asked)).text())
    assert first[-1]["type"] == "response.completed"
    # The scope that reads a turn is not the one that starts it.
    _withdraw_after_a_frame(monkeypatch, store, grant_id, "responses:write")
    again = _events(await (await real.post(PATH, headers=headers, json=asked)).text())
    assert again[0] == first[0]
    assert [(e["type"], e.get("code")) for e in again[1:]] == [("error", "insufficient_scope")]
    assert len(real.turn.entered) == 1


# -- a stop its caller waits on --------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["", "responses_write", "revoked"])
async def test_a_cancel_says_the_turn_stopped_without_its_output(
    real, store, monkeypatch, grant_id, kind
) -> None:
    real.turn.release = asyncio.Event()
    asking = asyncio.ensure_future(real.post(PATH, headers=_bearer(_tok(store)), json=ASKED))
    await await_until(real.turn.started, what="the turn")
    _say(real, "said before the stop")
    ((response_id, _entry),) = _live(real).items()
    stop_turn = real.state.sessions.stop_turn

    async def _stop_and_withdraw(key: str, **kwargs: Any) -> str:
        if kind:
            _withdraw(kind, monkeypatch, store, grant_id)
        return await stop_turn(key, **kwargs)

    real.state.sessions.stop_turn = _stop_and_withdraw
    answer = await real.post(f"{PATH}/{response_id}/cancel", headers=_bearer(_tok(store)))
    body = await answer.json()
    assert (answer.status, body["id"], body["status"]) == (200, response_id, "cancelled"), body
    assert bool(body["output"]) is not bool(kind)
    await await_until(asking, what="the turn's own answer")


# -- a read, judged before its answer leaves ---------------------------------------------------


READS = [
    ("/v1/models", ALL),
    ("/v1/conversations", ["conversations:read"]),
    ("/v1/conversations/{conv}", ["conversations:read"]),
    ("/v1/conversations/{conv}/items", ["conversations:read"]),
    ("/v1/responses/{resp}", ["conversations:read", "responses:write"]),
    ("/v1/responses/{resp}/input_items", ["conversations:read"]),
    ("/v1/crew/info", ALL),
]


async def _things(real, store) -> dict[str, str]:
    made = await (await real.post(PATH, headers=_bearer(_tok(store)), json=ASKED)).json()
    return {"resp": made["id"], "conv": made["conversation"]["id"]}


def _withdraw_while_answering(monkeypatch, withdraw: Any) -> None:
    """The owner's change lands once the handler has read everything and builds its answer."""
    build = web.json_response

    def _build(*args: Any, **kwargs: Any) -> web.Response:
        withdraw()
        return build(*args, **kwargs)

    monkeypatch.setattr(web, "json_response", _build)


@pytest.mark.asyncio
@pytest.mark.parametrize("path, needs", READS)
@pytest.mark.parametrize("how", ["scopes", "one scope", "revoked"])
async def test_a_read_is_judged_again_before_it_is_answered(
    real, store, monkeypatch, grant_id, path, needs, how
) -> None:
    things = await _things(real, store)
    headers = _bearer(_tok(store))
    taken = {"scopes": needs, "one scope": needs[:1], "revoked": []}[how]

    def _change() -> None:
        if how == "revoked":
            store.revoke_grant(grant_id, caller=OWNER)
        else:
            left = [scope for scope in ALL if scope not in taken]
            installed.narrow(store, APP, left, caller="app_lifecycle")

    _withdraw_while_answering(monkeypatch, _change)
    answer = await real.get(path.format(**things), headers=headers)
    body = await answer.json()
    if how == "one scope" and len(needs) > 1:
        # Any one of the route's scopes is enough, as when the request was let in.
        assert answer.status == 200, body
    elif how == "revoked" or needs is ALL:
        assert (answer.status, body["error"]["code"]) == (401, "token_revoked"), body
    else:
        assert (answer.status, body["error"]["code"]) == (403, "insufficient_scope"), body


def test_every_app_route_is_a_read_or_a_change() -> None:
    """A route that only reads is judged before its answer; every other before it changes
    anything. A new route that is a ``POST`` read has to be named."""
    by_post = {key for key in crew_api_auth.APP_SERVED_ROUTES if key[0] != "GET"}
    assert {key for key in by_post if crew_api_auth.only_reads(key)} == {
        ("POST", "/v1/crew/memory/recall"),
        ("POST", "/v1/crew/knowledge/search"),
    }
    assert all(map(crew_api_auth.only_reads, crew_api_auth.APP_SERVED_ROUTES - by_post))


# -- a change, judged before it is made ----------------------------------------------------------


MULTIPART = (
    b'--b\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nuser_data\r\n'
    b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.txt"\r\n'
    b"Content-Type: text/plain\r\n\r\nhello\r\n--b--\r\n"
)
CHANGES = [
    ("POST", "/v1/conversations", b'{"metadata": {"k": "new"}}', "application/json"),
    ("POST", "/v1/conversations/{conv}", b'{"metadata": {"k": "new"}}', "application/json"),
    ("POST", "/v1/files", MULTIPART, "multipart/form-data; boundary=b"),
    ("POST", PATH, json.dumps(ASKED).encode(), "application/json"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path, body, kind", CHANGES)
@pytest.mark.parametrize("lost", [True, False])
async def test_a_slow_body_is_judged_again_before_anything_changes(
    real, store, monkeypatch, grant_id, method, path, body, kind, lost
) -> None:
    things = await _things(real, store)
    headers = _bearer(_tok(store))
    before = await (await real.get("/v1/conversations", headers=headers)).json()
    ran = len(real.turn.entered)
    let_in = asyncio.Event()
    verify, loop = store.verify, asyncio.get_running_loop()

    def _verify(*args: Any, **kwargs: Any) -> Any:
        found = verify(*args, **kwargs)
        loop.call_soon_threadsafe(let_in.set)
        return found

    monkeypatch.setattr(store, "verify", _verify)

    async def _slowly():
        yield body[:5]
        await await_until(let_in, what="the request to be let in")
        if lost:
            _withdraw("responses_write", monkeypatch, store, grant_id)
        yield body[5:]

    answer = await real.request(
        method,
        path.format(**things),
        headers={**headers, "Content-Type": kind, "Content-Length": str(len(body))},
        data=_slowly(),
    )
    said = await answer.json()
    if not lost:
        assert answer.status in (200, 201), said
        return
    assert (answer.status, said["error"]["code"]) == (403, "insufficient_scope"), said
    after = await (await real.get("/v1/conversations", headers=headers)).json()
    assert after == before
    assert len(real.turn.entered) == ran


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["responses_write", "revoked"])
async def test_a_change_that_was_made_is_answered_as_made(
    real, store, monkeypatch, grant_id, how
) -> None:
    """A refusal would tell the app nothing was done, and it would do it again."""
    headers = _bearer(_tok(store))
    _withdraw_while_answering(monkeypatch, lambda: _withdraw(how, monkeypatch, store, grant_id))
    answer = await real.post("/v1/conversations", headers=headers, json={})
    body = await answer.json()
    assert (answer.status, body["id"][:5]) == (200, "conv_"), body


@pytest.mark.asyncio
@pytest.mark.parametrize("key", sorted(crew_api_auth.APP_SERVED_ROUTES), ids=" ".join)
async def test_each_app_route_is_judged_where_it_reads_or_before_it_changes(
    monkeypatch, key
) -> None:
    """Every row of the table, on the wrapper every app route passes."""
    from aiohttp.test_utils import make_mocked_request

    from kiro_crew.dashboard import crew_api_owner
    from kiro_crew.dashboard.crew_api_errors import contract_error
    from kiro_crew.dashboard.crew_api_scopes import CREDENTIAL_KEY

    taken, changed = [], []

    async def _judged(_request: Any, asked: tuple[str, str], **_kw: Any) -> Any:
        assert asked == key
        return contract_error(403, "insufficient_scope", "gone", "req_1") if taken else None

    monkeypatch.setattr(crew_api_owner, "require_scope", lambda *_args: None)
    monkeypatch.setattr(crew_api_owner, "route_refusal_now", _judged)

    def _asking() -> web.Request:
        request = make_mocked_request(*key)
        request._read_bytes = b"{}"
        request[CREDENTIAL_KEY] = object()
        return request

    async def _taken_after_the_work(_request: web.Request) -> web.Response:
        taken.append(True)
        return web.json_response({})

    async def _taken_while_the_body_comes(request: web.Request) -> web.Response:
        taken.append(True)
        await request.json()
        changed.append(True)
        return web.json_response({})

    answer = await crew_api_owner.owner_route(_taken_after_the_work, "op", app_route=key)(_asking())
    assert answer.status == (403 if crew_api_auth.only_reads(key) else 200)
    taken.clear()
    answer = await crew_api_owner.owner_route(_taken_while_the_body_comes, "op", app_route=key)(
        _asking()
    )
    assert (answer.status, changed) == (403, [])
