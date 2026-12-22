"""``crew.max_credits`` on ``POST /v1/responses``: a soft cap on what one turn is billed.

The engine reports credits when a prompt ends, so the cap keeps a turn from sending its
next prompt and never cuts the running one.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from test_crew_api_response_stream import _ask_stream
from test_crew_api_response_usage import (  # noqa: F401 -- fixture
    MALFORMED,
    TOKENS,
    TOKENS_GIVEN,
    TRANSIENT,
    _bill,
    _breaks,
    _completes,
    _runs,
    _Stats,
    engine,
)
from test_crew_api_responses import (  # noqa: F401 -- fixtures
    AS_OWNER,
    ASK,
    PATH,
    _ask,
    _contract_error,
    _hermetic_home,
    _Turn,
    _valid,
    client,
)
from test_crew_api_responses_background import BACKGROUND, _ends, _read
from test_crew_api_responses_json_schema import ASKED, GOOD, _ResultTurn, _text

from kiro_crew.acp.client import AcpError
from kiro_crew.acp.types import STOP_REASON_CANCELLED, TurnUsage
from kiro_crew.agent_sdk.backends import (
    ACP_BACKEND_CLAUDE,
    ACP_BACKEND_KAS,
    ACP_BACKEND_KIRO,
    ACP_BACKENDS_BILL_CREDITS,
    ACP_BACKENDS_REPORT_USAGE,
)
from kiro_crew.dashboard import crew_api_instance_events as instance_events
from kiro_crew.dashboard import crew_api_responses as responses
from kiro_crew.dashboard import turn_credit_cap
from kiro_crew.dashboard.chat_turn import queue_cycle
from kiro_crew.dashboard.chat_utils import slot_history_key
from kiro_crew.subagent import SubagentDelivery, SubagentManager
from kiro_crew.subagent_persistence import create_agent_folder, list_orphans, write_result_chunk
from kiro_crew.testing.synthetic_credentials import (
    SAMPLE_AWS_SECRET,
    SAMPLE_SLACK_BOT_TOKEN,
    github_classic,
)
from kiro_crew.testing.wait import async_wait_until, await_until

ONE = TurnUsage(credits=1.0)


def _capped(cap: Any, body: dict[str, Any] = ASK) -> dict[str, Any]:
    return {**body, "crew": {"max_credits": cap}}


@pytest.fixture(autouse=True)
def backend(_floor_monkeypatch):
    """The engine a capped turn is judged on; KAS unless a test names another."""
    configured = AsyncMock(return_value=ACP_BACKEND_KAS)
    _floor_monkeypatch.setattr(responses, "_configured_backend_for_slot", configured)
    return configured


def _refuses_before_a_token(engine: Any, usage: TurnUsage) -> Any:  # noqa: F811
    """The engine bills *usage* and fails with nothing said: the retry's own arm."""

    async def play():
        engine.last_prompt_stats = _Stats(usage)
        raise AcpError(TRANSIENT)
        yield  # an async generator

    return play


# ── the field ────────────────────────────────────────────────────────────────


def test_the_cap_is_read_and_is_not_an_ignored_parameter() -> None:
    parsed = responses.parse_request(_capped(2))
    assert (parsed.max_credits, type(parsed.max_credits)) == (2.0, float)
    assert parsed.ignored == []
    assert responses.parse_request(ASK).max_credits is None
    assert responses.parse_request({**ASK, "crew": {}}).max_credits is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [0, -1, True, "1", None, [], 10**400])
async def test_a_cap_that_is_not_a_number_above_zero_is_refused(client, cap) -> None:  # noqa: F811
    response, body = await _ask(client, _capped(cap))
    _contract_error(response, body, 400, "invalid_request")
    assert client.turn.entered == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "crew", [None, "x", [], {"workdir": "/x"}, {"max_credits": 1, "workdir": "/x"}]
)
async def test_every_other_crew_field_is_still_refused(client, crew) -> None:  # noqa: F811
    response, body = await _ask(client, {**ASK, "crew": crew})
    _contract_error(response, body, 400, "unsupported_parameter")
    assert client.turn.entered == []


# ── the engine ───────────────────────────────────────────────────────────────


def test_the_engines_that_bill_credits_are_named() -> None:
    assert ACP_BACKENDS_BILL_CREDITS == {ACP_BACKEND_KIRO, ACP_BACKEND_KAS}
    assert ACP_BACKENDS_BILL_CREDITS < ACP_BACKENDS_REPORT_USAGE


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_id", [ACP_BACKEND_CLAUDE, "an-engine-nobody-measured", None])
async def test_an_engine_that_bills_no_credits_refuses_the_cap_and_runs_nothing(
    client, backend, engine_id  # noqa: F811
) -> None:
    if engine_id is None:
        backend.side_effect = RuntimeError("no such engine here")
    else:
        backend.return_value = engine_id
    slots = set(client.state._slots)
    response, body = await _ask(client, _capped(1))
    _contract_error(response, body, 422, "capability_unavailable")
    assert client.turn.entered == [] and set(client.state._slots) == slots
    # Judged on the settings the session would start under.
    assert backend.await_args.args[1] is client.state.sessions._cfg
    # Without a cap the same engine runs the turn, and is not asked about.
    backend.reset_mock()
    _response, body = await _ask(client)
    assert body["status"] == "completed"
    backend.assert_not_called()


# ── the turn ─────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_turn_that_finished_over_its_cap_is_completed(client, engine) -> None:  # noqa: F811
    engine.plays = [_completes(engine, TurnUsage(credits=9.0))]
    _response, body = await _ask(client, _capped(0.5))
    assert (body["status"], body["incomplete_details"]) == ("completed", None), json.dumps(body)
    assert body["usage"] == {"credits": 9.0}


@pytest.mark.asyncio
async def test_a_retry_past_the_cap_never_runs(client, engine) -> None:  # noqa: F811
    # Exactly the cap is spent: at it is over it.
    engine.plays = [_breaks(engine, ONE, TRANSIENT), _completes(engine, ONE)]
    _response, body = await _ask(client, _capped(1))
    assert len(engine.plays) == 1
    assert body["status"] == "incomplete", json.dumps(body)
    assert body["incomplete_details"] == {"reason": "budget_exceeded"}
    assert (body["error"], body["usage"]) == (None, {"credits": 1.0})
    _valid("Response", body)
    read = await (await client.get(f"{PATH}/{body['id']}", headers=AS_OWNER)).json()
    for name in ("status", "incomplete_details", "usage"):
        assert read[name] == body[name]


@pytest.mark.asyncio
async def test_the_stream_ends_as_the_answer_does(client, engine) -> None:  # noqa: F811
    engine.plays = [_breaks(engine, ONE, TRANSIENT), _completes(engine, ONE)]
    _response, sent = await _ask_stream(client, _capped(1, {**ASK, "stream": True}))
    assert sent[-1]["type"] == "response.incomplete"
    assert sent[-1]["response"]["incomplete_details"] == {"reason": "budget_exceeded"}
    assert len(engine.plays) == 1


@pytest.mark.asyncio
async def test_a_retry_under_the_cap_runs(client, engine) -> None:  # noqa: F811
    engine.plays = [_breaks(engine, ONE, TRANSIENT), _completes(engine, ONE)]
    _response, body = await _ask(client, _capped(1.5))
    assert engine.plays == []
    # The second prompt passed the cap, and finished: nothing more was to be sent.
    assert (body["status"], body["usage"]) == ("completed", {"credits": 2.0})


@pytest.mark.asyncio
async def test_an_attempt_that_failed_before_a_token_is_billed(
    client, engine  # noqa: F811
) -> None:
    def plays() -> list[Any]:
        return [_refuses_before_a_token(engine, ONE)] * 2 + [_completes(engine, ONE)]

    engine.plays = plays()
    _response, body = await _ask(client)
    assert engine.plays == []
    assert (body["status"], body["usage"]) == ("completed", {"credits": 3.0})
    # The attempts add up: the second one reaches the cap, so the third never runs.
    engine.plays = plays()
    _response, body = await _ask(client, _capped(2))
    assert len(engine.plays) == 1
    assert body["incomplete_details"] == {"reason": "budget_exceeded"}
    assert body["usage"] == {"credits": 2.0}


@pytest.mark.asyncio
async def test_a_prompt_the_engine_never_took_adds_nothing(client, engine) -> None:  # noqa: F811
    # The engine still holds the billing of an earlier turn.
    engine.last_prompt_stats = _Stats(TurnUsage(credits=50.0))
    engine.plays = [_breaks(engine, None, TRANSIENT), _completes(engine, ONE)]
    _response, body = await _ask(client, _capped(5))
    assert engine.plays == []
    assert (body["status"], body["usage"]) == ("completed", {"credits": 1.0})


@pytest.mark.asyncio
async def test_a_turn_that_failed_over_its_cap_keeps_its_failure(
    client, engine  # noqa: F811
) -> None:
    engine.plays = [_breaks(engine, ONE, MALFORMED)]
    _response, body = await _ask(client, _capped(0.5))
    assert (body["status"], body["incomplete_details"]) == ("failed", None)


@pytest.mark.asyncio
async def test_a_later_turn_of_the_conversation_has_no_cap(client, engine) -> None:  # noqa: F811
    engine.plays = [_completes(engine, ONE)]
    _response, first = await _ask(client, _capped(0.5))
    engine.plays = [_breaks(engine, ONE, TRANSIENT), _completes(engine, ONE)]
    later = {**ASK, "conversation": first["conversation"]["id"]}
    _response, body = await _ask(client, later)
    assert engine.plays == []
    assert (body["status"], body["usage"]) == ("completed", {"credits": 2.0})


# ── the second json_schema attempt ───────────────────────────────────────────


class _Asked(_ResultTurn):
    """Each attempt is billed one credit."""

    async def __call__(self, state: Any, slot: Any, message: str, **kwargs: Any) -> None:
        _bill(slot, ONE)
        await super().__call__(state, slot, message, **kwargs)


@pytest.mark.asyncio
async def test_a_turn_over_its_cap_is_not_asked_again_for_its_result(
    client, monkeypatch  # noqa: F811
) -> None:
    turn = _runs(monkeypatch, _Asked([None, GOOD]))
    _response, body = await _ask(client, _capped(1, ASKED))
    assert len(turn.entered) == 1
    assert body["status"] == "incomplete"
    assert body["incomplete_details"] == {"reason": "budget_exceeded"}
    assert body["output"] == []
    turn = _runs(monkeypatch, _Asked([None, GOOD]))
    _response, body = await _ask(client, _capped(1.5, ASKED))
    assert len(turn.entered) == 2 and body["status"] == "completed"


@pytest.mark.asyncio
async def test_a_result_handed_in_over_the_cap_is_given(client, monkeypatch) -> None:  # noqa: F811
    _runs(monkeypatch, _Asked([GOOD]))
    _response, body = await _ask(client, _capped(0.5, ASKED))
    assert body["status"] == "completed" and json.loads(_text(body)) == GOOD


# ── a Stop, and the gate itself ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_stop_wins_over_the_cap(client, monkeypatch) -> None:  # noqa: F811
    class _Stopped(_Turn):
        async def __call__(self, state: Any, slot: Any, message: str, **kwargs: Any) -> None:
            slot._credit_stopped = True
            await super().__call__(state, slot, message, **kwargs)

    turn = _runs(monkeypatch, _Stopped())
    turn.stop_reason = STOP_REASON_CANCELLED
    _response, body = await _ask(client, _capped(1))
    assert (body["status"], body["incomplete_details"]) == ("cancelled", None)


def _running(done: bool = False) -> Any:
    """The turn's task, as the slot holds it."""
    return MagicMock(done=lambda: done)


def _slot(cap: Any, usage: TurnUsage | None, task: Any) -> Any:
    return SimpleNamespace(_max_credits=cap, _billed_usage=usage, _credit_stopped=False, task=task)


@pytest.mark.parametrize(
    ("cap", "usage", "allowed"),
    [
        (None, TurnUsage(credits=99.0), True),
        (2.0, None, True),
        (2.0, TurnUsage(credits=1.9), True),
        (2.0, TurnUsage(credits=2.0), False),
        # Billing the usage object would not give is not counted either.
        (2.0, TurnUsage(credits=float("nan")), True),
        (2.0, TOKENS, True),
    ],
)
def test_the_gate_marks_the_turn_only_when_it_refuses(cap, usage, allowed) -> None:
    slot = _slot(cap, usage, _running())
    assert turn_credit_cap.allows_next_prompt(slot) is allowed
    assert slot._credit_stopped is not allowed


@pytest.mark.parametrize("task", [None, _running(done=True)])
def test_a_refusal_after_the_turn_ended_does_not_mark_it(task) -> None:
    slot = _slot(1.0, ONE, task)
    assert turn_credit_cap.allows_next_prompt(slot) is False
    assert slot._credit_stopped is False


#: What the turn itself left queued; a person's message put back has no kind.
OWN = [
    {"kind": "synthetic_recovery", "meta": {"recoveryTurnId": "t"}},
    {"meta": {"recoveryTurnId": "t"}},
    {"kind": "subagent_completion"},
    {"kind": "workflow_followup"},
    {"kind": "subagent_health_prompt"},
    {"kind": "resource_wake"},
]


@pytest.mark.asyncio
@pytest.mark.parametrize("own", OWN)
async def test_only_the_turns_own_follow_ups_are_dropped(client, own) -> None:  # noqa: F811
    slot = client.state.get_or_create_slot("resp-queue")
    slot.task = _running()
    slot._billed_usage = ONE
    client.state.subagents = MagicMock(settle_queued_delivery=AsyncMock())
    owed = SimpleNamespace(agent_id="a-1")
    slot.note_pending_subagent_delivery("retry", [owed])
    slot.queue_append("retry", **own)
    slot.queue_append("typed by the owner")
    slot._max_credits = 1.5
    turn_credit_cap.drop_follow_ups(client.state, slot)
    assert len(slot._queue) == 2 and slot._credit_stopped is False
    slot._max_credits = 1.0
    turn_credit_cap.drop_follow_ups(client.state, slot)
    assert [item["content"] for item in slot._queue] == ["typed by the owner"]
    assert slot._credit_stopped is True
    # What a dropped report owed is settled: the next start does not announce it again.
    settle = client.state.subagents.settle_queued_delivery
    await async_wait_until(lambda: settle.called)
    settle.assert_called_once_with([owed])


REPORT = "[Subagent completion event]\nAgent `a-1` completed\n" + "finding\n" * 400


@pytest.fixture
def late_report(client, engine, close_subagent_managers, tmp_path, monkeypatch):  # noqa: F811
    """A capped turn that gets a finished sub-agent's report, then ends over its cap."""
    monkeypatch.setattr("kiro_crew.subagent_persistence._SUBAGENTS_DIR", tmp_path / "subagents")
    create_agent_folder("a-1", task="t", parent_session="dashboard:main")
    write_result_chunk("a-1", "the full transcript\n")
    client.state.subagents = SubagentManager(sessions=MagicMock(), ctx_builder=MagicMock())
    finishes = _completes(engine, ONE)
    held: list[Any] = []

    async def play():
        (slot,) = [s for key, s in client.state._slots.items() if key.startswith("resp-")]
        held.append(slot)
        slot.note_pending_subagent_delivery(REPORT, [SubagentDelivery("a-1", 1.0, 0.1)])
        meta = {"subagentCompletion": {"agent": "a-1"}, "textInjected": True}
        slot.queue_append(REPORT, kind="subagent_completion", meta=meta)
        slot.queue_append("typed by the owner")
        async for event in finishes():
            yield event

    # The second play is the owner's message; the report has none.
    engine.plays = [play, _completes(engine, ONE)]
    return held


def _stored_reports(client, slot) -> list[dict[str, Any]]:  # noqa: F811
    path = client.state.conversation_log._path(slot_history_key(slot))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [row for row in rows if "[Subagent completion event]" in str(row.get("content"))]


@pytest.mark.asyncio
async def test_a_report_after_the_cap_is_kept_in_the_transcript_then_settled(
    client, engine, late_report  # noqa: F811
) -> None:
    _response, body = await _ask(client, _capped(1))
    assert engine.plays == []  # the owner's message ran, the report did not
    assert body["incomplete_details"] == {"reason": "budget_exceeded"}
    assert "finding" not in json.dumps(body)
    await async_wait_until(lambda: list_orphans() == [])
    (row,) = _stored_reports(client, late_report[0])
    assert (row["role"], row["content"]) == ("subagent", REPORT)


@pytest.mark.asyncio
async def test_a_report_after_the_cap_is_redacted_before_its_row_is_kept(
    client, engine, late_report, monkeypatch  # noqa: F811
) -> None:
    """The save redacts again; the row in memory, which the dashboard shows, has only this."""
    secrets = [github_classic(), SAMPLE_SLACK_BOT_TOKEN, SAMPLE_AWS_SECRET]
    text = f"{REPORT}a {secrets[0]}\nb {secrets[1]}\naws_secret_access_key={secrets[2]}\nlast line"
    monkeypatch.setitem(globals(), "REPORT", text)  # what the fixture's turn queues
    await _ask(client, _capped(1))
    await async_wait_until(lambda: list_orphans() == [])
    (kept,) = [m["content"] for m in late_report[0].messages if m["role"] == "subagent"]
    (stored,) = _stored_reports(client, late_report[0])
    for content in (kept, stored["content"]):
        assert [secret for secret in secrets if secret in content] == []
        assert content.endswith("last line")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", [{"side_effect": OSError("disk full")}, {"return_value": False}]
)
async def test_a_report_that_was_not_saved_stays_owed(
    client, engine, late_report, monkeypatch, outcome  # noqa: F811
) -> None:
    from kiro_crew.dashboard import chat_runner

    real, failed = chat_runner.save_slot_off_loop, AsyncMock(**outcome)

    async def save(state, slot, **kwargs):
        # The turn's own saves work; the one the report's settlement waits for does not.
        return await (failed if kwargs == {"best_effort": False} else real)(state, slot, **kwargs)

    monkeypatch.setattr(chat_runner, "save_slot_off_loop", save)
    await _ask(client, _capped(1))
    assert engine.plays == []
    await async_wait_until(lambda: failed.called and not client.state._background_tasks)
    # The next gateway start announces it again.
    assert [run["id"] for run in list_orphans()] == ["a-1"]
    assert late_report[0].owes_subagent_delivery([REPORT])


@pytest.mark.asyncio
async def test_a_retry_that_replays_a_report_writes_no_second_row(client) -> None:  # noqa: F811
    slot = client.state.get_or_create_slot("resp-replay")
    slot._billed_usage, slot._max_credits = ONE, 1.0
    slot.append("subagent", REPORT, "msg msg-u")
    slot.queue_append(REPORT, kind="synthetic_recovery")
    slot._queue[0].update(meta={"recoveryTurnId": "t"}, _replays_completion=True)
    turn_credit_cap.drop_follow_ups(client.state, slot)
    assert slot._queue == []
    assert [m["role"] for m in slot.messages if m["content"] == REPORT] == ["subagent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("background", [False, True])
async def test_a_report_that_waited_for_the_turns_end_leaves_the_finished_answer(
    client, engine, background  # noqa: F811
) -> None:
    """A sub-agent that finishes while the prompt runs waits for the turn's task, then
    queues its report and drains it (``_route_subagent_to_tab``)."""
    from kiro_crew.dashboard import chat_runner

    finishes = _completes(engine, ONE)
    held: list[Any] = []
    waiting: list[asyncio.Task[Any]] = []

    async def reports(slot: Any) -> None:
        await asyncio.shield(slot.task)
        slot.queue_append(REPORT, kind="subagent_completion", meta={"textInjected": True})
        await chat_runner._start_next_queued_turn(client.state, slot)

    async def play():
        (slot,) = [s for key, s in client.state._slots.items() if key.startswith("resp-")]
        held.append(slot)
        waiting.append(asyncio.create_task(reports(slot)))
        await asyncio.sleep(0)  # it waits before the turn's reader does
        async for event in finishes():
            yield event

    engine.plays = [play, _completes(engine, ONE)]
    _response, body = await _ask(client, _capped(1, BACKGROUND if background else ASK))
    if background:
        await async_wait_until(_ends, off_loop=True)
        assert [event["type"] for event in _ends()] == ["response.completed"]
        body = await _read(client, body["id"])
    await waiting[0]
    assert (body["status"], body["incomplete_details"]) == ("completed", None), json.dumps(body)
    # The cap still holds: the report is kept in the transcript and sends no prompt.
    assert len(engine.plays) == 1
    assert [m["role"] for m in held[0].messages if m["content"] == REPORT] == ["subagent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [0, 1, 2])
async def test_a_message_the_owner_queued_runs_and_the_answer_is_completed(
    client, engine, failures  # noqa: F811
) -> None:
    """Its retries run too: they repeat the owner's message, not the capped turn's."""
    finishes = _completes(engine, ONE)

    async def first():
        (slot,) = [s for key, s in client.state._slots.items() if key.startswith("resp-")]
        slot.queue_append("also check this")
        async for event in finishes():
            yield event

    fails = [_refuses_before_a_token(engine, ONE)] * failures
    engine.plays = [first, *fails, _completes(engine, ONE)]
    _response, body = await _ask(client, _capped(1))
    assert engine.plays == []
    assert (body["status"], body["incomplete_details"]) == ("completed", None), json.dumps(body)


@pytest.mark.asyncio
async def test_a_turn_over_its_cap_writes_no_synthesis(client, monkeypatch) -> None:  # noqa: F811
    from kiro_crew.dashboard import chat_runner

    started = MagicMock()
    monkeypatch.setattr(
        chat_runner, "synthesis_fire_verdict", AsyncMock(return_value=chat_runner.SYNTHESIS_CLEAR)
    )
    monkeypatch.setattr(chat_runner, "_run_pending_synthesis", started)
    client.state.subagents = MagicMock()
    slot = client.state.get_or_create_slot("resp-synthesis")
    slot._pending_synthesis = True
    slot.task = asyncio.current_task()
    slot._max_credits, slot._billed_usage = 1.0, ONE
    await queue_cycle._finish_queue_cycle(client.state, slot, allow_automatic_successor=True)
    started.assert_not_called()
    assert slot._credit_stopped is True
    assert slot.messages[-1]["cls"] == "done"


# ── a background turn ────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("cap, plays_left, status", [(1, 1, "incomplete"), (1.5, 0, "completed")])
async def test_a_background_turn_stops_at_its_cap_and_its_end_event_says_so(
    client, engine, cap, plays_left, status  # noqa: F811
) -> None:
    engine.plays = [_breaks(engine, ONE, TRANSIENT), _completes(engine, ONE)]
    _response, queued = await _ask(client, _capped(cap, BACKGROUND))
    assert (queued["status"], queued["usage"]) == ("queued", None), json.dumps(queued)
    await async_wait_until(_ends, off_loop=True)
    assert len(engine.plays) == plays_left
    (event,) = _ends()
    assert (event["type"], event["response"]) == (f"response.{status}", queued["id"])
    # The event carries the status alone; the reason is read from the turn.
    assert event["data"] == {"status": status}
    read = await _read(client, queued["id"])
    _valid("Response", read)
    assert read["status"] == status
    if status == "incomplete":
        assert read["incomplete_details"] == {"reason": "budget_exceeded"}
        assert read["usage"] == {"credits": 1.0}


@pytest.mark.asyncio
async def test_an_engine_that_bills_no_credits_refuses_a_background_turn_before_it_is_queued(
    client, backend  # noqa: F811
) -> None:
    backend.return_value = ACP_BACKEND_CLAUDE
    response, body = await _ask(client, _capped(1, BACKGROUND))
    _contract_error(response, body, 422, "capability_unavailable")
    assert client.turn.entered == [] and _ends() == []


@pytest.mark.asyncio
async def test_a_restart_repeats_neither_the_end_nor_the_report_of_a_capped_background_turn(
    client, engine, late_report  # noqa: F811
) -> None:
    _response, queued = await _ask(client, _capped(1, BACKGROUND))
    await async_wait_until(lambda: _ends() and list_orphans() == [], off_loop=True)
    assert engine.plays == []  # the owner's message ran, the report did not
    before = _ends()
    assert [event["response"] for event in before] == [queued["id"]]
    (row,) = _stored_reports(client, late_report[0])
    assert (row["role"], row["content"]) == ("subagent", REPORT)

    # The next process reads the same stream from disk: whole, with the one end.
    log = instance_events.gateway_instance_log()
    log.closed_cleanly()
    page = instance_events.InstanceLog(directory=log.directory).events_after(
        instance_events.OWNER_STREAM, 0, 100
    )
    assert [e for e in page["events"] if e["type"] in instance_events.RESPONSE_ENDS] == before
    # And it finds no sub-agent run left to announce.
    assert list_orphans() == []


@pytest.mark.asyncio
async def test_tokens_without_credits_never_reach_a_cap(client, engine) -> None:  # noqa: F811
    engine.plays = [_breaks(engine, TOKENS, TRANSIENT), _completes(engine, TurnUsage())]
    _response, body = await _ask(client, _capped(0.001))
    assert (body["status"], body["usage"]) == ("completed", TOKENS_GIVEN)


# ── credits add up as decimals ───────────────────────────────────────────────


def test_credits_add_as_the_decimals_the_engine_reports() -> None:
    from kiro_crew.acp._dispatch import add_credits, sum_credit_values
    from kiro_crew.llm_helpers import _sum_usage

    assert 0.7 + 0.1 < 0.8  # what a float sum would bill
    assert add_credits(0.7, 0.1) == 0.8
    metering = [{"unit": "credit", "value": 0.7}, {"unit": "credit", "value": 0.1}]
    assert sum_credit_values(metering) == 0.8
    assert _sum_usage(TurnUsage(credits=0.7), TurnUsage(credits=0.1)).credits == 0.8
    # A sum past float range keeps the total it had.
    assert add_credits(1e308, 1e308) == 1e308


#: The last attempt's credits after 0.7, against a cap of 0.8, and whether that cap is reached.
AROUND_THE_CAP = [(0.1, True), (0.0999999, False), (0.1000001, True)]


@pytest.mark.parametrize(("more", "reached"), AROUND_THE_CAP)
def test_attempts_that_add_up_to_the_cap_reach_it(more, reached) -> None:
    from kiro_crew.llm_helpers import _sum_usage

    billed = _sum_usage(TurnUsage(credits=0.7), TurnUsage(credits=more))
    slot = _slot(0.8, billed, _running())
    assert turn_credit_cap.allows_next_prompt(slot) is not reached
    assert slot._credit_stopped is reached


@pytest.mark.asyncio
@pytest.mark.parametrize(("more", "reached"), AROUND_THE_CAP)
async def test_a_retry_after_attempts_that_reach_the_cap_never_runs(
    client, engine, more, reached  # noqa: F811
) -> None:
    engine.plays = [
        _refuses_before_a_token(engine, TurnUsage(credits=0.7)),
        _refuses_before_a_token(engine, TurnUsage(credits=more)),
        _completes(engine, TurnUsage(credits=0.1)),
    ]
    _response, body = await _ask(client, _capped(0.8))
    assert len(engine.plays) == (1 if reached else 0)
    assert body["status"] == ("incomplete" if reached else "completed"), json.dumps(body)


# ── what the capped turn led to, started outside the queue drain ─────────────


def _spent(slot: Any, cap: float | None) -> None:
    """*slot* has billed 1 credit, against *cap*; ``None`` is no cap."""
    slot._billed_usage, slot._max_credits = ONE, cap


#: A cap of 1 is spent by the one credit billed, 1.5 is not, and ``None`` is no cap.
CAPS = [(1.0, False), (1.5, True), (None, True)]


@pytest.mark.asyncio
@pytest.mark.parametrize(("cap", "starts"), CAPS)
async def test_a_workflow_result_on_an_idle_slot_starts_a_turn_only_under_the_cap(
    client, monkeypatch, cap, starts  # noqa: F811
) -> None:
    from kiro_crew.dashboard import server

    state = client.state
    slot = state.get_or_create_slot("resp-workflow")
    _spent(slot, cap)
    created: dict[str, Any] = {}
    delivered = asyncio.Event()

    async def _create(**kwargs: Any) -> Any:
        created.update(kwargs)
        return SimpleNamespace(
            timeout_secs=kwargs["timeout_secs"],  # flake-ok: handed back, never waited on
            registry=MagicMock(),
        )

    async def _inject(_state: Any, _run_id: str, snapshot: dict, *, on_injected: Any) -> None:
        on_injected(slot, snapshot)
        delivered.set()

    run_chat = AsyncMock()
    monkeypatch.setattr("kiro_crew.workflows.service.WorkflowService.create", _create)
    monkeypatch.setattr("kiro_crew.dashboard.workflow_inject.inject_bound_workflow_result", _inject)
    monkeypatch.setattr("kiro_crew.dashboard.chat._run_chat", run_chat)
    loader = MagicMock()
    loader.load.side_effect = OSError("config unreadable")
    monkeypatch.setattr(server, "KiroCrewConfig", loader)
    state.workflow_startup_stopping = False
    state.task_runner = None
    await server._initialize_workflow_service(state)
    created["on_done"]("run-1", {"name": "wf", "status": "done"})
    await await_until(delivered)
    if starts:
        await await_until(slot.task)
    assert run_chat.await_count == (1 if starts else 0)
    assert (slot.task is None) is not starts and slot._queue == []
    assert any("[Workflow `wf`" in str(m.get("content")) for m in slot.messages) is starts
    assert slot._credit_stopped is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("cap", "starts"), CAPS)
async def test_a_synthesis_re_check_starts_a_turn_only_under_the_cap(
    client, monkeypatch, cap, starts  # noqa: F811
) -> None:
    from kiro_crew.dashboard import chat_runner

    asked: list[asyncio.Task[Any]] = []

    async def _verdict(_state: Any, _slot: Any) -> str:
        asked.append(asyncio.current_task())
        return chat_runner.SYNTHESIS_CLEAR

    launch = MagicMock()
    monkeypatch.setattr(chat_runner, "_SYNTHESIS_RECHECK_SECS", 0.0)
    monkeypatch.setattr(chat_runner, "synthesis_fire_verdict", _verdict)
    monkeypatch.setattr(chat_runner, "_launch_synthesis", launch)
    slot = client.state.get_or_create_slot("resp-recheck")
    _spent(slot, cap)
    slot._pending_synthesis = True
    chat_runner._arm_synthesis_recheck(client.state, slot)
    await async_wait_until(lambda: asked)
    await await_until(asked[0])
    assert launch.call_count == (1 if starts else 0)
    assert slot._credit_stopped is False


def _fact_holds(monkeypatch, slot: Any) -> dict[str, Any]:
    """The sub-agent a health notice names is this session's and still stalled."""
    from kiro_crew.dashboard.chat_utils_injected_rows import SUBAGENT_HEALTH_META
    from kiro_crew.dashboard.chat_utils_slots import effective_session_key

    run = SimpleNamespace(parent_session_key=effective_session_key(slot))
    monkeypatch.setattr(
        "kiro_crew.subagent_manager.health_notice.notice_fact_holds", lambda *_a: True
    )
    return {
        "subagents": MagicMock(get=lambda _id: run),
        "meta": {SUBAGENT_HEALTH_META: {"id": "r"}},
    }


def _subscribed(monkeypatch) -> None:
    """Every resource wake's subscription is current and not paused."""
    service = MagicMock(find_subscription=lambda *_a: (SimpleNamespace(server="s"), "u"))
    service.paused.return_value = False
    monkeypatch.setattr(
        "kiro_crew.mcp_gateway.resource_subscriptions.active_service", lambda: service
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("cap", "starts"), CAPS)
async def test_a_sub_agent_health_notice_starts_a_turn_only_under_the_cap(
    client, monkeypatch, cap, starts  # noqa: F811
) -> None:
    from kiro_crew.dashboard import chat_runner
    from kiro_crew.dashboard.chat_utils_injected_rows import SUBAGENT_HEALTH_PROMPT_KIND

    run_chat = AsyncMock()
    monkeypatch.setattr(chat_runner, "_run_chat", run_chat)
    slot = client.state.get_or_create_slot("resp-health")
    _spent(slot, cap)
    fact = _fact_holds(monkeypatch, slot)
    client.state.subagents = fact["subagents"]
    slot.queue_append("a sub-agent stalled", kind=SUBAGENT_HEALTH_PROMPT_KIND, meta=fact["meta"])
    assert await chat_runner._start_next_queued_turn(client.state, slot) is starts
    if starts:
        await await_until(slot.task)
    assert run_chat.await_count == (1 if starts else 0)
    assert slot._queue == [] and slot._credit_stopped is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("cap", "starts"), CAPS)
async def test_a_resource_wake_starts_a_turn_only_under_the_cap_and_leaves_no_card(
    client, monkeypatch, cap, starts  # noqa: F811
) -> None:
    from kiro_crew.dashboard import chat_runner, session_deliver
    from kiro_crew.dashboard.resource_wakes import queued_wake

    run_chat = AsyncMock()
    monkeypatch.setattr(chat_runner, "_run_chat", run_chat)
    _subscribed(monkeypatch)
    slot = client.state.get_or_create_slot("resp-resource")
    _spent(slot, cap)
    outcome = await session_deliver.deliver(
        client.state, slot, "[Webhook wake]", session_deliver.resource("srv", "sub-1")
    )
    if starts:
        assert outcome == session_deliver.DELIVERED_TURN
        await await_until(slot.task)
    else:
        # What the dispatcher reads as not delivered: the wake is owed again later.
        assert outcome == session_deliver.DELIVERED_QUEUED and not queued_wake(slot, "sub-1")
    assert run_chat.await_count == (1 if starts else 0)
    assert [m for m in slot.messages if m.get("role") == "queued"] == []
    assert slot._queue == [] and slot._credit_stopped is False


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["resource_wake", "subagent_health"])
async def test_an_entry_that_would_send_no_prompt_leaves_a_finished_answer(
    client, monkeypatch, kind  # noqa: F811
) -> None:
    """Its subscription was removed, or its sub-agent has ended, while it was queued."""
    from kiro_crew.dashboard import chat_runner
    from kiro_crew.dashboard.chat_utils_injected_rows import SUBAGENT_HEALTH_PROMPT_KIND

    kinds = {"resource_wake": "resource_wake", "subagent_health": SUBAGENT_HEALTH_PROMPT_KIND}
    slot = client.state.get_or_create_slot("resp-stale")
    _spent(slot, 1.0)
    # The capped turn still holds the slot while its end drains the queue.
    monkeypatch.setattr(slot, "task", asyncio.current_task())
    slot.queue_append("no longer true", kind=kinds[kind], meta={"resourceSubscription": "gone"})
    assert await chat_runner._start_next_queued_turn(client.state, slot) is False
    assert slot._queue == [] and slot._credit_stopped is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("cap", "starts"), CAPS)
async def test_a_wake_on_an_idle_slot_starts_a_turn_only_under_the_cap(cap, starts) -> None:
    from test_autonudge_dashboard_fire import _fake_spawn, _loop, _orchestrator
    from test_autonudge_dashboard_fire import _slot as _wake_slot

    from kiro_crew.slack import gateway as gw

    orch = _orchestrator()
    slot = _wake_slot()
    slot.task, slot._credit_stopped, slot._others_turn_started = None, False, False
    _spent(slot, cap)
    orch.dashboard_state.get_slot = MagicMock(return_value=slot)
    spawn = _fake_spawn()
    with (
        patch.object(gw, "spawn_guarded_turn", spawn),
        patch("kiro_crew.dashboard.chat._run_chat", new=AsyncMock()),
    ):
        assert await orch._fire_dashboard_nudge(_loop()) is starts
    assert spawn.calls == ([slot] if starts else [])
    assert slot._credit_stopped is False


# ── what a refused wake leaves in the transcript ─────────────────────────────

NOT_RUN = {
    "monitor": "A monitor wake did not run",
    "resource": "A resource update did not wake the agent",
    "health": "A sub-agent health notice did not run",
}


def _not_run_rows(messages: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    text = f"{NOT_RUN[kind]} because the request reached its credit cap."
    return [m for m in messages if m.get("role") == "notice" and m.get("content") == text]


def _offers(client, monkeypatch, slot: Any, kind: str) -> Any:  # noqa: F811
    """One tick of *kind*'s source on the idle *slot*; answers whether a turn started."""
    from test_autonudge_dashboard_fire import (
        _orchestrator,
        _run_chat_through_monitor_boundary,
        _structured_loop,
    )

    from kiro_crew.dashboard import chat_runner, session_deliver
    from kiro_crew.dashboard.chat_utils_injected_rows import SUBAGENT_HEALTH_PROMPT_KIND
    from kiro_crew.monitoring.models import MonitorDispatchResult
    from kiro_crew.slack import gateway as gw

    monkeypatch.setattr(chat_runner, "_run_chat", AsyncMock())
    _subscribed(monkeypatch)
    fact = _fact_holds(monkeypatch, slot)
    client.state.subagents = fact["subagents"]
    orch = _orchestrator()
    orch.dashboard_state = client.state

    async def monitor(source: str) -> bool:
        turns: list[asyncio.Task] = []
        loop = _structured_loop()
        loop.slot_key, loop.id = slot.key, source

        def spawn(_state, _slot, coro):
            turns.append(asyncio.create_task(coro))
            return turns[-1]

        with (
            patch.object(gw, "spawn_guarded_turn", spawn),
            patch("kiro_crew.dashboard.chat._run_chat", new=_run_chat_through_monitor_boundary),
        ):
            fire = asyncio.create_task(orch._fire_dashboard_nudge(loop, "[Monitor wake]"))
            result = await await_until(fire)
            for turn in turns:
                await await_until(turn)
        # Busy keeps the monitor armed; unavailable would stop it for good.
        started = MonitorDispatchResult.DISPATCHED if turns else MonitorDispatchResult.BUSY
        assert result is started
        return bool(turns)

    async def resource(source: str) -> bool:
        origin = session_deliver.resource("srv", source)
        outcome = await session_deliver.deliver(client.state, slot, "[Webhook wake]", origin)
        return outcome == session_deliver.DELIVERED_TURN

    async def health(source: str) -> bool:
        from kiro_crew.dashboard.chat_utils_injected_rows import SUBAGENT_HEALTH_META

        meta = {SUBAGENT_HEALTH_META: {"id": source}}
        slot.queue_append("stalled", kind=SUBAGENT_HEALTH_PROMPT_KIND, meta=meta)
        return await chat_runner._start_next_queued_turn(client.state, slot)

    return {"monitor": monitor, "resource": resource, "health": health}[kind]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(NOT_RUN))
async def test_a_wake_the_cap_refuses_leaves_one_row_and_runs_after_the_owners_message(
    client, monkeypatch, kind  # noqa: F811
) -> None:
    slot = client.state.get_or_create_slot(f"resp-not-run-{kind}")
    slot.append("user", "the capped request", "msg msg-u")
    _spent(slot, 1.0)
    offer = _offers(client, monkeypatch, slot, kind)
    for _tick in range(3):
        assert await offer("one") is False
    assert len(_not_run_rows(slot.messages, kind)) == 1
    assert await offer("two") is False
    assert len(_not_run_rows(slot.messages, kind)) == 2  # another source has its own row
    assert slot._credit_stopped is False
    # The rows are on disk, not only in the open tab.
    await async_wait_until(lambda: not client.state._background_tasks)
    path = client.state.conversation_log._path(slot_history_key(slot))
    stored = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(_not_run_rows(stored, kind)) == 2

    slot.append("user", "typed by the owner", "msg msg-u")
    turn_credit_cap.note_turn_start(slot, None)
    assert await offer("one") is True
    assert len(_not_run_rows(slot.messages, kind)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(NOT_RUN))
async def test_a_later_capped_request_gets_a_row_of_its_own(
    client, monkeypatch, kind  # noqa: F811
) -> None:
    slot = client.state.get_or_create_slot(f"resp-not-run-again-{kind}")
    offer = _offers(client, monkeypatch, slot, kind)
    for request in ("first", "second"):
        slot.append("user", request, "msg msg-u")
        _spent(slot, 1.0)
        assert await offer("one") is False
    assert len(_not_run_rows(slot.messages, kind)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(NOT_RUN))
async def test_a_wake_under_the_cap_leaves_no_row(client, monkeypatch, kind) -> None:  # noqa: F811
    slot = client.state.get_or_create_slot(f"resp-ran-{kind}")
    _spent(slot, 1.5)
    assert await _offers(client, monkeypatch, slot, kind)("one") is True
    assert _not_run_rows(slot.messages, kind) == []


# ── what someone else's message led to ───────────────────────────────────────


async def _deliver_cron(client, slot: Any) -> None:  # noqa: F811
    from kiro_crew.dashboard import session_deliver

    origin = session_deliver.cron("j")
    await session_deliver.deliver(client.state, slot, "the nightly job ran", origin)


async def _deliver_peer(client, slot: Any) -> None:  # noqa: F811
    from kiro_crew.dashboard import session_deliver

    origin = session_deliver.peer(steer=False, sender="dashboard:other")
    await session_deliver.deliver(client.state, slot, "from another session", origin)


@pytest.mark.asyncio
@pytest.mark.parametrize("send", [_deliver_cron, _deliver_peer], ids=["cron", "peer"])
async def test_what_others_send_runs_past_the_cap(client, engine, send) -> None:  # noqa: F811
    finishes = _completes(engine, ONE)

    async def first():
        (slot,) = [s for key, s in client.state._slots.items() if key.startswith("resp-")]
        await send(client, slot)
        async for event in finishes():
            yield event

    engine.plays = [first, _completes(engine, ONE)]
    _response, body = await _ask(client, _capped(1))
    assert engine.plays == []
    assert (body["status"], body["incomplete_details"]) == ("completed", None), json.dumps(body)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["subagent_completion", "workflow_followup"])
async def test_what_the_owners_message_led_to_still_runs(
    client, engine, kind  # noqa: F811
) -> None:
    """A follow-up queued while the owner's message runs may be that message's: it runs."""
    finishes, owners = _completes(engine, ONE), _completes(engine, ONE)
    held: list[Any] = []

    async def first():
        (slot,) = [s for key, s in client.state._slots.items() if key.startswith("resp-")]
        held.append(slot)
        slot.queue_append("also check this")
        async for event in finishes():
            yield event

    async def owners_message():
        held[0].queue_append(REPORT, kind=kind, meta={"textInjected": True})
        async for event in owners():
            yield event

    engine.plays = [first, owners_message, _completes(engine, ONE)]
    _response, body = await _ask(client, _capped(1))
    assert engine.plays == []
    assert (body["status"], body["incomplete_details"]) == ("completed", None), json.dumps(body)


@pytest.mark.asyncio
async def test_after_someone_elses_turn_only_marked_retries_stay_capped(
    client,  # noqa: F811
) -> None:
    slot = client.state.get_or_create_slot("resp-after-owner")
    _spent(slot, 1.0)
    assert turn_credit_cap.allows_follow_up(slot) is False
    turn_credit_cap.note_turn_start(slot, ({"content": "typed by the owner"},))
    assert turn_credit_cap.allows_follow_up(slot) is True
    # The capped turn's own retry is marked, and stays capped.
    slot.queue_append("retry", kind="synthetic_recovery", meta={"recoveryTurnId": "t"})
    slot.queue_append("report", kind="subagent_completion")
    turn_credit_cap.drop_follow_ups(client.state, slot)
    assert [item["content"] for item in slot._queue] == ["report"]
    assert slot._credit_stopped is False


@pytest.mark.asyncio
async def test_another_sessions_send_to_the_idle_slot_lifts_the_cap(
    client, monkeypatch  # noqa: F811
) -> None:
    from kiro_crew.dashboard import chat_runner, session_deliver

    run_chat = AsyncMock()
    monkeypatch.setattr(chat_runner, "_run_chat", run_chat)
    slot = client.state.get_or_create_slot("resp-peer")
    _spent(slot, 1.0)
    origin = session_deliver.peer(steer=False, sender="dashboard:other")
    outcome = await session_deliver.deliver(client.state, slot, "from another session", origin)
    assert outcome == session_deliver.DELIVERED_TURN
    await await_until(slot.task)
    assert run_chat.await_count == 1
    assert turn_credit_cap.allows_follow_up(slot) is True and slot._credit_stopped is False


@pytest.mark.asyncio
async def test_a_retry_of_the_second_schema_attempt_stays_capped_after_someone_elses_turn(
    client,  # noqa: F811
) -> None:
    """That attempt is the capped turn's own and, like its first, came from no entry."""
    slot = client.state.get_or_create_slot("resp-second-attempt")
    _spent(slot, 1.0)
    turn_credit_cap.note_turn_start(slot, ({"content": "typed by the owner"},))
    queue_id = slot.queue_append("again", kind="synthetic_recovery", meta={"recoveryTurnId": "t"})
    turn_credit_cap.note_retry(slot, queue_id, ())
    turn_credit_cap.drop_follow_ups(client.state, slot)
    assert slot._queue == []


def test_only_someone_elses_entry_lifts_the_cap() -> None:
    slot = _slot(1.0, ONE, None)
    slot._others_turn_started = False
    turn_credit_cap.note_turn_start(slot, ({"kind": "subagent_completion"},))
    turn_credit_cap.note_turn_start(slot, ({"meta": {"recoveryTurnId": "t"}},))
    assert slot._others_turn_started is False
    turn_credit_cap.note_turn_start(slot, None)
    assert slot._others_turn_started is True
    # Without a cap nothing is remembered.
    uncapped = _slot(None, ONE, None)
    uncapped._others_turn_started = False
    turn_credit_cap.note_turn_start(uncapped, None)
    assert uncapped._others_turn_started is False
