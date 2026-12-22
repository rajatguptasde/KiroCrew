"""The credit cap one ``POST /v1/responses`` turn asked for (``crew.max_credits``).

A soft cap. The engine reports what a prompt cost only when that prompt ends, so a
running prompt is never cut: the cap decides whether the turn may send its *next* one
(a retry, a continuation, a second ``json_schema`` attempt). What a sub-agent spends is
billed to its own session and is not counted.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Final

from kiro_crew.acp.credit_math import credits_reached
from kiro_crew.dashboard import gateway_notice as gn
from kiro_crew.dashboard.chat_utils_injected_rows import (
    RESOURCE_WAKE_KIND,
    SUBAGENT_COMPLETION_KIND,
    SUBAGENT_HEALTH_META,
    SUBAGENT_HEALTH_PROMPT_KIND,
    WORKFLOW_FOLLOWUP_KIND,
    _remove_queued_by_id,
)
from kiro_crew.llm_helpers import good_amount

logger = logging.getLogger(__name__)

#: ``incomplete_details.reason`` of a turn its cap kept from sending its next prompt.
BUDGET_EXCEEDED: Final = "budget_exceeded"

#: Queue kinds that carry what the capped turn led to: a sub-agent's report and health
#: notice, a workflow's result, a resource wake.
_FOLLOW_UP_KINDS: Final = (
    SUBAGENT_COMPLETION_KIND,
    WORKFLOW_FOLLOWUP_KIND,
    SUBAGENT_HEALTH_PROMPT_KIND,
    RESOURCE_WAKE_KIND,
)


def allows_next_prompt(slot: Any) -> bool:
    """Whether *slot* may send another prompt under its cap; always, when it has none.

    A refusal while the turn holds the slot marks it (``_credit_stopped``), and its
    answer is then cut short. Called only where another prompt is about to be sent, so a
    turn that is over its cap and has nothing more to send is never marked. A refusal
    after the turn let the slot go, such as of a sub-agent's report that waited for its
    end, leaves the finished answer as it is.
    """
    cap = getattr(slot, "_max_credits", None)
    if not isinstance(cap, float):
        return True
    billed = slot._billed_usage
    if billed is None or not good_amount(billed.credits):
        return True
    if not credits_reached(billed.credits, cap):
        return True
    if slot.task is not None and not slot.task.done():
        slot._credit_stopped = True
    return False


def allows_follow_up(slot: Any) -> bool:
    """Whether a follow-up the gateway starts by itself may send its prompt on *slot*.

    Asked by each start of a sub-agent's, workflow's or wake's turn that does not pass
    the queue drain, before it writes a row; the drain decides the same through
    :func:`drop_follow_ups`. Ask it on an idle slot, or where the turn would send another
    prompt anyway: :func:`allows_next_prompt` marks a turn that still holds the slot.

    shortcut: once someone else's message has started a turn on the slot
    (:func:`note_turn_start`), a follow-up tagged by kind alone may be what that turn
    led to, so it runs as without a cap; only the capped turn's own retries, which are
    marked, stay capped. Tell the two apart by recording which turn queued a follow-up,
    should a capped request's session take others' messages often.
    """
    return getattr(slot, "_others_turn_started", False) is True or allows_next_prompt(slot)


def note_turn_start(slot: Any, entries: tuple[dict[str, Any], ...] | None) -> None:
    """Remember on *slot* that the turn starting now runs someone else's message.

    *entries* are the queue entries the turn was drained from; ``None`` for a message
    sent straight to the idle slot. In memory only, like the cap.
    """
    if not isinstance(getattr(slot, "_max_credits", None), float):
        return
    if entries is None or any(not _is_own_follow_up(slot, entry) for entry in entries):
        slot._others_turn_started = True


#: On a queued retry: the message it repeats was someone else's, not the capped turn's.
_OTHERS_RETRY_KEY: Final = "_credit_cap_others_retry"


def note_retry(slot: Any, queue_id: str, entries: tuple[dict[str, Any], ...]) -> None:
    """Mark the retry *queue_id* when the turn it repeats ran someone else's message.

    *entries* are the queue entries that turn was drained from; the capped turn itself
    came from none, its second ``json_schema`` attempt too. A retry of a marked retry is
    marked too.
    """
    if not isinstance(getattr(slot, "_max_credits", None), float):
        return
    if not entries or any(_is_own_follow_up(slot, entry) for entry in entries):
        return
    for item in slot._queue:
        if item.get("id") == queue_id:
            item[_OTHERS_RETRY_KEY] = True


def _is_own_follow_up(slot: Any, item: dict[str, Any]) -> bool:
    """Whether a queue entry carries the turn's own work on: a retry, or what it led to.

    A follow-up tagged by kind alone counts only until someone else's message has
    started a turn on *slot* (:func:`allows_follow_up`).
    """
    from kiro_crew.dashboard.chat_runner import _RECOVERY_TURN_META_KEY

    if item.get(_OTHERS_RETRY_KEY):
        return False
    meta = item.get("meta")
    # By its meta: a person's message put back for a retry has no kind.
    if isinstance(meta, dict) and _RECOVERY_TURN_META_KEY in meta:
        return True
    return (
        item.get("kind") in _FOLLOW_UP_KINDS
        and getattr(slot, "_others_turn_started", False) is not True
    )


def drop_follow_ups(state: Any, slot: Any) -> None:
    """Take the turn's own follow-ups off the queue of a *slot* that spent its cap.

    What someone else sent to the session (a message typed in the dashboard, a steer put
    back, another session's send) is not this turn's to drop: it stays and runs as it
    does without a cap, and alone it does not make a finished answer cut short.

    A dropped sub-agent report is kept in the transcript, as the row the drain writes. A
    workflow's result and a report a retry replays have their row already. A resource
    wake's "queued" card is taken off with it, and a dropped wake or health notice leaves
    a row that says why it did not run.
    """
    own = [item for item in slot._queue if _is_own_follow_up(slot, item)]
    if not own or allows_next_prompt(slot):
        return
    noted = False
    for item in own:
        slot.queue_remove_by_id(item["id"])
        _remove_queued_by_id(slot.messages, item["id"])
        kind, meta = item.get("kind"), item.get("meta") or {}
        is_report = kind == SUBAGENT_COMPLETION_KIND
        if kind == RESOURCE_WAKE_KIND:
            noted |= _note_not_run(slot, kind, meta.get("resourceSubscription"))
        elif kind == SUBAGENT_HEALTH_PROMPT_KIND:
            noted |= _note_not_run(slot, kind, (meta.get(SUBAGENT_HEALTH_META) or {}).get("id"))
        state.broadcast_ws(
            "queue_pop",
            {"slot": slot.key, "queue_id": item["id"], "drain_writes_row": is_report},
        )
        if is_report:
            _write_report_row(slot, item)
    reports = [str(item.get("content") or "") for item in own]
    if noted or slot.owes_subagent_delivery(reports):
        _save_soon(state, slot, reports)


def note_monitor_wake(state: Any, slot: Any, loop_id: str) -> None:
    """Record on *slot* that the cap kept the wake of monitor or nudge *loop_id* from running."""
    if _note_not_run(slot, _MONITOR_WAKE, loop_id):
        _save_soon(state, slot, [])


_MONITOR_WAKE: Final = "monitor"
_NOT_RUN_NOTICES: Final = {
    _MONITOR_WAKE: (
        gn.GATEWAY_NOTICE_CREDIT_CAP_MONITOR_WAKE,
        gn.GATEWAY_CREDIT_CAP_MONITOR_WAKE_TEXT,
    ),
    RESOURCE_WAKE_KIND: (
        gn.GATEWAY_NOTICE_CREDIT_CAP_RESOURCE_WAKE,
        gn.GATEWAY_CREDIT_CAP_RESOURCE_WAKE_TEXT,
    ),
    SUBAGENT_HEALTH_PROMPT_KIND: (
        gn.GATEWAY_NOTICE_CREDIT_CAP_SUBAGENT_HEALTH,
        gn.GATEWAY_CREDIT_CAP_SUBAGENT_HEALTH_TEXT,
    ),
}


def _note_not_run(slot: Any, kind: str, source: Any) -> bool:
    """Append the row for a wake of *source* the cap refused; ``False`` when it has one.

    One row for each source and request: a refused wake is offered again at its next tick,
    and the cap refuses it each time until someone else's message lifts it. Rows before
    the last user message are of an earlier request, so they do not count.
    """
    token, text = _NOT_RUN_NOTICES[kind]
    row = {**gn.gateway_notice_meta(token), "creditCapSource": str(source or "")}
    for message in reversed(slot.messages):
        if message.get("role") == "user":
            break
        if (message.get("meta") or {}).items() >= row.items():
            return False
    slot.append("notice", text, "msg msg-info", meta=row)
    return True


def _save_soon(state: Any, slot: Any, reports: list[str]) -> None:
    task = asyncio.create_task(_settle_once_saved(state, slot, reports))
    state._background_tasks.add(task)
    task.add_done_callback(state._background_tasks.discard)


def _write_report_row(slot: Any, item: dict[str, Any]) -> None:
    """Append the queued report *item* to the transcript; it starts no turn."""
    from kiro_crew.dashboard.session_control import QUEUED_CONTAINMENT_META_KEY
    from kiro_crew.security import redact_credentials, redact_exfiltration_urls

    text, _ = redact_exfiltration_urls(str(item.get("content") or ""))
    text, _ = redact_credentials(text)
    meta = {k: v for k, v in (item.get("meta") or {}).items() if k != QUEUED_CONTAINMENT_META_KEY}
    slot.append("subagent", text, "msg msg-u", meta=meta or None)


async def _settle_once_saved(state: Any, slot: Any, reports: list[str]) -> None:
    """Settle what *reports* owe once the transcript that holds them is on disk.

    A settled run is not announced again and its files are pruned, so a report that was
    not saved stays owed and the next gateway start announces it. No ``expected_slot_name``:
    a response's session leaves the slot list as soon as its request returns.
    """
    from kiro_crew.dashboard import chat_runner

    try:
        saved = await chat_runner.save_slot_off_loop(state, slot, best_effort=False)
    except Exception:
        logger.warning("Reports past the credit cap not saved: %s", slot.key, exc_info=True)
        return
    if saved:
        chat_runner.settle_drained_subagent_notices(state, slot, reports)
    else:
        logger.warning("Reports past the credit cap not saved: %s", slot.key)
