"""Where a dashboard turn hands on what its engine said of each tool call.

:func:`note` runs before the turn handles an event: it redacts the frame's fields
(``dashboard/crew_tool_data.py``), merges them into the call's, and gives them to the
turn's live stream record, so the item the handler's own frame opens or ends carries
them. :func:`stamp` runs after the handler, when the call's row exists, and saves the
same value on it. No dashboard frame carries it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import replace
from typing import Any

from kiro_crew.agent_sdk.drivers.acp_vocab import EVENT_COMPLETE, EVENT_TOOL_RESULT
from kiro_crew.dashboard import crew_api_chat_stream, crew_tool_data
from kiro_crew.tool_row_prefix import tool_row_kind

logger = logging.getLogger(__name__)

#: The longest part of a result kiro-cli's session file is read back with
#: (``acp/client_tool_events._jsonl_tool_results``): a text this long can be cut.
_READ_BACK_PART_CHARS = 4000


def _read_back(output: str, held: dict[str, Any] | None) -> dict[str, Any]:
    """What is known of *output*, a result read back from the engine's session file: it
    replaces the row's output, and its size replaces the size of the one before it."""
    from kiro_crew.security import redact

    if held and held.get("output_truncated"):
        return {"output_truncated": True, "output_bytes": None}
    if len(output) >= _READ_BACK_PART_CHARS:
        return {"output_truncated": None, "output_bytes": None}
    size = len(redact(output).encode("utf-8", "replace"))
    return {"output_truncated": False, "output_bytes": size}


def _shown_once(facts: Any, sent: dict[str, str]) -> tuple[dict[str, Any], int]:
    """:func:`crew_tool_data.shown_facts` of *facts* less each long part that is the one
    *sent* says the call's last frame carried. Blocks."""
    from kiro_crew.security import redact

    for name in ("raw_input", "diffs", "locations"):
        value = getattr(facts, name)
        if not value:
            continue
        try:
            text = json.dumps(value)
        except (RecursionError, ValueError, TypeError):
            continue
        digest = hashlib.sha256(text.encode()).hexdigest()
        if sent.get(name) == digest:
            facts = replace(facts, **{name: None})
        sent[name] = digest
    return crew_tool_data.shown_facts(facts, redact)


async def _patch(turn: Any, call: str, event: Any) -> tuple[dict[str, Any], int]:
    from kiro_crew.security import redact

    facts = getattr(event, "tool_facts", None)
    if facts is None:
        output = getattr(event, "tool_output", "") or ""
        if event.kind == EVENT_TOOL_RESULT and output:
            return _read_back(output, turn._tool_data.get(call)), 0
        return {}, 0
    if facts.raw_input or facts.diffs or facts.locations:
        sent = turn._tool_data_sent.setdefault(call, {})
        return await asyncio.to_thread(_shown_once, facts, sent)
    return crew_tool_data.shown_facts(facts, redact)


def _names_no_call(turn: Any, call: str) -> bool:
    """Whether, in the turn's locals (``chat_turn/turn_locals``), the redacted id *call* does not name one call of this turn
    (``turn_entry``, ``_tcid_first_source``): a row found by it can be another call's."""
    from kiro_crew.dashboard.chat_runner import _tcid_identity_key

    key = _tcid_identity_key(call)
    return key not in turn._tcid_first_source or key in turn._tcid_collapsed


async def note(turn: Any, event: Any) -> None:
    """Take in what *event* says of its call, or of the turn's end. Never raises."""
    try:
        if event.kind == EVENT_COMPLETE:
            word = crew_tool_data.stop_word(getattr(event, "engine_stop_reason", ""))
            crew_api_chat_stream.note_stop_reason(turn.state, turn.slot.key, word)
            return
        call = event.tool_call_id
        if not call or not isinstance(call, str):
            return
        if _names_no_call(turn, call):
            turn._tool_data.pop(call, None)
            turn._tool_data_sent.pop(call, None)
            return
        patch, size = await _patch(turn, call, event)
        if not patch:
            return
        held = turn._tool_data.get(call)
        data = crew_tool_data.merged(held, patch)
        if held is None and len(turn._tool_data) >= crew_api_chat_stream.MAX_PARTS:
            return
        if data != held:
            turn._tool_data[call] = data
            turn._tool_data_unsaved.add(call)
            crew_api_chat_stream.note_tool_data(turn.state, turn.slot.key, call, patch, size)
    except Exception as exc:  # noqa: BLE001 - the turn never fails for it
        logger.warning("Tool call data not kept: %s", type(exc).__name__)


def stamp(turn: Any, event: Any) -> None:
    """Save the call's value on the row of this turn that its history item is made from:
    the first one that is not an approval's. Never raises."""
    try:
        call = event.tool_call_id
        if call not in turn._tool_data_unsaved:
            return
        if _names_no_call(turn, call):
            return
        row = None
        for message in reversed(turn.slot.messages):
            if str(message.get("ts") or "") in turn._rows_before_turn:
                break
            meta = message.get("meta")
            if (
                message.get("role") == "tool"
                and isinstance(meta, dict)
                and meta.get("tool_call_id") == call
                and tool_row_kind(str(message.get("content") or "")) not in ("approved", None)
            ):
                row = message
        if row is not None:
            row["meta"][crew_tool_data.META_KEY] = turn._tool_data[call]
            turn._tool_data_unsaved.discard(call)
            turn.slot._dirty = True
    except Exception as exc:  # noqa: BLE001 - the turn never fails for it
        logger.warning("Tool call data not saved: %s", type(exc).__name__)
