"""The answer to a steered message starts in its own paragraph.

The steer's segment cut runs when the steer is sent. The model goes on with the
old answer after it, then takes the steer in, so the end of the old answer and
the answer to the steer share one segment.

Driven through the real ``_run_chat`` (``turn_harness.run_turn``).
"""

from __future__ import annotations

import pytest
from test_nothing_to_do_directive import _core_call, _result
from turn_harness import Do, SlotSpec, TurnScript, run_turn

from kiro_crew import session_directive
from kiro_crew.acp.types import (
    EVENT_COMPLETE,
    EVENT_STEER_CONSUMED,
    EVENT_TEXT_CHUNK,
    STOP_REASON_END_TURN,
    AcpEvent,
)

_STEER = "Then summarise it in one line."
_OLD = "The lamp glowed, "
_OLD_END = "and the sea held its light."
_NEW = "Mira lights a lamp each night."
_SLOT = SlotSpec(rows=[("user", "earlier"), ("assistant", "earlier answer")])


def _text(text: str, *, control_notice: bool = False) -> AcpEvent:
    return AcpEvent(kind=EVENT_TEXT_CHUNK, text=text, control_notice=control_notice)


def _echo(text: str = _STEER) -> AcpEvent:
    return AcpEvent(
        kind=EVENT_STEER_CONSUMED, text=f"<user_message>\n{text}\n</user_message>" if text else ""
    )


_SEND = Do(lambda ctx: ctx.slot._pending_steers.append(_STEER))
_CUT = Do(lambda ctx: ctx.slot._steer_segment_cut())


async def _run(*steps) -> tuple[list[str], str]:
    """The turn's saved reply rows and its live text, joined."""
    end = AcpEvent(kind=EVENT_COMPLETE, stop_reason=STOP_REASON_END_TURN)
    record = await run_turn(TurnScript(events=[*steps, end]), slot=_SLOT)
    assert record.stop_reason == STOP_REASON_END_TURN
    saved = [str(row.get("content")) for row in record.rows("assistant")]
    live = "".join(str(frame.payload["content"]) for frame in record.frames("chat_chunk"))
    return [text for text in saved if text != "earlier answer"], live


@pytest.mark.asyncio
async def test_answer_to_a_steer_starts_its_own_paragraph():
    saved, live = await _run(
        _text(_OLD), _SEND, _CUT, _text(_OLD_END), _echo(), _text(_NEW), _text(" The end.")
    )
    assert saved[-1] == f"{_OLD_END}\n\n{_NEW} The end."
    assert live.endswith(saved[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("before", "after"),
    [
        (_OLD_END + "\n\n", _NEW),
        (_OLD_END, "\n\n" + _NEW),
        (_OLD_END + "\n", _NEW),
        (_OLD_END + "\n", "\n" + _NEW),
    ],
)
async def test_a_break_the_model_wrote_is_not_doubled(before, after):
    saved, _live = await _run(_text(_OLD), _SEND, _CUT, _text(before), _echo(), _text(after))
    assert saved[-1] == f"{_OLD_END}\n\n{_NEW}"


@pytest.mark.asyncio
async def test_a_break_split_over_chunks_after_the_steer_is_not_doubled():
    saved, _live = await _run(
        _text(_OLD_END), _SEND, _echo(), _text("\n"), _text("\n"), _text(_NEW)
    )
    assert saved[-1] == f"{_OLD_END}\n\n{_NEW}"


@pytest.mark.asyncio
async def test_old_text_in_the_placeholder_hold_leaves_the_break_for_the_answer():
    # "(No" can open the alternation placeholder, so it is held past the echo.
    saved, live = await _run(_text(_OLD), _SEND, _CUT, _text("(No"), _echo(), _text(_NEW))
    assert saved[-1] == f"(No\n\n{_NEW}"
    assert live.endswith(saved[-1])


@pytest.mark.asyncio
async def test_a_placeholder_split_by_the_steer_is_still_dropped():
    rest = " assistant response was recorded.)"
    saved, live = await _run(
        _text(_OLD), _SEND, _CUT, _text("(No"), _echo(), _text(rest), _text(_NEW)
    )
    assert saved == [_OLD, _NEW]
    assert live == _OLD + _NEW


@pytest.mark.asyncio
async def test_held_text_between_two_steers_and_the_answer_each_get_a_break():
    saved, _live = await _run(
        *(_text(_OLD), _SEND, _CUT, _text("(No"), _echo()),
        *(_text(" assistant"), _SEND, _echo(), _text(_NEW)),
    )
    assert saved[-1] == f"(No\n\n assistant\n\n{_NEW}"


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [_OLD_END, "(No"])
@pytest.mark.parametrize(
    "answer", [["    print(1)"], ["    ", "print(1)"], ["\n", "    ", "print(1)"]]
)
async def test_an_indent_in_its_own_chunk_stays_with_the_answer(held, answer):
    saved, live = await _run(
        _text(_OLD), _SEND, _CUT, _text(held), _echo(), *(_text(part) for part in answer)
    )
    assert saved[-1] == f"{held}\n\n    print(1)"
    assert live.endswith(saved[-1])


@pytest.mark.asyncio
async def test_old_text_held_after_a_quiet_end_leaves_the_break_for_the_answer():
    quiet_end = session_directive.encode("nothing_to_do", {}, "Quiet end requested.")
    saved, live = await _run(
        _core_call("nothing_to_do", "tc-quiet"),
        _result(quiet_end, "tc-quiet"),
        _SEND,
        _text(_OLD_END),
        _echo(),
        _text(_NEW),
    )
    assert saved[-1] == f"{_OLD_END}\n\n{_NEW}"
    assert live.endswith(saved[-1])


@pytest.mark.asyncio
async def test_no_break_when_the_cut_already_separates_the_answers():
    # The echo can arrive before the steer's row is written and its cut runs.
    saved, _live = await _run(_text(_OLD + _OLD_END), _SEND, _echo(), _CUT, _text(_NEW))
    assert saved == [_OLD + _OLD_END, _NEW]


@pytest.mark.asyncio
async def test_no_break_for_an_echo_that_settles_no_steer():
    saved, _live = await _run(_text(_OLD), _SEND, _echo(""), _text(_OLD_END))
    assert saved[0] == _OLD + _OLD_END


@pytest.mark.asyncio
async def test_a_control_notice_leaves_the_break_for_the_answer():
    saved, _live = await _run(
        _text(_OLD_END), _SEND, _echo(), _text(" Compacting...", control_notice=True), _text(_NEW)
    )
    assert saved[-1] == f"{_OLD_END} Compacting...\n\n{_NEW}"
