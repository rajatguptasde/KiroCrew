"""``dashboard/crew_tool_data.py``: a tool call's fields as the owner is shown them."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

import pytest

from kiro_crew.acp.tool_call_facts import ToolCallFacts
from kiro_crew.dashboard import chat_persistence, chat_utils, crew_tool_data
from kiro_crew.dashboard.crew_tool_data import DROPPED, FIELDS, redacted_input, shown_facts
from kiro_crew.security import redact
from kiro_crew.testing.synthetic_credentials import github_classic

TOKEN = github_classic(seed=77)
NULLS = {name: None for name in FIELDS}


def _input(value: dict[str, Any]) -> dict[str, Any]:
    shown, _ = shown_facts(ToolCallFacts(raw_input=value), redact)
    assert shown["input_truncated"] is False
    return shown["input"]


def test_a_plain_input_is_given_as_the_engine_sent_it() -> None:
    value = {"path": "a.py", "n": 3, "x": 1.5, "on": True, "none": None, "l": [1, {"k": "v"}, []]}
    assert _input(value) == value


@pytest.mark.parametrize(
    "value",
    [
        pytest.param({"command": f"curl -H 'Authorization: token {TOKEN}'"}, id="value"),
        pytest.param({TOKEN: "x"}, id="key"),
        pytest.param({"a": {"b": [{"c": f"x {TOKEN} y"}]}}, id="nested"),
        pytest.param({"a": [{TOKEN: 1}, TOKEN]}, id="nested-key-and-item"),
    ],
)
def test_a_credential_leaves_no_input(value: dict[str, Any]) -> None:
    shown = _input(value)
    text = json.dumps(shown)
    assert TOKEN not in text and "REDACTED" in text
    # The rest stays, and a second pass finds nothing left to redact.
    assert redact(text) == text


def test_a_password_is_known_by_the_name_beside_it() -> None:
    secret = "hunter2-Correct-Horse-9"
    text = json.dumps({"password": secret}, indent=2)
    assert secret not in redact(text)
    assert secret not in json.dumps(_input({"user": "me", "password": secret}))
    assert _input({"user": "me", "password": secret})["user"] == "me"


def test_what_the_redactor_cannot_settle_is_dropped_and_marked() -> None:
    def odd(text: str) -> str:
        # Fires only on the two values side by side: no single value holds it.
        return text.replace("left", "gone") if "left" in text and "right" in text else text

    shown = redacted_input({"keep": "me", "both": {"a": "left", "b": "right"}}, odd)
    assert shown == {"keep": "me", "both": {"a": DROPPED, "b": "right"}}


KEY_BEGIN, KEY_END = (f"-----{word} RSA {'PRIVATE'} KEY-----" for word in ("BEGIN", "END"))
KEY_BODY = [base64.b64encode(hashlib.sha384(b"%d" % n).digest()).decode() for n in range(12)]
KEY_LINES = [KEY_BEGIN, *KEY_BODY, KEY_END]


@pytest.mark.parametrize(
    "value",
    [
        pytest.param({"lines": KEY_LINES}, id="a-list-of-lines"),
        pytest.param({"edits": [{"insert": line} for line in KEY_LINES]}, id="one-edit-a-line"),
        pytest.param(
            {"header": KEY_BEGIN, "body": "\n".join(KEY_BODY), "footer": KEY_END}, id="three-fields"
        ),
        pytest.param({line: n for n, line in enumerate(KEY_LINES)}, id="keys"),
        pytest.param({"a": {"b": KEY_LINES[:7]}, "c": [KEY_LINES[7:]]}, id="two-branches"),
    ],
)
def test_a_private_key_split_over_values_is_shown_no_more_than_the_text_shows(value: Any) -> None:
    value = {"path": "/k", **value, "after": "ok"}
    assert not any(line in redact(json.dumps(value, indent=2)) for line in KEY_BODY)
    shown = _input(value)
    assert not any(line in json.dumps(shown) for line in KEY_BODY)
    assert (shown["path"], shown["after"]) == ("/k", "ok")
    # The saved row's own reader gives no more either.
    assert not any(
        line in json.dumps(crew_tool_data.saved_fields({"input": value}, redact))
        for line in KEY_BODY
    )


def test_a_private_key_split_over_edits_is_not_shown() -> None:
    body = "\n".join(KEY_BODY)
    facts = ToolCallFacts(
        diffs=(("z", "1", "2"), ("a", None, KEY_BEGIN), ("a", "x", body), ("a", None, KEY_END))
    )
    shown, _ = shown_facts(facts, redact)
    assert not any(line in json.dumps(shown) for line in KEY_BODY)
    assert shown["diffs"][0] == {"path": "z", "old_text": "1", "new_text": "2"}
    assert len(shown["diffs"]) == 4


def test_an_input_of_too_many_values_is_null_and_says_so() -> None:
    fits = {"l": list(range(crew_tool_data.MAX_VALUES - 2))}
    assert _input(fits) == fits
    shown, _ = shown_facts(ToolCallFacts(raw_input={"l": [*fits["l"], 1]}), redact)
    assert shown == {"input": None, "input_truncated": True}


def test_two_keys_redacted_to_one_keep_both_values() -> None:
    shown = _input({TOKEN: 1, github_classic(seed=78): 2, "z": 3})
    assert sorted(shown.values()) == [1, 2, 3]


def test_a_value_json_cannot_hold_is_dropped() -> None:
    assert _input({"n": float("nan"), "m": 1}) == {"n": DROPPED, "m": 1}


def test_a_deep_input_is_cut_at_its_depth() -> None:
    value: Any = "deep"
    for _ in range(500):
        value = {"k": value}
    assert DROPPED in json.dumps(_input(value))


def test_an_input_past_the_string_forms_bound_is_null_and_says_so(monkeypatch) -> None:
    monkeypatch.setattr(chat_utils, "_MAX_TOOL_FIELD", 100)
    fits = {"c": "x" * (100 - len(json.dumps({"c": ""})))}
    assert _input(fits) == fits
    shown, size = shown_facts(ToolCallFacts(raw_input={"c": fits["c"] + "x"}), redact)
    assert (shown, size) == ({"input": None, "input_truncated": True}, 0)


def test_edits_share_the_bound_and_one_past_it_keeps_its_path(monkeypatch) -> None:
    monkeypatch.setattr(chat_persistence, "_ENTRY_MAX_CACHEABLE_BYTES", 200)
    facts = ToolCallFacts(diffs=(("a", None, "new"), ("b", "o" * 150, "n" * 150), ("c", "1", "2")))
    shown, _ = shown_facts(facts, redact)
    assert shown["diffs"] == [
        {"path": "a", "old_text": None, "new_text": "new"},
        {"path": "b", "old_text": None, "new_text": None},
        {"path": "c", "old_text": "1", "new_text": "2"},
    ]


def test_locations_past_the_bound_are_left_out(monkeypatch) -> None:
    monkeypatch.setattr(chat_persistence, "_ENTRY_MAX_CACHEABLE_BYTES", 100)
    shown, _ = shown_facts(ToolCallFacts(locations=(("p" * 40, 1),) * 5), redact)
    assert shown["locations"] == [{"path": "p" * 40, "line": 1}]


def test_edits_locations_and_words_are_redacted() -> None:
    facts = ToolCallFacts(
        kind=TOKEN,
        diffs=((f"/x/{TOKEN}", TOKEN, TOKEN),),
        locations=((f"/y/{TOKEN}", 4), ("p" * 5000, 1)),
    )
    shown, _ = shown_facts(facts, redact)
    assert TOKEN not in json.dumps(shown)
    assert [place["line"] for place in shown["locations"]] == [4]
    assert crew_tool_data.stop_word(TOKEN) != TOKEN
    assert crew_tool_data.stop_word("") is None and crew_tool_data.stop_word("x" * 65) is None


def test_a_field_the_frame_left_out_is_not_in_the_answer() -> None:
    assert shown_facts(ToolCallFacts(), redact) == ({}, 0)
    assert crew_tool_data.fields({"kind": "read"}) == {**NULLS, "kind": "read"}


def test_a_status_with_no_acp_name_takes_the_earlier_one_away() -> None:
    shown, _ = shown_facts(ToolCallFacts(status=""), redact)
    assert crew_tool_data.merged({"status": "in_progress"}, shown)["status"] is None


def test_an_empty_input_repeated_later_keeps_the_real_one() -> None:
    held = {"input": {"a": 1}, "input_truncated": False}
    assert crew_tool_data.merged(held, {"input": {}, "input_truncated": False}) == held


@pytest.mark.parametrize(
    "row",
    [None, "text", [], {"status": "exploded"}, {"input": "x"}, {"diffs": {}}, {"output_bytes": -1}]
    + [{"output_bytes": True}, {"input_truncated": "yes"}, {"locations": [{"line": 1}, 4]}],
)
def test_a_row_of_another_shape_gives_nulls(row: Any) -> None:
    shown = crew_tool_data.saved_fields(row, redact)
    assert {k: v for k, v in shown.items() if v not in (None, [])} == {}


def test_a_row_edited_on_disk_is_redacted_again() -> None:
    row = {
        "kind": TOKEN,
        "input": {TOKEN: TOKEN},
        "diffs": [{"path": TOKEN, "old_text": TOKEN, "new_text": TOKEN, "more": TOKEN}],
        "locations": [{"path": TOKEN, "line": 2, "more": TOKEN}],
        "more": TOKEN,
    }
    shown = crew_tool_data.saved_fields(row, redact)
    assert TOKEN not in json.dumps(shown)
    assert set(shown) == set(FIELDS)


def test_the_saved_value_is_taken_out_of_a_rows_meta() -> None:
    meta = {"tool_call_id": "c", crew_tool_data.META_KEY: {"kind": "read"}}
    assert crew_tool_data.without_tool_data(meta) == {"tool_call_id": "c"}
    assert crew_tool_data.META_KEY in meta
    row, plain = {"role": "tool", "meta": meta}, {"role": "user", "content": "hi"}
    assert crew_tool_data.rows_without_tool_data([row, plain, "odd"]) == [
        {"role": "tool", "meta": {"tool_call_id": "c"}},
        plain,
        "odd",
    ]
    assert row["meta"] is meta


def test_a_transcript_line_is_given_without_the_saved_value() -> None:
    line = json.dumps({"meta": {crew_tool_data.META_KEY: {"kind": "read"}, "a": 1}}) + "\n"
    assert json.loads(crew_tool_data.line_without_tool_data(line)) == {"meta": {"a": 1}}
    assert crew_tool_data.line_without_tool_data('{"a": 1}\n') == '{"a": 1}\n'
    assert crew_tool_data.line_without_tool_data(line[:-9]) == ""
