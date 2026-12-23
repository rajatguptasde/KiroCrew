"""A tool call's own fields, redacted, for the machine owner's Crew API.

The chat's rows and frames show a call as one text: its input as JSON, or an edit as a
unified diff. This module turns the fields the engine sent
(``kiro_crew.acp.tool_call_facts``) into the plain JSON that ``crew`` of an
``mcp_call`` item shows: ``kind``, ``status``, ``input``, ``diffs``, ``locations`` and
what is known of the output's size. The live stream (``crew_api_chat_stream``) and the
chat's saved row (``meta`` under :data:`META_KEY`) hold the same value.

Every value goes through the redactor its reader's texts go through, ``security.redact``
where the frames are made, in two ways. The whole value goes through it as one JSON text,
the form the string ``arguments`` is redacted in, and each string of it on its own, keys
and paths too. A string is shown only when it is also left standing in the whole text, so
a secret split over several values, such as a private key sent line by line, is shown no
more than the text form shows it. :data:`DROPPED` stands in place of a value that is not.
Nothing the redactor could not settle is sent.

Limits. An input whose JSON is over ``chat_utils._MAX_TOOL_FIELD`` bytes, the bound the
string form has, or that holds more than :data:`MAX_VALUES` values, is ``None`` with
``input_truncated`` true. The edits of one call share :func:`max_edit_bytes`: an edit past
it keeps its path, and its ``new_text`` and ``old_text`` are ``None``. The locations have
the same bound, and those past it are left out. At most :data:`MAX_ENTRIES` edits and
locations are kept.
"""

from __future__ import annotations

import json
import math
import re
import weakref
from collections.abc import Callable, Iterable
from typing import Any, Final

from kiro_crew.agent_sdk.drivers.acp_vocab import ACP_TOOL_STATUSES, ToolCallFacts
from kiro_crew.security.redaction import REDACTION_UNAVAILABLE_TAG

Redact = Callable[[str], str]

#: The key of a tool row's ``meta`` that holds the value. Only the owner's items route
#: reads it: every path that sends a row's ``meta`` to a client or an app takes it out
#: first (:func:`without_tool_data`, :func:`rows_without_tool_data`,
#: :func:`line_without_tool_data`).
META_KEY: Final = "crew_tool"
#: What stands in place of a value the redactor could not settle.
DROPPED: Final = REDACTION_UNAVAILABLE_TAG
#: The deepest input kept part by part: what is nested deeper is dropped. It bounds the
#: passes :func:`_settle` makes over one input.
MAX_DEPTH: Final = 32
#: The most keys and values one input holds: each one is a scan of its own.
MAX_VALUES: Final = 10_000
#: The most values that may be missing from the redacted whole before the input is given
#: up: each one is a search through all of it.
MAX_MISSING: Final = 256
#: The most edits, and the most locations, one call keeps: the parts one turn's record
#: keeps (``crew_api_chat_stream.MAX_PARTS``).
MAX_ENTRIES: Final = 1024
#: The longest path kept, as the parsers bound one
#: (``tool_call_provenance.TOOL_CALL_CACHE_MAX_PATH_CHARS``).
MAX_PATH_CHARS: Final = 4096
#: The longest kind or stop reason shown, as a row's own ``kind`` is bounded.
MAX_WORD_CHARS: Final = 64

#: The fields of the value, in the order an item gives them.
FIELDS: Final = (
    "kind",
    "status",
    "input",
    "input_truncated",
    "diffs",
    "locations",
    "output_truncated",
    "output_bytes",
)


def max_bytes() -> int:
    """The bound of one call's input, and of its edits together."""
    from kiro_crew.dashboard.chat_utils import _MAX_TOOL_FIELD

    return _MAX_TOOL_FIELD


def max_edit_bytes() -> int:
    """The bound of one call's edits together, and of its locations: the longest row the
    save keeps built between two writes of a chat."""
    from kiro_crew.dashboard.chat_persistence import _ENTRY_MAX_CACHEABLE_BYTES

    return _ENTRY_MAX_CACHEABLE_BYTES


#: A mark the redactor leaves where it took something out.
_MARK = re.compile(r"\[(?:REDACTED|redacted)[^\]]*\]")


class _Unsettled(ValueError):
    """The value cannot be shown."""


def _text_of(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(value, ensure_ascii=False, indent=indent)


def _plain(value: Any, left: list[int], depth: int = 0) -> Any:
    """*value* as plain JSON, no deeper than :data:`MAX_DEPTH`. *left* holds how many more
    keys and values it may have."""
    left[0] -= 1
    if left[0] < 0:
        raise _Unsettled
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else DROPPED  # JSON has no such number.
    if depth >= MAX_DEPTH:
        return DROPPED
    if isinstance(value, (list, tuple)):
        return [_plain(item, left, depth + 1) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item, left, depth + 1) for key, item in value.items()}
    return DROPPED


class _Whole:
    """The whole value redacted as one text, read from its start to its end.

    The redactor keeps the order of what it leaves, so what is left of each value is
    found after what is left of the one before it. A value it took out may be found
    further on, where the same text stands in clear: a later value is then dropped too."""

    def __init__(self, text: str, redact: Redact) -> None:
        self.text = redact(text)
        self.unchanged = self.text == text
        self._at = 0
        self._missing = 0

    def holds(self, written: str) -> bool:
        """Whether every part of *written*, JSON text, outside a mark comes next."""
        at = self._at
        for part in _MARK.split(written) if _MARK.search(written) else [written]:
            found = self.text.find(part, at)
            if found < 0:
                self._missing += 1
                if self._missing > MAX_MISSING:
                    raise _Unsettled
                return False
            at = found + len(part)
        self._at = at
        return True


def _beside_key(key: str, value: Any, redact: Redact) -> Any:
    """*value*, a scalar, as the redactor leaves it beside its *key*: a password is known
    by its name."""
    try:
        parsed = json.loads(redact(_text_of({key: value})))
    except ValueError:
        return DROPPED
    left = parsed.get(key) if isinstance(parsed, dict) and len(parsed) == 1 else None
    return left if isinstance(left, str) else DROPPED


def _scalar(value: Any, whole: _Whole, redact: Redact, key: str | None = None) -> Any:
    if value is None or isinstance(value, bool) or value == DROPPED:
        return value
    if isinstance(value, str):
        shown: Any = redact(value)
    else:
        shown = value if redact(str(value)) == str(value) else DROPPED
    if shown == DROPPED or whole.holds(_text_of(shown)):
        return shown
    if key is not None:
        shown = _beside_key(key, shown, redact)
        if isinstance(shown, str) and _MARK.search(shown) and whole.holds(_text_of(shown)[1:-1]):
            return shown
    return DROPPED


def _walk(value: Any, whole: _Whole, redact: Redact) -> Any:
    if isinstance(value, list):
        return [_walk(item, whole, redact) for item in value]
    if not isinstance(value, dict):
        return _scalar(value, whole, redact)
    out: dict[str, Any] = {}
    for raw_key, item in value.items():
        shown = redact(raw_key)
        if not whole.holds(f"{_text_of(shown)}:"):
            shown = DROPPED
        key, again = shown, 2
        while key in out:  # Two names redacted to one: both values stay.
            key = f"{shown} ({again})"
            again += 1
        if isinstance(item, (dict, list)):
            out[key] = _walk(item, whole, redact)
        else:
            out[key] = _scalar(item, whole, redact, shown)
    return out


def _settle(value: Any, redact: Redact) -> Any:
    """*value* with the smallest part the redactor would still change dropped."""
    text = _text_of(value, indent=2)
    if value == DROPPED or redact(text) == text:
        return value
    if isinstance(value, dict):
        value = {key: _settle(item, redact) for key, item in value.items()}
    elif isinstance(value, list):
        value = [_settle(item, redact) for item in value]
    else:
        return DROPPED
    text = _text_of(value, indent=2)
    return value if redact(text) == text else DROPPED


def _redacted(value: Any, redact: Redact) -> Any:
    """The JSON *value* redacted. Raises ``ValueError`` when none of it can be shown."""
    plain = _plain(value, [MAX_VALUES])
    whole = _Whole(_text_of(plain, indent=2), redact)
    shown = _walk(plain, whole, redact)
    # The same text as the one just scanned needs no second scan.
    return shown if whole.unchanged and shown == plain else _settle(shown, redact)


def redacted_input(value: dict[str, Any], redact: Redact) -> dict[str, Any] | None:
    """The input object *value* redacted, or ``None`` when no part of it can be shown."""
    try:
        shown = _redacted(value, redact)
    except (RecursionError, ValueError, TypeError, UnicodeError):
        return None
    return shown if isinstance(shown, dict) else None


def _bytes(value: Any) -> int:
    return len(_text_of(value).encode("utf-8", "surrogatepass"))


def _path(value: str | None, redact: Redact) -> str | None:
    if value is None or len(value) > MAX_PATH_CHARS:
        return None
    return redact(value)


def _edits(
    edits: Iterable[tuple[str | None, str | None, str | None]], redact: Redact
) -> list[dict[str, Any]]:
    """The *edits* (path, old text, new text) redacted together and bounded."""
    asked, used = [], 0
    for path, old, new in edits:
        if path is not None and len(path) > MAX_PATH_CHARS:
            path = None
        edit = {"path": path, "old_text": old, "new_text": new}
        # Weighed before the scan, so a text no reader gets costs no scan.
        cost = len(old or "") + len(new or "")
        if used + cost > max_edit_bytes():
            edit["old_text"] = edit["new_text"] = None
            cost = 0
        used += cost
        asked.append(edit)
    try:
        shown = _redacted(asked, redact)
    except (RecursionError, ValueError, TypeError, UnicodeError):
        shown = None
    out, used = [], 0
    for n, edit in enumerate(asked):
        seen = shown[n] if isinstance(shown, list) and isinstance(shown[n], dict) else {}
        row = {k: None if v is None else seen.get(k, DROPPED) for k, v in edit.items()}
        cost = _bytes(row["old_text"]) + _bytes(row["new_text"])
        if used + cost > max_edit_bytes():
            row["old_text"] = row["new_text"] = None
        else:
            used += cost
        out.append(row)
    return out


def _places(
    places: Iterable[tuple[str | None, int | None]], redact: Redact
) -> list[dict[str, Any]]:
    out, used = [], 0
    for path, line in places:
        shown = _path(path, redact)
        if shown is None:
            continue
        place = {"path": shown, "line": line}
        used += _bytes(place)
        if used > max_edit_bytes():
            break
        out.append(place)
    return out


def _word(value: str, redact: Redact) -> str | None:
    shown = redact(value)
    return shown if len(shown) <= MAX_WORD_CHARS else None


def stop_word(value: object) -> str | None:
    """The engine's own stop reason *value* as the owner is shown it."""
    from kiro_crew.security import redact

    return _word(value, redact) if isinstance(value, str) and value else None


def shown_facts(facts: ToolCallFacts, redact: Redact) -> tuple[dict[str, Any], int]:
    """The fields *facts* gave, redacted and bounded, and the bytes the input, edits and
    locations among them take. A field the frame left out is not in the answer. Blocks:
    it scans every text."""
    out: dict[str, Any] = {}
    size = 0
    if facts.kind is not None:
        out["kind"] = _word(facts.kind, redact)
    if facts.status is not None:
        out["status"] = facts.status or None
    if facts.raw_input is not None:
        shown = None
        try:
            # Weighed before the scan, so an input no reader gets costs no scan.
            if _bytes(facts.raw_input) <= max_bytes():
                shown = redacted_input(facts.raw_input, redact)
        except (RecursionError, ValueError, TypeError):
            shown = None
        cost = _bytes(shown) if shown is not None else 0
        if cost > max_bytes():
            shown, cost = None, 0
        out["input"], out["input_truncated"] = shown, shown is None
        size += cost
    if facts.diffs is not None:
        out["diffs"] = _edits(facts.diffs[:MAX_ENTRIES], redact)
        size += _bytes(out["diffs"])
    if facts.locations is not None:
        out["locations"] = _places(facts.locations[:MAX_ENTRIES], redact)
        size += _bytes(out["locations"])
    if facts.output_truncated is not None:
        out["output_truncated"], out["output_bytes"] = facts.output_truncated, facts.output_bytes
    return out, size


def merged(held: dict[str, Any] | None, patch: dict[str, Any]) -> dict[str, Any]:
    """*held* with the later frame's *patch*, as a new dict. An empty input a later frame
    repeats says nothing of the one it sent before."""
    out = {**(held or {}), **patch}
    if held and held.get("input") and patch.get("input") == {}:
        out["input"], out["input_truncated"] = held["input"], held.get("input_truncated")
    return out


def slim(held: dict[str, Any] | None, patch: dict[str, Any]) -> dict[str, Any]:
    """*patch* without its long parts, for a holder with no room left for them. What
    *held* has of them stays as it is."""
    out = {**patch}
    known = held or {}
    if out.get("input") is not None:
        del out["input"], out["input_truncated"]
        if not known.get("input"):
            out["input"], out["input_truncated"] = None, True
    for name in ("diffs", "locations"):
        if name in out:
            out[name] = known.get(name)
    return out


def fields(data: object) -> dict[str, Any]:
    """Every field of :data:`FIELDS`, ``None`` for one *data* does not hold."""
    held = data if isinstance(data, dict) else {}
    return {name: held.get(name) for name in FIELDS}


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _count(value: Any) -> int | None:
    good = isinstance(value, int) and not isinstance(value, bool) and value >= 0
    return value if good else None


def saved_fields(data: object, redact: Redact) -> dict[str, Any]:
    """:func:`fields` of a value read back from a saved row, for a reader whose texts go
    through *redact*. A row can be edited on disk, so only a value of the right shape is
    given, and every text is redacted again. Blocks."""
    held = data if isinstance(data, dict) else {}
    out = fields(None)
    kind, status = held.get("kind"), held.get("status")
    out["kind"] = _word(kind, redact) if isinstance(kind, str) else None
    out["status"] = status if isinstance(status, str) and status in ACP_TOOL_STATUSES else None
    cut = held.get("input_truncated")
    out["input_truncated"] = cut if isinstance(cut, bool) else None
    if isinstance(held.get("input"), dict):
        out["input"] = redacted_input(held["input"], redact)
        out["input_truncated"] = out["input"] is None
    diffs, places = held.get("diffs"), held.get("locations")
    if isinstance(diffs, list):
        edits = [entry for entry in diffs[:MAX_ENTRIES] if isinstance(entry, dict)]
        out["diffs"] = _edits(
            [
                (_str(e.get("path")), _str(e.get("old_text")), _str(e.get("new_text")))
                for e in edits
            ],
            redact,
        )
    if isinstance(places, list):
        kept = [entry for entry in places[:MAX_ENTRIES] if isinstance(entry, dict)]
        out["locations"] = _places(
            [(_str(e.get("path")), _count(e.get("line"))) for e in kept], redact
        )
    truncated = held.get("output_truncated")
    out["output_truncated"] = truncated if isinstance(truncated, bool) else None
    out["output_bytes"] = _count(held.get("output_bytes"))
    return out


def without_tool_data(meta: Any) -> Any:
    """A row's *meta* without :data:`META_KEY`; the same object when it holds none."""
    if not isinstance(meta, dict) or META_KEY not in meta:
        return meta
    return {key: value for key, value in meta.items() if key != META_KEY}


def rows_without_tool_data(rows: Iterable[Any]) -> list[Any]:
    """Saved or live *rows* for a reader that is not the owner's Crew API, each without
    :data:`META_KEY`. The rows given are not changed: a transcript read is shared."""
    return [
        (
            {**row, "meta": without_tool_data(row["meta"])}
            if isinstance(row, dict)
            and isinstance(row.get("meta"), dict)
            and META_KEY in row["meta"]
            else row
        )
        for row in rows
    ]


def line_without_tool_data(line: str) -> str:
    """One *line* of a transcript file, as :func:`rows_without_tool_data` gives its row.
    A line that names the key and cannot be read is left out."""
    if f'"{META_KEY}"' not in line:
        return line
    try:
        row = json.loads(line)
    except (ValueError, RecursionError):
        return ""
    return _text_of(rows_without_tool_data([row])[0]) + "\n"


#: The options the engine offered with each waiting tool approval, by the future that
#: waits on its answer. Kept off the permission row: a client's frame carries that row.
_OPTIONS: weakref.WeakKeyDictionary[Any, list[dict[str, str | None]]] = weakref.WeakKeyDictionary()


def hold_options(future: Any, options: object) -> None:
    """Keep the engine's *options* (``AcpEvent.engine_options``), redacted, with the
    approval that waits on *future*. Nothing is kept when it offered none."""
    from kiro_crew.security import redact

    if not isinstance(options, list) or not options:
        return
    _OPTIONS[future] = [
        {
            name: redact(value)[:MAX_PATH_CHARS] if isinstance(value, str) else None
            for name in ("id", "kind", "label")
            for value in (option.get(name),)
        }
        for option in options[:MAX_ENTRIES]
        if isinstance(option, dict)
    ]


def options_of(future: Any) -> list[dict[str, str | None]] | None:
    """The options held for the approval that waits on *future*, or ``None``."""
    found = _OPTIONS.get(future) if future is not None else None
    return [dict(option) for option in found] if found else None
