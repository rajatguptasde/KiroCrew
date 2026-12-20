"""Named character sets and the scanning helpers built on them.

Every helper reads text with ``str`` methods only (``find``, ``lstrip``, ``rstrip``,
``startswith``), which run in C, so a scan costs a bounded number of linear passes.
"""

from __future__ import annotations

import string
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from kiro_crew.default_ignorable import DEFAULT_IGNORABLE

from .model import SECRET, Hit

DIGITS = string.digits
UPPER = string.ascii_uppercase
LOWER = string.ascii_lowercase
ALNUM = UPPER + LOWER + DIGITS
#: The characters and the longest length of a known key's name.
KEY_CHARS = ALNUM + "_-."
KEY_MAX = 64

ALPHABETS: dict[str, str] = {
    "base62": DIGITS + UPPER + LOWER,
    "b64url": ALNUM + "-_",
    "b64std": ALNUM + "+/",
    "hex_lower": DIGITS + "abcdef",
    "hex_any": DIGITS + "abcdefABCDEF",
    "upper_digit": UPPER + DIGITS,
    "slack": ALNUM + "-",
    "digits": DIGITS,
    "upper_space": UPPER + " ",
    "hex_any_dash": DIGITS + "abcdefABCDEF-",
}

BOUNDARIES: dict[str, str] = {
    "word": ALNUM + "_",
    "word_dash": ALNUM + "_-",
    "word_dash_dot": ALNUM + "_.-",
    "aws_key_id_left": ALNUM + "+/_-",
    "aws_key_id_right": ALNUM + "+=_-",
    "b64std": ALNUM + "+/",
    "b64std_pad": ALNUM + "+/=",
    "b64url": ALNUM + "-_",
    "b64url_dot": ALNUM + "-_.",
    # Before a Telegram bot id: a digit (the id would be longer), and the ``:`` or ``/``
    # that ends an ARN's account or resource field.
    "telegram_left": DIGITS + ":/",
}

B64STD = ALPHABETS["b64std"]
B64STD_SET = frozenset(B64STD)
B64URL = ALPHABETS["b64url"]
B64URL_SET = frozenset(B64URL)
B64URL_DOT = B64URL + "."
B64URL_DOT_SET = frozenset(B64URL_DOT)
WORD_DASH_SET = frozenset(BOUNDARIES["word_dash"])

#: Non-ASCII letters that case-insensitive matching equates with an ASCII one (dotted
#: and dotless i, long s, Kelvin sign): a name spelled with one reads as the ASCII name,
#: so ``Author\u0131zation`` cannot hide a header. Each folds to ONE character.
_ASCII_FOLDS = {"\u0130": "i", "\u0131": "i", "\u017f": "s", "\u212a": "k"}
_ASCII_LOWER = str.maketrans({**dict(zip(UPPER, LOWER, strict=True)), **_ASCII_FOLDS})

# Lookups derived from a rows tuple, built once per (rows, builder) and reused on every
# call; keyed by identity and checked against the rows object itself.
_CACHE: dict[Callable[..., Any], dict[int, tuple[object, Any]]] = {}
_CACHE_MAX = 16


#: The last (rows, value) each builder returned: the common case is one table, so one
#: lookup and an identity test answer most calls.
_LAST: dict[Callable[..., Any], tuple[object, Any]] = {}


def cached(rows: object, build: Callable[[Any], Any]) -> Any:
    last = _LAST.get(build)
    if last is not None and last[0] is rows:
        return last[1]
    value = _cached(rows, build)
    _LAST[build] = (rows, value)
    return value


def _cached(rows: object, build: Callable[[Any], Any]) -> Any:
    per = _CACHE.get(build)
    if per is None:
        per = _CACHE[build] = {}
    got = per.get(id(rows))
    if got is not None and got[0] is rows:
        return got[1]
    if len(per) >= _CACHE_MAX:
        per.clear()
    value = build(rows)
    per[id(rows)] = (rows, value)
    return value


#: ``A``-``Z`` to ``a``-``z`` over UTF-8 bytes. A byte below 0x80 is only ever an ASCII
#: character there, so no byte of a wider character is changed.
_ASCII_LOWER_BYTES = bytes.maketrans(UPPER.encode(), LOWER.encode())


def ascii_lower(text: str) -> str:
    """Lower ASCII letters (and :data:`_ASCII_FOLDS`), so every index of the copy
    matches the original."""
    if text.isascii():
        # Same result for ASCII text, without a per-character table lookup.
        return text.lower()
    # ``text.translate(_ASCII_LOWER)`` looks each character up one at a time outside
    # ASCII. The same copy, in C: the letters lowered over the UTF-8 bytes, then
    # each fold (one character for one) replaced where it occurs.
    raw = text.encode("utf-8", "surrogatepass").translate(_ASCII_LOWER_BYTES)
    text = raw.decode("utf-8", "surrogatepass")
    for fold, ascii_char in _ASCII_FOLDS.items():
        if fold in text:
            text = text.replace(fold, ascii_char)
    return text


#: The full-width forms block (``！`` to ``～``) and the ideographic space, mapped to the
#: ASCII character NFKC gives each: one character for one, so indices are kept.
_WIDE_FOLD = {**{c: c - 0xFEE0 for c in range(0xFF01, 0xFF5F)}, 0x3000: 0x20}
#: The UTF-8 lead pairs of ``U+FF00``-``U+FF3F`` and ``U+FF40``-``U+FF7F``: every
#: full-width form :data:`_WIDE_FOLD` changes starts with one of them.
_WIDE_LEADS = (b"\xef\xbc", b"\xef\xbd")


def _may_fold_wide(text: str) -> bool:
    """Whether *text* may hold a character :data:`_WIDE_FOLD` changes (a C scan)."""
    if "\u3000" in text:
        return True
    raw = text.encode("utf-8", "surrogatepass")
    return any(lead in raw for lead in _WIDE_LEADS)


def fold_wide(text: str) -> str:
    """*text* with full-width ASCII forms (``ｐａｓｓｗｏｒｄ``, ``：``, ``＝``) read as
    ASCII, so every index of the copy matches the original."""
    if text.isascii() or not _may_fold_wide(text):
        return text
    return text.translate(_WIDE_FOLD)


def breaks_word(c: str) -> bool:
    """Whether the non-ASCII character *c* separates words the way a blank does.

    Chinese and Japanese text, and its punctuation, sit where English puts a blank;
    every anchor literal and credential is ASCII, so such a character cannot be inside
    one. A character a label match reads as an ASCII letter or digit stays inside the
    word: ``ſ`` (``s`` under :func:`ascii_lower` and a case-blind regex) and a full-width
    letter (:func:`fold_wide`). So does a default-ignorable character (``U+200B``): it
    renders as nothing, and the credential plan reads a token through it.
    """
    if c.isascii() or ord(c) in DEFAULT_IGNORABLE:
        return False
    wide = fold_wide(c)
    if wide.isascii():
        return not (wide.isalnum() or wide == "_")
    return not any(f.isascii() for f in (ascii_lower(c), c.casefold(), c.lower(), c.upper()))


def run_end(text: str, start: int, chars: str, cap: int | None = None) -> int:
    """End of the run of ``chars`` that starts at ``start``, read at most ``cap`` long."""
    n = len(text)
    limit = n if cap is None else min(n, start + cap)
    pos = start
    while pos < limit:
        stop = min(limit, pos + 4096)
        chunk = text[pos:stop]
        rest = chunk.lstrip(chars)
        if rest:
            return pos + len(chunk) - len(rest)
        pos = stop
    return limit


def run_start(text: str, end: int, chars: str, cap: int) -> int:
    """Start of the run of ``chars`` that ends at ``end``, read at most ``cap`` long."""
    lo = max(0, end - cap)
    chunk = text[lo:end]
    return end - (len(chunk) - len(chunk.rstrip(chars)))


_HEX = frozenset(ALPHABETS["hex_any"])
# The backslashes before an escape are counted up to this odd number, which the
# stream's look-behind holds, so a stream reads a longer run as whole text does.
BACKSLASHES_MAX = 63
# The escapes of a line break, after the backslash (hex digits in either case).
_BREAK_ESCAPES = ("n", "r", "u000a", "u000d")
# What a JSON record holds outside its strings: blanks, brackets, separators, numbers
# and the letters of ``true``, ``false`` and ``null``.
_JSON_BETWEEN = " \t{}[],:+-.0123456789eE" + "truefalsenull"
# The heads of a line (:func:`_line_head`) other than ``""`` and :data:`NOT_A_RECORD`.
_OUTSIDE, _BEFORE_VALUE, _IN_STRING, _IN_VALUE, _IN_ESCAPED_VALUE = "{", "[", '{"', '["', '["\\n'
#: The head of a line that is not a JSON record: a lead no JSON record starts with.
NOT_A_RECORD = "#"


def json_escape_at(text: str, s: int) -> int:
    """How many characters from ``text[s]`` on a JSON string escape takes after its
    backslash: 1 for ``\\n``, ``\\r``, ``\\t``, ``\\b`` and ``\\f``, 5 for ``\\u`` and four
    hex digits, 0 when no escape starts at ``text[s - 1]``.

    An escape starts after an odd run of backslashes (a run of ``BACKSLASHES_MAX`` or
    more counts as odd); ``\\\\n`` is an escaped backslash and the letter ``n``.
    """
    if not 0 < s < len(text) or not _odd_run(text, s - 1):
        return 0
    if text[s] in "nrtbf":
        return 1
    hex4 = text[s + 1 : s + 5]
    return 5 if text[s] == "u" and len(hex4) == 4 and all(c in _HEX for c in hex4) else 0


def _odd_run(text: str, b: int) -> bool:
    """Whether ``text[b]`` ends an odd run of backslashes, as :func:`json_escape_at`
    counts it."""
    j = b
    while j > b - BACKSLASHES_MAX and j >= 0 and text[j] == "\\":
        j -= 1
    return (b - j) % 2 == 1


def open_json_escape(text: str, breaks: bool = False) -> int:
    """Where *text* ends in what may still become a JSON string escape whose letters
    have not arrived, its backslash: an odd run of backslashes, alone or then ``u`` and
    fewer than four hex digits; with *breaks*, only what may still become an escaped
    line break (a prefix of ``u000a`` or ``u000d`` after the run), the run counted whole
    as :func:`json_break` counts the one before a quote. ``len(text)`` when it ends in
    none."""
    b = text.rfind("\\", max(0, len(text) - 5))
    if b == -1:
        return len(text)
    rest = text[b + 1 :]
    if breaks:
        return b if "u000".startswith(rest) and not _even_run_before(text, b + 1) else len(text)
    may = rest[:1] in ("", "u") and all(c in _HEX for c in rest[1:])
    return b if may and _odd_run(text, b) else len(text)


def json_break(text: str, end: int) -> int:
    """The backslash of the first escaped line break (``\\n``, ``\\r``, ``\\u000a``,
    ``\\u000d``), or the first quote no backslash escapes (the end of a JSON string),
    that starts before *end*; *end* when none does."""
    quote = text.find('"', 0, end)
    while quote != -1 and not _even_run_before(text, quote):
        quote = text.find('"', quote + 1, end)
    if quote != -1:
        end = quote
    j = text.find("\\", 0, end)
    while j != -1:
        k = (
            json_escape_at(text, j + 1)
            if text[j + 1 : j + 2] in ("n", "r", "u") and not _even_run_before(text, j + 1)
            else 0
        )
        if k and text[j + 1 : j + 1 + k].lower() in _BREAK_ESCAPES:
            return j
        j = text.find("\\", j + 1 + k, end)
    return end


def starts_json_break(text: str, i: int) -> bool:
    """Whether ``text[i]`` is the backslash of an escaped line break or a quote no
    backslash escapes, as :func:`json_break` finds them, the backslash run before it
    counted whole: where a stream's drop of a value held on a JSON line ends."""
    if text[i : i + 1] not in ('"', "\\") or not _even_run_before(text, i):
        return False
    if text[i] == '"':
        return True
    k = json_escape_at(text, i + 1)
    return k > 0 and text[i + 1 : i + 1 + k].lower() in _BREAK_ESCAPES


def in_json_string(text: str, at: int, line: str | None = None, base: int = 0) -> bool:
    """Whether ``text[at]`` is inside a JSON string that holds an escape before it, on a
    line that is itself a JSON record: the line starts, after blanks, with ``{`` or
    ``[``, holds before *at* outside its strings only what a JSON record holds there
    (:data:`_JSON_BETWEEN`, no backslash), and a quote that opens a JSON value (after
    ``:``, ``[`` or ``,``) comes before *at* with no quote that closes it, and a
    backslash between. Such a value's line ends at an escaped line break or at the
    quote that ends its string; any other line (a shell command, a JSON record in a
    shell argument, a log line such as ``[INFO] curl ...``), or a value with no escape
    before it, is a plain line.

    A stream passes *line*, the head :func:`json_line` carried to *base*, where the text
    it has not let go starts in *text*: a line with no start in *text* before *at* is
    read on from that head."""
    start = max(text.rfind("\n", 0, at), text.rfind("\r", 0, at)) + 1
    if line is not None and not start and base <= at:
        text, at = line + text[base:at], len(line) + at - base
    return _line_head(text, start, at).startswith(_IN_ESCAPED_VALUE)


def json_line(text: str, line: str = "") -> str:
    """The head (:func:`_line_head`) of the line once *text* has left a stream, *line*
    the head before it: a line break in *text* starts the line again, and a line that
    is not a JSON record stays one to its end."""
    start = max(text.rfind("\n"), text.rfind("\r")) + 1
    if start:
        return _line_head(text, start, len(text))
    if line == NOT_A_RECORD:
        return line
    return _line_head(line + text, 0, len(line) + len(text))


def _line_head(text: str, i: int, end: int) -> str:
    """The shortest text :func:`in_json_string` reads into the state it reads
    ``text[i:end]`` (a line's start, no line break inside) into: ``""`` while only
    blanks are read, :data:`NOT_A_RECORD` once it is not a JSON record, ``{`` outside
    strings and ``[`` there after ``:``, ``[`` or ``,`` (where a quote opens a JSON
    value), ``{"`` inside a member name or other string, ``["`` inside a JSON value's
    string and ``["\\n`` inside one that holds an escape. A walk that ends inside a run
    of backslashes ends in that run too, up to ``BACKSLASHES_MAX`` of it, so the next
    text goes on from it as one walk over both would.

    Linear: each kind of stop (a quote, a backslash) is searched again only once the
    walk has passed the last one found."""
    state = escaped = 0  # 0 outside quotes, 1 in a JSON value's string, 2 other
    last = ""  # the last character outside quotes that is not a blank
    quote = backslash = i - 1
    while i < end:
        if quote < i:
            quote = _find(text, '"', i, end)
        if not state:
            between = text[i:quote].rstrip(" \t")
            if not last:
                lead = between.lstrip(" \t")[:1]
                if not lead and quote == end:
                    return ""
                if lead not in ("{", "["):
                    return NOT_A_RECORD
            if between.lstrip(_JSON_BETWEEN):
                return NOT_A_RECORD
            last = between[-1:] or last
            if quote == end:
                break
            state, escaped, i = (1 if last in (":", "[", ",") else 2), 0, quote + 1
            continue
        if backslash < i:
            backslash = _find(text, "\\", i, end)
        if quote < backslash:
            state, last, i = 0, '"', quote + 1
            continue
        if backslash == end:
            break
        r = backslash + 1
        while r < end and text[r] == "\\":
            r += 1
        escaped |= state == 1
        if r == end:
            run = "\\" * min(r - backslash, BACKSLASHES_MAX)
            return (_IN_ESCAPED_VALUE if state == 1 else _IN_STRING) + run
        # An odd run (or a run as long as BACKSLASHES_MAX) escapes the next character.
        i = r + 1 if (r - backslash) % 2 or r - backslash >= BACKSLASHES_MAX else r
    if not state:
        return "" if not last else _BEFORE_VALUE if last in (":", "[", ",") else _OUTSIDE
    if state == 2:
        return _IN_STRING
    return _IN_ESCAPED_VALUE if escaped else _IN_VALUE


def _find(text: str, ch: str, start: int, end: int) -> int:
    """``text.find(ch, start, end)``, or *end* when *ch* is not there."""
    at = text.find(ch, start, end)
    return end if at == -1 else at


def window_hits(hits: list[Hit], window: str, base: int) -> list[Hit]:
    """The hits of a read of *window* that are the window's text's own, where that text
    starts at *base*: each hit that starts there or later, and, when the text starts
    at a JSON break (:func:`starts_json_break`), as a JSON line drop's end
    does, the part from *base* on of each Secret hit that starts before it and ends
    after it. Such a hit is a value the whole text reads on from the dropped line
    through the escaped line break (``password=`` as written past ``\\n``), so the
    text after the drop is masked as the whole text masks it. A cut never falls inside
    a hit it read, so no other window starts inside one."""
    own = [h for h in hits if h.start >= base]
    if not 0 < base < len(window) or not starts_json_break(window, base):
        return own
    return own + [
        replace(h, start=base) for h in hits if h.tier == SECRET and h.start < base < h.end
    ]


def _even_run_before(text: str, i: int) -> bool:
    """Whether the run of backslashes right before ``text[i]`` is even (none counts),
    counted whole: a quote after it ends a JSON string."""
    j = i - 1
    while j >= 0 and text[j] == "\\":
        j -= 1
    return (i - 1 - j) % 2 == 0


class StopScanner:
    """``first_of`` for increasing start positions, reusing the stop-free stretch read.

    Anchors inside a run already read start from where that read ended, so each
    character is searched a bounded number of times however many anchors share a run.
    """

    def __init__(self, text: str, stops: str) -> None:
        self._text = text
        self._stops = stops
        self._lo = -1
        self._hi = -1
        self._stopped = False

    def end(self, start: int, limit: int) -> int:
        n = len(self._text)
        limit = min(limit, n)
        if self._lo <= start <= self._hi:
            if self._stopped or self._hi >= limit:
                return min(self._hi, limit)
            begin = self._hi
        else:
            self._lo = start
            begin = start
        found = first_of(self._text, begin, self._stops, limit)
        self._hi = found
        self._stopped = found < limit or found >= n
        return found


def first_of(text: str, start: int, stops: str, limit: int) -> int:
    """Index of the first character of ``stops`` in ``text[start:limit]``, else ``limit``."""
    limit = min(limit, len(text))
    best = limit
    for ch in stops:
        i = text.find(ch, start, best)
        if i != -1:
            best = i
    return best
