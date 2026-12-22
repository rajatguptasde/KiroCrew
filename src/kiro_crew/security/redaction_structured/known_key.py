"""Detector A: known keys in parsed inputs, with a value-shape gate.

The text is lowered once (ASCII only, so indices match the original); ``str.find``
locates each spelling of a known key and the key token's own boundaries are read by set
membership. The token names a row when its normalised name EQUALS one of the row's
keys (design open question M10: equality, not suffix): ASCII case folded and ``_``,
``-``, ``.`` and blanks dropped, so ``DB_PASSWORD``, ``dbPassword`` and
``--db-password`` are one name. A name no row lists is not read.

The input the key sits in decides how the value is read:

- XML element ``<SecretAccessKey>value</SecretAccessKey>``;
- JSON / dict / object member ``"key": value``, also with escaped quotes
  (``\\"key\\": \\"value\\"``), whose value ends before the escaped closing quote;
- CLI flag ``--aws-secret-access-key value`` or ``=value``;
- assignment at a line start (an optional unified-diff marker ``+``, ``-`` or space,
  blanks, optional ``export``/``set``/``setx``/``declare`` word, YAML ``- ``, Markdown
  ``*``), separator ``=`` or ``:``; ``KEY=value`` glued after a blank, ``;``, ``&``,
  ``|``, ``(``, ``,``, a quote, ``[`` or ``{``, or after ``:`` (a log line's
  ``LEVEL:logger:`` lead), an unquoted value only, which also ends at a ``:`` (after
  PowerShell's ``$env:`` drive a quoted one too, with or without blanks on either side
  of the ``=`` (a written ``\\t``, JSON's tab, a blank there): a plain literal of at most
  512 characters, with no quote, backtick or backslash before its closing quote and that
  quote not doubled, or one the end of the text cuts before any of them, and one flat
  ``"$( ... )"`` (:func:`_one_subexpression`), read as after ``export``; any other masked
  from its opening quote to the end of its line, or, in a JSON record, of the JSON string
  the drive sits in, at most 512 characters and never past the next ``$env:`` assignment
  of a quoted value, by ``[REDACTED: credential and text after it]``, and read as after
  ``export`` when that holds fewer than 6);
  ``KEY = value`` after a blank on a longer line; or, for a gate that reads a fixed
  shape (``aws_secret_40``, ``b64_run``), ``KEY: value`` or ``KEY=value`` anywhere on a
  line (a table cell ``| *SecretAccessKey:* ...``, a URL query, an HTML element's text
  ``<td>SecretAccessKey: ...``). Other assignments inside a quoted string on a longer
  line (``"x password: v"``) are not read.

The value gate then decides: ``aws_secret_40`` takes a run of exactly 40
AWS-secret-alphabet characters ending the value; ``b64_run`` takes a base64 run of at
least 100 characters (padding included); ``secret_literal`` takes a written value (the
text inside its quotes, or an unquoted word) of 6 to 512 characters that is not a
placeholder, does not read as code and does not read as words (:func:`_literal_gate`).
Only that run is replaced.
"""

from __future__ import annotations

import unicodedata
from bisect import bisect_right

from kiro_crew.default_ignorable import DEFAULT_IGNORABLE

from .charsets import (
    ALNUM,
    B64STD,
    DIGITS,
    KEY_CHARS,
    KEY_MAX,
    ascii_lower,
    breaks_word,
    cached,
    fold_wide,
    run_end,
    run_start,
)
from .checks import is_placeholder, reads_as_example_words
from .model import PLAN_TAGS, TAIL_B64RUN, TEXT_AFTER_TAG, Hit
from .table import TABLE, KnownKeyRow

LEAD_MAX = 64
MAX_BLANKS = 8
SECRET_LEN = 40
SESSION_MIN = 100
# A session-token run still running after this many characters is decided a Secret
# (fail closed); the stream then discards the rest of the run.
SESSION_FAIL_CLOSED = 4096
LITERAL_MIN = 6
# An elided value (``sk-...``) is documentation only when its head is empty or is a known
# vendor stub, with at most one trailing separator (``sk-``, ``ghp_``).
_ELIDED_STUB_SEPARATORS = "-_.:/=~"
_STUB_SEPARATOR_CHARS = tuple(_ELIDED_STUB_SEPARATORS)
_ELIDED_VENDOR_PREFIXES = frozenset(
    (p[:-1] if p.endswith(_STUB_SEPARATOR_CHARS) else p).lower()
    for row in TABLE.formats
    for p in row.prefixes
    if len(p) >= 3  # a one- or two-character prefix (``M``, ``AC``, a digit) names no vendor
)
LITERAL_MAX = 512
# What a plain literal on the ``$env:`` drive holds none of: a quote (also one of the curly
# quotes PowerShell reads as one), a backtick, a backslash or a line end (:func:`_plain_close`).
_DRIVE_STOPS = frozenset("'\"`\\\u2018\u2019\u201a\u201b\u201c\u201d\u201e\r\n")
# What a flat subexpression ``$( ... )`` on the drive holds none of: a quote, a backtick, a
# ``$``, a bracket or a line end (:func:`_one_subexpression`).
_FLAT_STOPS = (_DRIVE_STOPS - {"\\"}) | frozenset("$()[]{}")
# The quotes that end a string a drive value opens with a single quote, or else with a double
# one (as written, curly or full-width, which the CJK pass reads as one) (:func:`_ends_json_string`).
_SINGLE_CLOSERS = frozenset("'\u2018\u2019\u201a\u201b\uff07")
_DOUBLE_CLOSERS = frozenset('"\u201c\u201d\u201e\uff02')
# An unquoted literal ends at a blank, a separator another field starts after, or a quote.
_LITERAL_STOPS = frozenset(" \t\r\n;&,\"'")
# Later on a line, other than after ``;``, it also ends at a closing bracket
# (``{user=x, password=...}``, ``(api_key=...)``).
_INLINE_STOPS = _LITERAL_STOPS | frozenset(")]}")
# Glued after a ``:``, it also ends at a ``:``, so a ``sed``/``perl`` ``s:password=.*:...:``
# body is not read as one value.
_COLON_STOPS = _INLINE_STOPS | frozenset(":")
# Glued after a ``:``, a value starting with one of these is not read: a quoted one there is
# a binding or a pattern (``:api-key="apiKey"``, ``s:token="[^"]*":...:``), ``=>`` is a
# Ruby hash key (``{:password=>pw}``) and ``=|`` ends a search's alternative
# (``grep -E 'ERROR:db:password=|ERROR:db:token='``). After PowerShell's ``$env:`` drive a
# quoted value is read by :func:`_drive_value`, but not one the drive's string closes
# before (:func:`_quoted_on_the_env_drive`).
_AFTER_COLON_UNREAD = frozenset(">|\"'\\")
# An unquoted value holding one of these is an expression (a call, an index, a block).
_CODE_CHARS = frozenset("()[]{}")
# An unquoted value starting with one of these is a reference or an operator, not a literal.
_CODE_HEADS = frozenset("$%@&*")
_IDENT_CHARS = frozenset(ALNUM + "_")
_DIGIT_SET = frozenset(DIGITS)
# A value that opens an armour line is a key block, whose body the armour detector reads.
_ARMOUR_HEAD = "-----"
# How an AWS SigV4 credential scope ends, plain or URL-encoded, read with its ``_``
# dropped as a renderer may (``Credential=<key ID>/<date>/<region>/s3/aws4_request``):
# a key ID, an Identifier, and the scope it signs for.
_SCOPE_TAILS = ("/aws4request", "%2faws4request")
# A type annotation names a type, and a type's name is shorter than a generated value.
_TYPE_NAME_MAX = 20
_BLANKS = " \t"
_CONT = frozenset(ALNUM + "_-.=/+~%")
_LEAD_WORDS = frozenset({"", "export", "set", "setx", "declare", "-"})
_DIFF_MARKS = frozenset("+- ")
_INLINE_BEFORE = frozenset(" \t;&|(,:'\"[{")
# Where a key a fixed-shape gate reads may start on a longer line: a URL query, a path
# segment and an HTML element's text included.
_MIDLINE_BEFORE = frozenset(" \t*|(,;?&/>")
_QUOTES = "\"'"
# A character before a key that an input shape needs as it is (a JSON quote, an XML
# tag), even in its full-width form.
_PREV_READ = frozenset(_QUOTES + "<")
# How the text around an unquoted value reads (:func:`_reads_as_code`): code that names
# variables, a file of written values, or a line-start mapping (YAML, ini).
_CODE = "code"
_LITERAL = "literal"
_YAML = "yaml"
_INI = "ini"
# An assignment later on a line (``q password=...``): code or a free-text query.
_INLINE = "inline"
# The same, glued after a ``:`` (``WARNING:root:api_key=...``).
_AFTER_COLON = "after_colon"
# Where an unquoted value ends, by context (:func:`_literal_gate`).
_UNQUOTED_STOPS = {_INLINE: _INLINE_STOPS, _AFTER_COLON: _COLON_STOPS}


class _More(Exception):
    """The text ends before the unit is decided (non-final scans only)."""


def normalise(name: str) -> str:
    """Casefold ASCII only and drop ``_``, ``-``, ``.`` and blanks."""
    return "".join(ch for ch in ascii_lower(name) if ch not in "_-. ")


def _words(name: str) -> list[str]:
    if "_" in name:
        return [w.lower() for w in name.split("_") if w]
    words: list[str] = []
    for ch in name:
        if ch.isupper() or not words:
            words.append(ch.lower())
        else:
            words[-1] += ch
    return words


def spellings(rows: tuple[KnownKeyRow, ...]) -> tuple[str, ...]:
    """Lower-case search spellings: each key's words joined by ``_``, ``-``, ``.`` or none."""
    out: set[str] = set()
    for row in rows:
        for key in row.keys:
            words = _words(key)
            for sep in ("_", "-", ".", ""):
                out.add(sep.join(words))
    # Searching the longest first lets a shorter spelling inside it be deduplicated.
    return tuple(sorted(out, key=len, reverse=True))


_Prepared = tuple[tuple[str, ...], dict[str, KnownKeyRow]]
# Search strings and lookups depend only on the rows, so they are built once per rows
# tuple (the loaded table's, in practice), not on every call.
_PREPARED: dict[int, tuple[tuple[KnownKeyRow, ...], _Prepared]] = {}
_PREPARED_MAX = 8


def _prepared(rows: tuple[KnownKeyRow, ...]) -> _Prepared:
    got = _PREPARED.get(id(rows))
    if got is not None and got[0] is rows:
        return got[1]
    if len(_PREPARED) >= _PREPARED_MAX:
        _PREPARED.clear()
    every = spellings(rows)
    # A spelling holding another one is found by that one in the same key token.
    search = tuple(sp for sp in every if not any(o != sp and o in sp for o in every))
    known = {normalise(k): row for row in rows for k in row.keys}
    prepared: _Prepared = (search, known)
    _PREPARED[id(rows)] = (rows, prepared)
    return prepared


def gate_words(rows: tuple[KnownKeyRow, ...]) -> tuple[str, ...]:
    """Lower-case words one of which every search string holds.

    A spelling joins the key's words with one separator (or none), so each word appears
    whole in it; the longest word is the most selective test.
    """
    return tuple(sorted({max(_words(key), key=len) for row in rows for key in row.keys}))


def _wide_stop(ch: str) -> bool:
    """CJK punctuation or a CJK blank (``，`` ``。`` ``）`` ``\\u3000``) ends an unquoted
    value: category P or Z in the CJK symbols block or the full-width and half-width
    forms block. Other punctuation (``’``, ``—``, ``§``, the ellipsis) stays in it."""
    o = ord(ch)
    return (0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF) and unicodedata.category(ch)[0] in "PZ"


class _Reader:
    """*text* is the copy the readers parse for structure; *orig* is the text as
    written, which every value is read from. In the pass as written the two are one
    text and *cjk* is off; the CJK pass (:func:`detect_known_keys`) reads *text*
    through :func:`.charsets.fold_wide` (one index for one) with *cjk* on."""

    def __init__(self, text: str, final: bool, orig: str | None = None) -> None:
        self.text = text
        self.orig = text if orig is None else orig
        self.cjk = orig is not None
        self.n = len(text)
        self.final = final
        # Read once, when a drive value is masked (:func:`_json_line`): where each line
        # starts, and per line start where its JSON strings open and close.
        self.line_starts: list[int] | None = None
        self.json_lines: dict[int, tuple[list[int], int]] = {}
        # Where each drive value masked past a plain literal starts (:func:`_drive_value`).
        self.past_literal: set[int] = set()

    def at(self, j: int) -> str:
        if j < self.n:
            return self.text[j]
        if not self.final:
            raise _More
        return ""

    def raw(self, j: int) -> str:
        """:meth:`at` on the text as written."""
        if j < self.n:
            return self.orig[j]
        if not self.final:
            raise _More
        return ""

    def blanks(self, j: int, at_least: int = 0, escaped_tab: bool = False) -> int | None:
        """Where the blanks at *j* end; with *escaped_tab*, a written ``\\t`` is one too."""
        k, count = j, 0
        while True:
            if self.at(k) in _BLANKS and self.at(k) != "":
                k += 1
            elif escaped_tab and self.at(k) == "\\" and self.at(k + 1) == "t":
                k += 2
            else:
                break
            count += 1
            if count > MAX_BLANKS:
                return None
        return k if count >= at_least else None


def _reads_as_code(value: str, key: str, context: str) -> bool:
    """Whether an UNQUOTED value is a code expression rather than a written literal.

    A call, an index or a block (``getpass()``, ``os.environ["X"]``), a reference
    (``$X``, ``%X%``, ``@x``), a dotted name (``settings.DB_PASSWORD``), the key's own name
    (``password=password``), or, where code names a variable, a bare identifier
    (``password = user_password``, ``f(password=pw)``). A context that names no variable
    takes a bare word as written (*context* ``literal``): an UPPER-case environment key
    (``DB_PASSWORD=...``), a command-line flag (``--password``), a ``key=value`` line with
    no blank around the ``=`` (an env, ini or properties file), and a field of a
    ``;``-separated connection string. A line-start mapping takes a bare word holding a
    digit as written (*context* ``yaml``, ``password: ...``, and ``ini``,
    ``password = ...``), as does an assignment later on a line (*context* ``inline``,
    ``q password=...``, or ``after_colon``, ``WARNING:root:password=...``), and so does
    YAML a word longer than a type's name: a type annotation (``password: SecretStr``)
    names a type, which holds no digit.
    """
    if value[0] in _CODE_HEADS or any(ch in _CODE_CHARS for ch in value):
        return True
    parts = value.split(".")
    if len(parts) > 1 and all(p and set(p) <= _IDENT_CHARS and not p[0].isdigit() for p in parts):
        return True
    if normalise(value) == normalise(key):
        return True
    if context == _LITERAL or key.isupper() or key.startswith("-"):
        return False
    if context in (_YAML, _INI, _INLINE, _AFTER_COLON) and not _DIGIT_SET.isdisjoint(value):
        return False
    if context == _YAML and len(value) > _TYPE_NAME_MAX:
        return False
    return set(value) <= _IDENT_CHARS


def _closes(rd: _Reader, e: int, closer: str) -> bool:
    """Whether *closer* closes the value at *e*: a quote (``"``, ``\\"``) closes only as
    the quote that opened it was written, and a closing tag ``</key>`` on a ``<`` as
    written, the rest of it read as the key was (through the fold in the CJK pass)."""
    rest = rd.at if closer.startswith("</") else rd.raw
    return rd.raw(e) == closer[0] and all(rest(e + k) == ch for k, ch in enumerate(closer[1:], 1))


def _literal_gate(
    rd: _Reader, vs: int, closer: str, key: str, context: str = _CODE
) -> tuple[int, int, str] | None:
    """A written credential value after a credential label (gate ``secret_literal``)."""
    text, n = rd.orig, rd.n
    if closer:
        e = vs
        while True:
            ch = rd.raw(e)
            if ch in ("", "\n", "\r") or e - vs > LITERAL_MAX or _closes(rd, e, closer):
                break
            e += 1
        if not _closes(rd, e, closer):
            return None
        value = text[vs:e]
        if value.startswith(("$(", "`")):
            return None
    else:
        e = vs
        stops = _UNQUOTED_STOPS.get(context, _LITERAL_STOPS)
        while (
            e < n
            and text[e] not in stops
            and not (rd.cjk and _wide_stop(text[e]))
            and e - vs <= LITERAL_MAX
        ):
            e += 1
        if e == n and not rd.final:
            raise _More
        value = text[vs:e]
        if not value or _reads_as_code(value, key, context):
            return None
    if not LITERAL_MIN <= len(value) <= LITERAL_MAX or is_placeholder(value):
        return None
    # An elided example (``sk-...``) is read as documentation. A token cut by a log's own
    # ellipsis is still a credential and is masked.
    # Only an empty head or a known vendor stub is exempt. Any other elided value
    # (``password=hunter-...``) is a real value with its tail cut off and goes through the
    # ordinary gate below on the full value, dots included.
    if value.endswith(("...", "\u2026")):
        head = value.rstrip(".\u2026")
        if head.endswith(tuple(_ELIDED_STUB_SEPARATORS)):
            head = head[:-1]
        if not head or ascii_lower(head) in _ELIDED_VENDOR_PREFIXES:
            return None
    if any(text.startswith(tag, vs) for tag in PLAN_TAGS):
        return None  # already replaced, byte for byte: redaction is a fixed point
    if value.startswith(_ARMOUR_HEAD) or reads_as_example_words(value):
        return None
    if ascii_lower(value).replace("_", "").endswith(_SCOPE_TAILS):
        return None
    if not closer and e < n and text[e] in _QUOTES and (len(value) - len(value.rstrip("\\"))) % 2:
        # The last backslash escapes the quote that closes a JSON string around the
        # value (``\"password=...\"``): it stays, so the text still parses.
        e -= 1
    return vs, e, ""


def _gate(
    rd: _Reader, vs: int, gate: str, closer: str, key: str = "", context: str = _CODE
) -> tuple[int, int, str] | None:
    text, n = rd.orig, rd.n
    if gate == "secret_literal":
        return _literal_gate(rd, vs, closer, key, context)
    if gate == "aws_secret_40":
        e = run_end(text, vs, B64STD, SECRET_LEN + 1)
        if e == n and not rd.final:
            raise _More
        if e - vs != SECRET_LEN:
            return None
        if closer:
            if not _closes(rd, e, closer):
                return None
        else:
            nxt = rd.raw(e)
            # A full stop is outside the secret's alphabet, so it ends the value: a
            # sentence's end, or a file suffix (``...=<secret>.txt``).
            if nxt == ".":
                nxt = ""
            if nxt and nxt in _CONT:
                return None
        if is_placeholder(text[vs:e]):
            return None
        return vs, e, ""
    e = run_end(text, vs, B64STD)
    if e == n and not rd.final:
        if e - vs >= SESSION_FAIL_CLOSED:
            return vs, n, TAIL_B64RUN
        raise _More
    if e - vs < SESSION_MIN:
        return None
    p = e
    while p - e < 2 and rd.raw(p) == "=":
        p += 1
    if is_placeholder(text[vs:e]):
        return None
    return vs, p, ""


#: Gates that read a value up to its closing quote.
_QUOTED_GATES = frozenset({"aws_secret_40", "secret_literal"})


def _value_after_sep(
    rd: _Reader, j: int, gate: str, key: str = "", context: str = _CODE
) -> tuple[int, int, str] | None:
    """Read an optional quote, then gate the value."""
    ch = rd.at(j)
    # The value closes on its opening quote as written (``"`` on ``"``, ``＂`` on ``＂``).
    if ch and ch in _QUOTES:
        return _gate(rd, j + 1, gate, rd.raw(j) if gate in _QUOTED_GATES else "", key)
    if ch == "\\" and rd.at(j + 1) == '"':
        # An escaped quote closes the value too: the escape stays with it.
        closer = rd.raw(j) + rd.raw(j + 1)
        return _gate(rd, j + 2, gate, closer if gate in _QUOTED_GATES else "", key)
    return _gate(rd, j, gate, "", key, context)


def _lead_core(lead: str) -> str:
    return lead.strip(_BLANKS).rstrip("*").strip(_BLANKS)


def _line_lead_ok(text: str, ks: int) -> bool:
    lo = max(0, ks - LEAD_MAX)
    nl = text.rfind("\n", lo, ks)
    if nl == -1 and lo > 0:
        return False
    lead = text[nl + 1 : ks].replace("\r", "")
    if _lead_core(lead) in _LEAD_WORDS:
        return True
    # A unified-diff line marker (``+``, ``-`` or one space) before the usual lead.
    return lead[:1] in _DIFF_MARKS and _lead_core(lead[1:]) in _LEAD_WORDS


def _read(rd: _Reader, ks: int, ke: int, key: str, row: KnownKeyRow) -> tuple[int, int, str] | None:
    """:func:`_read_input`, except that in the CJK pass an unquoted value that starts
    with a Han, kana or Hangul character is taken by no key: that is a sentence
    (``token：请参考文档``). A value starting with another non-ASCII character (an
    accented letter, an emoji, a full-width symbol) is read as usual."""
    found = _read_input(rd, ks, ke, key, row)
    if found is None or not rd.cjk or row.gate != "secret_literal":
        return found
    vs = found[0]
    if vs >= rd.n or not _cjk_text(rd.orig[vs]) or rd.text[vs - 1] in _QUOTES:
        return found
    return None


# Han, kana and Hangul: the scripts a CJK sentence is written in.
_CJK_TEXT_RANGES = (
    (0x4E00, 0x9FFF),
    (0x3400, 0x4DBF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2FFFF),
    (0x3040, 0x30FF),
    (0x31F0, 0x31FF),
    (0xFF66, 0xFF9F),
    (0xAC00, 0xD7AF),
    (0x1100, 0x11FF),
    (0x3130, 0x318F),
)


def _cjk_text(ch: str) -> bool:
    """Whether *ch* is a Han, kana or Hangul character."""
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in _CJK_TEXT_RANGES)


def _closes_its_string(text: str, ks: int, ke: int, prev: str) -> bool:
    """Whether the quote a key is glued after is written again right after its ``=``
    (``"password=" + pw``, or ``\\"password=\\" + pw`` in JSON): that quote closes the
    string the key sits in, so no value is glued to the ``=``."""
    if prev not in _QUOTES:
        return False
    lead = text[ks - 2 : ks] if ks >= 2 and text[ks - 2] == "\\" else prev
    return text.startswith(lead, ke + 1)


def _ends_a_group_opener(text: str, ks: int) -> bool:
    """Whether the ``:`` before a key ends a regex group's opener (``(?:``, ``(?i:``, Perl's
    ``(?^:``): the key then starts the group's pattern (``(?:password=.*?|pwd=.*?)``), not a
    log line's message."""
    i = ks - 2
    while i >= 0 and (text[i] in "-^" or (text[i].isascii() and text[i].isalpha())):
        i -= 1
    return i >= 1 and text[i - 1 : i + 1] == "(?"


def _one_scoped_variable(rd: _Reader, vs: int, closer: str) -> bool:
    """Whether the value at *vs* is one whole scoped variable up to *closer* (``$env:OTHER``,
    ``$global:apiKey``), which a double-quoted string expands: nothing is written there."""
    if rd.at(vs) != "$":
        return False
    e = vs + 1
    while e - vs <= LITERAL_MAX and rd.at(e).isascii() and rd.at(e).isalpha():
        e += 1
    head = rd.at(e + 1) if e > vs + 1 and rd.at(e) == ":" else ""
    if head not in _IDENT_CHARS or head in _DIGIT_SET:
        return False
    e += 2
    while e - vs <= LITERAL_MAX and rd.at(e) in _IDENT_CHARS:
        e += 1
    return _closes(rd, e, closer)


def _quoted_on_the_env_drive(rd: _Reader, ks: int, vs: int) -> bool:
    """Whether the ``:`` before a key ends PowerShell's ``$env`` drive (``$Env``, ``$ENV``)
    and the value at *vs*, after the ``=``, opens with ``'``, ``"`` or ``\\"``
    (``$env:API_KEY='...'``, ``$env:API_KEY = '...'``), to be read by :func:`_drive_value`;
    not when the drive's string closes where the value opens or right after its opening
    quote (``"$env:PASSWORD=" + pw``, ``"$env:API_KEY='" + key``)."""
    ds = ks - 5
    if ds < 0 or ascii_lower(rd.text[ds : ks - 1]) != "$env":
        return False
    after = rd.at(vs)
    if after == "\\" and rd.at(vs + 1) == '"':
        opener = '\\"'
    elif after in ("'", '"'):
        opener = after
    else:
        return False
    ends = (vs - 1, vs - 1 + len(opener))
    return not ds or not any(_closes_its_string(rd.text, ds, e, rd.text[ds - 1]) for e in ends)


def _plain_close(rd: _Reader, cs: int, closer: str) -> bool:
    """Whether the drive value from *cs* is one plain literal of at most
    :data:`LITERAL_MAX` characters: no quote, backtick or backslash (:data:`_DRIVE_STOPS`)
    before its *closer* on its line, and that *closer* not doubled (``''``, ``""``), so the
    string closes there as PowerShell reads it; or one the end of the text cuts before any
    of them or inside a ``\\"`` *closer* (a streamed piece cut there), which is read as any
    quoted value too."""
    e = cs
    while e - cs < LITERAL_MAX and (ch := rd.at(e)) and ch not in _DRIVE_STOPS:
        e += 1
    if e - cs < LITERAL_MAX and (
        not rd.at(e) or (closer == '\\"' and rd.at(e) == "\\" and not rd.at(e + 1))
    ):
        return True
    return _closes(rd, e, closer) and not _closes(rd, e + len(closer), closer)


def _one_subexpression(rd: _Reader, cs: int, closer: str) -> bool:
    """Whether the double-quoted drive value from *cs* is one flat subexpression
    (``"$(Get-Secret -Name OpenAI -AsPlainText)"``), which names a command, not a value:
    ``$(``, at most :data:`LITERAL_MAX` characters with none of :data:`_FLAT_STOPS`, then
    ``)`` and *closer*, read as :func:`_plain_close` reads it; or one the end of the text
    cuts inside it."""
    if closer[-1] != '"' or rd.raw(cs) != "$" or rd.raw(cs + 1) != "(":
        return False
    e = cs + 2
    while e - cs < LITERAL_MAX and (ch := rd.at(e)) and ch not in _FLAT_STOPS:
        e += 1
    if e - cs >= LITERAL_MAX or (rd.at(e) and rd.raw(e) != ")"):
        return False
    return not rd.at(e) or (rd.raw(e + 1) in ("", closer[0]) and _plain_close(rd, e + 1, closer))


# Outside its strings, a JSON record's line holds only these: blanks, structure, numbers,
# ``true``, ``false`` and ``null``.
_JSON_OUTSIDE = frozenset(" \t{}[],:0123456789+-.eEtrufalsn")
# What a JSON number holds, and what it opens with.
_JSON_NUMBER = frozenset("+-.eE0123456789")
_JSON_NUMBER_HEADS = frozenset("-0123456789")


def _json_line(rd: _Reader, j: int) -> tuple[int, list[int], int]:
    """For the line that holds *j*, as written: where it starts, where its JSON strings
    open and close, and how far it reads as a JSON record (one forward scan of the line).
    A line that does not open with ``{``, ``[`` or ``"`` after its blanks (a record, or a
    member or item of an indented one) reads as none. Each line is scanned once per text."""
    text, n = rd.orig, rd.n
    if rd.line_starts is None:
        starts, nl, cr = [0], text.find("\n"), text.find("\r")
        while nl >= 0 or cr >= 0:
            if cr < 0 or 0 <= nl < cr:
                starts.append(nl + 1)
                nl = text.find("\n", nl + 1)
            else:
                starts.append(cr + 1)
                cr = text.find("\r", cr + 1)
        rd.line_starts = starts
    s = rd.line_starts[bisect_right(rd.line_starts, j) - 1]
    line = rd.json_lines.get(s)
    if line is None:
        i = s
        while i < n and text[i] in _BLANKS:
            i += 1
        quotes: list[int] = []
        if i < n and text[i] in '{["':
            inside = False
            while i < n and text[i] not in "\r\n":
                ch = text[i]
                if inside and ch == "\\" and i + 1 < n and text[i + 1] not in "\r\n":
                    i += 2
                    continue
                if ch == '"':
                    inside = not inside
                    quotes.append(i)
                elif not inside and ch not in _JSON_OUTSIDE:
                    break
                i += 1
        line = quotes, i
        rd.json_lines[s] = line
    return s, line[0], line[1]


def _json_value_follows(rd: _Reader, j: int) -> bool:
    """Whether a JSON value that is no string starts at *j*: a ``{`` or ``[``, or a whole
    number, ``true``, ``false`` or ``null`` that, after blanks, a ``,``, ``}``, ``]`` or
    the line end follows."""
    ch = rd.at(j)
    if ch in ("{", "["):
        return True
    k = j
    if ch in _JSON_NUMBER_HEADS:
        while (ch := rd.at(k)) and ch in _JSON_NUMBER and k - j < LEAD_MAX:
            k += 1
    else:
        for word in ("true", "false", "null"):
            if all(rd.at(j + n) == c for n, c in enumerate(word)):
                k = j + len(word)
                break
        else:
            return False
    after = rd.blanks(k)
    return after is not None and rd.at(after) in ("", ",", "}", "]", "\n", "\r")


def _drive_at(rd: _Reader, i: int) -> bool:
    """Whether another ``$env:`` assignment of a quoted value, whatever its name, starts at
    *i*, with or without blanks around its ``=``, that is read as one
    (:func:`_quoted_on_the_env_drive`; :func:`_unread_end`)."""
    if rd.at(i) != "$" or ascii_lower("".join(rd.at(i + n) for n in range(1, 5))) != "env:":
        return False
    k = i + 5
    while (ch := rd.at(k)) and ch in KEY_CHARS and k - i <= KEY_MAX + 5:
        k += 1
    j = rd.blanks(k, escaped_tab=True) if k > i + 5 else None
    if j is None or rd.at(j) != "=":
        return False
    j = rd.blanks(j + 1, escaped_tab=True)
    return j is not None and _quoted_on_the_env_drive(rd, i + 5, j)


def _ends_json_string(rd: _Reader, i: int, read_back: bool, opener: str) -> bool:
    """Whether the ``"`` at *i* closes a JSON string, read from what follows it, after
    blanks and any ``}`` or ``]`` that close the records around it: the line end, or a
    ``,`` and then the line end, a ``{``, ``[``, number, ``true``, ``false`` or ``null``,
    or a string and then a ``:``, ``,`` or ``]``, or, on a line *read_back* to its start as
    a JSON record, one no line end cuts that is still open :data:`LITERAL_MAX` characters
    on or that the end of the text cuts (a streamed piece), and that holds no quote that
    ends a string opened by the drive value's *opener* (:data:`_SINGLE_CLOSERS`,
    :data:`_DOUBLE_CLOSERS`), as written or escaped: the next member or item of a JSON record."""
    j = rd.blanks(i + 1)
    if j is None:
        return False
    ch, closes = rd.at(j), 0
    while ch in ("}", "]") and closes < LEAD_MAX:
        j = rd.blanks(j + 1)
        if j is None:
            return False
        ch, closes = rd.at(j), closes + 1
    if ch != ",":
        return ch in ("", "\n", "\r")
    j = rd.blanks(j + 1)
    if j is None:
        return False
    ch = rd.at(j)
    if ch != '"':
        return ch in ("", "\n", "\r") or _json_value_follows(rd, j)
    closers = _SINGLE_CLOSERS if opener in _SINGLE_CLOSERS else _DOUBLE_CLOSERS
    k, held = j + 1, False
    while (ch := rd.raw(k)) != '"':
        if ch in ("\n", "\r"):
            return False
        if not ch or k - j > LITERAL_MAX:
            return read_back and not held
        escaped = ch == "\\" and rd.raw(k + 1) not in ("\n", "\r")
        held = held or (rd.raw(k + 1) if escaped else ch) in closers
        k += 2 if escaped else 1
    after = rd.blanks(k + 1)
    return after is not None and (
        rd.at(after) in (":", ",", "]") or (read_back and not rd.at(after))
    )


def _past_ignorable(rd: _Reader, i: int) -> int:
    """Where the run of default-ignorable characters (``U+200B``) at *i* ends."""
    while (ch := rd.raw(i)) and ord(ch) in DEFAULT_IGNORABLE:
        i += 1
    return i


def _unread_end(rd: _Reader, ds: int, cs: int, opener: str) -> int:
    """Where a drive value from *cs* that is no plain literal is masked to: the end of its
    line, or of the JSON string the drive at *ds* sits in when its line reads as a JSON
    record up to *ds* (:func:`_json_line`): the first quote JSON leaves unescaped, when it
    can close a JSON string there (:func:`_ends_json_string`). A line that starts more than
    :data:`LITERAL_MAX` characters before *ds* is not read back to its start, which a
    stream's window may not hold: there the mask ends at such a quote too, when it is the
    first unescaped quote after *cs*. A value whose *opener* is a ``"`` as written, which
    would close a JSON string, is never read as inside one. At most :data:`LITERAL_MAX`
    characters on, never between a backslash and the character it escapes, and never past
    the next ``$env:`` assignment of a quoted value, whatever its name (:func:`_drive_at`);
    one with a listed name is read on its own, so the masks of a line of such assignments
    never overlap. Default-ignorable characters (``U+200B``) that open the value are read
    as part of it, so a value that opens with them is masked as one that does not."""
    lead = _past_ignorable(rd, cs)
    s, quotes, json_end = _json_line(rd, ds)
    if opener != '"' and (ds - s > LITERAL_MAX or (ds < json_end and bisect_right(quotes, ds) % 2)):
        i = cs
        while (ch := rd.raw(i)) not in ("", "\n", "\r"):
            if ch == '"':
                if _ends_json_string(rd, i, ds - s <= LITERAL_MAX, opener):
                    return i
                break
            if i > lead and rd.at(i) == "$" and _drive_at(rd, i):
                return i
            step = 2 if ch == "\\" and rd.raw(i + 1) not in ("\n", "\r") else 1
            if i + step - cs > LITERAL_MAX:
                return i
            i += step
    e = cs
    while (ch := rd.raw(e)) not in ("", "\n", "\r"):
        if e > lead and rd.at(e) == "$" and _drive_at(rd, e):
            break
        step = 2 if ch == "\\" and rd.raw(e + 1) not in ("", "\n", "\r", "$") else 1
        if e + step - cs > LITERAL_MAX:
            break
        e += step
    return e


def _drive_value(
    rd: _Reader, ks: int, vs: int, gate: str, key: str, glued: bool
) -> tuple[int, int, str] | None:
    """The quoted value at *vs* set on the ``$env:`` drive. A plain literal, or one the end
    of the text cuts (:func:`_plain_close`), and one flat subexpression
    (:func:`_one_subexpression`) are read as any quoted value, and one
    double-quoted whole scoped variable such as ``"$env:OTHER"``, which PowerShell expands,
    is not read. For ``secret_literal`` any other value is masked from after its opening
    quote to :func:`_unread_end`, or, *glued* to the ``=``, as far as it is read as any
    quoted value if that is further: where PowerShell closes such a string is not parsed.
    Its start goes in ``rd.past_literal``, so its tag says the text after it is masked too.
    A value that is already a placeholder, after any default-ignorable characters, is read
    as any quoted value.
    A span shorter than :data:`LITERAL_MIN` that ends where its line or the next assignment
    starts (an opening quote that ends its line), or an empty one, is read as any quoted
    value."""
    opener = '\\"' if rd.raw(vs) == "\\" else rd.raw(vs)
    cs = vs + len(opener)
    found = _value_after_sep(rd, vs, gate, key)
    if _plain_close(rd, cs, opener) or _one_subexpression(rd, cs, opener):
        if opener[-1] == '"' and _one_scoped_variable(rd, cs, opener):
            return None
        return found
    lead = _past_ignorable(rd, cs)
    if gate != "secret_literal" or any(rd.orig.startswith(tag, lead) for tag in PLAN_TAGS):
        return found
    end = _unread_end(rd, ks - 5, cs, opener)
    if glued and found:
        end = max(end, found[1])
    if end == cs or (end - cs < LITERAL_MIN and rd.raw(end) != '"'):
        return found
    rd.past_literal.add(cs)
    return cs, end, ""


def _read_input(
    rd: _Reader, ks: int, ke: int, key: str, row: KnownKeyRow
) -> tuple[int, int, str] | None:
    """The gated value span for the key token ``text[ks:ke]``, from the input it sits in."""
    j: int | None
    k: int | None
    text = rd.text
    prev = text[ks - 1] if ks > 0 else ""
    # In the CJK pass, CJK text or punctuation right before a key separates it as a
    # blank would.
    if rd.cjk and prev and prev not in _PREV_READ and breaks_word(rd.orig[ks - 1]):
        prev = " "
    nxt = rd.at(ke)
    gate = row.gate
    # XML element.
    if "xml_element" in row.inputs and prev == "<" and nxt == ">":
        close = "</" + key + ">"
        if gate == "secret_literal":
            # A written value ends at its own closing tag (``<token>`` in prose is no
            # element).
            found = _gate(rd, ke + 1, gate, close[0], key)
            if found is None or not _closes(rd, found[1], close):
                return None
            return found
        return _gate(rd, ke + 1, gate, close if gate == "aws_secret_40" else "")
    # JSON / dict member, plain or with escaped quotes.
    if "json" in row.inputs and prev and prev in _QUOTES:
        if ks >= 2 and text[ks - 2] == "\\" and nxt == "\\" and rd.at(ke + 1) == prev:
            j = ke + 2
        elif nxt == prev:
            j = ke + 1
        else:
            j = -1
        if j != -1:
            j = rd.blanks(j)
            if j is None or rd.at(j) != ":":
                return None
            j = rd.blanks(j + 1)
            if j is None:
                return None
            return _value_after_sep(rd, j, gate, key)
    # CLI flag.
    if "cli_flag" in row.inputs and key.startswith("--"):
        if nxt == "=":
            return _value_after_sep(rd, ke + 1, gate, key)
        j = rd.blanks(ke, at_least=1)
        if j is None:
            return None
        return _value_after_sep(rd, j, gate, key)
    if "assignment" not in row.inputs:
        return None
    # Assignment at a line start.
    if _line_lead_ok(text, ks):
        j = rd.blanks(ke)
        if j is None:
            return None
        sep = rd.at(j)
        if sep not in ("=", ":") or sep == "":
            return None
        after = rd.at(j + 1)
        if after == sep or (sep == ":" and after == "/"):
            return None
        sep_at = j
        j += 1
        if sep == ":" and after == "=":
            j += 1
        k = j
        while rd.at(k) == "*" and k - j < 3:
            k += 1
        k = rd.blanks(k)
        if k is None:
            return None
        flush = sep == "=" and sep_at == ke and k == j
        context = _LITERAL if flush else (_YAML if sep == ":" else _INI)
        return _value_after_sep(rd, k, gate, key, context)
    # PowerShell's ``$env:`` drive with a quoted value, blanks or none either side of ``=``.
    if prev == ":":
        j = rd.blanks(ke, escaped_tab=True)
        k = rd.blanks(j + 1, escaped_tab=True) if j is not None and rd.at(j) == "=" else None
        if k is not None and _quoted_on_the_env_drive(rd, ks, k):
            return _drive_value(rd, ks, k, gate, key, glued=j == ke and k == j + 1)
    # ``KEY=value`` glued after a blank, a shell separator, a comma, a colon or an opening
    # quote or bracket. Why quotes and brackets are read:
    # docs/decisions/*-redaction-masks-assignments-after-a-quote-or-bracket.md
    if (
        prev in _INLINE_BEFORE
        and nxt == "="
        and rd.at(ke + 1) != "="
        and not (
            prev == ":" and (rd.at(ke + 1) in _AFTER_COLON_UNREAD or _ends_a_group_opener(text, ks))
        )
        and not _closes_its_string(text, ks, ke, prev)
    ):
        context = _LITERAL if prev == ";" else (_AFTER_COLON if prev == ":" else _INLINE)
        found = _value_after_sep(rd, ke + 1, gate, key, context)
        if found is not None:
            return found
        # No value glued to the ``=``: the later readers (``KEY = value``, a fixed-shape
        # ``KEY=`` mid-line) still get their turn.
    # ``aws configure set <key> <value>``: the CLI's own way to write a key.
    if prev in _BLANKS and prev and text[max(0, ks - 64) : ks].rstrip().endswith("configure set"):
        j = rd.blanks(ke, at_least=1)
        if j is not None:
            return _value_after_sep(rd, j, gate, key, _LITERAL)
    # ``KEY = value`` after a blank on a longer line (``User: password = ...``).
    if prev in _BLANKS and prev:
        j = rd.blanks(ke, at_least=1)
        if j is not None and rd.at(j) == "=" and rd.at(j + 1) not in ("=", ""):
            k = rd.blanks(j + 1, at_least=1)
            if k is not None:
                return _value_after_sep(rd, k, gate, key, _INLINE)
    # ``KEY: value`` on a longer line, for a gate whose fixed shape decides the value.
    if gate != "secret_literal" and prev and prev in _MIDLINE_BEFORE:
        j = rd.blanks(ke)
        if j is not None and rd.at(j) in (":", "=") and rd.at(j + 1) not in (":", "=", "/"):
            k = j + 1
            while rd.at(k) == "*" and k - j <= 3:
                k += 1
            k = rd.blanks(k)
            if k is not None:
                return _value_after_sep(rd, k, gate, key)
    return None


def detect_known_keys(
    text: str, rows: tuple[KnownKeyRow, ...], final: bool, low: str | None = None
) -> tuple[list[Hit], list[int]]:
    """Known-key hits and open units in *text*.

    The text is read as written first, exactly as a text with no CJK in it. A text that
    holds a full-width form, or CJK text right before a key, is then read again through
    the fold with the CJK rules (:class:`_Reader`). That pass only adds: every hit as
    written is kept, and a hit of the CJK pass is kept unless it lies inside one hit as
    written, which resolve keeps or drops alike, so the merge drops no character either
    pass reads. Resolve masks overlapping hits as their union, so a text the first pass
    masks is masked at least as far. The open units of both passes hold the stream.
    """
    if not rows:
        return [], []
    if low is None:
        low = ascii_lower(text)
    found: list[tuple[int, Hit]] = []
    opens: list[int] = []
    cjk_before = False
    if _names_a_key(low, rows):
        found, opens, cjk_before = _scan(_Reader(text, final), low, rows)
    hits = [hit for _, hit in found]
    if text.isascii():
        return hits, opens
    wide = fold_wide(text)
    if wide == text and not cjk_before:
        return hits, opens
    wide_low = ascii_lower(wide)
    if not _names_a_key(wide_low, rows):
        return hits, opens
    more, more_opens, _ = _scan(_Reader(wide, final, text), wide_low, rows)
    # Hits as written by start, with the largest end so far: a CJK hit lies inside one
    # of them exactly when some hit starting at or before it reaches its end.
    by_start = sorted(hits, key=lambda h: h.start)
    begins = [h.start for h in by_start]
    reach: list[int] = []
    for h in by_start:
        reach.append(max(reach[-1], h.end) if reach else h.end)
    added: list[Hit] = []
    for _, hit in more:
        i = bisect_right(begins, hit.start) - 1
        if i < 0 or reach[i] < hit.end:
            added.append(hit)
    return hits + added, opens + more_opens


def _names_a_key(low: str, rows: tuple[KnownKeyRow, ...]) -> bool:
    """Gate: no key word in the text means no search string can be there either."""
    return any(word in low for word in cached(rows, gate_words))


def _scan(
    rd: _Reader, low: str, rows: tuple[KnownKeyRow, ...]
) -> tuple[list[tuple[int, Hit]], list[int], bool]:
    """Each key's hit with its key start, the open units, and whether CJK text sits
    right before a key (:func:`.charsets.breaks_word`)."""
    text, final, n = rd.text, rd.final, rd.n
    search, known = _prepared(rows)
    hits: list[tuple[int, Hit]] = []
    opens: list[int] = []
    cjk_before = False
    seen: set[int] = set()
    for sp in search:
        i = low.find(sp)
        while i != -1:
            ks = run_start(text, i, KEY_CHARS, KEY_MAX + 1)
            ke = run_end(text, i + len(sp), KEY_CHARS, KEY_MAX + 1)
            cjk_before = cjk_before or (ks > 0 and breaks_word(text[ks - 1]))
            if ks in seen or ke - ks > KEY_MAX:
                i = low.find(sp, i + 1)
                continue
            if ke == n and not final:
                opens.append(max(0, ks - 2))
                i = low.find(sp, i + 1)
                continue
            seen.add(ks)
            key = text[ks:ke]
            row = known.get(normalise(key))
            if row is not None:
                try:
                    found = _read(rd, ks, ke, key, row)
                except _More:
                    opens.append(max(0, ks - 2))
                    found = None
                if found is not None:
                    vs, ve, tail = found
                    tag = TEXT_AFTER_TAG if vs in rd.past_literal else ""
                    hit = Hit(
                        vs, ve, row.id, row.tier, "known_key", "known_key", tail=tail, tag=tag
                    )
                    hits.append((ks, hit))
            i = low.find(sp, i + 1)
    return hits, opens, cjk_before
