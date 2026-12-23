"""The dashboard SPA's own HTTP call sites, read from ``website/src``.

The pane relay's ALLOW set is derived from what the SPA calls, so the reader
has to see every spelling of a REAL request the SPA makes, and nothing else:

* a call: the ``get``/``post``/``put``/``patch``/``del``/``read`` helpers (bare or
  on ``apiTransport``/``api``, with or without a type argument), a plain
  ``fetch`` (the client module wraps it in ``jfetch``), ``apiTransport.request``
  and ``sendScoped`` (each a GET unless its init names a method), and the
  GET-only ``withResolve`` and ``EventSource``. The path is a literal, a module
  constant (``fetch(UPLOAD_PATH, ...)`` or ``${UPLOAD_PATH}`` in a template), a
  path builder's result (see "Path builders" below), or a local holding a path,
  and may carry a parenthesized optional query;
* a URL builder: a path literal in a position that hands a URL to the browser or
  to a caller that requests it, namely ``return``, a JSX ``src=``/``href=``, a
  ``.src``/``.href`` assignment, the replacement of a ``.replace``, a
  ``const <x>Url``/``<x>Src`` declaration, and the body of an arrow function
  bound to a ``const`` (``const srcOf = (p) => `/api/file-raw?...```). These are
  GETs. A call through a builder is read with the call's own method.

A path literal anywhere else (a membership set, a prefix to compare against, a
comment) is NOT a request and is not counted, so it cannot widen the relay.

Each site becomes ``(METHOD, sample_path)``: the path expression's string
literals kept, each non-literal piece (a ``+ x +`` operand or a ``${...}``
interpolation) replaced by one sample segment, the query string dropped. The
caller resolves the sample against the live router to get the canonical route.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

#: One sample value for a dynamic path piece. Lowercase alphanumerics match any
#: ``{token}`` the router declares without a regex, and most that declare one.
_SAMPLE = "x1"

_HELPER_METHOD = {
    "get": "GET",
    "read": "GET",
    "post": "POST",
    "put": "PUT",
    "patch": "PATCH",
    "del": "DELETE",
    # URL builders for a DOM load (an <img>/<iframe>/download href) and a
    # server-sent event stream: always a GET.
    "withResolve": "GET",
    "EventSource": "GET",
}

#: Transports whose method is the init's ``method:``, GET when it names none.
_INIT_METHOD_CALLEES = frozenset({"fetch", "jfetch", "request", "sendScoped"})

_CALLEE = (
    r"(?<![\w.$])(?:apiTransport\.|api\.)?"
    r"(get|read|post|put|patch|del|fetch|jfetch|request|sendScoped|withResolve|EventSource)"
    # An optional type argument, `api.get<{ items: Row[] }>(`: no parentheses inside.
    r"(?:<[^()]*?>)?\(\s*"
)
_CALL_RE = re.compile(_CALLEE + r"(?=['\"`]/(?:api|v1)/)")
_METHOD_RE = re.compile(r"method:\s*['\"]([A-Z]+)['\"]")
_SPA_ROOT = Path(__file__).resolve().parents[1] / "website" / "src"


def _read_string(text: str, i: int) -> tuple[str, int]:
    """The string literal starting at ``text[i]`` (a quote) with each template
    interpolation replaced by the sample, and the index just past it."""
    quote = text[i]
    out: list[str] = []
    i += 1
    while i < len(text) and text[i] != quote:
        if text[i] == "\\":
            out.append(text[i + 1 : i + 2])
            i += 2
            continue
        if quote == "`" and text.startswith("${", i):
            start = i + 2
            depth, i = 1, i + 2
            while i < len(text) and depth:
                depth += {"{": 1, "}": -1}.get(text[i], 0)
                i += 1
            # `${s ? `?session=${s}` : ''}` is an optional query, not a segment,
            # and so is a value glued onto a segment (`/api/guide/pending${q}`): a
            # dynamic segment always follows a `/`.
            glued = not out or not out[-1].endswith("/")
            if not glued and not _first_literal(text[start : i - 1]).startswith(_QUERY_START):
                out.append(_SAMPLE)
            continue
        out.append(text[i])
        i += 1
    return "".join(out), i + 1


def _skip_operand(text: str, i: int) -> int:
    """Index just past a non-literal operand: up to the next top-level ``+``,
    ``,`` or closing bracket."""
    depth = 0
    while i < len(text):
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                return i
            depth -= 1
        elif ch in "'\"`":
            _, i = _read_string(text, i)
            continue
        elif depth == 0 and ch in "+,":
            return i
        i += 1
    return i


#: A module constant holding an API path (``const COMPOSER_UPLOAD_PATH =
#: '/api/upload/file'``), so a call passing the constant is read as that path.
_CONST_RE = re.compile(r"\bconst\s+([A-Z][A-Z0-9_]*)\s*=\s*(['\"`])(/(?:api|v1)/[^'\"`]*)\2")
_IMPORT_RE = re.compile(r"\bimport\s*\{([^}]*)\}\s*from\s*['\"](\.[^'\"]+)['\"]", re.S)
_CONST_CALL_RE = re.compile(_CALLEE + r"([A-Z][A-Z0-9_]*)\b")
_LITERAL_RE = re.compile(r"(?<![\w$])['\"`](?=/(?:api|v1)/)")
_QUERY_START = ("?", "&", "#")
#: A helper whose name says it returns a query string (`memoryStoreQuery(store)`).
_QUERY_HELPER_RE = re.compile(r"\w*(?:Query|Params|Qs)\(")

#: What may precede a path literal on its line for the literal to be a URL
#: builder (see the module docstring). Anchored at the end of the prefix.
_URL_BUILDER_PREFIXES = (
    re.compile(r"\breturn\s+$"),
    re.compile(r"\b(?:src|href|poster)=\{?\s*$"),
    re.compile(r"\.(?:src|href)\s*=\s*$"),
    re.compile(r"\.replace\(\s*(['\"`])[^'\"`]*\1\s*,\s*$"),
    re.compile(r"\b(?:const|let)\s+\w*(?:Url|URL|url|Src|src)\s*=\s*(?:\w+\s*\?\s*)?$"),
    re.compile(r"\bconst\s+\w+\s*=\s*\([^()]*\)\s*(?::\s*[\w<>\[\]| ]+)?=>\s*$"),
    # An object method named for the URL it returns (`exportUrl: (a, b) =>`).
    re.compile(r"\b\w*(?:Url|URL|Src)\s*:\s*\([^()]*\)\s*=>\s*$"),
)


def is_url_builder(text: str, pos: int) -> bool:
    """Whether the path literal at *pos* sits in a URL-builder position."""
    line_start = text.rfind("\n", 0, pos) + 1
    prefix = text[line_start:pos]
    if not prefix.strip():
        # The literal opens its own line: the builder is the line above it.
        prefix = text[text.rfind("\n", 0, max(0, line_start - 1)) + 1 : line_start].rstrip()
    return any(p.search(prefix) for p in _URL_BUILDER_PREFIXES)


def _first_literal(text: str) -> str:
    """The first string literal's text inside *text*, or ``""``."""
    for k, ch in enumerate(text):
        if ch in "'\"`":
            return _read_string(text, k)[0]
    return ""


def _read_call(text: str, i: int, first: str | None = None) -> tuple[str, str]:
    """The sample path of the call whose first argument starts at ``text[i]``,
    and the rest of the call's argument text (for a ``method:`` in its init).
    With *first* set (a constant's value), ``text[i]`` is just past the constant's
    name rather than at a literal."""
    pieces: list[str] = []
    if first is None:
        literal, i = _read_string(text, i)
        pieces.append(literal)
    else:
        pieces.append(first)
    while True:
        j = i
        while j < len(text) and text[j].isspace():
            j += 1
        if j >= len(text) or text[j] != "+":
            break
        j += 1
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] in "'\"`":
            literal, i = _read_string(text, j)
            pieces.append(literal)
        else:
            i = _skip_operand(text, j)
            # A parenthesized optional query, `(slot ? '?slot=' + x : '')`, or a
            # query helper, `+ memoryStoreQuery(store)`, adds no path segment; any
            # other operand is one dynamic segment.
            operand = text[j:i]
            optional_query = operand.startswith("(") and _first_literal(operand).startswith(
                _QUERY_START
            )
            glued = not "".join(pieces).endswith("/")
            if not (glued or optional_query or _QUERY_HELPER_RE.match(operand)):
                pieces.append(_SAMPLE)
    rest_end = _skip_operand(text, i + 1) if i < len(text) and text[i] == "," else i
    path = "".join(pieces).split("?", 1)[0].split("#", 1)[0]
    return path, text[i:rest_end]


def _method_of(callee: str, init: str) -> str:
    method = _HELPER_METHOD.get(callee, "GET")
    if callee in _INIT_METHOD_CALLEES:
        named = _METHOD_RE.search(init)
        if named:
            method = named.group(1)
    return method


def _in_comment(text: str, pos: int) -> bool:
    """Whether *pos* sits on a comment line (``//`` before it, or a JSDoc ``*``)."""
    line = text[text.rfind("\n", 0, pos) + 1 : pos]
    return "//" in line or line.lstrip().startswith(("*", "/*"))


def _sources(root: Path) -> list[tuple[str, str]]:
    """``(relative path, text)`` of every non-test source. The built-in apps under
    ``apps/`` are skipped: they are moving out of core, their routes stay
    deny-other at the relay, and core's generated data must not name an app."""
    texts = []
    for path in sorted(root.rglob("*.ts*")):
        name = path.name
        parts = path.relative_to(root).parts
        if ".test." in name or name.endswith(".d.ts") or "test" in parts[:-1] or parts[0] == "apps":
            continue
        texts.append((path.relative_to(root).as_posix(), path.read_text(encoding="utf-8")))
    return texts


def _top_level_constants(text: str) -> dict[str, str]:
    """API path constants declared at module scope in *text*."""
    out: dict[str, str] = {}
    depth = 0
    i = 0
    while i < len(text):
        past = _past_comment(text, i) if text[i] == "/" else i
        if past != i:
            i = past
            continue
        if text[i] in "'\"`":
            _, i = _read_string(text, i)
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth = max(0, depth - 1)
        elif depth == 0:
            match = _CONST_RE.match(text, i)
            if match is not None:
                out[match.group(1)] = match.group(3)
                i = match.end()
                continue
        i += 1
    return out


def _relative_module(rel: str, specifier: str, texts: dict[str, str]) -> str | None:
    base = posixpath.normpath(posixpath.join(posixpath.dirname(rel), specifier))
    candidates = (base, f"{base}.ts", f"{base}.tsx", f"{base}/index.ts", f"{base}/index.tsx")
    return next((candidate for candidate in candidates if candidate in texts), None)


def _constants_by_file(texts: dict[str, str]) -> dict[str, dict[str, str]]:
    """Each module's own path constants plus constants it imports by name."""
    own = {rel: _top_level_constants(text) for rel, text in texts.items()}
    resolved: dict[str, dict[str, str]] = {}
    resolving: set[str] = set()

    def constants(rel: str) -> dict[str, str]:
        if rel in resolved:
            return resolved[rel]
        if rel in resolving:
            return dict(own[rel])
        resolving.add(rel)
        found = dict(own[rel])
        for match in _IMPORT_RE.finditer(texts[rel]):
            target = _relative_module(rel, match.group(2), texts)
            if target is None:
                continue
            imported = constants(target)
            for item in match.group(1).split(","):
                names = re.fullmatch(
                    r"\s*(?:type\s+)?([A-Za-z_$][\w$]*)(?:\s+as\s+([A-Za-z_$][\w$]*))?\s*",
                    item,
                )
                if names is None:
                    continue
                source_name, local_name = names.group(1), names.group(2) or names.group(1)
                if local_name not in found and source_name in imported:
                    found[local_name] = imported[source_name]
        resolving.remove(rel)
        resolved[rel] = found
        return found

    return {rel: constants(rel) for rel in texts}


# --- Path builders -----------------------------------------------------------
#
# A path builder is any function the SPA writes to compute a request path: a
# function declaration (exported or not), an object method, or an arrow bound to
# a ``const`` or an object property, whose body is one expression or a block
# that ``return``s one, maybe through its own ``const`` locals. A call through
# one (``post(decideApprovalPath(target, 'dismiss'))``, ``get(`${slotPath(s)}/x`)``
# or ``const path = slotPath(s); post(path)``) is read by evaluating the
# builder's return expressions with the call's literal arguments bound, so the
# request keeps the CALL's method: a builder the reader cannot see would leave
# only its ``return`` literal, counted as a GET.
#
# The tests run under Python only, and the TypeScript compiler is in
# ``website/node_modules``, which the Python lanes do not install, so this is a
# small evaluator over the source text rather than a TypeScript AST.

#: Keeps a combinatorial path expression (nested ternaries) from blowing up.
_MAX_SAMPLES = 32
#: How deep builders may call builders (and locals name locals).
_MAX_DEPTH = 8

_IDENT = r"[A-Za-z_$][\w$]*"
_FUNCTION_DEF_RE = re.compile(r"\bfunction\s*\*?\s*(" + _IDENT + r")\s*(?:<[^()]*?>)?\s*(?=\()")
_METHOD_DEF_RE = re.compile(r"^[ \t]*(?:async\s+)?(" + _IDENT + r")\s*(?=\()", re.MULTILINE)
_ARROW_DEF_RE = re.compile(
    r"(?:\b(?:const|let)\s+("
    + _IDENT
    + r")\s*(?::\s*[^=]+?)?\s*=|(?<![\w$.])("
    + _IDENT
    + r")\s*:)\s*(?:async\s+)?(?=\(|"
    + _IDENT
    + r"\s*=>)"
)
_LOCAL_DEF_RE = re.compile(r"\b(?:const|let)\s+(" + _IDENT + r")\s*(?::\s*[^=]+?)?\s*=(?![=>])\s*")
_TYPE_ALIAS_RE = re.compile(r"^[ \t]*(?:export\s+)?type\s+(" + _IDENT + r")\s*=\s*", re.MULTILINE)
_PARAM_LIST_RE = re.compile(r"\(([^()]*)\)")
_RETURN_RE = re.compile(r"\breturn\b[ \t]*(?=[^\s;}])")
_KEYWORDS = frozenset(
    {"if", "for", "while", "switch", "catch", "function", "return", "with", "super", "constructor"}
)
#: Calls that pass their argument's path through unchanged.
_PASSTHROUGH_CALLS = frozenset({"encodeURIComponent", "encodeURI", "String"})


class _Builder:
    """One path builder: its parameters (name, default expression), the
    expressions it may return, the ``const`` locals of its body, and the file
    it is written in (where a name its body uses resolves first)."""

    def __init__(
        self,
        params: list[tuple[str, str | None, set[str] | None]],
        returns: list[str],
        locals_: dict[str, list[tuple[int, str]]],
        home: _SourceFile,
    ) -> None:
        self.params = params
        self.returns = returns
        self.locals = locals_
        self.home = home


class _SourceFile:
    """One source's text, constants and function definitions found by name. A
    definition's body is parsed only when a request names it, which keeps the
    pass over thousands of functions cheap."""

    def __init__(self, text: str, constants: dict[str, str]) -> None:
        self.text = text
        self.constants = constants
        self._defs: dict[str, list[tuple[int, bool]]] = {}
        for m in _FUNCTION_DEF_RE.finditer(text):
            self._defs.setdefault(m.group(1), []).append((m.end(), False))
        for m in _METHOD_DEF_RE.finditer(text):
            if m.group(1) not in _KEYWORDS:
                self._defs.setdefault(m.group(1), []).append((m.end(), False))
        for m in _ARROW_DEF_RE.finditer(text):
            self._defs.setdefault(m.group(1) or m.group(2), []).append((m.end(), True))
        self._builders: dict[str, list[_Builder]] = {}
        self._locals: dict[str, list[tuple[int, str]]] | None = None
        self._aliases: dict[str, set[str]] | None = None
        self._parameter_values: list[tuple[int, int, str, set[str]]] | None = None

    def names(self) -> set[str]:
        return set(self._defs)

    def builders(self, name: str) -> list[_Builder]:
        if name not in self._builders:
            found = (_builder_at(self, pos, arrow) for pos, arrow in self._defs.get(name, ()))
            self._builders[name] = [b for b in found if b is not None and b.returns]
        return self._builders[name]

    @property
    def locals(self) -> dict[str, list[tuple[int, str]]]:
        if self._locals is None:
            self._locals = _locals(self.text)
        return self._locals

    @property
    def aliases(self) -> dict[str, set[str]]:
        if self._aliases is None:
            self._aliases = {}
            for match in _TYPE_ALIAS_RE.finditer(self.text):
                values = _literal_union(
                    self.text[match.end() : _expr_end(self.text, match.end())], {}
                )
                if values is not None:
                    self._aliases[match.group(1)] = values
        return self._aliases

    def parameter_values(self, name: str, pos: int | None) -> set[str] | None:
        if pos is None:
            return None
        if self._parameter_values is None:
            self._parameter_values = _typed_parameter_values(self)
        enclosing = [
            row for row in self._parameter_values if row[0] <= pos <= row[1] and row[2] == name
        ]
        return min(enclosing, key=lambda row: row[1] - row[0])[3] if enclosing else None


def _past_comment(text: str, j: int) -> int:
    """Index just past the ``//`` or ``/* */`` comment starting at ``text[j]``, or
    *j* when none starts there, so an apostrophe in a comment opens no string."""
    if text.startswith("//", j):
        end = text.find("\n", j)
        return len(text) if end < 0 else end
    if text.startswith("/*", j):
        end = text.find("*/", j + 2)
        return len(text) if end < 0 else end + 2
    return j


def _matching(text: str, i: int) -> int:
    """Index of the bracket closing the one at ``text[i]``, skipping strings and
    comments."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = [pairs[text[i]]]
    j = i + 1
    while j < len(text) and stack:
        ch = text[j]
        if ch == "/" and _past_comment(text, j) != j:
            j = _past_comment(text, j)
            continue
        if ch in "'\"`":
            _, j = _read_string(text, j)
            continue
        if ch in pairs:
            stack.append(pairs[ch])
        elif stack and ch == stack[-1]:
            stack.pop()
        j += 1
    return j - 1


def _split_top(text: str, sep: str) -> list[str]:
    """*text* split on each top-level *sep* (one character), strings skipped. A
    ``+`` of ``++`` or ``+=`` is not a separator."""
    parts: list[str] = []
    depth, start, j = 0, 0, 0
    while j < len(text):
        ch = text[j]
        if ch in "'\"`":
            _, j = _read_string(text, j)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif (
            depth == 0
            and ch == sep
            and text[j + 1 : j + 2] not in ("+", "=")
            and text[j - 1 : j] != "+"
        ):
            parts.append(text[start:j])
            start = j + 1
        j += 1
    parts.append(text[start:])
    return parts


def _ternary(text: str) -> tuple[str, str] | None:
    """The two branches of a top-level ``cond ? a : b``, or ``None``."""
    depth, j, question = 0, 0, -1
    nested = 0
    while j < len(text):
        ch = text[j]
        if ch in "'\"`":
            _, j = _read_string(text, j)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif (
            depth == 0
            and ch == "?"
            and text[j + 1 : j + 2] not in (".", "?")
            and text[j - 1 : j] != "?"
        ):
            if question < 0:
                question = j
            else:
                nested += 1
        elif depth == 0 and ch == ":" and question >= 0:
            if nested:
                nested -= 1
            else:
                return text[question + 1 : j], text[j + 1 :]
        j += 1
    return None


def _expr_end(text: str, i: int) -> int:
    """Index just past the expression starting at ``text[i]``: up to a top-level
    ``,``, ``;`` or closing bracket, or a line break the expression does not
    continue across (no operator ends the line or opens the next one)."""
    depth, j = 0, i
    while j < len(text):
        ch = text[j]
        if ch == "/" and _past_comment(text, j) != j:
            j = _past_comment(text, j)
            continue
        if ch in "'\"`":
            _, j = _read_string(text, j)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                return j
            depth -= 1
        elif depth == 0 and ch in ",;":
            return j
        elif depth == 0 and ch == "\n":
            before = text[max(i, j - 80) : j].rstrip()
            after = text[j : j + 80].lstrip()
            if not (
                before.endswith(("+", "?", ":", "=", "(", "|", "&", "=>")) or after[:1] in "+?:.|&"
            ):
                return j
        j += 1
    return j


def _literal_union(text: str, aliases: dict[str, set[str]]) -> set[str] | None:
    """Literal values of a string-literal union or same-file alias."""
    text = text.strip()
    if re.fullmatch(_IDENT, text):
        return aliases.get(text)
    parts = _split_top(text, "|")
    if not parts:
        return None
    values: set[str] = set()
    for part in parts:
        part = part.strip()
        if not part or part[0] not in "'\"" or _read_string(part, 0)[1] != len(part):
            return None
        values.add(_read_string(part, 0)[0])
    return values or None


def _params(
    text: str, aliases: dict[str, set[str]]
) -> list[tuple[str, str | None, set[str] | None]]:
    """Name, default and literal-union values of each parameter."""
    out: list[tuple[str, str | None, set[str] | None]] = []
    for raw in _split_top(text, ","):
        raw = raw.strip()
        if not raw:
            continue
        name = re.match(r"(?:\.\.\.)?(" + _IDENT + r")", raw)
        default_parts = _split_top(raw, "=")
        default = "=".join(default_parts[1:]).strip() or None if len(default_parts) > 1 else None
        declaration = default_parts[0].strip()
        parameter = name.group(1) if name and raw[:1] not in "{[" else ""
        after_name = declaration[name.end() :] if name else ""
        after_name = after_name.lstrip().removeprefix("?").lstrip()
        type_text = after_name[1:].strip() if after_name.startswith(":") else ""
        out.append((parameter, default, _literal_union(type_text, aliases)))
    return out


def _typed_parameter_values(home: _SourceFile) -> list[tuple[int, int, str, set[str]]]:
    """Literal-union parameters and the function body where each is in scope."""
    out: list[tuple[int, int, str, set[str]]] = []
    for match in _PARAM_LIST_RE.finditer(home.text):
        params = _params(match.group(1), home.aliases)
        if not any(values for _name, _default, values in params):
            continue
        body = _body_after_params(home.text, match.end() - 1)
        if body is None:
            continue
        start, block = body
        end = _matching(home.text, start) if block else _expr_end(home.text, start)
        for name, _default, values in params:
            if name and values:
                out.append((start, end, name, values))
    return out


def _body_after_params(text: str, close: int) -> tuple[int, bool] | None:
    """Where the body starts after the parameter list closing at *close*, and
    whether it is a block; ``None`` when no body follows (a call, not a def)."""
    j = close + 1
    while j < len(text) and text[j].isspace():
        j += 1
    if text.startswith(":", j):
        # A return type: up to the body, with braces inside ``<...>`` allowed.
        angle, j = 0, j + 1
        while j < len(text):
            if text[j] == "<":
                angle += 1
            elif text[j] == ">" and text[j - 1] != "=":
                angle -= 1
            elif angle == 0 and (text[j] == "{" or text.startswith("=>", j) or text[j] in ";\n"):
                break
            j += 1
    if text.startswith("=>", j):
        j += 2
        while j < len(text) and text[j].isspace():
            j += 1
        return (j, text.startswith("{", j))
    if text.startswith("{", j):
        return (j, True)
    return None


def _builder_at(home: _SourceFile, open_paren: int, arrow: bool) -> _Builder | None:
    """The builder in *home* whose parameter list opens at *open_paren* (or, for
    an arrow with one bare parameter, starts there); ``None`` when no body
    follows, as for a call."""
    text = home.text
    if text[open_paren] == "(":
        close = _matching(text, open_paren)
        params = _params(text[open_paren + 1 : close], home.aliases)
    else:
        name = re.match(_IDENT, text[open_paren:])
        if name is None:
            return None
        params = [(name.group(0), None, None)]
        close = open_paren + name.end() - 1
    body = _body_after_params(text, close)
    if body is None or (
        arrow and not text[close + 1 : close + 200].lstrip().startswith(("=>", ":"))
    ):
        return None
    start, block = body
    if not block:
        return _Builder(params, [text[start : _expr_end(text, start)]], {}, home)
    inner = text[start + 1 : _matching(text, start)]
    returns = [inner[m.end() : _expr_end(inner, m.end())] for m in _RETURN_RE.finditer(inner)]
    return _Builder(params, returns, _locals(inner), home)


def _locals(text: str) -> dict[str, list[tuple[int, str]]]:
    """Each ``const``/``let`` in *text* bound to a value (not to an arrow), with
    the position and expression of every binding of that name."""
    out: dict[str, list[tuple[int, str]]] = {}
    for m in _LOCAL_DEF_RE.finditer(text):
        expr = text[m.end() : _expr_end(text, m.end())]
        if not re.match(r"(?:async\s+)?(?:\([^()]*\)|" + _IDENT + r")\s*(?::[^=]*)?=>", expr):
            out.setdefault(m.group(1), []).append((m.start(), expr))
    return out


class _Scope:
    """What a path expression's names mean: the bound parameters and locals of
    the builder being evaluated, then its file's locals and constants, then the
    file's own builders and any file's builders."""

    def __init__(
        self,
        home: _SourceFile,
        index: dict[str, list[_SourceFile]],
        locals_: dict[str, list[tuple[int, str]]],
        bound: dict[str, set[str] | None] | None = None,
        pos: int | None = None,
    ) -> None:
        self.home = home
        self.index = index
        self.locals = locals_
        self.bound = bound or {}
        #: Where the call being read sits in its file, so a name bound more than
        #: once in the file resolves to its nearest binding above the call.
        self.pos = pos

    def builders_named(self, name: str) -> list[_Builder]:
        own = self.home.builders(name)
        if own:
            return own
        return [b for f in self.index.get(name, ()) for b in f.builders(name)]


def _cap_samples(values: set[str]) -> set[str]:
    return set(sorted(values)[:_MAX_SAMPLES]) if len(values) > _MAX_SAMPLES else values


def _join(prefixes: set[str], piece: set[str] | None, operand: str) -> set[str]:
    """Each prefix followed by *piece*. A dynamic piece (``None``) after a ``/``
    is one sample segment; glued onto a segment, or a query helper's result, it
    adds nothing (it is a query or a suffix)."""
    if piece is None:
        query = bool(_QUERY_HELPER_RE.match(operand.strip()))
        return {p + _SAMPLE if p.endswith("/") and not query else p for p in prefixes}
    return _cap_samples({p + s for p in prefixes for s in piece})


def _eval_template(text: str, scope: _Scope, depth: int) -> set[str]:
    """The values of the template literal *text* (backticks included)."""
    out = {""}
    i = 1
    literal: list[str] = []
    while i < len(text) - 1:
        if text[i] == "\\":
            literal.append(text[i + 1 : i + 2])
            i += 2
            continue
        if text.startswith("${", i):
            close = _matching(text, i + 1)
            out = {p + "".join(literal) for p in out}
            literal = []
            inner = text[i + 2 : close]
            out = _join(out, _eval(inner, scope, depth + 1), inner)
            i = close + 1
            continue
        literal.append(text[i])
        i += 1
    return {p + "".join(literal) for p in out}


def _eval(expr: str, scope: _Scope, depth: int = 0) -> set[str] | None:
    """The string values *expr* may take, or ``None`` when it is not a value the
    reader can follow (a request's dynamic piece)."""
    expr = expr.strip()
    expr = re.sub(r"\s+as\s+[\w.<>\[\]| ]+$", "", expr)
    if not expr or depth > _MAX_DEPTH:
        return None
    while expr[0] == "(" and _matching(expr, 0) == len(expr) - 1:
        expr = expr[1:-1].strip()
        if not expr:
            return None
    branches = _ternary(expr)
    if branches is not None:
        values = [_eval(b, scope, depth + 1) for b in branches]
        if all(v is None for v in values):
            return None
        return {s for v in values if v is not None for s in v}
    operands = _split_top(expr, "+")
    if len(operands) > 1:
        out: set[str] = {""}
        for operand in operands:
            out = _join(out, _eval(operand, scope, depth + 1), operand)
            if len(out) > _MAX_SAMPLES:
                out = set(sorted(out)[:_MAX_SAMPLES])
        return out
    if expr[0] in "'\"`" and _read_string(expr, 0)[1] == len(expr):
        return _eval_template(expr, scope, depth) if expr[0] == "`" else {_read_string(expr, 0)[0]}
    if re.fullmatch(_IDENT, expr):
        return _eval_name(expr, scope, depth)
    call = re.fullmatch(
        r"(?:" + _IDENT + r"\s*\.\s*)*(" + _IDENT + r")\s*(?:<[^()]*?>)?\s*\((.*)\)", expr, re.S
    )
    if call is not None and _matching(expr, expr.index("(", call.end(1))) == len(expr) - 1:
        return _eval_call(call.group(1), call.group(2), scope, depth)
    return None


def _eval_name(name: str, scope: _Scope, depth: int) -> set[str] | None:
    if name in scope.bound:
        return scope.bound[name]
    for locals_, pos in ((scope.locals, None), (scope.home.locals, scope.pos)):
        bindings = locals_.get(name)
        if not bindings:
            continue
        above = [b for b in bindings if pos is not None and b[0] < pos]
        exprs = [above[-1][1]] if above else [e for _p, e in bindings]
        # A local stands for a path only: any other value (a slug, a flag) is a
        # dynamic piece, so an unrelated binding of the same name cannot fill one.
        values = {x for e in exprs for x in _eval(e, scope, depth + 1) or ()}
        paths = {x for x in values if x.startswith(("/api/", "/v1/"))}
        return paths or None
    parameter_values = scope.home.parameter_values(name, scope.pos)
    if parameter_values is not None:
        return parameter_values
    if name in scope.home.constants:
        return {scope.home.constants[name]}
    return None


def _eval_call(name: str, args_text: str, scope: _Scope, depth: int) -> set[str] | None:
    args = [a for a in _split_top(args_text, ",") if a.strip()]
    if name in _PASSTHROUGH_CALLS:
        return _eval(args[0], scope, depth + 1) if args else None
    out: set[str] = set()
    for builder in scope.builders_named(name):
        bound: dict[str, set[str] | None] = {}
        for k, (param, default, literals) in enumerate(builder.params):
            if not param:
                continue
            if k < len(args):
                bound[param] = _eval(args[k], scope, depth + 1) or literals
            elif default is not None:
                bound[param] = _eval(default, scope, depth + 1)
            else:
                bound[param] = literals
        inner = _Scope(builder.home, scope.index, builder.locals, bound)
        for ret in builder.returns:
            out |= _eval(ret, inner, depth + 1) or set()
    return out or None


def _request_paths(values: set[str] | None) -> set[str]:
    """The API paths among an expression's values, with the query dropped."""
    return {
        v.split("?", 1)[0].split("#", 1)[0] for v in values or () if v.startswith(("/api/", "/v1/"))
    }


def _inline_constants(text: str, constants: dict[str, str]) -> str:
    """*text* with each ``${CONST}`` naming a known path constant replaced by its
    value, so ``api.get(`${OWN_PATH}?app=${a}`)`` reads as a literal call."""
    return re.sub(
        r"\$\{([A-Z][A-Z0-9_]*)\}",
        lambda m: constants.get(m.group(1), m.group(0)),
        text,
    )


def spa_call_site_lines(root: Path = _SPA_ROOT) -> dict[tuple[str, str], str]:
    """Every ``(METHOD, sample_path)`` the SPA's non-test sources request, each
    with the first ``file:line`` that requests it (the proof of the call)."""
    texts = _sources(root)
    raw_by_file = dict(texts)
    constants = _constants_by_file(raw_by_file)
    calls: dict[tuple[str, str], str] = {}
    inlined = [(rel, _inline_constants(raw, constants[rel])) for rel, raw in texts]
    files = {rel: _SourceFile(text, constants[rel]) for rel, text in inlined}
    index: dict[str, list[_SourceFile]] = {}
    for source in files.values():
        for name in source.names():
            index.setdefault(name, []).append(source)

    def _add(key: tuple[str, str], rel: str, text: str, pos: int) -> None:
        calls.setdefault(key, f"{rel}:{text.count(chr(10), 0, pos) + 1}")

    for rel, text in inlined:
        consumed: set[int] = set()
        for match in _CALL_RE.finditer(text):
            consumed.add(match.end())
            sample, init = _read_call(text, match.end())
            _add((_method_of(match.group(1), init), sample), rel, text, match.start())
        for match in _CONST_CALL_RE.finditer(text):
            value = constants[rel].get(match.group(2))
            if value is not None:
                consumed.add(match.end() - len(match.group(2)))
                sample, init = _read_call(text, match.end(), first=value)
                _add((_method_of(match.group(1), init), sample), rel, text, match.start())
        # Any other first argument: a builder call, a template or concatenation
        # around one, or a local holding a path. Same-file names win.
        scope = _Scope(files[rel], index, {})
        for match in re.finditer(_CALLEE, text):
            start = match.end()
            if start in consumed or _in_comment(text, match.start()):
                continue
            scope.pos = start
            end = _expr_end(text, start)
            rest_end = _skip_operand(text, end + 1) if text[end : end + 1] == "," else end
            method = _method_of(match.group(1), text[end:rest_end])
            for sample in _request_paths(_eval(text[start:end], scope)):
                _add((method, sample), rel, text, match.start())
        for match in _LITERAL_RE.finditer(text):
            pos = match.start()
            if pos in consumed or _in_comment(text, pos) or not is_url_builder(text, pos):
                continue
            sample, _ = _read_call(text, pos)
            _add(("GET", sample), rel, text, pos)
    return calls


def spa_call_sites(root: Path = _SPA_ROOT) -> set[tuple[str, str]]:
    """Every ``(METHOD, sample_path)`` the SPA's non-test sources request."""
    return set(spa_call_site_lines(root))
