"""The pager a ``git grep`` names on its own command line, for the self-kill floor.

``git grep`` runs a program over the files that match: the ``-O`` /
``--open-files-in-pager`` value, or the pager git picks from ``GIT_PAGER``, a
``pager.grep`` command, ``core.pager`` and ``PAGER``. No argv position shows that
program, so :func:`_git_grep_pager_kills` reads it the way git parses the command and
hands each one to the floor's kill check. git runs a pager as ``sh -c`` runs a
payload, so a pager that is itself a ``git grep`` has its own pagers read too, starting
from what its parent ``git`` handed that pager's process: ``GIT_PAGER`` (``cat`` when
the parent does not page), ``PAGER``, and the parent's ``-c`` pager settings.

``argv_floor_self._self_kill_span`` calls :func:`_git_grep_pager_kills` once per text
it reads. This module reads the shell reader, its command reader and call views, and
``argv_rules``' command-position reader, and nothing else.
"""

from __future__ import annotations

import bisect
import contextlib
import itertools
from collections.abc import Callable, Generator, Iterator
from contextvars import ContextVar

from ..trust_patterns import ENV_ASSIGNMENT_RE
from . import call_views as _call_views
from . import shell_commands as _shell_commands
from . import shell_normalizer as _shell
from .argv_rules import _WRAPPERS, _program_index
from .call_views import _CALL_VIEWS, SUBSTITUTION_BUDGET_CHARS
from .shell_normalizer import _strip_win_program_suffix

#: git's global options (before the subcommand) whose value is the NEXT word, so that
#: word is skipped rather than read as the subcommand.
_GIT_GLOBAL_VALUE_OPTIONS = frozenset(
    {
        *("-C", "-c", "--git-dir", "--work-tree", "--namespace"),
        *("--super-prefix", "--config-env", "--attr-source", "--shallow-file"),
    }
)
#: git's global options that, written bare, print or show something and exit
#: without running the subcommand after them.
_GIT_GLOBAL_EXIT_OPTIONS = frozenset({"--exec-path", "--version", "--help", "-v", "-h"})
#: The words git reads as boolean false (case-insensitive, matched whole; an empty
#: value too) and as boolean true. Any other value is read as a number, if it is one.
_GIT_FALSE = frozenset({"false", "no", "off", ""})
_GIT_TRUE = frozenset({"true", "yes", "on"})
#: The unit suffixes git's number parser takes (case-insensitive), as multipliers.
_GIT_UNITS = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30}


def _git_bool(value: str) -> "bool | None":
    """git's ``git_parse_maybe_bool`` reading of *value*: a boolean word, else a
    number (non-zero is true), else None (git then reads the value as a command).
    """
    folded = value.lower()
    if folded in _GIT_FALSE or folded in _GIT_TRUE:
        return folded in _GIT_TRUE
    number = _git_int(folded)
    return None if number is None else number != 0


def _git_int(value: str) -> "int | None":
    """*value* as ``git_parse_int`` reads it, else None (git refuses it).

    ``strtoimax`` with base 0 (leading whitespace, a sign, ``0x`` hex or a
    leading-zero octal), then an optional ``k`` / ``m`` / ``g`` unit, within ``int``
    range, all case-insensitive. A number with more than 20 significant digits is
    out of that range in any base, so it is never converted.
    """
    text = value.lower().lstrip(" \t\n\v\f\r")
    sign = -1 if text[:1] == "-" else 1
    if text[:1] in ("+", "-"):
        text = text[1:]
    if text[:2] == "0x" and text[2:3] and text[2] in "0123456789abcdef":
        base, digits_at, allowed = 16, 2, "0123456789abcdef"
    else:
        base, digits_at = (8, 0) if text[:1] == "0" else (10, 0)
        allowed = "01234567" if base == 8 else "0123456789"
    end = digits_at
    while end < len(text) and text[end] in allowed:
        end += 1
    digits = text[digits_at:end]
    factor = _GIT_UNITS.get(text[end:])
    if not digits or factor is None or len(digits.lstrip("0")) > 20:
        return None
    number = sign * int(digits, base) * factor
    return number if -(1 << 31) <= number < (1 << 31) else None


#: ``git grep`` short options that take a VALUE (``builtin/grep.c``): a pattern (``-e``), a file
#: (``-f``), a count (``-m``) or a context size (``-A``/``-B``/``-C``). In a cluster the rest
#: of the word is that value, else it is the next word, so either way it is never a pager.
#: Case-sensitive: ``-E`` and ``-F`` are flags that take none.
_GIT_GREP_VALUE_SHORT = frozenset("efmABC")
#: The long options of the same kind. git also accepts a unique prefix of a long
#: name, so a word is matched as a prefix of one of these.
_GIT_GREP_VALUE_LONG = (
    "--regexp",
    "--file",
    "--max-count",
    "--max-depth",
    "--threads",
    "--context",
    "--after-context",
    "--before-context",
)
#: The other ``git grep`` long options that begin ``--o``. git takes a long option's
#: unique prefix only, so a prefix shared with one of these (``--o``) is ambiguous and
#: git refuses the command instead of running a pager.
_GIT_GREP_OPEN_RIVALS = ("--or", "--only-matching")
#: The ``git grep`` flags that decide whether grep reaches its pager, as ``(name, shortest
#: prefix git 2.50.1 takes for it, role)``; ``--no-max-count`` sets the count to 0.
_GIT_GREP_PAGING_FLAGS = (
    ("--quiet", len("--q"), "quiet"),
    ("--no-quiet", len("--no-q"), "no_quiet"),
    ("--cached", len("--ca"), "cached"),
    ("--no-cached", len("--no-ca"), "no_cached"),
    ("--no-max-count", len("--no-m"), "max"),
)
#: What a backslash escapes inside double quotes; before any other it is a literal backslash.
_DOUBLE_QUOTE_ESCAPES = frozenset('$`"\\\n')


def _grep_arg_pager(word: str) -> "tuple[str, str, bool]":
    """How ``git grep`` parses *word*, as submitted: ``(role, value, quiet)``.

    Roles: ``pager`` with the command git would run as its pager (``""`` for a bare ``-O``,
    which asks for the default pager); ``no_pager`` for ``--no-open-files-in-pager`` (or a
    prefix git takes for it, from ``--no-op``), which clears an earlier ``-O``; ``max`` with the
    ``-m`` / ``--max-count`` value (``--no-max-count`` sets it to ``0``) and ``max_next`` when
    that value is the next word; ``no_quiet``, ``cached`` and ``no_cached`` for those flags;
    ``skip_next`` when *word* is another option whose value is the FOLLOWING word (so that word
    is never read as a pager); ``plain`` otherwise. *quiet* is true when *word* sets ``-q`` /
    ``--quiet``. Only ``-O`` / ``--open-files-in-pager`` carry a pager, and always GLUED to the
    option, so a pager is never a separate word. A short cluster is walked one letter at a time,
    the way git's parse-options walks it: ``O`` is the pager only before the first letter that
    takes a value, since everything after that letter is its value. A long name is matched by
    the shortest prefix git 2.50.1 takes for it.
    """
    if word.startswith("--"):
        name, _sep, value = word.partition("=")
        if not _sep and len(name) >= len("--no-op") and "--no-open-files-in-pager".startswith(name):
            return ("no_pager", "", False)
        if (
            len(name) > 2
            and "--open-files-in-pager".startswith(name)
            and not any(rival.startswith(name) for rival in _GIT_GREP_OPEN_RIVALS)
        ):
            return ("pager", value, False)
        if len(name) >= len("--max-c") and "--max-count".startswith(name):
            return ("max", value, False) if _sep else ("max_next", "", False)
        if not _sep:
            for flag, shortest, role in _GIT_GREP_PAGING_FLAGS:
                if len(name) >= shortest and flag.startswith(name):
                    return (role, "0" if role == "max" else "", role == "quiet")
        if not _sep and len(name) > 2 and any(o.startswith(name) for o in _GIT_GREP_VALUE_LONG):
            return ("skip_next", "", False)
        return ("plain", "", False)
    quiet = False
    if word.startswith("-") and len(word) > 1:
        j = 1
        while j < len(word) and word[j].isascii() and word[j].isalnum():
            letter, more = word[j], j + 1 < len(word)
            if letter == "O":
                return ("pager", word[j + 1 :], quiet)
            if letter == "m":
                return ("max", word[j + 1 :], quiet) if more else ("max_next", "", quiet)
            if letter in _GIT_GREP_VALUE_SHORT:
                return ("plain" if more else "skip_next", "", quiet)
            quiet = quiet or letter == "q"
            j += 1
    return ("plain", "", quiet)


#: What a word left unexpanded past the read's room stands for among grep's arguments: one
#: word, or any number of them. No argument bash passes holds a NUL.
_ONE_WORD, _ANY_WORDS = "\0", "\0\0"


def _scan_grep_args(args: "list[str]") -> "tuple[str | None, bool, bool, bool]":
    """What a ``git grep`` does about a pager from its own arguments *args*.

    Returns ``(pager, quiet, stops, cut)``: the ``-O`` value (``None`` with no ``-O``), whether
    ``-q`` is set, whether grep exits before it reaches any pager of its own, and whether a word
    left unexpanded comes before option parsing stops, other than :data:`_ONE_WORD` taken as the
    value of the option before it, which is read so; any other is read as no word. Each argument
    is a word already expanded from any literal array the same line set, so every word is read
    the same way: a value-taking option's value is skipped, so ``-e '-O<cmd>'`` reads
    ``-O<cmd>`` as a pattern, not a pager. The LAST ``-O`` wins, as in git, so
    ``-O<kill> -Ocat`` runs only ``cat``, and a real ``--no-open-files-in-pager`` clears it. The
    last ``-q`` / ``--no-quiet``, ``--cached`` / ``--no-cached`` and max count win too.

    grep stops before its pager (``builtin/grep.c``) when the max count git reads is
    0, when ``--cached`` comes with an ``-O`` (git dies), and when a word starting
    with ``-`` follows the first non-option word before any ``--`` (git dies: an
    option must come before non-option arguments).

    Option parsing stops where git's ``parse-options`` stops for ``git grep``: at
    ``--``, at ``--end-of-options``, and at the first non-option word, a lone ``-``
    included. The bare words ``(`` and ``)`` are options to git (grep's pattern
    grouping, declared without a dash), so parsing goes on past them. A word after
    ``--`` (``git grep -e x -- <file> -O'<cmd>'``) is a path to git, never a pager.
    """
    pager: "str | None" = None
    quiet = cached = dies = False
    count = ""
    pending = ""
    cut = False
    for index, arg in enumerate(args):
        if arg == _ANY_WORDS or (arg == _ONE_WORD and not pending):
            cut = True
            continue
        if pending:
            count = arg if pending == "max_next" else count
            pending = ""
            continue
        if arg in ("(", ")"):
            continue  # grep's dash-less grouping options; git parses on
        if arg in ("-", "--", "--end-of-options") or not arg.startswith("-"):
            if arg != "--":
                rest = args[index + 1 :]
                rest = rest[: rest.index("--")] if "--" in rest else rest
                # After --end-of-options the next word is the first non-option.
                rest = rest[1:] if arg == "--end-of-options" else rest
                dies = any(word.startswith("-") for word in rest)
            break  # git parses no option (so no pager) at or after this word
        role, value, sets_quiet = _grep_arg_pager(arg)
        quiet = (quiet or sets_quiet) and role != "no_quiet"
        if role in ("skip_next", "max_next"):
            pending = role
        elif role in ("pager", "no_pager"):
            pager = value if role == "pager" else None
        elif role == "max":
            count = value
        elif role in ("cached", "no_cached"):
            cached = role == "cached"
    stops = dies or _git_int(count) == 0 or (cached and pager is not None)
    return pager, quiet, stops, cut


def _read_word(
    word: "_shell_commands.ShellWord",
) -> "tuple[str, list[int], tuple[tuple[int, ...], tuple[int, ...]]]":
    """``(text, quoting, (empty, dropped))`` of *word*, read in one walk of the reader's steps.

    *text* is what the shell passes: quotes removed, an escape pair giving the escaped
    character (a backslash-newline nothing; in double quotes a backslash before any other
    character stays), and a quote after an odd run of live ``$`` taking that ``$``, a
    ``$'...'`` body decoded. *quoting* is each character's: 0 unquoted, 1 literal
    (single-quoted, escaped or decoded), 2 double-quoted. *empty* (an empty quoted string,
    which keeps a word) and *dropped* (a removed quote, which ends a variable name) are
    ascending offsets into *text*."""
    steps = word.steps
    chars: "list[str]" = []
    quoting: "list[int]" = []
    empty: "list[int]" = []
    dropped: "list[int]" = []
    run = i = 0  # ``run``: live ``$`` steps just before the step, backslash-newlines skipped
    while i < len(steps):
        step = steps[i]
        i += 1
        dollars = run
        if step.text != "\\\n":  # bash joins the lines before it reads a ``$'``
            run = run + 1 if step.active and step.text == "$" else 0
        if len(step.text) == 2:
            if step.char != "\n":  # a backslash-newline gives nothing
                kept = step.char
                if step.state == 2 and step.char not in _DOUBLE_QUOTE_ESCAPES:
                    kept = step.text
                chars.append(kept)
                quoting.extend([1] * len(kept))
            continue
        if step.char not in "'\"" or not (step.active or step.state == 0):
            chars.append(step.char)
            quoting.append(step.state)
            continue
        if step.active and dollars % 2:  # an odd run leaves a ``$`` that opens this quote
            chars.pop()
            quoting.pop()
        dropped.append(len(quoting))
        if step.active and step.char == "'" and dollars % 2:
            # ``$'...'``: the quote machine marked its body (an escaped quote closes
            # nothing), which bash decodes into one single-quoted value.
            body = i
            while i < len(steps) and steps[i].state != 0:
                i += 1
            decoded = _shell._decode_ansi_c_body("".join(s.text for s in steps[body:i]))
            if not decoded:
                empty.append(len(quoting))
            chars.append(decoded)
            quoting.extend([1] * len(decoded))
            if i < len(steps):
                dropped.append(len(quoting))
                i += 1
            continue
        after = next((steps[k] for k in range(i, len(steps)) if steps[k].text != "\\\n"), None)
        if step.active and after and after.char == step.char and after.state == 0:
            empty.append(len(quoting))
    return "".join(chars), quoting, (tuple(empty), tuple(dropped))


def _continuation(word: "_shell_commands.ShellWord") -> bool:
    """Whether *word* is only backslash-newline pairs, which bash removes."""
    return all(len(step.text) == 2 and step.char == "\n" for step in word.steps)


def _git_config_value(setting: str) -> "tuple[str, bool, str]":
    """``(key folded, has a value, value)`` of one ``key=value`` config setting."""
    key, has_value, value = setting.partition("=")
    return key.lower(), bool(has_value), value


def _is_assignment(word: str) -> bool:
    """True if *word* is a shell ``NAME=value`` / ``NAME+=value`` assignment word."""
    return _assignment_parts(word) is not None


def _assignment_parts(word: str) -> "tuple[str, bool, str] | None":
    """``(name, appends, value)`` of a shell ``NAME=value`` / ``NAME+=value`` word, else None.

    An array opener (``a=(`` / ``a+=(``) arrives as ``a=`` / ``a+=`` with an empty value. A
    subscripted word (``a[3]=x``) gives None; see :func:`_subscript_target`.
    """
    head, has_value, value = word.partition("=")
    if not has_value:
        return None
    appends = head.endswith("+")
    if appends:
        head = head[:-1]
    if not head or not head.isascii() or head[0].isdigit():
        return None
    if not head.replace("_", "a").isalnum():
        return None
    return head, appends, value


def _subscript_target(head: str) -> "tuple[str, int | None] | None":
    """``(name, index)`` of ``name[subscript]`` (an ``unset`` operand, or a write's word
    before its ``=`` / ``+=``), else None. The index is None unless the subscript is a
    plain number (:func:`_plain_index`)."""
    name, bracket, subscript = head.partition("[")
    if not (bracket and subscript.endswith("]")):
        return None
    if not name or not name.isascii() or name[0].isdigit() or not name.replace("_", "a").isalnum():
        return None
    return name, _plain_index(subscript[:-1])


def _plain_index(subscript: str) -> "int | None":
    """The index a plain-number *subscript* names, else None: at most 18 ASCII digits,
    decimal or (with a leading zero, as bash reads it) octal, so it fits bash's 64-bit
    arithmetic and converting it is cheap."""
    if not (0 < len(subscript) <= 18 and subscript.isascii() and subscript.isdigit()):
        return None
    octal = subscript.startswith("0")
    if octal and ("8" in subscript or "9" in subscript):
        return None
    return int(subscript, 8 if octal else 10)


def _name_end(value: str, at: int, quoting: "list[int]", stops: "tuple[int, ...]" = ()) -> int:
    """The end of the shell variable name that starts at *at* (``at`` when none),
    which ends where the quoting changes, or at the first quote character at or after
    *at* that the shell removed (*stops*, ascending offsets in *value*), as bash ends
    it at a quote it removes."""
    first = bisect.bisect_left(stops, at)
    limit = stops[first] if first < len(stops) else len(value)
    end = at
    while (
        end < limit
        and quoting[end] == quoting[at]
        and (value[end] == "_" or (value[end].isascii() and value[end].isalnum()))
    ):
        end += 1
    if end > at and value[at].isdigit():
        return at
    return end


def _stop_at(stops: "tuple[int, ...]", at: int) -> bool:
    """Whether a removed quote sits at *at* (*stops*, ascending offsets)."""
    first = bisect.bisect_left(stops, at)
    return first < len(stops) and stops[first] == at


def _array_refs(
    value: str, quoting: "list[int]", stops: "tuple[int, ...]" = ()
) -> "list[tuple[int, int, str, int | str]]":
    """``(start, end, name, selector)`` of each variable reference in *value* that bash expands:
    ``$a`` and ``${a}`` select element 0, ``${a[N]}`` element N (a plain decimal or octal
    subscript), ``${a[@]}`` / ``${a[*]}`` every element. A reference starts at a ``$`` that is
    not single-quoted or escaped only when the character after it has the ``$``'s quoting and
    no removed quote (*stops*) sits between them, as bash passes ``$\\p`` or ``"$"{a}`` as
    typed; ``$$`` is the process id, so a ``$`` after it starts afresh. One pass."""
    refs: "list[tuple[int, int, str, int | str]]" = []
    i = 0
    while i < len(value):
        if (
            value[i] != "$"
            or quoting[i] == 1
            or i + 1 == len(value)
            or quoting[i + 1] != quoting[i]
            or _stop_at(stops, i + 1)
        ):
            i += 1
            continue
        if value[i + 1] == "$":
            i += 2  # the process id
            continue
        if value[i + 1 : i + 2] != "{":
            end = _name_end(value, i + 1, quoting, stops)
            if end > i + 1:
                refs.append((i, end, value[i + 1 : end], 0))
                i = end
            else:
                i += 1
            continue
        end = _name_end(value, i + 2, quoting, stops)
        name = value[i + 2 : end]
        selector: "int | str" = 0
        if end < len(value) and value[end] == "[":
            close = end + 1
            while close < len(value) and value[close].isascii() and value[close].isalnum():
                close += 1
            subscript = value[end + 1 : close]
            if not subscript and value[close : close + 1] in ("@", "*"):
                subscript = value[close]
                close += 1
            # Any subscript but a plain number is left as typed.
            index = subscript if subscript in ("@", "*") else _plain_index(subscript)
            if index is None or value[close : close + 1] != "]":
                i += 1
                continue
            selector = index
            end = close + 1
        if name and value[end : end + 1] == "}":
            refs.append((i, end + 1, name, selector))
            i = end + 1
        else:
            i += 1
    return refs


def _selection_cost(array: "dict[int, str]", selector: "int | str") -> int:
    """What ``${name[selector]}`` costs from the literal *array*, before it is built: each
    element selected counts its length plus one (see :func:`_selected`)."""
    if selector in ("@", "*"):
        return sum(map(len, array.values())) + len(array)
    return len(array.get(int(selector), "")) + 1


def _selected(
    array: "dict[int, str]", selector: "int | str", state: int
) -> "tuple[list[str], int]":
    """The words reference ``${name[selector]}`` gives from the literal *array* (index to
    value; ``@`` / ``*`` take the values in index order, ``N`` the value at N or ``""``),
    quoted per *state* (0 unquoted, 2 double-quoted, 3 unquoted in an assignment, not
    split), and their cost: each element selected counts its length plus one.

    Unquoted, the elements joined by a space are split at each space, tab and newline,
    so an empty first or last part is a word boundary at that edge of the expansion."""
    if selector in ("@", "*"):
        values = [array[index] for index in sorted(array)]
    else:
        values = [array.get(int(selector), "")]
    cost = _selection_cost(array, selector)
    if state == 0:  # split on the default IFS: space, tab and newline only
        joined = " ".join(values).replace("\t", " ").replace("\n", " ")
        return (joined.split(" ") if joined else []), cost
    if selector == "*":
        return [" ".join(values)], cost
    return values, cost


def _expand_word(
    value: str,
    quoting: "list[int]",
    arrays: "dict[str, dict[int, str]]",
    room: int,
    null: "tuple[int, ...]" = (),
    stops: "tuple[int, ...]" = (),
) -> "tuple[list[str], int] | None":
    """The words bash makes of *value* by expanding the literal array references it
    names, with their cost, or None once that cost would pass *room*.

    An array this read did not see expands as an unset one: ``"$a"`` to one empty
    word, ``"${a[@]}"`` and an unquoted ``$a`` to none. A word with no literal
    character, no non-empty unquoted part and no quoted element (one an unquoted
    expansion's edge boundary leaves empty, say) is dropped, unless an empty quoted
    string sits in the part of *value* it was built from (*null*, ascending offsets in
    *value*), as in bash. A variable name ends at each removed quote (*stops*, see
    :func:`_name_end`).
    The cost is the literal characters plus each selected element's length plus one
    (see :func:`_selected`). None means the expansion is not read (the caller keeps
    the word unexpanded); *room*, what is left of the command's room (see
    :func:`_git_grep_pager_commands`), keeps the read's work within it however often the
    text repeats an array.
    """
    refs = _array_refs(value, quoting, stops)
    if not refs:
        return [value], 0
    words, solid = [""], [False]  # each word, and whether it is kept
    size = 0
    at = 0
    for start, end, name, selector in refs:
        state = quoting[start]
        array = arrays.get(name, {})
        size += start - at + _selection_cost(array, selector)
        if size > room:  # known before the selection is built
            return None
        elements, _cost = _selected(array, selector, state)
        words[-1] += value[at:start]
        first = bisect.bisect_left(null, at)  # the first empty quoted string from *at* on
        solid[-1] = solid[-1] or start > at or (first < len(null) and null[first] <= start)
        for k, part in enumerate(elements):
            if k:  # a new word: after a boundary, or the next quoted element
                words.append("")
                solid.append(False)
            words[-1] += part
            solid[-1] = solid[-1] or bool(part) or state != 0
        at = end
    words[-1] += value[at:]
    solid[-1] = solid[-1] or at < len(value) or (bool(null) and null[-1] >= at)
    kept = [word for word, keep in zip(words, solid) if keep]
    return kept, size + len(value) - at


def _program_walk(tokens: "list[str]", options: "list[str]") -> "Generator[None, None, int | None]":
    """Where :func:`argv_rules._program_index` finds the program in *tokens*, read as the
    caller appends to *tokens* and *options*: it yields while it needs a word past their
    end, and returns that index (``None`` for ``sudo -e``). Its steps are that function's,
    so the caller looks with it only once the walk has found a program, and each word is
    walked once however many words come before the program."""
    i = 0
    while True:
        while i >= len(tokens):
            yield
        token = tokens[i]
        keyword = token in _shell._KEEPS_COMMAND_POSITION and token not in _WRAPPERS
        if not token or ENV_ASSIGNMENT_RE.match(token) or keyword:
            i += 1
            continue
        program = _shell._program_basename(token)
        wrapper = _WRAPPERS.get(program)
        if wrapper is None:
            return i
        value_opts, positionals = wrapper
        i += 1
        while True:
            while i >= len(tokens):
                yield
            if not options[i].startswith("-") or options[i] == "-":
                break
            if options[i] == "--":
                i += 1
                break
            if program == "sudo" and options[i] in ("-e", "--edit"):
                return None
            i += 2 if options[i] in value_opts else 1
        i += positionals


#: What a ``git`` hands the processes of its pagers, as their pager choice reads it:
#: ``GIT_PAGER``, ``PAGER``, the last ``core.pager`` of its ``-c`` settings, the
#: ``pager.grep`` reading (whether to page, and the last command), and whether the
#: process writes into a pager git already started. ``None`` is unset.
_Handed = tuple[str | None, str | None, str | None, bool | None, str | None, bool]
#: What the outermost ``git`` starts from: nothing.
_NOTHING: _Handed = (None, None, None, None, None, False)
#: What a ``--config-env`` of a pager key reads as when its variable is not in that git's
#: environment on the line, so its value is not read: a blank command that starts nothing.
_UNREAD = " "


def _git_grep_invocation_pagers(
    words: "list[tuple[str, list[int], tuple[tuple[int, ...], tuple[int, ...]]]]",
    arrays: "dict[str, dict[int, str]]",
    room: int,
    handed: _Handed = _NOTHING,
) -> "tuple[list[tuple[str, _Handed]] | None, int, bool]":
    """The pager commands one simple command's ``git grep`` can run (``None`` when it is
    no ``git grep``), each with what git hands its process, the *room* left, and whether a
    word past *room* sits at or before the program, among git's options, or where grep
    still reads options (a cut), so that it could change which pager runs.

    Every ``git`` starts from *handed*; its own assignments, leading or after a
    wrapper, and its own ``-c`` settings come after it.

    The words are expanded once each (see :func:`_expand_word`), in order and only as far
    as the read needs them: up to the program, and for a ``git`` up to its subcommand; only
    a ``git grep`` has the rest expanded. An assignment before the command name is kept as
    typed until the program is ``git`` (bash reads it as one before it expands it), then
    expanded into one word, as bash does not split its value; a word that keeps command
    position (``then``, ``!``, ``{``, ``time`` and its ``-p`` / ``--`` ...) does not end
    that run. *room* is what this command's expansions may cost; below zero once one went
    past it. The search for the program costs no room: :func:`_program_walk` walks each word
    once as it is expanded, and the program is looked up when that walk finds one, so no word
    after the program is expanded before the lookup. Past the room, a word with an array
    reference is read as typed, and among grep's arguments as :func:`_scan_grep_args` reads
    a word left unexpanded.
    """
    sub: "list[str]" = []
    unexpanded: "dict[int, str]" = {}  # where in *sub* a word past *room* is kept as typed
    left = [room]
    taken = [0]  # how many of *words* are in *sub*

    def expand(k: int, at: "int | None" = None) -> None:
        """Expand *words[k]* onto *sub*, or into one word at *at* (an assignment kept as typed)."""
        value, quoting, (null, removed) = words[k]
        if at is not None:  # bash does not split an assignment's value: unquoted is then 3
            quoting = [state or 3 for state in quoting]
        past = left[0] < 0 and bool(_array_refs(value, quoting, removed))
        made = None if past else _expand_word(value, quoting, arrays, left[0], null, removed)
        if made is None:  # past the room: this and every later expansion is not built
            left[0] = -1
            refs = _array_refs(value, quoting, removed)  # one word unless split or ``[@]``
            one = all(quoting[s] and selector != "@" for s, _end, _name, selector in refs)
            unexpanded[len(sub) if at is None else at] = _ONE_WORD if one else _ANY_WORDS
            if at is None:
                sub.append(value)
            return
        left[0] -= made[1]
        if at is None:
            sub.extend(made[0])
        else:
            sub[at] = " ".join(made[0])

    def reach(i: "int | None") -> bool:
        """Whether *sub* holds index *i* (every word, for None), expanding the next words."""
        while (i is None or len(sub) <= i) and taken[0] < len(words):
            expand(taken[0])
            taken[0] += 1
        return i is None or i < len(sub)

    prefix = True  # still in the assignments before the command name
    timing: "tuple[str, ...]" = ()  # what bash's ``time`` still takes here: ``-p``, ``--``
    lead = 0  # how many of *sub* are that run's words, one each, as typed
    index = None
    # The program is found on folded words, as a case-insensitive filesystem runs ``GIT`` or
    # ``SUDO``; a wrapper's options are read as typed (``sudo -H``). ``NAME+=value`` assigns
    # as ``NAME=value`` does, so the search steps over it too.
    plain: "list[str]" = []
    walk = _program_walk(plain, sub)
    found = False  # whether the walk has found a program, or knows there is none

    def fold() -> None:
        """Add *sub*'s new words to *plain*, folded."""
        for word in sub[len(plain) :]:
            folded = word.lower()
            plain.append(folded.replace("+=", "=", 1) if _is_assignment(folded) else folded)

    while index is None and taken[0] < len(words):
        value = words[taken[0]][0]
        keeps = value in _shell._KEEPS_COMMAND_POSITION or value in timing
        prefix = prefix and (_is_assignment(value) or keeps)
        if value == "time":
            timing = ("-p", "--")
        else:
            timing = ("--",) if value == "-p" and "-p" in timing else ()
        if prefix:
            lead += 1
            sub.append(value)
            taken[0] += 1
            continue
        size = len(sub)
        # Past the room nothing more is built, so the rest is read in one step.
        reach(size if left[0] >= 0 else None)
        fold()
        if not found and len(sub) > size:
            try:
                next(walk)
            except StopIteration:
                found = True
        if found or taken[0] == len(words):
            # The lookup itself decides; a walk that disagreed with it reads every word first.
            index = _program_index(plain, sub)
            if index is None and found and reach(None):
                fold()
                index = _program_index(plain, sub)
    first = min(unexpanded, default=len(sub))  # every word before it was expanded
    if (
        index is None
        or _strip_win_program_suffix(_shell._program_basename(sub[index].lower())) != "git"
    ):
        return None, left[0], first < len(sub) and (index is None or first <= index)
    for at in range(lead):  # the assignments git runs with
        expand(at, at)
    git_pager, env_pager, core_pager, want, grep_pager, in_use = handed
    i = index + 1
    # Every assignment before ``git`` is in its environment, whether it leads the
    # command or follows ``env`` or ``sudo``. A leading ``NAME+=`` appends to the
    # line's value; after a wrapper it sets a variable named ``NAME+``.
    handed_env = (("GIT_PAGER", git_pager), ("PAGER", env_pager))
    env = {name: value for name, value in handed_env if value is not None}
    for k, word in enumerate(sub[:index]):
        part = _assignment_parts(word)
        if part is not None and not (part[1] and k >= lead):
            name, appends, assigned = part
            before = env.get(name, arrays.get(name, {}).get(0, "")) if appends else ""
            env[name] = before + assigned
    settings: "list[tuple[str, bool]]" = []  # each setting, and whether its value is read
    paging = ""  # the last of -P / --no-pager ("off") and -p / --paginate ("on")
    is_grep = False
    while reach(i):
        token = sub[i]
        if token in _GIT_GLOBAL_EXIT_OPTIONS:  # git runs ``version`` / ``help`` or prints a path
            return None, left[0], min(unexpanded, default=i) < i
        if token in ("-P", "--no-pager", "-p", "--paginate"):
            # ``-P`` makes git set ``GIT_PAGER=cat``; ``-p`` pages whatever ``pager.grep`` says.
            paging = "off" if token in ("-P", "--no-pager") else "on"
        elif token.startswith("--config-env="):
            settings.append((token[len("--config-env=") :], False))
        elif token in _GIT_GLOBAL_VALUE_OPTIONS:
            if reach(i + 1) and token in ("-c", "--config-env"):
                settings.append((sub[i + 1], token == "-c"))
            i += 1  # its value is the next word, never the subcommand or a pager
        elif not token.startswith("-"):
            is_grep = token == "grep"  # a subcommand: ``grep`` or another
            i += 1
            break
        i += 1
    first = min(unexpanded, default=i)  # a word among git's options left unexpanded
    if not is_grep:
        return None, left[0], first < i
    reach(None)  # only a ``git grep`` has the rest of its words read
    # The last core.pager wins, as in git; the last pager.grep sets ``want`` (a boolean, or
    # True for a command) and the last command. A ``--config-env`` key takes the value of
    # the variable it names when this git's environment on the line holds it; otherwise
    # that value is not read, and the key reads as a blank command that starts nothing.
    for setting, read in settings:
        key, has_value, value = _git_config_value(setting)
        if not read and has_value and value in env:
            read, value = True, env[value]
        if key == "core.pager":
            core_pager = value if read else _UNREAD
        elif key == "pager.grep" and not read:
            want, grep_pager = None, _UNREAD
        elif key == "pager.grep":
            # As in git's ``pager_command_config``, a boolean sets ``want``: a prior command stays.
            boolean = _git_bool(value) if has_value else True
            want = boolean is not False
            grep_pager = value if boolean is None else grep_pager
    config = (core_pager, want, grep_pager)  # what this git's children read as theirs
    # git itself starts the pager before grep runs (so -q, a zero max count or an
    # exit cannot stop it) under -p or a true ``want``; a false ``want`` turns grep's
    # paging off. ``pager.grep`` is read only when no -p / -P said otherwise.
    grep_paged, git_pages = paging != "off", paging == "on"
    if paging:
        grep_pager = None
    elif want is not None:
        grep_paged = git_pages = want
    # Writing into its parent's pager, git starts none: only an ``-O`` pager runs.
    git_pages = git_pages and not in_use
    # git's ``git_pager``: the first of GIT_PAGER, a ``pager.grep`` command, core.pager, PAGER.
    default_pager: "str | None"
    if "GIT_PAGER" in env:
        default_pager = env["GIT_PAGER"]
    elif grep_pager is not None:
        default_pager = grep_pager
    elif core_pager is not None:
        default_pager = core_pager
    else:
        default_pager = env.get("PAGER")  # None: git's own default, ``less``
    # git hands its children ``GIT_PAGER=cat`` when it does not page; an ``-O`` pager
    # writes into the pager git started first, when that one is neither empty nor ``cat``.
    child = ("cat" if not grep_paged else env.get("GIT_PAGER"), env.get("PAGER"), *config)
    into_pager = in_use or (git_pages and default_pager not in ("", "cat"))
    args = [unexpanded.get(k, word) for k, word in enumerate(sub[i:], i)]
    last, quiet, stops, cut = _scan_grep_args(args)
    pagers: "dict[tuple[str, _Handed], None]" = {}
    explicit = not stops and last is not None and bool(last.strip())
    if explicit:  # ``-O<cmd>`` is grep's own pager; git may still start one first.
        pagers[(str(last), (*child, into_pager))] = None
    if grep_paged and (
        git_pages or not (explicit or stops or (last is None and (quiet or in_use)))
    ):
        # A bare ``-O`` uses the default pager even under -q; no ``-O`` skips it under -q.
        pagers[(default_pager or "", (*child, in_use))] = None
    return [pair for pair in pagers if pair[0].strip()], left[0], cut or first < i


def _unquoted_probe(text: str) -> str:
    """*text* folded, with quotes, backslashes, line continuations and empty backquote
    pairs dropped as bash drops them (``g''it`` runs ``git``), for the "no ``git``
    here" shortcut, which a text with a ``$`` never takes. Dropping more than bash
    would only lets more texts through to the full read."""
    probe = text.replace("\\\n", "")
    for drop in ("``", "'", '"', "\\"):
        probe = probe.replace(drop, "")
    return probe.lower()


def _git_grep_pager_commands(
    source: str, find: bool = False, handed: _Handed = _NOTHING, marks: "set[str] | None" = None
) -> "list[tuple[str, _Handed]]":
    """The pager commands every ``git grep`` in *source* can run, each with what git hands
    its process, for the kill check; with *find*, one pair once *source* holds a typed
    ``grep`` or a command that is a ``git grep``. Each ``git`` starts from *handed* (see
    :func:`_git_grep_invocation_pagers`). *marks* gets ``"grep"`` once a command is a
    ``git grep`` and ``"cut"`` once one is cut.

    ``git grep`` runs its pager on the matching files, so a pager that kills the
    product is a self-kill no argv position shows. Parsed the way git parses it, one
    invocation at a time and only from what that simple command line itself shows:

    * the last ``-O`` / ``--open-files-in-pager=`` among grep's own arguments;
    * unless paging is off (``-P`` / ``--no-pager``, or a false ``pager.grep``
      without ``-p``), the ``GIT_PAGER=`` / ``PAGER=`` assignments before ``git``,
      the last ``core.pager`` git reads from a ``-c`` on the same command, and the
      last ``pager.grep`` command there without ``-p`` (the last ``pager.grep``
      value decides whether grep pages);
    * none of grep's own when grep exits first or skips it (``-q`` without ``-O``,
      see :func:`_scan_grep_args`), unless git itself pages under ``-p`` or a true
      or command ``pager.grep``.

    Each literal array reference in every word is expanded from the arrays the
    text's earlier commands set (last assignment wins; an element write or unset at a
    plain-number index changes only that element; a list written to one element leaves the
    array as it was, as bash refuses it; a write at any other subscript with no ``=`` in it
    leaves the array unread, an unset at one leaves it as it was). A ``$name`` / ``${name}`` /
    ``${name[N]}`` (a plain number) / ``${name[@]}`` / ``${name[*]}`` reference the
    text does not set expands as an unset one; any other expansion but a substitution is read
    as typed. The words come from the shared reader (:func:`shell_commands.read_commands`) on
    *source* as typed, which drops comments and reads here-document and ``$( ... )``
    bodies apart, and each ``$'...'`` is decoded where bash opens one, after an odd run of
    live ``$`` (:func:`_read_word`), so a quoted ``;`` or ``|`` does not cut one ``git grep``
    in two. Each distinct pair is returned once.
    """
    commands: "dict[tuple[str, _Handed], None]" = {}
    # Every ``$'...'`` the shared pattern matches decoded, for this shortcut only.
    if find and "grep" in _unquoted_probe(_shell._decode_shell_quoted_literals(source)):
        return [("grep", handed)]
    if "$" not in source and "git" not in _unquoted_probe(source):
        return []  # no ``git`` word can be read from it
    arrays: "dict[str, dict[int, str]]" = {}  # each variable: index to value
    opener: "str | None" = None
    at = 0  # the index the open list's next element takes
    # Each command reads within the larger of the text's length and the gate's 20 KiB
    # substitution budget; what all of them read beyond their own words shares four times
    # that, so the work stays linear in the text however often it repeats an array.
    whole = max(len(source), SUBSTITUTION_BUDGET_CHARS)
    shared = 4 * whole
    names_grep: "bool | None" = None  # whether the text can name a ``grep``, probed once
    for command in _shell_commands.read_commands(source, heredocs=True):
        # A word that is only line continuations is no word: bash drops it.
        words = [_read_word(word) for word in command.argv if not _continuation(word)]
        sub = [value for value, _quoting, _offsets in words]
        if opener is not None:
            # The elements of ``name=( ... )``: the reader ends the opener at ``(``,
            # each line of the list at its newline and the list at ``)``.
            arrays[opener].update(enumerate(sub, at))  # in place: a copy per line is quadratic
            at += len(sub)
            opener = opener if command.separator == "\n" else None
            continue
        if sub[:1] == ["unset"] and "-f" not in sub:
            for word in sub[1:]:
                target = _subscript_target(word)
                if target is None:
                    arrays.pop(word, None)  # bash unsets it, so it expands to nothing
                elif target[1] is not None:  # any other subscript leaves the array as it was
                    arrays.get(target[0], {}).pop(target[1], None)
            continue
        parts = [_assignment_parts(word) for word in sub]
        named = [
            (part[0], 0) if part else _subscript_target(word.partition("=")[0].removesuffix("+"))
            for part, word in zip(parts, sub)
            if part or "=" in word
        ]
        writes = [target for target in named if target is not None]
        if sub and len(writes) == len(sub):
            # A command of only assignment words. A scalar writes element 0; a write at a
            # plain-number index changes only that element, a write at any other subscript
            # leaves the array unread, and a list for one element leaves it as it was.
            # ``a=(`` / ``a+=(`` opens a literal list.
            for k, (word, (name, index)) in enumerate(zip(sub, writes)):
                head, _, value = word.partition("=")
                listed = k == len(sub) - 1 and command.separator == "(" and not value
                if listed and parts[k] is not None:
                    opener = name  # ``a+=(`` continues after its last element, ``a=(`` starts empty
                    array = arrays[name] = arrays.get(name, {}) if head.endswith("+") else {}
                    shared -= len(array)  # finding the next index visits every element
                    # Past the room only element 0 is read again (``NAME+=``); ``len`` is 0
                    # only for an empty array, and is the next index of a dense one.
                    at = max(array, default=-1) + 1 if shared >= 0 else len(array)
                elif listed:
                    pass  # bash refuses a list for one element, and the array stays as it was
                elif index is None:
                    arrays.pop(name, None)
                else:
                    array = arrays.setdefault(name, {})
                    array[index] = (array.get(index, "") if head.endswith("+") else "") + value
            continue
        own = sum(len(value) for value in sub)
        room = min(whole, own + max(shared, 0))
        pagers, left, cut = _git_grep_invocation_pagers(words, arrays, room, handed)
        shared -= max(room - max(left, 0) - own, 0)
        if find and pagers is not None:
            return [("grep", handed)]
        # A cut outside a ``git grep`` counts only in a text that can name one.
        if marks is not None and cut and pagers is None and names_grep is None:
            names_grep = "grep" in _unquoted_probe(_shell._decode_shell_quoted_literals(source))
        if marks is not None and cut and (pagers is not None or names_grep):
            marks.add("cut")
        if marks is not None and pagers is not None:
            marks.add("grep")
        for pager in pagers or ():
            commands[pager] = None
    return list(commands)


#: The key, in a gate call's views and in each views it keeps, of the views the pager reads
#: run in, by key: this one for the case-kept walks, :data:`_KILL_VIEWS` for the kill check.
_OWN_VIEWS = object()
_KILL_VIEWS = object()
#: Set in a gate call's views when its pager read is cut short, so the gate's refusal names it.
_CUT_SHORT = object()
#: The refusal of a command whose pager read was cut short, and how to write it so it passes.
_PAGER_UNREAD_REFUSAL = "a git grep pager the check could not read in full"
_PAGER_UNREAD_NOTE = (
    "a git grep whose pager (its -O, GIT_PAGER, PAGER, core.pager or pager.grep) the"
    " self-protection check cannot read in full is refused; write long variable values out,"
    " name the pager directly rather than through another git grep's pager, or run each git"
    " grep as a command of its own"
)


def pager_read_cut_short() -> bool:
    """Whether a ``git grep`` pager read of the current gate call was cut short."""
    views = _CALL_VIEWS.get()
    return views is not None and _CUT_SHORT in views


@contextlib.contextmanager
def _own_views(key: object = _OWN_VIEWS) -> "Iterator[None]":
    """Inside a gate call, the body reads the views *key* names, kept for the rest of the
    call and holding the command as submitted: what it stores stays out of the call's memo,
    and its substitution budget is its own, so it never spends the call's or the other
    views'. Outside a call, or inside those views, nothing changes."""
    views = _CALL_VIEWS.get()
    scopes = {} if views is None else views.setdefault(_OWN_VIEWS, {})
    if views is None or scopes.get(key) is views:
        yield
        return
    own = scopes.get(key)
    if own is None:
        submitted = views.get(_shell._SUBMITTED_KEY)
        own = scopes[key] = {_OWN_VIEWS: scopes, _shell._SUBMITTED_KEY: submitted}
    token = _CALL_VIEWS.set(own)
    try:
        yield
    finally:
        _CALL_VIEWS.reset(token)


#: While a pager read asks its kill check about its pagers: the ``(pager, handed)`` pairs,
#: a set of them, the characters left for nested reads, what the pager asked about now
#: was handed, and the read's marks (see :func:`_git_grep_pager_commands`).
_Pair = tuple[str, _Handed]
_Check = tuple[list[_Pair], set[_Pair], list[int], list[_Handed], set[str]]
_IN_PAGER_CHECK: "ContextVar[_Check | None]"
_IN_PAGER_CHECK = ContextVar("in_git_grep_pager_check", default=None)


def _handed_pagers() -> str:
    """The pager commands handed to the pager the kill check reads now, lower-cased."""
    check = _IN_PAGER_CHECK.get()
    if check is None:
        return ""
    git_pager, env_pager, core_pager, _want, grep_pager, _in_use = check[3][0]
    return "\n".join(v for v in (git_pager, env_pager, core_pager, grep_pager) if v).lower()


def _git_grep_pager_kills(submitted: str, is_kill: "Callable[..., bool]") -> bool:
    """True if a ``git grep`` in *submitted* names a pager *is_kill* reads as a kill.

    *submitted* is the text ``_self_kill_span`` hands it (see there). The shared payload walk
    unwraps a wrapping shell (``bash -c``) as written. A text that is not all lower case is
    walked again with case kept if its lower-cased walk holds a typed ``grep`` or a ``git grep``,
    or it holds a ``\\U`` or two lines that differ only in case once end blanks are dropped
    (lower-cased, ``\\U`` reads fewer hex digits, and a here-document can end at a line that only
    matches its tag lower-cased); each frame of the lower-cased walk is also read as each spelling
    of it the text holds (a word of a frame read as typed, or verbatim) not read already, each
    walked with case kept. Those walks run in the call's :func:`_own_views`, and the kill
    check's reads of the pagers in its ``_own_views(_KILL_VIEWS)``. Each
    ``(pager, handed)`` pair is asked about once, as ``is_kill(pager.lower(), raw_text=pager)``
    with :data:`_IN_PAGER_CHECK` set: a read made then
    charges its text to the characters left (``SUBSTITUTION_BUDGET_CHARS`` to start) and, while
    they cover it, adds its own pairs to that list, each once, every ``git grep`` in that text
    and in a payload it runs starting from what the pager was handed. Such a read answers False.
    Past a bound before a pager is read (a cut word, a text past the characters left, a pager
    asked about again that they cannot cover, the kill check's budget spent, or the walks'
    once a ``git grep`` was read), the outermost read, finding no kill, spends the call's
    substitution budget, so the gate refuses the command, unless the gate's own reads spent
    it first: the gate then gives its own refusal.
    """
    check = _IN_PAGER_CHECK.get()
    marks: "set[str]" = set() if check is None else check[4]
    if check is not None:
        if len(submitted) > check[2][0]:
            marks.add("cut")
            return False
        check[2][0] -= len(submitted)
    frames = _shell._shell_payload_walk(submitted.lower())
    if submitted != submitted.lower():
        lines = {line.strip() for line in submitted.splitlines()}
        wide = "\\U" in submitted or len({line.lower() for line in lines}) < len(lines)
        if not (wide or any(_git_grep_pager_commands(s, find=True) for s, _ in frames)):
            return False
        lowered = frames
        with _own_views():
            frames = _shell._shell_payload_walk(submitted)
        # A payload of a shell named in another case (``BASH``, which a case-insensitive
        # file system runs) is a frame only lowered: read each spelling the text holds of
        # each lowered frame, as a word of a frame read as typed or verbatim, and what that
        # runs, unless that spelling was read already. A place in the lowered text maps
        # back per character, since lowering one (``İ``) can lengthen it.
        folded = submitted.lower()
        starts = list(itertools.accumulate((len(c.lower()) for c in submitted), initial=0))
        typed, done, walked = {s for s, _ in frames}, {""}, set()
        words: "dict[str, set[str]]" = {}
        for _, tokens in frames:
            for word in tokens:
                words.setdefault(word.lower(), set()).add(word)
        with _own_views():
            for s, _ in lowered:
                if s in done:
                    continue
                done.add(s)
                queue, at = sorted(words.get(s, ())), folded.find(s)
                while at >= 0:
                    first = bisect.bisect_right(starts, at) - 1
                    queue.append(submitted[first : bisect.bisect_left(starts, at + len(s))])
                    at = folded.find(s, at + len(s))
                while queue:  # a frame read here can hold a spelling of a frame done
                    spelled = queue.pop()
                    if spelled in typed or spelled in walked:
                        continue
                    walked.add(spelled)
                    for source, tokens in _shell._shell_payload_walk(spelled):
                        if source in typed:
                            continue
                        typed.add(source)
                        frames.append((source, tokens))
                        for word in tokens:
                            words.setdefault(word.lower(), set()).add(word)
                            if word.lower() in done:
                                queue.append(word)
    handed = _NOTHING if check is None else check[3][0]
    found = dict.fromkeys(
        pair for s, _ in frames for pair in _git_grep_pager_commands(s, handed=handed, marks=marks)
    )
    if check is not None:
        check[0].extend(pair for pair in found if pair not in check[1])
        check[1].update(found)
        return False
    pairs = list(found)
    left, now = [SUBSTITUTION_BUDGET_CHARS], [_NOTHING]
    asked: "set[str]" = set()
    token = _IN_PAGER_CHECK.set((pairs, set(pairs), left, now, marks))
    try:  # *pairs* grows while the kill check reads the pagers it holds
        with _own_views(_KILL_VIEWS):
            for pager, given in pairs:
                # A pager asked about before answers differently for what else it was
                # handed only through its nested reads, so only while they can read it.
                if pager in asked and len(pager) > left[0]:
                    marks.add("cut")
                    continue
                asked.add(pager)
                now[0] = given
                if is_kill(pager.lower(), raw_text=pager):
                    return True
            if _call_views.substitution_budget_spent():  # a pager was read in part
                marks.add("cut")
    finally:
        _IN_PAGER_CHECK.reset(token)
    if _call_views.substitution_budget_spent():
        return False  # the gate's own reads spent it first: its refusal and wording stay
    with _own_views():  # a payload its walks did not resolve could hold a ``git grep`` too
        walked_out = _call_views.substitution_budget_spent() and "grep" in marks
    if "cut" in marks or walked_out:  # spent in the call's views, so the gate refuses it
        _call_views.substitution_budget(_OWN_VIEWS)(SUBSTITUTION_BUDGET_CHARS + 1)
        views = _CALL_VIEWS.get()
        if views is not None:
            views[_CUT_SHORT] = True
    return False
