"""What chat search matches: a message's or title's redacted form, the text the
results show.

``redact`` here is ``platform.redact_via_context``, so the rules an installed
edition adds see the whole text, before a caller cuts an excerpt from it. A text
the edition's rules failed on is withheld whole (:data:`WITHHELD`): the core
rules alone could leave a value in it that only the edition knows.

``redact`` is the costly step of a search that scans transcripts: on real chats it
takes about eight times as long as reading and folding the text, and it almost
never changes anything (one message in 84,000 on a 300-chat sample). The fold
memo cannot hold every chat, so the same text is redacted again on later
searches and after every write to its chat. :func:`shown_text` therefore keeps a
bounded memo keyed by a digest of the text: a text redaction left as it is costs
one digest the next time, and the few that redaction changed keep their
redacted form.

The memo describes one redaction, so it is keyed on what decides the redaction,
the way the display caches are (``dashboard/display_verdicts``): the loaded rule
table (``display_battery.LOADED_DIGEST``) and the owner's on/off setting as
published in this process (``redaction_seams.published_off`` and its publish
count, which moves on every flip, a round trip included), and the hosts and
token-parameter URL prefixes the installed platform context exempts
(:func:`_exemptions`, read as ``redact`` reads them), and the
credential policy the edition added (:func:`_added_policy`). When any of them
changes the memo is emptied, and an answer computed across a change is not
kept. A call where the credential pass stands down for its caller
(``redaction_switch.credential_pass_bypassed``) neither reads nor fills it.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path

from kiro_crew.platform import redact_via_context as redact
from kiro_crew.platform.context import _redact_degrades, current_context, safe_context_call
from kiro_crew.search_fold import fold_text

#: Bytes the digests of texts ``redact`` left unchanged may hold.
CLEAN_MEMO_BYTES = 16 * 1024 * 1024
#: What one digest costs in a ``set``: the int object and its share of the
#: table, measured with tracemalloc on CPython 3.12 (an ``OrderedDict`` entry
#: costs about 117).
CLEAN_ENTRY_BYTES = 64
#: Texts ``redact`` changed, by digest, with their redacted form.
CHANGED_MEMO_MAX = 4_096
#: Total characters in kept redacted forms; oldest dropped first.
CHANGED_MEMO_CHARS = 8 * 1024 * 1024
#: Longer redacted forms are returned in full without being kept.
CHANGED_TEXT_MAX_CHARS = 256 * 1024
#: Shown and matched in place of a text the edition's rules failed on.
WITHHELD = "[REDACTED]"


class _CleanDigests:
    """Digests in two generations of sets, bounded by ``CLEAN_MEMO_BYTES``.

    A set costs about half of what an ``OrderedDict`` does per digest. In place
    of moving each hit to the end, a hit in the older set is copied to the
    newer one, and when the newer one is full the older one is dropped whole.
    So a digest read in each generation survives, and one left unread for two
    generations is dropped. Callers hold ``_lock``.
    """

    __slots__ = ("_new", "_old")

    def __init__(self) -> None:
        self._new: set[int] = set()
        self._old: set[int] = set()

    def __contains__(self, key: int) -> bool:
        if key in self._new:
            return True
        if key in self._old:
            self.add(key)
            return True
        return False

    def add(self, key: int) -> None:
        self._new.add(key)
        if len(self._new) * CLEAN_ENTRY_BYTES * 2 >= CLEAN_MEMO_BYTES:
            self._old = self._new
            self._new = set()

    def __len__(self) -> int:
        return len(self._new) + len(self._old)

    def clear(self) -> None:
        self._new.clear()
        self._old.clear()


_lock = threading.Lock()
_clean = _CleanDigests()
_changed: OrderedDict[int, str] = OrderedDict()
_changed_chars = 0
_memo_epoch: tuple[object, ...] | None = None


#: A per-process key, so no text can be crafted to share another text's digest.
_DIGEST_KEY = os.urandom(16)


def _digest(text: str) -> int:
    raw = hashlib.blake2b(
        text.encode("utf-8", "surrogatepass"), digest_size=8, key=_DIGEST_KEY
    ).digest()
    return int.from_bytes(raw, "big")


def _added_policy() -> object | None:
    """The credential policy the installed edition added, or ``None`` with none added.

    Raises ``PlatformCompositionError`` where ``redact`` does: on a host whose
    edition is not composed.
    """
    from kiro_crew.platform.defaults import DefaultCredentialPolicy

    policy = safe_context_call(lambda: current_context().credentials, fallback=None)
    return None if type(policy) is DefaultCredentialPolicy else policy


def added_rules_digest() -> str | None:
    """What names the rules the installed edition added, the same in every process
    of this install; ``None`` with none added.

    An edition declares no version of its rules, so this covers every file of the
    package its policy comes from, compiled copies left out, and the hosts and URL
    prefixes the policy exempts. Raises ``OSError`` when a file cannot be read: without it a
    stored row cannot be tied to the rules it was written under.
    """
    policy = _added_policy()
    return None if policy is None else f"{_rules_digest(type(policy))}:{_exemptions()}"


def _exemptions() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The hosts and the token-parameter URL prefixes the installed policy exempts."""
    from kiro_crew.security.exfil import _exfil_exempt_hosts
    from kiro_crew.security.redaction import _token_param_exempt_prefixes

    return tuple(sorted(_exfil_exempt_hosts())), _token_param_exempt_prefixes()


@functools.lru_cache(maxsize=8)  # process-cache-ok: the code a class was loaded from
def _rules_digest(policy: type) -> str:
    package = sys.modules.get(policy.__module__.partition(".")[0])
    roots = [Path(p) for p in getattr(package, "__path__", ())]
    file = getattr(package, "__file__", None)
    files = [
        (path.relative_to(root).as_posix(), path)
        for root in roots
        for path in root.rglob("*")
        if "__pycache__" not in path.parts
    ] or ([("", Path(file))] if file else [])
    if not files:
        raise FileNotFoundError(f"no source files for {policy.__module__}")
    h = hashlib.sha256(f"{policy.__module__}.{policy.__qualname__}".encode())
    for name, path in sorted(files):
        if path.is_file():
            data = path.read_bytes()
            h.update(name.encode("utf-8", "surrogatepass") + b"\0%d\0" % len(data) + data)
    return h.hexdigest()


def redaction_epoch() -> tuple[object, ...]:
    """What the memo's answers depend on besides the text itself."""
    from kiro_crew import redaction_seams
    from kiro_crew.dashboard import display_battery

    return (
        display_battery.LOADED_DIGEST,
        redaction_seams.published_off(),
        redaction_seams.generation(),
        _exemptions(),
        _added_policy(),
    )


def _bypassed() -> bool:
    from kiro_crew.security.redaction_switch import credential_pass_bypassed

    return credential_pass_bypassed()


def _redacted(text: str) -> tuple[str, bool]:
    """*text* after ``redact``, and whether it is :data:`WITHHELD` because the
    edition's rules failed and ``redact`` answered with the core rules alone."""
    before = _redact_degrades()
    shown = redact(text)
    if _redact_degrades() != before and _added_policy() is not None:
        return WITHHELD, True
    return shown, False


class RulesFailed(RuntimeError):
    """The edition's rules failed on a text that was about to be stored."""


@contextlib.contextmanager
def rules_must_hold() -> Iterator[None]:
    """Raise :class:`RulesFailed` when a text redacted in the block was withheld.

    For a store: a kept :data:`WITHHELD` would count as the text until the chat
    changes, so the store keeps nothing and its next pass reads the chat again.
    """
    before = _redact_degrades()
    yield
    if _redact_degrades() != before and _added_policy() is not None:
        raise RulesFailed("the edition's redaction rules failed on this text")


def shown_text(text: str) -> str:
    """*text* after ``redact``, from the memo when it was redacted before under
    the same rules and setting."""
    if _bypassed():
        return _redacted(text)[0]
    global _memo_epoch, _changed_chars
    key = _digest(text)
    epoch = redaction_epoch()
    with _lock:
        if epoch != _memo_epoch:
            _clean.clear()
            _changed.clear()
            _changed_chars = 0
            _memo_epoch = epoch
        if key in _clean:
            return text
        found = _changed.get(key)
        if found is not None:
            return found
    shown, failed = _redacted(text)
    if failed:
        return shown
    with _lock:
        # A flip while this text was redacted: the answer is returned, not kept.
        if _memo_epoch != epoch or redaction_epoch() != epoch:
            return shown
        if shown == text:
            _clean.add(key)
        elif len(shown) <= CHANGED_TEXT_MAX_CHARS and key not in _changed:
            _changed[key] = shown
            _changed_chars += len(shown)
            while len(_changed) > CHANGED_MEMO_MAX or _changed_chars > CHANGED_MEMO_CHARS:
                _, dropped = _changed.popitem(last=False)
                _changed_chars -= len(dropped)
    return shown


def shown_title(title: object) -> str:
    """A chat title as search matches it: redacted, the way the results show it."""
    return shown_text(title) if isinstance(title, str) and title else ""


def shown_title_folded(title: object) -> str:
    """:func:`shown_title`, folded by :func:`~kiro_crew.search_fold.fold_text`."""
    return fold_text(shown_title(title))


def on_shown_title(match: Callable[[str], bool]) -> Callable[[str], bool]:
    """*match* applied to a title's redacted form."""
    return lambda title: match(shown_title(title))


__all__ = [
    "RulesFailed",
    "added_rules_digest",
    "on_shown_title",
    "redaction_epoch",
    "rules_must_hold",
    "shown_text",
    "shown_title",
    "shown_title_folded",
]
