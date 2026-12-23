"""Search redacts with the rules an installed edition adds, before it cuts.

An edition adds rules through the credential policy of its platform context. The
fake one here hides a value by the label beside it, so a rule that reads only a cut
excerpt finds nothing once the cut parts the two. Held: the value is absent from the
keyword excerpt, the meaning excerpt, the chat history tool's excerpt and the stored
index row; the memo and the stored index follow the rules; the index worker process
composes the same rules; and an install with no added rules keeps its rows.
"""

from __future__ import annotations

import base64
import dataclasses
import importlib
import json
import os
import sys
import textwrap
import time
from contextlib import closing
from pathlib import Path

import pytest

from kiro_crew import (
    history_index_worker,
    history_search,
    mcp_core,
    search_shown_text,
    security,
)
from kiro_crew._sqlite_compat import fts5_available, sqlite3
from kiro_crew.config import KiroCrewConfig
from kiro_crew.dashboard import display_battery
from kiro_crew.dashboard.chat_history_cached import cache_entry
from kiro_crew.dashboard.handlers.sessions_parts import message_search
from kiro_crew.history import ConversationLog
from kiro_crew.history_index import loaded_rules_marker
from kiro_crew.history_index_worker import SessionIndexWorkerSupervisor
from kiro_crew.history_search_listing import _catalog_title
from kiro_crew.history_vectors_index import Tokenizer, chunk_session, vector_store_for
from kiro_crew.history_vectors_search import MeaningHit, meaning_snippet
from kiro_crew.mcp_core_parts.history import _extract_history_snippet
from kiro_crew.platform.bootstrap import build_default_context
from kiro_crew.platform.context import PlatformCompositionError, reset_context, set_context
from kiro_crew.platform.defaults import DefaultCredentialPolicy
from kiro_crew.sqlite_uri import read_only_uri
from kiro_crew.testing.synthetic_credentials import SAMPLE_SLACK_BOT_TOKEN
from kiro_crew.testing.wait import FALLBACK_TIMEOUT_SECS, wait_until

needs_fts5 = pytest.mark.skipif(not fts5_available(), reason="SQLite built without FTS5")

KEY = "dashboard_badge"
VALUE = "tulip-orchard-quartz"
#: The label sits further from the word the query finds than any excerpt keeps.
MESSAGE = f"office badge code {' ' * 300}{VALUE} opens the plum door"


def _hide_badge(text: str) -> str:
    """The added rule: whatever follows the label on its line, up to the next space."""
    head, label, tail = text.partition("badge code ")
    if not label:
        return text
    words = tail.split(None, 1)
    return head + label + "[REDACTED-BADGE] " + (words[1] if len(words) > 1 else "")


class _Edition(DefaultCredentialPolicy):
    def redact(self, text: str) -> str:
        return _hide_badge(super().redact(text))


class _Failing(DefaultCredentialPolicy):
    def redact(self, text: str) -> str:
        raise RuntimeError("rule file gone")


def _install(policy: object) -> None:
    base = build_default_context(KiroCrewConfig())
    set_context(dataclasses.replace(base, credentials=policy))


def _write(sessions: Path, text: str = MESSAGE) -> None:
    rows = [
        {"_type": "metadata", "created_at": "2026-11-20T10:00:00+00:00", "title": ""},
        {"role": "user", "content": text, "ts": "2026-11-20T10:00:01+00:00"},
    ]
    path = sessions / f"{KEY}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    old = time.time() - 3600
    os.utime(path, (old, old))


def _backfilled(sessions: Path) -> ConversationLog:
    log = ConversationLog(base_dir=sessions)
    log._catalog_projection.backfill_index(budget_secs=FALLBACK_TIMEOUT_SECS)
    return log


def _stored(log: ConversationLog) -> str | None:
    texts = log._catalog_projection.search_index.iter_raw_texts(KEY, log._path(KEY).stat())
    return None if texts is None else "\n".join(texts)


def test_the_value_is_only_known_to_the_added_rule():
    """The control: the core rules leave it, and so does the added rule on a cut."""
    assert VALUE in security.redact(MESSAGE)
    assert VALUE not in _hide_badge(MESSAGE)
    assert VALUE in _hide_badge(MESSAGE[-60:])


@pytest.mark.parametrize("indexed", [False, pytest.param(True, marks=needs_fts5)])
def test_the_keyword_excerpt_hides_it(tmp_path, indexed):
    _install(_Edition())
    _write(tmp_path)
    log = _backfilled(tmp_path) if indexed else ConversationLog(base_dir=tmp_path)

    (row,) = log.search_sessions("plum")

    assert "plum door" in row["snippet"] and VALUE not in row["snippet"]
    assert log.search_sessions("tulip-orchard") == []
    if indexed:
        stored = _stored(log)
        log._catalog_projection.search_index.close()
        assert stored is not None and "plum door" in stored and VALUE not in stored


def test_the_meaning_excerpt_hides_it(tmp_path):
    _install(_Edition())
    _write(tmp_path)
    log = ConversationLog(base_dir=tmp_path)
    (shown,) = log._iter_message_texts(KEY)

    snippet = meaning_snippet(log, KEY, MeaningHit(KEY, 1.0, 0, len(shown) - 40, len(shown)))

    assert snippet and "plum door" in snippet and VALUE not in snippet


def test_the_chat_history_tools_excerpt_hides_it():
    _install(_Edition())

    snippet = _extract_history_snippet([{"role": "user", "content": MESSAGE}], "plum")

    assert "<<<plum>>> door" in snippet and VALUE not in snippet


def test_the_chat_history_tools_excerpt_is_found_in_the_text_it_shows():
    """The search ranks the redacted text, so a word redaction puts there is a hit."""
    rows = [{"role": "user", "content": f"my token is {SAMPLE_SLACK_BOT_TOKEN}"}]

    assert "<<<REDACTED>>>" in _extract_history_snippet(rows, "redacted")


def test_the_chat_history_tool_withholds_a_title_the_added_rule_failed_on(tmp_path, monkeypatch):
    monkeypatch.setenv("KIROCREW_HOME", str(tmp_path))
    monkeypatch.setenv("KIROCREW_SESSION_KEY", "dashboard:reader")
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    _write(sessions)
    ConversationLog(base_dir=sessions).set_title(KEY, f"badge code {VALUE}")
    _install(_Failing())

    reply = mcp_core._call_tool_inner(
        "search_chat_history", {"query": "redacted", "all_workspaces": True}
    )

    assert f"`{KEY}`" in reply and search_shown_text.WITHHELD in reply and VALUE not in reply


def test_the_chat_history_tools_excerpt_applies_the_core_rules_before_the_cut():
    text = "password: " + "hunter2hunter2" + " " * 200 + "opens the plum door"
    cut = "x" * 130 + "\n  password: " + "k9" * 70 + " plum door"

    assert "hunter2" not in _extract_history_snippet([{"role": "user", "content": text}], "plum")
    assert "k9k9" not in _extract_history_snippet([{"role": "user", "content": cut}], "plum")


@pytest.mark.parametrize("cached", [False, True])
def test_a_title_taken_from_the_first_message_is_redacted_before_its_cut(tmp_path, cached):
    """An untitled chat is listed under the first 80 characters of its first message."""
    start = "x" * 70 + " "
    _write(tmp_path, start + SAMPLE_SLACK_BOT_TOKEN + " plum")
    log = ConversationLog(base_dir=tmp_path)
    if cached:
        log.read_messages(KEY)

    (row,) = log.search_sessions("plum")

    assert row["title"].startswith(start) and "xoxb" not in row["title"]


def test_a_first_message_is_redacted_whole_for_its_title():
    """A credential longer than any fixed head: its end is what the rule needs."""

    def part(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    header = part(b'{"alg":"HS256","typ":"JWT"}')
    claims = part(json.dumps({"sub": "probe", "note": "plain words " * 300}).encode())
    token = f"{header}.{claims}.{part(bytes(range(32)))}"
    assert header not in security.redact(token) and header in security.redact(token[:2000])

    assert header not in _catalog_title(KEY, token + " plum", cut=True)
    kind = "PRIVATE " + "KEY-----"
    pem = f"-----BEGIN {kind}\n" + ("Ab3d" * 16 + "\n") * 60 + f"-----END {kind}"
    assert "Ab3dAb3d" not in _catalog_title(KEY, pem, cut=True)
    assert _catalog_title(KEY, "plum " * 10_000, cut=True) == "plum " * 16
    assert _catalog_title(KEY, "plum " * 20_000, cut=True) == "", "past the bound: no title"


def test_a_chat_with_no_derived_title_is_listed_under_its_key(tmp_path):
    _write(tmp_path, "plum " * 20_000)

    (row,) = ConversationLog(base_dir=tmp_path).list_sessions()

    assert row["title"] == KEY


def test_a_title_in_the_message_search_follows_the_added_rule():
    _install(_Edition())
    rows: list[dict] = [{"title": f"badge code {VALUE} plum"}, {"title": 7}]

    message_search._redacted(rows)

    assert rows[0]["title"] == "badge code [REDACTED-BADGE] plum"
    assert rows[1]["title"] == "", "a title that is no text leaves empty"


def test_the_memo_follows_the_rules_in_force():
    assert VALUE in search_shown_text.shown_text(MESSAGE)
    _install(_Edition())
    assert VALUE not in search_shown_text.shown_text(MESSAGE)
    reset_context()
    assert VALUE in search_shown_text.shown_text(MESSAGE)


def test_a_text_the_added_rule_failed_on_is_withheld_and_not_kept():
    _install(_Failing())
    assert search_shown_text.shown_text(MESSAGE) == search_shown_text.WITHHELD
    assert search_shown_text._digest(MESSAGE) not in search_shown_text._changed
    assert search_shown_text._digest(MESSAGE) not in search_shown_text._clean


def test_with_no_added_rules_the_marker_and_the_text_are_the_core_ones():
    assert search_shown_text.added_rules_digest() is None
    digest = display_battery.LOADED_DIGEST
    assert digest is not None and loaded_rules_marker() == digest.hex()
    secret = f"my token is {SAMPLE_SLACK_BOT_TOKEN}"
    assert security.redact(secret) != secret
    for text in (MESSAGE, secret):
        assert search_shown_text.shown_text(text) == security.redact(text)


@needs_fts5
def test_an_index_written_without_the_added_rules_is_rebuilt_once(tmp_path):
    _write(tmp_path)
    before = _backfilled(tmp_path)
    assert VALUE in (_stored(before) or "")
    before._catalog_projection.search_index.close()

    _install(_Edition())
    after = ConversationLog(base_dir=tmp_path)
    # The first open drops the rows, so a search reads the chat until the rebuild.
    assert _stored(after) is None
    assert VALUE not in after.search_sessions("plum")[0]["snippet"]
    assert after._catalog_projection.backfill_index()["indexed"] == 1
    assert VALUE not in (_stored(after) or "")
    after._catalog_projection.search_index.close()

    again = ConversationLog(base_dir=tmp_path)
    assert again._catalog_projection.backfill_index()["indexed"] == 0
    again._catalog_projection.search_index.close()


# ---------------------------------------------------------------- a real edition package

_POLICY_SOURCE = textwrap.dedent("""
    import dataclasses

    from kiro_crew.platform.bootstrap import build_default_context
    from kiro_crew.platform.defaults import DefaultCredentialPolicy

    from .rules import hide_badge


    class Policy(DefaultCredentialPolicy):
        def redact(self, text):
            return hide_badge(super().redact(text))


    def build(cfg):
        ctx = build_default_context(cfg, profile="enterprise")
        return dataclasses.replace(ctx, credentials=Policy())
    """)
_RULES_SOURCE = textwrap.dedent("""
    def hide_badge(text):
        head, label, tail = text.partition("badge code ")
        if not label:
            return text
        words = tail.split(None, 1)
        return head + label + "[REDACTED-BADGE] " + (words[1] if len(words) > 1 else "")
    """)


@pytest.fixture
def edition(tmp_path, monkeypatch):
    """An importable edition package with an entry point, named per test."""
    name = "fake_edition_" + tmp_path.name.replace("-", "_")
    site = tmp_path / "site"
    package = site / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(_POLICY_SOURCE, encoding="utf-8")
    (package / "rules.py").write_text(_RULES_SOURCE, encoding="utf-8")
    info = site / f"{name}-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(f"[kirocrew.plugins]\nfake = {name}:build\n")
    monkeypatch.syspath_prepend(str(site))
    yield package
    for loaded in [m for m in sys.modules if m.partition(".")[0] == name]:
        del sys.modules[loaded]  # flake-ok: the package this fixture made, named per test


def test_the_marker_names_the_files_of_the_editions_package(edition):
    """A rule can live in any module of the package, not only beside the policy."""

    def marker() -> str:
        search_shown_text._rules_digest.cache_clear()
        return loaded_rules_marker()

    core = marker()
    _install(importlib.import_module(edition.name).Policy())
    first = marker()
    assert first != core
    (edition / "__pycache__").mkdir(exist_ok=True)
    (edition / "__pycache__" / "rules.cpython-399.pyc").write_bytes(b"compiled")
    assert marker() == first
    (edition / "labels.csv").write_text("badge code\n", encoding="utf-8")
    second = marker()
    assert second not in (core, first)
    with open(edition / "rules.py", "a", encoding="utf-8") as handle:
        handle.write("# another rule\n")
    assert marker() not in (core, first, second)


@pytest.mark.parametrize("exempts", ["exempt_exact_hosts", "token_param_exempt_url_prefixes"])
def test_the_marker_and_the_memo_name_what_the_policy_exempts(exempts):
    """A policy can answer other hosts and prefixes from the same files."""
    policy = _Edition()
    setattr(policy, exempts, lambda: frozenset({"https://approve.example.com/auth"}))
    _install(policy)
    before = loaded_rules_marker(), search_shown_text.redaction_epoch()
    setattr(policy, exempts, lambda: frozenset())
    after = loaded_rules_marker(), search_shown_text.redaction_epoch()

    assert before[0] != after[0] and before[1] != after[1]


@needs_fts5
def test_a_chat_the_rules_failed_on_is_not_stored_and_is_read_again(tmp_path):
    _write(tmp_path)
    _install(_Failing())
    log = ConversationLog(base_dir=tmp_path)
    try:
        report = log._catalog_projection.backfill_index()
        assert (report["indexed"], report["remaining"], report["deferred"]) == (0, 0, 1)
        assert _stored(log) is None

        log._catalog_projection.search_index.close()
        _install(_Edition())
        log = ConversationLog(base_dir=tmp_path)
        assert log._catalog_projection.backfill_index()["indexed"] == 1
        assert "plum door" in (_stored(log) or "")
    finally:
        log._catalog_projection.search_index.close()


def test_no_other_store_keeps_a_text_the_rules_failed_on(tmp_path):
    _write(tmp_path)
    _install(_Failing())
    log = ConversationLog(base_dir=tmp_path)
    store = vector_store_for(tmp_path)
    try:
        with pytest.raises(search_shown_text.RulesFailed):
            chunk_session(log, store, KEY, Tokenizer(len, "probe"))
        assert store.indexed_keys() == set()
    finally:
        store.close()
    with pytest.raises(search_shown_text.RulesFailed):
        cache_entry({"role": "user", "content": MESSAGE}, 0)


@needs_fts5
def test_the_index_worker_process_applies_the_added_rules(tmp_path, edition, monkeypatch):
    monkeypatch.setenv("KIROCREW_PROFILE", "enterprise")
    monkeypatch.chdir(tmp_path)  # the child inherits it
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    _write(sessions)
    supervisor = SessionIndexWorkerSupervisor(sessions)
    assert supervisor.start()
    database = sessions / ".index" / "session_index.db"

    def rows() -> list[str]:
        try:
            with closing(sqlite3.connect(read_only_uri(database), uri=True)) as conn:
                return [r[0] for r in conn.execute("SELECT folded FROM session_fts")]
        except sqlite3.OperationalError:
            return []

    try:
        wait_until(lambda: bool(rows()), timeout=FALLBACK_TIMEOUT_SECS)
        (stored,) = rows()
        assert "plum door" in stored and VALUE not in stored
        # This process, with the same edition, vouches for the row the child wrote.
        _install(importlib.import_module(edition.name).Policy())
        log = ConversationLog(base_dir=sessions)
        assert VALUE not in (_stored(log) or VALUE)
        log._catalog_projection.search_index.close()
    finally:
        supervisor.request_stop()
        supervisor.reap()


def test_the_index_worker_writes_nothing_when_the_edition_does_not_compose(tmp_path, monkeypatch):
    def refuse():
        raise PlatformCompositionError("the edition did not compose")

    monkeypatch.setattr("kiro_crew.platform.bootstrap.resolve_context_unbooted", refuse)
    monkeypatch.setattr(history_index_worker.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(history_search, "_INDEX_QUIET_WINDOW_SECS", 0.0)
    _write(tmp_path)

    with pytest.raises(PlatformCompositionError):
        history_index_worker.run_index_worker(str(tmp_path))

    assert not (tmp_path / ".index").exists()
