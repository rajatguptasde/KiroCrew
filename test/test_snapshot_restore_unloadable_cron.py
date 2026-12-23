"""A restore never installs a cron job the scheduler cannot load while reporting success.

Replace (and merge into a home with no cron store) installs the bundle's `crons.json`
whole, so an entry the loader rejects is refused, by name, before anything moves. Merge
into an existing store imports job by job, so it leaves that entry out and says which. The
dashboard import drops it from the archive's store and reports it, in either mode.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

from snapshot_helpers import unpinnable_argv

from kiro_crew.cron_service.store import _CRONS_FILE, record_load_error
from kiro_crew.portability import _sanitize_imported_crons
from kiro_crew.snapshot import restore_main


def _job(jid: str, name: str, **extra) -> dict:
    return {
        "id": jid,
        "name": name,
        "message": "check the build",
        "schedule": {"kind": "cron", "cron_expr": "0 9 * * *"},
        "enabled": True,
        **extra,
    }


# A schedule written as a bare string: the loader subscripts it and raises TypeError.
BAD = _job("bad1", "broken", schedule="0 9 * * *")
GOOD = _job("ok1", "fine")


def _bundle(tmp_path: Path, jobs: list[dict]) -> Path:
    root = "kirocrew-snapshot-20260101T000000Z"
    manifest = {"version": 4, "purpose": "backup", "components": {"crons": "unresolved"}}
    members = {"MANIFEST.json": json.dumps(manifest), "crons.json": json.dumps({"jobs": jobs})}
    path = tmp_path / "bundle.tar.gz"
    with tarfile.open(str(path), "w:gz") as tar:
        d = tarfile.TarInfo(root)
        d.type = tarfile.DIRTYPE
        d.mode = 0o700
        tar.addfile(d)
        for name, text in members.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(data)
            info.mode = 0o600
            tar.addfile(info, io.BytesIO(data))
    return path


def _restore(bundle: Path, home: Path, monkeypatch, mode: str) -> int:
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("KIROCREW_HOME", str(home))
    return restore_main([str(bundle), "--force", "--mode", mode] + unpinnable_argv())


def _seed_live_store(home: Path) -> bytes:
    store = home / _CRONS_FILE
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({"jobs": [_job("l1", "local")]}))
    return store.read_bytes()


def test_record_load_error_names_why_and_passes_a_good_job():
    assert record_load_error(GOOD) is None
    assert isinstance(record_load_error(BAD), TypeError)
    assert isinstance(record_load_error({}), KeyError)


def test_replace_refuses_an_unloadable_job_and_leaves_the_store(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    before = hashlib.sha256(_seed_live_store(home)).hexdigest()
    assert _restore(_bundle(tmp_path, [GOOD, BAD]), home, monkeypatch, "replace") == 1
    out = capsys.readouterr().out
    assert "cannot load" in out and "jobs[1]" in out and "'bad1'" in out and "'broken'" in out
    assert "Replace complete" not in out
    assert hashlib.sha256((home / _CRONS_FILE).read_bytes()).hexdigest() == before


def test_merge_into_a_home_without_crons_refuses_it(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    assert _restore(_bundle(tmp_path, [BAD]), home, monkeypatch, "merge") == 1
    assert "'broken'" in capsys.readouterr().out
    assert not (home / _CRONS_FILE).exists()


def test_merge_into_a_store_leaves_the_unloadable_job_out(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    _seed_live_store(home)
    nameless = {k: v for k, v in _job("n1", "").items() if k != "name"}
    # Its name is the live job's, but it is unreadable, not a duplicate.
    same_name = _job("bad3", "local", schedule="0 9 * * *")
    jobs = [GOOD, BAD, nameless, same_name, _job("e1", ""), _job("l2", "local")]
    assert _restore(_bundle(tmp_path, jobs), home, monkeypatch, "merge") == 0
    names = {j["name"] for j in json.loads((home / _CRONS_FILE).read_text())["jobs"]}
    assert names == {"local", "fine"}
    out = capsys.readouterr().out
    assert "Left out cron job 'broken' (id='bad1')" in out
    assert "Left out cron job None (id='n1')" in out
    assert "Left out cron job 'local' (id='bad3')" in out
    # The scheduler could load this one, but the merge has no name to import it under.
    assert "Left out cron job '' (id='e1'): it has no name" in out
    assert "Cron jobs imported: 1 (skipped 1 duplicates)" in out


def test_dashboard_import_drops_and_reports_a_job_only_the_loader_rejects(tmp_path):
    store = tmp_path / "crons.json"
    bad = _job("bad2", "bad interval", schedule={"kind": "every", "every_secs": "60"})
    store.write_text(json.dumps({"jobs": [GOOD, bad]}))
    assert _sanitize_imported_crons(store) == (["bad interval"], [], [])
    assert [j["name"] for j in json.loads(store.read_text())["jobs"]] == ["fine"]
