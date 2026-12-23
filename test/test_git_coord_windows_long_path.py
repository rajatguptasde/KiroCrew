"""A Windows task run at a long repo path fails, not in place; real folders, faked git answers."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterator
from unittest.mock import AsyncMock, patch

import pytest
from taskrunner_helpers import _make_mock_sessions
from test_taskrunner_v2_scenarios import _make_provider
from tmpdir_helpers import SHORT_TMP_PREFIX, short_tmp_base

from kiro_crew import git_coord, taskrunner
from kiro_crew.taskrunner import Step, StepStatus, TaskRun, TaskRunner
from kiro_crew.testing.links import make_dir_link
from kiro_crew.testing.wait import FALLBACK_TIMEOUT_SECS

_LIMIT = git_coord.WINDOWS_REPO_PATH_LIMIT


@pytest.fixture(name="tmp_path")
def _short_root() -> Iterator[Path]:  # a deep basetemp would leave no room for the exact lengths
    with tempfile.TemporaryDirectory(prefix=SHORT_TMP_PREFIX, dir=short_tmp_base()) as made:
        yield Path(os.path.realpath(made))
        shutil.rmtree("\\\\?\\" + os.path.abspath(made) if os.name == "nt" else made)  # long leaves


def _units(path: Path) -> int:
    return len(str(path).encode("utf-16-le", "surrogatepass")) // 2  # as the product counts


def _folder_of_length(base: Path, length: int) -> Path:  # a real one, exactly *length* units
    path = Path(os.path.realpath(base))
    assert _units(path) + 2 <= length, path
    while _units(path) < length:
        room = length - _units(path) - 1  # units left for the next name
        take = min(room, 100) - (room == 101)  # never leave one unit, which no name can fill
        path = path / ("d" * take)
    (Path("\\\\?\\" + str(path)) if os.name == "nt" else path).mkdir(parents=True)  # long paths off
    return path


def _git_layout(root: Path) -> Path:  # git's own three, written directly: git itself is faked
    for name in ("objects", "refs"):
        (root / ".git" / name).mkdir(parents=True)
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    return root


def _repo_folder(tmp_path: Path, length: int) -> Path:  # inside a repository rooted above it
    return _folder_of_length(_git_layout(Path(os.path.realpath(tmp_path)) / "repo"), length)


def _run(work_dir: Path, task_id: str = "long_path") -> TaskRun:  # its spec in the test's folder
    spec = str(work_dir / "t.md")
    return TaskRun(spec_path=spec, spec_content="s", task_id=task_id, work_dir=str(work_dir))


_plain_argv = AsyncMock(side_effect=lambda argv, **_k: (list(argv), dict(os.environ), None))


def windows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> pytest.MonkeyPatch:
    monkeypatch.setattr(git_coord.platform_compat, "IS_WINDOWS", True)
    monkeypatch.setattr(git_coord, "sandboxed_spawn_argv_async", _plain_argv)
    top, real = Path(os.path.realpath(tmp_path)), git_coord._holds_a_repository

    def _within(folder: Path) -> bool:
        plain = git_coord.platform_compat.strip_extended_length_prefix(folder)
        return plain.is_relative_to(top) and real(folder)

    monkeypatch.setattr(git_coord, "_holds_a_repository", _within)  # nothing above tmp_path
    return monkeypatch


def _spawn_raises(error: OSError) -> Callable[[pytest.MonkeyPatch], None]:
    spawn = AsyncMock(side_effect=error)
    return lambda mp: mp.setattr(git_coord, "create_subprocess_limited", spawn)


_WINERROR_267 = _spawn_raises(NotADirectoryError(267, "The directory name is invalid"))


def _git_answers_not_a_repo(monkeypatch: pytest.MonkeyPatch, code: int = 128) -> None:  # its no
    exit_code = AsyncMock(return_value=SimpleNamespace(returncode=code))
    monkeypatch.setattr(git_coord, "sandboxed_spawn_argv_async", _plain_argv)
    monkeypatch.setattr(git_coord, "create_subprocess_limited", exit_code)
    monkeypatch.setattr(git_coord, "_read_git_output", AsyncMock())


def _reparse_tag(monkeypatch: pytest.MonkeyPatch, tag: int) -> None:  # Windows' lstat of each
    real = os.lstat

    def _lstat(path: str, **kw: object) -> SimpleNamespace:  # every field kept, tag added
        st, tags = real(path, **kw), {"st_file_attributes": 0x400, "st_reparse_tag": tag}
        return SimpleNamespace(**{k: getattr(st, k) for k in dir(st) if k[:3] == "st_"} | tags)

    monkeypatch.setattr(git_coord.os, "lstat", _lstat)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "length, refuse",
    [(302, _WINERROR_267)] + [(n, _git_answers_not_a_repo) for n in (_LIMIT, 255, 250, 251)],
    ids=["winerror-267", "git-128-at-the-limit", "past-a-stale-.git", "gitdir-file", "cloud-.git"],
)
async def test_a_long_repo_folder_is_refused_with_its_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, length: int, refuse: Callable[..., None]
) -> None:
    work = _repo_folder(tmp_path, length)
    if length == 255:  # an interrupted git init between the folder and its repository
        (work.parent / ".git").mkdir()
    elif length == 250:  # a submodule or linked worktree: a gitdir: file in place, never read
        (work.parent / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    elif length == 251:  # a cloud-files placeholder: a reparse point holding its own data
        _reparse_tag(monkeypatch, 0x9000001A)
    refuse(windows(monkeypatch, tmp_path))
    run = _run(work)
    with pytest.raises(git_coord.WorkspacePathTooLong) as excinfo:
        await git_coord.init_workspace(run)
    assert f"{length} characters" in (message := str(excinfo.value)) and str(work) in message
    assert f"{_LIMIT} characters or more" in message
    assert run.git_enabled is False and run.worktree_path == ""


_IN_PLACE = (
    "one under the limit|one under, extended spelling|no repository above|stale .git"
    "|stale .git HEAD|stale .git HEAD objects/|stale .git HEAD objects/ refs/|linked .git"
    "|junction .git|empty .git file|missing folder|missing git|posix"
).split("|")


@pytest.mark.asyncio
@pytest.mark.parametrize("where", _IN_PLACE)
async def test_these_folders_run_in_place_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    (root := tmp_path / "plain").mkdir()
    if where.startswith("stale"):  # what an interrupted git init can leave; HEAD empty
        (root / ".git").mkdir()
        for name in where.split()[2:]:
            (root / ".git" / name).mkdir() if name.endswith("/") else (root / ".git" / name).touch()
    elif where == "empty .git file":  # git refuses it as a gitdir: file and stops there
        (root / ".git").touch()
    elif where == "linked .git":  # a link inside a repository, a junction on Windows
        make_dir_link(root / ".git", _git_layout(Path(os.path.realpath(tmp_path))) / ".git")
    elif where == "junction .git":  # a name surrogate: a link to another name, never followed
        _reparse_tag(monkeypatch, 0xA0000003) if _git_layout(root) else None
    if where in ("one under the limit", "posix", "missing git", "missing folder"):
        work = _repo_folder(tmp_path, _LIMIT - 1 if where == "one under the limit" else 300)
    elif where == "one under, extended spelling":  # the prefix is not part of the folder's path
        work = Path("\\\\?\\" + str(_repo_folder(tmp_path, _LIMIT - 1)))
        if os.name != "nt":  # POSIX reads the prefix as a folder: an uncounted prefix finds it
            monkeypatch.chdir(tmp_path)
            (Path(os.path.realpath(tmp_path)) / "\\\\?\\").symlink_to("/")
    else:
        work = _folder_of_length(root, 300)
    windows(monkeypatch, tmp_path)
    if where == "posix":  # the Windows check is off: POSIX keeps main's answer
        monkeypatch.setattr(git_coord.platform_compat, "IS_WINDOWS", False)
    _git_answers_not_a_repo(monkeypatch)
    if where == "missing folder":
        work = work / "gone"
        _WINERROR_267(monkeypatch)
    elif where == "missing git":
        _spawn_raises(FileNotFoundError(2, "No such file or directory", "git"))(monkeypatch)
    run = _run(work)
    await git_coord.init_workspace(run)
    assert run.git_enabled is False and run.work_dir == str(work)
    assert run.worktree_path == "" and run.branch_name == ""


@pytest.mark.asyncio
async def test_a_retry_refuses_only_where_a_first_start_would(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    windows(monkeypatch, tmp_path)
    long = _repo_folder(tmp_path / "b", _LIMIT)
    await git_coord.refuse_a_long_repo_path(str(tmp_path / "\udcff"))  # a non-UTF-8 byte, escaped
    with pytest.MonkeyPatch.context() as mp:
        _spawn_raises(OSError(24, "Too many open files"))(mp)  # a short path runs no git
        await git_coord.refuse_a_long_repo_path(str(_repo_folder(tmp_path, _LIMIT - 1)))
        _spawn_raises(FileNotFoundError(2, "No such file or directory", "git"))(mp)
        await git_coord.refuse_a_long_repo_path(str(long))  # no git: in place, as on main
    _git_answers_not_a_repo(monkeypatch)
    with pytest.raises(git_coord.WorkspacePathTooLong):
        await git_coord.refuse_a_long_repo_path(str(long))
    _git_answers_not_a_repo(monkeypatch, 0)  # git reads it: a restart makes its worktree
    await git_coord.refuse_a_long_repo_path(str(long))
    with pytest.raises(git_coord.WorkspacePathTooLong):  # a retry has none to make
        await git_coord.refuse_a_long_repo_path(str(long), no_worktree=True)


# ── The callers fail the run or refuse the restart or retry with the refusal ──

_MESSAGE = "The project folder's path is 300 characters long"
_refuse_workspace = AsyncMock(side_effect=git_coord.WorkspacePathTooLong(_MESSAGE))
_PATHS = "spec|spec-while-the-gateway-stops|spec-with-no-plan|plan|plan-while-the-gateway-stops"
_PATHS += "|restart|retry|retry-once-git-reads-it|restart-with-no-plan|retry-with-no-plan"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _PATHS.split("|"))  # "-with-no-plan": refused before it planned
async def test_a_start_fails_and_a_restart_or_retry_is_refused_with_the_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    (sessions := _make_mock_sessions()).admission_closed = False
    sessions.get_or_create = AsyncMock(return_value=(_make_provider(), True, False))
    tr = TaskRunner(sessions=sessions, auto_test=False, work_dir=tmp_path)
    tr._notify = AsyncMock()  # type: ignore[method-assign]
    monkeypatch.setattr(tr, "_stopping", lambda: path.endswith("stops"))
    step = Step(index=1, title="a", description="d", status=StepStatus.PENDING, result="kept")
    run = _run(tmp_path, "long")
    run.status = "planned" if path.startswith("plan") else "failed"
    tr._runs["long"], run.tasks = run, [] if path.endswith("no-plan") else [step]
    (spec := tmp_path / "spec.md").write_text("# Feature\nBuild it.", encoding="utf-8")
    (progress := tmp_path / "TASK_PROGRESS.md").write_bytes(before := "- ✅ Task 1\n".encode())
    monkeypatch.setattr(git_coord, "init_workspace", _refuse_workspace)
    if path.endswith("git-reads-it"):  # refused for a git error since fixed: no worktree still
        _git_answers_not_a_repo(windows(monkeypatch, tmp_path), 0)
        run.work_dir = str(_repo_folder(tmp_path, _LIMIT))
    elif path in ("spec-with-no-plan", "restart", "retry"):  # the others: a moved, short folder
        monkeypatch.setattr(taskrunner, "refuse_a_long_repo_path", _refuse_workspace)
    with (
        patch.object(TaskRunner, "_execute_tasks", new_callable=AsyncMock) as execute,
        patch.object(TaskRunner, "_watchdog_loop", AsyncMock()),
        patch.object(tr, "_decompose", return_value=[Step(1, "a", "d")]) as decompose,
    ):
        async with asyncio.timeout(FALLBACK_TIMEOUT_SECS):
            if path.startswith("spec"):
                run = await tr.run(spec)
            elif path.startswith("plan"):
                await tr._tasks[await tr.execute_plan("long")]
            else:  # refused before its steps are reset: the person keeps their results
                why = "Start the spec again" if "no-plan" in path else "The project folder's"
                with pytest.raises(ValueError, match=why):
                    retry = "retry" in path
                    await (tr.retry_from_task("long", 1) if retry else tr.execute_plan("long"))
    execute.assert_not_called()
    assert (run.status, step.result, progress.read_bytes()) == ("failed", "kept", before)
    if path.startswith(("spec", "plan")):
        assert run.error == _MESSAGE
        tr._notify.assert_any_await("Error: Task error", _MESSAGE, run=run)
    assert decompose.called is (path in ("spec", "spec-while-the-gateway-stops"))
