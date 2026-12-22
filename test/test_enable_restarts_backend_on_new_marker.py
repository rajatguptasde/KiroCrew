"""An enable stops the backend that was spawned while the app held no owner-enable marker.

Such a backend has no ``KIROCREW_GATEWAY_ORIGIN``, so its audit rows are written by its own
process and its signing key is readable. The record says so (``started_without_marker``),
whoever wrote the marker since. The enable route stops that backend, bound to the record it
read, and starts the app again: the new spawn reads the marker. A listener the gateway only
adopted, a backend spawned with the marker, and a gateway with no loopback origin are left
alone, and a refused stop keeps the record tracked.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from apps_routes_coverage_helpers import APP, _install, _make_app, _setup_env

import kiro_crew.apps.backend as backend_mod
import kiro_crew.apps.routes as routes_mod
from kiro_crew.apps.backend_runtime import tracking
from kiro_crew.apps.host_exec_grants import host_exec_granted, revoke_host_exec
from kiro_crew.testing.ids import UNALLOCATABLE_PID

#: What the stop spy was asked to keep tracked on a refusal.
stop_kwargs: list[Any] = []


def _spy_lifecycle(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool, Any]]:
    """Record each backend stop/start: the marker at that moment and the ``_expected`` record."""
    calls: list[tuple[str, bool, Any]] = []
    stop_kwargs.clear()
    # A gateway on the loopback address, so a spawn has an origin to carry.
    monkeypatch.setenv("KIROCREW_BOUND_PORT", "8123")
    monkeypatch.delenv("KIROCREW_BOUND_HOST", raising=False)

    def stop(name: str, *, _expected: Any = None, _retry_if_serving: Any = None) -> bool:
        calls.append(("stop", host_exec_granted(name), _expected))
        stop_kwargs.append(_retry_if_serving)
        return True

    def start(name: str) -> None:
        calls.append(("start", host_exec_granted(name), None))

    monkeypatch.setattr(backend_mod, "stop_app_backend", stop)
    monkeypatch.setattr(routes_mod, "start_app_backend", start)
    return calls


async def _enable(client: TestClient) -> None:
    resp = await client.post(f"/api/apps/{APP}/enable")
    assert resp.status == 200, await resp.text()


async def _re_enable_without_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: Any
) -> list[tuple[str, bool, Any]]:
    """Enable an app, drop its marker, put *record* in the tracking table, enable again."""
    _setup_env(tmp_path, monkeypatch)
    _install(tmp_path)
    calls = _spy_lifecycle(monkeypatch)
    async with TestClient(TestServer(_make_app(dashboard_user="owner"))) as client:
        await _enable(client)
        # An app enabled before the marker existed: enabled on record, no marker.
        revoke_host_exec(APP)
        assert not host_exec_granted(APP)
        if record is not None:
            monkeypatch.setitem(tracking._processes, APP, record)
        calls.clear()

        await _enable(client)
    return calls


@pytest.mark.asyncio
async def test_re_enable_that_mints_the_marker_stops_the_backend_then_starts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = tracking.AppProcess(
        app_name=APP,
        port=4321,
        proc=SimpleNamespace(pid=UNALLOCATABLE_PID),  # type: ignore[arg-type]
        started_without_marker=True,
    )
    calls = await _re_enable_without_marker(tmp_path, monkeypatch, record)

    # Stopped bound to the record read, then started with the marker already in place.
    assert [(kind, marker) for kind, marker, _ in calls] == [("stop", True), ("start", True)]
    assert calls[0][2] is record
    assert stop_kwargs and stop_kwargs[0]  # a health path: a refused stop keeps the record


@pytest.mark.asyncio
async def test_a_backend_spawned_with_the_marker_is_not_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_env(tmp_path, monkeypatch)
    _install(tmp_path)
    calls = _spy_lifecycle(monkeypatch)
    async with TestClient(TestServer(_make_app(dashboard_user="owner"))) as client:
        await _enable(client)
        assert host_exec_granted(APP)
        spawned_with_marker = tracking.AppProcess(
            app_name=APP,
            port=4321,
            proc=SimpleNamespace(pid=UNALLOCATABLE_PID),  # type: ignore[arg-type]
            started_without_marker=False,
        )
        monkeypatch.setitem(tracking._processes, APP, spawned_with_marker)
        calls.clear()

        await _enable(client)

    assert [kind for kind, _marker, _ in calls] == ["start"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "record",
    [
        None,
        tracking.AppProcess(
            app_name=APP, port=4321, proc=None, adopted_pids=[4242], started_without_marker=True
        ),
        tracking.AppProcess(app_name=APP, starting=True, started_without_marker=True),
    ],
    ids=["no-record", "adopted-listener", "still-starting"],
)
async def test_a_backend_the_gateway_did_not_start_is_left_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: Any
) -> None:
    calls = await _re_enable_without_marker(tmp_path, monkeypatch, record)

    assert [kind for kind, _marker, _ in calls] == ["start"]


@pytest.mark.asyncio
async def test_no_gateway_origin_means_nothing_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gateway bound to a specific interface gives no origin: a stop would buy nothing."""
    record = tracking.AppProcess(
        app_name=APP,
        port=4321,
        proc=SimpleNamespace(pid=UNALLOCATABLE_PID),  # type: ignore[arg-type]
        started_without_marker=True,
    )
    _setup_env(tmp_path, monkeypatch)
    _install(tmp_path)
    calls = _spy_lifecycle(monkeypatch)
    monkeypatch.setenv("KIROCREW_BOUND_HOST", "10.0.0.5")
    async with TestClient(TestServer(_make_app(dashboard_user="owner"))) as client:
        await _enable(client)
        revoke_host_exec(APP)
        monkeypatch.setitem(tracking._processes, APP, record)
        calls.clear()

        await _enable(client)

    assert [kind for kind, _marker, _ in calls] == ["start"]


@pytest.mark.asyncio
async def test_a_marker_written_by_the_grant_card_still_gets_the_backend_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The marker stands before this enable (the owner's yes on the card wrote it)."""
    from kiro_crew.apps.host_exec_grants import grant_host_exec

    _setup_env(tmp_path, monkeypatch)
    _install(tmp_path)
    calls = _spy_lifecycle(monkeypatch)
    async with TestClient(TestServer(_make_app(dashboard_user="owner"))) as client:
        await _enable(client)
        revoke_host_exec(APP)
        record = tracking.AppProcess(
            app_name=APP,
            port=4321,
            proc=SimpleNamespace(pid=UNALLOCATABLE_PID),  # type: ignore[arg-type]
            started_without_marker=True,
        )
        monkeypatch.setitem(tracking._processes, APP, record)
        assert grant_host_exec(APP)  # the card's write: no restart of its own here
        assert host_exec_granted(APP)
        calls.clear()

        await _enable(client)

    assert [kind for kind, _marker, _ in calls] == ["stop", "start"]
    assert calls[0][2] is record


def _restart_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: Any, *, stops: bool = True
) -> list[tuple[str, Any]]:
    """A granted app whose tracked backend is *record*; the stop and start are spied."""
    from kiro_crew.apps.host_exec_grants import grant_host_exec

    _setup_env(tmp_path, monkeypatch)
    _install(tmp_path)
    monkeypatch.setenv("KIROCREW_BOUND_PORT", "8123")
    monkeypatch.delenv("KIROCREW_BOUND_HOST", raising=False)
    assert grant_host_exec(APP)
    monkeypatch.setitem(tracking._processes, APP, record)
    calls: list[tuple[str, Any]] = []

    def stop(name: str, *, _expected: Any = None, _retry_if_serving: Any = None) -> bool:
        calls.append(("stop", _expected))
        return stops

    monkeypatch.setattr(backend_mod, "stop_app_backend", stop)
    monkeypatch.setattr(
        backend_mod, "start_app_backend", lambda name: calls.append(("start", None))
    )
    return calls


def _flagged() -> tracking.AppProcess:
    return tracking.AppProcess(
        app_name=APP,
        port=4321,
        proc=SimpleNamespace(pid=UNALLOCATABLE_PID),  # type: ignore[arg-type]
        started_without_marker=True,
    )


def test_the_card_restart_stops_the_flagged_backend_bound_to_its_record_then_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kiro_crew.apps.host_exec_grants import restart_backend_that_predates_marker

    record = _flagged()
    calls = _restart_setup(tmp_path, monkeypatch, record)

    restart_backend_that_predates_marker(APP)

    assert [kind for kind, _ in calls] == ["stop", "start"]
    assert calls[0][1] is record


def test_a_refused_stop_starts_nothing_beside_the_running_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kiro_crew.apps.host_exec_grants import restart_backend_that_predates_marker

    calls = _restart_setup(tmp_path, monkeypatch, _flagged(), stops=False)

    restart_backend_that_predates_marker(APP)

    assert [kind for kind, _ in calls] == ["stop"]


@pytest.mark.parametrize(
    "record",
    [
        tracking.AppProcess(
            app_name=APP, port=4321, proc=None, adopted_pids=[4242], started_without_marker=True
        ),
        tracking.AppProcess(app_name=APP, starting=True, started_without_marker=True),
        tracking.AppProcess(
            app_name=APP,
            port=4321,
            proc=SimpleNamespace(pid=UNALLOCATABLE_PID),  # type: ignore[arg-type]
            started_without_marker=False,
        ),
    ],
    ids=["adopted-listener", "still-starting", "spawned-with-marker"],
)
def test_a_backend_that_needs_no_replacing_is_left_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: Any
) -> None:
    from kiro_crew.apps.host_exec_grants import restart_backend_that_predates_marker

    calls = _restart_setup(tmp_path, monkeypatch, record)

    restart_backend_that_predates_marker(APP)

    assert calls == []
