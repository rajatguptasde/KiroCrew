"""Attached hosts: a machine the owner already has, reached over SSH, for one app.

What is pinned: an attach records a host on the attach lane for the app it names, inside
its own limit (``max_attached_per_app``), never twice for one destination; it does not
count against ``max_live_per_app`` and has no lifetime; the app lists it, runs pods on it
through the ssh transport and cannot launch on its lane; removing it detaches (each pod
stopped, the shared connection ended, the record removed) and never deletes the machine;
clean deletes the host pods folder alone, only when every pod stopped, never through a
symlink; and an unreachable host is still forgotten, with what may still run there named.

The host is a folder under ``tmp_path`` reached through a fake ``ssh`` (``fake_ssh.py``)
that runs the remote command with the local ``sh``.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fake_pod_lane import FakeHost
from fake_ssh import calls, install

from kiro_crew.apps import hosts_attach as ha
from kiro_crew.apps import hosts_sdk as hosts
from kiro_crew.cloud import attach_engine as ae
from kiro_crew.cloud import launch_job as lj
from kiro_crew.cloud import ssh_pod_transport as st
from kiro_crew.testing.wait import FALLBACK_TIMEOUT_SECS

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the attach lane is POSIX")

APP = "host-app"
OTHER = "other-app"
DEST = "builder@box.example.test"


class _Rows:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def log_api_access(self, **kwargs: Any) -> None:
        self.rows.append(kwargs)


@pytest.fixture()
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setenv("KIROCREW_HOME", str(tmp_path / "crew-home"))
    (tmp_path / "crew-home").mkdir()
    host = FakeHost(tmp_path / "host", tmp_path / "unused.git")
    install(tmp_path / "bin")
    log = tmp_path / "ssh.log"
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ.get('PATH', '/usr/bin:/bin')}")
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    monkeypatch.setenv("FAKE_SSH_HOME", str(host.home))
    monkeypatch.setenv("KIROCREW_POD_BACKEND", "detached")
    monkeypatch.setenv("PYTHONPATH", str(host.site))
    for name in ("FAKE_SSH_FAIL", "FAKE_SSH_FAIL_SHARED", "FAKE_SSH_G"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(st, "control_path", lambda: "/run/fake-attach/%C")
    sink = _Rows()
    monkeypatch.setattr("kiro_crew.sel.sel", lambda: sink)
    monkeypatch.setattr(hosts, "grant_refusal", lambda _app: "")
    limits = SimpleNamespace(
        max_live_per_app=2, lifetime_hours=4, sizes=["light"], max_attached_per_app=2
    )
    monkeypatch.setattr(hosts, "_limits", lambda: limits)
    state = SimpleNamespace(
        owner_id="owner-1",
        cloud_launch_sync=True,
        cloud_launch_store=lj.LaunchJobStore(root=tmp_path / "launch-jobs"),
    )
    yield SimpleNamespace(state=state, host=host, log=log, limits=limits, rows=sink.rows)
    host.stop_all()


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, FALLBACK_TIMEOUT_SECS))


def _attach(world: Any, app: str = APP, dest: str = DEST, port: int = 0) -> Any:
    return _run(
        ha.create(
            world.state, app=app, destination=dest, port=port, label="lab", facts={"user": "u"}
        )
    )


def test_an_attach_records_a_host_on_the_attach_lane_for_the_app(world) -> None:
    job = _attach(world, port=2222)
    fresh = world.state.cloud_launch_store.get(job.id)
    assert fresh.provider_id == ae.ATTACH_PROVISIONER_ID and fresh.launched_by == APP
    assert fresh.profile == DEST and fresh.status == lj.DONE
    assert hosts.host_view(fresh)["steps"] == []
    assert fresh.region == "" and fresh.expires_at == 0 and fresh.instance_id == ""
    assert fresh.attach["port"] == 2222 and fresh.attach["user"] == "u"
    assert ae.attach_port(fresh) == 2222
    sdk = hosts.AppHostsSDK(APP, http_app={"state": world.state})
    assert [h["job_id"] for h in _run(sdk.list())] == [job.id]
    other = hosts.AppHostsSDK(OTHER, http_app={"state": world.state})
    assert _run(other.list()) == []


def test_an_attached_host_view_says_detach_and_its_own_facts(world) -> None:
    job = _attach(world, port=2222)
    facts = {
        "hostname": "box.example",
        "host_key_checked": False,
        "via_proxy": True,
        "preflight": {"ok": True, "driver": "bootstrap", "driver_reason": "no pod verbs"},
    }
    fresh = _run(ha.update_facts(world.state, job.id, facts))
    view = hosts.host_view(fresh)
    assert view["removal"] == "detach"
    attach = view["attach"]
    assert attach["port"] == 2222 and attach["remote_user"] == "u"
    assert attach["hostname"] == "box.example" and attach["via_proxy"] is True
    assert attach["host_key_checked"] is False and attach["attached_at"] > 0
    assert attach["preflight"]["driver"] == "bootstrap"
    assert attach["preflight"]["driver_reason"] == "no pod verbs"
    launched = lj.LaunchJob(id="a" * 12, profile="p", region="r", size_key="light")
    assert hosts.host_view(launched)["removal"] == "delete"
    assert hosts.host_view(launched)["attach"] is False


def test_an_attach_has_its_own_limit_and_never_twice(world) -> None:
    _attach(world)
    with pytest.raises(ha.AttachRefused) as twice:
        _attach(world)
    assert twice.value.code == ha.ALREADY_ATTACHED
    _attach(world, dest="box-two")
    with pytest.raises(ha.AttachRefused) as limit:
        _attach(world, dest="box-three")
    assert limit.value.code == ha.ATTACH_LIMIT_REACHED
    _attach(world, app=OTHER)


def test_no_machine_is_attached_while_the_owners_limits_cannot_be_read(world, monkeypatch) -> None:
    monkeypatch.setattr(hosts, "_limits", lambda: None)
    with pytest.raises(ha.AttachRefused) as unread:
        _attach(world)
    assert unread.value.code == hosts.LIMITS_UNREADABLE
    assert ha.attached_jobs(world.state.cloud_launch_store.list(), APP) == []
    sdk = hosts.AppHostsSDK(APP, http_app={"state": world.state})
    assert _run(sdk.limits())["max_attached_per_app"] == 0


def test_attached_hosts_do_not_count_as_launched_and_have_no_lifetime(world) -> None:
    job = _attach(world)
    sdk = hosts.AppHostsSDK(APP, http_app={"state": world.state})
    limits = _run(sdk.limits())
    assert limits["live"] == 0 and limits["attached"] == 1
    assert limits["max_attached_per_app"] == 2
    assert not hosts.is_live(job, APP)
    assert _run(hosts.expire_hosts(world.state, now=10**12)) == []
    assert not world.state.cloud_launch_store.get(job.id).removed_at


def test_the_lane_is_offered_and_cannot_be_launched(world) -> None:
    sdk = hosts.AppHostsSDK(APP, http_app={"state": world.state})
    assert ae.ATTACH_PROVISIONER_ID in [r["id"] for r in _run(sdk.providers())]
    with pytest.raises(hosts.AppHostRefused) as caught:
        _run(sdk.launch(ae.ATTACH_PROVISIONER_ID, "", "", "light"))
    assert caught.value.code == hosts.ATTACH_ONLY


def test_a_pod_verb_on_an_attached_host_goes_over_ssh(world) -> None:
    job = _attach(world)
    fresh = world.state.cloud_launch_store.get(job.id)
    fresh.app_pods = ["p1"]
    world.state.cloud_launch_store.save(fresh)
    sdk = hosts.AppHostsSDK(APP, http_app={"state": world.state})
    view = _run(sdk.pod(job.id, "status", "p1"))
    assert view["phase"] == "" and view["status"] == "down"
    (argv,) = calls(world.log)
    assert argv[argv.index("--") + 1] == DEST


def _with_pod(world: Any) -> Any:
    job = _attach(world)
    fresh = world.state.cloud_launch_store.get(job.id)
    fresh.app_pods = ["p1"]
    world.state.cloud_launch_store.save(fresh)
    (world.host.home / "kirocrew-host-pods" / "pods" / "p1").mkdir(parents=True)
    return fresh


def test_removing_an_attached_host_detaches_it(world) -> None:
    job = _with_pod(world)
    sdk = hosts.AppHostsSDK(APP, http_app={"state": world.state})
    view = _run(sdk.remove(job.id))
    assert view["removed_at"] > 0
    assert view["pods_stopped"] == ["p1"] and "kirocrew-host-pods" in view["left_behind"]
    assert not (world.host.home / "kirocrew-host-pods" / "pods" / "p1").exists()
    assert (world.host.home / "kirocrew-host-pods").is_dir()
    seen = calls(world.log)
    assert any("-O" in argv and "exit" in argv for argv in seen)


def test_clean_deletes_the_host_pods_folder_and_nothing_else(world) -> None:
    job = _with_pod(world)
    (world.host.home / "keep.txt").write_text("mine\n", encoding="utf-8")
    _updated, info = _run(ha.detach(world.state, job, clean=True))
    assert info["pods_stopped"] == ["p1"] and info["cleaned"] is True
    assert not (world.host.home / "kirocrew-host-pods").exists()
    assert (world.host.home / "keep.txt").read_text(encoding="utf-8") == "mine\n"
    assert info["left_behind"] == "Nothing this product made is left on the host."


def test_clean_refuses_a_symlinked_pods_folder(world, tmp_path) -> None:
    job = _attach(world)
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "precious").write_text("x\n", encoding="utf-8")
    (world.host.home / "kirocrew-host-pods").symlink_to(target)
    _updated, info = _run(ha.detach(world.state, job, clean=True))
    assert info["cleaned"] is False and (target / "precious").exists()


def test_an_unreachable_host_is_still_forgotten_and_says_what_may_run(world, monkeypatch) -> None:
    job = _with_pod(world)
    monkeypatch.setenv("FAKE_SSH_FAIL", "ssh: connect to host box port 22: Connection timed out")
    updated, info = _run(ha.detach(world.state, job, clean=True))
    assert updated.removed_at > 0 and info["pods_left"] == ["p1"] and info["cleaned"] is False
    assert "p1" in info["left_behind"] and "kirocrew pod down" in info["left_behind"]


# ── the preflight ──


def test_the_preflight_reads_the_host_over_ssh_and_names_its_driver(world) -> None:
    job = _attach(world)
    seen = _run(ha.preflight(job))
    assert seen["driver"] == "installed" and "detached runner" in seen["driver_reason"]
    assert seen["platform"] in ("Linux", "Darwin") and seen["runner"] == "detached"
    assert isinstance(seen["missing"], list) and seen["checked_at"] > 0


def test_a_preflight_that_cannot_connect_names_why(world, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_SSH_FAIL", "Host key verification failed.")
    seen = _run(ha.preflight(_attach(world)))
    assert seen["ok"] is False and seen["code"] == st.HOST_KEY_UNKNOWN
    assert "known hosts" in seen["missing"][0]


def test_a_windows_host_is_refused_clearly(world, monkeypatch) -> None:
    from kiro_crew.platform.interfaces_pods import PodRunResult

    class _Windows:
        def run(self, script: str, *, timeout_secs: float) -> PodRunResult:
            return PodRunResult(
                1, "", "'exec' is not recognized as an internal or external command"
            )

    monkeypatch.setattr(
        ae, "engine_for_job", lambda job: SimpleNamespace(pod_transport=lambda **k: _Windows())
    )
    seen = _run(ha.preflight(_attach(world)))
    assert seen["code"] == "platform_unsupported" and "Windows" in seen["missing"][0]


# ── a host that cannot run pods ──


@pytest.mark.parametrize(
    ("preflight", "can"),
    [
        ({"ok": False, "driver": "none", "missing": ["Install Python 3.12 or newer."]}, False),
        ({}, False),
        ({"ok": True, "driver": "bootstrap", "missing": []}, True),
    ],
)
def test_up_is_refused_before_anything_is_sent_when_the_preflight_failed(
    world, preflight, can
) -> None:
    job = _attach(world)
    fresh = _run(ha.update_facts(world.state, job.id, {"preflight": preflight}))
    assert hosts.host_view(fresh)["can_run_pods"] is can
    if can:
        return
    sdk = hosts.AppHostsSDK(APP, http_app={"state": world.state})
    with pytest.raises(hosts.AppHostRefused) as caught:
        _run(sdk.pod(job.id, "up", "p1", checkout="/nowhere", commit="a" * 40))
    assert caught.value.code == "host_cannot_run_pods"
    assert calls(world.log) == [] and world.state.cloud_launch_store.get(job.id).app_pods == []
    if preflight:
        assert "Python 3.12" in str(caught.value)


def test_a_launched_host_with_a_pod_lane_can_run_pods(world) -> None:
    launched = lj.LaunchJob(id="b" * 12, profile="p", region="r", size_key="light")
    launched.provider_id = "aws_ec2"
    assert hosts.host_view(launched)["can_run_pods"] is True


# ── what a detach says is left ──


def test_removing_an_attached_host_answers_what_stays_on_it(world, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_SSH_FAIL", "ssh: connect to host box port 22: Connection timed out")
    job = _attach(world)
    sdk = hosts.AppHostsSDK(APP, http_app={"state": world.state})
    view = _run(sdk.remove(job.id))
    assert view["removal"] == "detach" and view["removed_at"] > 0
    assert view["left_behind"] == ha.NOTHING_MADE
    assert view["pods_stopped"] == [] and view["pods_left"] == [] and view["cleaned"] is False


def test_a_host_never_reached_says_nothing_is_left(world, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_SSH_FAIL", "ssh: connect to host box port 22: Connection timed out")
    job = _attach(world)
    preflight = _run(ha.preflight(job))
    assert preflight["reached"] is False
    fresh = _run(ha.update_facts(world.state, job.id, ha.preflight_facts(preflight)))
    _updated, info = _run(ha.detach(world.state, fresh))
    assert info["left_behind"] == ha.NOTHING_MADE and info["pods_left"] == []


def test_a_host_a_preflight_reached_still_names_the_folder(world, monkeypatch) -> None:
    job = _attach(world)
    preflight = _run(ha.preflight(job))
    assert preflight["reached"] is True
    _run(ha.update_facts(world.state, job.id, ha.preflight_facts(preflight)))
    # A later check that cannot connect does not forget the folder is there.
    monkeypatch.setenv("FAKE_SSH_FAIL", "ssh: connect to host box port 22: Connection timed out")
    later = _run(ha.preflight(job))
    fresh = _run(ha.update_facts(world.state, job.id, ha.preflight_facts(later)))
    assert ha.folder_made(fresh)
    _updated, info = _run(ha.detach(world.state, fresh))
    assert "kirocrew-host-pods stays on the host" in info["left_behind"]


# ── names ──


@pytest.mark.parametrize(
    ("dest", "user", "port", "label"),
    [
        ("box.example.test", "dev", 0, "dev@box.example.test"),
        ("builder@box.example.test", "", 2222, "builder@box.example.test:2222"),
        ("kc-alias", "", 0, "kc-alias"),
    ],
)
def test_an_attached_host_is_named_by_its_destination_and_user(world, dest, user, port, label):
    job = _run(
        ha.create(world.state, app=APP, destination=dest, port=port, label="", facts={"user": user})
    )
    view = hosts.host_view(world.state.cloud_launch_store.get(job.id))
    assert view["label"] == label
    assert view["attach"]["destination"] == dest and view["attach"]["remote_user"] == user


def test_the_owners_own_label_is_kept(world) -> None:
    view = hosts.host_view(_attach(world))
    assert view["label"] == "lab" and view["attach"]["destination"] == DEST
