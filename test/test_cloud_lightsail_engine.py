"""The ``aws_lightsail`` engine (``cloud/lightsail_engine.py``) against a strict fake AWS.

The fake (``lightsail_fake_aws``) authorizes every call against the launcher policy the
product prints and refuses what the service refused on a real machine. Pinned: a launch
runs its phases in order; the ports are closed as soon as Lightsail allows it and the
window is written down; the online wait sends only the activation filter; the host must
prove it is this launch's; a gateway restart after any sub-phase ends in ``done`` or in a
named failure, never in a deleted healthy host; a checkout gateway ships its own source and
the host reads only its own object; removal deletes the instance, its nodes and its
activation; and the activation code reaches no argv and no error text.
"""

from __future__ import annotations

import contextlib
import copy
from types import SimpleNamespace
from typing import Any

import pytest
from lightsail_fake_aws import (
    ACCOUNT,
    MIXED_FILTERS,
    ROLE_ID,
    Crash,
    Host,
    World,
    allowed,
)
from lightsail_fake_aws import run_aws as fake_run_aws
from lightsail_fake_aws import (
    wildcard,
)

from kiro_crew.cloud import iam_lightsail, lightsail_engine
from kiro_crew.cloud.aws import AWSError
from kiro_crew.cloud.launch_job_model import LaneState

TAG = "kc-abc123"
REGION = "us-east-1"


@contextlib.contextmanager
def _staging(tmp_path):
    folder = tmp_path / "stage"
    folder.mkdir(exist_ok=True)
    (folder / "user-data.sh").unlink(missing_ok=True)
    yield str(folder)


@pytest.fixture()
def world(monkeypatch):
    def reach(profile, region, *, service_reads=True):
        assert service_reads is False, "the lane's policy grants no EC2 or CloudFormation read"
        return {"reachable": True, "account": ACCOUNT, "denied_reads": []}

    monkeypatch.setattr("kiro_crew.cloud.iam.reachability_check", reach)
    return World()


def _notes() -> LaneState:
    return LaneState(SimpleNamespace(lane_state={}), lambda: None)


def _engine(world: World, tmp_path, host: Host | None = None, *, ship: bool = False) -> Any:
    return lightsail_engine.LightsailLaunchEngine(
        call=world,
        run=host or Host(world),
        sleep=world.sleep,
        clock=world.clock,
        resolve_ref=lambda: "v1.2.3",
        staging=lambda: _staging(tmp_path),
        ship_source=lambda: ship,
        upload=world.upload,
        delete=world.delete,
    )


def _launch(world: World, tmp_path, host: Host | None = None, notes=None, **kw) -> str:
    engine = _engine(world, tmp_path, host, ship=kw.pop("ship", False))
    engine.preflight("p", REGION, launched_by="dev-fleet")
    return engine.provision(
        tag=TAG, size_key="light", profile="p", region=REGION, lane_state=notes, **kw
    )


# ── the printed policy ──


def _without(sid: str) -> dict:
    doc = copy.deepcopy(iam_lightsail.launcher_policy_document())
    doc["Statement"] = [s for s in doc["Statement"] if s["Sid"] != sid]
    return doc


def test_a_tagged_create_needs_the_printed_tag_grant(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "kiro_crew.cloud.iam.reachability_check",
        lambda p, r, service_reads=True: {"reachable": True, "account": ACCOUNT},
    )
    without = World(policy=_without("LightsailTagOnCreate"))
    with pytest.raises(AWSError, match="lightsail:TagResource") as got:
        _launch(without, tmp_path)
    assert got.value.created_nothing is True
    assert "lightsail create-instances" in without.ops() and not without.instances
    printed = World()
    assert _launch(printed, tmp_path) and TAG in printed.instances


def test_the_tag_grant_takes_only_the_lanes_two_keys() -> None:
    doc = iam_lightsail.launcher_policy_document()
    arn = "arn:aws:lightsail:us-east-1:000000000000:Instance/*"
    ours = {
        "aws:RequestTag/kirocrew:managed": "true",
        "aws:RequestTag/kirocrew:launch": TAG,
        "aws:TagKeys": ["kirocrew:managed", "kirocrew:launch"],
    }
    assert allowed(doc, "lightsail:TagResource", arn, ours)
    other = {**ours, "aws:RequestTag/owner": "x", "aws:TagKeys": [*ours["aws:TagKeys"], "owner"]}
    assert not allowed(doc, "lightsail:TagResource", arn, other)
    assert not allowed(doc, "lightsail:CreateInstances", "*", other)
    untagged = {"aws:TagKeys": ["owner"], "aws:RequestTag/owner": "x"}
    assert not allowed(doc, "lightsail:TagResource", arn, untagged)


def test_a_create_the_deny_refuses_names_the_deny_and_creates_nothing(
    tmp_path, monkeypatch
) -> None:
    """If the service ever names the new instance at create, the printed Deny refuses the
    launch; the owner reads that a Deny statement refused it, not "grant" what they hold."""
    from kiro_crew.cloud import aws

    monkeypatch.setattr(
        "kiro_crew.cloud.iam.reachability_check",
        lambda p, r, service_reads=True: {"reachable": True, "account": ACCOUNT},
    )
    world = World()
    world.create_names_instance = True
    monkeypatch.setattr(aws, "run_aws", fake_run_aws(world))
    engine = _engine(world, tmp_path)
    engine._call = None  # the real checked_json, which writes the owner's text
    engine.preflight("p", REGION, launched_by="dev-fleet")
    with pytest.raises(AWSError) as got:
        engine.provision(tag=TAG, size_key="light", profile="p", region=REGION, lane_state=None)
    text = got.value.summary
    assert "a Deny statement refused `lightsail:TagResource`" in text
    assert '"with an explicit deny in an identity-based policy"' in text
    assert "grant `lightsail:TagResource`" not in str(got.value)
    assert got.value.created_nothing is True and not world.instances


def test_the_deny_names_an_instance_by_its_id_and_never_the_create_time_literal() -> None:
    """The pattern itself: two or more characters after the slash."""
    pattern = wildcard(iam_lightsail.LIGHTSAIL_NAMED_INSTANCE_ARN)
    base = "arn:aws:lightsail:us-east-1:000000000000:Instance/"
    assert not pattern.match(base + "*"), "the create-time check names the literal Instance/*"
    # No real instance id is one character long; the pattern leaves that case to the Allow.
    assert not pattern.match(base + "x")
    assert pattern.match(base + "5f0c2a7e-0001-4000-8000-000000000000")


def _tag_call(world: World, name: str, *pairs: str) -> Any:
    tags = [f"key={k},value={v}" for k, v in (p.split("=", 1) for p in pairs)]
    return world(
        ["lightsail", "tag-resource", "--resource-name", name, "--tags", *tags], "p", REGION
    )


def test_a_later_tag_of_an_instance_the_lane_did_not_make_is_denied(world) -> None:
    world.add_instance("by-hand", {"Project": "x"})
    with pytest.raises(AWSError, match="with an explicit deny") as got:
        _tag_call(world, "by-hand", "kirocrew:managed=true")
    assert "lightsail:TagResource" in got.value.stderr
    assert "kirocrew:managed" not in world.instances["by-hand"].tags


def test_a_later_tag_of_an_untagged_instance_is_denied(world) -> None:
    world.add_instance("bare")
    with pytest.raises(AWSError, match="with an explicit deny"):
        _tag_call(world, "bare", "kirocrew:managed=true")


def test_a_later_tag_of_an_instance_the_lane_made_is_denied_too(world, tmp_path) -> None:
    _launch(world, tmp_path)
    with pytest.raises(AWSError, match="with an explicit deny"):
        _tag_call(world, TAG, "kirocrew:managed=true", f"kirocrew:launch={TAG}")


def test_after_a_denied_tag_the_instance_cannot_be_deleted_or_opened(world) -> None:
    world.add_instance("by-hand", {"Project": "x"})
    with pytest.raises(AWSError):
        _tag_call(world, "by-hand", "kirocrew:managed=true")
    world.now += 60  # well past the tens of seconds the service took to honour a tag
    for args in (
        ["lightsail", "delete-instance", "--instance-name", "by-hand"],
        [
            "lightsail",
            "put-instance-public-ports",
            "--instance-name",
            "by-hand",
            "--port-infos",
            "[]",
        ],
    ):
        with pytest.raises(AWSError, match="no identity-based policy allows"):
            world(args, "p", REGION)
    assert "by-hand" in world.instances


def test_every_call_of_a_launch_and_a_removal_passes_the_printed_policy(world, tmp_path) -> None:
    host = Host(world)
    _launch(world, tmp_path, host, ship=True)
    engine = _engine(world, tmp_path, host)
    engine.register(instance_id=world.nodes[0]["InstanceId"], tag=TAG, profile="p", region=REGION)
    assert engine.teardown(tag=TAG, profile="p", region=REGION) is True
    assert world.instances == {} and world.nodes == [] and world.activations == {}


# ── the phases ──


def test_a_launch_runs_its_phases_in_order_and_answers_the_node(world, tmp_path) -> None:
    seen: list[str] = []
    host = Host(world)
    notes = _notes()
    node = _launch(world, tmp_path, host, notes=notes, on_progress=seen.append)
    assert node == world.nodes[0]["InstanceId"]
    ops = world.ops()
    order = [
        "ssm create-activation",
        "lightsail create-instances",
        "lightsail put-instance-public-ports",
        "lightsail get-instance-state",
        "ssm describe-instance-information",
        "ssm describe-activations",
        "ssm delete-activation",
    ]
    assert [ops.index(o) for o in order] == sorted(ops.index(o) for o in order)
    assert world.instances[TAG].ports == [] and world.activations == {}
    assert len(host.scripts) == 2 and host.install_starts == 1
    assert seen[0] == "Creating the activation" and seen[-1].startswith("Installing")
    assert notes.get("node") == node and notes.get("installed") is True


def test_the_activation_code_reaches_no_argv(world, tmp_path) -> None:
    _launch(world, tmp_path)
    code = "Zk9vQmFyQmF6UXV4MTIzNDU2Nzg5MA=="
    assert all(code not in " ".join(a) for a in world.argv)
    create = next(a for a in world.argv if a[:2] == ["lightsail", "create-instances"])
    assert create[create.index("--user-data") + 1].startswith("file://")
    assert (tmp_path / "stage" / "user-data.sh").stat().st_mode & 0o777 == 0o600


def test_the_online_wait_sends_the_activation_filter_alone(world, tmp_path) -> None:
    _launch(world, tmp_path)
    reads = [a for a in world.argv if a[:2] == ["ssm", "describe-instance-information"]]
    filters = reads[0][reads[0].index("--filters") + 1 :]
    assert filters == [f"Key=ActivationIds,Values={next(iter(_acts(world)))}"]


def _acts(world: World) -> list[str]:
    return [
        a[a.index("--activation-id") + 1]
        for a in world.argv
        if a[:2] == ["ssm", "delete-activation"]
    ]


def test_the_fake_refuses_a_tag_filter_next_to_another(world) -> None:
    with pytest.raises(AWSError) as got:
        world(
            [
                "ssm",
                "describe-instance-information",
                "--filters",
                "Key=ActivationIds,Values=a",
                "Key=tag:kirocrew:launch,Values=kc-x",
            ],
            "p",
            REGION,
            action="ssm:DescribeInstanceInformation",
        )
    assert got.value.stderr == MIXED_FILTERS


# ── ports ──


def test_the_ports_are_closed_the_second_lightsail_allows_it(world, tmp_path) -> None:
    notes = _notes()
    _launch(world, tmp_path, notes=notes)
    tries = world.ops().count("lightsail put-instance-public-ports")
    assert tries >= 12, "the close is tried every second while the instance is pending"
    secs = notes.get("ports_open_secs")
    assert secs == 12, secs
    assert "open for 12 s" in notes.get("note")


def test_ports_that_cannot_be_closed_in_time_fail_the_launch(world, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("lightsail_fake_aws.PENDING_SECS", 10_000.0)
    with pytest.raises(AWSError, match="phase_timed_out: .*public ports"):
        _launch(world, tmp_path)
    assert TAG in world.instances, "left for the launch's rollback, which deletes it"
    assert _engine(world, tmp_path).teardown(tag=TAG, profile="p", region=REGION) is True
    assert world.instances == {}


# ── nothing created ──


def test_an_owner_launch_is_refused_before_anything(world, tmp_path) -> None:
    with pytest.raises(AWSError, match="lightsail_apps_only") as got:
        _engine(world, tmp_path).preflight("p", REGION)
    assert getattr(got.value, "created_nothing", False) is True
    assert world.argv == []


def test_a_missing_or_widened_node_role_fails_preflight(world, tmp_path) -> None:
    world.role_present = False
    with pytest.raises(AWSError, match="node_role_missing") as got:
        _engine(world, tmp_path).preflight("p", REGION, launched_by="app")
    assert got.value.created_nothing is True
    world.role_present = True
    world.attached = [{"PolicyName": "AdministratorAccess"}]
    with pytest.raises(AWSError, match="node_role_mismatch"):
        _engine(world, tmp_path).preflight("p", REGION, launched_by="app")


def test_a_size_this_lane_does_not_offer_creates_nothing(world, tmp_path) -> None:
    with pytest.raises(AWSError, match="size_not_offered") as got:
        _engine(world, tmp_path).provision(tag=TAG, size_key="t4g.nano", profile="p", region=REGION)
    assert got.value.created_nothing is True


def test_a_create_that_timed_out_is_not_proof_of_nothing(world, tmp_path) -> None:
    world.fail[("lightsail", "create-instances")] = AWSError("timed out", stderr="")
    with pytest.raises(AWSError) as got:
        _launch(world, tmp_path)
    assert getattr(got.value, "created_nothing", False) is False


# ── identity ──


def test_a_second_registration_fails_the_identity_check(world, tmp_path) -> None:
    world.foreign_node = True
    with pytest.raises(AWSError, match="host_identity_mismatch"):
        _launch(world, tmp_path)
    assert world.activations == {}, "the activation is deleted even when the check fails"


def test_a_row_of_another_activation_is_not_this_launchs(world, tmp_path, monkeypatch) -> None:
    real = world._ssm_describe_instance_information

    def other(args):
        answer = real(args)
        for row in answer["InstanceInformationList"]:
            row["ActivationId"] = "ffffffff-0000-0000-0000-000000000000"
        return answer

    monkeypatch.setattr(world, "_ssm_describe_instance_information", other)
    with pytest.raises(AWSError, match="host_identity_mismatch"):
        _launch(world, tmp_path)


def test_a_node_that_is_not_this_instance_fails_the_identity_check(world, tmp_path) -> None:
    host = Host(world)
    host_call = host.__call__

    def lying(node, script, profile, region, **kw):
        if "meta-data/instance-id" in script:
            return SimpleNamespace(stdout="i-0fffffffffffffff0\n", stderr="", exit_code=0)
        return host_call(node, script, profile, region, **kw)

    with pytest.raises(AWSError, match="host_identity_mismatch"):
        _launch(world, tmp_path, lying)


def test_a_failed_install_fails_the_launch(world, tmp_path) -> None:
    host = Host(world)
    host.fail_install = "failed: Node.js checksum"
    with pytest.raises(AWSError, match="host_install_failed: .*failed: Node.js checksum"):
        _launch(world, tmp_path, host)


# ── a gateway restart after each sub-phase ──


class _CrashingNotes(LaneState):
    """Lane state whose ``put`` of *key* is the last thing the old gateway did."""

    def __init__(self, job, key: str) -> None:
        super().__init__(job, lambda: None)
        self.key = key

    def put(self, **values: Any) -> None:
        super().put(**values)
        if self.key in values:
            self.key = ""
            raise Crash("after " + ",".join(values))


def _restart_after(world: World, tmp_path, point: str) -> tuple[Any, Host, Any]:
    job = SimpleNamespace(lane_state={})
    host = Host(world)
    crash_on_call = {
        "create accepted": ("lightsail create-instances", 1),
        "ports closed": None,
        "node online": None,
        "activation deleted": ("ssm delete-activation", 1),
    }
    notes: Any = LaneState(job, lambda: None)
    if point == "ports closed":
        notes = _CrashingNotes(job, "ports_open_secs")
    elif point == "node proven":
        notes = _CrashingNotes(job, "node")
    elif point == "install done":
        notes = _CrashingNotes(job, "installed")
    elif point == "install running":
        host.crash_in_install = True
    elif point == "node online":
        real = world._ssm_describe_instance_information

        def once(args):
            answer = real(args)
            if answer["InstanceInformationList"]:
                world._ssm_describe_instance_information = real
                raise Crash("node online")
            return answer

        world._ssm_describe_instance_information = once
    elif crash_on_call.get(point):
        world.crash_after = crash_on_call[point]
    with pytest.raises(Crash):
        _launch(world, tmp_path, host, notes=notes)
    resumed = _engine(world, tmp_path, host)
    return resumed, host, LaneState(job, lambda: None)


POINTS = [
    "create accepted",
    "ports closed",
    "node online",
    "node proven",
    "activation deleted",
    "install running",
    "install done",
]


@pytest.mark.parametrize("point", POINTS)
def test_a_restart_after_each_sub_phase_ends_done(world, tmp_path, point: str) -> None:
    engine, host, notes = _restart_after(world, tmp_path, point)
    node = engine.resume_provision(tag=TAG, profile="p", region=REGION, lane_state=notes)
    assert node and node == notes.get("node")
    assert TAG in world.instances, "a healthy host is never deleted"
    assert host.install_starts == 1, "the install runs once"
    assert world.activations == {}
    assert len(world.nodes) == 1


def test_a_restart_after_the_activation_is_deleted_needs_the_written_node(world, tmp_path) -> None:
    engine, _host, notes = _restart_after(world, tmp_path, "activation deleted")
    assert notes.get("node"), "the proven node was written before the activation went"
    blank = LaneState(SimpleNamespace(lane_state={}), lambda: None)
    with pytest.raises(AWSError, match="host_identity_mismatch"):
        engine.resume_provision(tag=TAG, profile="p", region=REGION, lane_state=blank)


def test_a_proven_node_that_is_gone_fails_by_name_and_the_host_is_removed(world, tmp_path) -> None:
    engine, _host, notes = _restart_after(world, tmp_path, "install running")
    world.nodes.clear()
    with pytest.raises(AWSError, match="host_node_gone"):
        engine.resume_provision(tag=TAG, profile="p", region=REGION, lane_state=notes)
    assert engine.teardown(tag=TAG, profile="p", region=REGION) is True
    assert world.instances == {}


def test_a_resume_never_creates(world, tmp_path) -> None:
    engine = _engine(world, tmp_path)
    with pytest.raises(AWSError, match="never created"):
        engine.resume_provision(tag=TAG, profile="p", region=REGION, lane_state=_notes())
    assert "lightsail create-instances" not in world.ops()


# ── the product's source ──


def test_a_checkout_gateway_ships_its_source_and_only_this_node_reads_it(world, tmp_path) -> None:
    host = Host(world)
    node = _launch(world, tmp_path, host, ship=True)
    key = iam_lightsail.source_key(ROLE_ID, node, TAG)
    assert host.fetched == key and host.fetch_ok
    assert world.objects == {}, "the shipped source is deleted once the install ends"
    world.objects[key] = b"x"
    assert world.node_reads(node, key)
    assert not world.node_reads("mi-0another0000000", key), "another host cannot read it"
    assert not world.node_reads(node, f"{TAG}/kirocrew-src.tar.gz")


def test_a_released_gateway_installs_its_release_tag(world, tmp_path) -> None:
    host = Host(world)
    _launch(world, tmp_path, host, ship=False)
    assert host.fetched == "clone"
    assert "--branch v1.2.3" in host.scripts[1]
    assert not any(a[:2] == ["s3api", "put-object"] for a in world.argv)


def test_the_launch_costs_three_run_commands_and_no_session(world, tmp_path) -> None:
    host = Host(world)
    node = _launch(world, tmp_path, host, ship=True)
    _engine(world, tmp_path, host).register(instance_id=node, tag=TAG, profile="p", region=REGION)
    assert len(host.scripts) == 3


# ── register, removal, transport ──


def test_register_checks_the_host_and_joins_no_crew_list(world, tmp_path, monkeypatch) -> None:
    called: list = []
    monkeypatch.setattr(
        "kiro_crew.cloud.connect.register_instance", lambda *a, **k: called.append(a)
    )
    node = _launch(world, tmp_path)
    _engine(world, tmp_path, Host(world, state="done")).register(
        instance_id=node, tag=TAG, profile="p", region="r", launched_by="app"
    )
    assert called == []
    with pytest.raises(RuntimeError, match="host_install_failed"):
        _engine(world, tmp_path, Host(world, state="installing")).register(
            instance_id=node, tag=TAG, profile="p", region="r"
        )


def test_teardown_of_a_host_already_gone_is_confirmed(world, tmp_path) -> None:
    assert _engine(world, tmp_path).teardown(tag=TAG, profile="p", region=REGION) is True


def test_teardown_that_cannot_see_the_host_go_answers_false(world, tmp_path) -> None:
    _launch(world, tmp_path)
    world.sticky_delete = True
    assert _engine(world, tmp_path).teardown(tag=TAG, profile="p", region=REGION) is False


def test_the_transport_is_the_ec2_lanes_with_a_status_period(world, tmp_path) -> None:
    from kiro_crew.cloud.ec2_pod_transport import Ec2PodTransport

    transport = _engine(world, tmp_path).pod_transport(
        instance_id="mi-1", tag=TAG, profile="p", region="r"
    )
    assert isinstance(transport, Ec2PodTransport) and transport.instance_id == "mi-1"
    assert transport.status_cache_secs({"phase": "fetching", "job_running": True}) == 30.0
    assert transport.status_cache_secs({"phase": "up", "job_running": False}) == 600.0
    assert transport.status_cache_secs({"phase": "failed"}) == 600.0


def test_both_launched_lanes_run_a_pods_up_the_same_way(world, tmp_path, monkeypatch) -> None:
    """The same host-side ``up`` script reaches both lanes' hosts as the same call: one user,
    one login home, so one data home holds the saved sign-in a pod's ``pod up`` reads."""
    from kiro_crew.cloud import host_pod_scripts, ssm
    from kiro_crew.cloud.launch_engine import RealLaunchEngine

    sent: list[tuple] = []

    def run_command(instance_id, script, profile="", region="", **kw):
        sent.append((script, profile, region, kw.get("run_as", "ec2-user")))
        return SimpleNamespace(exit_code=0, stdout="", stderr="", status="Success")

    monkeypatch.setattr(ssm, "run_command", run_command)
    up = host_pod_scripts.script("status", "p2")
    lanes = (
        _engine(world, tmp_path).pod_transport(
            instance_id="mi-1", tag=TAG, profile="p", region="r"
        ),
        RealLaunchEngine.pod_transport(
            object.__new__(RealLaunchEngine), instance_id="i-1", tag=TAG, profile="p", region="r"
        ),
    )
    for transport in lanes:
        transport.run(up, timeout_secs=60)
    assert sent[0] == sent[1] == (up, "p", "r", "ec2-user")
