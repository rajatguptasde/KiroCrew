# A pod on an attached host gets the pods' key only after the owner acknowledges it for that host

Decided by: Bolin Chen (maintainer, @bolichen97)
Date: 2026-12-22

## Decision
When pods sign in with the Kiro API key the owner saved for them, and the owner
acknowledged, for that attached host, the attach sentence that says a pod there receives
the pods' key (`attach_key_notice`), the key is delivered during the pod's `up`: sealed to
a key pair the host makes for that one wait, single use, on standard input only. It lives
only inside the host pods folder (`~/kirocrew-host-pods`) with owner-only permissions.
Every detach removes it. A change of the pods' sign-in mode away from the key is never
refused: reachable hosts lose the key at once, and an unreachable one is marked and loses
it before anything else on its next contact. A host attached under another mode gets the
key only after the owner acknowledges that sentence again (`host.check` with
`acknowledged: true`). Only the machine owner's own answer, or an approval mode on the
owner's own turn, records the acknowledgment; a sub-agent's call on that turn counts as
the turn, because a sub-agent follows its chat's Trust as well as its YOLO (#56881). A
teammate's answer, a mode on a teammate's turn and a standing grant record none. A pod on
an attached host never signs in with the machine's own sign-in.

## Why
An attached machine is the owner's own, and the pods' key is a credential that then sits
on it. The owner reads, for each host, that a pod there receives the key before it does,
and the key never outlasts the attachment or the owner's choice of sign-in mode.

## Evidence
Placeholder: the maintainer restates this decision on the pull request that adds this
entry, and this line then links that comment. Implementation: `apps/host_pods_key.py`,
`cloud/host_pod_job_key.py`, `cloud/host_pod_key.py`, `cloud/api_key_seal.py`
(`pod_pack`), `owner_actions/kinds_hosts.py`.
