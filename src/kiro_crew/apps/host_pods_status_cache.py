"""A pod's last ``status`` answer, kept on the gateway for lanes that bill per call.

On a lane whose every Run Command is charged (a hybrid-activated node), an app page that
polls a pod's status every few seconds would cost more than the host. Such a lane's
transport says how long an answer may be reused: the optional transport method
``status_cache_secs(answer) -> float``. A lane without it (EC2, an attached host) caches
nothing, so its status is read on every call exactly as before.

What keeps a reused answer honest:

* the table lives on the gateway's state, keyed ``(host, pod)``, never in a module global;
* ``up``, ``restart`` and ``down`` drop the pod's entry before and after they run, so the
  next ``status`` after a change reads the host;
* the time an answer may be kept is bounded by :data:`MAX_KEEP_SECS` whatever the lane
  says, and the table holds at most :data:`MAX_ENTRIES` answers (oldest dropped).

The answer is the host's raw one: everything core derives from it (the view, the redaction,
an attached host's key state) still runs on every call.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Optional

#: The gateway state attribute that holds the table.
STATE_ATTR = "app_host_pod_status_cache"
#: The longest any lane may keep an answer, in seconds.
MAX_KEEP_SECS = 900.0
#: The most answers kept at once, across every app and host.
MAX_ENTRIES = 256


def now() -> float:
    """The clock entries are kept by; read at call time, so a test may replace it."""
    return time.monotonic()


def _table(state: Any) -> dict[tuple[str, str], tuple[float, dict[str, Any]]]:
    table = getattr(state, STATE_ATTR, None)
    if not isinstance(table, dict):
        table = {}
        setattr(state, STATE_ATTR, table)
    return table


def keep_secs(transport: Any, answer: dict[str, Any]) -> float:
    """How long *answer* may be reused on *transport*'s lane; ``0.0`` when not at all."""
    method = getattr(transport, "status_cache_secs", None)
    if not callable(method):
        return 0.0
    try:
        secs = float(method(answer))
    except Exception:  # noqa: BLE001 - a lane that cannot say caches nothing
        return 0.0
    if not math.isfinite(secs) or secs <= 0:
        return 0.0
    return min(secs, MAX_KEEP_SECS)


def read(state: Any, job_id: str, name: str) -> Optional[dict]:
    """The kept answer for pod *name* on host *job_id*, or ``None`` when there is none."""
    entry = _table(state).get((job_id, name))
    if entry is None:
        return None
    until, answer = entry
    if now() >= until:
        _table(state).pop((job_id, name), None)
        return None
    return copy.deepcopy(answer)


def remember(
    state: Any,
    job_id: str,
    name: str,
    answer: dict[str, Any],
    secs: float,
) -> None:
    """Keep *answer* for *secs* seconds; nothing when *secs* is ``0``."""
    if secs <= 0:
        return
    table = _table(state)
    table[(job_id, name)] = (now() + secs, copy.deepcopy(answer))
    while len(table) > MAX_ENTRIES:
        oldest = min(table, key=lambda key: table[key][0])
        table.pop(oldest, None)


def forget(state: Any, job_id: str, name: str = "") -> None:
    """Drop pod *name*'s kept answer on host *job_id*, or every pod's when *name* is ``""``."""
    table = _table(state)
    for key in [k for k in table if k[0] == job_id and (not name or k[1] == name)]:
        table.pop(key, None)


__all__ = ["MAX_ENTRIES", "MAX_KEEP_SECS", "STATE_ATTR", "forget", "keep_secs", "read", "remember"]
