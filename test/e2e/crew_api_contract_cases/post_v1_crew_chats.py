"""``POST /v1/crew/chats``."""

from __future__ import annotations

from typing import Any

from e2e.crew_api_contract_spec import APP, OWNER, Case


def _made(body: Any) -> None:
    assert (body["title"], body["status"]) == ("Plan the week", "idle"), body
    assert body["model"], body


CASES = [
    Case(
        "the owner creates a chat with an agent",
        OWNER,
        201,
        json=lambda gateway: {"title": "Plan the week", "agent": gateway.model},
        check=_made,
    ),
    Case(
        "an agent nobody has is not found",
        OWNER,
        404,
        "agent_not_found",
        json={"agent": "no-such-agent"},
    ),
    Case(
        "a folder nobody has is not found",
        OWNER,
        404,
        "folder_not_found",
        json={"folder": "no-such-folder"},
    ),
    Case(
        "a field the contract does not name is refused",
        OWNER,
        400,
        "invalid_request",
        json={"title": "Plan the week", "project": "/tmp"},
    ),
    # The machine owner only: no scope creates a chat.
    Case("an app credential is refused", APP, 403, "owner_only", json={"title": "x"}),
]
