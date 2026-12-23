"""``POST /v1/crew/chats``: create a chat in the owner's own dashboard, so another client
of the owner's can open one with a chosen model and agent and use its id at once.

The machine owner only, with the checks of the chat's stream route: it is not in
``APP_SERVED_ROUTES``, so the owner gate refuses an app credential, and a Shared Crew
teammate gets ``403 owner_only``.

The chat is made by the dashboard's own create, ``POST /api/chat/slots``
(``chat_api.slot_create``), called in this process on a clone of the request that keeps
the caller's identity, its peer address included. The owner's settings for a new chat
apply there. The caller names a title, a model, an agent and a folder and nothing else:
an unknown field is refused, so no request picks a chat's key or its working directory.

Checked before anything is made: the agent is one ``GET /v1/models`` lists, the model is
one the harness serves (``refuse_unserved_model``, the check a crew's own
``session_create`` runs), and the folder exists and is the person's own. A harness whose
model list is not known yet, or that takes any name, has nothing to check a model
against, and the chat's first turn reports a wrong one.

The create calls :meth:`_Birth.settle` at its last step that can refuse, before any
client is told of the chat. It writes the ``Idempotency-Key`` with the chat's history key
(``crew_api_idempotency.keep_first``), then the chat's own metadata line, then the open
chats a start opens again (:func:`_kept_open`): without both a chat with no message is
gone after a restart. When one of them is not confirmed the create takes the chat back
and the answer is ``503``. A new create before the start-up restore has ended, which
holds the open chats' file, is ``503`` before anything is made.

Until all three are confirmed no list, frame or saved listing shows the chat: it is
under construction, its transcript is held out of the conversation log's listings, and
during the three writes it is out of ``state._slots``, so no route finds it by its key.
No periodic save names it before its key and its line are kept; from then on every one
does (``state._slots_settling``).

So a retry with the same key never makes a second chat. It gets the first answer, or,
when a stopped gateway kept none, the row of the chat the first request made
(:func:`_replayed`); a chat that has closed since is ``404 idempotency_result_gone``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Final

from aiohttp import web

from kiro_crew.dashboard import crew_api_chat_rows, crew_api_idempotency
from kiro_crew.dashboard.crew_api_chat_names import BIRTH_KEY
from kiro_crew.dashboard.crew_api_errors import contract_error, request_id_for
from kiro_crew.dashboard.crew_api_owner import owner_route

logger = logging.getLogger(__name__)

#: The audit operation. The path's own row in ``OWNER_ONLY_PUBLIC_ROUTES`` is its ``GET``.
OPERATION: Final = "crew_api.chats.create"
#: The largest body. A number we chose: four short strings fit many times over.
BODY_MAX: Final = 64 * 1024
#: The longest title taken, the length the dashboard's create keeps.
TITLE_MAX: Final = 200
FIELDS: Final = ("title", "model", "agent", "folder")


def _kept_open(state: Any, key: str) -> bool:
    """Write the open chats now, not at the next periodic save, and say whether the file
    names the chat *key*. Blocking."""
    from kiro_crew.dashboard.chat_persistence import _read_open_slots_snapshot

    state._persist_open_slots()
    keys, _transcripts, known = _read_open_slots_snapshot()
    return known and key in keys


class _Birth:
    """What the dashboard's create settles for this route before it publishes the chat."""

    def __init__(self, request: web.Request, *, filed: bool) -> None:
        self._request = request
        self._filed = filed
        #: The new chat's history key once the chat is on disk.
        self.history_key: str | None = None
        #: The history key of a chat this refused, until it is on disk.
        self.unsettled: str | None = None
        self._unlisted: str | None = None

    def minted(self, slot: Any, stack: contextlib.AsyncExitStack) -> None:
        """Keep the new *slot* out of every list until :meth:`settle`, or *stack* ends,
        and its transcript until :meth:`release`."""
        from kiro_crew.dashboard.chat_utils_slots import slot_history_key

        state = self._request.app["state"]
        state.begin_slot_construction(slot.key)
        stack.callback(state.end_slot_construction, slot.key)
        if state.conversation_log is not None:
            self._unlisted = slot_history_key(slot)
            state.conversation_log.hold_unlisted(self._unlisted)

    def release(self) -> None:
        """The create has ended and a chat it took back is off the disk."""
        if self._unlisted is not None:
            self._request.app["state"].conversation_log.release_unlisted(self._unlisted)

    async def settle(
        self, slot: Any, folder_applied: bool, persist: Callable[[], Awaitable[bool]]
    ) -> web.Response | None:
        """Write the key, the chat (*persist*), then the open chats. The refusal, or ``None``."""
        from kiro_crew.dashboard.chat_utils_slots import _sync_dashboard_slots, slot_history_key
        from kiro_crew.dashboard.snapshot_commit import close_in_flight

        state = self._request.app["state"]
        history_key = self.unsettled = slot_history_key(slot)
        if self._filed and not folder_applied:
            return _no_folder(self._request)
        if state._slots.get(slot.key) is not slot:
            return _unavailable(self._request)
        saved = False
        # A folder or tag deleted meanwhile still reaches the chat through this.
        with close_in_flight(state, slot.key, slot):
            state._slots.pop(slot.key)
            try:
                await crew_api_idempotency.keep_first(self._request, history_key)
                if await persist():
                    state._slots_settling.add(slot.key)
                    saved = await asyncio.to_thread(_kept_open, state, slot.key)
            except Exception as exc:
                logger.warning("Crew API chat not created: %s", type(exc).__name__)
            finally:
                # In this order, for the snapshot writer's thread. No await from here
                # until the create has kept the chat or taken it back.
                state._slots[slot.key] = slot
                if saved:
                    state.end_slot_construction(slot.key)
                state._slots_settling.discard(slot.key)
        if not saved:
            return _unavailable(self._request)
        # Another chat's sync may have run while this one was out of the live chats.
        _sync_dashboard_slots(state)
        self.history_key, self.unsettled = history_key, None
        return None


def _bad(request: web.Request, message: str) -> web.Response:
    return contract_error(400, "invalid_request", message, request_id_for(request))


def _no_agent(request: web.Request) -> web.Response:
    return contract_error(
        404, "agent_not_found", "no agent or Bot has that name", request_id_for(request)
    )


def _no_folder(request: web.Request) -> web.Response:
    return contract_error(
        404, "folder_not_found", "no folder of yours has that id", request_id_for(request)
    )


def _unavailable(request: web.Request) -> web.Response:
    return contract_error(
        503, "instance_unavailable", "the chat could not be created", request_id_for(request)
    )


def _fields(body: Any) -> dict[str, str] | str:
    """The checked fields of *body*, or what is wrong with it."""
    if not isinstance(body, dict):
        return "the body must be a JSON object"
    if set(body) - set(FIELDS):
        return "the body takes title, model, agent and folder only"
    for name, value in body.items():
        if not isinstance(value, str) or not value.strip():
            return f"{name} must be a string that is not empty"
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return f"{name} must be valid Unicode text"
    if len(body.get("title", "")) > TITLE_MAX:
        return f"title must be at most {TITLE_MAX} characters"
    return dict(body)


def _own_folder(folders: list[dict[str, Any]], folder_id: str) -> bool:
    """Whether *folder_id* is a folder of the person's: no app's, Bot's or Bot home's."""
    from kiro_crew.dashboard.folder_ownership import _folder_owner_app
    from kiro_crew.dashboard.mate_folders import home_owner_of

    row = next((f for f in folders if f["id"] == folder_id), None)
    return row is not None and not _folder_owner_app(row) and not home_owner_of(folders, folder_id)


async def _chosen(
    request: web.Request, state: Any, fields: dict[str, str]
) -> dict[str, Any] | web.Response:
    """The dashboard create's body for *fields*, or the refusal of one of them."""
    from kiro_crew.dashboard.crew_api_models import usable_models_off_loop

    sent: dict[str, Any] = {"refuse_unserved_model": True}
    if "title" in fields:
        sent["title"] = fields["title"]
    if "agent" in fields or "model" in fields:
        kinds = {row["id"]: row["crew"]["kind"] for row in await usable_models_off_loop()}
        if "agent" in fields:
            kind = kinds.get(fields["agent"])
            if kind is None:
                return _no_agent(request)
            sent["agent"] = fields["agent"]
            sent["agent_kind"] = "member" if kind == "bot" else "template"
        if "model" in fields:
            if fields["model"] in kinds:
                # Elsewhere in this API ``model`` names an agent.
                return _bad(request, "model names a language model; name the agent in agent")
            sent["model"] = fields["model"]
    if "folder" in fields:
        folder_id = fields["folder"]
        if not await state.read_folders(lambda folders: _own_folder(folders, folder_id)):
            return _no_folder(request)
        sent["folder_id"] = folder_id
    return sent


async def _through_the_dashboard(
    template: web.Request, sent: dict[str, Any], birth: _Birth
) -> web.StreamResponse:
    """Create the chat as ``POST /api/chat/slots`` does, on a clone of the request."""
    from kiro_crew.dashboard.chat_handlers import api_chat_slot_create
    from kiro_crew.dashboard.handlers.change_cards import _replay_payload

    raw = json.dumps(sent).encode()
    dropped = {"content-length", "content-type", crew_api_idempotency.HEADER.lower()}
    sub = template.clone(
        rel_url="/api/chat/slots",
        headers={
            **{k: v for k, v in template.headers.items() if k.lower() not in dropped},
            "Content-Type": "application/json",
            "Content-Length": str(len(raw)),
        },
        # aiohttp's clone reads the peer address off the socket again, which would make a
        # caller the relay named look like this computer's own.
        remote=template.remote or "",
    )
    sub[BIRTH_KEY] = birth
    _replay_payload(sub, raw)
    return await api_chat_slot_create(sub)


def _refused(request: web.Request, response: web.StreamResponse) -> web.StreamResponse:
    """The create's refusal *response*, under this route's own code for an agent or a
    folder that went away since it was checked."""
    try:
        parsed = json.loads(getattr(response, "body", b"") or b"")
    except (TypeError, ValueError):
        parsed = None
    code = parsed.get("code") if isinstance(parsed, dict) else None
    if code == "agent_choice_unavailable":
        return _no_agent(request)
    if code in ("folder_not_found", "mate_home_locked"):
        return _no_folder(request)
    return response


async def _forget(state: Any, history_key: str) -> None:
    """Remove what the create wrote of the chat it took back: the line of its agent pick."""
    from kiro_crew.dashboard.chat_utils_slots import slot_history_key

    if any(slot_history_key(slot) == history_key for slot in state._slots.values()):
        return
    log = state.conversation_log
    try:
        if log is not None:
            await asyncio.to_thread(log.delete_if_metadata_only, history_key, lambda _meta: True)
    except Exception as exc:
        logger.warning("Crew API chat not cleaned up: %s", type(exc).__name__)


async def _row(state: Any, history_key: str) -> dict[str, Any] | None:
    """The row ``GET /v1/crew/chats`` gives the owner for the chat of *history_key*."""
    from kiro_crew.dashboard.crew_api_chats import _Context, _rows

    owner_id = str(getattr(state, "owner_id", "") or "")
    ctx = await asyncio.to_thread(_Context, None, owner_id)
    chat = crew_api_chat_rows.chat_id(ctx.key, history_key)
    rows = await _rows(state, ctx, titles=True)
    return next((row for row in rows if row["id"] == chat), None)


async def _created(
    request: web.Request, template: web.Request, fields: dict[str, str]
) -> web.StreamResponse:
    from kiro_crew.dashboard.crew_api_conversations import audit

    state = request.app.get("state")
    try:
        if state is None:
            raise RuntimeError("no dashboard state")
        # Here only a new create is asked: a used Idempotency-Key was answered before.
        if state.restoring_open_slots or not state.open_slots_restored:
            return _unavailable(request)
        sent = await _chosen(request, state, fields)
    except Exception as exc:
        logger.warning("Crew API chat not created: %s", type(exc).__name__)
        return _unavailable(request)
    if isinstance(sent, web.Response):
        return sent
    birth = _Birth(request, filed="folder" in fields)
    try:
        response = await _through_the_dashboard(template, sent, birth)
    finally:
        # A cancelled create too.
        try:
            if birth.unsettled is not None:
                await _forget(state, birth.unsettled)
        finally:
            birth.release()
    if birth.history_key is None:
        if response.status >= 300:
            return _refused(request, response)
        # A create that skipped the step kept neither the key nor the chat.
        raise RuntimeError("the chat was not settled")
    # From here the chat is on disk: whatever the answer, its key never runs again.
    row = await _row(state, birth.history_key) if response.status < 300 else None
    if row is None:
        # Closed by the person before this answer.
        crew_api_idempotency.leave_unfinished(request)
        return contract_error(
            404, "not_found", "the chat closed as it was created", request_id_for(request)
        )
    await audit(request, OPERATION, f"chat={row['id']}")
    return web.json_response(row, status=201)


async def _replayed(request: web.Request, history_key: str) -> web.StreamResponse | None:
    """The answer to a retry whose first request kept none: the row of the chat it made,
    or ``None`` once that chat is not open. Makes nothing."""
    state = request.app.get("state")
    try:
        row = await _row(state, history_key)
    except Exception as exc:
        raise crew_api_idempotency.ResultUnreadable from exc
    if row is not None:
        return web.json_response(row, status=201)
    if not getattr(state, "open_slots_restored", False):
        # Start-up has not opened every saved chat again: this one may still come.
        raise crew_api_idempotency.ResultUnreadable
    return None


async def _create(request: web.Request) -> web.StreamResponse:
    from kiro_crew.dashboard.crew_api_grant_requests import _host_owner_refusal
    from kiro_crew.dashboard.handlers._shared import read_capped_body

    if (denied := await _host_owner_refusal(request, OPERATION)) is not None:
        return denied
    # Made before the body is read: aiohttp clones only a request whose body is unread.
    template = request.clone(remote=request.remote or "")
    raw = await read_capped_body(request, BODY_MAX)
    if raw is None:
        return contract_error(
            413, "payload_too_large", "the body is too large", request_id_for(request)
        )
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        return _bad(request, "the body is not JSON")
    fields = _fields(body)
    if isinstance(fields, str):
        return _bad(request, fields)
    return await crew_api_idempotency.run_once(
        request,
        body,
        lambda: _created(request, template, fields),
        replay=lambda again, history_key, _stream: _replayed(again, history_key),
    )


#: The machine owner only: no app credential reaches it.
api_chat_create = owner_route(_create, OPERATION)
