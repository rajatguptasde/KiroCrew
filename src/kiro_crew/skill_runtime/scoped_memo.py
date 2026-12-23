"""What expanding a ``skill://`` mapping keeps across turns for one served catalog list.

Expanding a mapping runs every turn, and its app gate and mapping match resolve
every catalog path (``_owning_app``'s ``realpath``, the strict resolve in
``catalog._matches_any``). Both answers change only when the tree does, and every
catalog rebuild publishes a new list object, so they are kept against the served
list's identity, as ``catalog._iter_visible`` keeps its filtered rows: a moved
skill, a retargeted link or an edited ``app:`` line is seen on the list the next
rebuild publishes. The memo lives on the loader as ``loader._scoped_memo`` and is
dropped with ``loader._visible_memo``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kiro_crew.skills import SkillsLoader

CatalogRow = tuple[str, Path, str | None]
AppGates = tuple[frozenset[str], frozenset[str]]


@dataclasses.dataclass
class ScopedListMemo:
    """What ``catalog._scoped_entries`` reuses across turns for one served catalog list."""

    rows: list[CatalogRow]
    #: Each row path's strict resolve, the ``catalog._matches_any`` memo.
    resolved: dict[str, str] = dataclasses.field(default_factory=dict)
    #: ``((disabled apps, released apps), the rows those app gates keep)``.
    gated: tuple[AppGates, list[CatalogRow]] | None = None


def scoped_list_memo(
    loader: SkillsLoader, rows: list[CatalogRow], *, max_lists: int, max_rows: int
) -> ScopedListMemo | None:
    """The memo kept against *rows*, or ``None`` when none is kept.

    The entry holds the list so its id is not reused, and only lists ``_iter``
    still serves are kept, at most *max_lists* of them holding at most *max_rows*
    rows together. A list over the row bound, or one no scope serves (a partial
    cold answer), gets no memo.
    """
    entry = loader._scoped_memo.get(id(rows))
    if entry is not None and entry.rows is rows:
        return entry
    if len(rows) > max_rows:
        return None
    with loader._catalog_lock:
        live = {id(served[1]) for served in loader._iter_cache.values()}
    if id(rows) not in live:
        return None
    memo = ScopedListMemo(rows)
    kept: dict[int, ScopedListMemo] = {}
    held = len(rows)
    for key, other in list(loader._scoped_memo.items()):
        if key in live and key != id(rows) and len(kept) < max_lists - 1:
            if held + len(other.rows) <= max_rows:
                kept[key] = other
                held += len(other.rows)
    kept[id(rows)] = memo
    # Replaced whole, as `_visible_memo` is, for readers on other threads.
    loader._scoped_memo = kept
    return memo
