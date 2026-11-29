"""Ordering of the selected items inside the final prompt.

Fixed section layout (every strategy keeps it; strategies only order items *within* a section):

    [system + safety] [memory] [tool outputs] [retrieved evidence] [history / summary] [user turn]

Why this layout:

* **Instructions first.** The pinned system prompt and safety rules open the prompt, where
  models weight instructions most, and they never move.
* **Most stable first, most volatile last.** System text never changes inside a conversation,
  memory changes rarely, tool outputs and evidence change per turn, history grows every turn,
  and the user turn is always new. Provider prompt caching matches the longest identical
  *prefix*, so putting the slow-changing material first maximises cache hits (bonus item).
* **Reference block, then the conversation.** Memory, tools and evidence form one block of
  facts; the conversation follows so the thread the question refers to sits right before it.
* **Question last.** The current user turn closes the prompt, the position models attend to
  best, and directly precedes the answer.

Strategies (:class:`OrderingStrategy`):

* ``arrival``: each section in original request order (chronological for history).
* ``relevance_desc``: each section best-first by utility.
* ``edges`` (lost-in-the-middle aware, Liu et al. 2023): models use the start and the end of
  a long context best and the middle worst. Inside the evidence block the best item goes
  first, the second-best last, the third second, the fourth second-to-last, and so on, so the
  weakest items sit in the middle. Memory and tools are best-first; history stays
  chronological (a conversation read out of order is confusing); ties break by id.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar, Protocol, runtime_checkable

from assembler.schema import ContextItem, Source

SECTION_ORDER: tuple[Source, ...] = (
    Source.system,
    Source.memory,
    Source.tool,
    Source.retrieval,
    Source.history,
    Source.user_turn,
)


@dataclass(frozen=True)
class Entry:
    """One item to place. ``item`` is what gets rendered; ``original_id`` the candidate it
    came from; ``arrival`` its index in the request (summaries: their first turn's)."""

    item: ContextItem
    original_id: str
    score: float | None
    pinned: bool
    arrival: int
    target: int | None = None  # compressed items: their allotted content target


def _time_key(e: Entry) -> tuple[int, float, str]:
    c = e.item.created_at
    return (
        (1, c.timestamp(), e.original_id)
        if isinstance(c, datetime)
        else (0, float(c), e.original_id)
    )


def _best_first(entries: Sequence[Entry]) -> list[Entry]:
    return sorted(entries, key=lambda e: (-(e.score or 0.0), e.original_id))


def edges(entries: Sequence[Entry]) -> list[Entry]:
    """Best at the start, second-best at the end, alternating inwards; weakest in the middle."""
    ranked = _best_first(entries)
    head: list[Entry] = []
    tail: list[Entry] = []
    for k, e in enumerate(ranked):
        (head if k % 2 == 0 else tail).append(e)
    return head + tail[::-1]


@runtime_checkable
class OrderingStrategy(Protocol):
    name: str

    def order(self, entries: Sequence[Entry]) -> list[Entry]: ...


class _Sectioned:
    """Keeps the fixed section layout; subclasses order the scored items of each section.
    Pinned items lead their section (in arrival order); the user turn section comes last."""

    name: ClassVar[str] = "base"

    def within(self, source: Source, entries: Sequence[Entry]) -> list[Entry]:
        raise NotImplementedError

    def order(self, entries: Sequence[Entry]) -> list[Entry]:
        out: list[Entry] = []
        for src in SECTION_ORDER:
            sec = [e for e in entries if e.item.source is src]
            pinned = sorted((e for e in sec if e.pinned), key=lambda e: (e.arrival, e.original_id))
            rest = [e for e in sec if not e.pinned]
            out += pinned + (self.within(src, rest) if rest else [])
        known = set(SECTION_ORDER)
        extra = [e for e in entries if e.item.source not in known]
        assert not extra, f"unknown sources {[e.item.source for e in extra]}"
        return out


class ArrivalOrdering(_Sectioned):
    name: ClassVar[str] = "arrival"

    def within(self, source: Source, entries: Sequence[Entry]) -> list[Entry]:
        return sorted(entries, key=lambda e: (e.arrival, e.original_id))


class RelevanceOrdering(_Sectioned):
    name: ClassVar[str] = "relevance_desc"

    def within(self, source: Source, entries: Sequence[Entry]) -> list[Entry]:
        return _best_first(entries)


class EdgesOrdering(_Sectioned):
    name: ClassVar[str] = "edges"

    def within(self, source: Source, entries: Sequence[Entry]) -> list[Entry]:
        if source is Source.retrieval:
            return edges(entries)
        if source is Source.history:
            return sorted(entries, key=_time_key)
        return _best_first(entries)


ORDERINGS: dict[str, OrderingStrategy] = {
    o.name: o for o in (ArrivalOrdering(), RelevanceOrdering(), EdgesOrdering())
}


def get_ordering(name: str) -> OrderingStrategy:
    try:
        return ORDERINGS[name]
    except KeyError as exc:
        raise ValueError(f"unknown ordering {name!r}; available: {sorted(ORDERINGS)}") from exc
