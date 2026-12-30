"""Read ``GET /v1/burst_engine/fire_history`` page by page and join the pages.

A reply holds about 18 kB. A cut one says ``truncated`` with ``next_since``, and ``next_skip``
when one burst alone did not fit. Without ``since`` the server answers the newest bursts that
fit; with it, the bursts from ``since`` on, oldest first. Records can be overwritten between
pages. Such a burst gets no frame in the joined reply, so it never reads as a silent one.
A server without paging sends none of these fields and is read once.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from typing import Any

# Ends a read whose server keeps naming a next page. Far above what 2000 bursts of 64 areas take.
MAX_PAGES = 10_000
PAGING_KEYS = ("truncated", "next_since", "next_skip")

FetchPage = Callable[[list[str], int | None, int | None], Awaitable[dict[str, Any]]]
"""``(area_ids, since, skip)`` to one reply, or an error payload."""


def _is_history(reply: dict[str, Any]) -> bool:
    return (
        not reply.get("error")
        and isinstance(reply.get("areas"), dict)
        and isinstance(reply.get("current_burst"), int)
    )


def _frames(reply: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for area_id, entry in reply["areas"].items():
        for frame in (entry or {}).get("frames") or []:
            if isinstance(frame, dict) and isinstance(frame.get("burst"), int):
                yield area_id, frame


def _joined(start: dict[str, Any], rest: dict[str, Any]) -> dict[str, Any]:
    """The frame of a burst that came in two pages."""
    more = {k: [*(start.get(k) or []), *v] for k, v in rest.items() if isinstance(v, list)}
    return {**start, **more}


async def read_pages(
    fetch: FetchPage,
    area_ids: list[str],
    bursts: int,
    since: int | None = None,
    until: int | None = None,
) -> dict[str, Any]:
    """All bursts still held of the wanted ones, as one reply.

    Wanted are the newest ``bursts`` bursts, or with ``since`` every burst from there to the
    current one of the first reply. ``until`` ends the read at that burst. A burst without a
    frame for an area was not read for it. A page that fails is returned as the whole result.
    """
    ids = list(dict.fromkeys(area_ids))
    if since is not None:
        since = max(since, 1)  # bursts count from 1, and pages are stepped from here
    first = await fetch(ids, since, None)
    if "truncated" not in first or not _is_history(first):
        return first
    current = first["current_burst"]
    last = current if until is None else min(until, current)
    held: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in first["areas"]}
    # the area and burst of which only the first voxels have been read so far
    split: tuple[str, int] | None = None
    # where the page at hand was asked from: (since, skip)
    asked = (0, 0) if since is None else (since, 0)
    page, to_merge = first, True
    if since is None:
        if not first["truncated"]:
            return first
        if first.get("next_skip") is None:
            to_merge = False
            numbers = {frame["burst"] for _, frame in _frames(first)}
            # A page of several bursts holds them whole, so reading stops below them. A burst
            # that is alone in its page may be the start of one, so it is read again.
            if len(numbers) > 1:
                for area_id, frame in _frames(first):
                    held[area_id][frame["burst"]] = frame
                last = min(last, min(numbers) - 1)

    for _ in range(MAX_PAGES):
        if to_merge:
            if split and not any((a, f["burst"]) == split for a, f in _frames(page)):
                held[split[0]].pop(split[1], None)  # its second part is gone
            for area_id, frame in _frames(page):
                number = frame["burst"]
                if number > last:
                    continue
                into = held[area_id]
                if split and number == split[1] and number in into:
                    into[number] = _joined(into[number], frame)
                else:
                    into[number] = frame
            skip = page.get("next_skip")
            split = None
            if skip is not None and page["next_since"] <= last:
                split = (ids[skip >> 32], page["next_since"])
        to_merge = True

        if not page.get("truncated"):
            onward = (asked[0] + bursts, 0)  # a page reaches at most ``bursts`` from ``since``
        elif page.get("next_since") is not None:
            onward = (page["next_since"], page.get("next_skip") or 0)
        else:
            break
        if onward <= asked or onward[0] > last:
            break
        asked = onward
        page = await fetch(ids, asked[0], asked[1] or None)
        if not _is_history(page):
            return page

    if split:
        held[split[0]].pop(split[1], None)
    joined = {k: v for k, v in first.items() if k not in PAGING_KEYS}
    joined["areas"] = {
        area_id: {**entry, "frames": [held[area_id][n] for n in sorted(held[area_id])]}
        for area_id, entry in first["areas"].items()
    }
    return joined
