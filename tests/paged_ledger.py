"""Fake FEAGI that answers ``fire_history`` in pages, as the engine's genome server does."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx

from feagi_mcp.feagi_client import FeagiClient

Voxel = list[int]


def _nothing(_ledger: PagedLedger, _page: int) -> None:
    """Records stay as they are."""


class PagedLedger:
    """Fire records of some areas, read in pages.

    ``fires[area][burst]`` are the voxels that fired. A page holds ``room`` units (one per frame,
    one per voxel), and a burst too large for it is split in chunks of ``chunk`` voxels. Every
    area holds the bursts from ``oldest[area]`` to ``current``. ``after_page`` runs after each
    page, to let bursts pass or to overwrite records.
    """

    def __init__(
        self,
        areas: list[str],
        current: int,
        fires: dict[str, dict[int, list[Voxel]]] | None = None,
        room: int = 10,
        chunk: int = 4,
    ) -> None:
        self.current = current
        self.fires = fires or {}
        self.room = room
        self.chunk = chunk
        self.oldest = dict.fromkeys(areas, 1)
        self.requests: list[dict[str, str]] = []
        self.after_page: Callable[[PagedLedger, int], None] = _nothing

    def voxels(self, area: str, burst: int) -> list[Voxel]:
        return self.fires.get(area, {}).get(burst, [])

    def holds(self, area: str, burst: int) -> bool:
        return self.oldest[area] <= burst <= self.current

    def reply(self, params: dict[str, str]) -> dict[str, Any]:
        ids = list(dict.fromkeys(params["areas"].split(",")))
        bursts = int(params["bursts"])
        since = int(params["since"]) if "since" in params else None
        skip = int(params.get("skip", "0"))
        first = max(since if since is not None else self.current - bursts + 1, 1)
        if since is None:
            numbers = list(range(self.current, first - 1, -1))
        else:
            numbers = list(range(first, min(since + bursts - 1, self.current) + 1))
        numbers = [n for n in numbers if any(self.holds(a, n) for a in ids)]

        page: dict[int, dict[str, list[Voxel]]] = {}
        used = 0
        next_since: int | None = None
        next_skip: int | None = None
        for index, number in enumerate(numbers):
            skip_here = skip if number == since else 0
            whole = {a: self.voxels(a, number) for a in ids if self.holds(a, number)}
            size = sum(1 + len(v) for v in whole.values())
            if not skip_here and used + size <= self.room:
                used += size
                page[number] = whole
                continue
            if page:
                next_since = first if since is None else number
                break
            part, goes_on = self._part(ids, number, skip_here)
            page[number] = part
            used += sum(1 + len(v) for v in part.values())
            if goes_on is not None:
                if since is None and index < len(numbers) - 1:
                    next_since = first
                else:
                    next_since, next_skip = number, goes_on
                break

        areas = {
            a: {
                "name": f"name_{a}",
                "window": bursts,
                "frames": [
                    {"burst": n, "voxels": page[n][a], "memory_neuron_ids": []}
                    for n in sorted(page)
                    if a in page[n]
                ],
            }
            for a in ids
        }
        return {
            "current_burst": self.current,
            "bursts": bursts,
            "subscription_ttl_s": 300,
            "truncated": next_since is not None,
            "next_since": next_since,
            "next_skip": next_skip,
            "areas": areas,
        }

    def _part(
        self, ids: list[str], number: int, skip: int
    ) -> tuple[dict[str, list[Voxel]], int | None]:
        """As much of one burst as fits from ``skip`` on, and where it goes on."""
        place, offset = skip >> 32, skip & 0xFFFFFFFF
        part: dict[str, list[Voxel]] = {}
        used, has_read = 0, False
        for index, area in enumerate(ids):
            if index < place:  # sent by an earlier page, so only the frame is there
                if self.holds(area, number):
                    part[area] = []
                    used += 1
                continue
            if not self.holds(area, number):
                offset = 0
                continue
            voxels = self.voxels(area, number)
            while True:
                taken = voxels[offset : offset + self.chunk]
                size = (0 if area in part else 1) + len(taken)
                if used + size > self.room and has_read:
                    return part, (index << 32) | offset
                used, has_read = used + size, True
                part.setdefault(area, []).extend(taken)
                offset += len(taken)
                if offset >= len(voxels):
                    break
            offset = 0
        return part, None

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/burst_engine/fire_history"
        if request.method == "DELETE":
            return httpx.Response(200, json={})
        params = dict(request.url.params)
        self.requests.append(params)
        body = self.reply(params)
        self.after_page(self, len(self.requests))
        return httpx.Response(200, json=body)

    def client(self) -> FeagiClient:
        return client_on(self.handler)


def client_on(handler: Callable[[httpx.Request], httpx.Response]) -> FeagiClient:
    client = FeagiClient(host="localhost", port=8000)
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client
