"""Burst-exact spike recording from FEAGI's fire history (Fire Ledger).

``GET /v1/burst_engine/fire_history`` returns one frame per burst per area (explicit empty
frames for silent bursts), so frames of different areas line up by burst number. The first
read of an area subscribes it to the Fire Ledger (window = the ``bursts`` asked for), so a
recording is: subscribe, wait, read, release. Reads are capped at ``READ_WINDOW`` bursts (the
service resolves coordinates under the NPU lock) and repeated before the window or the
server's idle TTL runs out, then merged by burst number. Each repeat starts after the last
burst read (an older server ignores that and sends the latest window). A burst that was not
read for some area is a gap.

:class:`LedgerCollector` is shared by ``record_spikes`` and the landing check of
``hold_stimulus``. It only needs a client with ``get_fire_history``, ``acquire_fire_history``,
``release_fire_history``, ``get_burst_counter`` and ``get_burst_engine_config``.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import csv
import json
import logging
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger("feagi_mcp")

MAX_AREAS = 64
MAX_BURSTS = 20_000
# MCP clients cut a tool call that runs too long (one client was measured once cutting at
# about 60 s with "Request timed out"). A foreground recording longer than this is refused
# and pointed at ``background=True``, which returns at once.
FOREGROUND_BUDGET_S = 50.0
READ_WINDOW = 500
WINDOW_SLACK = 100
RE_READ_FRACTION = 0.5
MAX_GAPS_LISTED = 50
MAX_RUNS_LISTED = 20
TOP_VOXELS = 8
TOP_PATTERNS = 8
# Assistant reply budget (workspace rule "Watch feagi-mcp token cost"), same 20 KB cap as
# run_stimulus_protocol. A saved get_spike_recording reply is indent-2 JSON; that form of a
# 10,000-burst, 7-area recording with max_runs=500 was 285.5 KB. The check uses the larger
# of that form and the default encoding, including the get_spike_recording wrapper.
SPIKE_REPLY_BUDGET_BYTES = 20_000
DEFAULT_TTL_S = 300.0
# Fire kinds as FEAGI reports them (``fire_kind_names`` in the fire_history payload overrides).
DEFAULT_FIRE_KIND_NAMES = {
    0: "stdp_eligible",
    1: "episodic_memory",
    2: "chain_recall",
    3: "associative_recall",
}


class LedgerClient(Protocol):
    """The client surface the collector uses."""

    async def get_fire_history(
        self, area_ids: list[str], bursts: int, since: int | None = None
    ) -> dict[str, Any]: ...
    def acquire_fire_history(self, area_ids: list[str]) -> None: ...
    async def release_fire_history(self, area_ids: list[str]) -> None: ...
    async def get_burst_counter(self) -> dict[str, Any]: ...
    async def get_burst_engine_config(self) -> dict[str, Any]: ...


class LedgerCollector:
    """Subscribe areas, keep reading their frames, and merge them by burst number."""

    def __init__(self, client: LedgerClient, area_ids: list[str], window: int = READ_WINDOW):
        self.client = client
        self.area_ids = list(area_ids)
        self.window = max(1, min(int(window), READ_WINDOW))
        self.interval_s = 0.005
        self.ttl_s = DEFAULT_TTL_S
        self.start_burst: int | None = None
        self.last_read_burst: int | None = None
        self.names: dict[str, str] = {}
        # Ring-buffer size (bursts kept) the server reports per area; used to explain a refusal.
        self.ledger_windows: dict[str, int] = {}
        # frames[area_id][burst] = (voxels, memory_neuron_ids, voxel_fire_kinds, memory_fire_kinds);
        # the kind lists are empty when the server does not report fire kinds.
        self.frames: dict[str, dict[int, tuple[Any, ...]]] = {a: {} for a in self.area_ids}
        self.fire_kind_names: dict[int, str] = dict(DEFAULT_FIRE_KIND_NAMES)
        self.error: dict[str, Any] | None = None
        self._acquired = False
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    @property
    def reread_s(self) -> float:
        """Seconds between reads: before the window fills and before the TTL expires."""
        return max(0.05, min(RE_READ_FRACTION * self.window * self.interval_s, self.ttl_s / 2))

    async def start(self) -> dict[str, Any] | None:
        """Subscribe the areas. Returns an error payload, or None when subscribed."""
        cfg = await self.client.get_burst_engine_config()
        interval = cfg.get("burst_interval_seconds")
        if isinstance(interval, (int, float)) and interval > 0:
            self.interval_s = float(interval)
        self.client.acquire_fire_history(self.area_ids)
        self._acquired = True
        payload = await self.client.get_fire_history(self.area_ids, self.window)
        if not self._ingest(payload):
            await self.close()
            return self.error
        ttl = payload.get("subscription_ttl_s")
        if isinstance(ttl, (int, float)) and ttl > 0:
            self.ttl_s = float(ttl)
        self.start_burst = self.last_read_burst
        return None

    def _ingest(self, payload: dict[str, Any]) -> bool:
        areas = payload.get("areas")
        current = payload.get("current_burst")
        if payload.get("error") or not isinstance(areas, dict) or not isinstance(current, int):
            self.error = (
                payload
                if payload.get("error")
                else {
                    "error": "unexpected fire_history payload",
                    "keys": sorted(payload),
                }
            )
            return False
        names = payload.get("fire_kind_names")
        if isinstance(names, dict):
            for k, v in names.items():
                if isinstance(v, str) and str(k).lstrip("-").isdigit():
                    self.fire_kind_names[int(k)] = v
        for area_id, entry in areas.items():
            if area_id not in self.frames or not isinstance(entry, dict):
                continue
            if isinstance(entry.get("name"), str):
                self.names[area_id] = entry["name"]
            window = entry.get("window")
            if isinstance(window, int) and not isinstance(window, bool) and window > 0:
                self.ledger_windows[area_id] = window
            for frame in entry.get("frames") or []:
                if not isinstance(frame, dict) or not isinstance(frame.get("burst"), int):
                    continue
                voxels = [list(map(int, v)) for v in frame.get("voxels") or []]
                self.frames[area_id][frame["burst"]] = (
                    voxels,
                    [int(n) for n in frame.get("memory_neuron_ids") or []],
                    [int(k) for k in frame.get("voxel_fire_kinds") or []],
                    [int(k) for k in frame.get("memory_fire_kinds") or []],
                )
        self.last_read_burst = current
        return True

    async def read_once(self) -> bool:
        """Read on from the last read and merge. False (error kept) when the read failed."""
        since = None if self.last_read_burst is None else self.last_read_burst + 1
        payload = await self.client.get_fire_history(self.area_ids, self.window, since=since)
        return self._ingest(payload)

    def begin_pump(self) -> None:
        """Start the background re-reader (call after :meth:`start`)."""
        self._stop.clear()
        self._task = asyncio.create_task(self._pump())

    async def _pump(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.reread_s)
            except asyncio.TimeoutError:
                if not await self.read_once():
                    logger.warning("fire_history re-read failed: %s", self.error)

    async def finish(self) -> None:
        """Stop the re-reader, take the final read, and release the subscription."""
        self._stop.set()
        if self._task is not None:
            await self._task
            self._task = None
        try:
            await self.read_once()
        finally:
            await self.close()

    async def close(self) -> None:
        """Release the subscription (idempotent)."""
        if self._acquired:
            self._acquired = False
            try:
                await self.client.release_fire_history(self.area_ids)
            except Exception as e:  # noqa: BLE001 - a failed release must not mask the result
                logger.warning("fire_history release failed: %s", e)


def expand_region_refs(
    refs: list[str], regions: dict[str, Any]
) -> tuple[list[str], list[dict[str, Any]], str | None]:
    """Replace refs naming a brain region by its member area ids (child regions included).

    ``regions`` is the ``regions_members`` payload. A ref matches a region by id, or by an
    exact unique ``title``. Other refs pass through. Returns ``(refs, expanded, error)`` where
    ``expanded`` lists ``{region, areas}`` per expansion; the order is kept and duplicates drop.
    """
    from feagi_mcp.region_circuit import collect_member_areas

    by_title: dict[str, list[str]] = {}
    for rid, entry in regions.items():
        if isinstance(entry, dict) and isinstance(entry.get("title"), str):
            by_title.setdefault(entry["title"].strip(), []).append(rid)
    out: list[str] = []
    expanded: list[dict[str, Any]] = []
    for ref in refs:
        region_id = ref if ref in regions else None
        if region_id is None and len(by_title.get(ref, [])) == 1:
            region_id = by_title[ref][0]
        elif region_id is None and len(by_title.get(ref, [])) > 1:
            return refs, expanded, f"region title '{ref}' matches several regions; use a region id"
        if region_id is None:
            out.append(ref)
            continue
        members, _visited = collect_member_areas(regions, region_id, True)
        expanded.append({"region": region_id, "areas": len(members)})
        out.extend(members)
    return list(dict.fromkeys(out)), expanded, None


def fire_kind_name(collector: LedgerCollector, kind: int) -> str:
    """Name of a fire kind value (``kind_<n>`` when the server named none)."""
    return collector.fire_kind_names.get(kind, f"kind_{kind}")


def _kinds(frame: tuple[Any, ...], i: int, n: int) -> list[int | None]:
    """Fire kinds of a frame's voxel (i=2) or memory (i=3) spikes; None where unreported."""
    kinds = list(frame[i]) if len(frame) > i else []
    return [kinds[j] if j < len(kinds) else None for j in range(n)]


def runs_of(bursts: list[int]) -> list[list[int]]:
    """Consecutive-burst runs ``[[start, end], ...]`` of a sorted burst list."""
    runs: list[list[int]] = []
    for b in bursts:
        if runs and b == runs[-1][1] + 1:
            runs[-1][1] = b
        else:
            runs.append([b, b])
    return runs


MAX_MODAL_VOXELS_LISTED = 32


def run_length_stats(runs: list[list[int]]) -> dict[str, Any]:
    """Lengths of ``[start, end]`` runs: count, min, median, p90, and max.

    ``median`` is ``statistics.median`` (the mean of the two central lengths when the
    count is even). ``p90`` is the nearest-rank percentile: the sorted length at
    ``ceil(0.9 * count) - 1``. Stats cover every run. ``max_runs`` does not apply here.
    An empty list leaves the four values null and count 0.
    """
    if not runs:
        return {"count": 0, "min": None, "median": None, "p90": None, "max": None}
    lengths = sorted((end - start + 1) for start, end in runs)
    n = len(lengths)
    p90_at = min(n - 1, max(0, math.ceil(0.9 * n) - 1))
    return {
        "count": n,
        "min": lengths[0],
        "median": statistics.median(lengths),
        "p90": lengths[p90_at],
        "max": lengths[-1],
    }


def _pattern_record(
    pattern: frozenset[tuple[int, int, int]], bursts: list[int], fired: int, observed: int
) -> dict[str, Any]:
    """One firing pattern: voxels, burst count, and shares of fired and observed bursts."""
    return {
        "voxel_count": len(pattern),
        "voxels": [list(v) for v in sorted(pattern)],
        "count": len(bursts),
        "share_of_fired": round(len(bursts) / fired, 4) if fired else None,
        "share_of_observed": round(len(bursts) / observed, 4) if observed else None,
        "first_burst": bursts[0],
        "last_burst": bursts[-1],
    }


def _top_pattern(record: dict[str, Any]) -> dict[str, Any]:
    """Pattern totals for the inline reply: count and voxel count, not the voxel list."""
    return {
        "count": record["count"],
        "voxel_count": record["voxel_count"],
        "share_of_fired": record["share_of_fired"],
        "share_of_observed": record["share_of_observed"],
    }


def modal_pattern_summary(
    frames: dict[int, tuple[Any, ...]], observed: list[int], max_runs: int = MAX_RUNS_LISTED
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Modal firing pattern of one area over its ``observed`` bursts.

    A pattern is the set of voxels that fired in one burst (memory neurons have no voxel and
    are left out); a burst with no voxel is an empty burst, not a pattern. ``modal`` is the
    most common pattern (ties go to the earliest first burst) with its burst count and share
    of the non-empty bursts and of all observed bursts. ``top_patterns`` is the ``TOP_PATTERNS``
    patterns by that count, with counts only. Empty bursts are runs of consecutive observed
    bursts (``empty_runs`` inlined up to ``max_runs``; ``empty_run_lengths`` covers every run).

    Returns ``(inline, detail)``. ``detail`` holds every empty run and every pattern, including
    voxel lists, for the detail file. ``max_runs`` bounds only the inlined ``empty_runs`` list.
    """
    counts: dict[frozenset[tuple[int, int, int]], list[int]] = {}
    empty: list[int] = []
    for b in observed:
        pattern = frozenset((v[0], v[1], v[2]) for v in frames[b][0])
        if pattern:
            counts.setdefault(pattern, []).append(b)
        else:
            empty.append(b)
    fired = sum(len(v) for v in counts.values())
    runs = runs_of(empty)
    observed_n = len(observed)
    ranked = sorted(counts.items(), key=lambda kv: (-len(kv[1]), kv[1][0]))
    records = [_pattern_record(pattern, bursts, fired, observed_n) for pattern, bursts in ranked]
    out: dict[str, Any] = {
        "distinct_patterns": len(counts),
        "top_patterns": [_top_pattern(record) for record in records[:TOP_PATTERNS]],
        "empty_bursts": len(empty),
        "empty_run_count": len(runs),
        "empty_run_lengths": run_length_stats(runs),
        "longest_empty_run": max((r[1] - r[0] + 1 for r in runs), default=0),
        "empty_runs": runs[:max_runs],
        "empty_runs_truncated": len(runs) > max_runs,
        "modal": None,
    }
    if records:
        winner = records[0]
        voxels = winner["voxels"]
        out["modal"] = {
            "voxel_count": winner["voxel_count"],
            "voxels": voxels[:MAX_MODAL_VOXELS_LISTED],
            "voxels_truncated": len(voxels) > MAX_MODAL_VOXELS_LISTED,
            "bursts": winner["count"],
            "share_of_fired": winner["share_of_fired"],
            "share_of_observed": winner["share_of_observed"],
            "first_burst": winner["first_burst"],
            "last_burst": winner["last_burst"],
        }
    detail = {"empty_runs": runs, "patterns": records}
    return out, detail


def summarize_frames(
    collector: LedgerCollector,
    first: int,
    last: int,
    max_runs: int = MAX_RUNS_LISTED,
    modal: bool = False,
) -> dict[str, Any]:
    """Per-area summary of the frames in bursts ``first..last`` (inclusive).

    With ``modal`` each area also carries ``modal_pattern`` (see :func:`modal_pattern_summary`).
    ``run_lengths`` covers every fire run. ``runs`` is capped by ``max_runs``; the uncapped
    runs, empty runs, and patterns are on ``_detail`` for :func:`bound_spike_reply`.
    """
    window = range(first, last + 1)
    seen_any: set[int] = set()
    areas: dict[str, Any] = {}
    detail_areas: dict[str, Any] = {}
    for area_id in collector.area_ids:
        frames = collector.frames[area_id]
        observed = [b for b in window if b in frames]
        seen_any.update(observed)
        fired = [b for b in observed if frames[b][0] or frames[b][1]]
        voxel_counts: dict[tuple[int, int, int], int] = {}
        memory_counts: dict[int, int] = {}
        kind_counts: dict[int, int] = {}
        spikes = 0
        for b in fired:
            voxels, memory = frames[b][0], frames[b][1]
            spikes += len(voxels) + len(memory)
            for k in _kinds(frames[b], 2, len(voxels)) + _kinds(frames[b], 3, len(memory)):
                if k is not None:
                    kind_counts[k] = kind_counts.get(k, 0) + 1
            for n in memory:
                memory_counts[n] = memory_counts.get(n, 0) + 1
            for v in voxels:
                key = (v[0], v[1], v[2])
                voxel_counts[key] = voxel_counts.get(key, 0) + 1
        n_obs = len(observed)
        top = sorted(voxel_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_VOXELS]
        top_memory = sorted(memory_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_VOXELS]
        runs = runs_of(fired)
        top_voxels = [
            {
                "voxel": list(k),
                "count": c,
                "fraction": round(c / n_obs, 4) if n_obs else None,
            }
            for k, c in top
        ]
        areas[area_id] = {
            "name": collector.names.get(area_id, ""),
            "bursts_observed": n_obs,
            "fired_bursts": len(fired),
            "fire_fraction": round(len(fired) / n_obs, 4) if n_obs else None,
            "total_spikes": spikes,
            # dynamic memory neurons have no voxel: counted here and in total_spikes, not in
            # top_voxels
            "memory_spikes": sum(memory_counts.values()),
            # spikes per fire kind name (empty when the server reports no fire kinds)
            "fire_kind_counts": {
                fire_kind_name(collector, k): c for k, c in sorted(kind_counts.items())
            },
            "top_memory_neurons": [
                {
                    "neuron_id": nid,
                    "count": c,
                    "fraction": round(c / n_obs, 4) if n_obs else None,
                }
                for nid, c in top_memory
            ],
            "first_fire_burst": fired[0] if fired else None,
            "last_fire_burst": fired[-1] if fired else None,
            "run_count": len(runs),
            "run_lengths": run_length_stats(runs),
            # max_runs bounds this inline list only. The full list stays on _detail.
            "runs": runs[:max_runs],
            "runs_truncated": len(runs) > max_runs,
            "top_voxels": top_voxels,
        }
        detail_area: dict[str, Any] = {"runs": runs, "top_voxels": top_voxels}
        if modal:
            public_modal, modal_detail = modal_pattern_summary(frames, observed, max_runs)
            areas[area_id]["modal_pattern"] = public_modal
            detail_area.update(modal_detail)
        detail_areas[area_id] = detail_area
    gaps = [b for b in window if any(b not in collector.frames[a] for a in collector.area_ids)]
    return {
        "areas": areas,
        "bursts_observed": len(seen_any),
        "gap_count": len(gaps),
        "gaps": gaps[:MAX_GAPS_LISTED],
        "_detail": {"areas": detail_areas, "gaps": gaps},
    }


def write_spikes_csv(collector: LedgerCollector, first: int, last: int, path: str) -> int:
    """Write one row per spike to ``path``; returns the row count."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "burst",
                "area_id",
                "area_name",
                "x",
                "y",
                "z",
                "memory_neuron_id",
                "fire_kind",
                "fire_kind_name",
            ]
        )
        for burst in range(first, last + 1):
            for area_id in collector.area_ids:
                frame = collector.frames[area_id].get(burst)
                if not frame:
                    continue
                name = collector.names.get(area_id, "")
                vk = _kinds(frame, 2, len(frame[0]))
                mk = _kinds(frame, 3, len(frame[1]))

                def kind_cols(k: int | None) -> list[Any]:
                    return ["", ""] if k is None else [k, fire_kind_name(collector, k)]

                for (x, y, z), k in zip(frame[0], vk, strict=True):
                    writer.writerow([burst, area_id, name, x, y, z, "", *kind_cols(k)])
                    rows += 1
                for neuron_id, k in zip(frame[1], mk, strict=True):
                    writer.writerow([burst, area_id, name, "", "", "", neuron_id, *kind_cols(k)])
                    rows += 1
    return rows


def validate_record_args(
    area_ids: list[str], bursts: Any, max_runs: Any, start_at_burst: Any = None
) -> str | None:
    """Error message for bad ``record_spikes`` arguments, or None."""
    if start_at_burst is not None and (
        not isinstance(start_at_burst, int)
        or isinstance(start_at_burst, bool)
        or start_at_burst < 0
    ):
        return "start_at_burst must be an int >= 0 (an absolute burst number)"
    if not isinstance(max_runs, int) or isinstance(max_runs, bool) or max_runs < 0:
        return "max_runs must be an int >= 0"
    if not area_ids:
        return "areas must be non-empty"
    if len(area_ids) > MAX_AREAS:
        return f"at most {MAX_AREAS} areas per recording"
    if not isinstance(bursts, int) or isinstance(bursts, bool) or not 1 <= bursts <= MAX_BURSTS:
        return f"bursts must be an int in 1..{MAX_BURSTS}"
    return None


def spike_reply_bytes(result: dict[str, Any]) -> int:
    """UTF-8 size of ``result`` as ``get_spike_recording`` returns it.

    The larger of default JSON and indent-2 JSON. Indent-2 is the saved tool-reply
    form (a 10,000-burst recording was 285.5 KB that way). The wrapper is the
    recording id, state, area list, and ``bursts_requested`` around ``result``.
    """
    areas = result.get("areas")
    wrapped = {
        "recording_id": "0" * 12,
        "state": "done",
        "areas": list(areas) if isinstance(areas, dict) else [],
        "bursts_requested": result.get("bursts_requested"),
        "result": result,
    }
    default = len(json.dumps(wrapped).encode("utf-8"))
    pretty = len(json.dumps(wrapped, indent=2).encode("utf-8"))
    return max(default, pretty)


def _write_spike_detail(detail: dict[str, Any]) -> str:
    """Write full runs and patterns to a new JSON file and return its path.

    Same convention as the stimulus replies: a temp JSON file, path returned on
    ``detail_path``, and the lists left out of the assistant reply.
    """
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix="feagi-spike-record-",
        suffix=".json",
        delete=False,
    ) as handle:
        json.dump(detail, handle)
        return handle.name


def _drop_run_lists(reply: dict[str, Any]) -> bool:
    """Clear inlined fire-run and empty-run lists. True when one was non-empty."""
    removed = False
    areas = reply.get("areas")
    if not isinstance(areas, dict):
        return False
    for area in areas.values():
        if not isinstance(area, dict):
            continue
        runs = area.get("runs")
        if isinstance(runs, list) and runs:
            area["runs"] = []
            area["runs_truncated"] = True
            removed = True
        modal = area.get("modal_pattern")
        if not isinstance(modal, dict):
            continue
        empty = modal.get("empty_runs")
        if isinstance(empty, list) and empty:
            modal["empty_runs"] = []
            modal["empty_runs_truncated"] = True
            removed = True
    return removed


def _drop_heavy_inline(reply: dict[str, Any]) -> None:
    """Drop capped voxel and gap lists after the run lists are already gone."""
    areas = reply.get("areas")
    if isinstance(areas, dict):
        for area in areas.values():
            if not isinstance(area, dict):
                continue
            area.pop("top_voxels", None)
            area.pop("top_memory_neurons", None)
            modal = area.get("modal_pattern")
            if not isinstance(modal, dict):
                continue
            winner = modal.get("modal")
            if isinstance(winner, dict):
                winner.pop("voxels", None)
    if isinstance(reply.get("gaps"), list) and reply["gaps"]:
        reply.pop("gaps", None)


def bound_spike_reply(result: dict[str, Any]) -> dict[str, Any]:
    """Keep a spike summary under the assistant budget.

    ``max_runs`` already capped the inlined ``runs`` and ``empty_runs`` lists (see
    :func:`summarize_frames`). That cap is not the storage cap: ``_detail`` still holds
    every run and every pattern. When the ``get_spike_recording`` form would pass
    :data:`SPIKE_REPLY_BUDGET_BYTES`, those lists are cleared, ``truncated`` is set, and
    ``detail_path`` names the file with the full lists. Run-length stats stay in the reply
    and still cover every run. A summary with no ``areas`` dict is returned unchanged
    apart from dropping ``_detail``.
    """
    detail = result.get("_detail") if isinstance(result.get("_detail"), dict) else None
    reply = copy.deepcopy({key: value for key, value in result.items() if key != "_detail"})
    if not isinstance(reply.get("areas"), dict) or spike_reply_bytes(reply) <= (
        SPIKE_REPLY_BUDGET_BYTES
    ):
        return reply
    _drop_run_lists(reply)
    if spike_reply_bytes(reply) > SPIKE_REPLY_BUDGET_BYTES:
        _drop_heavy_inline(reply)
    reply["truncated"] = True
    if detail is not None:
        reply["detail_path"] = _write_spike_detail(detail)
    return reply


def budget_error(bursts: int, interval_s: float, budget_s: float) -> str:
    """Why a foreground recording of ``bursts`` is refused at ``interval_s`` per burst."""
    return (
        f"{bursts} bursts at {interval_s:g} s per burst take about {bursts * interval_s:.0f} s, "
        f"longer than one tool call may wait (~{budget_s:g} s); pass background=True and read "
        "the result with get_spike_recording"
    )


MAX_START_BEHIND = READ_WINDOW - WINDOW_SLACK


def start_behind_error(start_at_burst: int, current: int) -> str | None:
    """Why a start burst this far behind the current burst cannot be read, or None."""
    behind = current - start_at_burst
    if behind <= MAX_START_BEHIND:
        return None
    return (
        f"start_at_burst {start_at_burst} is {behind} bursts before the current burst {current}; "
        f"a recording reads at most {MAX_START_BEHIND} bursts back from the Fire Ledger"
    )


def start_not_in_ledger_error(
    collector: LedgerCollector, start_at_burst: int, current: int
) -> str | None:
    """Refusal text when an area has no ledger frame for ``start_at_burst``, else None.

    A start in the future needs no history. A start at or before the current burst needs one
    frame per area for that burst: the ring buffer drops bursts older than its window, and an
    area subscribed after the burst never recorded it. Both are refused, not read from the
    nearest burst.
    """
    if start_at_burst > current:
        return None
    for area_id in collector.area_ids:
        frames = collector.frames.get(area_id, {})
        if start_at_burst in frames:
            continue
        name = collector.names.get(area_id, area_id)
        window = collector.ledger_windows.get(area_id)
        oldest = min(frames) if frames else None
        if window is not None and start_at_burst <= current - window:
            reason = (
                f"older than the Fire Ledger window of area {name} ({window} bursts, so the "
                f"oldest kept burst is {current - window + 1})"
            )
        else:
            reason = (
                f"not in the Fire Ledger of area {name}: no frame for that burst (oldest "
                f"recorded burst {oldest}); the area was subscribed after it"
            )
        return f"start_at_burst {start_at_burst} is {reason}; current burst is {current}"
    return None


async def record_spikes_window(
    client: Any,
    area_ids: list[str],
    bursts: int,
    csv_path: str | None = None,
    max_runs: int = MAX_RUNS_LISTED,
    cancel: asyncio.Event | None = None,
    budget_s: float | None = None,
    modal: bool = False,
    start_at_burst: int | None = None,
) -> dict[str, Any]:
    """Record ``bursts`` bursts of ``area_ids`` and return the compact summary.

    ``start_at_burst`` (absolute burst number, default: the burst after the subscription) is
    the first burst recorded; the window is ``start_at_burst .. start_at_burst + bursts - 1``.
    A future start waits for it. A start at or before the current burst is read from the Fire
    Ledger and refused with an error when that burst is older than the ledger window, more
    than :data:`MAX_START_BEHIND` bursts back, or was never recorded for an area.

    ``cancel`` (optional) ends the wait early; the summary then covers the bursts recorded so
    far and reports ``cancelled``. ``budget_s`` (optional) refuses a window that would take
    longer than that many seconds at the current burst rate. The subscription is always
    released. ``modal`` adds each area's ``modal_pattern`` summary. ``max_runs`` caps inlined
    run lists only; length stats cover every run. A reply over the assistant budget omits
    those lists and sets ``detail_path`` (see :func:`bound_spike_reply`).
    """
    problem = validate_record_args(area_ids, bursts, max_runs, start_at_burst)
    if problem:
        return {"success": False, "error": problem}
    # slack: the last read happens a little after the target burst and must still reach c0 + 1
    window = min(bursts + WINDOW_SLACK, READ_WINDOW)
    if start_at_burst is not None:
        before = (await client.get_burst_counter()).get("burst_counter")
        if not isinstance(before, int):
            return {"success": False, "error": "burst_counter unavailable"}
        too_far = start_behind_error(start_at_burst, before)
        if too_far:
            return {"success": False, "error": too_far}
        # the first read must reach back to the start burst
        window = min(max(window, before - start_at_burst + 1 + WINDOW_SLACK), READ_WINDOW)
    collector = LedgerCollector(client, area_ids, window=window)
    err = await collector.start()
    if err is not None:
        return {"success": False, "error": "fire_history subscription failed", "detail": err}
    now = collector.start_burst or 0
    if start_at_burst is not None:
        refused = start_not_in_ledger_error(collector, start_at_burst, now)
        if refused:
            await collector.close()
            return {"success": False, "error": refused}
    c0 = now if start_at_burst is None else start_at_burst - 1
    target = c0 + bursts
    wait_bursts = bursts if start_at_burst is None else max(target - now, 0)
    if budget_s is not None and wait_bursts * collector.interval_s > budget_s:
        await collector.close()
        return {
            "success": False,
            "error": budget_error(wait_bursts, collector.interval_s, budget_s),
        }
    timed_out = cancelled = False
    try:
        collector.begin_pump()
        deadline = time.monotonic() + wait_bursts * collector.interval_s * 2 + 5.0
        while True:
            counter = (await client.get_burst_counter()).get("burst_counter")
            if not isinstance(counter, int):
                return {"success": False, "error": "burst_counter unavailable"}
            if counter >= target:
                break
            if cancel is not None and cancel.is_set():
                cancelled = True
                break
            if time.monotonic() > deadline:
                timed_out = True
                break
            remaining_s = (target - counter) * collector.interval_s
            pause = min(max(remaining_s, 0.002), 0.1)
            if cancel is None:
                await asyncio.sleep(pause)
            else:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(cancel.wait(), timeout=pause)
    finally:
        await collector.finish()
    last_seen = max((b for frames in collector.frames.values() for b in frames), default=c0)
    # A full run ends at its target, so bursts that could not be read show as gaps.
    first = c0 + 1
    last = min(target, last_seen) if timed_out or cancelled else target
    summary = summarize_frames(collector, first, last, max_runs, modal)
    result: dict[str, Any] = {
        "success": not timed_out and not cancelled and summary["gap_count"] == 0,
        "first_burst": first,
        "last_burst": last,
        "bursts_requested": bursts,
        "timed_out": timed_out,
        "cancelled": cancelled,
        **summary,
        "csv_path": None,
    }
    if csv_path:
        write_spikes_csv(collector, first, last, csv_path)
        result["csv_path"] = str(Path(csv_path).expanduser().resolve())
    return bound_spike_reply(result)
