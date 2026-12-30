"""record_spikes: ledger merging, summary, CSV and subscription lifecycle (mocked FEAGI)."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest

from feagi_mcp.feagi_client import FeagiClient
from feagi_mcp.spike_record import (
    SPIKE_REPLY_BUDGET_BYTES,
    LedgerCollector,
    bound_spike_reply,
    expand_region_refs,
    record_spikes_window,
    runs_of,
    spike_reply_bytes,
    summarize_frames,
)

AREA = "area_a"
OTHER = "area_b"


class FakeLedger:
    """Counter advances 10 bursts per read; area fires on even bursts at voxel (0,0,1)."""

    def __init__(self, drop: set[int] | None = None, ttl: int = 300) -> None:
        self.counter = 1000
        self.drop = drop or set()
        self.ttl = ttl
        self.acquired: list[list[str]] = []
        self.released: list[list[str]] = []
        self.history_calls: list[tuple[list[str], int]] = []

    async def get_burst_engine_config(self) -> dict[str, Any]:
        return {"burst_interval_seconds": 0.001}

    async def get_burst_counter(self) -> dict[str, Any]:
        self.counter += 10
        return {"burst_counter": self.counter}

    def acquire_fire_history(self, area_ids: list[str]) -> None:
        self.acquired.append(list(area_ids))

    async def release_fire_history(self, area_ids: list[str]) -> None:
        self.released.append(list(area_ids))

    async def get_fire_history(
        self,
        area_ids: list[str],
        bursts: int,
        since: int | None = None,  # noqa: ARG002
    ) -> dict[str, Any]:
        self.history_calls.append((list(area_ids), bursts))
        cur = self.counter
        areas = {}
        for a in area_ids:
            frames = []
            for b in range(cur - bursts + 1, cur + 1):
                if b in self.drop:
                    continue
                fires = a == AREA and b % 2 == 0
                frames.append(
                    {"burst": b, "voxels": [[0, 0, 1]] if fires else [], "memory_neuron_ids": []}
                )
            areas[a] = {"cortical_idx": 1, "name": f"name_{a}", "window": bursts, "frames": frames}
        return {
            "current_burst": cur,
            "bursts": bursts,
            "subscription_ttl_s": self.ttl,
            "areas": areas,
        }


def test_runs_of_groups_consecutive_bursts() -> None:
    assert runs_of([1, 2, 3, 7, 9, 10]) == [[1, 3], [7, 7], [9, 10]]
    assert runs_of([]) == []


async def test_record_spikes_summarizes_fire_fraction_and_runs() -> None:
    client = FakeLedger()
    result = await record_spikes_window(client, [AREA, OTHER], bursts=100)
    assert result["success"] is True
    assert result["bursts_requested"] == 100
    assert result["first_burst"] == 1001  # the subscription read saw burst 1000
    assert result["gap_count"] == 0
    a = result["areas"][AREA]
    assert a["name"] == f"name_{AREA}"
    assert a["fire_fraction"] == 0.5
    assert a["fired_bursts"] == result["bursts_observed"] // 2
    assert a["top_voxels"][0]["voxel"] == [0, 0, 1]
    assert a["top_voxels"][0]["fraction"] == 0.5
    assert a["run_count"] == a["fired_bursts"]  # every other burst: runs of length 1
    assert a["run_lengths"]["count"] == a["run_count"]
    assert a["run_lengths"]["median"] == 1  # every fire run is one burst
    assert len(a["runs"]) <= 20
    assert "_detail" not in result
    quiet = result["areas"][OTHER]
    assert quiet["fired_bursts"] == 0 and quiet["first_fire_burst"] is None
    # one acquire and one release for the recording, whatever the number of reads
    assert client.acquired == [[AREA, OTHER]]
    assert client.released == [[AREA, OTHER]]
    assert all(bursts <= 500 for _, bursts in client.history_calls)


async def test_record_spikes_reports_ledger_gaps() -> None:
    client = FakeLedger(drop={1050, 1051})
    result = await record_spikes_window(client, [AREA], bursts=60)
    assert result["success"] is False
    assert result["gaps"] == [1050, 1051]
    assert result["gap_count"] == 2


async def test_record_spikes_validates_arguments_before_any_request() -> None:
    client = FakeLedger()
    assert (await record_spikes_window(client, [], 10))["success"] is False
    assert (await record_spikes_window(client, [AREA], 0))["success"] is False
    assert (await record_spikes_window(client, [AREA], 20001))["success"] is False
    assert (await record_spikes_window(client, [str(i) for i in range(65)], 10))["success"] is False
    assert client.acquired == []


async def test_record_spikes_error_from_subscription_releases() -> None:
    client = FakeLedger()

    async def failing(_ids: list[str], _bursts: int) -> dict[str, Any]:
        return {"error": "HTTP 404", "endpoint": "/v1/burst_engine/fire_history"}

    client.get_fire_history = failing  # type: ignore[method-assign]
    result = await record_spikes_window(client, [AREA], 10)
    assert result["success"] is False and "subscription" in result["error"]
    assert client.released == [[AREA]]


async def test_csv_has_one_row_per_spike(tmp_path: Any) -> None:
    client = FakeLedger()
    path = tmp_path / "spikes.csv"
    result = await record_spikes_window(client, [AREA], bursts=50, csv_path=str(path))
    lines = path.read_text().splitlines()
    assert lines[0] == "burst,area_id,area_name,x,y,z,memory_neuron_id,fire_kind,fire_kind_name"
    assert len(lines) - 1 == result["areas"][AREA]["total_spikes"]
    assert lines[1].split(",")[1:] == [AREA, f"name_{AREA}", "0", "0", "1", "", "", ""]
    assert result["csv_path"] == str(path.resolve())


async def test_collector_rereads_before_ttl_expires() -> None:
    # 0.8 * window * interval = 0.4 s, ttl / 2 = 0.25 s: the shorter one paces the re-reads
    client = FakeLedger(ttl=0.5)  # type: ignore[arg-type]
    collector = LedgerCollector(client, [AREA], window=500)
    assert await collector.start() is None
    assert collector.ttl_s == 0.5
    assert collector.reread_s == 0.25
    await collector.close()


def test_summary_counts_memory_neurons_as_spikes() -> None:
    collector = LedgerCollector(FakeLedger(), [AREA])  # type: ignore[arg-type]
    collector.frames[AREA] = {1: ([], [7]), 2: ([], []), 3: ([[1, 2, 3]], [])}
    out = summarize_frames(collector, 1, 3)["areas"][AREA]
    assert out["total_spikes"] == 2 and out["fired_bursts"] == 2
    assert out["fire_fraction"] == round(2 / 3, 4)
    assert out["memory_spikes"] == 1
    assert out["top_memory_neurons"] == [{"neuron_id": 7, "count": 1, "fraction": round(1 / 3, 4)}]


async def test_client_refcount_deletes_only_when_last_user_releases() -> None:
    client = FeagiClient()
    calls: list[dict[str, Any]] = []

    class Http:
        async def delete(self, _url: str, params: dict[str, str]) -> None:
            calls.append(params)

    client._client = Http()  # type: ignore[assignment]
    client.acquire_fire_history(["a", "b"])
    client.acquire_fire_history(["a"])
    await client.release_fire_history(["a", "b"])
    assert calls == [{"areas": "b"}]  # 'a' still has a user
    await client.release_fire_history(["a"])
    assert calls == [{"areas": "b"}, {"areas": "a"}]


async def test_max_runs_lists_more_runs_and_reports_truncation() -> None:
    default = await record_spikes_window(FakeLedger(), [AREA], bursts=100)
    first = default["areas"][AREA]
    assert first["run_count"] > 20 and len(first["runs"]) == 20 and first["runs_truncated"] is True
    everything = await record_spikes_window(FakeLedger(), [AREA], bursts=100, max_runs=1000)
    area = everything["areas"][AREA]
    assert len(area["runs"]) == area["run_count"] and area["runs_truncated"] is False
    none = await record_spikes_window(FakeLedger(), [AREA], bursts=100, max_runs=0)
    assert none["areas"][AREA]["runs"] == []
    bad = await record_spikes_window(FakeLedger(), [AREA], bursts=100, max_runs=-1)
    assert bad["success"] is False


def test_expand_region_refs_replaces_regions_by_id_or_title_with_members() -> None:
    regions = {
        "r1": {"title": "Ring", "areas": ["a1", "a2"], "regions": ["r2"]},
        "r2": {"title": "Sub", "areas": ["a3", "a1"], "regions": []},
    }
    refs, expanded, error = expand_region_refs(["r1", "x", "Sub"], regions)
    assert error is None
    assert refs == ["a1", "a2", "a3", "x"]
    assert expanded == [{"region": "r1", "areas": 3}, {"region": "r2", "areas": 2}]


def test_expand_region_refs_rejects_ambiguous_title() -> None:
    regions = {"r1": {"title": "Dup", "areas": []}, "r2": {"title": "Dup", "areas": []}}
    _refs, _expanded, error = expand_region_refs(["Dup"], regions)
    assert error and "several regions" in error


async def test_client_record_spikes_expands_region_before_the_cap() -> None:
    client = FeagiClient()
    members = [f"a{i}" for i in range(40)]

    async def regions() -> dict[str, Any]:
        return {"r1": {"title": "Big", "areas": members, "regions": []}}

    async def resolve(*refs: str) -> tuple[list[str], None]:
        return list(refs), None

    seen: dict[str, Any] = {}

    async def fake_window(_c: Any, ids: list[str], *_a: Any, **_k: Any) -> dict[str, Any]:
        seen["ids"] = ids
        return {"success": True}

    client.get_regions_members = regions  # type: ignore[method-assign]
    client._resolve_area_refs = resolve  # type: ignore[method-assign]
    import feagi_mcp.feagi_client as fc

    original = fc.record_spikes_window
    fc.record_spikes_window = fake_window  # type: ignore[assignment]
    try:
        result = await client.record_spikes(["Big"], 10)
    finally:
        fc.record_spikes_window = original
    assert seen["ids"] == sorted(members)
    assert result["regions_expanded"] == [{"region": "r1", "areas": 40}]


async def test_budget_refuses_a_window_longer_than_one_call_and_releases() -> None:
    client = FakeLedger()  # 0.001 s per burst
    result = await record_spikes_window(client, [AREA], bursts=2000, budget_s=1.0)
    assert result["success"] is False and "background=True" in result["error"]
    assert client.released == [[AREA]]
    ok = await record_spikes_window(FakeLedger(), [AREA], bursts=100, budget_s=1.0)
    assert ok["success"] is True


async def test_cancel_ends_the_window_early_with_a_partial_summary() -> None:
    client = FakeLedger()
    cancel = asyncio.Event()
    cancel.set()
    result = await record_spikes_window(client, [AREA], bursts=10_000, cancel=cancel)
    assert result["cancelled"] is True and result["success"] is False
    assert result["last_burst"] < result["first_burst"] + 10_000 - 1
    assert client.released == [[AREA]]


def _client_on(fake: FakeLedger) -> FeagiClient:
    client = FeagiClient()

    async def resolve_spike_areas(areas: Any) -> tuple[list[str], list[Any], None]:
        return list(areas), [], None

    client.resolve_spike_areas = resolve_spike_areas  # type: ignore[method-assign]
    for name in (
        "get_burst_engine_config",
        "get_burst_counter",
        "get_fire_history",
        "acquire_fire_history",
        "release_fire_history",
    ):
        setattr(client, name, getattr(fake, name))
    return client


async def test_foreground_record_spikes_refuses_past_the_call_budget() -> None:
    fake = FakeLedger()

    async def slow_config() -> dict[str, Any]:
        return {"burst_interval_seconds": 0.005}

    fake.get_burst_engine_config = slow_config  # type: ignore[method-assign]
    client = _client_on(fake)
    result = await client.record_spikes([AREA], 20_000)
    assert result["success"] is False and "get_spike_recording" in result["error"]


async def test_background_record_spikes_returns_at_once_and_reports_the_summary() -> None:
    fake = FakeLedger()
    client = _client_on(fake)
    started = await client.record_spikes([AREA], 100, background=True)
    assert started["background"] is True and started["state"] == "running"
    rid = started["recording_id"]
    await client._recordings[rid]["_task"]
    done = await client.get_spike_recording(rid)
    assert done["state"] == "done"
    assert done["result"]["areas"][AREA]["bursts_observed"] == 100
    assert done["result"]["areas"][AREA]["run_lengths"]["count"] > 0
    assert "_detail" not in done["result"]
    assert "_task" not in done and "_cancel" not in done
    listing = await client.get_spike_recording()
    assert listing["recordings"][0]["recording_id"] == rid
    assert "error" in await client.get_spike_recording("nope")
    bad = await client.record_spikes([AREA], 0, background=True)
    assert bad["success"] is False and not client._recordings.get("x")
    assert len(client._recordings) == 1


async def test_background_record_spikes_cancel_returns_partial_result() -> None:
    fake = FakeLedger()

    async def counter() -> dict[str, Any]:
        fake.counter += 1  # slow enough that the window is still running at cancel
        return {"burst_counter": fake.counter}

    fake.get_burst_counter = counter  # type: ignore[method-assign]
    client = _client_on(fake)
    started = await client.record_spikes([AREA], 20_000, background=True)
    await asyncio.sleep(0.05)
    cancelled = await client.get_spike_recording(started["recording_id"], cancel=True)
    assert cancelled["state"] == "cancelled"
    assert cancelled["result"]["cancelled"] is True
    assert fake.released == [[AREA]]


async def test_fire_kind_in_summary_and_csv(tmp_path: Any) -> None:
    class KindLedger(FakeLedger):
        async def get_fire_history(
            self,
            area_ids: list[str],
            bursts: int,
            since: int | None = None,  # noqa: ARG002
        ) -> dict[str, Any]:
            payload = await super().get_fire_history(area_ids, bursts)
            payload["fire_kind_names"] = {"0": "stdp_eligible", "1": "episodic_memory"}
            for entry in payload["areas"].values():
                for frame in entry["frames"]:
                    frame["voxel_fire_kinds"] = [0] * len(frame["voxels"])
                    if frame["voxels"]:
                        frame["memory_neuron_ids"] = [50_000_000, 50_000_001]
                        frame["memory_fire_kinds"] = [1, 0]
            return payload

    path = tmp_path / "kinds.csv"
    result = await record_spikes_window(KindLedger(), [AREA], bursts=50, csv_path=str(path))
    counts = result["areas"][AREA]["fire_kind_counts"]
    assert set(counts) == {"stdp_eligible", "episodic_memory"}
    assert counts["episodic_memory"] > 0 and counts["stdp_eligible"] > counts["episodic_memory"]
    rows = [line.split(",") for line in path.read_text().splitlines()[1:]]
    assert {(r[7], r[8]) for r in rows} == {("0", "stdp_eligible"), ("1", "episodic_memory")}
    assert len(rows) == result["areas"][AREA]["total_spikes"]


def test_modal_pattern_summary_reports_share_empty_runs_and_distinct_patterns() -> None:
    collector = LedgerCollector(FakeLedger(), [AREA])  # type: ignore[arg-type]
    a, b = [[0, 0, 1], [0, 0, 2]], [[0, 0, 3]]
    collector.frames[AREA] = {
        1: (a, []),
        2: ([], []),
        3: (list(reversed(a)), []),  # same set, other order: same pattern
        4: ([], []),
        5: ([], []),
        6: (b, []),
        7: (a, [9]),  # memory neuron ignored
    }
    plain = summarize_frames(collector, 1, 7)["areas"][AREA]
    assert "modal_pattern" not in plain
    m = summarize_frames(collector, 1, 7, modal=True)["areas"][AREA]["modal_pattern"]
    assert m["distinct_patterns"] == 2 and m["empty_bursts"] == 3
    assert m["empty_runs"] == [[2, 2], [4, 5]] and m["longest_empty_run"] == 2
    assert m["modal"]["voxels"] == [[0, 0, 1], [0, 0, 2]] and m["modal"]["bursts"] == 3
    assert m["modal"]["share_of_fired"] == 0.75 and m["modal"]["share_of_observed"] == round(
        3 / 7, 4
    )
    assert (m["modal"]["first_burst"], m["modal"]["last_burst"]) == (1, 7)


def test_modal_pattern_of_a_silent_area_has_no_modal() -> None:
    collector = LedgerCollector(FakeLedger(), [AREA])  # type: ignore[arg-type]
    collector.frames[AREA] = {1: ([], []), 2: ([], [])}
    m = summarize_frames(collector, 1, 2, modal=True)["areas"][AREA]["modal_pattern"]
    assert m["modal"] is None and m["distinct_patterns"] == 0 and m["empty_bursts"] == 2


def _median(lengths: list[int]) -> float:
    """Middle length, or the mean of the two central lengths when the count is even."""
    ordered = sorted(lengths)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2


def _p90(lengths: list[int]) -> int:
    """Nearest-rank 90th percentile: sorted length at ceil(0.9 * n) - 1."""
    ordered = sorted(lengths)
    return ordered[math.ceil(0.9 * len(ordered)) - 1]


def _stamp_runs(
    frames: dict[int, tuple[Any, ...]], start: int, lengths: list[int], pattern_at: Any
) -> None:
    """Write one fire run per length, with one silent burst between runs."""
    burst = start
    for index, length in enumerate(lengths):
        voxel = pattern_at(index)
        for _ in range(length):
            frames[burst] = ([list(voxel)], [])
            burst += 1
        burst += 1


def test_large_modal_recording_reply_stays_under_budget() -> None:
    """10,000 bursts, 7 areas, ~800 runs, 111 patterns: reply under 20 KB.

    The inlined ``runs[:max_runs]`` form of this recording is over the budget (the
    measured get_spike_recording reply was 285.5 KB). The bounded reply keeps
    run-length stats of every run, so the median is not the median of the first
    ``max_runs`` runs, and the full lists are only in the detail file.
    """
    first = 350_127
    bursts = 10_000
    last = first + bursts - 1
    max_runs = 500
    lengths = [1] * 247 + [2] * 3 + [3] * 558  # 808 runs; first 500 median is 2.5
    assert len(lengths) == 808
    assert _median(lengths[:max_runs]) == 2.5
    median_area = "area_median"
    busy = [f"area_busy_{i}" for i in range(4)]
    steady = "area_steady"
    quiet = "area_quiet"
    area_ids = [median_area, *busy, steady, quiet]
    assert len(area_ids) == 7
    collector = LedgerCollector(FakeLedger(), area_ids)  # type: ignore[arg-type]
    window = range(first, last + 1)
    for area_id in area_ids:
        collector.names[area_id] = f"name_{area_id}"
        collector.frames[area_id] = {b: ([], []) for b in window}
    _stamp_runs(
        collector.frames[median_area],
        first,
        lengths,
        lambda index: (0, 0, index % 111),
    )
    busy_lengths = [1] * 960
    for area_id in busy:
        _stamp_runs(collector.frames[area_id], first, busy_lengths, lambda _index: (0, 0, 0))
    for burst in window:
        collector.frames[steady][burst] = ([[0, 0, 1]], [])

    summary = summarize_frames(collector, first, last, max_runs=max_runs, modal=True)
    csv_path = "/tmp/feagi-spike-record-fixture.csv"
    header = {
        "success": True,
        "first_burst": first,
        "last_burst": last,
        "bursts_requested": bursts,
        "timed_out": False,
        "cancelled": False,
    }
    unbounded = {**header, **{k: v for k, v in summary.items() if k != "_detail"}}
    unbounded["csv_path"] = csv_path
    before = spike_reply_bytes(unbounded)
    assert before > SPIKE_REPLY_BUDGET_BYTES

    fitted = bound_spike_reply({**header, **summary, "csv_path": csv_path})
    after = spike_reply_bytes(fitted)
    assert after <= SPIKE_REPLY_BUDGET_BYTES
    assert len(json.dumps(fitted).encode("utf-8")) < SPIKE_REPLY_BUDGET_BYTES
    assert "_detail" not in fitted
    assert fitted["truncated"] is True
    assert fitted["csv_path"] == csv_path
    assert fitted["bursts_observed"] == bursts

    area = fitted["areas"][median_area]
    stats = area["run_lengths"]
    assert stats["count"] == 808
    assert stats["min"] == 1
    assert stats["max"] == 3
    assert stats["median"] == _median(lengths) == 3.0
    assert stats["p90"] == _p90(lengths)
    assert area["fired_bursts"] == sum(lengths)
    assert area["total_spikes"] == sum(lengths)
    assert area["runs"] == []
    assert area["runs_truncated"] is True
    assert len(area["runs"]) <= max_runs
    modal = area["modal_pattern"]
    assert modal["distinct_patterns"] == 111
    assert len(modal["top_patterns"]) == 8
    assert modal["empty_runs"] == []
    pattern_counts = [0] * 111
    for index, length in enumerate(lengths):
        pattern_counts[index % 111] += length
    assert modal["top_patterns"][0]["count"] == max(pattern_counts)

    path = Path(str(fitted["detail_path"]))
    try:
        detail = json.loads(path.read_text(encoding="utf-8"))
    finally:
        path.unlink()
    stored = detail["areas"][median_area]
    assert len(stored["runs"]) == 808
    assert len(stored["patterns"]) == 111
    assert max(pattern["count"] for pattern in stored["patterns"]) == max(pattern_counts)
    for area_id in busy:
        assert len(detail["areas"][area_id]["runs"]) == 960
        assert len(fitted["areas"][area_id]["runs"]) <= max_runs


async def test_record_spikes_window_modal_flag() -> None:
    out = await record_spikes_window(FakeLedger(), [AREA], 20, modal=True)
    m = out["areas"][AREA]["modal_pattern"]
    assert m["distinct_patterns"] == 1 and m["modal"]["voxels"] == [[0, 0, 1]]
    assert m["empty_bursts"] > 0
    out = await record_spikes_window(FakeLedger(), [AREA], 20)
    assert "modal_pattern" not in out["areas"][AREA]


class HistoryLedger(FakeLedger):
    """FakeLedger with a real ring buffer: ``window`` bursts kept, nothing before ``floor``.

    ``floor`` is the first burst the area was subscribed for (no frames exist before it, as for
    an area first read after a burst). A frame outside either limit is not returned.
    """

    def __init__(self, window: int = 500, floor: int = 0) -> None:
        super().__init__()
        self.window = window
        self.floor = floor

    async def get_fire_history(
        self,
        area_ids: list[str],
        bursts: int,
        since: int | None = None,  # noqa: ARG002
    ) -> dict[str, Any]:
        payload = await super().get_fire_history(area_ids, bursts)
        cur = payload["current_burst"]
        for entry in payload["areas"].values():
            entry["window"] = self.window
            entry["frames"] = [
                f
                for f in entry["frames"]
                if f["burst"] >= self.floor and f["burst"] > cur - self.window
            ]
        return payload


async def test_start_at_burst_in_the_past_records_that_window_from_the_ledger() -> None:
    client = HistoryLedger()  # the counter reads 1010 before the subscription
    result = await record_spikes_window(client, [AREA], bursts=5, start_at_burst=1000)
    assert result["success"] is True, result
    assert (result["first_burst"], result["last_burst"]) == (1000, 1004)
    assert result["bursts_observed"] == 5 and result["gap_count"] == 0
    assert result["areas"][AREA]["fired_bursts"] == 3  # bursts 1000, 1002, 1004 fire
    assert client.acquired == [[AREA]] and client.released == [[AREA]]
    # the first read reaches back to the start burst
    assert client.history_calls[0][1] >= 1010 - 1000 + 1


async def test_start_at_burst_in_the_future_waits_for_it() -> None:
    client = HistoryLedger()
    result = await record_spikes_window(client, [AREA], bursts=5, start_at_burst=1050)
    assert result["success"] is True, result
    assert (result["first_burst"], result["last_burst"]) == (1050, 1054)


async def test_start_at_burst_older_than_the_ledger_window_is_refused() -> None:
    client = HistoryLedger(window=50)
    result = await record_spikes_window(client, [AREA], bursts=5, start_at_burst=950)
    assert result["success"] is False
    assert "older than the Fire Ledger window" in result["error"]
    assert "oldest kept burst is 961" in result["error"]
    assert "first_burst" not in result  # nothing is read from a nearby burst instead
    assert client.released == [[AREA]]


async def test_start_at_burst_before_the_area_was_recorded_is_refused() -> None:
    client = HistoryLedger(floor=1005)
    result = await record_spikes_window(client, [AREA], bursts=5, start_at_burst=1000)
    assert result["success"] is False
    assert (
        "not in the Fire Ledger" in result["error"]
        and "oldest recorded burst 1005" in (result["error"])
    )
    assert client.released == [[AREA]]


async def test_start_at_burst_too_far_back_to_read_is_refused_before_subscribing() -> None:
    client = HistoryLedger()
    result = await record_spikes_window(client, [AREA], bursts=5, start_at_burst=500)
    assert result["success"] is False and "reads at most" in result["error"]
    assert client.acquired == []


@pytest.mark.parametrize("bad", [-1, True, "1000", 1000.5])
async def test_start_at_burst_must_be_a_non_negative_int(bad: Any) -> None:
    client = HistoryLedger()
    result = await record_spikes_window(client, [AREA], bursts=5, start_at_burst=bad)
    assert result["success"] is False and "start_at_burst" in result["error"]
    assert client.acquired == [] and client.history_calls == []


async def test_foreground_budget_counts_the_wait_for_a_future_start() -> None:
    near = await record_spikes_window(HistoryLedger(), [AREA], bursts=10, budget_s=1.0)
    assert near["success"] is True
    client = HistoryLedger()  # 0.001 s per burst: a start 2000 bursts ahead waits about 2 s
    far = await record_spikes_window(
        client, [AREA], bursts=10, budget_s=1.0, start_at_burst=1010 + 2000
    )
    assert far["success"] is False and "background=True" in far["error"]
    assert client.released == [[AREA]]


async def test_record_spikes_passes_start_at_burst_to_foreground_and_background() -> None:
    client = FeagiClient()
    seen: list[Any] = []

    async def resolve(*refs: str) -> tuple[list[str], None]:
        return list(refs), None

    async def regions() -> dict[str, Any]:
        return {}

    async def fake_window(_c: Any, _ids: list[str], *_a: Any, **kw: Any) -> dict[str, Any]:
        seen.append(kw.get("start_at_burst"))
        return {"success": True, "first_burst": 1, "last_burst": 1}

    client.get_regions_members = regions  # type: ignore[method-assign]
    client._resolve_area_refs = resolve  # type: ignore[method-assign]
    import feagi_mcp.feagi_client as fc

    original = fc.record_spikes_window
    fc.record_spikes_window = fake_window  # type: ignore[assignment]
    try:
        await client.record_spikes([AREA], 10, start_at_burst=77)
        started = await client.record_spikes([AREA], 10, background=True, start_at_burst=88)
        await asyncio.sleep(0)
        await asyncio.gather(*[r["_task"] for r in client._recordings.values()])
    finally:
        fc.record_spikes_window = original
    assert seen == [77, 88]
    assert started["start_at_burst"] == 88
    bad = await client.record_spikes([AREA], 10, start_at_burst=-3)
    assert bad["success"] is False and "start_at_burst" in bad["error"]
