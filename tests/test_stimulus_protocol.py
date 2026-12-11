"""Tests for run_stimulus_protocol with a mocked HTTP layer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from feagi_mcp.feagi_client import (
    STIMULATION_HOLD_MAX_MS,
    STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES,
    FeagiClient,
)

AREA_A = "area_a"
AREA_B = "area_b"
AREA_MEM = "area_mem"


class FakeResponse:
    def __init__(self, data: Any, status: int = 200) -> None:
        self._data = data
        self.status_code = status
        self.text = str(data)

    def json(self) -> Any:
        return self._data


def _sample(ts: int, fired: dict[str, list[list[int]]], available: bool = True) -> dict[str, Any]:
    """Scripted firing of one burst: area -> voxels. ``available=False`` = no ledger frame."""
    return {"ts": ts, "fired": fired, "available": available}


class FakeHttp:
    """Counter advances one per read; firing is served as Fire Ledger frames."""

    def __init__(self, samples: dict[int, dict[str, Any]], start: int = 100, interval: float = 0.1):
        self.samples = samples
        self.counter = start - 1
        self.interval = interval
        self.posts: list[dict[str, Any]] = []
        self.post_counters: list[int] = []
        self.history_reads = 0
        self.counter_at_history_reads: list[int] = []
        self.queue_reads = 0
        self.deletes: list[dict[str, Any]] = []
        self.first_post_after_subscribe = False
        self.subscribed = False

    def _frames(self, area: str, window: int) -> list[dict[str, Any]]:
        current = self.counter + 1  # the burst after the last post has landed
        frames = []
        for b in range(max(0, current - window + 1), current + 1):
            sample = self.samples.get(b)
            if sample is not None and not sample["available"]:
                continue  # no frame for this burst
            voxels = ((sample or {}).get("fired") or {}).get(area, [])
            frames.append({"burst": b, "voxels": voxels, "memory_neuron_ids": []})
        return frames

    async def get(self, url: str, params: dict[str, str] | None = None) -> FakeResponse:
        if url.endswith("/burst_counter"):
            self.counter += 1
            return FakeResponse(self.counter)
        if url.endswith("/burst_engine/config"):
            return FakeResponse({"burst_interval_seconds": self.interval})
        if url.endswith("/burst_engine/fire_history"):
            assert params is not None
            self.history_reads += 1
            self.counter_at_history_reads.append(self.counter)
            self.subscribed = True
            window = int(params["bursts"])
            areas = {
                a: {"name": a, "window": window, "frames": self._frames(a, window)}
                for a in params["areas"].split(",")
            }
            return FakeResponse({"current_burst": self.counter + 1, "areas": areas})
        if url.endswith("/fire_queue/detailed"):
            self.queue_reads += 1
            raise AssertionError("run_stimulus_protocol must not read the fire queue")
        raise AssertionError(url)

    async def delete(self, url: str, params: dict[str, str]) -> FakeResponse:
        assert url.endswith("/burst_engine/fire_history")
        self.deletes.append(params)
        return FakeResponse({})

    async def post(self, url: str, json: dict[str, Any]) -> FakeResponse:
        assert url.endswith("/v1/agent/manual_stimulation")
        assert self.subscribed, "ledger must be subscribed before the first post"
        self.posts.append(json)
        self.post_counters.append(self.counter)
        return FakeResponse({"success": True, "unique_neuron_ids": 1, "matched_coordinates": 1})


def _client(http: FakeHttp) -> FeagiClient:
    client = FeagiClient(host="localhost", port=8000)
    client._client = http  # type: ignore[assignment]
    return client


STEPS = [
    {
        "bursts": 2,
        "label": "first",
        "stimuli": [
            {"area_id": AREA_A, "coordinates": [[0, 0, 0], [1, 0, 0]]},
            {"area_id": AREA_B, "coordinates": [[2, 0, 0]]},
        ],
    },
    {"bursts": 1, "label": "rest", "stimuli": []},
    {"bursts": 1, "stimuli": [{"area_id": AREA_A, "coordinates": [[3, 0, 0]]}]},
]


async def test_one_merged_payload_per_burst_and_rest_posts_nothing() -> None:
    http = FakeHttp({})
    out = await _client(http).run_stimulus_protocol(STEPS, [AREA_A], tail_bursts=1)
    assert out["success"] is True
    assert len(http.posts) == 3  # 2 + 0 (rest) + 1
    assert http.posts[0]["stimulation_payload"] == {
        AREA_A: [[0, 0, 0], [1, 0, 0]],
        AREA_B: [[2, 0, 0]],
    }
    assert http.posts[0]["mode"] == "force_fire"
    assert http.posts[2]["stimulation_payload"] == {AREA_A: [[3, 0, 0]]}
    assert out["bursts_run"] == 5


async def test_each_burst_recorded_once_and_filtered_to_record_areas() -> None:
    samples = {
        101: _sample(101, {AREA_A: [[0, 0, 0]], AREA_B: [[2, 0, 0]], AREA_MEM: [[0, 0, 0]]}),
        102: _sample(102, {AREA_A: [[0, 0, 0], [1, 0, 0]]}),
    }
    http = FakeHttp(samples)
    out = await _client(http).run_stimulus_protocol(
        STEPS, [AREA_A, AREA_MEM], tail_bursts=1, compact=False
    )
    rows = out["bursts"]
    assert [r["burst"] for r in rows] == [101, 102]
    assert set(rows[0]["areas"]) == {AREA_A, AREA_MEM}  # AREA_B not recorded
    assert rows[0]["areas"][AREA_MEM] == [[0, 0, 0]]
    assert out["areas"][AREA_A]["firing_bursts"] == 2
    assert out["areas"][AREA_A]["voxel_counts"] == {"0,0,0": 2, "1,0,0": 1}
    assert out["areas"][AREA_MEM]["firing_bursts"] == 1


async def test_steps_tagged_with_label_and_posted_bursts() -> None:
    samples = {
        101: _sample(101, {AREA_A: [[0, 0, 0]]}),  # posted 100 (step 0)
        103: _sample(103, {AREA_A: [[9, 0, 0]]}),  # posted 102 (step 1, rest)
        104: _sample(104, {AREA_A: [[3, 0, 0]]}),  # tail read, posted 103 (step 2)
    }
    http = FakeHttp(samples)
    out = await _client(http).run_stimulus_protocol(STEPS, [AREA_A], tail_bursts=1, compact=False)
    assert [(r["burst"], r["step"]) for r in out["bursts"]] == [
        (101, 0),
        (103, 1),
        (104, 2),
    ]
    first, rest, last = out["steps"]
    assert (first["label"], first["first_burst"], first["last_burst"], first["bursts_posted"]) == (
        "first",
        100,
        101,
        2,
    )
    assert (rest["label"], rest["first_burst"], rest["bursts_posted"]) == ("rest", 102, 1)
    assert last["label"] is None and last["first_burst"] == 103


async def test_missed_bursts_are_bursts_without_a_ledger_frame() -> None:
    samples = {
        101: _sample(101, {AREA_A: [[0, 0, 0]]}),
        102: _sample(102, {}, available=False),
        103: _sample(103, {}, available=False),
        104: _sample(104, {AREA_A: [[0, 0, 0]]}),
    }
    http = FakeHttp(samples)
    out = await _client(http).run_stimulus_protocol(STEPS, [AREA_A], tail_bursts=1, compact=False)
    assert out["bursts_missed"] == [102, 103]
    assert [r["burst"] for r in out["bursts"]] == [101, 104]


async def test_silent_bursts_have_frames_and_are_not_missed() -> None:
    http = FakeHttp({})
    out = await _client(http).run_stimulus_protocol(STEPS, [AREA_A], tail_bursts=1)
    assert out["bursts_missed"] == []


async def test_150_bursts_at_15hz_all_run_with_ledger_only() -> None:
    interval = 1.0 / 15.0
    area = "area_x"
    fired_at = {ts: {area: [[ts % 5, 0, 0]]} for ts in range(100, 400) if ts % 2 == 0}
    samples = {ts: _sample(ts, f) for ts, f in fired_at.items()}
    steps = [
        {"bursts": 50, "label": "a", "stimuli": [{"area_id": area, "coordinates": [[0, 0, 0]]}]},
        {"bursts": 50, "label": "rest", "stimuli": []},
        {"bursts": 40, "label": "b", "stimuli": [{"area_id": area, "coordinates": [[1, 0, 0]]}]},
    ]
    http = FakeHttp(samples, interval=interval)
    out = await _client(http).run_stimulus_protocol(steps, [area], tail_bursts=10)
    assert out["success"] is True, out
    assert out["bursts_run"] == out["bursts_requested"] == 150
    assert http.queue_reads == 0
    assert http.counter_at_history_reads[-1] >= http.post_counters[-1] + 2
    assert len(http.posts) == 90  # rest and tail post nothing
    assert http.deletes == [{"areas": area}]  # released
    assert [s["bursts_posted"] for s in out["steps"]] == [50, 50, 40]
    assert out["steps"][0]["first_burst"] == 100 and out["steps"][2]["first_burst"] == 200
    assert out["bursts_missed"] == []
    # step tagging: a post at counter c fires on burst c + 1
    by_step = [s["fires"].get(area, {}).get("firing_bursts", 0) for s in out["steps"]]
    # posts at 100..149 (step 0) fire on 101..150, rest 150..199 on 151..200, step 2 on 201..239;
    # frames 240..250 follow the last post and belong to step 2 too.
    owner_ranges = [(101, 150), (151, 200), (201, 250)]
    expected = [sum(lo <= ts <= hi for ts in fired_at) for lo, hi in owner_ranges]
    assert by_step == expected
    assert len(json.dumps(out).encode("utf-8")) < STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES


async def test_total_capped_at_hold_max() -> None:
    http = FakeHttp({}, interval=1.0)
    steps = [{"bursts": 40, "stimuli": [{"area_id": AREA_A, "coordinates": [[0, 0, 0]]}]}]
    out = await _client(http).run_stimulus_protocol(steps, [AREA_A])
    cap = STIMULATION_HOLD_MAX_MS // 1000
    assert out["capped_at_ms"] == STIMULATION_HOLD_MAX_MS
    assert out["bursts_run"] == cap
    assert len(http.posts) == cap
    assert out["steps"][0]["bursts_posted"] == cap


async def test_timeout_guard_reports_failure(monkeypatch: Any) -> None:
    http = FakeHttp({})

    async def frozen(url: str, params: dict[str, str] | None = None) -> FakeResponse:
        if url.endswith("/burst_counter"):
            return FakeResponse(100)
        return await FakeHttp.get(http, url, params)

    http.get = frozen  # type: ignore[method-assign]
    ticks = iter(range(0, 10_000, 5))
    monkeypatch.setattr("feagi_mcp.feagi_client.time.monotonic", lambda: float(next(ticks)))
    out = await _client(http).run_stimulus_protocol(STEPS, [AREA_A])
    assert out["success"] is False
    assert "timed out" in out["error"]


CUSTOM_ID = "Y0NtZF9MX2s="


class NamedHttp(FakeHttp):
    """FEAGI answers only to cortical ids; the id/name list maps one CUSTOM area."""

    async def get(self, url: str, params: dict[str, str] | None = None) -> FakeResponse:
        if url.endswith("/cortical_area/cortical_id_name_mapping"):
            return FakeResponse({CUSTOM_ID: "Cmd_Area", AREA_A: "Other"})
        return await super().get(url, params)

    async def post(self, _url: str, json: dict[str, Any]) -> FakeResponse:
        self.posts.append(json)
        hit = all(key in (CUSTOM_ID, AREA_A) for key in json["stimulation_payload"])
        return FakeResponse(
            {"success": True, "unique_neuron_ids": 1, "matched_coordinates": 1 if hit else 0}
        )


async def test_area_names_are_resolved_to_ids_for_posts_and_recording() -> None:
    samples = {100 + i: _sample(100 + i, {CUSTOM_ID: [[0, 0, 0]]}) for i in range(4)}
    http = NamedHttp(samples)
    result = await _client(http).run_stimulus_protocol(
        [{"bursts": 2, "stimuli": [{"area_id": "Cmd_Area", "coordinates": [[0, 0, 0]]}]}],
        record_areas=["Cmd_Area"],
        tail_bursts=1,
    )
    assert result["success"] is True, result
    assert all(list(p["stimulation_payload"]) == [CUSTOM_ID] for p in http.posts)
    assert CUSTOM_ID in result["areas"] and result["areas"][CUSTOM_ID]["firing_bursts"] > 0


async def test_unknown_area_name_is_an_error_not_silence() -> None:
    http = NamedHttp({})
    result = await _client(http).run_stimulus_protocol(
        [{"bursts": 1, "stimuli": [{"area_id": "No_Such_Area", "coordinates": [[0, 0, 0]]}]}],
        record_areas=[CUSTOM_ID],
    )
    assert result["success"] is False and "No_Such_Area" in result["error"]
    assert http.posts == []


async def test_stimulus_that_matches_no_voxel_stops_the_protocol() -> None:
    class Unmatched(NamedHttp):
        async def post(self, _url: str, json: dict[str, Any]) -> FakeResponse:
            self.posts.append(json)
            return FakeResponse({"success": True, "unique_neuron_ids": 0, "matched_coordinates": 0})

    http = Unmatched({})
    result = await _client(http).run_stimulus_protocol(
        [{"bursts": 3, "stimuli": [{"area_id": CUSTOM_ID, "coordinates": [[9, 9, 9]]}]}],
        record_areas=[CUSTOM_ID],
    )
    assert result["success"] is False and "matched no voxel" in result["error"]
    assert len(http.posts) == 1


async def test_stimulate_area_resolves_a_name_but_not_an_id() -> None:
    http = NamedHttp({})
    client = _client(http)
    http.counter = 100
    by_name = await client.stimulate_area("Cmd_Area", [0, 0, 0])
    assert by_name["success"] is True
    assert list(http.posts[-1]["stimulation_payload"]) == [CUSTOM_ID]
    missing = await client.stimulate_area("Nope", [0, 0, 0])
    assert missing["success"] is False and "Nope" in missing["error"]


async def test_repeat_runs_step_list_n_times() -> None:
    http = FakeHttp({})
    out = await _client(http).run_stimulus_protocol(STEPS, [AREA_A], repeat=3)
    assert out["success"] is True
    assert len(http.posts) == 9  # (2 + 0 + 1) per repeat
    assert len(out["steps"]) == 9
    assert out["bursts_run"] == 12
    assert out["repeat"] == 3


async def test_repeat_must_be_positive_int() -> None:
    out = await _client(FakeHttp({})).run_stimulus_protocol(STEPS, [AREA_A], repeat=0)
    assert out["success"] is False


async def test_compact_gives_per_step_area_counts_without_voxels() -> None:
    samples = {
        101: _sample(101, {AREA_A: [[0, 0, 0], [1, 0, 0]]}),
        102: _sample(102, {AREA_A: [[0, 0, 0]]}),
    }
    out = await _client(FakeHttp(samples)).run_stimulus_protocol(
        STEPS, [AREA_A], tail_bursts=1, compact=True
    )
    assert "bursts" not in out
    assert "voxel_counts" not in out["areas"][AREA_A]
    assert out["areas"][AREA_A]["firing_bursts"] == 2
    assert out["steps"][0]["fires"] == {AREA_A: {"firing_bursts": 2, "neuron_fires": 3}}


async def test_representative_fixture_reply_stays_under_budget() -> None:
    """8 steps x 20 bursts x 5 areas x 12 voxels stays under the 20 KB reply budget."""
    step_count, burst_count, area_count, voxel_count = 8, 20, 5, 12
    areas = [f"area_{i}" for i in range(area_count)]
    voxels = [[i % 4, i % 3, i] for i in range(voxel_count)]
    fired = dict.fromkeys(areas, voxels)
    samples = {ts: _sample(ts, fired) for ts in range(100, 100 + step_count * burst_count + 2)}
    steps = [
        {
            "bursts": burst_count,
            "label": f"step-{i}",
            "stimuli": [{"area_id": areas[0], "coordinates": [voxels[0]]}],
        }
        for i in range(step_count)
    ]
    http = FakeHttp(samples, interval=0.01)
    out = await _client(http).run_stimulus_protocol(steps, areas)
    try:
        encoded = json.dumps(out).encode("utf-8")
        assert len(encoded) < STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES
        assert len(encoded) < 20_000
        assert "bursts" not in out
        assert "detail_path" not in out
        assert "voxel_counts" not in next(iter(out["areas"].values()))
        assert out["steps"][0]["fires"][areas[0]]["neuron_fires"] > 0
    finally:
        spilled = out.get("detail_path")
        if isinstance(spilled, str):
            Path(spilled).unlink(missing_ok=True)

    detail = await _client(FakeHttp(samples, interval=0.01)).run_stimulus_protocol(
        steps, areas, compact=False
    )
    path = Path(str(detail["detail_path"]))
    try:
        assert len(json.dumps(detail).encode("utf-8")) < STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert len(saved["bursts"]) == step_count * burst_count
        assert len(saved["bursts"][0]["areas"][areas[0]]) == voxel_count
    finally:
        path.unlink(missing_ok=True)
