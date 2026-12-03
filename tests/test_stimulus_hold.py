"""hold_stimulus (one server-side schedule), schedule_stimulus, cancel and renew by id or label.

FEAGI's HTTP layer is replaced by a stateful fake (``httpx.MockTransport``) that follows the
documented ``/v1/simulation/stimulus_schedule`` contract; the code under test is real.
"""

from __future__ import annotations

import inspect
import json
from typing import Any

import httpx
import pytest

from feagi_mcp import server
from feagi_mcp.feagi_client import FeagiClient
from feagi_mcp.stimulus_hold import (
    MAX_HOLD_RECORDS,
    MAX_HOLD_S,
    bursts_for_seconds,
    check_schedule_echo,
    hold_state,
    remember_hold,
    validate_hold_args,
    window_record,
)

AREA_ID = "AAAAAAAAAAA="
VOXELS = [[0, 0, 1], [0, 0, 2]]
SCHEDULES = "/v1/simulation/stimulus_schedule"


class FakeFeagi:
    """FEAGI's stimulus schedule surface; ``old=True`` ignores the newer request fields."""

    def __init__(
        self,
        old: bool = False,
        interval: Any = 0.01,
        cancel_status: int = 200,
        applied: float | None = None,
        post_status: int = 200,
        start_shift: int = 0,
    ) -> None:
        self.start_shift = start_shift  # a core that applies less of the delay than asked
        self.post_status = post_status
        self.old = old
        self.interval = interval
        self.cancel_status = cancel_status
        self.applied = applied
        self.counter = 1000
        self.next_id = 0
        self.schedules: dict[int, dict[str, Any]] = {}
        self.requests: list[tuple[str, str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        body = json.loads(request.content) if request.content else None
        self.requests.append((method, path, body if body is not None else dict(request.url.params)))
        if path == "/v1/cortical_area/cortical_id_name_mapping":
            return httpx.Response(200, json={AREA_ID: "Pulse"})
        if path == "/v1/burst_engine/config":
            return httpx.Response(200, json={"burst_interval_seconds": self.interval})
        if path == "/v1/burst_engine/burst_counter":
            return httpx.Response(200, json=self.counter)
        if path == SCHEDULES and method == "POST":
            return self._post(body)
        if path == SCHEDULES and method == "GET":
            return httpx.Response(200, json={"schedules": list(self.schedules.values())})
        if path == SCHEDULES and method == "DELETE":
            label = request.url.params["label"]
            ids = sorted(i for i, s in self.schedules.items() if s["label"] == label)
            for i in ids:
                del self.schedules[i]
            return httpx.Response(200, json={"label": label, "cancelled": ids})
        if path == f"{SCHEDULES}/renew" and method == "POST":
            ids = [i for i, s in self.schedules.items() if s["label"] == body["label"]]
            return self._renew(ids, body["bursts"])
        if path.startswith(f"{SCHEDULES}/") and method == "DELETE":
            sid = int(path.rsplit("/", 1)[1])
            if self.cancel_status != 200:
                return httpx.Response(self.cancel_status, text="cancel refused")
            if sid not in self.schedules:
                return httpx.Response(404, text="not active")
            del self.schedules[sid]
            return httpx.Response(200, json={"schedule_id": sid, "cancelled": True})
        if path.endswith("/renew") and method == "POST":
            sid = int(path.split("/")[-2])
            return self._renew([sid] if sid in self.schedules else [], body["bursts"])
        return httpx.Response(404, text=f"unexpected {method} {path}")

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        if self.post_status != 200:
            return httpx.Response(self.post_status, text="refused")
        entries = body["entries"]
        start = self.counter + 1 + min(e["burst_offset"] for e in entries) + self.start_shift
        until = None
        if not self.old and "repeat_bursts" in body:
            until = start + body["repeat_bursts"] - 1
        label = None if self.old else body.get("label")
        self.next_id += 1
        row: dict[str, Any] = {
            "schedule_id": self.next_id,
            "start_burst": start,
            "end_burst": until
            if "repeat" in body
            else start + max(e["burst_offset"] for e in entries),
            "repeat_until_burst": until,
            "label": label,
            "remaining_entries": len(entries),
            "next_burst": start,
        }
        if "repeat" in body:
            row["repeat"] = body["repeat"]
        self.schedules[self.next_id] = row
        potential = entries[0].get("potential")
        receipt = {
            k: row[k]
            for k in ("schedule_id", "start_burst", "end_burst", "repeat_until_burst", "label")
        }
        if potential is not None and not self.old:
            receipt["applied_potential"] = self.applied if self.applied is not None else potential
        return httpx.Response(200, json=receipt)

    def _renew(self, ids: list[int], bursts: int) -> httpx.Response:
        if not ids:
            return httpx.Response(404, text="no active schedule")
        results = []
        for sid in ids:
            row = self.schedules[sid]
            if row["repeat_until_burst"] is None:
                results.append({"schedule_id": sid, "renewed": False, "error": "no repeat end"})
                continue
            row["repeat_until_burst"] = row["end_burst"] = self.counter + bursts
            results.append(
                {"schedule_id": sid, "renewed": True, "repeat_until_burst": self.counter + bursts}
            )
        return httpx.Response(200, json={"results": results})


def _client(fake: FakeFeagi) -> FeagiClient:
    client = FeagiClient()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
    return client


def _posts(fake: FakeFeagi) -> list[dict[str, Any]]:
    return [b for m, p, b in fake.requests if m == "POST" and p == SCHEDULES]


def _deletes(fake: FakeFeagi) -> list[str]:
    return [p for m, p, _ in fake.requests if m == "DELETE"]


# ------------------------------------------------------------------ pure helpers


def test_validate_hold_args() -> None:
    assert validate_hold_args([[1, 2, 3]], 1.5) == ([[1, 2, 3]], 1.5, 0.0)
    assert validate_hold_args([[1, 2, 3]], MAX_HOLD_S) == ([[1, 2, 3]], MAX_HOLD_S, 0.0)
    assert validate_hold_args([[1, 2, 3]], 1, 2) == ([[1, 2, 3]], 1.0, 2.0)
    assert validate_hold_args([[1, 2, 3]], 1, 3600)[2] == 3600.0  # no upper limit
    for delay in (-0.1, True, "1", float("nan"), float("inf")):
        assert isinstance(validate_hold_args([[1, 2, 3]], 1, delay), str)
    for voxels, duration in (
        ([], 1),
        ([[1, 2]], 1),
        ([[1, 2, -3]], 1),
        ([[1, 2, 3.5]], 1),
        ([[1, 2, 3]], 0),
        ([[1, 2, 3]], MAX_HOLD_S + 1),
        ([[1, 2, 3]], True),
        ([[1, 2, 3]], float("nan")),
    ):
        assert isinstance(validate_hold_args(voxels, duration), str)


def test_bursts_for_seconds_rounds_up_and_never_returns_zero() -> None:
    assert bursts_for_seconds(0.25, 0.01) == (25, None)
    assert bursts_for_seconds(0.255, 0.01) == (26, None)
    assert bursts_for_seconds(0.0001, 0.01) == (1, None)
    assert bursts_for_seconds(0, 0.01, minimum=0) == (0, None)
    assert bursts_for_seconds(0.015, 0.01, minimum=0) == (2, None)
    for bad in (None, 0, -1, True, "0.01", float("inf")):
        count, problem = bursts_for_seconds(1.0, bad)
        assert count == 0 and problem is not None


def test_check_schedule_echo() -> None:
    ok = {"start_burst": 10, "end_burst": 14, "repeat_until_burst": 14, "label": "g"}
    assert check_schedule_echo(ok, label=" g ", repeat_bursts=5, potential=None) is None
    older = {"start_burst": 10, "end_burst": None, "repeat_until_burst": None, "label": None}
    assert "repeat_until_burst=None" in str(
        check_schedule_echo(older, label=None, repeat_bursts=5, potential=None)
    )
    assert "label=None" in str(
        check_schedule_echo(older, label="g", repeat_bursts=None, potential=None)
    )
    wrong_end = {**ok, "repeat_until_burst": 13, "end_burst": 13}
    assert "expected 14" in str(
        check_schedule_echo(wrong_end, label="g", repeat_bursts=5, potential=None)
    )
    assert "end_burst" in str(
        check_schedule_echo({**ok, "end_burst": 20}, label="g", repeat_bursts=5, potential=None)
    )
    assert (
        check_schedule_echo({"label": None}, label=None, repeat_bursts=None, potential=None) is None
    )
    assert "potential" in str(
        check_schedule_echo(
            {**ok, "applied_potential": 100.0}, label="g", repeat_bursts=5, potential=40.0
        )
    )
    on_time = check_schedule_echo(
        ok, label="g", repeat_bursts=5, potential=None, min_start_burst=10
    )
    assert on_time is None
    assert "expected >= 11" in str(
        check_schedule_echo(ok, label="g", repeat_bursts=5, potential=None, min_start_burst=11)
    )


def test_hold_state_covers_active_finished_and_ended_early() -> None:
    record = {"hold_id": 3, "area_id": "a", "start_burst": 10, "end_burst": 14, "bursts": 5}
    row = {"start_burst": 10, "end_burst": 14, "next_burst": 12, "label": None}
    active = hold_state(record, row, 11)
    assert active["state"] == "active" and active["window_matches_record"] is True
    assert active["next_burst"] == 12 and "label" not in active
    moved = hold_state(record, {**row, "end_burst": 30}, 11)
    assert moved["window_matches_record"] is False
    assert hold_state(record, None, 15)["state"] == "finished"
    assert hold_state(record, None, 14)["state"] == "ended_early"
    assert hold_state(record, None, None)["state"] == "ended_early"
    unknown_to_us = hold_state(None, row, 11)
    assert unknown_to_us["state"] == "active" and "window_matches_record" not in unknown_to_us
    with pytest.raises(ValueError):
        hold_state(None, None, 11)


def test_remember_hold_drops_the_oldest_beyond_the_limit() -> None:
    records: dict[int, dict[str, Any]] = {}
    for i in range(MAX_HOLD_RECORDS + 3):
        receipt = {"schedule_id": i, "start_burst": 1, "end_burst": 2}
        remember_hold(records, window_record(receipt, "a", 2))
    assert len(records) == MAX_HOLD_RECORDS
    assert min(records) == 3 and max(records) == MAX_HOLD_RECORDS + 2


def test_window_record_keeps_label_only_when_present() -> None:
    base = {"schedule_id": 4, "start_burst": 1, "end_burst": 2}
    assert "label" not in window_record({**base, "label": None}, "a", 2)
    assert window_record({**base, "label": "g"}, "a", 2)["label"] == "g"


# ------------------------------------------------------------------ hold_stimulus


async def test_hold_returns_at_once_with_the_burst_window() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    out = await client.hold_stimulus("Pulse", VOXELS, 0.25)
    assert out["success"] is True
    assert out["hold_id"] == 1 and isinstance(out["hold_id"], int)
    assert out["start_burst"] == 1001 and out["end_burst"] == 1025 and out["bursts"] == 25
    assert out["area_id"] == AREA_ID and "label" not in out and "background" not in out
    # one schedule POST: a single entry at offset 0 that repeats every burst for 25 bursts
    assert _posts(fake) == [
        {
            "entries": [{"burst_offset": 0, "stimulation": {AREA_ID: VOXELS}}],
            "repeat": {"period_bursts": 1},
            "repeat_bursts": 25,
        }
    ]
    assert fake.schedules[1]["repeat_until_burst"] == 1025
    await client.close()


async def test_hold_with_a_start_delay_is_one_entry_at_that_burst_offset() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    out = await client.hold_stimulus(AREA_ID, VOXELS, 0.1, start_delay_s=0.255)
    # 0.255 s at 0.01 s per burst rounds up to 26 bursts; the 10-burst hold starts after them
    assert out["success"] is True and out["start_delay_bursts"] == 26 and out["bursts"] == 10
    assert out["start_burst"] == 1001 + 26 and out["end_burst"] == 1001 + 26 + 9
    assert _posts(fake) == [
        {
            "entries": [{"burst_offset": 26, "stimulation": {AREA_ID: VOXELS}}],
            "repeat": {"period_bursts": 1},
            "repeat_bursts": 10,
        }
    ]
    assert (await client.get_stimulus_hold(out["hold_id"]))["window_matches_record"] is True
    zero = await client.hold_stimulus(AREA_ID, VOXELS, 0.1)
    assert zero["start_delay_bursts"] == 0 and _posts(fake)[1]["entries"][0]["burst_offset"] == 0
    await client.close()


async def test_hold_cancels_when_the_start_burst_ignores_the_delay() -> None:
    fake = FakeFeagi(start_shift=-26)  # the receipt starts on the next burst despite D = 26
    client = _client(fake)
    out = await client.hold_stimulus(AREA_ID, VOXELS, 0.1, start_delay_s=0.255)
    assert out["success"] is False and "start_burst=1001 (expected >= 1026)" in out["error"]
    assert out["schedule_cancelled"] is True and fake.schedules == {} and client._holds == {}
    await client.close()


async def test_hold_refuses_bad_start_delays_before_any_request() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    for delay in (-0.01, True, "1"):
        out = await client.hold_stimulus(AREA_ID, VOXELS, 1, start_delay_s=delay)  # type: ignore[arg-type]
        assert out["success"] is False and "start_delay_s" in out["error"]
    assert fake.requests == []
    await client.close()


async def test_hold_sends_label_and_potential_and_reports_them() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    out = await client.hold_stimulus(AREA_ID, [[0, 0, 0]], 0.1, potential=30.0, label=" grp ")
    assert out["success"] is True and out["label"] == "grp" and out["applied_potential"] == 30.0
    body = _posts(fake)[0]
    assert body["label"] == "grp" and body["entries"][0]["potential"] == 30.0
    await client.close()


async def test_hold_has_no_blocking_or_background_mode() -> None:
    names = set(inspect.signature(server.hold_stimulus).parameters)
    assert names == {"area", "voxels", "duration_s", "potential", "label", "start_delay_s"}
    assert set(inspect.signature(server.get_stimulus_hold).parameters) == {"hold_id"}
    assert set(inspect.signature(FeagiClient.hold_stimulus).parameters) == names | {"self"}


@pytest.mark.parametrize("seconds", [0.1, 3, MAX_HOLD_S])
async def test_hold_posts_exactly_one_schedule(seconds: float) -> None:
    fake = FakeFeagi()
    client = _client(fake)
    out = await client.hold_stimulus(AREA_ID, VOXELS, seconds)
    assert out["bursts"] == bursts_for_seconds(seconds, 0.01)[0]
    assert len(_posts(fake)) == 1  # nothing is posted per burst afterwards
    await client.close()


async def test_hold_on_older_feagi_cancels_the_schedule_and_errors() -> None:
    fake = FakeFeagi(old=True)
    client = _client(fake)
    out = await client.hold_stimulus(AREA_ID, VOXELS, 0.1, label="g")
    assert out["success"] is False
    assert "did not echo" in out["error"] and "repeat_until_burst=None" in out["error"]
    assert out["schedule_cancelled"] is True
    assert fake.schedules == {} and _deletes(fake) == [f"{SCHEDULES}/1"]
    assert client._holds == {}  # a failed hold leaves no record
    await client.close()


async def test_hold_reports_a_failed_cancel_after_a_mismatched_echo() -> None:
    fake = FakeFeagi(old=True, cancel_status=500)
    client = _client(fake)
    out = await client.hold_stimulus(AREA_ID, VOXELS, 0.1)
    assert out["success"] is False and out["schedule_cancelled"] is False
    assert "HTTP 500" in out["cancel_error"] and 1 in fake.schedules
    await client.close()


async def test_hold_with_unapplied_potential_cancels_the_schedule() -> None:
    fake = FakeFeagi(applied=100.0)
    client = _client(fake)
    out = await client.hold_stimulus(AREA_ID, VOXELS, 0.1, potential=40.0)
    assert out["success"] is False and "did not apply the requested potential 40" in out["error"]
    assert out["schedule_cancelled"] is True and fake.schedules == {}
    await client.close()


async def test_hold_rejects_bad_arguments_before_any_request() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    calls: list[dict[str, Any]] = [
        {"voxels": [], "duration_s": 1},
        {"voxels": VOXELS, "duration_s": 0},
        {"voxels": VOXELS, "duration_s": MAX_HOLD_S + 1},
        {"voxels": VOXELS, "duration_s": 1, "label": ""},
        {"voxels": VOXELS, "duration_s": 1, "label": "x" * 65},
        {"voxels": VOXELS, "duration_s": 1, "potential": 0},
        {"voxels": VOXELS, "duration_s": 1, "potential": True},
    ]
    for kwargs in calls:
        assert (await client.hold_stimulus(AREA_ID, **kwargs))["success"] is False
    assert fake.requests == []
    await client.close()


async def test_hold_stops_when_the_burst_interval_is_unavailable() -> None:
    fake = FakeFeagi(interval=None)
    client = _client(fake)
    out = await client.hold_stimulus(AREA_ID, VOXELS, 1)
    assert out["success"] is False and "burst_interval_seconds" in out["error"]
    assert _posts(fake) == []
    await client.close()


async def test_hold_rejects_unknown_areas_and_surfaces_http_errors() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    unknown = await client.hold_stimulus("Nope", VOXELS, 1)
    assert unknown["success"] is False and "unknown cortical area" in unknown["error"]
    assert _posts(fake) == []
    refused = FakeFeagi(post_status=400)
    other = _client(refused)
    out = await other.hold_stimulus(AREA_ID, VOXELS, 1)
    assert out["success"] is False and out["error"] == "HTTP 400" and out["message"] == "refused"
    assert other._holds == {} and _deletes(refused) == []
    await client.close()
    await other.close()


# ------------------------------------------------------------------ get_stimulus_hold


async def test_get_stimulus_hold_reads_state_and_never_changes_it() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    held = await client.hold_stimulus(AREA_ID, VOXELS, 0.1, label="g")
    hold_id = held["hold_id"]
    active = await client.get_stimulus_hold(hold_id)
    assert active["state"] == "active" and active["window_matches_record"] is True
    assert active["label"] == "g" and active["hold_id"] == hold_id
    fake.counter = held["end_burst"] + 1
    del fake.schedules[hold_id]  # FEAGI drops a schedule once its window has passed
    assert (await client.get_stimulus_hold(hold_id))["state"] == "finished"
    second = await client.hold_stimulus(AREA_ID, VOXELS, 5)
    del fake.schedules[second["hold_id"]]  # cancelled while its window is still open
    assert (await client.get_stimulus_hold(second["hold_id"]))["state"] == "ended_early"
    listing = await client.get_stimulus_hold()
    assert [h["hold_id"] for h in listing["holds"]] == [hold_id, second["hold_id"]]
    assert "error" in await client.get_stimulus_hold(99)
    assert (await client.get_stimulus_hold(-1))["error"] == "hold_id must be an int >= 0"
    assert [m for m, p, _ in fake.requests if m in ("DELETE", "POST") and p != SCHEDULES] == []
    assert len(_posts(fake)) == 2  # only the two holds posted
    await client.close()


async def test_get_stimulus_hold_reads_a_hold_this_server_did_not_start() -> None:
    fake = FakeFeagi()
    other = _client(fake)
    held = await other.hold_stimulus(AREA_ID, VOXELS, 0.1)
    restarted = _client(fake)
    out = await restarted.get_stimulus_hold(held["hold_id"])
    assert out["state"] == "active" and "window_matches_record" not in out
    await other.close()
    await restarted.close()


# ------------------------------------------------------------------ cancel and renew


async def test_cancel_stimulus_by_label_uses_the_core_endpoint() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    a = await client.hold_stimulus(AREA_ID, VOXELS, 1, label="g")
    b = await client.hold_stimulus(AREA_ID, VOXELS, 1, label="g")
    other = await client.hold_stimulus(AREA_ID, VOXELS, 1)
    out = await client.cancel_stimulus(label=" g ")
    assert out == {"success": True, "label": "g", "cancelled": [a["hold_id"], b["hold_id"]]}
    assert fake.requests[-1] == ("DELETE", SCHEDULES, {"label": "g"})
    assert list(fake.schedules) == [other["hold_id"]]
    again = await client.cancel_stimulus(label="g")
    assert again["success"] is True and again["cancelled"] == []
    await client.close()


async def test_cancel_stimulus_by_id_and_argument_checks() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    held = await client.hold_stimulus(AREA_ID, VOXELS, 1)
    out = await client.cancel_stimulus(held["hold_id"])
    assert out == {"success": True, "schedule_id": held["hold_id"], "cancelled": True}
    gone = await client.cancel_stimulus(held["hold_id"])
    assert gone["success"] is False and gone["error"] == "HTTP 404"
    before = len(fake.requests)
    for kwargs in ({}, {"schedule_id": 1, "label": "x"}, {"schedule_id": -1}, {"label": " "}):
        assert (await client.cancel_stimulus(**kwargs))["success"] is False
    assert len(fake.requests) == before
    await client.close()


async def test_renew_stimulus_by_id_converts_seconds_to_bursts() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    held = await client.hold_stimulus(AREA_ID, VOXELS, 0.1)
    fake.counter += 3
    out = await client.renew_stimulus(0.5, schedule_id=held["hold_id"])
    assert out["success"] is True and out["bursts"] == 50
    assert out["results"] == [
        {"schedule_id": held["hold_id"], "renewed": True, "repeat_until_burst": 1053}
    ]
    assert fake.requests[-1] == ("POST", f"{SCHEDULES}/{held['hold_id']}/renew", {"bursts": 50})
    # the in-process window follows the renewal, so get_stimulus_hold still matches
    assert (await client.get_stimulus_hold(held["hold_id"]))["window_matches_record"] is True
    await client.close()


async def test_renew_stimulus_by_label_reports_each_schedule() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    held = await client.hold_stimulus(AREA_ID, VOXELS, 0.1, label="g")
    forever = await client.schedule_stimulus(
        [{"burst_offset": 0, "stimuli": [{"area_id": AREA_ID, "coordinates": [[0, 0, 0]]}]}],
        repeat_period_bursts=1,
        label="g",
    )
    out = await client.renew_stimulus(0.2, label=" g ")
    assert out["success"] is True
    by_id = {r["schedule_id"]: r for r in out["results"]}
    assert by_id[held["hold_id"]]["renewed"] is True
    assert by_id[forever["schedule_id"]] == {
        "schedule_id": forever["schedule_id"],
        "renewed": False,
        "error": "no repeat end",
    }
    assert fake.requests[-1] == ("POST", f"{SCHEDULES}/renew", {"label": "g", "bursts": 20})
    await client.close()


async def test_renew_stimulus_errors() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    missing = await client.renew_stimulus(1, label="ghost")
    assert missing["success"] is False and missing["error"] == "HTTP 404"
    assert (await client.renew_stimulus(1, schedule_id=42))["error"] == "HTTP 404"
    before = len(fake.requests)
    bad: list[dict[str, Any]] = [
        {"seconds": 1},
        {"seconds": 1, "schedule_id": 1, "label": "x"},
        {"seconds": 0, "label": "x"},
        {"seconds": MAX_HOLD_S + 1, "label": "x"},
        {"seconds": True, "label": "x"},
        {"seconds": 1, "schedule_id": -1},
        {"seconds": 1, "label": ""},
    ]
    for kwargs in bad:
        assert (await client.renew_stimulus(**kwargs))["success"] is False
    assert len(fake.requests) == before
    await client.close()


# ------------------------------------------------------------------ schedule_stimulus


def _entry(offset: int = 0) -> dict[str, Any]:
    return {"burst_offset": offset, "stimuli": [{"area_id": AREA_ID, "coordinates": [[0, 0, 0]]}]}


async def test_schedule_stimulus_sends_repeat_bursts_and_label() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    out = await client.schedule_stimulus(
        [_entry()], repeat_period_bursts=1, label=" pulse ", repeat_bursts=4
    )
    assert out["success"] is True and out["label"] == "pulse"
    assert out["end_burst"] == out["repeat_until_burst"] == out["start_burst"] + 3
    body = _posts(fake)[0]
    assert body["repeat"] == {"period_bursts": 1}
    assert body["repeat_bursts"] == 4 and body["label"] == "pulse"
    plain = await client.schedule_stimulus([_entry()])
    assert plain["success"] is True
    assert set(_posts(fake)[1]) == {"entries"}
    await client.close()


async def test_schedule_stimulus_rejects_bad_new_parameters_before_any_request() -> None:
    fake = FakeFeagi()
    client = _client(fake)
    for kwargs in (
        {"repeat_bursts": 3},  # needs repeat_period_bursts
        {"repeat_period_bursts": 1, "repeat_bursts": 0},
        {"repeat_period_bursts": 1, "repeat_bursts": True},
        {"repeat_period_bursts": 1, "repeat_bursts": "3"},
        {"label": ""},
        {"label": "x" * 65},
    ):
        assert (await client.schedule_stimulus([_entry()], **kwargs))["success"] is False
    assert fake.requests == []
    await client.close()


async def test_schedule_stimulus_on_older_feagi_cancels_an_unbounded_schedule() -> None:
    fake = FakeFeagi(old=True)
    client = _client(fake)
    out = await client.schedule_stimulus(
        [_entry()], repeat_period_bursts=1, repeat_bursts=4, label="g"
    )
    assert out["success"] is False and "did not echo" in out["error"]
    assert out["schedule_cancelled"] is True and fake.schedules == {}
    await client.close()


# ------------------------------------------------------------ schedule_stimulus (HTTP contract)


def _http_client(post_status: int = 200, post_json: Any = None) -> Any:
    from unittest.mock import AsyncMock, MagicMock

    client = FeagiClient()
    response = MagicMock(status_code=post_status, text="body")
    response.json.return_value = post_json or {"schedule_id": 7, "start_burst": 11, "end_burst": 14}
    client._client = MagicMock()
    client._client.post = AsyncMock(return_value=response)
    client._client.delete = AsyncMock(return_value=response)
    client._client.get = AsyncMock(return_value=response)
    return client


async def test_schedule_stimulus_posts_the_contract_body() -> None:
    client = _http_client()
    out = await client.schedule_stimulus(
        [
            {
                "burst_offset": 0,
                "stimuli": [
                    {"area_id": AREA_ID, "coordinates": [[0, 0, 1]]},
                    {"area_id": AREA_ID, "coordinates": [[0, 0, 2]]},
                ],
            },
            {"burst_offset": 5, "stimuli": [{"area_id": AREA_ID, "coordinates": [[0, 0, 3]]}]},
        ]
    )
    assert out == {
        "success": True,
        "schedule_id": 7,
        "start_burst": 11,
        "end_burst": 14,
        "entries": 2,
        "scheduled": 2,
        "verified": 0,
        "mismatched": 0,
    }
    call = client._client.post.call_args
    assert call.args[0].endswith(SCHEDULES)
    assert call.kwargs["json"] == {
        "entries": [
            {"burst_offset": 0, "stimulation": {AREA_ID: [[0, 0, 1], [0, 0, 2]]}},
            {"burst_offset": 5, "stimulation": {AREA_ID: [[0, 0, 3]]}},
        ]
    }


async def test_schedule_stimulus_repeat_and_null_end_burst() -> None:
    client = _http_client(post_json={"schedule_id": 8, "start_burst": 5, "end_burst": None})
    out = await client.schedule_stimulus([_entry()], repeat_period_bursts=1)
    assert out == {
        "success": True,
        "schedule_id": 8,
        "start_burst": 5,
        "end_burst": None,
        "entries": 1,
        "scheduled": 1,
        "verified": 0,
        "mismatched": 0,
    }
    assert client._client.post.call_args.kwargs["json"]["repeat"] == {"period_bursts": 1}
    plain = _http_client()
    await plain.schedule_stimulus([_entry()])
    assert "repeat" not in plain._client.post.call_args.kwargs["json"]


async def test_schedule_stimulus_rejects_bad_repeat_before_any_request() -> None:
    client = _http_client()
    for period in (0, 3, True, "2"):
        out = await client.schedule_stimulus([_entry(3)], repeat_period_bursts=period)
        assert out["success"] is False
    client._client.post.assert_not_called()


async def test_get_stimulus_schedule_passes_repeat_fields() -> None:
    item = {"schedule_id": 8, "end_burst": None, "next_burst": 9, "repeat": {"period_bursts": 1}}
    client = _http_client(post_json={"schedules": [item]})
    assert (await client.get_stimulus_schedule())["schedules"] == [item]


async def test_schedule_stimulus_resolves_area_names() -> None:
    client = _http_client()

    async def mapping() -> dict[str, str]:
        return {AREA_ID: "Pulse"}

    client.get_cortical_id_name_mapping = mapping  # type: ignore[method-assign]
    await client.schedule_stimulus(
        [{"burst_offset": 2, "stimuli": [{"area_id": "Pulse", "coordinates": [[0, 0, 0]]}]}]
    )
    body = client._client.post.call_args.kwargs["json"]
    assert list(body["entries"][0]["stimulation"]) == [AREA_ID]


async def test_schedule_stimulus_rejects_bad_input_before_any_request() -> None:
    client = _http_client()
    good = {"area_id": AREA_ID, "coordinates": [[0, 0, 0]]}
    bad_entries: list[Any] = [
        [],
        [{"burst_offset": -1, "stimuli": [good]}],
        [{"burst_offset": 0, "stimuli": []}],
        [{"burst_offset": 0, "stimuli": [{"area_id": AREA_ID, "coordinates": [[0, -1, 0]]}]}],
        [{"burst_offset": 0, "stimuli": [{"area_id": AREA_ID, "coordinates": [[0, 0]]}]}],
    ]
    for entries in bad_entries:
        assert (await client.schedule_stimulus(entries))["success"] is False
    client._client.post.assert_not_called()


async def test_schedule_stimulus_surfaces_http_errors() -> None:
    client = _http_client(post_status=400)
    out = await client.schedule_stimulus([_entry()])
    assert out["success"] is False and out["error"] == "HTTP 400" and out["message"] == "body"


async def test_list_stimulus_schedule_and_404_on_cancel() -> None:
    listing = _http_client(post_json={"schedules": []})
    assert await listing.get_stimulus_schedule() == {"schedules": []}
    gone = _http_client(post_status=404)
    assert (await gone.cancel_stimulus(9))["error"] == "HTTP 404"
