"""Optional ``potential`` on manual stimulation and stimulus schedules (mocked HTTP)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from feagi_mcp import server
from feagi_mcp.feagi_client import STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES, FeagiClient
from feagi_mcp.stimulus_hold import (
    MAX_POTENTIAL_MISMATCHES_LISTED,
    check_applied_potential,
    check_entry_applied_potentials,
    validate_potential,
)

AREA = "area_a"
# Echoed when an entry omits potential. Matches FEAGI DEFAULT_STIMULATION_POTENTIAL.
SERVER_DEFAULT_POTENTIAL = 100.0


class Resp:
    def __init__(self, data: Any, status: int = 200) -> None:
        self._data = data
        self.status_code = status
        self.text = str(data)

    def json(self) -> Any:
        return self._data


class Http:
    """Records posts; echoes ``applied_potential`` unless ``old_server`` (field ignored)."""

    def __init__(
        self,
        old_server: bool = False,
        applied: float | None = None,
        omit_list: bool = False,
    ) -> None:
        self.old_server = old_server
        self.applied = applied
        self.omit_list = omit_list
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.deletes: list[str] = []
        self.delete_params: dict[str, Any] | None = None
        self.counter = 0

    async def get(self, url: str, params: dict[str, Any] | None = None) -> Resp:
        if url.endswith("/burst_counter"):
            self.counter += 1
            return Resp(self.counter)
        if url.endswith("/burst_engine/config"):
            return Resp({"burst_interval_seconds": 0.001})
        if url.endswith("/burst_engine/fire_history"):
            areas = str((params or {}).get("areas") or "")
            window = int((params or {}).get("bursts") or 1)
            return Resp(
                {
                    "current_burst": self.counter + 1,
                    "areas": {
                        area: {"name": area, "window": window, "frames": []}
                        for area in areas.split(",")
                        if area
                    },
                }
            )
        raise AssertionError(url)

    async def delete(self, url: str, params: dict[str, Any] | None = None) -> Resp:
        self.deletes.append(url)
        self.delete_params = params
        return Resp({"schedule_id": 7, "cancelled": True})

    async def post(self, url: str, json: dict[str, Any]) -> Resp:
        self.posts.append((url, json))
        data: dict[str, Any] = {"success": True, "unique_neuron_ids": 1, "matched_coordinates": 1}
        if url.endswith("stimulus_schedule"):
            data = {"schedule_id": 7, "start_burst": 1, "end_burst": 2}
            bursts = json.get("repeat_bursts")
            if bursts is not None and not self.old_server:
                data.update(end_burst=bursts, repeat_until_burst=bursts, label=json.get("label"))
        sent = json.get("potential")
        if sent is None and json.get("entries"):
            sent = json["entries"][0].get("potential")
        if sent is not None and not self.old_server:
            data["applied_potential"] = self.applied if self.applied is not None else sent
        entries = json.get("entries") or []
        if (
            url.endswith("stimulus_schedule")
            and entries
            and not self.old_server
            and not self.omit_list
        ):
            echoed: list[float] = []
            for entry in entries:
                if self.applied is not None:
                    echoed.append(self.applied)
                elif entry.get("potential") is not None:
                    echoed.append(entry["potential"])
                else:
                    echoed.append(SERVER_DEFAULT_POTENTIAL)
            data["applied_potentials"] = echoed
        return Resp(data)


def _client(http: Http) -> FeagiClient:
    client = FeagiClient(host="localhost", port=8000)
    client._client = http  # type: ignore[assignment]

    async def _known(*refs: str) -> tuple[list[str], None]:
        return list(refs), None

    client._resolve_known_areas = _known  # type: ignore[method-assign]
    client._resolve_area_refs = _known  # type: ignore[method-assign]
    return client


async def test_body_has_potential_only_when_given() -> None:
    http = Http()
    client = _client(http)
    without = await client.stimulate_area(AREA, [0, 0, 0])
    assert http.posts[-1][1] == {"stimulation_payload": {AREA: [[0, 0, 0]]}, "mode": "force_fire"}
    assert "applied_potential" not in without and without["success"] is True
    with_p = await client.stimulate_area(AREA, [0, 0, 0], 40.0)
    assert http.posts[-1][1] == {
        "stimulation_payload": {AREA: [[0, 0, 0]]},
        "mode": "force_fire",
        "potential": 40.0,
    }
    assert with_p["success"] is True and with_p["applied_potential"] == 40.0


@pytest.mark.parametrize("bad", [0, -1.0, math.nan, math.inf, -math.inf, True, "5"])
async def test_invalid_potential_rejected_before_any_request(bad: Any) -> None:
    assert validate_potential(bad) is not None
    http = Http()
    client = _client(http)
    results = [
        await client.stimulate_area(AREA, [0, 0, 0], bad),
        await client.stimulate_area_batch(AREA, [[0, 0, 0]], potential=bad),
        await client.hold_stimulus(AREA, [[0, 0, 0]], 0.1, potential=bad),
        await client.schedule_stimulus(
            [{"burst_offset": 0, "stimuli": [{"area_id": AREA, "coordinates": [[0, 0, 0]]}]}],
            potential=bad,
        ),
        await client.run_stimulus_protocol([{"bursts": 1, "stimuli": []}], [AREA], potential=bad),
    ]
    assert all(r["success"] is False and "potential" in r["error"] for r in results)
    assert http.posts == []


async def test_old_server_without_applied_potential_is_an_error() -> None:
    client = _client(Http(old_server=True))
    result = await client.stimulate_area(AREA, [0, 0, 0], 40.0)
    assert result["success"] is False
    assert "did not apply the requested potential 40" in result["error"]
    assert "Update FEAGI" in result["error"]
    # no potential requested: an old server is fine
    assert (await client.stimulate_area(AREA, [0, 0, 0]))["success"] is True


async def test_mismatched_applied_potential_is_an_error() -> None:
    result = await _client(Http(applied=100.0)).stimulate_area(AREA, [0, 0, 0], 40.0)
    assert result["success"] is False and "applied_potential=100.0" in result["error"]
    assert check_applied_potential(40.0, {"applied_potential": 40.0000001}) is None
    assert check_applied_potential(None, {}) is None


async def test_batch_and_hold_by_bursts_carry_potential() -> None:
    http = Http()
    client = _client(http)
    res = await client.stimulate_area_batch(AREA, [[0, 0, 0], [1, 0, 0]], bursts=2, potential=25.0)
    assert res["success"] is True and res["applied_potential"] == 25.0
    assert len(http.posts) == 2 and all(b["potential"] == 25.0 for _, b in http.posts)


async def test_hold_stimulus_posts_potential_and_reports_applied() -> None:
    http = Http()
    client = _client(http)
    out = await client.hold_stimulus(AREA, [[0, 0, 1]], 0.02, potential=30.0)
    assert out["success"] is True and out["applied_potential"] == 30.0
    assert len(http.posts) == 1 and http.posts[0][1]["entries"][0]["potential"] == 30.0


async def test_hold_stimulus_on_old_server_cancels_and_errors() -> None:
    http = Http(old_server=True)
    client = _client(http)
    out = await client.hold_stimulus(AREA, [[0, 0, 1]], 0.02, potential=30.0)
    assert out["success"] is False and out["schedule_cancelled"] is True
    assert "did not echo" in out["error"] or "did not apply the requested potential" in out["error"]
    assert http.deletes == [f"{client.base_url}/v1/simulation/stimulus_schedule/7"]


async def test_schedule_sends_potential_on_every_entry() -> None:
    http = Http()
    client = _client(http)
    entries = [
        {"burst_offset": 0, "stimuli": [{"area_id": AREA, "coordinates": [[0, 0, 0]]}]},
        {"burst_offset": 2, "stimuli": [{"area_id": AREA, "coordinates": [[1, 0, 0]]}]},
    ]
    out = await client.schedule_stimulus(entries, potential=55.0)
    sent = http.posts[-1][1]["entries"]
    assert [e["potential"] for e in sent] == [55.0, 55.0]
    assert out["success"] is True and out["applied_potential"] == 55.0
    await client.schedule_stimulus(entries)
    assert all("potential" not in e for e in http.posts[-1][1]["entries"])
    old = await _client(Http(old_server=True)).schedule_stimulus(entries, potential=55.0)
    assert old["success"] is False and "did not apply" in old["error"]


async def test_protocol_posts_potential_and_surfaces_applied() -> None:
    http = Http()
    client = _client(http)

    async def fq() -> dict[str, Any]:
        return {"timestep": http.counter, "sample_available": False}

    client.get_fire_queue_detailed = fq  # type: ignore[method-assign]
    steps = [{"bursts": 2, "stimuli": [{"area_id": AREA, "coordinates": [[0, 0, 0]]}]}]
    out = await client.run_stimulus_protocol(steps, [AREA], potential=70.0)
    assert out["success"] is True and out["applied_potential"] == 70.0
    assert http.posts and all(b["potential"] == 70.0 for _, b in http.posts)
    bad = await _client(Http(old_server=True)).run_stimulus_protocol(steps, [AREA], potential=70.0)
    assert bad["success"] is False and "did not apply" in bad["error"]


async def test_schedule_stimulus_rejects_unsupported_bursts_field() -> None:
    http = Http()
    entries = [
        {"burst_offset": 0, "bursts": 5, "stimuli": [{"area_id": AREA, "coordinates": [[0, 0, 0]]}]}
    ]
    out = await _client(http).schedule_stimulus(entries)
    assert out["success"] is False
    assert "bursts" in out["error"] and "hold_stimulus" in out["error"]
    assert http.posts == []


def _entry(offset: int, x: int = 0, potential: Any = "absent") -> dict[str, Any]:
    entry: dict[str, Any] = {
        "burst_offset": offset,
        "stimuli": [{"area_id": AREA, "coordinates": [[x, 0, 0]]}],
    }
    if potential != "absent":
        entry["potential"] = potential
    return entry


async def test_two_entries_same_offset_carry_their_own_potentials() -> None:
    http = Http()
    out = await _client(http).schedule_stimulus([_entry(3, 0, 0.6), _entry(3, 1, 0.4)])
    sent = http.posts[-1][1]["entries"]
    assert out["success"] is True
    assert [(e["burst_offset"], e["potential"]) for e in sent] == [(3, 0.6), (3, 0.4)]
    assert out["applied_potential"] == 0.6  # first entry, kept for older clients
    assert "applied_potentials" not in out
    assert out["entries"] == 2 and out["verified"] == 2 and out["mismatched"] == 0
    detailed = await _client(Http()).schedule_stimulus(
        [_entry(3, 0, 0.6), _entry(3, 1, 0.4)], detail=True
    )
    path = Path(str(detailed["detail_path"]))
    try:
        assert json.loads(path.read_text())["applied_potentials"] == [0.6, 0.4]
    finally:
        path.unlink()


async def test_entry_potential_overrides_call_level_and_others_use_it() -> None:
    http = Http()
    entries = [_entry(0, 0, 0.25), _entry(1, 1), _entry(2, 2, None)]
    out = await _client(http).schedule_stimulus(entries, potential=55.0)
    sent = http.posts[-1][1]["entries"]
    assert [e["potential"] for e in sent] == [0.25, 55.0, 55.0]
    assert out["success"] is True and out["applied_potential"] == 0.25


async def test_entries_without_potential_keep_server_default() -> None:
    http = Http()
    await _client(http).schedule_stimulus([_entry(0), _entry(1, 1, 0.5)])
    sent = http.posts[-1][1]["entries"]
    assert "potential" not in sent[0] and sent[1]["potential"] == 0.5
    out = await _client(http).schedule_stimulus([_entry(0), _entry(1, 1)])
    assert out["success"] is True and "applied_potential" not in out
    assert all("potential" not in e for e in http.posts[-1][1]["entries"])


@pytest.mark.parametrize("bad", [0, -1.0, math.nan, math.inf, True, "5"])
async def test_invalid_entry_potential_rejected_before_any_request(bad: Any) -> None:
    http = Http()
    out = await _client(http).schedule_stimulus([_entry(0), _entry(1, 1, bad)], potential=10.0)
    assert out["success"] is False and "entries[1].potential" in out["error"]
    assert http.posts == []


async def test_applied_potentials_list_must_match_every_entry() -> None:
    mismatch = check_entry_applied_potentials([0.6, 0.4], {"applied_potentials": [0.6, 100.0]})
    assert mismatch is not None and "entries[1]" in mismatch
    assert check_entry_applied_potentials([0.6, None], {"applied_potentials": [0.6, 100.0]}) is None
    assert check_entry_applied_potentials([0.6, 0.4], {}) is None

    class SecondWrong(Http):
        async def post(self, url: str, json: dict[str, Any]) -> Resp:
            resp = await Http.post(self, url, json)
            data = dict(resp.json())
            data["applied_potentials"] = [0.6, SERVER_DEFAULT_POTENTIAL]
            data["applied_potential"] = 0.6
            return Resp(data)

    http = SecondWrong()
    out = await _client(http).schedule_stimulus([_entry(0, 0, 0.6), _entry(1, 1, 0.4)])
    assert out["success"] is False and "entries[1]" in out["error"]
    assert http.deletes


async def test_missing_applied_potentials_checks_only_the_first_entry() -> None:
    http = Http(omit_list=True)
    out = await _client(http).schedule_stimulus([_entry(0, 0, 0.6), _entry(1, 1, 0.4)])
    assert out["success"] is True and out["applied_potential"] == 0.6
    assert "applied_potentials" not in out


async def test_old_server_ignoring_first_entry_potential_is_an_error() -> None:
    out = await _client(Http(old_server=True)).schedule_stimulus([_entry(0, 0, 0.6)])
    assert out["success"] is False and "did not apply the requested potential 0.6" in out["error"]
    mismatch = await _client(Http(applied=100.0)).schedule_stimulus([_entry(0, 0, 0.6)])
    assert mismatch["success"] is False and "applied_potential=100.0" in mismatch["error"]


async def test_steps_file_entries_honour_per_entry_potential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    http = Http()
    f = tmp_path / "e.json"
    count = 500
    f.write_text(json.dumps([_entry(i, i % 4, 0.6 if i % 2 else 0.4) for i in range(count)]))
    monkeypatch.setattr(server, "feagi", _client(http))
    out = await server.schedule_stimulus(steps_file=str(f), potential=9.0)
    sent = http.posts[-1][1]["entries"]
    assert out["success"] is True and len(sent) == count
    assert [e["potential"] for e in sent[:4]] == [0.4, 0.6, 0.4, 0.6]
    assert out["applied_potential"] == 0.4
    # reply size budget: the receipt does not scale with the entry count
    assert len(json.dumps(out)) < 20_000
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([_entry(0, 0, -2.0)]))
    rejected = await server.schedule_stimulus(steps_file=str(bad))
    assert rejected["success"] is False and "entries[0].potential" in rejected["error"]


# Representative schedule that previously echoed one applied potential per entry.
SCHEDULE_REPLY_FIXTURE_ENTRIES = 11_250
_MISMATCH_EVERY = 300


class _MismatchingEcho(Http):
    """Echoes one potential per entry, then marks every ``_MISMATCH_EVERY``-th value wrong."""

    def __init__(self) -> None:
        super().__init__()
        self.last: dict[str, Any] = {}

    async def post(self, url: str, json: dict[str, Any]) -> Resp:
        resp = await Http.post(self, url, json)
        data = dict(resp.json())
        echoed = data.get("applied_potentials")
        if isinstance(echoed, list):
            echoed = list(echoed)
            for index in range(0, len(echoed), _MISMATCH_EVERY):
                echoed[index] = SERVER_DEFAULT_POTENTIAL
            data["applied_potentials"] = echoed
            sent = json["entries"][0].get("potential")
            if sent is not None:
                data["applied_potential"] = sent
        self.last = data
        return Resp(data)


def _reply_bytes(payload: dict[str, Any]) -> int:
    """UTF-8 size of a tool reply, same spacing as ``json.dumps``."""
    return len(json.dumps(payload).encode("utf-8"))


async def test_long_schedule_reply_stays_under_budget_and_reports_mismatches() -> None:
    """11,250 entries: the full echo exceeds 20 KB; the summary does not, and names mismatches."""
    entries = [
        _entry(i, i % 4, 0.4 if i % 2 == 0 else 0.6) for i in range(SCHEDULE_REPLY_FIXTURE_ENTRIES)
    ]
    echoed = [0.4 if i % 2 == 0 else 0.6 for i in range(SCHEDULE_REPLY_FIXTURE_ENTRIES)]
    raw_ok = {
        "success": True,
        "schedule_id": 7,
        "start_burst": 1,
        "end_burst": 2,
        "applied_potential": echoed[0],
        "applied_potentials": echoed,
    }
    assert _reply_bytes(raw_ok) > STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES

    ok = await _client(Http()).schedule_stimulus(entries)
    assert ok["success"] is True
    assert "applied_potentials" not in ok
    assert ok["entries"] == SCHEDULE_REPLY_FIXTURE_ENTRIES
    assert ok["scheduled"] == SCHEDULE_REPLY_FIXTURE_ENTRIES
    assert ok["verified"] == SCHEDULE_REPLY_FIXTURE_ENTRIES
    assert ok["mismatched"] == 0
    assert "mismatches" not in ok
    assert (ok["start_burst"], ok["end_burst"]) == (1, 2)
    assert _reply_bytes(ok) <= STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES

    bad = _MismatchingEcho()
    out = await _client(bad).schedule_stimulus(entries)
    raw = {"success": True, **bad.last}
    expected = len(range(0, SCHEDULE_REPLY_FIXTURE_ENTRIES, _MISMATCH_EVERY))
    assert _reply_bytes(raw) > STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES
    assert _reply_bytes(out) <= STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES
    assert "applied_potentials" not in out
    assert out["success"] is False and out["schedule_cancelled"] is True
    assert out["entries"] == SCHEDULE_REPLY_FIXTURE_ENTRIES
    assert out["scheduled"] == SCHEDULE_REPLY_FIXTURE_ENTRIES
    assert out["mismatched"] == expected
    assert out["verified"] == SCHEDULE_REPLY_FIXTURE_ENTRIES - expected
    assert (out["start_burst"], out["end_burst"]) == (1, 2)
    shown = out["mismatches"]
    assert len(shown) == MAX_POTENTIAL_MISMATCHES_LISTED
    assert shown[0]["index"] == 0 and shown[0]["applied"] == SERVER_DEFAULT_POTENTIAL
    assert shown[-1]["index"] == (MAX_POTENTIAL_MISMATCHES_LISTED - 1) * _MISMATCH_EVERY
    assert len(out["error"]) < 500

    detailed = await _client(_MismatchingEcho()).schedule_stimulus(entries, detail=True)
    assert _reply_bytes(detailed) <= STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES
    assert "applied_potentials" not in detailed
    path = Path(str(detailed["detail_path"]))
    try:
        saved = json.loads(path.read_text())
    finally:
        path.unlink()
    assert len(saved["applied_potentials"]) == SCHEDULE_REPLY_FIXTURE_ENTRIES
    assert len(saved["mismatches"]) == expected
    assert saved["mismatches"][MAX_POTENTIAL_MISMATCHES_LISTED]["index"] == (
        MAX_POTENTIAL_MISMATCHES_LISTED * _MISMATCH_EVERY
    )


async def test_schedule_stimulus_reply_carries_its_start_burst_for_record_spikes() -> None:
    reply = await _client(Http()).schedule_stimulus(
        [_entry(0, 0, 0.5)],
    )
    assert reply["success"] is True
    assert reply["start_burst"] == 1 and reply["end_burst"] == 2
