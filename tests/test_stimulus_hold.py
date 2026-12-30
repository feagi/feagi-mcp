"""The stimulus tools: hold, schedule, cancel, renew and their state.

FEAGI's HTTP layer is replaced by a fake (``httpx.MockTransport``); the client and its
stimulus loop are real and run on the real clock at a high burst rate.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from feagi_mcp import server
from feagi_mcp.feagi_client import FeagiClient
from feagi_mcp.stimulus_hold import STOP_NOTE, validate_hold_args
from feagi_mcp.stimulus_loop import HttpFeagi

AREA_ID = "AAAAAAAAAAA="
VOXELS = [[0, 0, 1], [0, 0, 2]]
HZ = 100.0


def _health(geometry: int) -> dict[str, int]:
    return {
        "feagi_session": 1,
        "genome_num": 1,
        "genome_timestamp": 1,
        "brain_geometry_hash": geometry,
    }


class FakeFeagi:
    def __init__(self) -> None:
        self.paused = False
        self.deleted = False
        self.calls: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.count = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.paths.append(path)
        body = json.loads(request.content) if request.content else None
        if path == "/v1/cortical_area/cortical_id_name_mapping":
            return httpx.Response(200, json={AREA_ID: "Pulse"})
        if path == "/v1/burst_engine/status":
            self.count += 1
            return httpx.Response(
                200,
                json={
                    "active": True,
                    "paused": self.paused,
                    "burst_count": self.count,
                    "frequency_hz": HZ,
                },
            )
        if path == "/v1/system/health_check":
            return httpx.Response(200, json=_health(2))
        if path == "/v1/cortical_area/cortical_area_properties":
            if self.deleted:
                return httpx.Response(404, text="no such area")
            return httpx.Response(
                200, json={"cortical_dimensions": [4, 4, 4], "cortical_group": "CUSTOM"}
            )
        if path == "/v1/agent/manual_stimulation":
            assert body is not None
            self.calls.append(body)
            return httpx.Response(
                200, json={"success": True, "applied_potential": body.get("potential", 100.0)}
            )
        return httpx.Response(404, text=f"unexpected {path}")


@pytest.fixture
def fake() -> FakeFeagi:
    return FakeFeagi()


@pytest.fixture
async def client(fake: FakeFeagi) -> AsyncIterator[FeagiClient]:
    client = FeagiClient()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
    yield client
    await client.close()


async def _ended(client: FeagiClient) -> None:
    async def poll() -> None:
        while (await client.get_stimulus_schedule())["schedules"]:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), 5)


def _entry(offset: int = 0, x: int = 0, potential: float | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "burst_offset": offset,
        "stimuli": [{"area_id": "Pulse", "coordinates": [[x, 0, 0]]}],
    }
    if potential is not None:
        entry["potential"] = potential
    return entry


def test_validate_hold_args_has_no_maximum() -> None:
    assert validate_hold_args([[1, 2, 3]], 1.5) == ([[1, 2, 3]], 1.5, 0.0)
    assert validate_hold_args([[1, 2, 3]], 86_400) == ([[1, 2, 3]], 86_400.0, 0.0)
    for delay in (-0.1, True, "1", float("nan"), float("inf")):
        assert isinstance(validate_hold_args([[1, 2, 3]], 1, delay), str)
    for voxels, duration in (
        ([], 1),
        ([[1, 2]], 1),
        ([[1, 2, -3]], 1),
        ([[1, 2, 3.5]], 1),
        ([[1, 2, 3]], 0),
        ([[1, 2, 3]], True),
        ([[1, 2, 3]], float("nan")),
        ([[1, 2, 3]], float("inf")),
    ):
        assert isinstance(validate_hold_args(voxels, duration), str)


async def test_hold_sends_one_call_per_trigger(client: FeagiClient, fake: FakeFeagi) -> None:
    out = await client.hold_stimulus("Pulse", VOXELS, 0.1, label=" g ")
    assert out == {
        "success": True,
        "hold_id": 1,
        "area_id": AREA_ID,
        "triggers": 10,
        "start_delay_bursts": 0,
        "note": STOP_NOTE,
        "label": "g",
    }
    await _ended(client)
    assert fake.calls == [{"stimulation_payload": {AREA_ID: VOXELS}, "mode": "force_fire"}] * 10
    assert await client.get_stimulus_hold(1) == {
        "hold_id": 1,
        "areas": [AREA_ID],
        "state": "finished",
        "triggers_left": 0,
        "calls_sent": 10,
        "label": "g",
        "ended": "finished",
    }
    assert [h["hold_id"] for h in (await client.get_stimulus_hold())["holds"]] == [1]
    assert not any("stimulus_schedule" in p for p in fake.paths)


async def test_hold_potential_and_start_delay(client: FeagiClient, fake: FakeFeagi) -> None:
    out = await client.hold_stimulus(AREA_ID, VOXELS, 0.02, potential=30, start_delay_s=0.05)
    assert (out["triggers"], out["start_delay_bursts"]) == (2, 5)
    await asyncio.sleep(0.02)
    assert not fake.calls
    await _ended(client)
    assert [c["potential"] for c in fake.calls] == [30.0, 30.0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"duration_s": 0}, "duration_s"),
        ({"potential": 0}, "potential"),
        ({"label": " "}, "label"),
        ({"area": "nope"}, "unknown cortical area"),
        ({"voxels": [[4, 0, 0]]}, "outside area"),
    ],
)
async def test_hold_refusals_send_nothing(
    client: FeagiClient, fake: FakeFeagi, kwargs: dict[str, Any], message: str
) -> None:
    out = await client.hold_stimulus(
        **{"area": "Pulse", "voxels": VOXELS, "duration_s": 1} | kwargs
    )
    assert out["success"] is False and message in out["error"]
    assert not fake.calls


async def test_hold_is_refused_while_paused_and_dropped_by_a_pause(
    client: FeagiClient, fake: FakeFeagi
) -> None:
    fake.paused = True
    out = await client.hold_stimulus("Pulse", VOXELS, 1)
    assert out == {
        "success": False,
        "error": "the brain is paused: resume it, then send the stimulus again",
    }
    fake.paused = False
    await client.hold_stimulus("Pulse", VOXELS, 30)
    fake.paused = True
    await _ended(client)
    state = await client.get_stimulus_hold(1)
    assert (state["state"], state["ended"]) == ("ended_early", "paused")
    assert state["triggers_left"] > 2900


async def test_a_deleted_area_ends_the_hold(client: FeagiClient, fake: FakeFeagi) -> None:
    await client.hold_stimulus("Pulse", VOXELS, 30)
    fake.deleted = True
    original = fake.handler

    def changed(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/system/health_check":
            return httpx.Response(200, json=_health(3))
        return original(request)

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(changed))
    await _ended(client)
    assert (await client.get_stimulus_hold(1))["ended"] == "area_changed"


async def test_cancel_by_id_label_and_all(client: FeagiClient, fake: FakeFeagi) -> None:
    for label in ("a", "b", "b", None):
        await client.hold_stimulus("Pulse", VOXELS, 30, label=label)
    assert (await client.cancel_stimulus(1))["cancelled"] == [1]
    assert (await client.cancel_stimulus(1))["success"] is False
    by_label = await client.cancel_stimulus(label="b")
    assert by_label == {"success": True, "cancelled": [2, 3], "note": STOP_NOTE, "label": "b"}
    assert (await client.cancel_stimulus())["cancelled"] == [4]
    assert (await client.cancel_stimulus(1, "a"))["success"] is False
    sent = len(fake.calls)
    await asyncio.sleep(0.05)
    assert len(fake.calls) == sent
    listing = await client.get_stimulus_schedule()
    assert listing["schedules"] == []
    assert {v["ended"] for v in listing["ended"]} == {"cancelled"}


async def test_renew_replaces_the_length(client: FeagiClient) -> None:
    await client.hold_stimulus("Pulse", VOXELS, 30, label="g")
    out = await client.renew_stimulus(0.05, label="g")
    assert out == {
        "success": True,
        "results": [{"schedule_id": 1, "renewed": True, "triggers_left": 5}],
    }
    await client.renew_stimulus(3600, 1)
    assert (await client.get_stimulus_hold(1))["triggers_left"] == 360_000
    await client.cancel_stimulus()
    assert (await client.renew_stimulus(1, 1))["success"] is False


@pytest.mark.parametrize("seconds", [0, -1, True, float("inf"), float("nan")])
async def test_renew_rejects_bad_seconds(client: FeagiClient, seconds: float) -> None:
    assert "seconds" in (await client.renew_stimulus(seconds, 1))["error"]


async def test_schedule_sends_each_entry_and_repeats(client: FeagiClient, fake: FakeFeagi) -> None:
    out = await client.schedule_stimulus(
        [_entry(0), _entry(2, 1)], repeat_period_bursts=4, repeat_bursts=8
    )
    assert out == {"success": True, "schedule_id": 1, "triggers": 4, "note": STOP_NOTE}
    await _ended(client)
    assert [c["stimulation_payload"][AREA_ID] for c in fake.calls] == [
        [[0, 0, 0]],
        [[1, 0, 0]],
    ] * 2
    assert (await client.get_stimulus_hold(1))["error"].startswith("unknown hold_id")


async def test_schedule_potential_per_entry(client: FeagiClient, fake: FakeFeagi) -> None:
    out = await client.schedule_stimulus(
        [_entry(0, 0, 0.6), _entry(0, 1), _entry(0, 2)], potential=55
    )
    assert out["triggers"] == 1
    await _ended(client)
    assert [(c["potential"], c["stimulation_payload"][AREA_ID]) for c in fake.calls] == [
        (0.6, [[0, 0, 0]]),
        (55.0, [[1, 0, 0], [2, 0, 0]]),
    ]


async def test_a_non_repeating_schedule_cannot_be_renewed(client: FeagiClient) -> None:
    await client.schedule_stimulus([_entry(500)])
    out = await client.renew_stimulus(1, 1)
    assert out["success"] is False and out["results"][0]["renewed"] is False


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"repeat_period_bursts": 1}, "endless"),
        ({"repeat_bursts": 3}, "needs repeat_period_bursts"),
        ({"repeat_period_bursts": 0, "repeat_bursts": 3}, "repeat_period_bursts"),
        ({"repeat_period_bursts": 1, "repeat_bursts": 0}, "repeat_bursts"),
        ({"entries": []}, "non-empty"),
        ({"entries": [{**_entry(), "bursts": 3}]}, "not supported"),
        ({"entries": [_entry(-1)]}, "burst_offset"),
        ({"entries": [_entry(3)], "repeat_period_bursts": 3, "repeat_bursts": 9}, "greater"),
    ],
)
async def test_schedule_refusals_send_nothing(
    client: FeagiClient, fake: FakeFeagi, kwargs: dict[str, Any], message: str
) -> None:
    out = await client.schedule_stimulus(**{"entries": [_entry()]} | kwargs)
    assert out["success"] is False and message in out["error"]
    assert not fake.calls


def test_tool_texts_say_that_pausing_stops_the_body() -> None:
    for tool in (server.hold_stimulus, server.schedule_stimulus, server.cancel_stimulus):
        text = " ".join(inspect.getdoc(tool).split())  # type: ignore[union-attr]
        assert STOP_NOTE in text


@pytest.mark.parametrize("sign", ["feagi_session", "genome_num", "genome_timestamp"])
async def test_each_health_check_sign_alone_names_another_brain(sign: str) -> None:
    health = _health(1)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=health)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        feagi = HttpFeagi("http://feagi", lambda: client)
        before, _ = await feagi.identity()
        health[sign] += 1
        after, _ = await feagi.identity()
    assert before != after


@pytest.mark.parametrize("tool", ["hold", "schedule"])
async def test_a_stimulus_refused_at_its_first_call_is_not_a_success(
    client: FeagiClient, fake: FakeFeagi, tool: str
) -> None:
    reason = "Cortical area " + AREA_ID + " is Power, which can't be stimulated"
    real = fake.handler

    def refuse(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/agent/manual_stimulation":
            return real(request)
        return httpx.Response(
            200, json={"success": False, "failed_areas": [AREA_ID], "error": reason + "."}
        )

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    if tool == "hold":
        out = await client.hold_stimulus("Pulse", VOXELS, 1.0)
        state = await client.get_stimulus_hold(out["hold_id"])
    else:
        out = await client.schedule_stimulus([_entry()], 1, repeat_bursts=20)
        state = (await client.get_stimulus_schedule())["ended"][0]
    assert (out["success"], out["error"]) == (False, reason)
    assert (state["state"], state["ended"]) == ("ended_early", reason)


@pytest.mark.parametrize("tool", ["hold", "schedule"])
async def test_a_caller_stopped_before_the_first_answer_leaves_nothing_running(
    client: FeagiClient, fake: FakeFeagi, tool: str
) -> None:
    real = fake.handler
    sent = asyncio.Event()

    async def slow(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/agent/manual_stimulation":
            sent.set()
            await asyncio.sleep(0.1)
        return real(request)

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(slow))
    call = (
        client.hold_stimulus("Pulse", VOXELS, 5.0)
        if tool == "hold"
        else client.schedule_stimulus([_entry()], 1, repeat_bursts=250)
    )
    task = asyncio.create_task(call)
    await asyncio.wait_for(sent.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    listing = await client.get_stimulus_schedule()
    assert listing["schedules"] == []
    assert listing["ended"][0]["ended"] == "cancelled"
