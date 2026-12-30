# ruff: noqa: ARG001, ARG002, ARG005
"""Tests for the motor channel check (``auto_polarity_probe`` with ``readout="actuators"``)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from feagi_mcp import feagi_client as fc
from feagi_mcp.feagi_client import FeagiClient
from feagi_mcp.motor_channel_check import (
    classify_channel,
    command_deltas,
    compact_reply,
    expected_actuators,
)
from feagi_mcp.mujoco_scene_control import MujocoSceneControl

OPU = "b3BzZTAwMDE="
CHANNELS = 290


class FakeController:
    """Controller whose actuator command rises on the actuator mapped to the held channel.

    ``latched=False`` models a muscle: the command is nonzero only while the hold is running
    (burst counter at or before the hold's last burst) and drops to 0 afterwards.
    """

    def __init__(
        self, mapping: dict[int, str | None], names: list[str], latched: bool = True
    ) -> None:
        self.mapping = mapping
        self.names = names
        self.latched = latched
        self.counter = 100
        self.active: int | None = None
        self.hold_end = -1
        self.payloads: list[dict[str, Any]] = []

    async def measure(self, bodies, contacts, controller_id="mujoco", **kwargs) -> dict[str, Any]:
        self.payloads.append({"bodies": bodies, "contacts": contacts, **kwargs})
        ctrl = dict.fromkeys(self.names, 0.0)
        target = self.mapping.get(self.active) if self.active is not None else None
        holding = self.counter <= self.hold_end
        if target and (holding or self.latched):
            ctrl[target] = 0.5
        return {"ok": True, "result": {"actuators": ctrl}}


def _make(
    client, mapping: dict[int, str | None], names: list[str], monkeypatch, latched: bool = True
):
    fake = FakeController(mapping, names, latched)
    monkeypatch.setattr(
        MujocoSceneControl, "measure_bodies", lambda self, *a, **k: fake.measure(*a, **k)
    )
    expected = {i: names[i] for i in range(len(names))}
    unit = {"device_grouping": [{"friendly_name": expected[i]} for i in sorted(expected)]}
    client._resolve_known_areas = AsyncMock(return_value=([OPU], None))
    client._area_record = AsyncMock(
        return_value={
            "cortical_id": OPU,
            "cortical_group": "OPU",
            "cortical_dimensions": [len(names), 1, 10],
            "cortical_dimensions_per_device": [1, 1, 10],
        }
    )
    client._registration_agents = AsyncMock(return_value={"agent-1": {}})
    monkeypatch.setattr(
        fc,
        "resolve_owner",
        lambda *a, **k: ("agent-1", SimpleNamespace(unit_definition=unit), None),
    )
    client.get_burst_engine_config = AsyncMock(return_value={"burst_interval_seconds": 0.001})

    async def hold(area, voxels, duration_s, **kw):
        n = round(duration_s / 0.001 + 0.5)
        fake.active = voxels[0][0]
        fake.hold_end = fake.counter + n
        return {"success": True, "triggers": n, "hold_id": 1}

    async def state(hold_id):
        await counter()
        done = fake.counter > fake.hold_end
        return {"hold_id": hold_id, "state": "finished" if done else "active"}

    async def counter():
        fake.counter += 1
        return {"burst_counter": fake.counter}

    client.hold_stimulus = AsyncMock(side_effect=hold)
    client.get_burst_counter = AsyncMock(side_effect=counter)
    client.get_stimulus_hold = AsyncMock(side_effect=state)
    return fake


@pytest.fixture
def client() -> FeagiClient:
    return FeagiClient("http://localhost:8000")


async def _probe(client, **kw):
    return await client.auto_polarity_probe(OPU, readout="actuators", settle_ms=0, rest_ms=0, **kw)


class TestHelpers:
    def test_expected_names_prefer_actuator_name(self) -> None:
        unit = {
            "device_grouping": [
                {"friendly_name": "a", "actuator_name": "motor_a"},
                {"friendly_name": "b"},
                {},
            ]
        }
        assert expected_actuators(unit) == {0: "motor_a", 1: "b"}

    def test_classify(self) -> None:
        deltas = command_deltas({"a": 0.0, "b": 0.0}, {"a": 0.4, "b": 0.1})
        assert classify_channel(deltas, "a", 1e-3)["status"] == "ok"
        assert classify_channel(deltas, "b", 1e-3)["status"] == "mismatch"
        assert classify_channel(deltas, None, 1e-3)["status"] == "unchecked"
        assert classify_channel({"a": 0.0}, "a", 1e-3)["status"] == "dead"


class TestMotorChannelCheck:
    @pytest.mark.asyncio
    async def test_dead_and_swapped_channels(self, client, monkeypatch, tmp_path) -> None:
        names = [f"act_{i}" for i in range(CHANNELS)]
        mapping: dict[int, str | None] = {i: names[i] for i in range(CHANNELS)}
        mapping[5], mapping[6] = names[6], names[5]
        mapping[9] = None
        fake = _make(client, mapping, names, monkeypatch)
        detail = tmp_path / "check.json"

        result = await _probe(client, columns="all", detail_path=str(detail))

        assert result["channels_probed"] == CHANNELS
        assert result["ok_count"] == CHANNELS - 3
        assert result["mismatch_count"] == 2
        assert result["dead_channels"] == [9]
        assert {m["channel"] for m in result["mismatches"]} == {5, 6}
        swapped = next(m for m in result["mismatches"] if m["channel"] == 5)
        assert swapped["expected"] == "act_5"
        assert swapped["top"] == "act_6"
        assert swapped["rise"] == pytest.approx(0.5)
        # The readout asks the controller for actuators, with no bodies or contacts.
        assert fake.payloads[0] == {"bodies": [], "contacts": [], "actuators": True}
        # One burst-exact hold per channel, at the requested level, on the channel's x.
        first_hold = client.hold_stimulus.await_args_list[0]
        assert first_hold.args[1] == [[0, 0, 5]]
        assert client.hold_stimulus.await_count == CHANNELS
        matrix = json.loads(detail.read_text())
        assert len(matrix["actuators"]) == CHANNELS
        assert len(matrix["channels"]) == CHANNELS
        assert matrix["channels"][5]["delta"][matrix["actuators"].index("act_6")] == 0.5

    @pytest.mark.asyncio
    async def test_non_latched_command_is_read_during_the_hold(self, client, monkeypatch) -> None:
        names = [f"act_{i}" for i in range(6)]
        mapping: dict[int, str | None] = {i: names[i] for i in range(6)}
        mapping[3] = None
        _make(client, mapping, names, monkeypatch, latched=False)

        result = await _probe(client, columns="all")

        assert result["ok_count"] == 5
        assert result["dead_channels"] == [3]
        # The hold covers the minimum apply window, not just the requested bursts.
        assert client.hold_stimulus.await_args_list[0].args[2] >= fc.MOTOR_CHECK_MIN_HOLD_S - 0.001

    @pytest.mark.asyncio
    async def test_reply_stays_under_budget_with_every_channel_wrong(
        self, client, monkeypatch, tmp_path
    ) -> None:
        names = [f"act_{i}" for i in range(CHANNELS)]
        mapping: dict[int, str | None] = {i: names[(i + 1) % CHANNELS] for i in range(CHANNELS)}
        _make(client, mapping, names, monkeypatch)

        result = await _probe(client, columns="all", detail_path=str(tmp_path / "d.json"))

        assert result["mismatch_count"] == CHANNELS
        assert len(result["mismatches"]) == 25
        assert result["mismatches_truncated"] == CHANNELS - 25
        size = len(json.dumps(result).encode())
        print("largest reply bytes:", size)
        assert size < 20_000

    @pytest.mark.asyncio
    async def test_column_list_probes_only_those_channels(self, client, monkeypatch) -> None:
        names = [f"act_{i}" for i in range(8)]
        _make(client, {i: names[i] for i in range(8)}, names, monkeypatch)
        result = await _probe(client, columns=[2, 3])
        assert result["channels_probed"] == 2
        assert result["ok_count"] == 2
        assert "detail_path" not in result

    @pytest.mark.asyncio
    async def test_old_controller_without_actuators_is_reported(self, client, monkeypatch) -> None:
        names = ["a", "b"]
        _make(client, {0: "a", 1: "b"}, names, monkeypatch)

        async def no_actuators(self, *a, **k):
            return {"ok": True, "result": {"bodies": {}}}

        monkeypatch.setattr(MujocoSceneControl, "measure_bodies", no_actuators)
        result = await _probe(client, columns=[0])
        assert result["error"] == "controller_readout_unavailable"

    @pytest.mark.asyncio
    async def test_stimulus_failure_marks_the_channel_failed(self, client, monkeypatch) -> None:
        names = ["a", "b"]
        _make(client, {0: "a", 1: "b"}, names, monkeypatch)
        client.hold_stimulus = AsyncMock(return_value={"success": False, "error": "boom"})
        result = await _probe(client, columns="all")
        assert result["failed_count"] == 2
        assert "boom" in result["failed_channels"][0]["error"]

    @pytest.mark.asyncio
    async def test_level_outside_depth_is_rejected(self, client, monkeypatch) -> None:
        _make(client, {0: "a"}, ["a"], monkeypatch)
        result = await _probe(client, columns="all", intensity_z=10)
        assert "outside the channel depth" in result["error"]

    @pytest.mark.asyncio
    async def test_sensor_mode_still_needs_a_sensor(self, client) -> None:
        result = await client.auto_polarity_probe(OPU)
        assert "sensor_id is required" in result["error"]

    def test_compact_reply_caps_lists(self) -> None:
        rows = [
            {"channel": i, "status": "dead", "expected": None, "top": None, "rise": 0.0}
            for i in range(100)
        ]
        out = compact_reply(rows, 10)
        assert len(out["dead_channels"]) == 10
        assert out["dead_channels_truncated"] == 90

    @pytest.mark.asyncio
    @pytest.mark.parametrize("during", ["hold", "read_before"])
    async def test_cancel_all_stops_the_check(self, client, monkeypatch, during) -> None:
        names = ["a", "b", "c"]
        fake = _make(client, {0: "a", 1: "b", 2: "c"}, names, monkeypatch)
        reads, count = fake.measure, [0]
        held = client.hold_stimulus.side_effect

        async def measure(*a, **k):
            count[0] += 1
            # The second read is the one before the first channel's hold.
            if during == "read_before" and count[0] == 2:
                await client.cancel_stimulus()
            return await reads(*a, **k)

        async def hold(*a, **k):
            out = await held(*a, **k)
            if during == "hold":
                await client.cancel_stimulus()
            return out

        fake.measure = measure
        client.hold_stimulus.side_effect = hold
        result = await _probe(client, columns="all")
        expected = 1 if during == "hold" else 0
        assert client.hold_stimulus.await_count == expected
        assert result["cancelled"] is True
        assert result["channels_probed"] == expected
        assert f"after {expected} of 3 channels" in result["notes"][-1]

    @pytest.mark.asyncio
    async def test_missed_steps_do_not_fail_a_channel(self, client, monkeypatch) -> None:
        _make(client, {0: "a"}, ["a"], monkeypatch)
        state = client.get_stimulus_hold.side_effect

        async def late(hold_id):
            out = await state(hold_id)
            if out["state"] == "finished":
                out = {**out, "state": "ended_early", "ended": "deadline"}
            return out

        client.get_stimulus_hold.side_effect = late
        result = await _probe(client, columns="all")
        assert (result["ok_count"], result["failed_count"]) == (1, 0)
        assert any("ran out of time" in n for n in result["notes"])

    @pytest.mark.asyncio
    async def test_a_failed_check_cancels_its_hold(self, client, monkeypatch) -> None:
        names = ["a", "b"]
        fake = _make(client, {0: "a", 1: "b"}, names, monkeypatch)
        client.cancel_stimulus = AsyncMock(return_value={"success": True})
        reads = fake.measure

        async def fails_while_held(*a, **k):
            if fake.counter <= fake.hold_end:
                return {"ok": False, "error": "controller gone"}
            return await reads(*a, **k)

        fake.measure = fails_while_held
        result = await _probe(client, columns=[0])
        assert result["failed_count"] == 1
        client.cancel_stimulus.assert_awaited_once_with(1)
