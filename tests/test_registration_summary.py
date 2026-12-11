"""get_agent_device_registrations: the short per-unit view and ``full=True``."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from feagi_mcp import registration_summary, server
from feagi_mcp.percentage_coding import INPUT_SECTION, OUTPUT_SECTION
from feagi_mcp.registration_diff import REPLY_BUDGET_BYTES


def _channel(name: str, key: str = "sensor_name") -> dict[str, Any]:
    return {
        "friendly_name": f"friendly-{name}",
        "channel_index_override": None,
        "device_properties": {
            key: {"type": "String", "value": name},
            "source_model": {"type": "String", "value": "/a/long/path/to/model.xml" * 4},
        },
        "physical_range": {"value_at_0": -1.5, "value_at_1": 1.5, "unit": "rad"},
    }


def _record(units: int = 1, channels: int = 3) -> dict[str, Any]:
    def unit(index: int, key: str, coder: Any) -> list[Any]:
        definition = {
            "friendly_name": f"bundle-{index}",
            "cortical_unit_index": index,
            "io_configuration_flags": {"frame_change_handling": "Absolute"},
            "device_grouping": [_channel(f"joint_{index}_{c}", key) for c in range(channels)],
        }
        return [definition, coder]

    speeds = [0.2000000029] * channels
    return {
        "agent_id": "id-1",
        "agent_name": "arm",
        "capabilities": {"motor": True},
        "device_registrations": {
            INPUT_SECTION: {
                "Servo": [
                    unit(i, "sensor_name", {"Percentage": [{"value": 10}, "Linear", True, "D1"]})
                    for i in range(units)
                ]
            },
            OUTPUT_SECTION: {
                "PositionalServo": [
                    unit(
                        0,
                        "actuator_name",
                        {"PositionalServoTargetSpeed": [{"value": 20}, "Linear", speeds, 0.05]},
                    )
                ]
            },
            "feedbacks": {"registered_feedbacks": []},
        },
    }


@pytest.fixture
def served(monkeypatch) -> dict[str, Any]:
    holder: dict[str, Any] = {"record": _record()}

    async def read(agent_id: str) -> dict[str, Any]:
        assert agent_id == "id-1"
        return holder["record"]

    monkeypatch.setattr(server.feagi, "get_agent_device_registrations", read)
    return holder


def _call(**arguments: Any) -> tuple[dict[str, Any], int]:
    async def run() -> Any:
        return await server.mcp.call_tool(
            "get_agent_device_registrations", {"agent_id": "id-1", **arguments}
        )

    result = asyncio.run(run())
    content = result[0] if isinstance(result, tuple) else result
    return json.loads(content[0].text), server.tool_reply_bytes(result)


def test_default_is_one_entry_per_unit(served: dict[str, Any]) -> None:
    served["record"] = _record(channels=6)
    out, _ = _call()
    motor, sensor = out["units"]
    assert motor["unit"] == "motor/PositionalServo/0"
    assert motor["channels"]["0"] == "joint_0_0 (-1.5..1.5 rad)"
    assert motor["incremental_step_size_0_1"] == 0.05
    assert "[6 values]" in motor["coder"]
    assert sensor["unit"] == "sensor/Servo/0" and sensor["name"] == "bundle-0"
    assert sensor["flags"] == "frame_change_handling=Absolute"
    assert sensor["coder"] == '{"Percentage":[10,"Linear",true,"D1"]}'
    assert "source_model" not in json.dumps(out)
    assert "sections_only_in_full" not in out


def test_full_and_errors_pass_through(served: dict[str, Any]) -> None:
    assert _call(full=True)[0] == served["record"]
    served["record"] = {"error": "Agent id-1 not found in capabilities"}
    assert _call()[0] == served["record"]


def test_collisions_and_other_shapes_are_named(served: dict[str, Any]) -> None:
    registrations = served["record"]["device_registrations"]
    registrations[INPUT_SECTION]["Servo"][0][0]["device_grouping"][1]["channel_index_override"] = 0
    registrations["output_units"] = {"servo": {"0": {}}}
    out, _ = _call()
    sensor = out["units"][1]
    assert "channels" not in sensor and "full=true" in sensor["channels_note"]
    assert out["sections_only_in_full"] == ["output_units"]
    assert out["ambiguous"]


@pytest.mark.parametrize(("units", "channels"), [(1, 2000), (300, 4)])
def test_large_bodies_stay_under_budget_and_count_cuts(
    served: dict[str, Any], units: int, channels: int
) -> None:
    served["record"] = _record(units=units, channels=channels)
    out, size = _call()
    print("reply bytes", units, "units x", channels, "channels:", size)
    assert size <= REPLY_BUDGET_BYTES
    total = (units + 1) * channels
    shown = sum(len(u.get("channels", {})) for u in out["units"])
    cut = sum(u.get("channels_left_out", 0) for u in out["units"])
    dropped_units = out.get("units_left_out", 0)
    assert len(out["units"]) + dropped_units == units + 1
    if not dropped_units:
        assert shown + cut == total


def test_summary_reads_the_budget_it_is_given() -> None:
    small = registration_summary.summarize_registrations(_record(channels=40), budget=1500)
    assert any(u.get("channels_left_out") for u in small["units"])
