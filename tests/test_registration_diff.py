"""compare_device_registration_store ``save_as`` / ``compare_to``: what changed since a moment."""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any

import pytest

from feagi_mcp import registration_diff, server
from feagi_mcp.percentage_coding import INPUT_SECTION, OUTPUT_SECTION


def _channel(name: str, tag: str = "angle") -> dict[str, Any]:
    return {
        "friendly_name": name,
        "channel_index_override": None,
        "device_properties": {"sensor_tag": {"type": "String", "value": tag}},
        "pipeline_stages": [],
    }


def _unit(index: int, name: str, channels: int = 6, tag: str = "angle") -> list[Any]:
    definition = {
        "friendly_name": name,
        "cortical_unit_index": index,
        "io_configuration_flags": {"frame_change_handling": "Absolute"},
        "device_grouping": [_channel(f"{name}-{i}", tag) for i in range(channels)],
    }
    return [definition, {"Percentage": [{"value": 20}, "Linear"]}]


def _registrations(units: int = 2, channels: int = 6, tag: str = "angle") -> dict[str, Any]:
    return {
        INPUT_SECTION: {"Servo": [_unit(i, f"sense-{i}", channels, tag) for i in range(units)]},
        OUTPUT_SECTION: {"PositionalServo": [_unit(0, "drive", channels, tag)]},
        "feedbacks": {"registered_feedbacks": []},
    }


class _Brain:
    """Stands in for ``capabilities/all``; ``agents`` maps agent id to (name, registrations)."""

    def __init__(self) -> None:
        self.agents: dict[str, tuple[str, dict[str, Any]]] = {"id-1": ("arm", _registrations())}

    async def capabilities(self, include_device_registrations: bool = True) -> dict[str, Any]:
        assert include_device_registrations
        return {
            agent_id: {"agent_name": name, "device_registrations": copy.deepcopy(registrations)}
            for agent_id, (name, registrations) in self.agents.items()
        }


@pytest.fixture
def brain(tmp_path, monkeypatch) -> _Brain:
    monkeypatch.setenv("FEAGI_MCP_REGISTRATIONS_DIR", str(tmp_path))
    fake = _Brain()
    monkeypatch.setattr(server.feagi, "list_agent_capabilities_all", fake.capabilities)
    return fake


def _call(**arguments: Any) -> dict[str, Any]:
    return asyncio.run(server.compare_device_registration_store(**arguments))


def test_reordering_and_a_restart_are_not_differences(brain: _Brain) -> None:
    saved = _call(save_as="before")["saved"]
    assert saved["agents"] == [{"agent_name": "arm", "units": 3, "channels": 18}]
    registrations = brain.agents.pop("id-1")[1]
    registrations[INPUT_SECTION]["Servo"].reverse()
    brain.agents["id-2"] = ("arm", registrations)
    out = _call(compare_to="before")
    assert out["same"] is True and out["counts"] == {}
    assert out["agent_id_changed"] == ["arm"]
    assert out["scope"] == "session registrations"
    assert out["compared_to"]["path"] == saved["path"]


def test_each_change_is_reported_once(brain: _Brain) -> None:
    _call(save_as="before")
    registrations = brain.agents["id-1"][1]
    servo = registrations[INPUT_SECTION]["Servo"]
    servo[0][0]["device_grouping"][2]["device_properties"]["sensor_tag"]["value"] = "speed"
    servo[1][0]["device_grouping"].pop()
    registrations[OUTPUT_SECTION]["PositionalServo"][0][0]["device_grouping"].append(
        _channel("extra")
    )
    registrations[OUTPUT_SECTION]["Gripper"] = [_unit(4, "grip", 1)]
    out = _call(compare_to="before")
    assert out["changed"] == [
        {
            "agent": "arm",
            "unit": "sensor/Servo/0",
            "channel": 2,
            "field": "device_properties.sensor_tag.value",
            "before": "angle",
            "after": "speed",
        }
    ]
    assert [(r["unit"], r["channel"]) for r in out["channels_removed"]] == [("sensor/Servo/1", 5)]
    assert [r["name"] for r in out["channels_added"]] == ["extra"]
    assert [(r["unit"], r["channels"]) for r in out["units_added"]] == [("motor/Gripper/4", 1)]
    assert "units_removed" not in out and out["same"] is False


def test_coder_properties_that_are_not_a_mapping_are_compared(brain: _Brain) -> None:
    unit = brain.agents["id-1"][1][INPUT_SECTION]["Servo"][0]
    unit[1] = "Linear"
    _call(save_as="before")
    unit[1] = "Fractional"
    changed = _call(compare_to="before")["changed"]
    assert [(c["field"], c["after"]) for c in changed] == [("coder", "Fractional")]


def test_colliding_channel_indices_are_reported_not_dropped(brain: _Brain) -> None:
    grouping = brain.agents["id-1"][1][INPUT_SECTION]["Servo"][0][0]["device_grouping"]
    grouping[3]["channel_index_override"] = 0
    _call(save_as="before")
    grouping[0]["friendly_name"] = "renamed"
    out = _call(compare_to="before")
    assert any("sensor/Servo/0: channel indices collide" in line for line in out["ambiguous"])
    assert [c["field"] for c in out["changed"]] == ["device_grouping[0].friendly_name"]


def test_duplicates_are_matched_by_content_not_order(brain: _Brain) -> None:
    twin = _registrations(tag="speed")
    brain.agents["id-2"] = ("arm", twin)
    twin[INPUT_SECTION]["Servo"][1][0]["cortical_unit_index"] = 0
    _call(save_as="before")
    twin[INPUT_SECTION]["Servo"].reverse()
    brain.agents = dict(reversed(list(brain.agents.items())))
    out = _call(compare_to="before")
    assert out["same"] is True
    assert any(line.startswith("agent arm: 2 entries") for line in out["ambiguous"])


def test_feedback_order_is_not_a_difference(brain: _Brain) -> None:
    feedbacks = brain.agents["id-1"][1]["feedbacks"]["registered_feedbacks"]
    feedbacks += [{"name": "a"}, {"name": "b"}]
    _call(save_as="before")
    feedbacks.reverse()
    assert _call(compare_to="before")["same"] is True


def test_a_snapshot_saved_for_one_agent_ignores_the_others(brain: _Brain) -> None:
    _call(save_as="before", agent_name="arm")
    brain.agents["id-9"] = ("camera", _registrations(units=1))
    assert _call(compare_to="before")["same"] is True
    assert _call(compare_to="before", agent_name="camera")["error"] == "agent_not_in_snapshot"
    del brain.agents["id-1"]
    assert _call(compare_to="before")["agents_removed"] == ["arm"]


def test_errors_save_nothing_and_say_why(brain: _Brain) -> None:
    missing = _call(compare_to="never")
    assert missing["error"] == "snapshot_not_found" and missing["saved_labels"] == []
    assert _call(save_as="../escape")["error"] == "bad_snapshot"
    assert _call(save_as="x", agent_name="nobody")["error"] == "agent_not_found"
    brain.agents.clear()
    assert _call(save_as="x")["error"] == "no_registered_devices"
    assert registration_diff.saved_labels() == []


def test_saving_over_a_label_compares_first_and_says_so(brain: _Brain) -> None:
    _call(save_as="before")
    brain.agents["id-1"][1][INPUT_SECTION]["Servo"].pop()
    out = _call(compare_to="before", save_as="before")
    assert [r["unit"] for r in out["units_removed"]] == ["sensor/Servo/1"]
    assert out["saved"]["replaced_snapshot_from"]
    assert _call(compare_to="before")["same"] is True


def test_without_the_new_arguments_the_store_comparison_is_unchanged(monkeypatch) -> None:
    async def stores(agent_name: str | None = None) -> dict[str, Any]:
        return {"stores_for": agent_name}

    monkeypatch.setattr(server.feagi, "compare_device_registration_store", stores)
    assert _call() == {"stores_for": None}
    assert _call(agent_name="arm") == {"stores_for": "arm"}


def test_reply_stays_under_budget_when_everything_changed(brain: _Brain) -> None:
    brain.agents["id-1"] = ("arm", _registrations(units=20, channels=40, tag="x" * 300))

    async def sent(**arguments: Any) -> Any:
        return await server.mcp.call_tool("compare_device_registration_store", arguments)

    asyncio.run(sent(save_as="before"))
    brain.agents["id-1"] = ("arm", _registrations(units=20, channels=40, tag="y" * 300))
    result = asyncio.run(sent(compare_to="before"))
    size = server.tool_reply_bytes(result)
    print("reply bytes, every channel changed:", size)
    assert size <= registration_diff.REPLY_BUDGET_BYTES
    content = result[0] if isinstance(result, tuple) else result
    out = json.loads(content[0].text)
    total = 21 * 40
    assert out["counts"]["changed"] == total
    assert len(out["changed"]) + out["left_out"]["changed"] == total
