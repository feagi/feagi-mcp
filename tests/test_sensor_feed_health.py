"""feed_stalled: a registered sensory agent whose IPU areas show no sensor data."""

from __future__ import annotations

from typing import Any

from feagi_mcp.sensor_feed_health import feed_stalled_findings
from tests.io_fixtures import registration

IPU_A = "IPUA0000001="
IPU_B = "IPUB0000001="


def _caps(sensory: bool, index: int = 0) -> dict[str, Any]:
    return {
        "agent_name": "ctl",
        "capabilities": {"sensory": sensory},
        "device_registrations": {
            "input_units_and_encoder_properties": registration("Servo", index=index)[
                "output_units_and_decoder_properties"
            ]
        },
    }


def _areas() -> dict[str, dict[str, Any]]:
    base = {"cortical_group": "IPU", "cortical_dimensions": [3, 1, 101], "subunit_id": 0}
    return {IPU_A: {**base, "unit_id": 0, "cortical_name": "pos"}}


def _snap(*ids: str) -> dict[str, Any]:
    return {"areas": [{"cortical_id": i, "neuron_count": 3, "samples": [{"x": 0}]} for i in ids]}


def test_stalled_agent_is_flagged() -> None:
    out = feed_stalled_findings({"a": _caps(True)}, _areas(), [_snap(), _snap()])
    assert len(out) == 1
    assert out[0]["check"] == "feed_stalled"
    assert out[0]["agent_id"] == "a"
    assert [x["cortical_id"] for x in out[0]["silent_ipu_areas"]] == [IPU_A]


def _two_units() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """One agent that owns ``IPU_A`` and ``IPU_B``."""
    areas = _areas()
    areas[IPU_B] = {**areas[IPU_A], "unit_id": 1, "cortical_name": "link"}
    caps = _caps(True)
    units = caps["device_registrations"]["input_units_and_encoder_properties"]
    units["Servo"].append(
        registration("Servo", index=1)["output_units_and_decoder_properties"]["Servo"][0]
    )
    return caps, areas


def test_partial_feed_is_a_warning() -> None:
    """A held frame that is silent while another IPU is live still warns."""
    caps, areas = _two_units()
    for area in areas.values():
        area["sensory_hold_last_frame"] = True
    out = feed_stalled_findings({"a": caps}, areas, [_snap(IPU_B), _snap(IPU_B)])
    assert [f["check"] for f in out] == ["feed_partial"]
    assert out[0]["severity"] == "warning"
    assert [x["cortical_id"] for x in out[0]["silent_ipu_areas"]] == [IPU_A]


def test_partial_feed_skips_areas_that_do_not_hold_last_frame() -> None:
    """A frame or event IPU (hold off) is quiet in a burst without being stalled."""
    caps, areas = _two_units()
    areas[IPU_A]["sensory_hold_last_frame"] = False
    areas[IPU_B]["sensory_hold_last_frame"] = True
    out = feed_stalled_findings({"a": caps}, areas, [_snap(IPU_B), _snap(IPU_B)])
    assert out == []


def test_partial_feed_lists_only_areas_that_hold() -> None:
    """Hold-off silence is omitted; a silent held area beside a live IPU still warns."""
    caps, areas = _two_units()
    areas[IPU_A]["sensory_hold_last_frame"] = True
    areas[IPU_B]["sensory_hold_last_frame"] = False
    ipu_c = "IPUC0000001="
    areas[ipu_c] = {
        **areas[IPU_A],
        "unit_id": 2,
        "cortical_name": "frame",
        "sensory_hold_last_frame": False,
    }
    units = caps["device_registrations"]["input_units_and_encoder_properties"]
    units["Servo"].append(
        registration("Servo", index=2)["output_units_and_decoder_properties"]["Servo"][0]
    )
    out = feed_stalled_findings({"a": caps}, areas, [_snap(IPU_B), _snap(IPU_B)])
    assert [f["check"] for f in out] == ["feed_partial"]
    assert [x["cortical_id"] for x in out[0]["silent_ipu_areas"]] == [IPU_A]
    assert out[0]["live_ipu_count"] == 1


def test_unspecified_hold_still_warns() -> None:
    """No ``sensory_hold_last_frame`` on the record is not evidence the silence is normal."""
    caps, areas = _two_units()
    out = feed_stalled_findings({"a": caps}, areas, [_snap(IPU_B), _snap(IPU_B)])
    assert [f["check"] for f in out] == ["feed_partial"]
    assert [x["cortical_id"] for x in out[0]["silent_ipu_areas"]] == [IPU_A]


def test_all_silent_still_stalls_when_hold_is_off() -> None:
    """A feed with no live IPU is stalled even when the areas do not hold a frame."""
    caps, areas = _two_units()
    for area in areas.values():
        area["sensory_hold_last_frame"] = False
    out = feed_stalled_findings({"a": caps}, areas, [_snap(), _snap()])
    assert [f["check"] for f in out] == ["feed_stalled"]


def test_healthy_agent_is_not_flagged() -> None:
    assert feed_stalled_findings({"a": _caps(True)}, _areas(), [_snap(), _snap(IPU_A)]) == []


def test_non_sensory_agent_is_ignored() -> None:
    assert feed_stalled_findings({"a": _caps(False)}, _areas(), [_snap(), _snap()]) == []
