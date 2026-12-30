"""IO fields of an area come from its FEAGI record, never from its id."""

import json
from pathlib import Path

from feagi_mcp.cortical_id_decode import (
    io_area_fields,
    io_flag_datasheet_fields,
    percentage_kind,
)


def _area(**over):
    record = {
        "cortical_group": "OPU",
        "cortical_subtype": "opse",
        "unit_id": 4,
        "subunit_id": 1,
        "group_id": 4,
        "coding_signage": "Percentage Unsigned",
        "encoding_type": "Incremental",
        "encoding_format": "Linear",
    }
    record.update(over)
    return record


def test_io_fields_come_from_the_record() -> None:
    out = io_area_fields(_area())
    assert out["io_kind"] == "motor_output" and out["subtype_4char"] == "opse"
    assert out["cortical_unit_index"] == 4 and out["cortical_subunit_index"] == 1
    assert out["signed"] is False and out["kind"] is None
    assert out["frame_change_handling"] == "Incremental" and out["positioning"] == "Linear"
    assert out["mapping_hints"]["ros_connector_device_group_id"] == 4


def test_named_kinds_and_missing_codings() -> None:
    out = io_area_fields(
        _area(cortical_group="IPU", coding_signage="Boolean", encoding_type="NotApplicable")
    )
    assert out["io_kind"] == "sensory" and out["kind"] == "Boolean"
    assert out["signed"] is False and out["frame_change_handling"] is None


def test_non_io_and_missing_record() -> None:
    assert io_area_fields({"cortical_group": "CUSTOM"}) == {"ok": True, "io_kind": "non_io"}
    for bad in (None, {}, {"error": "HTTP 400"}):
        assert io_area_fields(bad)["ok"] is False


def test_percentage_kind_reads_the_template() -> None:
    template = {
        "isim": {
            "subunits": {
                "1": {
                    "supported_data_types": [
                        {"variant": "SignedPercentage4D", "config_value": 8},
                    ]
                }
            }
        }
    }
    assert percentage_kind(template, "isim", 1, True) == "SignedPercentage4D"
    assert percentage_kind(template, "isim", 1, False) is None
    assert percentage_kind(template, "isim", 0, True) is None
    assert percentage_kind({}, "isim", 1, True) is None


def test_shared_io_flag_fixture_matches_the_rust_flag_rules() -> None:
    """``io-flag-fixture.json`` is the same table feagi-core and Composer assert."""
    cases = json.loads(
        (Path(__file__).parent / "io-flag-fixture.json").read_text(encoding="utf-8")
    )["cases"]
    assert len(cases) >= 15
    for case in cases:
        expected = None if case["expect"] == "invalid" else case["expect"]
        assert io_flag_datasheet_fields(case["flag"]) == expected, case["note"]
