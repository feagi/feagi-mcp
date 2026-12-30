"""Tests for area metadata functionality."""

import pytest

from feagi_mcp.area_metadata import (
    area_record_matches_name_search,
    area_title_matches_search,
    enrich_area_list,
    get_semantic_info,
)


def test_get_semantic_info():
    """Test getting semantic information for a subtype."""
    result = get_semantic_info("omot")

    assert result["area_type"] == "omot"
    assert result["category"] == "motor_control"
    assert isinstance(result["capabilities"], list)
    for key in ("purpose", "supported_devices", "data_format", "typical_use"):
        assert key in result


def test_get_semantic_info_unknown():
    """Test semantic info for unknown area type."""
    for subtype in ("zzzz", None):
        result = get_semantic_info(subtype)
        assert result["area_type"] == "unknown"
        assert result["purpose"] == "Unknown cortical area type"


def test_enrich_area_list():
    """Records are enriched by their subtype, whatever their id."""
    result = enrich_area_list(
        [
            {"cortical_id": "AfvvvwAQg_4=", "cortical_subtype": "omot"},
            {"cortical_id": "AkKxqwAQg_4=", "cortical_subtype": "ogaz"},
        ]
    )

    assert [(r["id"], r["area_type"]) for r in result] == [
        ("AfvvvwAQg_4=", "omot"),
        ("AkKxqwAQg_4=", "ogaz"),
    ]


def test_all_area_types_have_metadata():
    """Test that all defined area types have complete metadata."""
    from feagi_mcp.area_metadata import CORTICAL_TYPE_METADATA

    required_keys = [
        "category",
        "type",
        "purpose",
        "capabilities",
        "supported_devices",
        "data_format",
        "typical_use",
    ]

    for area_type, metadata in CORTICAL_TYPE_METADATA.items():
        for key in required_keys:
            assert key in metadata, f"Area type {area_type} missing key: {key}"

        assert isinstance(metadata["capabilities"], list)
        assert isinstance(metadata["supported_devices"], list)
        assert len(metadata["purpose"]) > 0
        assert len(metadata["typical_use"]) > 0


def test_vision_alias_matches_iimg_title() -> None:
    """Spoken 'vision' must find simple-vision IPU titles."""
    assert area_title_matches_search("iimg Unit 0", "vision")
    assert area_title_matches_search("iimg Unit 0", "simple vision")
    assert not area_title_matches_search("iten Unit 0", "vision")


def test_vision_alias_matches_iimg_record_by_subtype() -> None:
    """Catalog rows titled without 'vision' still match via their subtype."""
    area = {
        "cortical_id": "aWltZwkAAAA=",
        "cortical_name": "iimg Unit 0",
        "cortical_subtype": "iimg",
    }
    assert area_record_matches_name_search(area, "vision")
    assert area_record_matches_name_search(area, "simple vision")
    assert not area_record_matches_name_search(area, "text")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
