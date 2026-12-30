"""The feagi-core pin follows the Python SDK version (scripts/check_sdk_pin.py)."""

from __future__ import annotations

import pytest

from scripts.check_sdk_pin import DEFAULT_SDK, ROOT, pin_problem, pinned_version, project_version


def test_pin_matches_sdk_checkout() -> None:
    """A development Studio installs both checkouts together, so they must agree."""
    sdk = DEFAULT_SDK / "pyproject.toml"
    if not sdk.is_file():
        pytest.skip("no feagi-python-sdk checkout next to feagi-mcp")
    pinned = pinned_version((ROOT / "pyproject.toml").read_text("utf-8"))
    problem = pin_problem(pinned, project_version(sdk.read_text("utf-8")), f"the SDK in {sdk}")
    assert problem is None, problem


def test_mismatch_names_both_versions() -> None:
    problem = pin_problem("2.6.29", "2.6.30", "the SDK")
    assert problem is not None
    assert "2.6.29" in problem and "2.6.30" in problem
    assert pin_problem("2.6.30", "2.6.30", "the SDK") is None


def test_pin_must_be_exact() -> None:
    with pytest.raises(ValueError, match="must pin feagi-core"):
        pinned_version('dependencies = [\n    "feagi-core>=2.6.29",\n]\n')
