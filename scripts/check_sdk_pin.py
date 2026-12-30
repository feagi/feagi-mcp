"""Check that the pinned ``feagi-core`` version is the Python SDK's current version.

A development Studio installs this checkout and ``feagi-python-sdk`` together, so pip
refuses the install when the two differ. Released builds take both from PyPI.

Usage:
    python scripts/check_sdk_pin.py               # compare with ../feagi-python-sdk
    python scripts/check_sdk_pin.py --sdk PATH    # compare with another SDK checkout
    python scripts/check_sdk_pin.py --pypi        # compare with the newest release on PyPI
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SDK = ROOT.parent / "feagi-python-sdk"
PYPI_URL = "https://pypi.org/pypi/feagi-core/json"


def pinned_version(pyproject: str) -> str:
    """The exact ``feagi-core`` version this package depends on."""
    match = re.search(r'^\s*"feagi-core==([^"\s;]+)"', pyproject, re.MULTILINE)
    if match is None:
        raise ValueError("pyproject.toml must pin feagi-core with ==")
    return match.group(1)


def project_version(pyproject: str) -> str:
    """The ``[project]`` version (tomllib is 3.11+, so this reads the line)."""
    match = re.search(r'^version = "([^"]+)"', pyproject, re.MULTILINE)
    if match is None:
        raise ValueError("pyproject.toml has no version line")
    return match.group(1)


def pin_problem(pinned: str, sdk_version: str, source: str) -> str | None:
    """Say how the pin and the SDK differ, or None when they agree."""
    if pinned == sdk_version:
        return None
    return (
        f"feagi-mcp pins feagi-core=={pinned}, but {source} is {sdk_version}. "
        "The two must match: change the pin with the SDK version, and publish feagi-core first."
    )


def newest_on_pypi() -> str:
    with urllib.request.urlopen(PYPI_URL, timeout=30) as response:
        return str(json.load(response)["info"]["version"])


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sdk", type=Path, default=DEFAULT_SDK, help="SDK checkout")
    group.add_argument("--pypi", action="store_true", help="use the newest PyPI release")
    args = parser.parse_args()

    pinned = pinned_version((ROOT / "pyproject.toml").read_text("utf-8"))
    if args.pypi:
        sdk_version, source = newest_on_pypi(), "the newest feagi-core on PyPI"
    else:
        sdk_version = project_version((args.sdk / "pyproject.toml").read_text("utf-8"))
        source = f"the SDK in {args.sdk}"

    problem = pin_problem(pinned, sdk_version, source)
    print(problem or f"ok: feagi-core=={pinned} matches {source}")
    return 1 if problem else 0


if __name__ == "__main__":
    raise SystemExit(main())
