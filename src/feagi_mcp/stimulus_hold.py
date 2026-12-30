"""Argument checks of the timed stimuli (``hold_stimulus`` and ``schedule_stimulus``).

The stimuli are sent by this process: see :mod:`feagi_mcp.stimulus_loop`.
"""

from __future__ import annotations

import math
from typing import Any

MAX_LABEL_LEN = 64
# Said with every started and ended stimulus: ending one stops the neurons, not always the body.
STOP_NOTE = (
    "Ending a stimulus doesn't always stop a wheel or joint. Pausing the brain ends its control, "
    "but the body's controller has to stop the body."
)

# The core holds a potential as a 32-bit float, so the echo differs by a share of its size.
POTENTIAL_TOLERANCE = 1e-6


def validate_potential(potential: Any) -> str | None:
    """An error message when ``potential`` is not None, a finite number and > 0."""
    if potential is None:
        return None
    if isinstance(potential, bool) or not isinstance(potential, (int, float)):
        return f"potential must be a finite number > 0, got {potential!r}"
    if not math.isfinite(potential) or potential <= 0:
        return f"potential must be a finite number > 0, got {potential!r}"
    return None


def check_applied_potential(potential: float | None, result: dict[str, Any]) -> str | None:
    """An error message when FEAGI did not apply the requested ``potential``.

    An older FEAGI ignores the request field and returns no ``applied_potential``; the probe
    then fired at the server default, so the result must not pass as the requested probe.
    """
    if potential is None:
        return None
    applied = result.get("applied_potential")
    if (
        isinstance(applied, bool)
        or not isinstance(applied, (int, float))
        or not math.isclose(applied, potential, rel_tol=POTENTIAL_TOLERANCE)
    ):
        return (
            f"the running FEAGI did not apply the requested potential {potential:g} "
            f"(applied_potential={applied!r}); the neurons fired at its default. "
            "Update FEAGI to a version that supports `potential`."
        )
    return None


def validate_label(label: Any) -> str | None:
    """An error message when ``label`` is not None or a non-empty string of <= 64 characters."""
    if label is None:
        return None
    if not isinstance(label, str) or not label.strip() or len(label.strip()) > MAX_LABEL_LEN:
        return f"label must be a non-empty string of at most {MAX_LABEL_LEN} characters"
    return None


def validate_hold_args(
    voxels: Any, duration_s: Any, start_delay_s: Any = 0.0
) -> tuple[list[list[int]], float, float] | str:
    """Normalized ``(voxels, duration_s, start_delay_s)`` or an error message."""
    if not isinstance(voxels, list) or not voxels:
        return "voxels must be a non-empty list of [x, y, z]"
    clean: list[list[int]] = []
    for v in voxels:
        if not isinstance(v, (list, tuple)) or len(v) != 3:
            return f"voxel {v!r} is not [x, y, z]"
        if not all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in v):
            return f"voxel {v!r} is not non-negative integers [x, y, z]"
        clean.append([int(v[0]), int(v[1]), int(v[2])])
    if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
        return "duration_s must be a number"
    duration = float(duration_s)
    if not math.isfinite(duration) or duration <= 0:
        return "duration_s must be a finite number > 0"
    if isinstance(start_delay_s, bool) or not isinstance(start_delay_s, (int, float)):
        return "start_delay_s must be a number"
    delay = float(start_delay_s)
    if not math.isfinite(delay) or delay < 0:
        return "start_delay_s must be a finite number >= 0"
    return clean, duration, delay
