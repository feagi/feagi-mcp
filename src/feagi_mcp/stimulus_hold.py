"""Hold a stimulus on voxels for a duration as one server-side stimulus schedule.

A hold is one ``POST /v1/simulation/stimulus_schedule`` with a single entry at burst offset D
(0 without a start delay), ``repeat: {period_bursts: 1}`` and ``repeat_bursts: N``. FEAGI fires
the voxels inside its burst loop on every burst of the window and enforces the end itself, so
the call returns at once and nothing runs in this process. The hold id is the integer schedule
id FEAGI returns.

FEAGI echoes ``repeat_until_burst`` and ``label`` (and ``applied_potential``) in the response.
An older FEAGI ignores those request fields and would leave an unbounded or unlabelled
schedule running, so the echo is checked and a mismatch cancels the schedule (see
:func:`check_schedule_echo`). The helpers here are pure; the HTTP calls live in
:class:`feagi_mcp.feagi_client.FeagiClient`.
"""

from __future__ import annotations

import math
from typing import Any

# Longest hold or renewal, in seconds. A longer stimulus is renewed in steps.
MAX_HOLD_S = 600.0
MAX_LABEL_LEN = 64
# Window records kept for ``get_stimulus_hold`` verification; the oldest are dropped first.
MAX_HOLD_RECORDS = 50

# First per-entry potential mismatches a schedule reply lists. Same "first N in the
# summary" pattern as ``spike_record.MAX_RUNS_LISTED`` and ``runtime_diagnostics.EVENT_LIMIT``.
MAX_POTENTIAL_MISMATCHES_LISTED = 20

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
        or abs(applied - potential) > POTENTIAL_TOLERANCE
    ):
        return (
            f"the running FEAGI did not apply the requested potential {potential:g} "
            f"(applied_potential={applied!r}); the neurons fired at its default. "
            "Update FEAGI to a version that supports `potential`."
        )
    return None


def _applied_value_differs(requested: float, applied: Any) -> bool:
    """True when ``applied`` is not the requested potential, within tolerance."""
    return (
        isinstance(applied, bool)
        or not isinstance(applied, (int, float))
        or abs(float(applied) - float(requested)) > POTENTIAL_TOLERANCE
    )


def _mismatch_record(index: int, requested: float, applied: Any) -> dict[str, Any]:
    """One per-entry potential mismatch: index, requested value, echoed value."""
    return {"index": index, "requested": requested, "applied": applied}


def collect_entry_potential_mismatches(
    entry_potentials: list[float | None] | None, result: dict[str, Any]
) -> dict[str, Any]:
    """Compare every requested entry potential to FEAGI's echo.

    Walks the whole list when ``applied_potentials`` is present (one number per entry).
    A response without that key is an older FEAGI: only the first entry can be compared,
    via ``applied_potential``. An omitted entry potential is the server default and is not
    compared. The echoed list is not copied into the result.

    Counts: ``entries`` (request length), ``scheduled`` (echo length, or the request length
    when the schedule was accepted without a per-entry list), ``verified`` (requested
    potentials that matched), ``mismatched`` (requested potentials that did not).
    ``mismatches`` is every mismatch, in entry order. ``error`` is set when the list is
    present and wrong; a missing list leaves the first-entry error to
    :func:`check_applied_potential`.
    """
    requested = list(entry_potentials or [])
    entries = len(requested)
    list_present = "applied_potentials" in result
    echoed = result.get("applied_potentials") if list_present else None
    if not list_present:
        mismatches: list[dict[str, Any]] = []
        verified = 0
        if requested and requested[0] is not None:
            applied = result.get("applied_potential")
            if _applied_value_differs(requested[0], applied):
                mismatches.append(_mismatch_record(0, requested[0], applied))
            else:
                verified = 1
        return {
            "entries": entries,
            "scheduled": entries,
            "verified": verified,
            "mismatched": len(mismatches),
            "mismatches": mismatches,
            "error": None,
        }
    if not isinstance(echoed, list) or len(echoed) != entries:
        got = len(echoed) if isinstance(echoed, list) else type(echoed).__name__
        return {
            "entries": entries,
            "scheduled": len(echoed) if isinstance(echoed, list) else 0,
            "verified": 0,
            "mismatched": entries,
            "mismatches": [],
            "error": (
                "applied_potentials does not list one potential per entry "
                f"({entries} entries, got {got})"
            ),
        }
    mismatches = []
    verified = 0
    for index, (want, applied) in enumerate(zip(requested, echoed, strict=True)):
        if want is None:
            continue
        if _applied_value_differs(want, applied):
            mismatches.append(_mismatch_record(index, want, applied))
        else:
            verified += 1
    error = None
    if mismatches:
        first = mismatches[0]
        error = (
            f"entries[{first['index']}] potential {first['requested']:g} was not applied "
            f"(applied_potentials[{first['index']}]={first['applied']!r})"
        )
    return {
        "entries": entries,
        "scheduled": len(echoed),
        "verified": verified,
        "mismatched": len(mismatches),
        "mismatches": mismatches,
        "error": error,
    }


def check_entry_applied_potentials(
    entry_potentials: list[float | None] | None, result: dict[str, Any]
) -> str | None:
    """An error when ``applied_potentials`` is present and does not match every requested entry.

    A response without the key is an older FEAGI: only ``applied_potential`` (the first entry)
    can be checked. When the key is present it must be one number per entry, and each entry that
    requested a potential must match. An omitted entry potential is the server default and is
    not compared here. Every present entry is checked; the message names the first mismatch
    and does not include the echoed list.
    """
    if entry_potentials is None or "applied_potentials" not in result:
        return None
    error = collect_entry_potential_mismatches(entry_potentials, result)["error"]
    return error if isinstance(error, str) else None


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
    if not math.isfinite(duration) or not 0 < duration <= MAX_HOLD_S:
        return f"duration_s must be in (0, {MAX_HOLD_S:g}] (renew_stimulus extends a hold)"
    if isinstance(start_delay_s, bool) or not isinstance(start_delay_s, (int, float)):
        return "start_delay_s must be a number"
    delay = float(start_delay_s)
    if not math.isfinite(delay) or delay < 0:
        return "start_delay_s must be a finite number >= 0"
    return clean, duration, delay


def bursts_for_seconds(
    seconds: float, burst_interval_s: Any, minimum: int = 1
) -> tuple[int, str | None]:
    """Whole bursts that cover ``seconds`` (rounded up, at least ``minimum``), or an error."""
    if (
        isinstance(burst_interval_s, bool)
        or not isinstance(burst_interval_s, (int, float))
        or not math.isfinite(burst_interval_s)
        or burst_interval_s <= 0
    ):
        return 0, "burst_interval_seconds unavailable from /v1/burst_engine/config"
    return max(minimum, math.ceil(seconds / burst_interval_s)), None


def check_schedule_echo(
    result: dict[str, Any],
    *,
    label: str | None,
    repeat_bursts: int | None,
    potential: float | None,
    min_start_burst: int | None = None,
    entry_potentials: list[float | None] | None = None,
) -> str | None:
    """An error message when FEAGI's schedule receipt does not echo what was requested.

    FEAGI always returns ``repeat_until_burst`` and ``label``; a bounded repeat of N bursts
    must end at ``start_burst + N - 1`` and report that burst as ``end_burst``. A missing or
    different echo means an older FEAGI ignored the field, so the schedule is not what the
    caller asked for. ``min_start_burst`` (the burst counter at request plus the start delay in
    bursts) is the earliest burst the schedule may start on; an earlier ``start_burst`` means
    the delay was not applied.
    """
    problems: list[str] = []
    if min_start_burst is not None:
        first = result.get("start_burst")
        if not isinstance(first, int) or isinstance(first, bool) or first < min_start_burst:
            problems.append(f"start_burst={first!r} (expected >= {min_start_burst})")
    if repeat_bursts is not None:
        start = result.get("start_burst")
        until = result.get("repeat_until_burst")
        end = result.get("end_burst")
        if not isinstance(start, int) or isinstance(start, bool):
            problems.append(f"start_burst={start!r}")
        elif until != start + repeat_bursts - 1 or isinstance(until, bool):
            problems.append(f"repeat_until_burst={until!r} (expected {start + repeat_bursts - 1})")
        elif end != until:
            problems.append(f"end_burst={end!r} (expected {until})")
    expected_label = label.strip() if label is not None else None
    if result.get("label") != expected_label:
        problems.append(f"label={result.get('label')!r} (expected {expected_label!r})")
    if problems:
        return (
            "the running FEAGI did not echo the schedule it was asked for ("
            + "; ".join(problems)
            + "); update FEAGI to a version with bounded, labelled stimulus schedules."
        )
    single = check_applied_potential(potential, result)
    listed = check_entry_applied_potentials(entry_potentials, result)
    if single and listed:
        return f"{single} {listed}"
    return single or listed


def window_record(
    result: dict[str, Any], area_id: str, bursts: int, delay_bursts: int = 0
) -> dict[str, Any]:
    """The in-process record of one accepted hold, kept to verify it later."""
    record: dict[str, Any] = {
        "hold_id": result["schedule_id"],
        "area_id": area_id,
        "start_burst": result["start_burst"],
        "end_burst": result["end_burst"],
        "bursts": bursts,
        "start_delay_bursts": delay_bursts,
    }
    if result.get("label") is not None:
        record["label"] = result["label"]
    return record


def remember_hold(records: dict[int, dict[str, Any]], record: dict[str, Any]) -> None:
    """Store ``record`` by hold id, dropping the oldest records beyond ``MAX_HOLD_RECORDS``."""
    records[record["hold_id"]] = record
    while len(records) > MAX_HOLD_RECORDS:
        del records[next(iter(records))]


def hold_state(
    record: dict[str, Any] | None, row: dict[str, Any] | None, burst: int | None
) -> dict[str, Any]:
    """The state of one hold from FEAGI's schedule listing and the in-process window record.

    ``row`` is the hold's entry in ``GET /v1/simulation/stimulus_schedule`` (None when not
    listed); ``burst`` is the current burst counter. A listed hold is ``active``. An unlisted
    one is ``finished`` when the burst counter has passed its recorded end, otherwise
    ``ended_early`` (cancelled, or FEAGI cleared its schedules on a genome load or engine stop).
    ``window_matches_record`` is False when the live window differs from the recorded one,
    which a renewal made outside this server can cause.
    """
    out: dict[str, Any] = {}
    if record is not None:
        out["area_id"] = record["area_id"]
    if row is not None:
        out["state"] = "active"
        for key in ("start_burst", "end_burst", "label", "next_burst"):
            if row.get(key) is not None:
                out[key] = row[key]
        if record is not None:
            out["window_matches_record"] = (
                row.get("start_burst") == record["start_burst"]
                and row.get("end_burst") == record["end_burst"]
            )
        return out
    if record is None:
        raise ValueError("a hold that is not listed needs its record")
    out.update(start_burst=record["start_burst"], end_burst=record["end_burst"])
    if "label" in record:
        out["label"] = record["label"]
    passed = isinstance(burst, int) and burst > record["end_burst"]
    out["state"] = "finished" if passed else "ended_early"
    if burst is not None:
        out["current_burst"] = burst
    return out
