"""Pure helpers for the motor channel check (``auto_polarity_probe`` with actuator readout).

The check force-fires one OPU channel at a time and reads the MuJoCo controller's
per-actuator command (``measure`` with ``actuators: true``). For each channel it records
which actuator's command rose most versus the pre-stimulus read, compares it with the actuator
the device registration names for that channel, and builds a compact reply plus a full
channel x actuator matrix for a file. No I/O here: the client does the reads and writes.
"""

from __future__ import annotations

from typing import Any

from feagi_mcp.registration_units import channel_entries

#: Registration keys that name the actuator a channel is meant to drive, first match wins.
EXPECTED_NAME_KEYS = ("actuator_name", "channel_name", "friendly_name")
DEFAULT_MAX_LISTED = 25
TOP_RESPONDERS_KEPT = 5

STATUS_OK = "ok"
STATUS_MISMATCH = "mismatch"
STATUS_DEAD = "dead"
STATUS_UNCHECKED = "unchecked"
STATUS_FAILED = "failed"


def expected_actuators(unit_definition: dict[str, Any]) -> dict[int, str]:
    """Channel index -> expected actuator name, read from one registered unit's channels only.

    The caller passes the single unit that owns the OPU area (not the whole registration), so
    the result is one small map however large the registration payload is.
    """
    names: dict[int, str] = {}
    for index, entry in channel_entries(unit_definition).items():
        for key in EXPECTED_NAME_KEYS:
            value = entry.get(key)
            if isinstance(value, str) and value.strip():
                names[index] = value.strip()
                break
    return names


def command_deltas(pre: dict[str, float], post: dict[str, float]) -> dict[str, float]:
    """Per-actuator ``post - pre`` over the actuators present in both reads."""
    return {name: post[name] - pre[name] for name in post if name in pre}


def max_command_deltas(pre: dict[str, float], samples: list[dict[str, float]]) -> dict[str, float]:
    """Per-actuator largest ``sample - pre`` over several reads (during and after the hold)."""
    best: dict[str, float] = {}
    for sample in samples:
        for name, value in command_deltas(pre, sample).items():
            if name not in best or value > best[name]:
                best[name] = value
    return best


def classify_channel(
    deltas: dict[str, float], expected: str | None, min_rise: float
) -> dict[str, Any]:
    """Status of one channel from its actuator command deltas.

    ``dead``: no actuator rose by at least ``min_rise``. ``ok``: the top riser is the expected
    actuator. ``mismatch``: another actuator rose most. ``unchecked``: it responded but the
    registration names no actuator for the channel.
    """
    ranked = sorted(deltas.items(), key=lambda kv: kv[1], reverse=True)
    top_name, top_rise = ranked[0] if ranked else (None, 0.0)
    row: dict[str, Any] = {
        "expected": expected,
        "top": top_name,
        "rise": round(top_rise, 6),
        "top_responders": [
            {"actuator": n, "rise": round(v, 6)} for n, v in ranked[:TOP_RESPONDERS_KEPT] if v > 0
        ],
    }
    if expected is not None:
        row["expected_rise"] = round(deltas.get(expected, 0.0), 6)
    if top_name is None or top_rise < min_rise:
        row["status"] = STATUS_DEAD
    elif expected is None:
        row["status"] = STATUS_UNCHECKED
    elif top_name == expected:
        row["status"] = STATUS_OK
    else:
        row["status"] = STATUS_MISMATCH
    return row


def build_matrix(actuators: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Full detail for ``detail_path``: every channel's delta over every actuator (aligned)."""
    return {
        "actuators": actuators,
        "channels": [
            {
                "channel": r["channel"],
                "x": r.get("x"),
                "status": r["status"],
                "expected": r.get("expected"),
                "top": r.get("top"),
                "rise": r.get("rise"),
                "error": r.get("error"),
                "delta": [round(r.get("deltas", {}).get(a, 0.0), 6) for a in actuators],
            }
            for r in rows
        ],
    }


def compact_reply(
    rows: list[dict[str, Any]], max_listed: int = DEFAULT_MAX_LISTED
) -> dict[str, Any]:
    """Counts plus capped lists of mismatched, dead and failed channels."""
    cap = max(0, int(max_listed))
    by_status: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_status.setdefault(r["status"], []).append(r)
    mismatches = by_status.get(STATUS_MISMATCH, [])
    dead = by_status.get(STATUS_DEAD, [])
    failed = by_status.get(STATUS_FAILED, [])
    out: dict[str, Any] = {
        "channels_probed": len(rows),
        "ok_count": len(by_status.get(STATUS_OK, [])),
        "mismatch_count": len(mismatches),
        "dead_count": len(dead),
        "unchecked_count": len(by_status.get(STATUS_UNCHECKED, [])),
        "failed_count": len(failed),
        "mismatches": [
            {
                "channel": r["channel"],
                "expected": r["expected"],
                "top": r["top"],
                "rise": r["rise"],
                "expected_rise": r.get("expected_rise"),
            }
            for r in mismatches[:cap]
        ],
        "dead_channels": [r["channel"] for r in dead[:cap]],
        "failed_channels": [
            {"channel": r["channel"], "error": str(r.get("error"))[:120]} for r in failed[:cap]
        ],
    }
    for key, items in (
        ("mismatches", mismatches),
        ("dead_channels", dead),
        ("failed_channels", failed),
    ):
        if len(items) > cap:
            out[f"{key}_truncated"] = len(items) - cap
    return out
