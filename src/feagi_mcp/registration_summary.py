"""A short view of one agent's registrations: one entry per sensor or motor unit.

The raw record repeats every device property for every channel. This view keeps what wiring a
brain needs: the unit and its number, how it is coded, and each channel's name and range.
"""

from __future__ import annotations

import json
from typing import Any

from feagi_mcp.registration_diff import REPLY_BUDGET_BYTES, normalize, reply_bytes
from feagi_mcp.registration_units import registered_step_size

_NAME_PROPERTIES = ("sensor_name", "actuator_name", "joint_name")
_MAX_NAME_CHARS = 80
_MAX_CODER_CHARS = 160
_MAX_LISTED = 20
_MAX_INLINE_ITEMS = 4


def _property(value: Any) -> Any:
    return value.get("value") if isinstance(value, dict) else value


def _channel_text(entry: dict[str, Any]) -> str:
    properties = entry.get("device_properties")
    properties = properties if isinstance(properties, dict) else {}
    named = (_property(properties.get(key)) for key in _NAME_PROPERTIES)
    name = str(next(filter(None, named), None) or entry.get("friendly_name") or "unnamed")
    text = name[-_MAX_NAME_CHARS:]
    span = entry.get("physical_range")
    if isinstance(span, dict):
        low, high = span.get("value_at_0"), span.get("value_at_1")
        if isinstance(low, (int, float)) and isinstance(high, (int, float)):
            unit = f" {span['unit']}" if span.get("unit") else ""
            text += f" ({low:.4g}..{high:.4g}{unit})"
    return text


def _brief(value: Any) -> Any:
    """Coder properties without per-channel lists or float noise."""
    if isinstance(value, dict):
        if set(value) == {"value"}:
            return _brief(value["value"])
        return {key: _brief(item) for key, item in value.items()}
    if isinstance(value, list):
        if len(value) > _MAX_INLINE_ITEMS:
            return f"[{len(value)} values]"
        return [_brief(item) for item in value]
    return float(f"{value:.4g}") if isinstance(value, float) else value


def _unit_entry(key: str, unit: dict[str, Any]) -> dict[str, Any]:
    fields = unit["fields"]
    out: dict[str, Any] = {"unit": key}
    if fields.get("friendly_name"):
        out["name"] = str(fields["friendly_name"])[-_MAX_NAME_CHARS:]
    flags = fields.get("io_configuration_flags")
    if isinstance(flags, dict) and flags:
        out["flags"] = ", ".join(f"{k}={v}" for k, v in flags.items())
    coder = fields.get("coder")
    if coder is not None:
        out["coder"] = json.dumps(_brief(coder), separators=(",", ":"))[:_MAX_CODER_CHARS]
    step = registered_step_size(coder if isinstance(coder, dict) else None)
    if step is not None:
        out["incremental_step_size_0_1"] = float(f"{step:.6g}")
    if "device_grouping" in fields:
        out["channels_note"] = "channel indices collide; pass full=true"
    else:
        channels = unit["channels"]
        out["channels"] = {i: _channel_text(channels[i]) for i in sorted(channels, key=int)}
    return out


def _fit(reply: dict[str, Any], budget: int) -> dict[str, Any]:
    """Cut the longest channel lists, then whole units, counting each cut."""
    units: list[dict[str, Any]] = reply["units"]
    while reply_bytes(reply) > budget:
        longest = max(units, key=lambda u: len(u.get("channels", ())), default=None)
        if longest is not None and longest.get("channels"):
            channels = longest["channels"]
            cut = max(1, len(channels) // 10)
            for _ in range(cut):
                channels.popitem()
            longest["channels_left_out"] = longest.get("channels_left_out", 0) + cut
        elif units:
            units.pop()
            reply["units_left_out"] = reply.get("units_left_out", 0) + 1
        else:
            break
    return reply


def summarize_registrations(
    record: dict[str, Any], budget: int = REPLY_BUDGET_BYTES
) -> dict[str, Any]:
    """The short view of a ``get_agent_device_registrations`` client record."""
    ambiguous: list[str] = []
    registrations = record.get("device_registrations")
    normalized = normalize(
        registrations if isinstance(registrations, dict) else {},
        ambiguous,
        str(record.get("agent_name")),
    )
    out: dict[str, Any] = {
        "agent_id": record.get("agent_id"),
        "agent_name": record.get("agent_name"),
        "capabilities": record.get("capabilities"),
        "view": "summary; unit is section/type/cortical_unit_index; full=true for the raw record",
        "units": [_unit_entry(key, unit) for key, unit in sorted(normalized["units"].items())],
    }
    if normalized["other"]:
        out["sections_only_in_full"] = sorted(normalized["other"])
    if ambiguous:
        out["ambiguous"] = ambiguous[:_MAX_LISTED]
    return _fit(out, budget)
