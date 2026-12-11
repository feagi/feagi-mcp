"""Save the registered sensors and motors, and compare a later moment with them.

A registration lists units in no fixed order, and an agent gets a new id when its controller
restarts. Both forms are therefore normalized before comparing: agents by name, units by section,
unit type and ``cortical_unit_index``, channels by channel index. Whatever cannot be told apart
that way is ordered by content and named under ``ambiguous`` instead of being guessed.

Only the session registrations (``/v1/agent/capabilities/all``) are covered.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from feagi_mcp.percentage_coding import INPUT_SECTION, OUTPUT_SECTION
from feagi_mcp.registration_units import channel_entries, unit_entries
from feagi_mcp.snapshots import validate_label

REPLY_BUDGET_BYTES = 20 * 1024
SCOPE = "session registrations"
_SECTIONS = {INPUT_SECTION: "sensor", OUTPUT_SECTION: "motor"}
_MAX_VALUE_CHARS = 80
_MAX_LABELS = 50
_MISSING = object()


def registration_dir() -> Path:
    """``$FEAGI_MCP_REGISTRATIONS_DIR``, else ``<feagi-mcp>/var/registrations``."""
    override = os.environ.get("FEAGI_MCP_REGISTRATIONS_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return (Path(__file__).resolve().parent.parent.parent / "var" / "registrations").resolve()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _keyed(items: list[tuple[str, Any]], ambiguous: list[str], kind: str) -> dict[str, Any]:
    """``items`` as a mapping; repeated keys are numbered in content order and reported."""
    grouped: dict[str, list[Any]] = {}
    for key, value in items:
        grouped.setdefault(key, []).append(value)
    out: dict[str, Any] = {}
    for key, values in grouped.items():
        if len(values) == 1:
            out[key] = values[0]
            continue
        ambiguous.append(f"{kind} {key}: {len(values)} entries, matched in content order")
        for number, value in enumerate(sorted(values, key=_canonical), start=1):
            out[f"{key}#{number}"] = value
    return out


def _unit(meta: dict[str, Any], rest: list[Any]) -> tuple[dict[str, Any], bool]:
    """One normalized unit and whether its channels could not all be told apart."""
    fields = {k: v for k, v in meta.items() if k not in ("device_grouping", "cortical_unit_index")}
    if rest:
        fields["coder"] = rest[0] if len(rest) == 1 else rest
    grouping = meta.get("device_grouping")
    channels = channel_entries(meta)
    unclear = isinstance(grouping, list) and len(channels) != len(grouping)
    if unclear or (grouping is not None and not isinstance(grouping, list)):
        fields["device_grouping"] = grouping
        channels = {}
    return {"fields": fields, "channels": {str(i): c for i, c in channels.items()}}, unclear


def normalize(registrations: dict[str, Any], ambiguous: list[str], agent: str) -> dict[str, Any]:
    """``{units, other}`` of one agent's registrations, independent of list order."""
    units: list[tuple[str, Any]] = []
    other: dict[str, Any] = {}
    unclear_units: list[str] = []
    for section, value in registrations.items():
        kind = _SECTIONS.get(section)
        if kind is None or not isinstance(value, dict):
            if section == "feedbacks" and isinstance(value, dict):
                listed = value.get("registered_feedbacks")
                if isinstance(listed, list):
                    value = {**value, "registered_feedbacks": sorted(listed, key=_canonical)}
                if not any(value.values()):
                    continue
            if value:
                other[section] = value
            continue
        for unit_type, entries in value.items():
            parsed = unit_entries(entries)
            if not isinstance(entries, list) or len(parsed) != len(entries):
                other[f"{section}.{unit_type}"] = entries
                continue
            for (meta, _), entry in zip(parsed, entries, strict=True):
                key = f"{kind}/{unit_type}/{meta.get('cortical_unit_index')}"
                unit, unclear = _unit(meta, entry[1:])
                units.append((key, unit))
                if unclear:
                    unclear_units.append(key)
    ambiguous.extend(
        f"unit {agent} {key}: channel indices collide, compared as a whole" for key in unclear_units
    )
    return {"units": _keyed(units, ambiguous, f"unit {agent}"), "other": other}


def collect_agents(
    capabilities: dict[str, Any],
    registrations_of: Any,
    agent_name: str | None = None,
) -> dict[str, Any]:
    """Normalized registrations of every agent that registers devices, keyed by agent name.

    ``registrations_of`` turns one ``capabilities/all`` agent record into its registration map.
    """
    ambiguous: list[str] = []
    found: list[tuple[str, Any]] = []
    for agent_id, data in capabilities.items():
        if not isinstance(data, dict):
            continue
        name = str(data.get("agent_name") or "unknown")
        if agent_name is not None and name != agent_name:
            continue
        normalized = normalize(registrations_of(data), ambiguous, name)
        if normalized["units"] or normalized["other"]:
            found.append((name, {"agent_id": str(agent_id), **normalized}))
    # The id changes on every restart, so it must not decide which duplicate is which.
    by_content = sorted(found, key=lambda kv: _canonical([kv[1]["units"], kv[1]["other"]]))
    return {"agents": _keyed(by_content, ambiguous, "agent"), "ambiguous": ambiguous}


def saved_labels() -> list[str]:
    directory = registration_dir()
    return sorted(p.stem for p in directory.glob("*.json")) if directory.is_dir() else []


def load(label: str) -> dict[str, Any]:
    """A saved snapshot. Raises ``ValueError`` (bad label or file) or ``FileNotFoundError``."""
    path = registration_dir() / f"{validate_label(label)}.json"
    document = json.loads(path.read_text("utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("agents"), dict):
        raise ValueError(f"{path} is not a saved registration snapshot")
    return {**document, "path": str(path)}


def save(
    label: str, current: dict[str, Any], *, agent_name: str | None, feagi: str
) -> dict[str, Any]:
    """Write ``current`` (from ``collect_agents``) under ``label``, replacing any before it."""
    label = validate_label(label)
    path = registration_dir() / f"{label}.json"
    replaced: str | None = None
    if path.is_file():
        try:
            replaced = str(load(label).get("saved_at"))
        except ValueError:
            replaced = "unreadable file"
    document = {
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feagi": feagi,
        "agent_name": agent_name,
        **current,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(_canonical(document), "utf-8")
    temporary.replace(path)
    out: dict[str, Any] = {
        "label": label,
        "path": str(path),
        "saved_at": document["saved_at"],
        "agents": [
            {
                "agent_name": name,
                "units": len(agent["units"]),
                "channels": sum(len(u["channels"]) for u in agent["units"].values()),
            }
            for name, agent in current["agents"].items()
        ],
    }
    if replaced is not None:
        out["replaced_snapshot_from"] = replaced
    return out


def _leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict) and value:
        pairs = [(f"{prefix}.{k}" if prefix else str(k), v) for k, v in value.items()]
    elif isinstance(value, list) and value:
        pairs = [(f"{prefix}[{i}]", v) for i, v in enumerate(value)]
    else:
        return {prefix: value}
    out: dict[str, Any] = {}
    for path, item in pairs:
        out.update(_leaves(item, path))
    return out


def _short(value: Any) -> Any:
    """Long values keep their tail, which is where paths and names differ."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = value if isinstance(value, str) else _canonical(value)
    if len(text) <= _MAX_VALUE_CHARS:
        return value
    return "..." + text[-_MAX_VALUE_CHARS:]


def _field_changes(before: Any, after: Any, where: dict[str, Any]) -> list[dict[str, Any]]:
    old, new = _leaves(before), _leaves(after)
    changes = []
    for path in sorted(old.keys() | new.keys()):
        a, b = old.get(path, _MISSING), new.get(path, _MISSING)
        if a is not _MISSING and b is not _MISSING and _canonical(a) == _canonical(b):
            continue
        change = {**where, "field": path}
        if a is not _MISSING:
            change["before"] = _short(a)
        if b is not _MISSING:
            change["after"] = _short(b)
        changes.append(change)
    return changes


def _describe(where: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    name = entry.get("friendly_name")
    return {**where, "name": _short(name)} if name else dict(where)


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Sensors and motors added, removed or changed between two ``collect_agents`` results."""
    lists: dict[str, list[Any]] = {
        key: []
        for key in (
            "agents_added",
            "agents_removed",
            "units_added",
            "units_removed",
            "channels_added",
            "channels_removed",
            "changed",
        )
    }
    old_agents, new_agents = before["agents"], after["agents"]
    lists["agents_added"] = sorted(new_agents.keys() - old_agents.keys())
    lists["agents_removed"] = sorted(old_agents.keys() - new_agents.keys())
    restarted = []
    for agent in sorted(old_agents.keys() & new_agents.keys()):
        old, new = old_agents[agent], new_agents[agent]
        if old.get("agent_id") != new.get("agent_id"):
            restarted.append(agent)
        for key in old["units"].keys() - new["units"].keys():
            lists["units_removed"].append(_unit_row(agent, key, old["units"][key]))
        for key in new["units"].keys() - old["units"].keys():
            lists["units_added"].append(_unit_row(agent, key, new["units"][key]))
        for key in sorted(old["units"].keys() & new["units"].keys()):
            a, b = old["units"][key], new["units"][key]
            where = {"agent": agent, "unit": key}
            lists["changed"] += _field_changes(a["fields"], b["fields"], where)
            for channel in sorted(a["channels"].keys() | b["channels"].keys(), key=int):
                row = {**where, "channel": int(channel)}
                if channel not in b["channels"]:
                    lists["channels_removed"].append(_describe(row, a["channels"][channel]))
                elif channel not in a["channels"]:
                    lists["channels_added"].append(_describe(row, b["channels"][channel]))
                else:
                    lists["changed"] += _field_changes(
                        a["channels"][channel], b["channels"][channel], row
                    )
        lists["changed"] += _field_changes(old["other"], new["other"], {"agent": agent})
    for name in ("units_added", "units_removed"):
        lists[name].sort(key=lambda row: (row["agent"], row["unit"]))
    ambiguous = sorted(set(before.get("ambiguous", [])) | set(after.get("ambiguous", [])))
    found = {key: value for key, value in lists.items() if value}
    out: dict[str, Any] = {"scope": SCOPE, "same": not found}
    out["counts"] = {key: len(value) for key, value in found.items()}
    if restarted:
        out["agent_id_changed"] = restarted
    if ambiguous:
        out["ambiguous"] = ambiguous
    out.update(found)
    return out


def _unit_row(agent: str, key: str, unit: dict[str, Any]) -> dict[str, Any]:
    row = _describe({"agent": agent, "unit": key}, unit["fields"])
    return {**row, "channels": len(unit["channels"])}


def reply_bytes(reply: dict[str, Any]) -> int:
    """Size as FastMCP sends a dict reply (indented JSON text)."""
    return len(json.dumps(reply, indent=2).encode())


def fit_reply(reply: dict[str, Any], budget: int = REPLY_BUDGET_BYTES) -> dict[str, Any]:
    """Shorten the longest lists until the reply fits; ``left_out`` counts what was cut."""
    out = {k: list(v) if isinstance(v, list) else v for k, v in reply.items()}
    left_out: dict[str, int] = {}
    while reply_bytes({**out, "left_out": left_out}) > budget:
        lengths = {k: len(v) for k, v in out.items() if isinstance(v, list) and v}
        if not lengths:
            break
        longest = max(lengths, key=lengths.__getitem__)
        cut = max(1, lengths[longest] // 10)
        del out[longest][-cut:]
        left_out[longest] = left_out.get(longest, 0) + cut
    if left_out:
        out["left_out"] = left_out
    return out


def run(
    capabilities: dict[str, Any],
    registrations_of: Any,
    *,
    agent_name: str | None,
    save_as: str | None,
    compare_to: str | None,
    feagi: str,
) -> dict[str, Any]:
    """The ``save_as`` / ``compare_to`` modes. Compares first, so both may use one label."""
    try:
        if save_as is not None:
            validate_label(save_as)
        saved = load(compare_to) if compare_to is not None else None
    except FileNotFoundError:
        return {
            "error": "snapshot_not_found",
            "message": f"No saved registration snapshot {compare_to!r}.",
            "saved_labels": saved_labels()[:_MAX_LABELS],
        }
    except (OSError, ValueError) as exc:
        return {"error": "bad_snapshot", "message": str(exc)}

    if saved is not None:
        scoped = saved.get("agent_name")
        if scoped and agent_name and agent_name != scoped:
            return {
                "error": "agent_not_in_snapshot",
                "message": f"Snapshot {compare_to!r} was saved for agent {scoped!r} only.",
            }
        agent_name = agent_name or scoped

    current = collect_agents(capabilities, registrations_of, agent_name)
    everyone = current if agent_name is None else collect_agents(capabilities, registrations_of)
    if not everyone["agents"]:
        return {
            "error": "no_registered_devices",
            "message": "No agent registers any device now, so nothing was saved or compared.",
        }

    out: dict[str, Any] = {}
    if saved is not None:
        before = saved
        if agent_name is not None:
            kept = {
                key: agent
                for key, agent in saved["agents"].items()
                if key == agent_name or key.startswith(f"{agent_name}#")
            }
            before = {**saved, "agents": kept}
        if not before["agents"] and not current["agents"]:
            return {"error": "agent_not_found", "message": f"No agent named {agent_name!r}."}
        out = compare(before, current)
        out = {
            "compared_to": {
                "label": compare_to,
                "saved_at": saved.get("saved_at"),
                "feagi": saved.get("feagi"),
                "path": saved["path"],
            },
            "feagi": feagi,
            **out,
        }
    if save_as is not None:
        if not current["agents"]:
            return {
                "error": "agent_not_found",
                "message": f"No agent named {agent_name!r} registers devices; nothing was saved.",
                "agents": sorted(everyone["agents"]),
            }
        try:
            out["saved"] = save(save_as, current, agent_name=agent_name, feagi=feagi)
        except OSError as exc:
            return {**out, "error": "save_failed", "message": str(exc)}
    return fit_reply(out)
