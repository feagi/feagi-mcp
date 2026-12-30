"""Region-scoped circuit view: members, boundary, and edges (pure; no I/O).

Built from three public FEAGI payloads that the client fetches once:
``GET /v1/region/regions_members``, ``GET /v1/cortical_area/cortical_map_detailed``
and ``GET /v1/cortical_area/cortical_id_name_mapping``.

Boundary rule (same as ``feagi_evolutionary::circuit::resolve_boundary``):
a member is an input when it is sensory (IPU) or receives a mapping from a
non-member, and an output when it is motor (OPU) or sends a mapping to a
non-member. Edges are ``[src, dst]`` pairs with mapping rules dropped, so the
response stays small; use ``get_connectivity_summary`` for rule details.
"""

from __future__ import annotations

from typing import Any

from feagi_mcp.cortical_id_decode import io_area_fields
from feagi_mcp.port_encoding import port_encoding_of, port_encoding_table

# @cursor:ffi-safe - stable role vocabulary shared with feagi-evolutionary AreaRole.
_ROLE_BY_IO_KIND = {"sensory": "sensory", "motor_output": "motor", "non_io": "internal"}


def area_role(area: Any) -> str:
    """Role from an area record: ``sensory``, ``motor``, ``internal`` or ``undecodable``."""
    fields = io_area_fields(area)
    if not fields["ok"]:
        return "undecodable"
    return _ROLE_BY_IO_KIND[fields["io_kind"]]


def _string_list(entry: dict[str, Any], key: str) -> list[str]:
    """Strings under ``key``; non-list or missing values are treated as empty."""
    value = entry.get(key)
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def collect_member_areas(
    regions: dict[str, Any], region_id: str, include_child_regions: bool
) -> tuple[list[str], list[str]]:
    """Member area ids of ``region_id`` and the region ids visited.

    Raises:
        KeyError: ``region_id`` or a listed child region is not in ``regions``.
    """
    members: set[str] = set()
    visited: list[str] = []
    pending = [region_id]
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        entry = regions.get(current)
        if not isinstance(entry, dict):
            raise KeyError(current)
        visited.append(current)
        members.update(_string_list(entry, "areas"))
        if include_child_regions:
            pending.extend(_string_list(entry, "regions"))
    return sorted(members), sorted(visited)


def mapping_edges(cortical_map: dict[str, Any]) -> list[tuple[str, str]]:
    """Distinct ``(src, dst)`` pairs that carry at least one mapping rule, sorted."""
    edges: set[tuple[str, str]] = set()
    for src_id, dst_map in cortical_map.items():
        if not isinstance(dst_map, dict):
            continue
        for dst_id, rules in dst_map.items():
            if isinstance(rules, list) and rules:
                edges.add((src_id, dst_id))
    return sorted(edges)


def summarize_region_circuit(
    regions: dict[str, Any],
    cortical_map: dict[str, Any],
    names: dict[str, Any],
    region_id: str,
    include_child_regions: bool = True,
    areas: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compact circuit view of one region; ``{"error": ...}`` for an unknown region."""
    rid = region_id.strip()
    try:
        member_ids, visited = collect_member_areas(regions, rid, include_child_regions)
    except KeyError as missing:
        return {
            "error": "unknown_region",
            "region_id": missing.args[0],
            "hint": "list region ids with get_brain_regions",
        }
    member_set = set(member_ids)
    areas = areas or {}
    roles = {cid: area_role(areas.get(cid)) for cid in member_ids}

    internal: list[list[str]] = []
    incoming: list[list[str]] = []
    outgoing: list[list[str]] = []
    for src, dst in mapping_edges(cortical_map):
        src_in, dst_in = src in member_set, dst in member_set
        if src_in and dst_in:
            internal.append([src, dst])
        elif dst_in:
            incoming.append([src, dst])
        elif src_in:
            outgoing.append([src, dst])

    fed_from_outside = {dst for _, dst in incoming}
    feeds_outside = {src for src, _ in outgoing}
    inputs = [c for c in member_ids if roles[c] == "sensory" or c in fed_from_outside]
    outputs = [c for c in member_ids if roles[c] == "motor" or c in feeds_outside]

    touched = {c for edge in internal + incoming + outgoing for c in edge}
    entry = regions[rid]
    return {
        "region_id": rid,
        "title": entry.get("title", ""),
        "include_child_regions": include_child_regions,
        "regions_included": visited,
        "member_count": len(member_ids),
        "members": [
            {"cortical_id": c, "name": names.get(c, ""), "role": roles[c]} for c in member_ids
        ],
        "boundary": {"input_area_ids": inputs, "output_area_ids": outputs},
        "designated": {
            "inputs": _string_list(entry, "designated_inputs"),
            "outputs": _string_list(entry, "designated_outputs"),
        },
        "port_encoding": port_encoding_table(entry),
        "edges": {"internal": internal, "incoming": incoming, "outgoing": outgoing},
        "isolated_area_ids": [c for c in member_ids if c not in touched],
    }


def direct_region_of(regions: dict[str, Any], area_id: str) -> str | None:
    """Id of the region whose own ``areas`` list holds ``area_id`` (child regions not searched).

    feagi-core's region IO rule uses this direct containment (``find_region_containing_area``),
    not the nested subtree.
    """
    for rid, entry in regions.items():
        if isinstance(entry, dict) and area_id in _string_list(entry, "areas"):
            return rid
    return None


def region_is_within(regions: dict[str, Any], inner: str | None, outer: str) -> bool:
    """True when ``inner`` is ``outer`` or a descendant of it (parent links, any depth).

    Mirrors feagi-core ``region_is_within``. ``None`` (an area in no region) is never within.
    """
    seen: set[str] = set()
    cur = inner
    while cur is not None and cur not in seen:
        if cur == outer:
            return True
        seen.add(cur)
        entry = regions.get(cur)
        parent = entry.get("parent_region_id") if isinstance(entry, dict) else None
        cur = parent if isinstance(parent, str) and parent else None
    return False


def area_outside_region(regions: dict[str, Any], area_id: str, region: str) -> bool:
    """True when ``area_id`` is in no region or in one that is not ``region`` or a descendant."""
    return not region_is_within(regions, direct_region_of(regions, area_id), region)


def region_chain(regions: dict[str, Any], start: str | None) -> list[str]:
    """``start`` and its ancestors, innermost first (parent links; cycles cut)."""
    out: list[str] = []
    cur = start
    while cur is not None and cur not in out:
        out.append(cur)
        entry = regions.get(cur)
        parent = entry.get("parent_region_id") if isinstance(entry, dict) else None
        cur = parent if isinstance(parent, str) and parent else None
    return out


def is_region_port(
    regions: dict[str, Any],
    region: str,
    area_id: str,
    side: str,
    via_child: str | None = None,
) -> bool:
    """True when ``area_id`` is a port of ``region`` on ``side`` ("inputs" or "outputs").

    Board model R1/R3: a port is an area directly on the region listed in its designated list,
    or an exported port: listed in the region's own list while the direct child region
    ``via_child`` (the one on the crossing path) lists it on the same side.
    """
    entry = regions.get(region)
    if not isinstance(entry, dict) or area_id not in _string_list(entry, f"designated_{side}"):
        return False
    if area_id in _string_list(entry, "areas"):
        return True
    return (
        via_child is not None
        and via_child in _string_list(entry, "regions")
        and is_region_port(regions, via_child, area_id, side, None)
    )


def crossing_violations(regions: dict[str, Any], src: str, dst: str) -> list[dict[str, Any]]:
    """R2 violations of one mapping ``src -> dst``: each crossed edge whose endpoint is no port.

    The source must be an output port of every region it leaves (direct, or exported by each
    parent), the destination an input port of every region it enters, up to the lowest common
    ancestor. Areas in no region are outside every region.
    """
    chain_s = region_chain(regions, direct_region_of(regions, src))
    chain_d = region_chain(regions, direct_region_of(regions, dst))
    lca = next((r for r in chain_s if r in chain_d), None)
    out: list[dict[str, Any]] = []
    leaving = chain_s[: chain_s.index(lca)] if lca in chain_s else chain_s
    entering = chain_d[: chain_d.index(lca)] if lca in chain_d else chain_d
    for idx, rid in enumerate(leaving):
        child = leaving[idx - 1] if idx else None
        if not is_region_port(regions, rid, src, "outputs", child):
            out.append(
                {"src": src, "dst": dst, "region_id": rid, "needs": "output_port", "area_id": src}
            )
    for idx, rid in enumerate(entering):
        child = entering[idx - 1] if idx else None
        if not is_region_port(regions, rid, dst, "inputs", child):
            out.append(
                {"src": src, "dst": dst, "region_id": rid, "needs": "input_port", "area_id": dst}
            )
    return out


def region_io_blockers(
    regions: dict[str, Any],
    cortical_map: dict[str, Any],
    names: dict[str, Any],
    area_id: str,
    region_id: str | None = None,
) -> dict[str, Any]:
    """Which mappings cross the region edge of ``area_id``, and which crossings break R2.

    Board model rule R2: a mapping leaves a region only from an output port of it and enters
    one only at an input port, at every edge between the endpoints and their lowest common
    ancestor; ports are areas directly on the region, or exported from a direct child.
    ``blocks_input`` lists the area's outgoing crossing mappings (``outgoing_to_outside``) and
    ``blocks_output`` its incoming ones (``incoming_from_outside``); ``can_be_input`` /
    ``can_be_output`` are True when there are none. ``violations`` lists every crossing of the
    area's mappings that currently breaks R2 (either endpoint not a port), with the region and
    the port side needed. Descendant regions are not inside: their internal areas are reached
    only through their ports. When ``region_id`` is given it must be the area's own region.
    """
    region = direct_region_of(regions, area_id)
    if region is None:
        return {"error": "area_not_in_a_region", "area_id": area_id}
    if region_id is not None and region_id.strip() != region:
        return {
            "error": "area_not_in_region",
            "area_id": area_id,
            "region_id": region_id.strip(),
            "area_region_id": region,
        }

    def row(other: str) -> dict[str, Any]:
        other_region = direct_region_of(regions, other)
        return {
            "area_id": other,
            "name": names.get(other, ""),
            "region_id": other_region,
            "region_title": (regions.get(other_region) or {}).get("title", "")
            if other_region
            else None,
        }

    outgoing: list[dict[str, Any]] = []
    incoming: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    for src, dst in mapping_edges(cortical_map):
        if area_id not in (src, dst):
            continue
        found = crossing_violations(regions, src, dst)
        crosses = direct_region_of(regions, src) != direct_region_of(regions, dst)
        if src == area_id and crosses:
            outgoing.append(row(dst))
        if dst == area_id and crosses:
            incoming.append(row(src))
        violations.extend(found)
    entry = regions[region]
    return {
        "area_id": area_id,
        "name": names.get(area_id, ""),
        "region_id": region,
        "region_title": entry.get("title", ""),
        "designated_input": area_id in _string_list(entry, "designated_inputs"),
        "designated_output": area_id in _string_list(entry, "designated_outputs"),
        "port_encoding": port_encoding_of(entry, area_id),
        "can_be_input": not outgoing,
        "can_be_output": not incoming,
        "blocks_input": {"outgoing_to_outside": outgoing},
        "blocks_output": {"incoming_from_outside": incoming},
        "violations": violations,
        "rule": "R2: a mapping crosses a region edge only from an output port to an input "
        "port (ports are areas on the region or exported from a direct child); internal areas "
        "of a child region are never reachable from outside",
    }
