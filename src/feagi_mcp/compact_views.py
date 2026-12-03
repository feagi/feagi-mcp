"""Compact circuit views: names, dimensions, mapping rules and synapse counts only (pure).

Built from ``cortical_map_detailed`` (``{src_id: {dst_id: [rule, ...]}}``), the area geometry
(``{cortical_id: {cortical_name, cortical_dimensions, ...}}``) and optional per-edge synapse
counts from :mod:`feagi_mcp.synapse_counts`. Ids are replaced by area names.
"""

from __future__ import annotations

from typing import Any

from feagi_mcp.region_circuit import collect_member_areas, mapping_edges

# Edges per ``get_region_circuit(compact=True)`` page. Derived from the 20 KB reply budget and
# measured bytes per row on a 30-area region (names ~25 chars): a summary row (src, dst, scope,
# synapses) is ~114 B, a row with its rules ~309 B (two to three rules per edge). Each page gets
# ~12 KB of the budget for edges (12000 / 114 -> 100; 12000 / 309 -> 40), leaving the rest for
# the member list on the first page (~2.5 KB for 30 areas) and for longer names. Measured once;
# re-derive on new data.
REGION_EDGE_PAGE = 100
REGION_EDGE_PAGE_WITH_RULES = 40


def compact_rule(rule: Any) -> dict[str, Any]:
    """One mapping rule as ``{rule, psc, delay, plastic}`` (plus ``scalar`` when not 1,1,1)."""
    if not isinstance(rule, dict):
        return {"rule": str(rule)}
    out: dict[str, Any] = {
        "rule": rule.get("morphology_id"),
        "psc": rule.get("postSynapticCurrent_multiplier"),
        "delay": rule.get("synaptic_delay_bursts"),
        "plastic": bool(rule.get("plasticity_flag")),
    }
    scalar = rule.get("morphology_scalar")
    if isinstance(scalar, list) and scalar != [1, 1, 1]:
        out["scalar"] = scalar
    return out


def area_name(geometry: dict[str, Any], cortical_id: str) -> str:
    """Display name of an area, or its id when the geometry does not list it."""
    entry = geometry.get(cortical_id)
    name = entry.get("cortical_name") if isinstance(entry, dict) else None
    return name if isinstance(name, str) else cortical_id


def area_row(geometry: dict[str, Any], cortical_id: str) -> dict[str, Any]:
    """``{name, dimensions}`` for one area."""
    entry = geometry.get(cortical_id)
    dims = entry.get("cortical_dimensions") if isinstance(entry, dict) else None
    return {"name": area_name(geometry, cortical_id), "dimensions": dims}


def _edge_row(
    src: str,
    dst: str,
    cortical_map: dict[str, Any],
    geometry: dict[str, Any],
    counts: dict[tuple[str, str], int | None] | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "src": area_name(geometry, src),
        "dst": area_name(geometry, dst),
        "rules": [compact_rule(r) for r in cortical_map[src][dst]],
    }
    if counts is not None:
        row["synapses"] = counts.get((src, dst))
    return row


def compact_edge_pairs(cortical_map: dict[str, Any]) -> list[tuple[str, str]]:
    """Edges that carry at least one rule, as sorted ``(src_id, dst_id)`` pairs."""
    return mapping_edges(cortical_map)


def filter_map_to_area(cortical_map: dict[str, Any], area_id: str) -> dict[str, Any]:
    """Keep only the mappings where ``area_id`` is the source or the destination."""
    out: dict[str, Any] = {}
    for src_id, dst_map in cortical_map.items():
        if not isinstance(dst_map, dict):
            continue
        kept = {d: r for d, r in dst_map.items() if src_id == area_id or d == area_id}
        if kept:
            out[src_id] = kept
    return out


def compact_map(
    cortical_map: dict[str, Any],
    geometry: dict[str, Any],
    counts: dict[tuple[str, str], int | None] | None = None,
) -> dict[str, Any]:
    """Whole-brain compact view: areas (name, dimensions) and edges (name, rules, synapses)."""
    pairs = compact_edge_pairs(cortical_map)
    touched = sorted({c for pair in pairs for c in pair}, key=lambda c: area_name(geometry, c))
    return {
        "area_count": len(touched),
        "edge_count": len(pairs),
        "areas": [area_row(geometry, c) for c in touched],
        "edges": [_edge_row(s, d, cortical_map, geometry, counts) for s, d in pairs],
    }


def region_member_ids(
    regions: dict[str, Any], region_id: str, include_child_regions: bool
) -> list[str]:
    """Member area ids of a region; raises ``KeyError`` for an unknown region id."""
    members, _ = collect_member_areas(regions, region_id.strip(), include_child_regions)
    return members


def _edge_scope(src: str, dst: str, member_set: set[str]) -> str:
    """``internal`` (both ends in the region), ``incoming`` (from outside) or ``outgoing``."""
    if src in member_set and dst in member_set:
        return "internal"
    return "incoming" if dst in member_set else "outgoing"


def region_edge_page_size(with_rules: bool, limit: int | None) -> int:
    """Edges per page: ``limit`` when given, else the default for the row shape."""
    if limit is not None:
        return limit
    return REGION_EDGE_PAGE_WITH_RULES if with_rules else REGION_EDGE_PAGE


def scoped_region_pairs(
    cortical_map: dict[str, Any], member_set: set[str], area_id: str | None = None
) -> list[tuple[str, str]]:
    """Region edges, narrowed to the ones that touch ``area_id`` when it is given."""
    pairs = region_edge_pairs(cortical_map, member_set)
    if area_id is None:
        return pairs
    return [(s, d) for s, d in pairs if s == area_id or d == area_id]


def region_page_pairs(
    regions: dict[str, Any],
    cortical_map: dict[str, Any],
    region_id: str,
    include_child_regions: bool = True,
    *,
    include_rules: bool = False,
    area_id: str | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> list[tuple[str, str]]:
    """The edge pairs :func:`compact_region` returns for this page (``KeyError`` if unknown).

    Lets a caller read synapse counts for the page's edges only.
    """
    members = region_member_ids(regions, region_id, include_child_regions)
    pairs = scoped_region_pairs(cortical_map, set(members), area_id)
    size = region_edge_page_size(include_rules or area_id is not None, limit)
    return pairs[offset : offset + size]


def compact_region(
    regions: dict[str, Any],
    cortical_map: dict[str, Any],
    geometry: dict[str, Any],
    region_id: str,
    include_child_regions: bool = True,
    counts: dict[tuple[str, str], int | None] | None = None,
    *,
    include_rules: bool = False,
    area_id: str | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    """Compact region view; ``{"error": "unknown_region", ...}`` for an unknown id.

    Edges are summary rows ``{src, dst, scope, synapses}``. Each row also carries its ``rules``
    when ``include_rules`` is set or the view is scoped to one area (``area_id``: only the
    edges that touch it). Edges are paged (``limit`` / ``offset``; the default page size
    depends on the row shape) and the members are listed on the first page only.
    """
    rid = region_id.strip()
    try:
        members = region_member_ids(regions, rid, include_child_regions)
    except KeyError as missing:
        return {
            "error": "unknown_region",
            "region_id": missing.args[0],
            "hint": "list region ids with get_brain_regions",
        }
    member_set = set(members)
    with_rules = include_rules or area_id is not None
    pairs = scoped_region_pairs(cortical_map, member_set, area_id)
    size = region_edge_page_size(with_rules, limit)
    window = pairs[offset : offset + size]
    edges: list[dict[str, Any]] = []
    for src, dst in window:
        row: dict[str, Any] = {
            "src": area_name(geometry, src),
            "dst": area_name(geometry, dst),
            "scope": _edge_scope(src, dst, member_set),
        }
        if counts is not None:
            row["synapses"] = counts.get((src, dst))
        if with_rules:
            row["rules"] = [compact_rule(r) for r in cortical_map[src][dst]]
        edges.append(row)
    end = offset + len(window)
    entry = regions[rid]
    view: dict[str, Any] = {
        "title": entry.get("title", ""),
        "member_count": len(members),
        "edge_count": len(pairs),
        "returned": len(edges),
        "offset": offset,
        "limit": size,
        "next_offset": end if end < len(pairs) else None,
        "rules_included": with_rules,
        "edges": edges,
    }
    if area_id is not None:
        view["area"] = area_name(geometry, area_id)
    if offset == 0:
        view["members"] = [area_row(geometry, c) for c in members]
    return view


def region_edge_pairs(cortical_map: dict[str, Any], member_set: set[str]) -> list[tuple[str, str]]:
    """Edges with at least one end inside the region."""
    return [
        (s, d) for s, d in compact_edge_pairs(cortical_map) if s in member_set or d in member_set
    ]
