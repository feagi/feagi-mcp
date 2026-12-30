"""Learning observability: weight series, plasticity freeze and weight reset for one mapping.

* **freeze** calls ``PUT /v1/cortical_mapping/plasticity_frozen`` (body ``src_cortical_area``,
  ``dst_cortical_area``, ``frozen``) and reads the state back with the GET route. FEAGI keeps
  the switch on the running brain (kept in brain snapshots, cleared on genome reload, never
  in the genome): the rule, its ``plasticity_flag``, the synapses and the weights stay as
  they are. (``POST
  /v1/neuroplasticity/{enable,disable}/{area_id}`` only log and are not used.)
* **reset** deletes the mapping and recreates it with the same rules. FEAGI keeps the
  weight of a synapse whose neuron pair already existed (verified live), so the tool
  compares weight statistics before and after and reports whether they went back
  to one uniform value.

Both report the statistics before and after so the caller never has to assume.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

MAX_WATCH_S = 25.0
MIN_INTERVAL_S = 0.5
EXTREME_COUNT = 5
FULL_SAMPLE_LIMIT = 200


def _scan_parts(
    diagnostics: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[Any]]:
    """``(synapse_scan, weight_stats, sample)`` from a diagnostics payload, each defaulted."""
    scan_raw = diagnostics.get("synapse_scan") if isinstance(diagnostics, dict) else None
    scan: dict[str, Any] = scan_raw if isinstance(scan_raw, dict) else {}
    stats_raw = scan.get("weight_stats")
    stats: dict[str, Any] = stats_raw if isinstance(stats_raw, dict) else {}
    sample_raw = scan.get("sample")
    sample: list[Any] = sample_raw if isinstance(sample_raw, list) else []
    return scan, stats, sample


def weight_sample(diagnostics: dict[str, Any], cap: float | None) -> dict[str, Any]:
    """One series point from a ``diagnose_mapping_plasticity`` payload."""
    scan, stats, sample = _scan_parts(diagnostics)
    weighted = [
        s for s in sample if isinstance(s, dict) and isinstance(s.get("weight"), (int, float))
    ]
    ordered = sorted(weighted, key=lambda s: float(s["weight"]))

    def ids(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "src": s.get("source_neuron_id"),
                "dst": s.get("target_neuron_id"),
                "w": round(float(s["weight"]), 4),
            }
            for s in items
        ]

    full_at_cap = stats.get("at_cap_count")
    at_cap = (
        full_at_cap
        if isinstance(full_at_cap, int) and cap is not None
        else sum(1 for s in weighted if cap is not None and float(s["weight"]) >= cap)
        if cap is not None
        else None
    )
    return {
        "count": scan.get("matched_synapse_count_src_to_dst"),
        "min": stats.get("min"),
        "max": stats.get("max"),
        "avg": round(stats["avg"], 4) if isinstance(stats.get("avg"), (int, float)) else None,
        "count_at_zero": stats.get("zero_weight_count"),
        "count_at_cap": at_cap,
        "count_at_max_weight": at_cap,
        "largest": ids(ordered[-EXTREME_COUNT:][::-1]),
        "smallest": ids(ordered[:EXTREME_COUNT]),
        "extremes_from_sample_of": len(weighted),
    }


def weight_cap_from_rules(
    rules: Any, morphology_id: str | None = None
) -> tuple[float | None, str | None]:
    """``(cap, source)`` from the mapping's plastic rules: the burst engine's binding ceiling.

    The cap is a plastic rule's ``max_weight`` (the rule for ``morphology_id`` when given and
    present, else the largest). No plastic rule with a numeric ``max_weight`` returns
    ``(None, None)``; the destination area's ``neuron_post_synaptic_potential_max`` is never
    used because the burst engine does not read it.
    """
    caps: list[tuple[Any, float]] = []
    for r in rules if isinstance(rules, list) else []:
        if not isinstance(r, dict):
            continue
        plastic = bool(r.get("plasticity_flag")) or str(r.get("plasticity_mode", "")).lower() in {
            "stdp",
            "rstdp",
            "r-stdp",
        }
        v = r.get("max_weight")
        if plastic and isinstance(v, (int, float)) and not isinstance(v, bool):
            caps.append((r.get("morphology_id"), float(v)))
    if not caps:
        return None, None
    if morphology_id is not None:
        for mid, v in caps:
            if mid == morphology_id:
                return v, "rule.max_weight"
    return max(v for _, v in caps), "rule.max_weight"


def _summary(point: dict[str, Any]) -> dict[str, Any]:
    """One-shot weight summary from a series point."""
    return {
        key: point.get(key)
        for key in ("count", "min", "max", "avg", "count_at_zero", "count_at_max_weight")
    }


async def watch_weights(
    diagnose: Callable[[], Awaitable[dict[str, Any]]],
    duration_s: float,
    interval_s: float,
    *,
    cap: float | None,
    cap_source: str | None = None,
    max_samples: int | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Sample ``diagnose`` every ``interval_s`` for ``duration_s`` and return the series."""
    duration = max(0.0, min(float(duration_s), MAX_WATCH_S))
    if max_samples is not None:
        max_samples = max(1, int(max_samples))
        duration = MAX_WATCH_S
    interval = max(MIN_INTERVAL_S, float(interval_s))
    start = clock()
    series: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    while True:
        t0 = clock()
        payload = await diagnose()
        if isinstance(payload, dict) and not _read_error(payload):
            point = weight_sample(payload, cap)
            point["t"] = round(t0 - start, 3)
            series.append(point)
        else:
            failed = isinstance(payload, dict) and not payload.get("error")
            error = _read_error(payload) if failed else payload
            errors.append({"t": round(t0 - start, 3), "error": error})
        if max_samples is not None and len(series) + len(errors) >= max_samples:
            break
        if clock() - start + interval > duration:
            break
        await sleep(max(0.0, interval - (clock() - t0)))
    avgs = [p["avg"] for p in series if isinstance(p.get("avg"), (int, float))]
    return {
        "window_s": duration,
        "interval_s": interval,
        "capped": float(duration_s) > MAX_WATCH_S,
        "weight_cap": cap,
        "weight_cap_source": cap_source,
        "summary": _summary(series[-1]) if series else None,
        "samples": series,
        "errors": errors,
        "avg_delta": round(avgs[-1] - avgs[0], 4) if len(avgs) >= 2 else None,
        "max_delta": (
            round(series[-1]["max"] - series[0]["max"], 4)
            if len(series) >= 2
            and isinstance(series[0].get("max"), (int, float))
            and isinstance(series[-1].get("max"), (int, float))
            else None
        ),
    }


def _read_error(diag: Any) -> Any:
    """Why the weights of a diagnostics payload could not be read, or ``None``."""
    if not isinstance(diag, dict):
        return diag
    return diag.get("error") or diag.get("synapse_fetch_error")


def _stats(diag: dict[str, Any]) -> dict[str, Any]:
    error = _read_error(diag)
    if error:
        return {"error": "weights_unread", "details": error}
    scan, stats, sample = _scan_parts(diag)
    weights = sorted(
        {
            round(float(s["weight"]), 6)
            for s in sample
            if isinstance(s, dict) and isinstance(s.get("weight"), (int, float))
        }
    )
    return {
        "count": scan.get("matched_synapse_count_src_to_dst"),
        "min": stats.get("min"),
        "max": stats.get("max"),
        "avg": stats.get("avg"),
        "unique_weights_in_sample": weights[:10],
        "unique_weight_count_in_sample": len(weights),
    }


async def freeze_mapping(client: Any, src: str, dst: str, frozen: bool) -> dict[str, Any]:
    """Freeze (or resume) learning on src->dst through FEAGI's route; report weights before/after.

    ``frozen`` in the result is the state read back with the GET route, ``requested`` the
    value asked for. The mapping's rules are not rewritten.
    """
    before_diag = await client.get_mapping_plasticity_diagnostics(
        src, dst, sample_limit=FULL_SAMPLE_LIMIT
    )
    if isinstance(before_diag, dict) and before_diag.get("mapping_exists") is False:
        return {
            "error": "mapping_not_found",
            "src_area": src,
            "dst_area": dst,
            "details": before_diag,
        }
    put = await client.set_mapping_plasticity_frozen(src, dst, frozen)
    if not isinstance(put, dict) or put.get("error"):
        return {"error": "freeze_failed", "src_area": src, "dst_area": dst, "details": put}
    read = await client.get_mapping_plasticity_frozen(src, dst)
    if not isinstance(read, dict) or read.get("error"):
        return {"error": "readback_failed", "src_area": src, "dst_area": dst, "details": read}
    after_diag = await client.get_mapping_plasticity_diagnostics(
        src, dst, sample_limit=FULL_SAMPLE_LIMIT
    )
    before, after = _stats(before_diag), _stats(after_diag)
    return {
        "src_area": src,
        "dst_area": dst,
        "requested": frozen,
        "frozen": read.get("frozen"),
        "weights_before": before,
        "weights_after": after,
        "weights_preserved": None
        if "error" in before or "error" in after
        else before.get("count") == after.get("count") and before.get("avg") == after.get("avg"),
        "method": "PUT /v1/cortical_mapping/plasticity_frozen, read back with GET; "
        "rules are not rewritten.",
    }


async def freeze_memory_area(client: Any, area: str, frozen: bool) -> dict[str, Any]:
    """Freeze (or resume) learning on one memory area; read the state back from the bulk GET.

    ``frozen`` in the result is read back from ``GET /v1/connectome/learning_frozen``
    (``memory_areas``), ``requested`` the value asked for. A non-memory area is refused by
    FEAGI (HTTP 400) and reported as ``not_a_memory_area``.
    """
    put = await client.set_memory_area_learning_frozen(area, frozen)
    if not isinstance(put, dict) or put.get("error"):
        details = put if isinstance(put, dict) else {"error": str(put)}
        if details.get("error") == "HTTP 400":
            return {
                "error": "not_a_memory_area",
                "area": area,
                "message": "Learning freeze applies to memory areas only; use "
                "freeze_mapping_plasticity() for a mapping.",
                "details": details,
            }
        return {"error": "freeze_failed", "area": area, "details": details}
    read = await client.get_learning_frozen()
    if not isinstance(read, dict) or read.get("error"):
        return {"error": "readback_failed", "area": area, "details": read}
    areas = read.get("memory_areas") or []
    return {
        "area": area,
        "requested": frozen,
        "frozen": area in areas,
        "frozen_memory_areas": areas,
        "method": "PUT /v1/cortical_area/learning_frozen, read back with "
        "GET /v1/connectome/learning_frozen.",
    }


async def reset_mapping(client: Any, src: str, dst: str) -> dict[str, Any]:
    """Delete and recreate the src->dst mapping; report whether weights became uniform."""
    before_map, before_diag = await asyncio.gather(
        client.get_cortical_mapping(src, dst),
        client.get_mapping_plasticity_diagnostics(src, dst, sample_limit=FULL_SAMPLE_LIMIT),
    )
    rules = before_map.get("rules") if isinstance(before_map, dict) else None
    if not isinstance(rules, list) or not rules:
        return {
            "error": "mapping_not_found",
            "src_area": src,
            "dst_area": dst,
            "details": before_map,
        }
    rules = [dict(r) for r in rules if isinstance(r, dict)]
    deleted = await client.delete_cortical_mapping(src, dst)
    if not isinstance(deleted, dict) or deleted.get("error"):
        return {"error": "delete_failed", "src_area": src, "dst_area": dst, "details": deleted}
    recreated = await client.update_cortical_mapping(src, dst, rules)
    if not isinstance(recreated, dict) or recreated.get("error"):
        return {
            "error": "recreate_failed",
            "src_area": src,
            "dst_area": dst,
            "details": recreated,
            "rules_to_reapply": rules,
        }
    after_diag = await client.get_mapping_plasticity_diagnostics(
        src, dst, sample_limit=FULL_SAMPLE_LIMIT
    )
    before, after = _stats(before_diag), _stats(after_diag)
    reset: bool | None = None
    changed: bool | None = None
    if "error" not in before and "error" not in after:
        before_uniform = before["unique_weight_count_in_sample"] <= 1
        after_uniform = after["unique_weight_count_in_sample"] == 1
        changed = before.get("avg") != after.get("avg") or before.get("max") != after.get("max")
        reset = after_uniform and (changed or before_uniform)
    return {
        "src_area": src,
        "dst_area": dst,
        "rules_reapplied": len(rules),
        "weights_before": before,
        "weights_after": after,
        "weights_reset": reset,
        "weights_changed": changed,
        "method": "DELETE /v1/cortical_mapping/mapping, then PUT mapping_properties with the "
        "same rules. FEAGI keeps the weight of an existing neuron pair (verified), so "
        "weights_reset may be false.",
    }


async def reset_mapping_native_first(client: Any, src: str, dst: str) -> dict[str, Any]:
    """Reset one mapping's weights natively; recreate the mapping on older FEAGI."""
    native = await client.reset_mapping_weights_native(src, dst)
    if isinstance(native, dict) and native.get("route_missing"):
        result = await reset_mapping(client, src, dst)
        result["method"] = "recreate_fallback"
        return result
    if not isinstance(native, dict) or native.get("error"):
        return {
            "error": "native_reset_failed",
            "src_area": src,
            "dst_area": dst,
            "details": native,
        }
    return {
        "src_area": src,
        "dst_area": dst,
        "method": "native",
        "synapses_reset": native.get("synapses_reset"),
        "weight": native.get("weight"),
    }
