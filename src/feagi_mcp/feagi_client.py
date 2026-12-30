"""HTTP client for FEAGI REST API."""

import asyncio
import json
import logging
import math
import os
import re
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import httpx

from feagi_mcp.area_metadata import (
    area_record_matches_name_search,
    area_title_matches_search,
    enrich_area_list,
    get_semantic_info,
)
from feagi_mcp.audio_io_disparity import measure_frame_disparity, take_audio_frame
from feagi_mcp.bv_operations import BV_OPERATION_BY_ID, resolve_path
from feagi_mcp.circuit_naming import (
    extract_region_title,
    parent_circuit_naming_error,
    validate_circuit_title,
)
from feagi_mcp.circuit_spec import (
    MEMORY_KEYS as _MEMORY_KEYS,
)
from feagi_mcp.circuit_spec import (
    apply_property_schema,
    auto_region_2d,
    calls_for,
    coding_areas_of,
    execute_plan,
    execute_region_set,
    expand_region_set,
    expand_spec,
    is_memory_area,
    present_dry_run_report,
    region_set_calls,
    stamp_region_coordinates,
)
from feagi_mcp.classifiers import (
    build_classifier_inspect,
    filter_classifier_records,
    project_classifier_row,
    select_classifier_record,
)
from feagi_mcp.compact_views import (
    compact_edge_pairs,
    compact_map,
    compact_region,
    filter_map_to_area,
    region_page_pairs,
)
from feagi_mcp.connectivity_rules import (
    PATTERN_LANGUAGE,
    build_connectivity_proposal,
    dest_kind_from_area,
    motor_z_warnings_for_patterns,
    validate_morphology_parameters,
)
from feagi_mcp.cortical_id_decode import (
    configuration_number,
    io_area_fields,
    percentage_kind,
)
from feagi_mcp.fire_history_pages import read_pages
from feagi_mcp.genome_artifact import (
    BINARY_GENOME_MEDIA_TYPE,
    GENOME_ARTIFACT_MEDIA_TYPE,
    decode_genome_artifact,
    is_genome_artifact_file_name,
)
from feagi_mcp.genome_tools import (
    entering_mappings,
    entering_morphology_ids,
    prune_unreferenced_morphologies,
    write_genome_file,
)
from feagi_mcp.introspection_discovery import (
    IntrospectionEndpoint,
    discover_all_endpoints,
    discover_endpoint,
    match_descriptor_to_registered_agents,
)
from feagi_mcp.io_area_catalog import (
    build_io_areas_compact_payload,
    extract_cortical_dimensions,
    extract_dev_count,
    extract_per_device_dimensions,
)
from feagi_mcp.io_naming_provenance import (
    build_area_naming_explanation,
    summarize_motor_groups_from_registrations,
)
from feagi_mcp.io_passthrough import edge_voxel, evaluate_magnitude_passthrough
from feagi_mcp.io_value_conversion import (
    convert_channel_value,
    plan_channel_command,
    validate_command_input,
    validate_conversion_input,
)
from feagi_mcp.memory_diagnostics import annotate_shared_edges
from feagi_mcp.morphology_scaling import ScaleRowsError, plan_scaled_rows
from feagi_mcp.motor_channel_check import (
    build_matrix,
    classify_channel,
    compact_reply,
    expected_actuators,
    max_command_deltas,
)
from feagi_mcp.motor_channel_explain import LINT_VOXEL_BUDGET, explain_channel, lint_areas
from feagi_mcp.mujoco_scene_control import MujocoSceneControl, loopback_base_url
from feagi_mcp.percentage_coding import UnitCoding
from feagi_mcp.placement_policy import (
    check_min_separation_to_existing,
    check_origin_exclusion,
)
from feagi_mcp.port_encoding import author_entry, author_entry_error, port_encoding_of
from feagi_mcp.region_circuit import region_io_blockers, summarize_region_circuit
from feagi_mcp.registration_units import (
    ChannelRegistration,
    RegistrationError,
    UnitMatch,
    channel_count,
    channel_depth,
    resolve_owner,
)
from feagi_mcp.runtime_diagnostics import (
    KIND_RING,
    LOG_READ_MAX_BYTES,
    RING_TAIL_LIMIT,
    STATUS_RING_DISABLED,
    STATUS_RING_FAILED,
    STATUS_USED,
    classify_feagi_core_log_lines,
    combine_runtime_diagnosis,
    lines_from_log_tail_records,
    local_log_candidate_paths,
    log_missing_reason,
    select_local_log_diagnosis,
)
from feagi_mcp.sensor_feed_health import gather_feed_stalled
from feagi_mcp.spike_record import (
    FOREGROUND_BUDGET_S,
    READ_WINDOW,
    WINDOW_SLACK,
    LedgerClient,
    LedgerCollector,
    expand_region_refs,
    record_spikes_window,
    validate_record_args,
)
from feagi_mcp.stance_mapping import compile_stance_offset_rows
from feagi_mcp.stimulus_hold import (
    STOP_NOTE,
    check_applied_potential,
    validate_hold_args,
    validate_label,
    validate_potential,
)
from feagi_mcp.stimulus_loop import Entry, HttpFeagi, Stimulus, StimulusLoop, StimulusRefused
from feagi_mcp.synapse_counts import edge_synapse_counts
from feagi_mcp.task_registry import (
    ACTIVE_STATES,
    MAX_FINISHED_RECORDS,
    prune_finished,
    public_view,
)
from feagi_mcp.value_coding import (
    ONE_HOT_BELOW_ROW,
    ONE_HOT_SAME_ROW,
    PROJECTOR_MORPHOLOGY,
    THRESHOLD_LEVEL_FRACTION,
    bins_geometry,
    class_count_error,
    decode_fire_queue_classes,
    destination_threshold_finding,
    escalate_for_exact_values,
    identity_projector_rule,
    passthrough_threshold,
    slice_pattern_row,
    validate_src_range,
    value_destination_updates,
    value_source_updates,
)

logger = logging.getLogger(__name__)

#: Most memories on one page of ``cortical_area/memory``.
MEMORY_PAGE_MAX = 32

# 8 bytes in URL-safe base64, as FEAGI writes a cortical id.
_CORTICAL_ID_RE = re.compile(r"[A-Za-z0-9_-]{11}=")

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_ISO_TS_RE = re.compile(r"(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)")
_LOCAL_TS_RE = re.compile(r"(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3,6})")


# @cursor:ffi-safe
# Core morphology use-case map used by MCP recommendation/apply tools.
# Keep this deterministic and data-driven so behavior is easy to test and can be
# ported to lower-level runtimes later.
def analyze_genome_completeness(genome: dict[str, Any]) -> dict[str, Any]:
    """Inspect a genome JSON locally for memory, plastic mappings, and regions.

    Works on flat v3 exports (``memory-b``, ``dstmap-d``, ``brain_regions``) and
    hierarchical genomes (``is_mem_type``, ``cortical_mapping_dst``).
    """
    blueprint = genome.get("blueprint", {})
    memory_area_ids: list[str] = []
    plastic_mappings: list[tuple[str, str]] = []

    if isinstance(blueprint, dict):
        for key, value in blueprint.items():
            if isinstance(key, str) and key.endswith("-cx-memory-b") and value is True:
                area_id = key.split("-cx-")[0].replace("_____10c-", "")
                memory_area_ids.append(area_id)
            if isinstance(key, str) and key.endswith("-cx-dstmap-d") and isinstance(value, dict):
                src_id = key.split("-cx-")[0].replace("_____10c-", "")
                for dst_id, rules in value.items():
                    if not isinstance(rules, list):
                        continue
                    if any(
                        isinstance(rule, dict) and rule.get("plasticity_flag") is True
                        for rule in rules
                    ):
                        plastic_mappings.append((src_id, str(dst_id)))
            if isinstance(value, dict):
                if value.get("is_mem_type") is True or value.get("cortical_type") == "MEMORY":
                    memory_area_ids.append(str(key))
                dstmap = value.get("cortical_mapping_dst")
                if isinstance(dstmap, dict):
                    for dst_id, rules in dstmap.items():
                        if not isinstance(rules, list):
                            continue
                        if any(
                            isinstance(rule, dict) and rule.get("plasticity_flag") is True
                            for rule in rules
                        ):
                            plastic_mappings.append((str(key), str(dst_id)))

    memory_area_ids = sorted(set(memory_area_ids))
    plastic_mappings = sorted(set(plastic_mappings))
    brain_regions = genome.get("brain_regions") or {}
    region_ids = sorted(brain_regions.keys()) if isinstance(brain_regions, dict) else []
    morphologies = genome.get("neuron_morphologies") or genome.get("morphologies") or {}
    physiology = genome.get("physiology") or {}
    missing: list[str] = []
    if not memory_area_ids:
        missing.append("memory_areas")
    if not plastic_mappings:
        missing.append("plastic_mappings")
    if not region_ids:
        missing.append("brain_regions")
    if not morphologies:
        missing.append("neuron_morphologies")
    if not physiology:
        missing.append("physiology")
    return {
        "complete": not missing,
        "missing": missing,
        "memory_area_ids": memory_area_ids,
        "memory_area_count": len(memory_area_ids),
        "plastic_mappings": [{"src": src, "dst": dst} for src, dst in plastic_mappings],
        "plastic_mapping_count": len(plastic_mappings),
        "brain_region_ids": region_ids,
        "brain_region_count": len(region_ids),
        "morphology_count": len(morphologies) if isinstance(morphologies, dict) else 0,
        "has_physiology": bool(physiology),
    }


_CORE_MORPHOLOGY_USE_CASES: dict[str, dict[str, Any]] = {
    "0-0-0_to_all": {
        "intent_tags": ["broadcast", "fanout", "single-source", "starter-neuron"],
        "description": "Broadcast one source voxel to all destination voxels.",
        "requires_same_dimensions": False,
    },
    "all_to_0-0-0": {
        "intent_tags": ["reduce", "collector", "funnel", "aggregation"],
        "description": "Aggregate all source voxels into destination origin voxel.",
        "requires_same_dimensions": False,
    },
    "all_to_all": {
        "intent_tags": ["dense", "fully-connected", "global-coupling", "association"],
        "description": "Fully connect all source voxels to all destination voxels.",
        "requires_same_dimensions": False,
    },
    "associative_memory": {
        "intent_tags": ["memory", "association", "hebbian", "pattern-linking"],
        "description": "Associative memory linkage pattern.",
        "requires_same_dimensions": False,
    },
    "bitmask_decoder_x": {
        "intent_tags": ["decode", "bitmask", "x-axis", "demultiplex"],
        "description": "Decode packed bitmask values along X axis.",
        "requires_same_dimensions": False,
    },
    "bitmask_decoder_y": {
        "intent_tags": ["decode", "bitmask", "y-axis", "demultiplex"],
        "description": "Decode packed bitmask values along Y axis.",
        "requires_same_dimensions": False,
    },
    "bitmask_decoder_z": {
        "intent_tags": ["decode", "bitmask", "z-axis", "demultiplex"],
        "description": "Decode packed bitmask values along Z axis.",
        "requires_same_dimensions": False,
    },
    "bitmask_encoder_x": {
        "intent_tags": ["encode", "bitmask", "x-axis", "multiplex"],
        "description": "Encode distributed values into a packed X-axis bitmask.",
        "requires_same_dimensions": False,
    },
    "bitmask_encoder_y": {
        "intent_tags": ["encode", "bitmask", "y-axis", "multiplex"],
        "description": "Encode distributed values into a packed Y-axis bitmask.",
        "requires_same_dimensions": False,
    },
    "bitmask_encoder_z": {
        "intent_tags": ["encode", "bitmask", "z-axis", "multiplex"],
        "description": "Encode distributed values into a packed Z-axis bitmask.",
        "requires_same_dimensions": False,
    },
    "block_to_block": {
        "intent_tags": ["one-to-one", "identity", "direct-map", "preserve-topology"],
        "description": "Direct source-to-destination coordinate-preserving mapping.",
        "requires_same_dimensions": True,
    },
    "centered_projector": {
        "intent_tags": ["projection", "center", "focus", "attention"],
        "description": "Project source activity centered into destination space.",
        "requires_same_dimensions": False,
    },
    "episodic_memory": {
        "intent_tags": ["memory", "episodic", "sequence", "timeline"],
        "description": "Episodic memory mapping suitable for temporal traces.",
        "requires_same_dimensions": False,
    },
    "first_to_last": {
        "intent_tags": ["edge", "wrap", "sequence", "cyclic"],
        "description": "Route the first source unit toward the destination end.",
        "requires_same_dimensions": False,
    },
    "last_to_first": {
        "intent_tags": ["edge", "wrap", "sequence", "cyclic"],
        "description": "Route the last source unit toward the destination start.",
        "requires_same_dimensions": False,
    },
    "lateral_+x": {
        "intent_tags": ["shift", "translate", "x+", "right"],
        "description": "Lateral shift toward +X direction.",
        "requires_same_dimensions": True,
    },
    "lateral_+y": {
        "intent_tags": ["shift", "translate", "y+", "up"],
        "description": "Lateral shift toward +Y direction.",
        "requires_same_dimensions": True,
    },
    "lateral_+z": {
        "intent_tags": ["shift", "translate", "z+", "forward"],
        "description": "Lateral shift toward +Z direction.",
        "requires_same_dimensions": True,
    },
    "lateral_-x": {
        "intent_tags": ["shift", "translate", "x-", "left"],
        "description": "Lateral shift toward -X direction.",
        "requires_same_dimensions": True,
    },
    "lateral_-y": {
        "intent_tags": ["shift", "translate", "y-", "down"],
        "description": "Lateral shift toward -Y direction.",
        "requires_same_dimensions": True,
    },
    "lateral_-z": {
        "intent_tags": ["shift", "translate", "z-", "backward"],
        "description": "Lateral shift toward -Z direction.",
        "requires_same_dimensions": True,
    },
    "lateral_pairs_x": {
        "intent_tags": ["pairwise", "lateral", "x-axis", "neighbor"],
        "description": "Pairwise lateral neighbor mapping across X axis.",
        "requires_same_dimensions": True,
    },
    "memory_replay": {
        "intent_tags": ["memory", "replay", "recall", "reconstruction"],
        "description": "Memory replay path for recalling learned traces.",
        "requires_same_dimensions": False,
    },
    "projector": {
        "intent_tags": ["projection", "resample", "remap", "downstream"],
        "description": "General projection from source space into destination space.",
        "requires_same_dimensions": False,
    },
    "randomizer": {
        "intent_tags": ["random", "decorrelate", "stochastic", "exploration"],
        "description": "Randomized connectivity for decorrelation/exploration.",
        "requires_same_dimensions": False,
    },
    "rotator_z": {
        "intent_tags": ["rotate", "rotation", "z-axis", "orientation"],
        "description": "Rotate topology around Z axis.",
        "requires_same_dimensions": True,
    },
    "sweeper": {
        "intent_tags": ["scan", "sweep", "traverse", "sequence"],
        "description": "Sequential sweep-style propagation through destination.",
        "requires_same_dimensions": False,
    },
    "tile": {
        "intent_tags": ["tile", "repeat", "replicate", "upsample"],
        "description": "Replicate source pattern into tiled destination regions.",
        "requires_same_dimensions": False,
    },
    "transpose_xy": {
        "intent_tags": ["transpose", "swap", "xy", "axis-remap"],
        "description": "Transpose X/Y axes between source and destination.",
        "requires_same_dimensions": True,
    },
    "transpose_xz": {
        "intent_tags": ["transpose", "swap", "xz", "axis-remap"],
        "description": "Transpose X/Z axes between source and destination.",
        "requires_same_dimensions": True,
    },
    "transpose_yz": {
        "intent_tags": ["transpose", "swap", "yz", "axis-remap"],
        "description": "Transpose Y/Z axes between source and destination.",
        "requires_same_dimensions": True,
    },
}


def _normalize_intent_tokens(intent: str) -> set[str]:
    """Normalize natural-language intent into deterministic lowercase tokens."""
    return {tok for tok in re.split(r"[^a-z0-9+\-]+", intent.lower()) if tok}


def _intent_matches(metadata: dict[str, Any], tokens: set[str]) -> int:
    """Score intent fit using explicit tag overlap only (no fallback guessing)."""
    tags = metadata.get("intent_tags")
    if not isinstance(tags, list):
        return 0
    score = 0
    for tag in tags:
        if not isinstance(tag, str):
            continue
        tag_parts = _normalize_intent_tokens(tag)
        if tag_parts and tag_parts.intersection(tokens):
            score += 2
    return score


def _looks_like_cortical_id(ref: str) -> bool:
    """True for a wire cortical id: URL-safe base64 of exactly 8 bytes (11 characters and ``=``)."""
    return isinstance(ref, str) and _CORTICAL_ID_RE.fullmatch(ref) is not None


def _refused(update: Any) -> dict[str, Any]:
    """FEAGI's refusal of a mapping write, lifted to the top of a composite tool's reply."""
    if not isinstance(update, dict) or "error" not in update:
        return {}
    return {k: update[k] for k in ("error", "message") if k in update}


def _as_json_dict(data: Any) -> dict[str, Any]:
    """Narrow ``response.json()`` / API payloads to ``dict`` for strict typing."""
    if isinstance(data, dict):
        return cast(dict[str, Any], data)
    return {}


def _port_encoding_error(sent: dict[str, Any], region_id: str, area_id: str) -> dict[str, Any]:
    """Name FEAGI's refusal of a ``port_encoding`` delta; other errors pass through."""
    status = str(sent.get("error", ""))
    message = sent.get("message", "")
    if status == "HTTP 409":
        return {
            "error": "area_not_designated",
            "region_id": region_id,
            "area_id": area_id,
            "message": message,
            "hint": "port_encoding applies to a designated input or output of the region: "
            "check get_region_io_blockers, then designate the area first",
        }
    if status == "HTTP 400":
        return {"error": "rejected_by_feagi", "region_id": region_id, "message": message}
    if status == "HTTP 404":
        return {"error": "unknown_region", "region_id": region_id, "message": message}
    return sent


def _normalize_mapping_rule(rule: Any) -> Any:
    """Rename the legacy ``psc_multiplier`` key to ``postSynapticCurrent_multiplier``."""
    if not isinstance(rule, dict) or "psc_multiplier" not in rule:
        return rule
    out = {k: v for k, v in rule.items() if k != "psc_multiplier"}
    out.setdefault("postSynapticCurrent_multiplier", rule["psc_multiplier"])
    return out


_NEURON_PARAMETER_KEYS = frozenset(
    {
        "neuron_fire_threshold",
        "neuron_post_synaptic_potential",
        "neuron_refractory_period",
        "neuron_excitability",
        "neuron_leak_coefficient",
        "neuron_mp_charge_accumulation",
        "neuron_psp_uniform_distribution",
    }
)


def _is_neuron_parameter_key(key: str) -> bool:
    """True for neuron parameters the create endpoints ignore (applied via update after)."""
    return key in _NEURON_PARAMETER_KEYS or key.startswith("neuron_") or key in _MEMORY_KEYS


def _summarize_cortical_activity(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop spike lists that explode MCP token use.

    Keeps counts, rates, and ``lifetime_stats``. Removes ``spike_history`` and
    ``firing_statistics.active_neurons`` (the per-id dump).
    """
    summarized = dict(payload)
    summarized.pop("spike_history", None)
    stats = summarized.get("firing_statistics")
    if isinstance(stats, dict):
        slim_stats = dict(stats)
        slim_stats.pop("active_neurons", None)
        summarized["firing_statistics"] = slim_stats
    return summarized


# Dynamic memory neurons are allocated from this id upward (dense neurons stay below).
MEMORY_NEURON_ID_BASE = 50_000_000

# A synapse summary lists at most this many distinct weight (and PSP) values. Learned weights can
# be all-distinct (one per synapse), so the full list grows with the area; the count stays exact.
SYNAPSE_SUMMARY_MAX_UNIQUE_VALUES = 32

# Edges per ``list_area_synapses(view="edges")`` page when no ``limit`` is given. Derived from
# the 20 KB reply budget and the measured size of a raw edge row: a memory area with 198
# synapses came back as 54.4 KB, about 275 B per edge. Edges get 80% of the budget (the rest
# is the listing's own fields and a margin for longer numbers): floor(0.8 * 20000 / 275) = 58.
# Measured once; re-derive if the edge row shape grows.
SYNAPSE_EDGES_DEFAULT_PAGE = 58


def _path_id(value: str) -> str:
    """Percent-encode an id embedded in a URL path.

    Base64 cortical ids contain ``/`` and ``=``; sent raw in a path they split
    the route and FEAGI answers 404. Query parameters are encoded by httpx.
    """
    return quote(str(value), safe="")


def mapping_rules_from_area_record(area: dict[str, Any], dst_area: str) -> list[Any]:
    """Read stored ``cortical_mapping_dst[dst]`` rules from an area properties record.

    This is the connectome source of truth. The mapping_properties GET formatter
    400s when a non-plastic rule omits ``plasticity_constant``.
    """
    dst = dst_area.strip()
    bags: list[Any] = [area.get("cortical_mapping_dst"), None]
    props = area.get("properties")
    if isinstance(props, dict):
        bags[1] = props.get("cortical_mapping_dst")
    for mapping_dst in bags:
        if not isinstance(mapping_dst, dict):
            continue
        rules = mapping_dst.get(dst)
        if isinstance(rules, list):
            return rules
    return []


def _modulator_ids_on_area(area: dict[str, Any]) -> list[str]:
    """Read an area's neuromodulator subscription list."""
    bags: list[Any] = [area.get("modulators")]
    props = area.get("properties")
    if isinstance(props, dict):
        bags.append(props.get("modulators"))
    for bag in bags:
        if isinstance(bag, list):
            return [item for item in bag if isinstance(item, str)]
    return []


def _evenly_sampled(sorted_values: list[float], cap: int) -> list[float]:
    """Return ``sorted_values`` unchanged, or ``cap`` evenly spaced values with min and max kept."""
    if len(sorted_values) <= cap:
        return sorted_values
    if cap < 2:
        return sorted_values[:cap]
    last = len(sorted_values) - 1
    return [sorted_values[round(i * last / (cap - 1))] for i in range(cap)]


def filter_synapse_edges(
    edges: list[Any],
    *,
    source_neuron_id: int | None = None,
    target_neuron_ids: set[int] | None = None,
) -> list[Any]:
    """Keep edges from one source neuron and/or onto a set of target neurons.

    ``None`` means no filter on that field. An edge that is not a dict, or lacks the field a
    filter reads, does not match an active filter.
    """
    if source_neuron_id is None and target_neuron_ids is None:
        return edges
    kept: list[Any] = []
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        if source_neuron_id is not None:
            src = edge.get("source_neuron_id", edge.get("src_id"))
            if isinstance(src, bool) or src != source_neuron_id:
                continue
        if target_neuron_ids is not None:
            dst = edge.get("target_neuron_id", edge.get("dst_id"))
            if isinstance(dst, bool) or dst not in target_neuron_ids:
                continue
        kept.append(edge)
    return kept


def summarize_synapse_edges(edges: list[Any]) -> dict[str, Any]:
    """Compact topology for a synapse-edge list (no per-edge dump).

    Reports unique sources/targets, unique weights and PSPs, and fan-in/fan-out
    so a projector (32 sources x 10 dest) is visible without 320 JSON objects.
    """
    source_ids: list[int] = []
    target_ids: list[int] = []
    weights: list[float] = []
    psps: list[float] = []
    synapse_types: set[Any] = set()
    fanout: dict[int, int] = {}
    fanin: dict[int, int] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = edge.get("source_neuron_id", edge.get("src_id"))
        dst = edge.get("target_neuron_id", edge.get("dst_id"))
        if isinstance(src, int):
            source_ids.append(src)
            fanout[src] = fanout.get(src, 0) + 1
        if isinstance(dst, int):
            target_ids.append(dst)
            fanin[dst] = fanin.get(dst, 0) + 1
        weight = edge.get("weight")
        if isinstance(weight, (int, float)):
            weights.append(float(weight))
        psp = edge.get("postsynaptic_potential")
        if isinstance(psp, (int, float)):
            psps.append(float(psp))
        if "synapse_type" in edge:
            synapse_types.add(edge["synapse_type"])

    def _minmax_mean(values: list[int]) -> dict[str, float] | None:
        if not values:
            return None
        total = float(sum(values))
        return {
            "min": float(min(values)),
            "max": float(max(values)),
            "mean": total / float(len(values)),
        }

    unique_weights = sorted(set(weights))
    unique_psps = sorted(set(psps))
    return {
        "synapse_count": len(edges),
        "unique_source_count": len(set(source_ids)),
        "unique_target_count": len(set(target_ids)),
        "unique_weight_count": len(unique_weights),
        "unique_weights": _evenly_sampled(unique_weights, SYNAPSE_SUMMARY_MAX_UNIQUE_VALUES),
        "unique_weights_truncated": len(unique_weights) > SYNAPSE_SUMMARY_MAX_UNIQUE_VALUES,
        "unique_postsynaptic_potential_count": len(unique_psps),
        "unique_postsynaptic_potentials": _evenly_sampled(
            unique_psps, SYNAPSE_SUMMARY_MAX_UNIQUE_VALUES
        ),
        "unique_postsynaptic_potentials_truncated": len(unique_psps)
        > SYNAPSE_SUMMARY_MAX_UNIQUE_VALUES,
        "all_weights_equal": len(unique_weights) <= 1,
        "all_psp_equal": len(unique_psps) <= 1,
        "synapse_types": sorted(synapse_types, key=lambda v: str(v)),
        "fanout": _minmax_mean(list(fanout.values())),
        "fanin": _minmax_mean(list(fanin.values())),
    }


def summarize_encoded_potentials(areas: Any) -> dict[str, Any]:
    """Stats over post-encode voxel P values in a sensor snapshot.

    FEAGI does not store pre-encode analog window samples. Identical P across
    many channels usually means population encoding (P hardcoded to 1.0).
    """
    potentials: list[float] = []
    per_area: list[dict[str, Any]] = []
    if isinstance(areas, list):
        for area in areas:
            if not isinstance(area, dict):
                continue
            samples = area.get("samples")
            area_p: list[float] = []
            if isinstance(samples, list):
                for sample in samples:
                    if not isinstance(sample, dict):
                        continue
                    value = sample.get("potential")
                    if isinstance(value, (int, float)):
                        area_p.append(float(value))
            unique = sorted(set(area_p))
            potentials.extend(area_p)
            per_area.append(
                {
                    "cortical_id": area.get("cortical_id"),
                    "sample_count": len(area_p),
                    "unique_potentials": unique,
                    "all_equal": len(unique) <= 1,
                }
            )
    unique_all = sorted(set(potentials))
    return {
        "sample_count": len(potentials),
        "unique_potentials": unique_all,
        "min": min(unique_all) if unique_all else None,
        "max": max(unique_all) if unique_all else None,
        "all_equal": len(unique_all) <= 1,
        "analog_values_available": False,
        "note": (
            "Potentials are post-encode voxel P values FEAGI consumed. "
            "Pre-encode analog window samples are not stored in FEAGI."
        ),
        "areas": per_area,
    }


def _axis_potential_stats(
    samples: list[Any],
    axis: str,
    threshold: float | None,
) -> list[dict[str, Any]]:
    """Per-axis histogram of snapshot sample potentials."""
    buckets: dict[int, list[float]] = {}
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        coord = sample.get(axis)
        value = sample.get("potential")
        if not isinstance(coord, int) or isinstance(coord, bool):
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        buckets.setdefault(coord, []).append(float(value))
    rows: list[dict[str, Any]] = []
    for coord in sorted(buckets):
        values = buckets[coord]
        row: dict[str, Any] = {
            axis: coord,
            "n": len(values),
            "min": min(values),
            "max": max(values),
            "mean": sum(values) / float(len(values)),
        }
        if threshold is not None:
            row["count_gte_threshold"] = sum(1 for value in values if value >= threshold)
            row["threshold"] = float(threshold)
        rows.append(row)
    return rows


def summarize_sensor_snapshot_areas(
    areas: Any,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Per-area snapshot rows with Z-layer stats and no voxel samples."""
    summaries: list[dict[str, Any]] = []
    if not isinstance(areas, list):
        return summaries
    for area in areas:
        if not isinstance(area, dict):
            continue
        samples = area.get("samples")
        sample_list = samples if isinstance(samples, list) else []
        summaries.append(
            {
                "cortical_id": area.get("cortical_id"),
                "cortical_idx": area.get("cortical_idx"),
                "neuron_count": area.get("neuron_count"),
                "sample_count": len(sample_list),
                "by_z": _axis_potential_stats(sample_list, "z", threshold),
            }
        )
    return summaries


def summarize_voxel_synapse_endpoints(
    synapses: Any,
    *,
    source_side: bool,
) -> dict[str, Any]:
    """Count unique partners and Z-layer fan-in/out for one synapse list."""
    z_key = "source_z" if source_side else "target_z"
    area_key = "source_cortical_id" if source_side else "target_cortical_id"
    x_key = "source_x" if source_side else "target_x"
    y_key = "source_y" if source_side else "target_y"
    z_counts: dict[int, int] = {}
    area_ids: set[str] = set()
    xy_pairs: set[tuple[Any, Any]] = set()
    weights: list[float] = []
    edge_count = 0
    if isinstance(synapses, list):
        for edge in synapses:
            if not isinstance(edge, dict):
                continue
            edge_count += 1
            z_value = edge.get(z_key)
            if isinstance(z_value, int) and not isinstance(z_value, bool):
                z_counts[z_value] = z_counts.get(z_value, 0) + 1
            area_id = edge.get(area_key)
            if isinstance(area_id, str) and area_id:
                area_ids.add(area_id)
            x_value = edge.get(x_key)
            y_value = edge.get(y_key)
            if x_value is not None and y_value is not None:
                xy_pairs.add((x_value, y_value))
            weight = edge.get("weight")
            if isinstance(weight, (int, float)) and not isinstance(weight, bool):
                weights.append(float(weight))
    unique_weights = sorted(set(weights))
    return {
        "synapse_count": edge_count,
        "unique_cortical_ids": sorted(area_ids),
        "unique_xy_count": len(xy_pairs),
        "z_counts": [{"z": z, "count": z_counts[z]} for z in sorted(z_counts)],
        "unique_weights": unique_weights,
        "all_weights_equal": len(unique_weights) <= 1,
    }


def project_voxel_neurons_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep voxel neuron state and replace synapse lists with histograms."""
    projected = dict(payload)
    neurons = payload.get("neurons")
    if not isinstance(neurons, list):
        projected["view"] = "summary"
        return projected
    summarized: list[dict[str, Any]] = []
    for neuron in neurons:
        if not isinstance(neuron, dict):
            continue
        row = {
            key: neuron[key]
            for key in (
                "neuron_id",
                "x",
                "y",
                "z",
                "membrane_potential",
                "threshold",
                "consecutive_fire_count",
                "incoming_synapse_count",
                "outgoing_synapse_count",
            )
            if key in neuron
        }
        row["incoming"] = summarize_voxel_synapse_endpoints(
            neuron.get("incoming_synapses"),
            source_side=True,
        )
        row["outgoing"] = summarize_voxel_synapse_endpoints(
            neuron.get("outgoing_synapses"),
            source_side=False,
        )
        summarized.append(row)
    projected["neurons"] = summarized
    projected["view"] = "summary"
    return projected


def summarize_neuron_state_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Uniqueness stats for compact neuron-state rows."""
    membranes: list[float] = []
    fires: list[int] = []
    for row in rows:
        mp = row.get("membrane_potential")
        if isinstance(mp, (int, float)):
            membranes.append(float(mp))
        count = row.get("consecutive_fire_count")
        if isinstance(count, int):
            fires.append(count)
    unique_mp = sorted(set(membranes))
    unique_fire = sorted(set(fires))
    return {
        "unique_membrane_potentials": unique_mp,
        "unique_consecutive_fire_counts": unique_fire,
        "all_membrane_potentials_equal": len(unique_mp) <= 1,
        "all_fire_counts_equal": len(unique_fire) <= 1,
    }


def _shape_synapse_view(
    edges: list[Any],
    view: str,
    limit: int | None,
    offset: int,
    *,
    raw_list_when_unpaged: bool = False,
) -> Any:
    """Apply summary or optional paging to a synapse-edge list.

    A paged reply carries ``synapse_count`` (total), ``returned``, ``offset``, ``limit`` (None
    when the whole remainder is returned), ``truncated`` and ``next_offset`` (None on the last
    page).
    """
    if view == "summary":
        return summarize_synapse_edges(edges)
    if raw_list_when_unpaged and limit is None and offset == 0:
        return edges
    start = offset
    window = edges[start:] if limit is None else edges[start : start + limit]
    end = start + len(window)
    return {
        "synapse_count": len(edges),
        "returned": len(window),
        "offset": start,
        "limit": limit,
        "truncated": end < len(edges),
        "next_offset": end if end < len(edges) else None,
        "synapses": window,
    }


def _morphology_parameter_count(parameters: Any) -> int:
    """Count patterns or vectors in a morphology parameters object."""
    if not isinstance(parameters, dict):
        return 0
    patterns = parameters.get("patterns")
    if isinstance(patterns, list):
        return len(patterns)
    vectors = parameters.get("vectors")
    if isinstance(vectors, list):
        return len(vectors)
    return 0


def _morphology_rule_rejection(
    morphology_type: str,
    morphology_parameters: dict[str, Any],
) -> dict[str, Any] | None:
    """Return the create/update rejection payload when a rule is not compact."""
    judgment = validate_morphology_parameters(morphology_type, morphology_parameters)
    if not judgment.get("reject"):
        return None
    return {
        "error": "invalid_connectivity_rule",
        "success": False,
        "message": "; ".join(str(e) for e in judgment.get("errors", [])),
        "judgment": judgment,
        "pattern_language": PATTERN_LANGUAGE,
    }


def _as_json_list_str(data: Any) -> list[str]:
    """Narrow JSON list payloads to ``list[str]`` (OPU/IPU id lists, etc.)."""
    if isinstance(data, list):
        return [str(x) for x in data]
    return []


def _summarize_registered_agents(
    agent_ids: list[str],
    capabilities_payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], str | None]:
    """Attach ``agent_name`` / capability flags to registry IDs.

    ``/v1/agent/list`` returns opaque IDs only. Names live on
    ``/v1/agent/capabilities/all``. Device registration blobs are omitted so
    this summary stays small enough for MCP tool responses.
    """
    if "error" in capabilities_payload:
        error = str(capabilities_payload.get("message") or capabilities_payload.get("error"))
        return [{"agent_id": agent_id} for agent_id in agent_ids], error

    summaries: list[dict[str, Any]] = []
    for agent_id in agent_ids:
        entry: dict[str, Any] = {"agent_id": agent_id}
        raw = capabilities_payload.get(agent_id)
        if isinstance(raw, dict):
            name = raw.get("agent_name")
            if isinstance(name, str) and name:
                entry["agent_name"] = name
            caps = raw.get("capabilities")
            if isinstance(caps, dict):
                entry["capabilities"] = {
                    key: value for key, value in caps.items() if key != "device_registrations"
                }
        summaries.append(entry)
    return summaries, None


def _find_actual_coordinates(result: dict[str, Any]) -> list[int] | None:
    """Extract the placed ``coordinates_3d`` from a create-area response, if present.

    Handles both the IPU/OPU shape (``{"areas": [{"coordinates_3d": [...]}]}``) and a
    flat ``coordinates_3d`` at the top level. Returns ``None`` when not reported.
    """
    coords = result.get("coordinates_3d")
    if coords is None:
        areas = result.get("areas")
        if isinstance(areas, list) and areas and isinstance(areas[0], dict):
            coords = areas[0].get("coordinates_3d")
    if isinstance(coords, list) and len(coords) == 3:
        return [int(c) for c in coords]
    return None


def _annotate_requested_placement(result: dict[str, Any], requested: list[int]) -> None:
    """Attach a ``placement`` block reporting requested vs actual coordinates.

    FEAGI auto-places IPU/OPU areas, so the requested ``position`` is frequently overridden.
    Surfacing both makes that explicit instead of silently discarding the caller's intent.
    """
    actual = _find_actual_coordinates(result)
    result["placement"] = {
        "requested": list(requested),
        "actual": actual,
        "relocated": actual is not None and actual != list(requested),
        "note": (
            "FEAGI auto-places IPU/OPU areas; the requested position may be overridden. "
            "Use update_cortical_area to move a placed area if a specific location is required."
        ),
    }


_CORTICAL_LIST_TYPE_ALIASES = frozenset(
    {
        "ipu",
        "opu",
        "core",
        "custom",
        "memory",
        "sensory",
        "motor",
    }
)

_CORTICAL_CATALOG_KEYS = (
    "cortical_id",
    "cortical_id_s",
    "name",
    "cortical_type",
    "cortical_group",
    "area_type",
    "cortical_subtype",
    "cortical_dimensions",
    "cortical_dimensions_per_device",
    "dev_count",
    "coordinates_3d",
    "neuron_count",
    "visible",
    "parent_region_id",
    "unit_id",
    "subunit_id",
    "encoding_type",
)


def _optional_filter_text(value: str | None) -> str:
    """Return a stripped filter string, or empty when the argument is unused."""
    if value is None:
        return ""
    return str(value).strip()


def _cortical_area_name(area: dict[str, Any]) -> str:
    """Human-readable title from a list payload."""
    for key in ("cortical_name", "name", "friendly_name"):
        raw = area.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw
    return ""


def _cortical_area_type_tokens(area: dict[str, Any]) -> set[str]:
    """Lowercased type tokens from the fields FEAGI uses for classification."""
    tokens: set[str] = set()
    for key in ("cortical_type", "cortical_group", "area_type"):
        raw = area.get(key)
        if isinstance(raw, str) and raw.strip():
            tokens.add(raw.strip().lower())
    return tokens


def validate_cortical_list_type_filter(cortical_type: str | None) -> str:
    """Normalize a type filter or raise when the value is not a known type."""
    needle = _optional_filter_text(cortical_type)
    if not needle:
        return ""
    lowered = needle.lower()
    if lowered not in _CORTICAL_LIST_TYPE_ALIASES:
        allowed = ", ".join(sorted(alias.upper() for alias in _CORTICAL_LIST_TYPE_ALIASES))
        raise ValueError(f"cortical_type must be one of: {allowed}.")
    return lowered


def filter_cortical_area_records(
    areas: list[dict[str, Any]],
    *,
    name_contains: str | None = None,
    cortical_id_contains: str | None = None,
    cortical_type: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Filter cortical-area dicts locally. Empty filters are ignored.

    ``name_contains`` is a case-insensitive substring of the area title,
    subtype, or a known alias (``vision`` matches ``iimg`` / ``isvi``).
    ``cortical_id_contains`` matches ``cortical_id`` or ``cortical_id_s``.
    ``cortical_type`` is a case-insensitive exact match against
    ``cortical_type``, ``cortical_group``, or ``area_type``.
    """
    name_needle = _optional_filter_text(name_contains)
    id_needle = _optional_filter_text(cortical_id_contains).lower()
    type_needle = validate_cortical_list_type_filter(cortical_type)
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise ValueError("limit must be an integer >= 1.")

    matched: list[dict[str, Any]] = []
    for area in areas:
        if name_needle and not area_record_matches_name_search(area, name_needle):
            continue
        if id_needle:
            cortical_id = str(area.get("cortical_id") or "").lower()
            cortical_id_s = str(area.get("cortical_id_s") or "").lower()
            if id_needle not in cortical_id and id_needle not in cortical_id_s:
                continue
        if type_needle and type_needle not in _cortical_area_type_tokens(area):
            continue
        matched.append(area)
        if limit is not None and len(matched) >= limit:
            break
    return matched


def project_cortical_area_catalog_row(area: dict[str, Any]) -> dict[str, Any]:
    """Keep list-tool fields an agent needs; drop per-neuron parameter dumps."""
    coordinates = area.get("coordinates_3d")
    if coordinates is None:
        coordinates = area.get("position")
    subtype = area.get("cortical_subtype")
    row = {
        "cortical_id": area.get("cortical_id"),
        "cortical_id_s": area.get("cortical_id_s"),
        "name": _cortical_area_name(area),
        "cortical_type": area.get("cortical_type"),
        "cortical_group": area.get("cortical_group"),
        "area_type": area.get("area_type"),
        "cortical_subtype": subtype,
        "cortical_dimensions": extract_cortical_dimensions(area),
        "cortical_dimensions_per_device": extract_per_device_dimensions(area),
        "dev_count": extract_dev_count(area),
        "coordinates_3d": coordinates,
        "neuron_count": area.get("neuron_count"),
        "visible": area.get("visible"),
        "parent_region_id": area.get("parent_region_id"),
        "unit_id": area.get("unit_id"),
        "subunit_id": area.get("subunit_id"),
        "encoding_type": area.get("encoding_type"),
    }
    return {key: row[key] for key in _CORTICAL_CATALOG_KEYS if row[key] is not None}


def project_cortical_area_brief_row(
    area: dict[str, Any], region_titles: dict[str, str] | None = None
) -> dict[str, Any]:
    """Brief list row: id, name, type, dimensions and region name (when known).

    ``region_titles`` maps a cortical id to its region title (see
    ``cortical_area_region_titles``); the row falls back to ``parent_region_id`` only
    through that map, so an unknown region leaves ``region`` out.
    """
    full = project_cortical_area_catalog_row(area)
    cortical_id = full.get("cortical_id")
    row = {
        "cortical_id": cortical_id,
        "name": full.get("name"),
        "type": full.get("cortical_type") or full.get("cortical_group") or full.get("area_type"),
        "dimensions": full.get("cortical_dimensions"),
        "region": (region_titles or {}).get(str(cortical_id))
        or (region_titles or {}).get(f"parent:{full.get('parent_region_id')}"),
    }
    return {key: value for key, value in row.items() if value is not None}


def cortical_area_region_titles(regions_members: Any) -> dict[str, str]:
    """Map cortical id (and ``parent:<region_id>``) to region title from ``regions_members``."""
    out: dict[str, str] = {}
    if not isinstance(regions_members, dict) or "error" in regions_members:
        return out
    for region_id, entry in regions_members.items():
        if not isinstance(entry, dict):
            continue
        title = entry.get("title")
        if not isinstance(title, str) or not title.strip():
            continue
        out[f"parent:{region_id}"] = title.strip()
        areas = entry.get("areas")
        if isinstance(areas, list):
            for area_id in areas:
                if isinstance(area_id, str):
                    out[area_id] = title.strip()
    return out


def _normalize_cortical_area_list_payload(data: Any) -> list[dict[str, Any]]:
    """Turn API JSON into a list of area dicts.

    Rust feagi-api returns ``{ "area_id": { ... } }`` from connectome detailed list;
    older Python FEAGI may return a JSON array.
    """
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        out: list[dict[str, Any]] = []
        for cortical_id, val in data.items():
            if isinstance(val, dict):
                merged = dict(val)
                merged.setdefault("cortical_id", cortical_id)
                out.append(merged)
            else:
                out.append({"cortical_id": cortical_id, "data": val})
        return out
    return []


def _extract_wrapped_value(raw: Any) -> Any:
    """Unwrap FEAGI typed-value objects like ``{"type": "...", "value": ...}``."""
    if isinstance(raw, dict) and "value" in raw:
        return raw.get("value")
    return raw


_REGISTRATION_KEYS = (
    "input_units_and_encoder_properties",
    "output_units_and_decoder_properties",
    "input_units",
    "output_units",
    "feedbacks",
)


def _merge_registration_dict(target: dict[str, Any], source: object) -> None:
    """Copy missing registration keys from ``source`` into ``target``."""
    if not isinstance(source, dict):
        return
    for key, value in source.items():
        if value is not None and key not in target:
            target[key] = value


def collect_device_registrations(agent_data: dict[str, Any]) -> dict[str, Any]:
    """Normalize FEAGI capability payloads into a device_registrations map.

    Live ``/v1/agent/capabilities/all?include_device_registrations=true``
    returns registrations as a sibling of ``capabilities``. Older payloads
    nest them under ``capabilities.device_registrations`` or hoist unit maps
    onto ``capabilities`` itself.
    """
    collected: dict[str, Any] = {}
    _merge_registration_dict(collected, agent_data.get("device_registrations"))
    caps = agent_data.get("capabilities")
    if isinstance(caps, dict):
        _merge_registration_dict(collected, caps.get("device_registrations"))
        for key in _REGISTRATION_KEYS:
            value = caps.get(key)
            if value is not None and key not in collected:
                collected[key] = value
    return collected


def filter_log_tail_records(
    records: object,
    message_contains: str | None,
) -> list[dict[str, Any]]:
    """Keep log-tail rows whose message contains ``message_contains``.

    Matching is case-insensitive. Empty ``message_contains`` returns dict rows
    unchanged. Non-dict rows are dropped so callers never iterate a raw dump.
    """
    if not isinstance(records, list):
        return []
    needle = "" if message_contains is None else str(message_contains).strip().lower()
    matched: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        if not needle:
            matched.append(record)
            continue
        message = record.get("message")
        if isinstance(message, str) and needle in message.lower():
            matched.append(record)
    return matched


LOG_TAIL_DEFAULT_LIMIT = 200
LOG_TAIL_MAX_LIMIT = 1000
LOG_TAIL_MAX_BYTES = 60_000
LOG_TAIL_MAX_MESSAGE_CHARS = 600


def bound_log_tail_records(
    records: list[dict[str, Any]],
    limit: int,
    max_bytes: int = LOG_TAIL_MAX_BYTES,
    max_message_chars: int = LOG_TAIL_MAX_MESSAGE_CHARS,
) -> tuple[list[dict[str, Any]], bool]:
    """Keep the newest ``limit`` rows whose JSON fits ``max_bytes``; clip long messages.

    Rows are oldest-first. Returns ``(rows, truncated)``. Applied locally so an older FEAGI
    that ignores ``limit`` still cannot hand the agent the whole ring buffer.
    """
    truncated = len(records) > limit
    kept = records[-limit:] if limit > 0 else []
    bounded: list[dict[str, Any]] = []
    for record in kept:
        row = dict(record)
        message = row.get("message")
        if isinstance(message, str) and len(message) > max_message_chars:
            row["message"] = message[:max_message_chars] + "...[clipped]"
            truncated = True
        if "fields" in row and len(json.dumps(row["fields"], default=str)) > max_message_chars:
            row["fields"] = "[clipped]"
            truncated = True
        bounded.append(row)
    total = 0
    start = len(bounded)
    for index in range(len(bounded) - 1, -1, -1):
        size = len(json.dumps(bounded[index], default=str))
        if total + size > max_bytes:
            truncated = True
            break
        total += size
        start = index
    return bounded[start:], truncated


def _nonempty_str(raw: Any) -> str | None:
    """Return a stripped string from a raw or typed-value field, else None."""
    value = _extract_wrapped_value(raw)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    return None


def _classify_output_channel(
    *,
    device_type: str,
    joint_name: str | None,
    actuator_name: str | None,
) -> str:
    """Label a motor channel as joint, muscle, pointer, misc, or other."""
    dtype = device_type.lower()
    if dtype in {"miscdata", "misc"}:
        return "misc"
    if dtype in {"spatialpointer", "angularpointer"}:
        return "pointer"
    if actuator_name and not joint_name:
        return "muscle"
    if joint_name:
        return "joint"
    return "other"


def _channel_aliases(channel: dict[str, Any]) -> list[str]:
    """Unique lookup names for ``send_motor_command`` matching."""
    aliases: list[str] = []
    for key in ("joint_name", "actuator_name", "source_entity", "driven_joint"):
        value = channel.get(key)
        if isinstance(value, str) and value and value not in aliases:
            aliases.append(value)
    return aliases


STIMULATION_HOLD_MAX_MS = 30_000
#: Minimum stimulus hold of the motor channel check, to cover controller apply latency.
MOTOR_CHECK_MIN_HOLD_S = 0.3

# Assistant reply budget for run_stimulus_protocol (workspace token rule, 20 KB).
# Per-burst rows over this are written to a file; the tool reply stays the summary.
STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES = 20_000

# Area records return this name. The cortical-area update API applies only the
# field below (other neuron_* names are accepted under the returned name).
_BURST_ENGINE_RETURNED_KEY = "neuron_burst_engine_active"
_BURST_ENGINE_UPDATE_KEY = "burst_engine_active"


def _json_utf8_size(payload: Any) -> int:
    """UTF-8 size of a JSON object, using the same spacing as a typical tool reply."""
    return len(json.dumps(payload).encode("utf-8"))


def _write_stimulus_detail(detail: dict[str, Any], prefix: str) -> str:
    """Write stimulus detail JSON to a new file and return its path.

    Same file the protocol reply uses for rows that do not fit in the tool
    result: a temp JSON file, path returned to the caller, nothing inlined.
    """
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=prefix,
        suffix=".json",
        delete=False,
    ) as handle:
        json.dump(detail, handle)
        return handle.name


def _write_stimulus_protocol_detail(detail: dict[str, Any]) -> str:
    """Write per-burst protocol detail to a new file and return its path."""
    return _write_stimulus_detail(detail, "feagi-stimulus-protocol-")


def _map_burst_engine_update(
    updates: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Map ``neuron_burst_engine_active`` onto the field the update API applies.

    FEAGI accepts other neuron parameters under the name area records return
    (``neuron_leak_coefficient`` and the rest) and under the stored name. The
    burst-engine flag is the exception: the update matcher stores
    ``burst_engine_active`` and ignores ``neuron_burst_engine_active``, then
    answers HTTP 200. Sending the returned name is a success that changes
    nothing. Both names with different values is an error. On error the
    original ``updates`` is returned unused.
    """
    if _BURST_ENGINE_RETURNED_KEY not in updates:
        return updates, None
    returned = updates[_BURST_ENGINE_RETURNED_KEY]
    if not isinstance(returned, bool):
        return updates, {
            "error": "invalid_burst_engine_active",
            "message": (
                f"{_BURST_ENGINE_RETURNED_KEY} must be true or false; got {returned!r}. "
                f"The update API applies {_BURST_ENGINE_UPDATE_KEY}."
            ),
        }
    if _BURST_ENGINE_UPDATE_KEY in updates and updates[_BURST_ENGINE_UPDATE_KEY] != returned:
        stored = updates[_BURST_ENGINE_UPDATE_KEY]
        return updates, {
            "error": "conflicting_burst_engine_active",
            "message": (
                f"{_BURST_ENGINE_RETURNED_KEY} is {returned!r} but "
                f"{_BURST_ENGINE_UPDATE_KEY} is {stored!r}. Pass one. "
                f"The update API applies {_BURST_ENGINE_UPDATE_KEY}."
            ),
        }
    mapped = {key: value for key, value in updates.items() if key != _BURST_ENGINE_RETURNED_KEY}
    mapped[_BURST_ENGINE_UPDATE_KEY] = returned
    return mapped, None


def _fit_stimulus_protocol_reply(
    summary: dict[str, Any],
    bursts: list[dict[str, Any]] | None,
    voxel_counts: dict[str, Any] | None,
) -> dict[str, Any]:
    """Keep a protocol reply under the budget. Per-burst rows over it go to a file.

    ``bursts is None`` is the compact default: per-step, per-area counts. A requested
    per-burst payload is inlined only when the combined reply fits; otherwise the reply
    stays the summary and ``detail_path`` names the file.
    """
    areas = {area: dict(stats) for area, stats in summary["areas"].items()}
    reply = {**summary, "areas": areas}
    if bursts is None:
        reply["compact"] = True
    else:
        reply["bursts"] = bursts
        for area, counts in (voxel_counts or {}).items():
            reply["areas"].setdefault(area, {})["voxel_counts"] = counts
    if _json_utf8_size(reply) <= STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES:
        return reply

    slim_areas = {area: dict(stats) for area, stats in summary["areas"].items()}
    slim: dict[str, Any] = {**summary, "areas": slim_areas}
    spilled: dict[str, Any] = {}
    if bursts is not None:
        spilled["bursts"] = bursts
        spilled["voxel_counts"] = voxel_counts or {}
    missed = slim.get("bursts_missed")
    if isinstance(missed, list) and _json_utf8_size(slim) > STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES:
        spilled["bursts_missed"] = missed
        slim["bursts_missed_count"] = len(missed)
        if missed:
            slim["bursts_missed_first"] = missed[0]
            slim["bursts_missed_last"] = missed[-1]
        del slim["bursts_missed"]
    steps = slim.get("steps")
    if isinstance(steps, list) and _json_utf8_size(slim) > STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES:
        spilled["steps"] = steps
        slim["step_count"] = len(steps)
        del slim["steps"]
    if spilled:
        slim["detail_path"] = _write_stimulus_protocol_detail(spilled)
    if bursts is None:
        slim["compact"] = True
    return slim


def _is_already_exists_error(result: dict[str, Any]) -> bool:
    """True when a create call failed because the name is already taken (HTTP 409)."""
    text = f"{result.get('error', '')} {result.get('message', '')}".lower()
    return "409" in text or "already exists" in text


BURST_TIMING_GAP: dict[str, Any] = {
    "available": False,
    "gap": (
        "feagi-core reports no burst duration or missed bursts: /v1/monitoring/metrics has "
        "counts only; /v1/monitoring/performance returns constants 0.0; "
        "/v1/burst_engine/frequency_status actual_frequency_hz echoes the target; "
        "avg_burst_time_ms is hard-coded 0.0 (runtime_service_impl.rs get_status, "
        "system_service_impl.rs: 'Not yet tracked by BurstLoopRunner')"
    ),
    "fix": (
        "BurstLoopRunner records per-burst duration (mean, max) and overrun count; expose "
        "them in /v1/monitoring/metrics"
    ),
}


class FeagiClient:
    """Client for interacting with FEAGI REST API."""

    def __init__(self, host: str = "localhost", port: int = 8000, timeout: float = 30.0):
        """Initialize FEAGI client.

        Args:
            host: FEAGI server hostname
            port: FEAGI REST API port
            timeout: Request timeout in seconds
        """
        self.base_url = f"http://{host}:{port}"
        self.timeout = timeout
        agent_id = os.environ.get("FEAGI_AGENT_ID", "").strip()
        headers = {"X-FEAGI-Agent-Id": agent_id} if agent_id else {}
        self._client = httpx.AsyncClient(timeout=timeout, headers=headers)
        self._fire_history_refs: dict[str, int] = {}
        # Timed stimuli of this process; FEAGI stores none.
        self._stimuli = StimulusLoop(HttpFeagi(self.base_url, lambda: self._client))
        self._recordings: dict[str, dict[str, Any]] = {}

    async def close(self) -> None:
        """End the timed stimuli and close the HTTP client."""
        await self._stimuli.close()
        await self._client.aclose()

    @staticmethod
    def _request_exception_payload(
        *,
        endpoint: str,
        exception: Exception,
    ) -> dict[str, Any]:
        """Normalize transport failures into actionable diagnostics."""
        error_type = "request_error"
        if isinstance(exception, httpx.ConnectTimeout):
            error_type = "connect_timeout"
        elif isinstance(exception, httpx.ReadTimeout):
            error_type = "read_timeout"
        elif isinstance(exception, httpx.ConnectError):
            error_type = "connect_error"
        elif isinstance(exception, httpx.TimeoutException):
            error_type = "timeout"
        elif isinstance(exception, httpx.NetworkError):
            error_type = "network_error"
        return {
            "error": "request_failed",
            "error_type": error_type,
            "endpoint": endpoint,
            "message": str(exception),
        }

    @staticmethod
    def _http_failure_payload(*, endpoint: str, response: httpx.Response) -> dict[str, Any]:
        """Return a consistent non-2xx HTTP error payload."""
        return {
            "error": f"HTTP {response.status_code}",
            "endpoint": endpoint,
            "http_status": response.status_code,
            "message": response.text,
        }

    async def health_check(self) -> dict[str, Any]:
        """Check FEAGI reachability and full system health (incl. amalgamation_pending).

        Uses GET /v1/system/health_check so callers can see pending amalgamation state
        (``amalgamation_pending``) and ``brain_regions_root`` for placement. Falls back to
        GET /v1/genome/name if the system endpoint is unavailable.
        """
        try:
            response = await self._client.get(f"{self.base_url}/v1/system/health_check")
            if response.status_code == 200:
                data = _as_json_dict(response.json())
                data.setdefault("status", "ok")
                return data
            logger.warning(
                "health_check: GET /v1/system/health_check returned HTTP %s; falling back",
                response.status_code,
            )
        except Exception as e:
            logger.warning("health_check: system health_check failed (%s); falling back", e)

        try:
            response = await self._client.get(f"{self.base_url}/v1/genome/name")
            if response.status_code == 200:
                return {"status": "ok", "genome_name": response.json()}
            return {
                "status": "error",
                "message": response.text,
                "http_status": response.status_code,
            }
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {"status": "error", "message": str(e)}

    async def monitor_activity(
        self,
        area_id: str,
        duration_ms: int = 1000,
        include_lifetime_stats: bool = True,
        lifetime_neuron_cap: int = 64,
        summary_only: bool = True,
    ) -> dict[str, Any]:
        """Monitor cortical area activity with optional lifetime fire-count enrichment.

        The base REST endpoint reports only the spikes observed within the sample
        window, which can incorrectly suggest a neuron is dead when it is merely
        quiet at sample time. When ``include_lifetime_stats`` is True (default),
        the result is enriched with ``lifetime_stats`` carrying per-neuron
        ``consecutive_fire_count`` aggregates across the area. This answers the
        "is this circuit silent right now, or never wired?" question in one call.

        Args:
            area_id: Cortical area identifier.
            duration_ms: Sample window in milliseconds.
            include_lifetime_stats: When True, attach ``lifetime_stats`` block.
            lifetime_neuron_cap: Maximum neurons to inspect for lifetime stats
                (caps fan-out for large areas; first ``N`` neurons are sampled).
            summary_only: When True (default), drop ``spike_history`` and
                ``firing_statistics.active_neurons``. Set False only when the
                raw spike list is required.

        Returns:
            Activity data including ``firing_statistics`` (sample window) and,
            when enabled, ``lifetime_stats`` (lifetime fire counters).
        """
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/monitoring/cortical_activity",
                params={"area": area_id, "duration": duration_ms / 1000.0},
            )
            if response.status_code == 404:
                result = await self._activity_from_fire_history(area_id, duration_ms)
                if "error" in result:
                    return result
            elif response.status_code != 200:
                return {
                    "error": f"HTTP {response.status_code}",
                    "message": response.text,
                }
            else:
                result = _as_json_dict(response.json())
        except Exception as e:
            logger.error(f"monitor_activity failed: {e}")
            return {"error": "request_failed", "message": str(e)}

        if include_lifetime_stats:
            result["lifetime_stats"] = await self._compute_area_lifetime_stats(
                area_id, lifetime_neuron_cap
            )
        if summary_only:
            return _summarize_cortical_activity(result)
        return result

    async def _activity_from_fire_history(self, area_id: str, duration_ms: int) -> dict[str, Any]:
        """Activity of one area over ``duration_ms``, for a FEAGI without the monitoring route.

        Reads the firing history FEAGI keeps from the start of the window to its end. A voxel
        counts once per burst it fired in.
        """
        # FEAGI keeps at most this many bursts; a longer window shows the newest ones.
        window = 2000
        # Held so that a recorder ending meanwhile doesn't delete the subscription. It is not
        # deleted here either: another program may use it. FEAGI drops it only when fire history
        # or a ledger window is next used after its lifetime, or on a brain load.
        self.acquire_fire_history([area_id])
        try:
            # until=0: only the current burst number is needed, not the bursts already held.
            start = await self.get_fire_history([area_id], window, until=0)
            if "error" in start:
                return start
            await asyncio.sleep(duration_ms / 1000.0)
            history = await self.get_fire_history(
                [area_id], window, since=start["current_burst"] + 1
            )
            if "error" in history:
                return history
        finally:
            await self.release_fire_history([area_id], delete=False)

        area = history.get("areas", {}).get(area_id)
        if area is None:
            return {"error": "area_not_found", "message": f"no firing history for {area_id}"}
        frames = area.get("frames") or []
        fired: list[dict[str, Any]] = []
        active: set[tuple[Any, ...]] = set()
        total = 0
        for frame in frames:
            voxels = frame.get("voxels") or []
            memory = frame.get("memory_neuron_ids") or []
            if not voxels and not memory:
                continue
            total += len(voxels) + len(memory)
            active.update(("voxel", *v) for v in voxels)
            active.update(("memory", n) for n in memory)
            fired.append({"burst": frame["burst"], "voxels": voxels, "memory_neuron_ids": memory})
        return {
            "area_id": area_id,
            "source": "fire_history",
            "duration_ms": duration_ms,
            "bursts_observed": len(frames),
            "firing_statistics": {
                "total_spikes": total,
                "active_neuron_count": len(active),
                "active_neurons": [list(a[1:]) for a in sorted(active)],
            },
            "spike_history": fired,
        }

    async def _compute_area_lifetime_stats(
        self,
        area_id: str,
        neuron_cap: int,
    ) -> dict[str, Any]:
        """Aggregate lifetime fire counters across (a sample of) area neurons.

        Walks ``/v1/connectome/cortical_area/{id}/neurons`` for the neuron-id
        list, then fans out ``/v1/connectome/neuron/{id}/properties`` in
        parallel (capped at ``neuron_cap``) to gather ``consecutive_fire_count``.

        Returns a dict with:
            * ``total_neurons_in_area`` - reported area size.
            * ``neurons_inspected`` - count actually sampled (<= ``neuron_cap``).
            * ``lifetime_active_count`` - neurons with ``consecutive_fire_count > 0``.
            * ``max_consecutive_fire_count`` - max across sampled neurons.
            * ``top_neurons`` - up to 5 highest fire-count neurons with id/coords.
            * ``error`` - present only on failure; never raises.
        """
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/connectome/cortical_area/{_path_id(area_id)}/neurons"
            )
            if response.status_code != 200:
                return {
                    "error": f"HTTP {response.status_code}",
                    "message": response.text,
                }
            neuron_ids_raw = response.json()
            if not isinstance(neuron_ids_raw, list):
                return {
                    "error": "unexpected_payload",
                    "message": "neuron list not a JSON array",
                }
            total_in_area = len(neuron_ids_raw)
            sampled_ids = [str(nid) for nid in neuron_ids_raw[: max(0, int(neuron_cap))]]
            if not sampled_ids:
                return {
                    "total_neurons_in_area": total_in_area,
                    "neurons_inspected": 0,
                    "lifetime_active_count": 0,
                    "max_consecutive_fire_count": 0,
                    "top_neurons": [],
                }

            async def _fetch(nid: str) -> dict[str, Any] | None:
                try:
                    r = await self._client.get(
                        f"{self.base_url}/v1/connectome/neuron/{nid}/properties"
                    )
                    if r.status_code != 200:
                        return None
                    return _as_json_dict(r.json())
                except Exception as exc:
                    logger.debug("lifetime stats: neuron %s fetch failed: %s", nid, exc)
                    return None

            properties = await asyncio.gather(*[_fetch(nid) for nid in sampled_ids])
            inspected = [p for p in properties if p is not None]
            counts = [int(p.get("consecutive_fire_count", 0) or 0) for p in inspected]
            active_count = sum(1 for c in counts if c > 0)
            max_count = max(counts) if counts else 0
            rows: list[dict[str, Any]] = [
                {
                    "neuron_id": p.get("neuron_id"),
                    "x": p.get("x"),
                    "y": p.get("y"),
                    "z": p.get("z"),
                    "consecutive_fire_count": int(p.get("consecutive_fire_count", 0) or 0),
                    "membrane_potential": p.get("membrane_potential"),
                }
                for p in inspected
            ]
            ranked = sorted(
                rows,
                key=lambda d: int(d.get("consecutive_fire_count", 0) or 0),
                reverse=True,
            )
            top_neurons = [d for d in ranked if int(d.get("consecutive_fire_count", 0) or 0) > 0][
                :5
            ]
            return {
                "total_neurons_in_area": total_in_area,
                "neurons_inspected": len(inspected),
                "lifetime_active_count": active_count,
                "max_consecutive_fire_count": max_count,
                "top_neurons": top_neurons,
            }
        except Exception as e:
            logger.warning("_compute_area_lifetime_stats failed for %s: %s", area_id, e)
            return {"error": "lifetime_stats_failed", "message": str(e)}

    async def list_cortical_areas_detailed(self) -> dict[str, Any]:
        """GET /v1/connectome/cortical_areas/list/detailed - ``{cortical_id: record}`` unfiltered.

        Each record carries the live ``cortical_dimensions``, ``cortical_group``,
        ``dev_count`` and synapse counters. Used by drift checks; prefer
        :meth:`list_cortical_areas` with filters for user-facing listings.
        """
        endpoint = "/v1/connectome/cortical_areas/list/detailed"
        try:
            response = await self._client.get(f"{self.base_url}{endpoint}")
        except Exception as e:  # noqa: BLE001 - normalized into a diagnostic payload
            return self._request_exception_payload(endpoint=endpoint, exception=e)
        if response.status_code != 200:
            return self._http_failure_payload(endpoint=endpoint, response=response)
        return _as_json_dict(response.json())

    async def list_cortical_areas(
        self,
        name_contains: str | None = None,
        cortical_id_contains: str | None = None,
        cortical_type: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """List cortical areas, optionally filtered in-process after one GET.

        Filters are applied locally so a targeted lookup does not return the
        entire genome to the caller. Unknown ``cortical_type`` values raise
        ``ValueError``.
        """
        detailed = f"{self.base_url}/v1/connectome/cortical_areas/list/detailed"
        legacy = f"{self.base_url}/v1/cortical_area/list"
        try:
            response = await self._client.get(detailed)
            if response.status_code == 200:
                areas = _normalize_cortical_area_list_payload(response.json())
            else:
                logger.warning(
                    "list_cortical_areas: GET %s returned HTTP %s; trying legacy %s",
                    detailed,
                    response.status_code,
                    legacy,
                )
                response = await self._client.get(legacy)
                if response.status_code == 200:
                    areas = _normalize_cortical_area_list_payload(response.json())
                else:
                    logger.error(
                        "list_cortical_areas failed: HTTP %s body=%s",
                        response.status_code,
                        (response.text or "")[:800],
                    )
                    return []
            return filter_cortical_area_records(
                areas,
                name_contains=name_contains,
                cortical_id_contains=cortical_id_contains,
                cortical_type=cortical_type,
                limit=limit,
            )
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"list_cortical_areas failed: {e}")
            return []

    async def list_cortical_area_names(
        self,
        name_contains: str | None = None,
    ) -> list[str]:
        """Get cortical area names, optionally filtered by substring."""
        try:
            url = f"{self.base_url}/v1/cortical_area/cortical_area_name_list"
            response = await self._client.get(url)
            if response.status_code == 200:
                data = response.json()
                raw = data.get("cortical_area_name_list", []) if isinstance(data, dict) else []
                names = [str(x) for x in raw] if isinstance(raw, list) else []
            else:
                logger.error(f"list_cortical_area_names failed: HTTP {response.status_code}")
                return []
            needle = _optional_filter_text(name_contains)
            if not needle:
                return names
            return [name for name in names if area_title_matches_search(name, needle)]
        except Exception as e:
            logger.error(f"list_cortical_area_names failed: {e}")
            return []

    async def list_classifiers(
        self,
        name_contains: str | None = None,
        classifier_id: str | None = None,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """List genome classifiers from ``GET /v1/cortical_area/classifiers``.

        Filtering is local after one FEAGI fetch. This is the catalog for
        first-class classifier assemblies (not cortical areas).
        """
        try:
            response = await self._client.get(f"{self.base_url}/v1/cortical_area/classifiers")
            if response.status_code != 200:
                return {
                    "error": f"HTTP {response.status_code}",
                    "message": response.text,
                }
            payload = response.json()
            if not isinstance(payload, list):
                return {
                    "error": "invalid_payload",
                    "message": "Expected a JSON array from /v1/cortical_area/classifiers",
                }
            records = [item for item in payload if isinstance(item, dict)]
            matches = filter_classifier_records(
                records,
                name_contains=name_contains,
                classifier_id=classifier_id,
            )
            return [project_classifier_row(item) for item in matches]
        except Exception as e:
            logger.error("list_classifiers failed: %s", e)
            return {"error": str(e)}

    async def get_classifier(self, classifier_id: str) -> dict[str, Any]:
        """Fetch one classifier record from ``GET /v1/cortical_area/classifier/{id}``."""
        cleaned = (classifier_id or "").strip()
        if not cleaned:
            return {
                "error": "invalid_input",
                "message": "classifier_id is required",
            }
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/cortical_area/classifier/{_path_id(cleaned)}"
            )
            if response.status_code != 200:
                return {
                    "error": f"HTTP {response.status_code}",
                    "message": response.text,
                    "classifier_id": cleaned,
                }
            payload = response.json()
            if not isinstance(payload, dict):
                return {
                    "error": "invalid_payload",
                    "message": "Expected a JSON object from get_classifier",
                    "classifier_id": cleaned,
                }
            return payload
        except Exception as e:
            logger.error("get_classifier failed: %s", e)
            return {"error": str(e), "classifier_id": cleaned}

    async def inspect_classifier(
        self,
        classifier_id: str | None = None,
        name_contains: str | None = None,
    ) -> dict[str, Any]:
        """One-call classifier assembly: slots, mappings, and scan blockers.

        Uses classifier GET/list, the cortical-area catalog, the mapping table,
        and memory ST/LT counts. Do not walk those endpoints separately.
        """
        wanted_id = (classifier_id or "").strip()
        if wanted_id:
            record = await self.get_classifier(wanted_id)
            if "error" in record:
                return record
        else:
            listed = await self.list_classifiers(name_contains=name_contains)
            if isinstance(listed, dict) and "error" in listed:
                return listed
            if not isinstance(listed, list):
                return {"error": "invalid_payload", "message": "Classifier list was not an array"}
            selected = select_classifier_record(
                listed,
                name_contains=name_contains,
            )
            if "error" in selected:
                return selected
            record = selected["classifier"]

        areas = await self.list_cortical_areas()
        if not isinstance(areas, list):
            return {"error": "invalid_payload", "message": "Cortical area catalog was not an array"}
        mapping_summary = await self.get_connectivity_summary(limit=2000)
        if isinstance(mapping_summary, dict) and "error" in mapping_summary:
            return mapping_summary
        items = []
        if isinstance(mapping_summary, dict):
            raw_items = mapping_summary.get("items", [])
            if isinstance(raw_items, list):
                items = raw_items
        memory_runtime: dict[str, dict[str, Any]] = {}
        for memory_key in ("sample_memory_id", "class_memory_id"):
            memory_id = str(record.get(memory_key, "")).strip()
            if not memory_id:
                continue
            memory_page = await self.list_memory_neurons(memory_id, page=0, page_size=1)
            if isinstance(memory_page, dict) and "error" in memory_page:
                return memory_page
            if isinstance(memory_page, dict):
                memory_runtime[memory_id] = memory_page
        health = await self.health_check()
        memory_area_stats = health.get("memory_area_stats") if isinstance(health, dict) else None
        return build_classifier_inspect(
            record,
            areas,
            items,
            memory_runtime,
            memory_area_stats if isinstance(memory_area_stats, dict) else None,
        )

    async def list_morphologies(self) -> dict[str, Any]:
        """Get all morphology definitions including connectivity rules."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/morphology/morphologies")
            if response.status_code == 200:
                return _as_json_dict(response.json())
            logger.error(f"list_morphologies failed: HTTP {response.status_code}")
            return {}
        except Exception as e:
            logger.error(f"list_morphologies failed: {e}")
            return {}

    async def get_genome_info(self) -> dict[str, Any]:
        """Report whether a brain is loaded, from the health check and genome name.

        ``loaded`` is the health check's ``genome_availability``. A non-200 reply, or one
        without it, gives ``status: "unknown"``; nothing is guessed. The name is read
        from ``GET /v1/genome/name`` and is null when FEAGI does not give one.
        """
        try:
            response = await self._client.get(f"{self.base_url}/v1/system/health_check")
            if response.status_code != 200:
                return {
                    "status": "unknown",
                    "http_status": response.status_code,
                    "message": "FEAGI did not return its health check",
                }
            health = _as_json_dict(response.json())
            loaded = health.get("genome_availability")
            if not isinstance(loaded, bool):
                return {
                    "status": "unknown",
                    "http_status": response.status_code,
                    "message": "FEAGI's health check lacks genome_availability",
                }
            title = None
            if loaded:
                named = await self._client.get(f"{self.base_url}/v1/genome/name")
                if named.status_code == 200:
                    title = _as_json_dict(named.json()).get("name") or None
            return {
                "loaded": loaded,
                "status": "loaded" if loaded else "not_loaded",
                "genome_title": title,
                "genome_name": title,
                "cortical_area_count": health.get("cortical_area_count"),
                "simulation_timestep": health.get("simulation_timestep"),
            }
        except Exception as e:
            logger.error(f"get_genome_info failed: {e}")
            return {"status": "unknown", "error": str(e)}

    async def get_version_info(self) -> dict[str, Any]:
        """Get FEAGI runtime/component versions from the system endpoint."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/system/versions")
            if response.status_code == 200:
                payload = response.json()
                if isinstance(payload, dict):
                    return _as_json_dict(payload)
                return {"versions": payload}
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"get_version_info failed: {e}")
            return {"error": str(e)}

    async def download_connectome(self) -> dict[str, Any]:
        """GET /v1/connectome/download — save connectome to disk and return ``file_path``."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/connectome/download")
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"download_connectome failed: {e}")
            return {"error": str(e)}

    async def upload_connectome(self, file_path: str) -> dict[str, Any]:
        """POST /v1/connectome/upload — multipart upload of a saved ``.connectome`` file."""
        try:
            path = Path(file_path)
            data = path.read_bytes()
            response = await self._client.post(
                f"{self.base_url}/v1/connectome/upload",
                files={"file": (path.name, data, "application/octet-stream")},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
                "success": False,
            }
        except Exception as e:
            logger.error(f"upload_connectome failed: {e}")
            out: dict[str, Any] = {"error": str(e) or type(e).__name__, "success": False}
            if isinstance(e, httpx.TimeoutException):
                # Lets callers confirm via a status read: FEAGI keeps importing server-side.
                out["client_timeout"] = True
            return out

    async def download_genome_file(self) -> dict[str, Any]:
        """GET /v1/genome/download: ``{"artifact": bytes}`` as FEAGI sent it, or ``error``."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/genome/download")
            if response.status_code == 200:
                return {"artifact": response.content}
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"download_genome failed: {e}")
            return {"error": str(e)}

    async def download_genome(self) -> dict[str, Any]:
        """The genome as a dictionary; an ``error`` when FEAGI sends its own file format."""
        result = await self.download_genome_file()
        if "error" in result:
            return result
        try:
            return decode_genome_artifact(result["artifact"])
        except ValueError as e:
            logger.error(f"download_genome failed: {e}")
            return {"error": str(e)}

    async def download_region_genome(
        self, region_id: str, prune_morphologies: bool = True, file_path: str | None = None
    ) -> dict[str, Any]:
        """GET /v1/genome/download_region — export a brain-region subtree as genome JSON.

        The returned genome contains only the cortical areas, morphologies,
        brain regions, and physiology that belong to the given region branch.
        Destination mappings to areas outside the branch are stripped. FEAGI lists every
        morphology of the brain in the export; with ``prune_morphologies`` (default) only
        those named by a mapping rule of the exported areas, or by a mapping that ENTERS the
        branch from outside, are kept. Entering mappings are not part of the export (they
        live in their source areas); they are listed as ``export_notes.entering_mappings``
        (inline) or ``entering_mappings`` (with ``file_path``) so they can be re-created when
        the region is merged.

        Args:
            region_id: UUID of the root brain region to export.
            prune_morphologies: Drop morphologies no exported or entering mapping references.
            file_path: Write the export here and return the path plus a short summary
                instead of the genome (for ``validate_genome(file_path=...)``).

        Returns:
            Region genome JSON (same shape as a full genome).
        """
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/genome/download_region",
                params={"region_id": region_id},
            )
            if response.status_code == 200:
                genome = _as_json_dict(response.json())
                notes = await self._entering_notes(region_id)
                if prune_morphologies:
                    keep = notes.pop("keep_morphologies", None)
                    if keep is None:
                        notes["prune_skipped"] = (
                            "mapping graph unreadable; every morphology of the brain kept"
                        )
                    else:
                        genome, removed = prune_unreferenced_morphologies(genome, keep)
                        logger.info(
                            "download_region_genome: pruned %d unreferenced morphologies",
                            removed,
                        )
                notes.pop("keep_morphologies", None)
                if file_path:
                    result = write_genome_file(genome, file_path)
                    if "error" not in result and notes.get("entering_mappings"):
                        result["entering_mappings"] = notes["entering_mappings"]
                    if "prune_skipped" in notes:
                        result["prune_skipped"] = notes["prune_skipped"]
                    return result
                if notes.get("entering_mappings") or "prune_skipped" in notes:
                    genome = {**genome, "export_notes": notes}
                return genome
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"download_region_genome failed: {e}")
            return {"error": str(e)}

    async def _entering_notes(self, region_id: str) -> dict[str, Any]:
        """Mappings entering the region subtree plus the morphology ids they need.

        ``keep_morphologies`` is absent when the regions or mapping graph cannot be read.
        """
        regions, cortical_map, geometry = await asyncio.gather(
            self.get_regions_members(),
            self.get_cortical_map_detailed(),
            self.get_cortical_area_geometry(),
        )
        if any("error" in p for p in (regions, cortical_map, geometry)):
            return {}
        try:
            rows = entering_mappings(regions, cortical_map, geometry, region_id)
        except KeyError:
            return {}
        return {
            "entering_mappings": [
                {k: v for k, v in row.items() if k not in ("src_id", "dst_id")} for row in rows
            ],
            "keep_morphologies": entering_morphology_ids(rows),
        }

    async def upload_genome_file(self, artifact: bytes) -> dict[str, Any]:
        """POST /v1/genome/upload/file: load a genome file exactly as it is on disk."""
        return await self._post_genome(
            "/v1/genome/upload/file",
            content=artifact,
            headers={"Content-Type": BINARY_GENOME_MEDIA_TYPE},
        )

    async def upload_genome(self, genome_data: dict[str, Any]) -> dict[str, Any]:
        """Upload a genome to FEAGI.

        Args:
            genome_data: Complete genome JSON structure

        Returns:
            Upload result with success status
        """
        return await self._post_genome("/v1/genome/upload", json=genome_data)

    async def _post_genome(self, path: str, **body: Any) -> dict[str, Any]:
        try:
            response = await self._client.post(f"{self.base_url}{path}", **body)
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
                "success": False,
            }
        except Exception as e:
            logger.error(f"upload_genome failed: {e}")
            out: dict[str, Any] = {"error": str(e) or type(e).__name__, "success": False}
            if isinstance(e, httpx.TimeoutException):
                # Lets callers confirm via a status read: FEAGI keeps building server-side.
                out["client_timeout"] = True
            return out

    async def load_barebones_genome(self) -> dict[str, Any]:
        """Load the barebones genome (minimal core areas).

        Returns:
            Load result with success status and cortical area count
        """
        try:
            response = await self._client.post(
                f"{self.base_url}/v1/genome/upload/barebones",
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
                "success": False,
            }
        except Exception as e:
            logger.error(f"load_barebones_genome failed: {e}")
            return {"error": str(e), "success": False}

    async def create_morphology(
        self,
        morphology_name: str,
        morphology_type: str,
        morphology_parameters: dict[str, Any],
    ) -> dict[str, Any]:
        """Create a custom morphology definition.

        Pattern morphologies must use FEAGI pattern tokens (``*``, ``?``, ``?+N``,
        exact ints). Enumerated exact voxel dumps that collapse to one offset are
        rejected so agents rewrite them as compact rules.

        Args:
            morphology_name: Unique morphology name
            morphology_type: Type (vectors, patterns, functions, composite)
            morphology_parameters: Type-specific parameters

        Returns:
            Status of morphology creation
        """
        rejection = _morphology_rule_rejection(morphology_type, morphology_parameters)
        if rejection is not None:
            return rejection
        try:
            payload = {
                "morphology_name": morphology_name,
                "morphology_type": morphology_type,
                "morphology_parameters": morphology_parameters,
            }
            response = await self._client.post(
                f"{self.base_url}/v1/morphology/morphology", json=payload
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
                "success": False,
            }
        except Exception as e:
            logger.error(f"create_morphology failed: {e}")
            return {"error": str(e), "success": False}

    async def list_modulator_types(self) -> dict[str, Any]:
        """List the fixed modulator types from the public API."""
        return await self._modulator_request("GET", "/v1/modulator/types")

    async def list_modulators(self) -> dict[str, Any]:
        """List modulator instances in the loaded genome."""
        return await self._modulator_request("GET", "/v1/modulator/modulators")

    async def get_modulator(self, modulator_id: str) -> dict[str, Any]:
        """Read one modulator instance."""
        return await self._modulator_request(
            "GET", f"/v1/modulator/modulator/{_path_id(modulator_id)}"
        )

    async def create_modulator(
        self, modulator_id: str, definition: dict[str, Any]
    ) -> dict[str, Any]:
        """Create a modulator instance and its driver area."""
        return await self._modulator_request(
            "POST",
            "/v1/modulator/modulator",
            params={"modulator_id": modulator_id},
            json_body=definition,
        )

    async def update_modulator(
        self, modulator_id: str, definition: dict[str, Any]
    ) -> dict[str, Any]:
        """Update a modulator instance and its driver locked fields."""
        return await self._modulator_request(
            "PUT",
            "/v1/modulator/modulator",
            params={"modulator_id": modulator_id},
            json_body=definition,
        )

    async def rename_modulator(self, old_id: str, new_id: str) -> dict[str, Any]:
        """Rename a modulator and every subscriber reference."""
        return await self._modulator_request(
            "PUT",
            "/v1/modulator/rename",
            json_body={"old_modulator_id": old_id, "new_modulator_id": new_id},
        )

    async def modulator_usage(self, modulator_id: str) -> dict[str, Any]:
        """List areas and mappings subscribed to a modulator."""
        return await self._modulator_request("GET", f"/v1/modulator/usage/{_path_id(modulator_id)}")

    async def delete_modulator(self, modulator_id: str, force: bool = False) -> dict[str, Any]:
        """Delete a modulator. ``force`` first takes it off every area and mapping using it.

        FEAGI never deletes a modulator in use, so the subscriptions are removed here. If a
        step fails the reply says what was already taken off.
        """
        removed: dict[str, list[Any]] = {"areas": [], "mappings": []}

        def stopped(step: str, detail: dict[str, Any]) -> dict[str, Any]:
            return {
                "error": "modulator_not_deleted",
                "step": step,
                "detail": detail,
                "already_unsubscribed": removed,
            }

        if force:
            usage = await self.modulator_usage(modulator_id)
            if "error" in usage:
                return usage
            for area_id in usage.get("areas") or []:
                result = await self.unsubscribe_area_modulator(area_id, modulator_id)
                if "error" in result:
                    return stopped(f"unsubscribe area {area_id}", result)
                removed["areas"].append(area_id)
            for row in usage.get("mappings") or []:
                pair = [row.get("src"), row.get("dst")]
                if pair in removed["mappings"]:
                    continue
                result = await self.unsubscribe_mapping_modulator(pair[0], pair[1], modulator_id)
                if "error" in result:
                    return stopped(f"unsubscribe mapping {pair[0]} -> {pair[1]}", result)
                removed["mappings"].append(pair)
        deleted = await self._modulator_request(
            "DELETE", "/v1/modulator/modulator", params={"modulator_id": modulator_id}
        )
        if not (removed["areas"] or removed["mappings"]):
            return deleted
        if "error" in deleted:
            return stopped("delete", deleted)
        return {
            **deleted,
            "unsubscribed": {k: len(v) for k, v in removed.items()},
        }

    async def set_mapping_modulators(
        self,
        src_area: str,
        dst_area: str,
        modulator_ids: list[str],
        morphology_id: str | None = None,
    ) -> dict[str, Any]:
        """Replace synaptic modulator subscriptions on mapping rules from src to dst."""
        return await self._rewrite_mapping_modulators(
            src_area, dst_area, modulator_ids, morphology_id, replace=True
        )

    async def unsubscribe_mapping_modulator(
        self,
        src_area: str,
        dst_area: str,
        modulator_id: str,
        morphology_id: str | None = None,
    ) -> dict[str, Any]:
        """Remove one synaptic modulator subscription from mapping rules."""
        return await self._rewrite_mapping_modulators(
            src_area, dst_area, [modulator_id], morphology_id, replace=False
        )

    async def unsubscribe_area_modulator(
        self, cortical_id: str, modulator_id: str
    ) -> dict[str, Any]:
        """Remove one neuromodulator subscription from a cortical area."""
        area = await self.fetch_cortical_area_properties(cortical_id)
        if not isinstance(area, dict) or area.get("error"):
            return area if isinstance(area, dict) else {"error": "bad_payload"}
        current = _modulator_ids_on_area(area)
        remaining = [item for item in current if item != modulator_id]
        return await self.update_cortical_area(cortical_id, {"modulators": remaining})

    async def _rewrite_mapping_modulators(
        self,
        src_area: str,
        dst_area: str,
        modulator_ids: list[str],
        morphology_id: str | None,
        replace: bool,
    ) -> dict[str, Any]:
        """Write ``modulators`` on the stored rules between two areas."""
        existing = await self.get_cortical_mapping(src_area, dst_area)
        if not isinstance(existing, dict) or existing.get("error"):
            return existing if isinstance(existing, dict) else {"error": "bad_payload"}
        rules = existing.get("rules")
        if not isinstance(rules, list) or not rules:
            return {"error": "no mapping rules", "src_area": src_area, "dst_area": dst_area}
        reward_ids: set[str] = set()
        if replace and modulator_ids:
            catalog = await self.list_modulators()
            if isinstance(catalog, dict) and not catalog.get("error"):
                reward_ids = {
                    instance_id
                    for instance_id, definition in catalog.items()
                    if isinstance(definition, dict)
                    and definition.get("type") == "synaptic.reward"
                    and instance_id in modulator_ids
                }
        notes: list[str] = []
        updated: list[Any] = []
        touched = 0
        for rule in rules:
            if not isinstance(rule, dict):
                updated.append(rule)
                continue
            if morphology_id and rule.get("morphology_id") != morphology_id:
                updated.append(rule)
                continue
            copied = dict(rule)
            if replace:
                copied["modulators"] = list(modulator_ids)
                # FEAGI computes R(t) only from `synaptic.reward` modulators. The pre-v4
                # `reward_source_area` / `punishment_source_area` fields are rejected by the
                # core, and a reward subscription only gates learning when the rule runs
                # reward-modulated plasticity, so make the rule consistent in one write.
                for legacy_key in ("reward_source_area", "punishment_source_area"):
                    if legacy_key in copied:
                        copied.pop(legacy_key)
                        notes.append(
                            f"dropped {legacy_key}: FEAGI reads reward only from "
                            "synaptic.reward modulators"
                        )
                if reward_ids:
                    mode = str(copied.get("plasticity_mode") or "").lower()
                    if mode not in ("rstdp", "r-stdp"):
                        copied["plasticity_mode"] = "rstdp"
                        copied["plasticity_flag"] = True
                        notes.append(
                            "set plasticity_mode to rstdp so the synaptic.reward "
                            "subscription gates weight changes"
                        )
                    if not copied.get("eligibility_decay_bursts"):
                        notes.append(
                            "eligibility_decay_bursts is unset (0): reward must arrive in "
                            "the same burst as the co-firing; set it (for example 20) for "
                            "delayed reward"
                        )
            else:
                current = copied.get("modulators")
                kept = (
                    [
                        item
                        for item in current
                        if isinstance(item, str) and item not in modulator_ids
                    ]
                    if isinstance(current, list)
                    else []
                )
                copied["modulators"] = kept
            updated.append(copied)
            touched += 1
        if touched == 0:
            return {"error": "no matching mapping rule", "morphology_id": morphology_id}
        result = await self.update_cortical_mapping(src_area, dst_area, updated)
        if notes and isinstance(result, dict):
            result = dict(result)
            result["notes"] = sorted(set(notes))
        return result

    async def _modulator_request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call a public modulator endpoint and return JSON or an error object."""
        try:
            response = await self._client.request(
                method,
                f"{self.base_url}{path}",
                params=params,
                json=json_body,
            )
            if response.status_code == 200:
                body = response.json()
                if isinstance(body, dict):
                    return body
                return {"result": body}
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
                "success": False,
            }
        except Exception as exc:
            logger.error(f"modulator request {method} {path} failed: {exc}")
            return {"error": str(exc), "success": False}

    async def get_morphology(
        self,
        morphology_name: str,
        include_parameters: bool = False,
    ) -> dict[str, Any]:
        """Fetch one morphology without downloading the full catalog.

        Uses ``POST /v1/morphology/morphology_properties``. Parameters are omitted
        by default so enumerated dumps do not inflate the MCP response. Local
        ``judgment`` includes ``compact_form`` when the stored rows can collapse
        to ``N..M``.
        """
        name = morphology_name.strip()
        if not name:
            return {
                "error": "invalid_input",
                "success": False,
                "message": "morphology_name must be non-empty",
            }
        try:
            response = await self._client.post(
                f"{self.base_url}/v1/morphology/morphology_properties",
                json={"morphology_name": name},
            )
            if response.status_code != 200:
                return {
                    "error": f"HTTP {response.status_code}",
                    "success": False,
                    "message": response.text,
                }
            raw = _as_json_dict(response.json())
            parameters = raw.get("parameters")
            if not isinstance(parameters, dict):
                parameters = {}
            morph_type = str(raw.get("type") or raw.get("morphology_type") or "")
            judgment = validate_morphology_parameters(morph_type, parameters)
            result: dict[str, Any] = {
                "name": str(raw.get("morphology_name") or raw.get("name") or name),
                "type": morph_type,
                "class": str(raw.get("class") or ""),
                "pattern_count": _morphology_parameter_count(parameters),
                "judgment": judgment,
                "success": True,
            }
            if include_parameters or not judgment.get("reject"):
                result["parameters"] = parameters
            return result
        except Exception as e:
            logger.error(f"get_morphology failed: {e}")
            return {"error": str(e), "success": False}

    async def update_morphology(
        self,
        morphology_name: str,
        morphology_type: str,
        morphology_parameters: dict[str, Any],
    ) -> dict[str, Any]:
        """Replace an existing morphology and rebuild mappings that use it.

        Uses ``PUT /v1/morphology/morphology``. The same compactness judgment as
        ``create_morphology`` applies: enumerated dumps are rejected and
        ``judgment.compact_form`` is the rewrite to submit.
        """
        name = morphology_name.strip()
        if not name:
            return {
                "error": "invalid_input",
                "success": False,
                "message": "morphology_name must be non-empty",
            }
        rejection = _morphology_rule_rejection(morphology_type, morphology_parameters)
        if rejection is not None:
            return rejection
        try:
            payload = {
                "morphology_name": name,
                "morphology_type": morphology_type,
                "morphology_parameters": morphology_parameters,
            }
            response = await self._client.put(
                f"{self.base_url}/v1/morphology/morphology", json=payload
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
                "success": False,
            }
        except Exception as e:
            logger.error(f"update_morphology failed: {e}")
            return {"error": str(e), "success": False}

    async def scale_morphology_rows(
        self,
        morphology_name: str,
        gain: float,
        new_name: str,
        used_src_bins: list[int],
        dst_depth: int | None = None,
        dst_area: str | None = None,
        base_z: int | None = None,
        src_axis: int | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Create a NEW pattern morphology whose destination z rows are scaled about a base.

        Reads rows with ``get_morphology(include_parameters=True)`` (rows are omitted otherwise
        on rejected dumps). Never mutates the source morphology or rebinds a mapping. The
        destination strip is ``0..depth-1`` from ``dst_depth`` or the depth of ``dst_area``.
        ``dry_run`` returns the table only (old/new z, in-strip or clamped, used, and the
        largest gain with no clamp over ``used_src_bins``).
        """
        if (dst_depth is None) == (dst_area is None):
            return {"success": False, "error": "pass exactly one of dst_depth or dst_area"}
        new_name = (new_name or "").strip()
        if not new_name:
            return {"success": False, "error": "new_name must be non-empty"}
        source = await self.get_morphology(morphology_name, include_parameters=True)
        if not source.get("success"):
            return {"success": False, "error": "source morphology not readable", "detail": source}
        if source.get("type") != "patterns":
            return {
                "success": False,
                "error": f"morphology type {source.get('type')!r} is not patterns",
            }
        depth = dst_depth
        if dst_area is not None:
            (area_id,), problem = await self._resolve_area_refs(dst_area)
            if problem:
                return {"success": False, "error": problem}
            props = await self.fetch_multi_cortical_area_properties([area_id])
            area = props.get(area_id) if isinstance(props, dict) else None
            dims = extract_cortical_dimensions(area) if isinstance(area, dict) else None
            if not dims or len(dims) != 3:
                return {"success": False, "error": f"cannot read dimensions of {dst_area!r}"}
            depth = int(dims[2])
        existing = await self.get_morphology(new_name)
        if existing.get("success"):
            return {"success": False, "error": f"morphology {new_name!r} already exists"}
        if "HTTP 404" not in str(existing.get("error", "")) and not re.search(
            r"not found|does not exist|unknown", str(existing.get("message", "")), re.I
        ):
            return {
                "success": False,
                "error": "could not confirm new_name is free",
                "detail": existing,
            }
        try:
            plan = plan_scaled_rows(
                (source.get("parameters") or {}).get("patterns"),
                gain=gain,
                depth=cast(int, depth),
                used_src_bins=used_src_bins,
                base_z=base_z,
                src_axis=src_axis,
            )
        except ScaleRowsError as e:
            return {"success": False, "error": str(e)}
        result: dict[str, Any] = {
            "success": True,
            "dry_run": dry_run,
            "source": morphology_name,
            "new_name": new_name,
            "gain": gain,
            "strip_depth": depth,
            "src_axis": plan["src_axis"],
            "largest_no_clamp_gain": plan["largest_no_clamp_gain"],
            "table": plan["table"],
        }
        if dry_run:
            return result
        created = await self.create_morphology(new_name, "patterns", {"patterns": plan["rows"]})
        result["created"] = created
        if created.get("success") is False or "error" in created:
            result["success"] = False
        return result

    async def rename_morphology(
        self,
        old_morphology_id: str,
        new_morphology_id: str,
    ) -> dict[str, Any]:
        """Rename a custom morphology (connectivity rule) in the genome.

        Updates cortical mapping references server-side. Core morphologies cannot be renamed.

        Args:
            old_morphology_id: Current morphology name/id
            new_morphology_id: New unique morphology name/id

        Returns:
            Status payload from FEAGI (includes old/new ids on success)
        """
        try:
            payload = {
                "old_morphology_id": old_morphology_id.strip(),
                "new_morphology_id": new_morphology_id.strip(),
            }
            response = await self._client.put(
                f"{self.base_url}/v1/morphology/rename",
                json=payload,
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
                "success": False,
            }
        except Exception as e:
            logger.error(f"rename_morphology failed: {e}")
            return {"error": str(e), "success": False}

    async def get_cortical_area_geometry(self) -> dict[str, Any]:
        """Get full geometry info for all cortical areas.

        Uses the same endpoint as Brain Visualizer (`GET .../cortical_area/geometry`).

        Returns:
            Dictionary mapping cortical_id to geometry properties
        """
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/cortical_area/cortical_area/geometry"
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"get_cortical_area_geometry failed: {e}")
            return {"error": str(e)}

    async def get_cortical_id_name_mapping(self) -> dict[str, Any]:
        """GET /v1/cortical_area/cortical_id_name_mapping — same as Brain Visualizer."""
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/cortical_area/cortical_id_name_mapping"
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"get_cortical_id_name_mapping failed: {e}")
            return {"error": str(e)}

    async def resolve_cortical_display_name(
        self,
        display_name: str,
        match_mode: str = "exact",
    ) -> dict[str, Any]:
        """Map a human-readable cortical name to base64 cortical_id(s).

        Args:
            display_name: Genome display name (e.g. \"Object Segmentation-0-0\").
            match_mode: \"exact\" | \"substring\" | \"icase\" (case-insensitive exact).
        """
        mapping = await self.get_cortical_id_name_mapping()
        if not isinstance(mapping, dict):
            return {"error": "invalid_mapping_response"}
        if "error" in mapping:
            return mapping

        matches: list[dict[str, str]] = []
        needle = display_name.strip()
        for cid, name in mapping.items():
            if not isinstance(name, str):
                continue
            if match_mode == "substring":
                if needle.lower() in name.lower():
                    matches.append({"cortical_id": cid, "cortical_name": name})
            elif match_mode == "icase":
                if name.strip().lower() == needle.lower():
                    matches.append({"cortical_id": cid, "cortical_name": name})
            else:
                if name.strip() == needle:
                    matches.append({"cortical_id": cid, "cortical_name": name})

        resolved = matches[0]["cortical_id"] if len(matches) == 1 else None
        return {
            "display_name": display_name,
            "match_mode": match_mode,
            "match_count": len(matches),
            "matches": matches,
            "resolved_cortical_id": resolved,
        }

    async def get_cortical_map_detailed(
        self,
        compact: bool = False,
        synapse_counts: bool = True,
        cortical_id: str | None = None,
    ) -> dict[str, Any]:
        """GET /v1/cortical_area/cortical_map_detailed — outgoing mapping graph (BV reload).

        ``compact=True`` returns area names and dimensions plus, per edge, the rule summary
        (rule, psc, delay, plastic) and, with ``synapse_counts``, the realized synapse count.
        ``cortical_id`` (an id; the server tool layer resolves names) keeps only the mappings
        where that area is source or destination.
        """
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/cortical_area/cortical_map_detailed"
            )
            if response.status_code != 200:
                return {
                    "error": f"HTTP {response.status_code}",
                    "message": response.text,
                }
            payload = _as_json_dict(response.json())
        except Exception as e:
            logger.error(f"get_cortical_map_detailed failed: {e}")
            return {"error": str(e)}
        if cortical_id:
            payload = filter_map_to_area(payload, cortical_id)
        if not compact:
            return payload
        geometry = await self.get_cortical_area_geometry()
        if "error" in geometry:
            return {"error": "cortical_area_geometry failed", "detail": geometry}
        counts, note = None, None
        if synapse_counts:
            counts, note = await edge_synapse_counts(
                compact_edge_pairs(payload), self.fetch_synapse_edges
            )
        view = compact_map(payload, geometry, counts)
        if note:
            view["synapse_count_note"] = note
        return view

    async def fetch_synapse_edges(self, area_id: str, direction: str) -> list[Any] | None:
        """All realized synapse edges of one area, or None when they cannot be read."""
        listing = await self.list_area_synapses(
            area_id, direction=direction, view="edges", all_edges=True
        )
        if not isinstance(listing, dict) or listing.get("error"):
            return None
        synapses = listing.get("synapses")
        return synapses if isinstance(synapses, list) else None

    async def get_regions_members(self) -> dict[str, Any]:
        """GET /v1/region/regions_members — brain regions and member cortical areas (BV)."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/region/regions_members")
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"get_regions_members failed: {e}")
            return {"error": str(e)}

    async def get_region_io_blockers(
        self, area: str, region_id: str | None = None
    ) -> dict[str, Any]:
        """Mappings that block designating ``area`` as an input or output of its region."""
        (area_id,), problem = await self._resolve_area_refs(area)
        if problem:
            return {"error": problem}
        regions, cortical_map, names = await asyncio.gather(
            self.get_regions_members(),
            self.get_cortical_map_detailed(),
            self.get_cortical_id_name_mapping(),
        )
        for label, payload in (
            ("regions_members", regions),
            ("cortical_map_detailed", cortical_map),
            ("cortical_id_name_mapping", names),
        ):
            if "error" in payload:
                return {"error": f"{label} failed", "detail": payload}
        return region_io_blockers(regions, cortical_map, names, area_id, region_id)

    async def get_region_circuit(
        self,
        region_id: str,
        include_child_regions: bool = True,
        compact: bool = False,
        synapse_counts: bool = True,
        include_rules: bool = False,
        area: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Members, boundary and ``[src, dst]`` edges of one brain region.

        Fetches regions, the mapping graph and area names concurrently, then computes
        the view locally (see ``region_circuit.summarize_region_circuit``). With
        ``compact`` the view is names and dimensions plus paged edge summary rows (see
        ``compact_views.compact_region``); ``include_rules``, ``area`` (a cortical id; the
        server tool layer resolves names), ``limit`` and ``offset`` apply to that view only.
        Synapse counts are read for the returned page's edges only.
        """
        if not compact and (include_rules or area is not None or limit is not None or offset):
            return {"error": "include_rules, area, limit and offset apply only with compact=True"}
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
        ):
            return {"error": "limit must be a positive integer"}
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            return {"error": "offset must be a non-negative integer"}
        regions, cortical_map, names, areas = await asyncio.gather(
            self.get_regions_members(),
            self.get_cortical_map_detailed(),
            self.get_cortical_id_name_mapping()
            if not compact
            else self.get_cortical_area_geometry(),
            # roles come from the area records; the compact view shows none
            self.list_cortical_areas_detailed() if not compact else asyncio.sleep(0, result={}),
        )
        for label, payload in (
            ("regions_members", regions),
            ("cortical_map_detailed", cortical_map),
            ("cortical_area_geometry" if compact else "cortical_id_name_mapping", names),
            ("cortical_areas_detailed", areas),
        ):
            if "error" in payload:
                return {"error": f"{label} failed", "detail": payload}
        if not compact:
            return summarize_region_circuit(
                regions, cortical_map, names, region_id, include_child_regions, areas
            )
        counts, note = None, None
        if synapse_counts:
            try:
                page_pairs = region_page_pairs(
                    regions,
                    cortical_map,
                    region_id,
                    include_child_regions,
                    include_rules=include_rules,
                    area_id=area,
                    limit=limit,
                    offset=offset,
                )
            except KeyError:
                page_pairs = []
            counts, note = await edge_synapse_counts(page_pairs, self.fetch_synapse_edges)
        view = compact_region(
            regions,
            cortical_map,
            names,
            region_id,
            include_child_regions,
            counts,
            include_rules=include_rules,
            area_id=area,
            limit=limit,
            offset=offset,
        )
        if note:
            view["synapse_count_note"] = note
        return view

    async def _require_functional_parent_circuit(self, region_id: str) -> str | None:
        """Reject placeholder parents (Autogen Circuit / Untitled) using a local title check.

        Fetches ``regions_members`` once and inspects only the ``title`` field. The full
        member list is not returned to the caller.
        """
        rid = region_id.strip()
        if not rid:
            return "brain_region_id is required for CUSTOM and MEMORY cortical areas"
        members = await self.get_regions_members()
        if not isinstance(members, dict):
            return "cannot verify parent circuit name: get_brain_regions returned a non-object"
        if members.get("error"):
            return f"cannot verify parent circuit name: {members.get('error')}"
        title = extract_region_title(members, rid)
        return parent_circuit_naming_error(title, rid)

    async def create_brain_region(
        self,
        title: str,
        coordinates_2d: list[int],
        coordinates_3d: list[int],
        parent_region_id: str | None = None,
        region_type: str = "Undefined",
        region_id: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/region/region — create a brain region (hierarchy node; BV \"circuit\").

        ``title`` must name the circuit function (Sit, Walk CPG, OR Gate). Placeholder
        titles such as Autogen Circuit or Untitled are rejected.

        Omitted parent_region_id: FEAGI resolves to the existing root so new regions are not
        siblings of root (matches BV single-root expectation).
        """
        try:
            trimmed = title.strip()
            title_error = validate_circuit_title(trimmed)
            if title_error is not None:
                return {"error": title_error}
            if len(coordinates_2d) != 2:
                return {"error": "coordinates_2d must have exactly 2 integers"}
            if len(coordinates_3d) != 3:
                return {"error": "coordinates_3d must have exactly 3 integers"}
            body: dict[str, Any] = {
                "title": trimmed,
                "coordinates_2d": coordinates_2d,
                "coordinates_3d": coordinates_3d,
                "region_type": region_type,
            }
            if parent_region_id is not None and str(parent_region_id).strip():
                body["parent_region_id"] = str(parent_region_id).strip()
            if region_id is not None and str(region_id).strip():
                body["region_id"] = str(region_id).strip()
            response = await self._client.post(
                f"{self.base_url}/v1/region/region",
                json=body,
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"create_brain_region failed: {e}")
            return {"error": str(e)}

    async def delete_brain_region(self, region_id: str) -> dict[str, Any]:
        """DELETE /v1/region/region — delete a region record (its areas move to its parent)."""
        try:
            response = await self._client.request(
                "DELETE", f"{self.base_url}/v1/region/region", json={"region_id": region_id}
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"delete_brain_region failed: {e}")
            return {"error": str(e)}

    async def get_area_parameter_schema(self) -> list[dict[str, Any]] | None:
        """``parameters`` of GET /v1/cortical_area/parameter_schema, or None when unreadable."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/cortical_area/parameter_schema")
            if response.status_code != 200:
                return None
            params = _as_json_dict(response.json()).get("parameters")
            return params if isinstance(params, list) else None
        except Exception as e:
            logger.warning(f"get_area_parameter_schema failed: {e}")
            return None

    async def update_brain_region(
        self, region_id: str, properties: dict[str, Any]
    ) -> dict[str, Any]:
        """PUT /v1/region/region — update properties of a brain region (e.g. ``coordinate_2d``)."""
        try:
            response = await self._client.put(
                f"{self.base_url}/v1/region/region",
                json={"region_id": region_id, **properties},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"update_brain_region failed: {e}")
            return {"error": str(e)}

    async def set_port_encoding(
        self,
        region_id: str,
        area: str,
        kind: str | None = None,
        signed: bool | None = None,
        frame: str | None = None,
        positioning: str | None = None,
        clear: bool = False,
    ) -> dict[str, Any]:
        """Set or clear the author ``port_encoding`` entry of one designated port.

        Validates locally, resolves ``area`` (id or exact name), sends the delta with
        ``PUT /v1/region/region`` (``{area_id: entry}``, or ``{area_id: null}`` when ``clear``)
        and reads the region back. Returns the region's resulting entry for the port (None when
        it has none). FEAGI answers 409 when the area is not a designated port and 400 for a
        rejected entry; both are returned as named errors.
        """
        rid = region_id.strip()
        if not rid:
            return {"error": "region_id is required"}
        entry: dict[str, Any] | None = None
        if clear:
            if any(v is not None for v in (kind, signed, frame, positioning)):
                return {"error": "clear=True takes no kind, signed, frame or positioning"}
        else:
            entry = author_entry(kind, signed, frame, positioning)
            problem = author_entry_error(entry)
            if problem:
                return {"error": problem}
        (area_id,), problem = await self._resolve_known_areas(area.strip())
        if problem:
            return {"error": problem}
        sent = await self.update_brain_region(rid, {"port_encoding": {area_id: entry}})
        if "error" in sent:
            return _port_encoding_error(sent, rid, area_id)
        regions = await self.get_regions_members()
        if "error" in regions:
            return {
                "error": "set was sent but the region could not be read back",
                "detail": regions,
            }
        if rid not in regions:
            return {"error": "unknown_region", "region_id": rid}
        return {
            "region_id": rid,
            "area_id": area_id,
            "cleared": clear,
            "port_encoding": port_encoding_of(regions[rid], area_id),
        }

    async def get_genome_file_name(self) -> dict[str, Any]:
        """GET /v1/genome/file_name — loaded genome file label."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/genome/file_name")
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"get_genome_file_name failed: {e}")
            return {"error": str(e)}

    async def save_genome_to_filesystem(
        self,
        file_path: str | None = None,
        genome_id: str | None = None,
        genome_title: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/genome/save — persist the current `.genome` artifact."""
        try:
            body: dict[str, str] = {}
            if file_path:
                if not is_genome_artifact_file_name(file_path):
                    return {"error": "Genome files must use the .genome extension"}
                body["file_path"] = file_path
            if genome_id:
                body["genome_id"] = genome_id
            if genome_title:
                body["genome_title"] = genome_title
            response = await self._client.post(
                f"{self.base_url}/v1/genome/save",
                json=body,
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"save_genome_to_filesystem failed: {e}")
            return {"error": str(e)}

    async def fetch_cortical_area_properties(self, cortical_id: str) -> dict[str, Any]:
        """POST cortical_area_properties: full connectome area record (BV inspector)."""
        try:
            response = await self._client.post(
                f"{self.base_url}/v1/cortical_area/cortical_area_properties",
                json={"cortical_id": cortical_id},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"fetch_cortical_area_properties failed: {e}")
            return {"error": str(e)}

    async def fetch_multi_cortical_area_properties(self, cortical_ids: list[str]) -> dict[str, Any]:
        """POST /v1/cortical_area/multi/cortical_area_properties — batch properties (BV)."""
        try:
            response = await self._client.post(
                f"{self.base_url}/v1/cortical_area/multi/cortical_area_properties",
                json=cortical_ids,
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"fetch_multi_cortical_area_properties failed: {e}")
            return {"error": str(e)}

    async def reset_cortical_neural_state(self, area_ids: list[str]) -> dict[str, Any]:
        """PUT /v1/cortical_area/reset — reset runtime state for areas (BV reset neurons)."""
        try:
            response = await self._client.put(
                f"{self.base_url}/v1/cortical_area/reset",
                json={"area_list": area_ids},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"reset_cortical_neural_state failed: {e}")
            return {"error": str(e)}

    @staticmethod
    def _route_missing(status: int, text: str) -> bool:
        """True when 404/405 is about the route itself (older FEAGI), not a missing area/mapping."""
        if status == 405:
            return True
        if status != 404:
            return False
        body = (text or "").lower()
        return not any(w in body for w in ("mapping", "cortical", "area"))

    async def reset_mapping_weights_native(self, src_area: str, dst_area: str) -> dict[str, Any]:
        """PUT /v1/cortical_mapping/reset_weights — reset one mapping's weights in place.

        Returns ``{"route_missing": True}`` when this FEAGI lacks the route.
        """
        try:
            response = await self._client.put(
                f"{self.base_url}/v1/cortical_mapping/reset_weights",
                json={"src_cortical_area": src_area, "dst_cortical_area": dst_area},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            if self._route_missing(response.status_code, response.text):
                return {"route_missing": True, "status": response.status_code}
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"reset_mapping_weights_native failed: {e}")
            return {"error": str(e)}

    async def set_mapping_plasticity_frozen(
        self, src_area: str, dst_area: str, frozen: bool
    ) -> dict[str, Any]:
        """PUT /v1/cortical_mapping/plasticity_frozen: freeze or resume one mapping's learning.

        Body ``{src_cortical_area, dst_cortical_area, frozen}``; FEAGI keeps the switch on the
        running brain (not on the genome's rules) and leaves rule, synapses and weights as
        they are. Returns ``{src_cortical_area, dst_cortical_area, frozen}``; HTTP 400 when
        the mapping is unknown or holds no plastic rule.
        """
        try:
            response = await self._client.put(
                f"{self.base_url}/v1/cortical_mapping/plasticity_frozen",
                json={
                    "src_cortical_area": src_area,
                    "dst_cortical_area": dst_area,
                    "frozen": bool(frozen),
                },
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"set_mapping_plasticity_frozen failed: {e}")
            return {"error": str(e)}

    async def get_mapping_plasticity_frozen(self, src_area: str, dst_area: str) -> dict[str, Any]:
        """GET /v1/cortical_mapping/plasticity_frozen: read one mapping's freeze state.

        Returns ``{src_cortical_area, dst_cortical_area, frozen}``: the brain-instance switch for
        the mapping, null when the mapping does not exist.
        """
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/cortical_mapping/plasticity_frozen",
                params={"src_cortical_area": src_area, "dst_cortical_area": dst_area},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"get_mapping_plasticity_frozen failed: {e}")
            return {"error": str(e)}

    async def set_memory_area_learning_frozen(self, area: str, frozen: bool) -> dict[str, Any]:
        """PUT /v1/cortical_area/learning_frozen: freeze or resume one memory area's learning.

        Body ``{cortical_area, frozen}``; a brain-instance switch (kept in brain snapshots,
        cleared on genome reload). HTTP 400 for a non-memory area.
        """
        try:
            response = await self._client.put(
                f"{self.base_url}/v1/cortical_area/learning_frozen",
                json={"cortical_area": area, "frozen": bool(frozen)},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"set_memory_area_learning_frozen failed: {e}")
            return {"error": str(e)}

    async def get_mapping_learning_state(
        self, src_area: str | None = None, dst_area: str | None = None
    ) -> dict[str, Any]:
        """Learning-freeze state: one mapping (``src_area`` and ``dst_area``) or all switches.

        With no areas it reads ``GET /v1/connectome/learning_frozen`` and returns the frozen
        memory areas and frozen mappings with names. With both areas it reads the mapping's
        ``GET /v1/cortical_mapping/plasticity_frozen`` (``frozen`` is null when the mapping does
        not exist).
        """
        if (src_area is None) != (dst_area is None):
            return {"error": "give both src_area and dst_area, or neither"}
        if src_area is not None and dst_area is not None:
            (src, dst), problem = await self._resolve_area_refs(src_area, dst_area)
            if problem:
                return {"error": problem}
            return await self.get_mapping_plasticity_frozen(src, dst)
        state, names = await asyncio.gather(
            self.get_learning_frozen(), self.get_cortical_id_name_mapping()
        )
        if "error" in state:
            return state
        if "error" in names:
            names = {}

        def label(cid: str) -> dict[str, str]:
            return {"area_id": cid, "name": str(names.get(cid, ""))}

        mappings = [m for m in state.get("mappings") or [] if isinstance(m, list) and len(m) == 2]
        areas = [a for a in state.get("memory_areas") or [] if isinstance(a, str)]
        return {
            "frozen_memory_areas": [label(a) for a in areas],
            "frozen_mappings": [{"src": label(s), "dst": label(d)} for s, d in mappings],
            "frozen_memory_area_count": len(areas),
            "frozen_mapping_count": len(mappings),
        }

    async def get_learning_frozen(self) -> dict[str, Any]:
        """GET /v1/connectome/learning_frozen: ``{memory_areas: [id], mappings: [[src, dst]]}``."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/connectome/learning_frozen")
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"get_learning_frozen failed: {e}")
            return {"error": str(e)}

    async def reset_area_incoming_weights(self, area_ids: list[str]) -> dict[str, Any]:
        """PUT /v1/cortical_area/reset_weights — reset all incoming mapping weights per area."""
        try:
            response = await self._client.put(
                f"{self.base_url}/v1/cortical_area/reset_weights",
                json={"area_list": area_ids},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"reset_area_incoming_weights failed: {e}")
            return {"error": str(e)}

    async def move_io_area_groups(
        self,
        moves: list[dict[str, Any]],
        requester_agent_id: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/cortical_area/move_groups — move IO areas to other group numbers."""
        body: dict[str, Any] = {"moves": moves}
        if requester_agent_id:
            body["requester_agent_id"] = requester_agent_id
        try:
            response = await self._client.post(
                f"{self.base_url}/v1/cortical_area/move_groups", json=body
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            if response.status_code == 404:
                return {
                    "error": "HTTP 404",
                    "message": "this FEAGI version does not support move_groups yet",
                }
            if response.status_code == 409:
                return {
                    "error": "HTTP 409",
                    "message": (
                        "conflict, nothing moved: a target group is occupied, or the area "
                        "is fed by another connected agent and requester_agent_id does "
                        f"not name it. {response.text}"
                    ),
                }
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"move_io_area_groups failed: {e}")
            return {"error": str(e)}

    async def clone_cortical_area_via_api(
        self,
        source_area_id: str,
        new_name: str,
        coordinates_3d: list[int],
        coordinates_2d: list[int],
        clone_cortical_mapping: bool,
        parent_region_id: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/cortical_area/clone — duplicate custom/memory area (BV clone)."""
        try:
            payload: dict[str, Any] = {
                "source_area_id": source_area_id,
                "new_name": new_name,
                "coordinates_3d": [
                    int(coordinates_3d[0]),
                    int(coordinates_3d[1]),
                    int(coordinates_3d[2]),
                ],
                "coordinates_2d": [int(coordinates_2d[0]), int(coordinates_2d[1])],
                "clone_cortical_mapping": clone_cortical_mapping,
            }
            if parent_region_id is not None:
                parent_error = await self._require_functional_parent_circuit(str(parent_region_id))
                if parent_error is not None:
                    return {"error": parent_error}
                payload["parent_region_id"] = parent_region_id
            response = await self._client.post(
                f"{self.base_url}/v1/cortical_area/clone",
                json=payload,
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"clone_cortical_area_via_api failed: {e}")
            return {"error": str(e)}

    async def _dest_kind(self, area_id: str | None) -> str:
        """Destination kind for rule advice, from the area record. Unreadable means custom."""
        record = await self.fetch_cortical_area_properties(area_id) if area_id else None
        return dest_kind_from_area(record)

    async def fill_percentage_kind(self, fields: dict[str, Any], record: dict[str, Any]) -> None:
        """Set ``fields['kind']`` of a percentage IO area from the cortical template.

        The record says signed or not, but not how many values a channel has. Left None
        when the template cannot be read.
        """
        signed = fields.get("signed")
        if fields.get("kind") is not None or not isinstance(signed, bool):
            return
        template = await self.get_cortical_template()
        if "error" not in template:
            fields["kind"] = percentage_kind(
                template, record.get("cortical_subtype"), record.get("subunit_id"), signed
            )

    async def read_io_area_fields(self, cortical_id: str) -> dict[str, Any]:
        """Kind, unit, subunit and coding of one area, read from its record."""
        record = await self.fetch_cortical_area_properties(cortical_id)
        if "error" in record:
            return {"ok": False, "cortical_id": cortical_id, **record}
        fields = io_area_fields(record)
        await self.fill_percentage_kind(fields, record)
        return {"cortical_id": cortical_id, **fields}

    async def get_cortical_template(self) -> dict[str, Any]:
        """GET /v1/genome/cortical_template — IPU/OPU templates (BV template picker)."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/genome/cortical_template")
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error(f"get_cortical_template failed: {e}")
            return {"error": str(e)}

    async def get_connectivity(self, src_area: str, dst_area: str) -> dict[str, Any]:
        """Get connectivity information between two cortical areas.

        Args:
            src_area: Source cortical area ID
            dst_area: Destination cortical area ID

        Returns:
            Connection details including synapse count and morphology
        """
        try:
            genome = await self.download_genome()
            if "error" in genome:
                return genome

            blueprint = genome.get("blueprint", {})
            connections = []
            synapse_count = 0

            for key, value in blueprint.items():
                if (
                    "dstmap-d" in key
                    and src_area in key
                    and isinstance(value, dict)
                    and dst_area in value
                ):
                    dst_connections = value[dst_area]
                    if isinstance(dst_connections, list):
                        for conn in dst_connections:
                            connections.append(conn)
                            synapse_count += 1

            if not connections:
                return {
                    "connected": False,
                    "synapse_count": 0,
                    "message": f"No connections found from {src_area} to {dst_area}",
                }

            return {
                "connected": True,
                "synapse_count": synapse_count,
                "connections": connections,
                "src_area": src_area,
                "dst_area": dst_area,
            }
        except Exception as e:
            logger.error(f"get_connectivity failed: {e}")
            return {"error": str(e)}

    async def get_area_parameters(self, area_id: str) -> dict[str, Any]:
        """Get neuron and geometry parameters for one cortical area.

        Reads ``POST /v1/cortical_area/cortical_area_properties`` and projects
        inspect fields. Does not download the genome or parse compact blueprint
        key suffixes (those produced stubs such as ``{i, t, f, b}``).

        Args:
            area_id: Cortical area identifier

        Returns:
            Area id, dimensions, neuron properties, synapse counts, the whole
            ``rate_modulated_leak`` object when present, and ``cortical_mapping_dst``.
        """
        try:
            cid = area_id.strip() if isinstance(area_id, str) else ""
            if not cid:
                return {"error": "area_id must be a non-empty string"}
            area = await self.fetch_cortical_area_properties(cid)
            if not isinstance(area, dict) or area.get("error"):
                return area if isinstance(area, dict) else {"error": "bad_payload"}
            projected: dict[str, Any] = {
                "area_id": cid,
                "cortical_id": area.get("cortical_id", cid),
            }
            identity_fields = (
                "cortical_name",
                "area_type",
                "cortical_type",
                "cortical_group",
                "cortical_dimensions",
                "cortical_dimensions_per_device",
                "cortical_subtype",
                "encoding_type",
                "encoding_format",
                "coding_signage",
                "unit_id",
                "subunit_id",
                "dev_count",
            )
            for field in identity_fields:
                if field in area:
                    projected[field] = area[field]
            for field in self._MINIMAL_AREA_FIELDS:
                if field in projected:
                    continue
                if field in area:
                    projected[field] = area[field]
                    continue
                bag = area.get("properties")
                if isinstance(bag, dict) and field in bag:
                    projected[field] = bag[field]
            props = area.get("properties")
            if isinstance(props, dict) and isinstance(props.get("cortical_mapping_dst"), dict):
                projected["cortical_mapping_dst"] = props["cortical_mapping_dst"]
            elif isinstance(area.get("cortical_mapping_dst"), dict):
                projected["cortical_mapping_dst"] = area["cortical_mapping_dst"]
            return projected
        except Exception as e:
            logger.error(f"get_area_parameters failed: {e}")
            return {"error": str(e)}

    async def _post_stimulation(
        self,
        stimulation_payload: dict[str, list[list[int]]],
        mode: str,
        potential: float | None = None,
    ) -> dict[str, Any]:
        """POST one ``manual_stimulation`` payload (fires exactly one burst).

        ``potential`` (finite, > 0) is sent as the top-level ``potential`` field only when
        given; None leaves the server default. When given, the response must report the same
        ``applied_potential``, else the result is an error (an older FEAGI ignores the field).
        """
        bad = validate_potential(potential)
        if bad:
            return {"success": False, "error": bad}
        body: dict[str, Any] = {"stimulation_payload": stimulation_payload, "mode": mode}
        if potential is not None:
            body["potential"] = float(potential)
        response = await self._client.post(
            f"{self.base_url}/v1/agent/manual_stimulation", json=body
        )
        if response.status_code == 200:
            result = _as_json_dict(response.json())
            out: dict[str, Any] = {
                "success": result.get("success", False),
                "neurons_stimulated": result.get("unique_neuron_ids", 0),
                "matched_coordinates": result.get("matched_coordinates", 0),
                "mode": result.get("mode", "unknown"),
            }
            if result.get("applied_potential") is not None:
                out["applied_potential"] = result["applied_potential"]
            unapplied = check_applied_potential(potential, out)
            if unapplied:
                return {**out, "success": False, "error": unapplied}
            return out
        return {
            "success": False,
            "error": f"HTTP {response.status_code}",
            "message": response.text,
        }

    async def _run_burst_gated(
        self,
        wanted: int,
        interval: float,
        on_burst: Callable[[int, int], Awaitable[bool]],
    ) -> int | None:
        """Call ``on_burst(counter, index)`` once per new burst counter value.

        Polls the burst counter (no doubles, no gaps unless a poll misses a
        burst) until ``wanted`` callbacks returned True, one returned False, or
        the timeout guard expired. Returns the number of successful callbacks,
        or None when the counter is unavailable.
        """
        done = 0
        last_seen: int | None = None
        poll_s = min(max(interval / 4.0, 0.002), 0.05)
        deadline = time.monotonic() + wanted * interval * 2.0 + 2.0
        while done < wanted and time.monotonic() < deadline:
            counter = (await self.get_burst_counter()).get("burst_counter")
            if not isinstance(counter, int):
                return None
            if counter == last_seen:
                await asyncio.sleep(poll_s)
                continue
            last_seen = counter
            if not await on_burst(counter, done):
                break
            done += 1
        return done

    async def _wait_burst_counter(self, target: int, interval: float) -> bool:
        """Poll the burst counter (same poll interval as ``_run_burst_gated``) until it
        reaches ``target``. False on the deadline (``interval * 4 + 1`` s) or no counter."""
        poll_s = min(max(interval / 4.0, 0.002), 0.05)
        deadline = time.monotonic() + interval * 4.0 + 1.0
        while time.monotonic() < deadline:
            counter = (await self.get_burst_counter()).get("burst_counter")
            if not isinstance(counter, int):
                return False
            if counter >= target:
                return True
            await asyncio.sleep(poll_s)
        return False

    async def _hold_stimulation(
        self,
        stimulation_payload: dict[str, list[list[int]]],
        mode: str,
        duration_ms: int | None,
        bursts: int | None,
        potential: float | None = None,
    ) -> dict[str, Any]:
        """Re-post the same payload once per burst for ``duration_ms`` or ``bursts``.

        FEAGI fires one burst per ``manual_stimulation`` call, so a hold is a
        series of posts. The burst counter gates each post: one post per new
        counter value (no doubles, no gaps unless the poll misses a burst).
        ``bursts`` wins over ``duration_ms``; the hold is capped at
        ``STIMULATION_HOLD_MAX_MS``. With neither set, one post is made.
        """
        if bursts is None and duration_ms is None:
            return await self._post_stimulation(stimulation_payload, mode, potential)
        config = await self.get_burst_engine_config()
        interval = config.get("burst_interval_seconds")
        if not isinstance(interval, (int, float)) or interval <= 0:
            return {
                "success": False,
                "error": "burst_interval_seconds unavailable from /v1/burst_engine/config",
                "config": config,
            }
        max_bursts = max(1, math.ceil(STIMULATION_HOLD_MAX_MS / 1000.0 / interval))
        if bursts is not None:
            wanted = int(bursts)
        else:
            wanted = math.ceil(max(0, int(cast(int, duration_ms))) / 1000.0 / interval)
        capped = wanted > max_bursts
        wanted = min(max(1, wanted), max_bursts)

        last_result: dict[str, Any] = {"success": False}
        first_burst: int | None = None
        last_burst: int | None = None

        async def _post_hold(counter: int, _index: int) -> bool:
            nonlocal last_result, first_burst, last_burst
            last_result = await self._post_stimulation(stimulation_payload, mode, potential)
            if not last_result.get("success"):
                return False
            if first_burst is None:
                first_burst = counter
            last_burst = counter
            return True

        posted = await self._run_burst_gated(wanted, interval, _post_hold)
        if posted is None:
            return {"success": False, "error": "burst_counter unavailable"}
        result = dict(last_result)
        result.update(
            {
                "bursts_held": posted,
                "bursts_requested": wanted,
                "first_burst": first_burst,
                "last_burst": last_burst,
                "burst_interval_seconds": interval,
            }
        )
        if capped:
            result["capped_at_ms"] = STIMULATION_HOLD_MAX_MS
        if result.get("success") and posted < wanted:
            result["success"] = False
            result["error"] = "hold timed out before all bursts were posted"
        return result

    async def run_stimulus_protocol(
        self,
        steps: list[dict[str, Any]],
        record_areas: list[str],
        tail_bursts: int = 0,
        mode: str = "force_fire",
        repeat: int = 1,
        compact: bool = True,
        potential: float | None = None,
    ) -> dict[str, Any]:
        """Present a timed stimulus sequence and record firing from the Fire Ledger.

        Posts are burst-gated: one post per new burst counter value (the loop polls the
        counter only). Firing is not read per burst: ``record_areas`` are subscribed to the
        Fire Ledger before the first post and the window is read once after the last burst
        plus a short settle (re-read in the background when the run is longer than one read
        window), then released. Each ledger frame is one burst, so no burst is skipped
        by polling.

        The default reply (``compact=True``) is a summary per step and per area. Per-burst
        rows are returned only when ``compact=False``, and only while the reply stays under
        ``STIMULUS_PROTOCOL_REPLY_BUDGET_BYTES``; a larger detail payload is written to a
        file and the reply carries ``detail_path``.

        ``potential`` (finite, > 0, default None = server default) is the one membrane potential
        every forced neuron of every step fires with.

        ``repeat`` runs the step list that many times in a row (the tail follows the last
        repeat).

        Each step holds for ``bursts`` bursts; on every new burst counter value all of the
        step's stimuli are POSTed as one ``manual_stimulation`` payload (rest steps post
        nothing). A ledger frame is tagged with the step of the latest post whose burst
        counter is strictly lower than the frame's burst (a stimulus posted at counter c
        fires on burst c+1). ``bursts_missed`` lists bursts from the first post + 1 to the
        last post for which a recorded area has no ledger frame (silent bursts have explicit
        empty frames, so they are not missed). Total bursts are capped by
        ``STIMULATION_HOLD_MAX_MS``.
        """
        try:
            bad = validate_potential(potential)
            if bad:
                return {"success": False, "error": bad}
            return await self._run_stimulus_protocol(
                steps, record_areas, tail_bursts, mode, repeat, compact, potential
            )
        except Exception as e:
            logger.error(f"run_stimulus_protocol failed: {e}")
            return {"success": False, "error": str(e)}

    async def _run_stimulus_protocol(
        self,
        steps: list[dict[str, Any]],
        record_areas: list[str],
        tail_bursts: int,
        mode: str,
        repeat: int = 1,
        compact: bool = True,
        potential: float | None = None,
    ) -> dict[str, Any]:
        if not steps:
            return {"success": False, "error": "steps must be non-empty"}
        if not isinstance(repeat, int) or isinstance(repeat, bool) or repeat < 1:
            return {"success": False, "error": "repeat must be an int >= 1"}
        steps = list(steps) * repeat
        if not record_areas:
            return {"success": False, "error": "record_areas must be non-empty"}
        refs = list(
            dict.fromkeys(
                [
                    *record_areas,
                    *(
                        s["area_id"]
                        for st in steps
                        for s in (st.get("stimuli") or [])
                        if isinstance(s, dict) and isinstance(s.get("area_id"), str)
                    ),
                ]
            )
        )
        resolved_ids, problem = await self._resolve_known_areas(*refs)
        if problem:
            return {"success": False, "error": problem}
        by_ref = dict(zip(refs, resolved_ids, strict=True))
        record_areas = [by_ref[a] for a in record_areas]
        merged: list[dict[str, list[list[int]]]] = []
        step_bursts: list[int] = []
        for i, step in enumerate(steps):
            n = step.get("bursts")
            if not isinstance(n, int) or isinstance(n, bool) or n < 1:
                return {"success": False, "error": f"steps[{i}].bursts must be an int >= 1"}
            payload: dict[str, list[list[int]]] = {}
            for j, stim in enumerate(step.get("stimuli") or []):
                area = stim.get("area_id")
                coords = stim.get("coordinates") or []
                if not isinstance(area, str) or not coords:
                    return {
                        "success": False,
                        "error": f"steps[{i}].stimuli[{j}] needs area_id and coordinates",
                    }
                for c in coords:
                    if len(c) != 3:
                        return {
                            "success": False,
                            "error": f"steps[{i}].stimuli[{j}] coordinate {c!r} is not [x, y, z]",
                        }
                payload.setdefault(by_ref.get(area, area), []).extend(
                    [int(c[0]), int(c[1]), int(c[2])] for c in coords
                )
            merged.append(payload)
            step_bursts.append(n)
        tail = max(0, int(tail_bursts))

        config = await self.get_burst_engine_config()
        interval = config.get("burst_interval_seconds")
        if not isinstance(interval, (int, float)) or interval <= 0:
            return {
                "success": False,
                "error": "burst_interval_seconds unavailable from /v1/burst_engine/config",
                "config": config,
            }
        max_bursts = max(1, math.ceil(STIMULATION_HOLD_MAX_MS / 1000.0 / interval))
        wanted = sum(step_bursts) + tail
        capped = wanted > max_bursts
        wanted = min(wanted, max_bursts)
        # step index for each gated burst index; None marks a tail burst
        schedule: list[int | None] = []
        for idx, n in enumerate(step_bursts):
            schedule.extend([idx] * n)
        schedule.extend([None] * tail)
        schedule = schedule[:wanted]

        posts: list[tuple[int, int]] = []  # (counter at post, step index)
        step_posts: dict[int, list[int]] = {}
        errors: list[str] = []
        last_counter: int | None = None
        applied: Any = None

        async def _on_burst(counter: int, index: int) -> bool:
            # Posting only: firing is read from the Fire Ledger, never per burst.
            nonlocal last_counter, applied
            last_counter = counter
            step_idx = schedule[index]
            if step_idx is not None:
                payload = merged[step_idx]
                if payload:
                    res = await self._post_stimulation(payload, mode, potential)
                    if res.get("applied_potential") is not None:
                        applied = res["applied_potential"]
                    if not res.get("success"):
                        errors.append(f"post failed at burst {counter}: {res.get('error')}")
                        return False
                    if res.get("matched_coordinates") == 0:
                        errors.append(
                            f"stimulus matched no voxel at burst {counter}: unknown area id or "
                            "coordinates outside the area"
                        )
                        return False
                posts.append((counter, step_idx))
                step_posts.setdefault(step_idx, []).append(counter)
            return True

        # Subscribe before the first post so every burst of the run is in the ledger window.
        collector = LedgerCollector(
            cast(LedgerClient, self), record_areas, min(wanted + WINDOW_SLACK, READ_WINDOW)
        )
        start_error = await collector.start()
        if start_error is not None:
            return {"success": False, "error": "fire_history unavailable", "detail": start_error}
        collector.begin_pump()
        try:
            done = await self._run_burst_gated(wanted, interval, _on_burst)
            if done is not None and posts:
                # The last post fires on burst c + 1; wait until counter c + 2 so it has completed.
                await self._wait_burst_counter(cast(int, last_counter) + 2, interval)
        finally:
            await collector.finish()
        if done is None:
            return {"success": False, "error": "burst_counter unavailable"}
        if collector.error:
            return {
                "success": False,
                "error": "fire_history read failed",
                "detail": collector.error,
            }

        recorded: dict[int, dict[str, list[list[int]]]] = {}
        if posts:
            lo = posts[0][0] + 1
            hi = (last_counter or lo) + 1  # a post at counter c fires on burst c + 1
            for area_id in record_areas:
                for ts, frame in collector.frames[area_id].items():
                    if not lo <= ts <= hi:
                        continue
                    # Memory neurons have no voxel; they are reported at (0, 0, 0).
                    voxels = [*frame[0], *([[0, 0, 0]] * len(frame[1]))]
                    if voxels:
                        recorded.setdefault(ts, {})[area_id] = voxels

        def _step_of(ts: int) -> int | None:
            owner: int | None = None
            for counter, step_idx in posts:
                if counter < ts:
                    owner = step_idx
                else:
                    break
            return owner

        area_stats: dict[str, dict[str, Any]] = {
            a: {"firing_bursts": 0, "voxel_counts": {}} for a in record_areas
        }
        burst_rows: list[dict[str, Any]] = []
        per_step: dict[int | None, dict[str, dict[str, int]]] = {}
        for ts in sorted(recorded):
            fired = recorded[ts]
            owner = _step_of(ts)
            if not compact:
                burst_rows.append({"burst": ts, "step": owner, "areas": fired})
            for area, voxels in fired.items():
                cell = per_step.setdefault(owner, {}).setdefault(
                    area, {"firing_bursts": 0, "neuron_fires": 0}
                )
                cell["firing_bursts"] += 1
                cell["neuron_fires"] += len(voxels)
                stats = area_stats[area]
                stats["firing_bursts"] += 1
                if compact:
                    continue
                for v in voxels:
                    key = f"{v[0]},{v[1]},{v[2]}"
                    stats["voxel_counts"][key] = stats["voxel_counts"].get(key, 0) + 1
        # A burst with no ledger frame in some recorded area (silent bursts have empty frames).
        missed: list[int] = []
        if posts:
            lo = posts[0][0] + 1
            hi = last_counter or lo
            missed = [
                b
                for b in range(lo, hi + 1)
                if any(b not in collector.frames[a] for a in record_areas)
            ]

        step_rows = []
        for idx, step in enumerate(steps):
            bursts_posted = step_posts.get(idx, [])
            step_rows.append(
                {
                    "step": idx,
                    "label": step.get("label"),
                    "first_burst": bursts_posted[0] if bursts_posted else None,
                    "last_burst": bursts_posted[-1] if bursts_posted else None,
                    "bursts_posted": len(bursts_posted),
                    "fires": per_step.get(idx, {}),
                }
            )
        summary_areas = {
            area: {"firing_bursts": stats["firing_bursts"]} for area, stats in area_stats.items()
        }
        summary: dict[str, Any] = {
            "success": done >= wanted and not errors,
            "steps": step_rows,
            "areas": summary_areas,
            "bursts_missed": missed,
            "bursts_run": done,
            "bursts_requested": wanted,
            "burst_interval_seconds": interval,
        }
        if applied is not None:
            summary["applied_potential"] = applied
        if repeat > 1:
            summary["repeat"] = repeat
        if errors:
            summary["error"] = errors[0]
        elif done < wanted:
            summary["error"] = "protocol timed out before all bursts were run"
        if capped:
            summary["capped_at_ms"] = STIMULATION_HOLD_MAX_MS
        detail_rows = None if compact else burst_rows
        detail_voxels = (
            None if compact else {area: stats["voxel_counts"] for area, stats in area_stats.items()}
        )
        return _fit_stimulus_protocol_reply(summary, detail_rows, detail_voxels)

    async def stimulate_area(
        self,
        area_id: str,
        coordinates: list[int],
        potential: float | None = None,
        duration_ms: int | None = None,
        bursts: int | None = None,
    ) -> dict[str, Any]:
        """Stimulate one voxel of a cortical area.

        Args:
            area_id: Cortical area identifier
            coordinates: [x, y, z] coordinates within the area
            potential: Membrane potential (finite, > 0) the forced neuron fires with; None
                leaves the server default. See :meth:`stimulate_areas`.
            duration_ms: Hold the stimulus for this long by re-posting once per
                burst (capped at 30 s). Default None means one burst.
            bursts: Hold for exactly this many bursts (wins over duration_ms)

        Returns:
            Stimulation result; with a hold also ``bursts_held``,
            ``first_burst`` and ``last_burst``.
        """
        try:
            return await self.stimulate_areas(
                {area_id: [coordinates]}, "force_fire", duration_ms, bursts, potential
            )
        except Exception as e:
            logger.error(f"stimulate_area failed: {e}")
            return {"success": False, "error": str(e)}

    async def stimulate_areas(
        self,
        stimulation_payload: dict[str, list[list[int]]],
        mode: str = "force_fire",
        duration_ms: int | None = None,
        bursts: int | None = None,
        potential: float | None = None,
    ) -> dict[str, Any]:
        """Stimulate multiple cortical areas in one request (same burst / tick).

        Use this when several inputs must fire together (e.g. logic AND demos).

        Args:
            stimulation_payload: Map cortical_id -> list of [x, y, z] coordinate lists
            mode: Stimulation mode (default ``force_fire``)
            duration_ms: Optional hold, re-posting once per burst (cap 30 s)
            bursts: Optional hold in bursts (wins over duration_ms)
            potential: One membrane potential (finite, > 0) for every forced neuron of the
                request, sent as the top-level ``potential`` field; None = server default.
                A result carries ``applied_potential`` when FEAGI reports it; if a potential
                was requested and FEAGI did not apply it, the result is an error.

        Returns:
            Same shape as :meth:`stimulate_area` (success, neuron counts, etc.)
        """
        try:
            bad = validate_potential(potential)
            if bad:
                return {"success": False, "error": bad}
            refs = list(stimulation_payload)
            ids, problem = await self._resolve_known_areas(*refs)
            if problem:
                return {"success": False, "error": problem}
            resolved: dict[str, list[list[int]]] = {}
            for ref, area_id in zip(refs, ids, strict=True):
                resolved.setdefault(area_id, []).extend(stimulation_payload[ref])
            return await self._hold_stimulation(resolved, mode, duration_ms, bursts, potential)
        except Exception as e:
            logger.error(f"stimulate_areas failed: {e}")
            return {"success": False, "error": str(e)}

    async def stimulate_area_batch(
        self,
        area_id: str,
        coordinates_list: list[list[int]],
        mode: str = "force_fire",
        duration_ms: int | None = None,
        bursts: int | None = None,
        potential: float | None = None,
    ) -> dict[str, Any]:
        """Stimulate many voxels in one cortical area in a single HTTP request.

        Wraps :meth:`stimulate_areas` with ``{area_id: coordinates_list}``.

        Args:
            area_id: Cortical area identifier (wire-format base64 id).
            coordinates_list: Non-empty list of ``[x, y, z]`` voxel coordinates.
            mode: Stimulation mode (default ``force_fire``).
            duration_ms: Optional hold, one post per burst (cap 30 s).
            bursts: Optional hold in bursts (wins over duration_ms).
            potential: One membrane potential (finite, > 0) for all voxels of the request
                (no per-voxel potentials); None = server default.

        Returns:
            Same aggregate shape as :meth:`stimulate_area` / :meth:`stimulate_areas`.
        """
        if not coordinates_list:
            return {
                "success": False,
                "error": "coordinates_list must be non-empty",
            }
        normalized: list[list[int]] = []
        for i, coords in enumerate(coordinates_list):
            if len(coords) != 3:
                return {
                    "success": False,
                    "error": (
                        f"coordinates_list[{i}] must have exactly 3 integers "
                        f"[x, y, z], got {coords!r}"
                    ),
                }
            normalized.append([int(coords[0]), int(coords[1]), int(coords[2])])
        return await self.stimulate_areas(
            {area_id: normalized},
            mode=mode,
            duration_ms=duration_ms,
            bursts=bursts,
            potential=potential,
        )

    async def _fetch_controller_status(
        self, desc: IntrospectionEndpoint, timeout_s: float
    ) -> dict[str, Any]:
        """GET ``<control_url>/status`` for one discovered controller."""
        entry: dict[str, Any] = {
            "controller_id": desc.controller_id,
            "controller_url": desc.control_url,
        }
        if not desc.control_url:
            entry["error"] = "control_url_unavailable"
            return entry
        try:
            base = loopback_base_url(desc.control_url)
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                response = await client.get(f"{base}/status")
            if response.status_code != 200:
                entry["error"] = f"HTTP {response.status_code}"
                return entry
            entry["controller_status"] = _as_json_dict(response.json())
        except Exception as e:
            entry["error"] = str(e) or type(e).__name__
        return entry

    async def get_embodiment_status(
        self,
        controller_id: str | None = None,
        timeout_s: float = 2.0,
    ) -> dict[str, Any]:
        """Report the running robot controller's own status (``GET /status``).

        Controllers are found through the launcher-written descriptors (same
        discovery as ``embodiment_discover_introspection_endpoint``); each
        descriptor's ``control_url`` serves ``/status``.
        """
        try:
            if controller_id and controller_id.strip():
                one = discover_endpoint(controller_id.strip())
                descriptors = [one] if one is not None else []
            else:
                descriptors = discover_all_endpoints()
        except ValueError as exc:
            return {"status": "error", "error": str(exc), "controller_id": controller_id}

        entries = [await self._fetch_controller_status(d, timeout_s) for d in descriptors]
        reachable = [e for e in entries if "controller_status" in e]
        unreachable = [e for e in entries if "controller_status" not in e]

        if len(reachable) == 1:
            return {"status": "controller_status", **reachable[0], "unreachable": unreachable}
        if len(reachable) > 1:
            return {
                "status": "multiple_controllers",
                "controllers": reachable,
                "unreachable": unreachable,
                "message": "Several controllers answered; pass controller_id to select one.",
            }
        result: dict[str, Any] = {
            "status": "no_running_controller",
            "message": (
                "No running controller endpoint is reachable. Start the experiment from "
                "Studio (descriptors appear when a controller launches)."
            ),
            "unreachable": unreachable,
        }
        try:
            result["feagi_registry_secondary"] = {
                "note": "FEAGI registry summary only; this is not the controller's status.",
                "registered_agents": await self.get_registered_agents(),
                "io_areas": await self.list_io_areas_compact(),
            }
        except Exception as e:
            logger.error("get_embodiment_status registry summary failed: %s", e)
            result["feagi_registry_secondary"] = {"error": str(e)}
        return result

    async def get_burst_engine_status(self) -> dict[str, Any]:
        """Get burst engine runtime status."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/burst_engine/status")
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"get_burst_engine_status failed: {e}")
            return {"error": str(e)}

    async def get_fire_queue_detailed(self) -> dict[str, Any]:
        """Get detailed last-burst fire queue with neuron IDs by cortical area.

        Uses ``/v1/burst_engine/fire_queue/detailed`` and returns per-area arrays:
        - ``neuron_ids``
        - ``coordinates_x`` / ``coordinates_y`` / ``coordinates_z``
        - ``membrane_potentials``

        This is the deterministic ID-level diagnostic source for STDP/plasticity
        investigations where area-level counts are insufficient.
        """
        endpoint = "/v1/burst_engine/fire_queue/detailed"
        try:
            response = await self._client.get(f"{self.base_url}{endpoint}")
        except Exception as e:  # noqa: BLE001 - normalized into diagnostic payload
            return self._request_exception_payload(endpoint=endpoint, exception=e)
        if response.status_code != 200:
            return self._http_failure_payload(endpoint=endpoint, response=response)
        payload = _as_json_dict(response.json())
        if "cortical_areas" not in payload:
            payload["note"] = (
                "Unexpected payload: missing 'cortical_areas'. "
                "Ensure FEAGI runtime includes fire_queue/detailed endpoint."
            )
        return payload

    async def get_fire_history(
        self,
        area_ids: list[str],
        bursts: int,
        since: int | None = None,
        until: int | None = None,
    ) -> dict[str, Any]:
        """GET /v1/burst_engine/fire_history — burst-aligned firing of up to 64 areas.

        The first read of an area subscribes it to the Fire Ledger with a window of
        ``bursts`` (max 2000). Returns the latest ``bursts`` bursts, or with ``since`` those
        from that burst on, ending at ``until`` if given. All pages of the reply are read
        and joined (see :func:`feagi_mcp.fire_history_pages.read_pages`).
        """
        endpoint = "/v1/burst_engine/fire_history"

        async def page(ids: list[str], start: int | None, skip: int | None) -> dict[str, Any]:
            params = {"areas": ",".join(ids), "bursts": str(int(bursts))}
            if start is not None:
                params["since"] = str(start)
            if skip is not None:
                params["skip"] = str(skip)
            try:
                response = await self._client.get(f"{self.base_url}{endpoint}", params=params)
            except Exception as e:  # noqa: BLE001 - normalized into a diagnostic payload
                return self._request_exception_payload(endpoint=endpoint, exception=e)
            if response.status_code != 200:
                return self._http_failure_payload(endpoint=endpoint, response=response)
            return _as_json_dict(response.json())

        return await read_pages(page, area_ids, int(bursts), since, until)

    def acquire_fire_history(self, area_ids: list[str]) -> None:
        """Count an in-process user of each area's fire-history subscription."""
        for a in area_ids:
            self._fire_history_refs[a] = self._fire_history_refs.get(a, 0) + 1

    async def release_fire_history(self, area_ids: list[str], delete: bool = True) -> None:
        """Drop one in-process user per area; DELETE the subscription of areas left unused.

        FEAGI keeps one subscription per area and DELETE removes it outright, so a second
        recorder or hold on the same area must not delete it while the first still reads.
        """
        unused: list[str] = []
        for a in area_ids:
            n = self._fire_history_refs.get(a, 0) - 1
            if n > 0:
                self._fire_history_refs[a] = n
            else:
                self._fire_history_refs.pop(a, None)
                unused.append(a)
        if not unused or not delete:
            return
        try:
            await self._client.delete(
                f"{self.base_url}/v1/burst_engine/fire_history",
                params={"areas": ",".join(unused)},
            )
        except Exception as e:  # noqa: BLE001 - the subscription idles out on its own
            logger.warning("fire_history unsubscribe failed: %s", e)

    async def resolve_spike_areas(
        self, areas: Any
    ) -> tuple[list[str], list[dict[str, Any]], str | None]:
        """Resolve area ids, names and region ids to unique area ids.

        Returns ``(ids, regions_expanded, error)``; shared by ``record_spikes`` and by callers
        that record firing alongside other work.
        """
        if not isinstance(areas, list) or not areas:
            return [], [], "areas must be a non-empty list"
        refs = [a.strip() for a in areas if isinstance(a, str) and a.strip()]
        regions = await self.get_regions_members()
        expanded: list[dict[str, Any]] = []
        if isinstance(regions, dict) and "error" not in regions:
            try:
                refs, expanded, problem = expand_region_refs(refs, regions)
            except KeyError as e:
                return [], [], f"region member {e} not found"
            if problem:
                return [], [], problem
        ids, problem = await self._resolve_area_refs(*refs)
        if problem:
            return [], [], problem
        return list(dict.fromkeys(ids)), expanded, None

    async def record_spikes(
        self,
        areas: list[str],
        bursts: int = 200,
        csv_path: str | None = None,
        max_runs: int = 20,
        background: bool = False,
        modal_summary: bool = False,
        start_at_burst: int | None = None,
    ) -> dict[str, Any]:
        """Burst-exact firing of ``areas`` (ids or names) for ``bursts`` bursts.

        ``modal_summary`` adds each area's ``modal_pattern`` (see :mod:`spike_record`).
        ``start_at_burst`` (absolute burst number) is the first burst recorded; by default the
        burst after the call. A start older than the Fire Ledger window (or never recorded for an
        area) is refused with an error.

        See :mod:`feagi_mcp.spike_record`. Returns per-area totals (spike count, active
        bursts, run-length stats, and, with ``modal_summary``, distinct patterns plus the
        top patterns with counts). ``max_runs`` caps inlined run lists, not those stats.
        A reply over the assistant budget omits the lists, sets ``truncated``, and writes
        the full runs and patterns to ``detail_path``. Spikes go to ``csv_path`` when given.
        A foreground call is refused when the window would outlast ``FOREGROUND_BUDGET_S``;
        ``background=True`` returns a ``recording_id`` at once and :meth:`get_spike_recording`
        returns the same summary when the window has passed.
        """
        try:
            ids, expanded, problem = await self.resolve_spike_areas(areas)
            if problem:
                return {"success": False, "error": problem}
            problem = validate_record_args(ids, bursts, max_runs, start_at_burst)
            if problem:
                return {"success": False, "error": problem}
            if background:
                return self._start_spike_recording(
                    ids, expanded, bursts, csv_path, max_runs, modal_summary, start_at_burst
                )
            result = await record_spikes_window(
                self,
                ids,
                bursts,
                csv_path,
                max_runs,
                budget_s=FOREGROUND_BUDGET_S,
                modal=modal_summary,
                start_at_burst=start_at_burst,
            )
            if expanded:
                result["regions_expanded"] = expanded
            return result
        except Exception as e:
            logger.error(f"record_spikes failed: {e}")
            return {"success": False, "error": str(e)}

    def _start_spike_recording(
        self,
        ids: list[str],
        expanded: list[dict[str, Any]],
        bursts: int,
        csv_path: str | None,
        max_runs: int,
        modal_summary: bool = False,
        start_at_burst: int | None = None,
    ) -> dict[str, Any]:
        """Register a background recording and start its task."""
        state: dict[str, Any] = {
            "recording_id": uuid.uuid4().hex[:12],
            "state": "running",
            "areas": ids,
            "bursts_requested": bursts,
            "_cancel": asyncio.Event(),
        }
        if start_at_burst is not None:
            state["start_at_burst"] = start_at_burst
        if expanded:
            state["regions_expanded"] = expanded

        async def run() -> None:
            try:
                result = await record_spikes_window(
                    self,
                    ids,
                    bursts,
                    csv_path,
                    max_runs,
                    cancel=state["_cancel"],
                    modal=modal_summary,
                    start_at_burst=start_at_burst,
                )
                if expanded:
                    result["regions_expanded"] = expanded
                state["result"] = result
                if result.get("cancelled"):
                    state["state"] = "cancelled"
                elif "first_burst" in result:
                    state["state"] = "done"
                else:
                    state["state"] = "failed"
                    state["error"] = result.get("error")
            except Exception as e:  # noqa: BLE001 - reported in the recording record
                logger.error(f"background record_spikes failed: {e}")
                state["state"] = "failed"
                state["error"] = str(e)

        self._recordings[state["recording_id"]] = state
        prune_finished(self._recordings, MAX_FINISHED_RECORDS)
        state["_task"] = asyncio.create_task(run())
        return {**public_view(state), "background": True}

    async def get_spike_recording(
        self, recording_id: str | None = None, cancel: bool = False
    ) -> dict[str, Any]:
        """State of one background recording (with its summary once finished), or the list."""
        if recording_id is None:
            return {
                "recordings": [
                    {
                        "recording_id": r["recording_id"],
                        "state": r["state"],
                        "bursts_requested": r["bursts_requested"],
                    }
                    for r in self._recordings.values()
                ]
            }
        state = self._recordings.get(recording_id)
        if state is None:
            return {
                "error": f"unknown recording_id {recording_id}",
                "known": list(self._recordings),
            }
        if cancel and state["state"] in ACTIVE_STATES:
            state["_cancel"].set()
            task = state.get("_task")
            if task is not None:
                await asyncio.wait_for(asyncio.shield(task), timeout=10.0)
        return public_view(state)

    async def hold_stimulus(
        self,
        area: str,
        voxels: list[list[int]],
        duration_s: float,
        potential: float | None = None,
        label: str | None = None,
        start_delay_s: float = 0.0,
    ) -> dict[str, Any]:
        """Send ``voxels`` of ``area`` once per burst for ``duration_s`` (returns at once).

        ``duration_s`` and ``start_delay_s`` become whole bursts at the brain's set rate,
        rounded up. The calls are sent by :mod:`stimulus_loop`; ``hold_id`` names the hold.
        """
        try:
            bad = validate_potential(potential) or validate_label(label)
            if bad:
                return {"success": False, "error": bad}
            norm = validate_hold_args(voxels, duration_s, start_delay_s)
            if isinstance(norm, str):
                return {"success": False, "error": norm}
            clean, duration, delay = norm
            ticket = self._stimuli.ticket()
            (area_id,), problem = await self._resolve_known_areas(area)
            if problem:
                return {"success": False, "error": problem}
            value = None if potential is None else float(potential)
            stimulus = await self._stimuli.add(
                [Entry(0, {area_id: clean}, value)],
                period=1,
                duration_s=duration,
                delay_s=delay,
                label=label.strip() if label is not None else None,
                kind="hold",
                ticket=ticket,
            )
            triggers, start_delay = stimulus.triggers_left, -stimulus.position
            await self._stimuli.first_answer(stimulus)
            if stimulus.refused:
                return {"success": False, "error": stimulus.ended, "hold_id": stimulus.stimulus_id}
            out: dict[str, Any] = {
                "success": True,
                "hold_id": stimulus.stimulus_id,
                "area_id": area_id,
                "triggers": triggers,
                "start_delay_bursts": start_delay,
                "note": STOP_NOTE,
            }
            if stimulus.label is not None:
                out["label"] = stimulus.label
            return out
        except StimulusRefused as e:
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.error(f"hold_stimulus failed: {e}")
            return {"success": False, "error": str(e)}

    @staticmethod
    def _hold_view(stimulus: Stimulus) -> dict[str, Any]:
        view = stimulus.view()
        view["hold_id"] = view.pop("schedule_id")
        return view

    async def get_stimulus_hold(self, hold_id: int | None = None) -> dict[str, Any]:
        """Read-only state of one hold, or of every hold of this process."""
        if hold_id is not None and (
            isinstance(hold_id, bool) or not isinstance(hold_id, int) or hold_id < 0
        ):
            return {"error": "hold_id must be an int >= 0"}
        holds = {s.stimulus_id: s for s in self._stimuli.all() if s.kind == "hold"}
        if hold_id is None:
            return {"holds": [self._hold_view(s) for s in holds.values()]}
        if hold_id not in holds:
            return {"error": f"unknown hold_id {hold_id}", "known": list(holds)}
        return self._hold_view(holds[hold_id])

    async def schedule_stimulus(
        self,
        entries: list[dict[str, Any]],
        repeat_period_bursts: int | None = None,
        potential: float | None = None,
        label: str | None = None,
        repeat_bursts: int | None = None,
    ) -> dict[str, Any]:
        """Send force-fire stimulation at burst offsets (returns at once).

        ``entries`` is ``[{"burst_offset": int >= 0, "stimuli": [{"area_id", "coordinates"}]}]``;
        areas may be ids or exact names. ``repeat_period_bursts`` (> the largest offset)
        replays them and needs ``repeat_bursts``, the length counted from the first entry's
        burst. An entry's own ``potential`` overrides the call-level one; entries of one burst
        with different potentials need one call each. The calls are sent by
        :mod:`stimulus_loop`; offsets count its burst periods, not FEAGI's burst numbers.
        """
        try:
            bad = validate_potential(potential) or validate_label(label)
            if bad:
                return {"success": False, "error": bad}
            if not isinstance(entries, list) or not entries:
                return {"success": False, "error": "entries must be a non-empty list"}
            if repeat_period_bursts is not None and (
                isinstance(repeat_period_bursts, bool)
                or not isinstance(repeat_period_bursts, int)
                or repeat_period_bursts < 1
            ):
                return {"success": False, "error": "repeat_period_bursts must be an int >= 1"}
            if repeat_bursts is not None:
                if (
                    isinstance(repeat_bursts, bool)
                    or not isinstance(repeat_bursts, int)
                    or repeat_bursts < 1
                ):
                    return {"success": False, "error": "repeat_bursts must be an int >= 1"}
                if repeat_period_bursts is None:
                    return {
                        "success": False,
                        "error": "repeat_bursts needs repeat_period_bursts",
                    }
            elif repeat_period_bursts is not None:
                return {
                    "success": False,
                    "error": "a repeating stimulus needs repeat_bursts: endless is not possible",
                }
            refs: list[str] = []
            for i, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    return {"success": False, "error": f"entries[{i}] must be an object"}
                if "bursts" in entry:
                    return {
                        "success": False,
                        "error": f"entries[{i}].bursts is not supported: an entry is sent "
                        "once at its burst_offset and has no duration of its own. List one entry "
                        "per burst (consecutive burst_offset values, e.g. from steps_file), or "
                        "use hold_stimulus",
                    }
                offset = entry.get("burst_offset")
                if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                    return {
                        "success": False,
                        "error": f"entries[{i}].burst_offset must be an int >= 0",
                    }
                entry_bad = validate_potential(entry.get("potential"))
                if entry_bad:
                    return {"success": False, "error": f"entries[{i}].{entry_bad}"}
                stimuli = entry.get("stimuli")
                if not isinstance(stimuli, list) or not stimuli:
                    return {
                        "success": False,
                        "error": f"entries[{i}].stimuli must be a non-empty list",
                    }
                for j, stim in enumerate(stimuli):
                    coords = stim.get("coordinates") if isinstance(stim, dict) else None
                    area = stim.get("area_id") if isinstance(stim, dict) else None
                    if not isinstance(area, str) or not area.strip() or not coords:
                        return {
                            "success": False,
                            "error": f"entries[{i}].stimuli[{j}] needs area_id and coordinates",
                        }
                    for c in coords:
                        ok = isinstance(c, list) and len(c) == 3
                        if not ok or not all(
                            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in c
                        ):
                            return {
                                "success": False,
                                "error": f"entries[{i}].stimuli[{j}] coordinate {c!r} is not "
                                "non-negative [x, y, z]",
                            }
                    refs.append(area.strip())
            ticket = self._stimuli.ticket()
            unique = list(dict.fromkeys(refs))
            resolved, problem = await self._resolve_known_areas(*unique)
            if problem:
                return {"success": False, "error": problem}
            by_ref = dict(zip(unique, resolved, strict=True))
            planned: list[Entry] = []
            for entry in entries:
                payload: dict[str, list[list[int]]] = {}
                for stim in entry["stimuli"]:
                    payload.setdefault(by_ref[stim["area_id"].strip()], []).extend(
                        [list(c) for c in stim["coordinates"]]
                    )
                # An entry's own potential overrides the call-level one; neither = server default.
                effective = entry.get("potential")
                if effective is None:
                    effective = potential
                value = None if effective is None else float(effective)
                planned.append(Entry(entry["burst_offset"], payload, value))
            if repeat_period_bursts is not None:
                last_offset = max(e.offset for e in planned)
                if repeat_period_bursts <= last_offset:
                    return {
                        "success": False,
                        "error": f"repeat_period_bursts ({repeat_period_bursts}) must be greater "
                        f"than the largest burst_offset ({last_offset})",
                    }
            stimulus = await self._stimuli.add(
                planned,
                period=repeat_period_bursts,
                bursts=repeat_bursts,
                label=label.strip() if label is not None else None,
                ticket=ticket,
            )
            triggers = stimulus.triggers_left
            await self._stimuli.first_answer(stimulus)
            if stimulus.refused:
                return {
                    "success": False,
                    "error": stimulus.ended,
                    "schedule_id": stimulus.stimulus_id,
                }
            out: dict[str, Any] = {
                "success": True,
                "schedule_id": stimulus.stimulus_id,
                "triggers": triggers,
                "note": STOP_NOTE,
            }
            if stimulus.label is not None:
                out["label"] = stimulus.label
            return out
        except StimulusRefused as e:
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.error(f"schedule_stimulus failed: {e}")
            return {"success": False, "error": str(e)}

    def _matching_stimuli(self, schedule_id: int | None, label: str | None) -> list[Stimulus] | str:
        """Active stimuli of one id or one label, or an error message."""
        bad = validate_label(label)
        if bad:
            return bad
        if schedule_id is not None:
            if isinstance(schedule_id, bool) or not isinstance(schedule_id, int) or schedule_id < 0:
                return "schedule_id must be an int >= 0"
            return [s for s in self._stimuli.active() if s.stimulus_id == schedule_id]
        return [s for s in self._stimuli.active() if s.label == (label or "").strip()]

    async def cancel_stimulus(
        self, schedule_id: int | None = None, label: str | None = None
    ) -> dict[str, Any]:
        """Cancel one hold or schedule by id, all of a ``label``, or all of this process."""
        if schedule_id is not None and label is not None:
            return {"success": False, "error": "pass at most one of schedule_id or label"}
        if schedule_id is None and label is None:
            cancelled = self._stimuli.cancel()
        elif label is not None:
            bad = validate_label(label)
            if bad:
                return {"success": False, "error": bad}
            cancelled = self._stimuli.cancel_label(label.strip())
        else:
            found = self._matching_stimuli(schedule_id, label)
            if isinstance(found, str):
                return {"success": False, "error": found}
            if not found:
                return {
                    "success": False,
                    "error": f"no active stimulus {schedule_id}: it has ended or isn't this "
                    "server's. The body may still be moving.",
                }
            cancelled = self._stimuli.cancel(found)
        out: dict[str, Any] = {"success": True, "cancelled": cancelled, "note": STOP_NOTE}
        if label is not None:
            out["label"] = label.strip()
        return out

    def stimulus_ticket(self) -> int:
        """Taken at the start of work that stimulates step by step."""
        return self._stimuli.ticket()

    def all_stimuli_cancelled_since(self, ticket: int) -> bool:
        """Whether ``cancel_stimulus`` without an id came after ``ticket``."""
        return self._stimuli.all_cancelled_since(ticket)

    async def renew_stimulus(
        self,
        seconds: float,
        schedule_id: int | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Move the end of repeating stimuli to ``seconds`` from now (never added up)."""
        if (schedule_id is None) == (label is None):
            return {"success": False, "error": "pass exactly one of schedule_id or label"}
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            return {"success": False, "error": "seconds must be a finite number > 0"}
        found = self._matching_stimuli(schedule_id, label)
        if isinstance(found, str):
            return {"success": False, "error": found}
        if not found:
            return {
                "success": False,
                "error": "no active stimulus with this id or label: get_stimulus_schedule "
                "lists them",
            }
        results: list[dict[str, Any]] = []
        for stimulus in found:
            row: dict[str, Any] = {"schedule_id": stimulus.stimulus_id}
            if stimulus.period is None:
                row.update(renewed=False, error="it does not repeat, so there is no end to move")
            else:
                self._stimuli.renew(stimulus, float(seconds))
                row.update(renewed=True, triggers_left=stimulus.triggers_left)
            results.append(row)
        return {"success": any(r["renewed"] for r in results), "results": results}

    async def get_stimulus_schedule(self) -> dict[str, Any]:
        """Active holds and schedules of this process, and the ended ones with their reason."""
        views = [s.view() for s in self._stimuli.all()]
        return {
            "schedules": [v for v in views if v["state"] == "active"],
            "ended": [v for v in views if v["state"] != "active"],
        }

    async def _coders_for_spec(self, spec: Any) -> tuple[dict[str, UnitCoding], list[str]]:
        """Registered unit coding of every existing OPU the spec's templates drive.

        Returns ``(coders by area name, errors)``; an OPU that is not an existing, registered
        area is an error naming the reason (nothing is assumed).
        """
        coders: dict[str, UnitCoding] = {}
        errors: list[str] = []
        for name in coding_areas_of(spec):
            try:
                (area_id,), problem = await self._resolve_known_areas(name)
                if problem:
                    errors.append(f"OPU '{name}': {problem}")
                    continue
                record = await self._area_record(area_id)
                if record is None:
                    errors.append(f"OPU '{name}': cortical area {area_id} not found")
                    continue
                _, match, _ = await self._registered_owner(record, None, None)
                coders[name] = match.coding
            except ValueError as e:
                errors.append(f"OPU '{name}': {e}")
        return coders, errors

    async def _build_region_set(
        self, spec: dict[str, Any], dry_run: bool, include_calls: bool
    ) -> dict[str, Any]:
        """Build every region in ``spec['regions']``, then the cross-region ``links``."""
        coders, coder_errors = await self._coders_for_spec(spec)
        report, plans, link_plan = expand_region_set(spec, coders)
        if coder_errors:
            report["valid"] = False
            report["errors"] = [*coder_errors, *report["errors"]]
            report["calls"] = []
        report["dry_run"] = bool(dry_run)

        def reply() -> dict[str, Any]:
            """Compact dry-run reply. Apply (``dry_run`` false and valid) does not use this."""
            calls = report.get("calls")
            planned = (
                calls if isinstance(calls, list) and calls else region_set_calls(plans, link_plan)
            )
            return present_dry_run_report(
                report, [*plans, link_plan], planned, include_calls=include_calls
            )

        if report["valid"] and any(
            area["properties"] for plan in plans for area in [*plan.areas, *plan.edits]
        ):
            schema = await self.get_area_parameter_schema()
            if schema is None:
                report["warnings"].append(
                    "area properties were not checked: parameter_schema is unavailable"
                )
            else:
                errs: list[str] = []
                for plan in plans:
                    plan_errs, plan_warns = apply_property_schema(plan, schema)
                    errs.extend(plan_errs)
                    report["warnings"].extend(plan_warns)
                if errs:
                    report["valid"] = False
                    report["errors"].extend(errs)
                    report["calls"] = []
                    return reply()
                report["calls"] = region_set_calls(plans, link_plan)
        if report["valid"] and any(
            plan.region and plan.region.get("coordinates_2d") is None for plan in plans
        ):
            regions = await self.get_regions_members()
            if not isinstance(regions, dict) or "error" in regions:
                report["valid"] = False
                report["errors"].append(f"cannot place the regions: {regions}")
                return reply()
            placed = stamp_region_coordinates(plans, regions)
            report["calls"] = region_set_calls(plans, link_plan)
            report["region_coordinates_2d"] = {
                "placed": placed,
                "rule": "one step past the sibling regions, same row",
            }
        if dry_run or not report["valid"]:
            return reply()
        outcome = await execute_region_set(self, plans, link_plan)
        outcome["warnings"] = report["warnings"]
        outcome["sizing"] = report["sizing"]
        return outcome

    async def build_circuit_from_spec(
        self, spec_json: str, dry_run: bool = True, include_calls: bool = False
    ) -> dict[str, Any]:
        """Build a circuit from one JSON spec (see :mod:`feagi_mcp.circuit_spec`).

        A dry run returns errors and warnings in full, plus counts and placement problems.
        The planned call list is included only when ``include_calls`` is true. A real run
        (``dry_run`` false) is unchanged.
        """
        try:
            spec = json.loads(spec_json) if isinstance(spec_json, str) else spec_json
        except json.JSONDecodeError as e:
            return present_dry_run_report(
                {"valid": False, "errors": [f"Invalid JSON: {e}"], "warnings": []},
                [],
                [],
                include_calls=include_calls,
            )
        if isinstance(spec, dict) and "regions" in spec:
            return await self._build_region_set(spec, dry_run, include_calls)
        coders, coder_errors = await self._coders_for_spec(spec)
        report, plan = expand_spec(spec, coders)
        if coder_errors:
            report["valid"] = False
            report["errors"] = [*coder_errors, *report["errors"]]
            report["calls"] = []
        report["dry_run"] = bool(dry_run)

        def reply() -> dict[str, Any]:
            """Compact dry-run reply. Apply (``dry_run`` false and valid) does not use this."""
            calls = report.get("calls")
            planned = calls if isinstance(calls, list) and calls else calls_for(plan)
            return present_dry_run_report(report, [plan], planned, include_calls=include_calls)

        if report["valid"] and any(a["properties"] for a in [*plan.areas, *plan.edits]):
            schema = await self.get_area_parameter_schema()
            if schema is None:
                report["warnings"].append(
                    "area properties were not checked: parameter_schema is unavailable"
                )
            else:
                errs, warns = apply_property_schema(plan, schema)
                report["warnings"].extend(warns)
                if errs:
                    report["valid"] = False
                    report["errors"].extend(errs)
                    report["calls"] = []
                    return reply()
                report["calls"] = calls_for(plan)
        if report["valid"] and plan.region and plan.region.get("coordinates_2d") is None:
            regions = await self.get_regions_members()
            if not isinstance(regions, dict) or "error" in regions:
                report["valid"] = False
                report["errors"].append(f"cannot place the region: {regions}")
                return reply()
            plan.region["coordinates_2d"] = auto_region_2d(
                regions, plan.region.get("parent_region_id")
            )
            report["calls"] = calls_for(plan)
            report["region_coordinates_2d"] = {
                "placed": plan.region["coordinates_2d"],
                "rule": "one step past the sibling regions, same row",
            }
        if dry_run or not report["valid"]:
            return reply()
        outcome = await execute_plan(self, plan)
        outcome["warnings"] = report["warnings"]
        outcome["sizing"] = report["sizing"]
        return outcome

    async def get_network_connection_info(self) -> dict[str, Any]:
        """Get FEAGI's active networking details (GET /v1/network/connection_info).

        Reports the ZMQ/WebSocket hosts, ports, and ready-to-use endpoint URLs that
        agents connect to (registration, sensory, motor, visualization), plus
        ``stream_status`` indicating whether the data streams are live. This is the
        authoritative source for the agent registration endpoint instead of guessing
        ports.
        """
        endpoint = "/v1/network/connection_info"
        try:
            response = await self._client.get(f"{self.base_url}{endpoint}")
        except Exception as e:  # noqa: BLE001 - normalized into a diagnostic payload
            return self._request_exception_payload(endpoint=endpoint, exception=e)
        if response.status_code != 200:
            return self._http_failure_payload(endpoint=endpoint, response=response)
        return _as_json_dict(response.json())

    async def get_runtime_metrics(self, measure_s: float = 0.0) -> dict[str, Any]:
        """Get comprehensive runtime metrics plus a ``burst_timing`` block.

        FEAGI does not report burst duration or missed bursts (see ``BURST_TIMING_GAP``), so
        ``burst_timing.available`` is False. With ``measure_s > 0`` (max 10) the burst counter
        is compared with the wall clock to give the achieved rate and the shortfall.
        """
        try:
            response = await self._client.get(f"{self.base_url}/v1/monitoring/metrics")
            if response.status_code != 200:
                return {"error": f"HTTP {response.status_code}", "message": response.text}
            result = _as_json_dict(response.json())
        except Exception as e:
            logger.error(f"get_runtime_metrics failed: {e}")
            return {"error": str(e)}
        timing: dict[str, Any] = dict(BURST_TIMING_GAP)
        if measure_s and measure_s > 0:
            timing["measured"] = await self._measure_burst_rate(min(float(measure_s), 10.0))
        result["burst_timing"] = timing
        return result

    async def _measure_burst_rate(self, window_s: float) -> dict[str, Any]:
        """Counter delta against the wall clock over ``window_s`` seconds."""
        cfg = await self.get_burst_engine_config()
        interval = cfg.get("burst_interval_seconds")
        c0 = (await self.get_burst_counter()).get("burst_counter")
        t0 = time.monotonic()
        await asyncio.sleep(window_s)
        c1 = (await self.get_burst_counter()).get("burst_counter")
        elapsed_s = time.monotonic() - t0
        if not isinstance(c0, int) or not isinstance(c1, int):
            return {"error": "burst_counter unavailable"}
        if not isinstance(interval, (int, float)) or interval <= 0:
            return {"error": "burst_interval_seconds unavailable"}
        expected = elapsed_s / interval
        return {
            "source": "counter_vs_wallclock",
            "window_s": round(elapsed_s, 3),
            "bursts_elapsed": c1 - c0,
            "expected_bursts": round(expected, 1),
            "achieved_frequency_hz": round((c1 - c0) / elapsed_s, 2),
            "target_frequency_hz": round(1.0 / interval, 2),
            "mean_period_ms": round(elapsed_s / (c1 - c0) * 1000, 3) if c1 > c0 else None,
            "shortfall_bursts": round(max(0.0, expected - (c1 - c0)), 1),
        }

    async def get_cortical_synapse_counts(self, area_id: str) -> dict[str, Any]:
        """Incoming and outgoing synapse counts from ``cortical_area_properties``.

        FEAGI has no per-area count route; the properties record carries the
        connectome's running counters. Those counters can drift after a resize,
        so confirm realized wiring with ``get_voxel_neurons`` or
        ``validate_magnitude_passthrough`` when the numbers look wrong.
        """
        try:
            cid = area_id.strip() if isinstance(area_id, str) else ""
            if not cid:
                return {"error": "area_id must be a non-empty string"}
            area = await self.fetch_cortical_area_properties(cid)
            if not isinstance(area, dict) or area.get("error"):
                return area if isinstance(area, dict) else {"error": "bad_payload"}
            result: dict[str, Any] = {
                "area_id": cid,
                "cortical_name": area.get("cortical_name"),
                "incoming_synapses": area.get("incoming_synapse_count"),
                "outgoing_synapses": area.get("outgoing_synapse_count"),
                "neuron_count": area.get("neuron_count"),
                "source": "cortical_area_properties",
            }
            if not result["incoming_synapses"]:
                # The running counter stays 0 for synapses grown after a restart
                # (verified live: 0 vs 14 listed); the incoming listing is authoritative.
                listing = await self.list_area_synapses(cid, direction="incoming", view="summary")
                count = listing.get("synapse_count") if isinstance(listing, dict) else None
                if isinstance(count, int) and not isinstance(count, bool):
                    result["incoming_synapses"] = count
                    result["incoming_source"] = "synapse_listing"
            return result
        except Exception as e:
            logger.error(f"get_cortical_synapse_counts failed: {e}")
            return {"error": str(e), "area_id": area_id}

    async def get_total_synapse_count(self, include_ipu: bool = False) -> dict[str, Any]:
        """Total incoming synapses summed over areas, from per-area counts.

        Every synapse has exactly one target area, so the incoming sum is the brain
        total. Counts come from ``cortical_area_properties`` (one cheap read per
        area, the same source as ``get_cortical_synapse_counts`` without its
        listing fallback); the full incoming listings are never fetched. IPU areas
        are excluded by default (they receive no wired input).
        """
        try:
            mapping = await self.get_cortical_id_name_mapping()
            if not isinstance(mapping, dict) or mapping.get("error"):
                return mapping if isinstance(mapping, dict) else {"error": "bad_payload"}
            ids = list(mapping)
            skipped: list[str] = []
            if not include_ipu:
                ipu = set(await self.list_ipu_areas())
                skipped = [cid for cid in ids if cid in ipu]
                ids = [cid for cid in ids if cid not in ipu]
            props = await asyncio.gather(*(self.fetch_cortical_area_properties(cid) for cid in ids))
            per_area: dict[str, int] = {}
            errors: dict[str, Any] = {}
            for cid, area in zip(ids, props, strict=True):
                count = area.get("incoming_synapse_count") if isinstance(area, dict) else None
                if isinstance(count, int) and not isinstance(count, bool):
                    per_area[mapping.get(cid) or cid] = count
                else:
                    errors[cid] = (
                        area.get("error", "no incoming_synapse_count")
                        if isinstance(area, dict)
                        else "bad_payload"
                    )
            result: dict[str, Any] = {
                "total_incoming_synapses": sum(per_area.values()),
                "area_count": len(per_area),
                "skipped_ipu_areas": len(skipped),
                "per_area": per_area,
                "source": "cortical_area_properties",
            }
            if errors:
                result["errors"] = errors
            return result
        except Exception as e:
            logger.error(f"get_total_synapse_count failed: {e}")
            return {"error": str(e)}

    async def get_registered_agents(self) -> dict[str, Any]:
        """Get registered agents with names from the capability registry.

        ``GET /v1/agent/list`` returns opaque AgentDescriptor IDs only.
        This joins ``GET /v1/agent/capabilities/all`` so callers see
        ``agent_name`` without a per-id round trip.
        """
        endpoint = "/v1/agent/list"
        try:
            response = await self._client.get(f"{self.base_url}{endpoint}")
            if response.status_code != 200:
                return self._http_failure_payload(endpoint=endpoint, response=response)
            agent_ids_raw = response.json()
            if isinstance(agent_ids_raw, list):
                ids = _as_json_list_str(agent_ids_raw)
            elif isinstance(agent_ids_raw, dict):
                nested_ids = agent_ids_raw.get("agent_ids")
                ids = _as_json_list_str(nested_ids)
            else:
                return {"error": "unexpected_response", "raw": agent_ids_raw}

            capabilities = await self.list_agent_capabilities_all(
                include_device_registrations=False
            )
            agents, capabilities_error = _summarize_registered_agents(ids, capabilities)
            result: dict[str, Any] = {
                "agent_ids": ids,
                "count": len(ids),
                "agents": agents,
            }
            if capabilities_error is not None:
                result["capabilities_error"] = capabilities_error
            return result
        except Exception as e:
            logger.error(f"get_registered_agents failed: {e}")
            return self._request_exception_payload(endpoint=endpoint, exception=e)

    async def get_agent_properties(self, agent_id: str) -> dict[str, Any]:
        """Get properties for a specific agent."""
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/agent/capabilities/all",
                params={"include_device_registrations": "false"},
            )
            if response.status_code == 200:
                all_agents = _as_json_dict(response.json())
                if agent_id in all_agents:
                    raw_agent = all_agents[agent_id]
                    if isinstance(raw_agent, dict):
                        return {
                            "agent_id": agent_id,
                            **cast(dict[str, Any], raw_agent),
                        }
                return {"error": f"Agent {agent_id} not found"}
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"get_agent_properties failed: {e}")
            return {"error": str(e)}

    async def get_agent_device_registrations(self, agent_id: str) -> dict[str, Any]:
        """Get device registrations for an agent.

        For musculoskeletal agents this payload can be over a megabyte.
        Prefer ``get_motor_group_summary`` or ``explain_cortical_area_naming``
        when you only need group titles, channel counts, or why an OPU is named
        ``ungrouped-1``.
        """
        endpoint = "/v1/agent/capabilities/all"
        try:
            response = await self._client.get(
                f"{self.base_url}{endpoint}",
                params={"include_device_registrations": "true"},
            )
            if response.status_code == 200:
                all_agents = _as_json_dict(response.json())
                if agent_id in all_agents:
                    agent_data = all_agents[agent_id]
                    if isinstance(agent_data, dict):
                        caps = agent_data.get("capabilities", {})
                        return {
                            "agent_id": agent_id,
                            "agent_name": agent_data.get("agent_name", "unknown"),
                            "capabilities": caps if isinstance(caps, dict) else {},
                            "device_registrations": collect_device_registrations(agent_data),
                        }
                return {"error": f"Agent {agent_id} not found in capabilities"}
            return self._http_failure_payload(endpoint=endpoint, response=response)
        except Exception as e:
            logger.error(f"get_agent_device_registrations failed: {e}")
            return self._request_exception_payload(endpoint=endpoint, exception=e)

    async def get_motor_group_summary(self, agent_id: str | None = None) -> dict[str, Any]:
        """Compact motor-bundle summary (group titles, counts) without channel dumps.

        Fetches ``/v1/agent/capabilities/all`` once. Pass ``agent_id`` to restrict
        to one embodiment; omit it to summarize every motor-capable agent.
        """
        caps = await self.list_agent_capabilities_all(include_device_registrations=True)
        if "error" in caps and not any(
            isinstance(value, dict) and "agent_name" in value for value in caps.values()
        ):
            return caps

        agents_out: list[dict[str, Any]] = []
        for current_id, agent_data in caps.items():
            if not isinstance(current_id, str) or not isinstance(agent_data, dict):
                continue
            if agent_id is not None and current_id != agent_id:
                continue
            registrations = collect_device_registrations(agent_data)
            groups = summarize_motor_groups_from_registrations(registrations)
            if not groups and agent_id is None:
                continue
            agents_out.append(
                {
                    "agent_id": current_id,
                    "agent_name": agent_data.get("agent_name", "unknown"),
                    "group_count": len(groups),
                    "catch_all_group_count": sum(
                        1 for group in groups if group.get("is_catch_all")
                    ),
                    "groups": groups,
                }
            )
        if agent_id is not None and not agents_out:
            return {"error": f"Agent {agent_id} not found in capabilities"}
        return {
            "agent_id": agent_id,
            "agent_count": len(agents_out),
            "agents": agents_out,
        }

    async def explain_cortical_area_naming(self, cortical_id: str) -> dict[str, Any]:
        """Explain why a live cortical area has its title, without a registration dump.

        Combines connectome inspect, the area record, and a
        compact motor-group summary. Use this instead of
        ``get_agent_device_registrations`` when debugging names like ``ungrouped-1``.
        """
        cid = cortical_id.strip()
        if not cid:
            return {"error": "cortical_id must be non-empty"}
        area = await self.fetch_cortical_area_properties(cid)
        area_record = area if isinstance(area, dict) and "error" not in area else None
        summary = await self.get_motor_group_summary()
        agent_groups: list[dict[str, Any]] = []
        if isinstance(summary, dict) and "error" not in summary:
            for agent_row in summary.get("agents", []):
                if not isinstance(agent_row, dict):
                    continue
                for group in agent_row.get("groups", []):
                    if not isinstance(group, dict):
                        continue
                    agent_groups.append(
                        {
                            "agent_id": agent_row.get("agent_id"),
                            "agent_name": agent_row.get("agent_name"),
                            "group": group,
                        }
                    )
        payload = build_area_naming_explanation(cid, area_record, agent_groups)
        if area_record is None and isinstance(area, dict):
            payload["area_fetch"] = area
        return payload

    async def list_opu_areas(self) -> list[str]:
        """List all OPU cortical area IDs."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/cortical_area/opu")
            if response.status_code == 200:
                return _as_json_list_str(response.json())
            return []
        except Exception as e:
            logger.error(f"list_opu_areas failed: {e}")
            return []

    async def list_opu_areas_with_metadata(self) -> list[dict[str, Any]]:
        """List all OPU areas with semantic metadata about their type and capabilities.

        Prefer :meth:`list_io_areas_compact` for subtype, dimensions, and
        ``dev_count``. This method only recognizes a small static type table.

        Returns:
            List of dictionaries with ID, type, purpose, capabilities, and usage info
        """
        try:
            areas = await self.list_cortical_areas(cortical_type="OPU")
            return enrich_area_list(areas)
        except Exception as e:
            logger.error(f"list_opu_areas_with_metadata failed: {e}")
            return []

    async def list_ipu_areas(self) -> list[str]:
        """List all IPU cortical area IDs."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/cortical_area/ipu")
            if response.status_code == 200:
                return _as_json_list_str(response.json())
            return []
        except Exception as e:
            logger.error(f"list_ipu_areas failed: {e}")
            return []

    async def list_ipu_areas_with_metadata(self) -> list[dict[str, Any]]:
        """List all IPU areas with semantic metadata about their type and capabilities.

        Prefer :meth:`list_io_areas_compact` for subtype, dimensions, and
        ``dev_count``. This method only recognizes a small static type table
        and repeats purpose/capabilities text for every area.

        Returns:
            List of dictionaries with ID, type, purpose, capabilities, and usage info
        """
        try:
            areas = await self.list_cortical_areas(cortical_type="IPU")
            return enrich_area_list(areas)
        except Exception as e:
            logger.error(f"list_ipu_areas_with_metadata failed: {e}")
            return []

    async def list_io_areas_compact(
        self,
        io_kind: str = "both",
        *,
        subtype: str | None = None,
        include_areas: bool = True,
        mismatches_only: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Compact IPU/OPU catalog plus subtype summary (one list fetch).

        Subtype (``ipro``, ``imis``, ``opse``, ...), unit and subunit come from the
        list records, so agents need no per-area call. Flags rows where
        voxel width is not ``per_device_x * dev_count``.
        """
        try:
            areas = await self.list_cortical_areas()
            return build_io_areas_compact_payload(
                areas,
                io_kind=io_kind,
                subtype=subtype,
                include_areas=include_areas,
                mismatches_only=mismatches_only,
                limit=limit,
            )
        except ValueError:
            raise
        except Exception as e:
            logger.error("list_io_areas_compact failed: %s", e)
            return {"error": str(e)}

    async def create_cortical_area(
        self,
        name: str,
        cortical_type: str,
        dimensions: list[int],
        position: list[int],
        neurons_per_voxel: int = 1,
        device_count: int = 1,
        properties: dict[str, Any] | None = None,
        cortical_id: str | None = None,
        group_id: int = 0,
        data_type_configs_by_subunit: dict[str, int] | None = None,
        per_device_dimensions: list[int] | None = None,
        brain_region_id: str | None = None,
        skip_placement_validation: bool = False,
    ) -> dict[str, Any]:
        """Create a new cortical area.

        Args:
            name: Human-readable name (shown in BV; use role/circuit-based names, never
                prefix with ``Mcp``/``MCP`` — see feagi-mcp docs ``Cortical area naming policy``)
            cortical_type: "OPU", "IPU", "CUSTOM", or "MEMORY". MEMORY is sent as
                ``sub_group_id: MEMORY`` because FEAGI's custom-area endpoint uses that
                field, not ``cortical_type``, to make a memory area.
            dimensions: [width, height, depth] in voxels (for CUSTOM/MEMORY only)
            position: [x, y, z] 3D coordinates
            neurons_per_voxel: Number of neurons per voxel (default: 1)
            device_count: Number of devices for IPU/OPU (default: 1)
            properties: Optional additional properties
            brain_region_id: Required for CUSTOM/MEMORY (parent brain region / circuit UUID).
                The parent title must name the circuit function; Autogen Circuit / Untitled
                are rejected. May be omitted if ``properties`` includes ``brain_region_id``.
            skip_placement_validation: If True, skip MCP placement checks (origin exclusion
                and spacing vs existing areas). Use only when necessary.
            cortical_id: For OPU/IPU: type key like "opse", "isvi" (required for OPU/IPU)
            group_id: For OPU/IPU: group identifier 0-255 (default: 0)
            data_type_configs_by_subunit: For OPU/IPU: map of subunit index to config
                e.g. {"0": 256, "1": 256, "2": 256} for 3-subunit servo with absolute+linear
            per_device_dimensions: For OPU/IPU: override per-device dimensions [x,y,z]
                e.g. [1, 1, 32] for single-joint servo with 32-angle resolution
                Total X = per_device_dimensions[0] * device_count

        Returns:
            Created area info with cortical_id(s)
        """
        try:
            if cortical_type in ["OPU", "IPU"]:
                if not cortical_id:
                    return {"error": "cortical_id required for OPU/IPU (e.g. 'opse', 'isvi')"}
                if data_type_configs_by_subunit is None:
                    return {"error": "data_type_configs_by_subunit required for OPU/IPU"}

                request_data = {
                    "cortical_id": cortical_id,
                    "cortical_type": cortical_type,
                    "group_id": group_id,
                    "device_count": device_count,
                    "coordinates_3d": position,
                    "neurons_per_voxel": neurons_per_voxel,
                    "data_type_configs_by_subunit": data_type_configs_by_subunit,
                }
                if per_device_dimensions is not None:
                    request_data["per_device_dimensions"] = per_device_dimensions
                if name.strip():
                    request_data["cortical_name"] = name.strip()

                response = await self._client.post(
                    f"{self.base_url}/v1/cortical_area/cortical_area",
                    json=request_data,
                )
            else:
                request_data = {
                    "cortical_name": name,
                    "cortical_type": cortical_type,
                    "cortical_dimensions": dimensions,
                    "coordinates_3d": position,
                }
                if properties:
                    request_data.update(properties)
                resolved_region = brain_region_id
                if not resolved_region:
                    br = request_data.get("brain_region_id")
                    if isinstance(br, str):
                        resolved_region = br.strip() or None
                if not resolved_region:
                    return {
                        "error": "brain_region_id is required for CUSTOM and MEMORY cortical areas",
                    }
                parent_error = await self._require_functional_parent_circuit(str(resolved_region))
                if parent_error is not None:
                    return {"error": parent_error}
                request_data["brain_region_id"] = resolved_region
                # FEAGI ignores cortical_type on this endpoint. sub_group_id MEMORY is
                # what makes a memory area instead of a custom one.
                if cortical_type.strip().upper() == "MEMORY":
                    request_data["sub_group_id"] = "MEMORY"

                if not skip_placement_validation:
                    if origin_err := check_origin_exclusion(position):
                        return {"error": origin_err}
                    geom = await self.get_cortical_area_geometry()
                    if (
                        isinstance(geom, dict)
                        and "error" not in geom
                        and (sep_err := check_min_separation_to_existing(position, geom))
                    ):
                        return {"error": sep_err}

                response = await self._client.post(
                    f"{self.base_url}/v1/cortical_area/custom_cortical_area",
                    json=request_data,
                )

            if response.status_code == 200:
                result = _as_json_dict(response.json())
                _annotate_requested_placement(result, position)
                neuron_props = {
                    k: v for k, v in (properties or {}).items() if _is_neuron_parameter_key(k)
                }
                if neuron_props:
                    await self._apply_neuron_properties_after_create(result, neuron_props)
                if cortical_type.strip().upper() == "MEMORY":
                    created_id = result.get("cortical_id")
                    record = await self.fetch_cortical_area_properties(str(created_id))
                    if "error" not in record and not is_memory_area(record):
                        return {
                            "error": "memory_area_not_created",
                            "cortical_id": created_id,
                            "message": (
                                "FEAGI did not make this a memory area (cortical_group is "
                                f"{record.get('cortical_group')!r}). Delete it before retrying."
                            ),
                        }
                return result
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"create_cortical_area failed: {e}")
            return {"error": str(e)}

    async def _apply_neuron_properties_after_create(
        self, result: dict[str, Any], neuron_props: dict[str, Any]
    ) -> None:
        """Apply neuron parameters to a just-created area via the update_cortical_area path.

        The create endpoints ignore these fields, so they are sent in a follow-up PUT. The
        result is annotated in place with ``applied_properties`` and ``rejected_properties``.
        """
        created_id = result.get("cortical_id")
        if not isinstance(created_id, str) or not created_id:
            result["applied_properties"] = {}
            result["rejected_properties"] = dict.fromkeys(
                neuron_props, "no cortical_id in create result"
            )
            return
        applied: dict[str, Any] = {}
        rejected: dict[str, Any] = {}
        update_res = await self.update_cortical_area(created_id, dict(neuron_props))
        if isinstance(update_res, dict) and "error" in update_res:
            reason = update_res.get("message") or update_res["error"]
            rejected = dict.fromkeys(neuron_props, reason)
        else:
            applied = dict(neuron_props)
        result["applied_properties"] = applied
        result["rejected_properties"] = rejected

    async def create_io_area_for_unit(
        self,
        name: str,
        subtype: str,
        channels: int,
        depth: int,
        variant: str = "percentage",
        framing: str = "absolute",
        positioning: str = "linear",
        unit_index: int = 0,
        subunit_index: int = 0,
        device_count: int = 1,
        position: list[int] | None = None,
        height: int = 1,
    ) -> dict[str, Any]:
        """Create the IPU/OPU area a sensorimotor unit binds to and return its id.

        FEAGI chooses the id of a new unit area, so it is taken from the create reply (or,
        when the unit already had the area, found in the area list by subtype, unit and
        subunit).

        Args:
            name: Human-readable area name (BV / genome label).
            subtype: 4-char ``cortical_subtype`` (e.g. ``icnt`` count input, ``ocnt`` count
                output); the first char selects input (``i``) vs output (``o``).
            channels: TOTAL x-width of the area (FEAGI sizes it per-device width x
                ``device_count``, so the per-device width sent is ``channels // device_count``;
                ``channels`` must divide evenly).
            depth: Neuron depth / bins (the area's z-extent); must match the coder's bins.
                Value-coded units (Depth Map ``idpt``, Object Segmentation ``iseg``/``oseg``)
                are always 1: their payload is the potential, not a Z index.
            variant: IO configuration variant (default ``percentage`` for the count family).
            framing: ``absolute`` or ``incremental``.
            positioning: ``linear`` or ``fractional``.
            unit_index: Device / group instance index.
            subunit_index: Sub-area index within the unit.
            device_count: Number of devices for the area.
            position: Optional ``[x, y, z]`` request (FEAGI may auto-place; see ``placement``).
            height: Per-device y-extent (default 1). Planar units such as ``iimg``
                ``cartesian_plane`` need the image height here, with ``channels`` the width and
                ``depth`` the colour channels.

        Returns:
            ``{"cortical_id", "cortical_type", "config_flag", "create_result"}`` on success,
            or ``{"error": ...}``. ``name`` goes in the create request; an area the unit
            already had keeps its name.
        """
        sub = subtype.strip()
        if len(sub) != 4 or sub[0] not in ("i", "o"):
            return {
                "error": "invalid_io_unit",
                "message": f"subtype must be 4 chars starting 'i' or 'o'; got '{subtype}'",
            }
        config, config_error = configuration_number(variant, framing, positioning)
        if config is None:
            return {"error": "invalid_io_unit", "message": config_error}

        cortical_type = "IPU" if sub[0] == "i" else "OPU"
        if not isinstance(height, int) or isinstance(height, bool) or height < 1:
            return {"error": "invalid_height", "message": "height must be an int >= 1"}
        if not isinstance(device_count, int) or isinstance(device_count, bool) or device_count < 1:
            return {"error": "invalid_device_count", "message": "device_count must be an int >= 1"}
        if int(channels) % device_count != 0:
            return {
                "error": "invalid_channels",
                "message": (
                    f"channels ({channels}) is the TOTAL area x-width and must divide evenly "
                    f"by device_count ({device_count})"
                ),
            }
        # FEAGI sizes the area as per_device_dimensions[0] * device_count, so the per-device
        # width is the total width divided by the device count (channels stays the area width).
        per_device_dimensions = [int(channels) // device_count, int(height), int(depth)]
        create_result = await self.create_cortical_area(
            name=name,
            cortical_type=cortical_type,
            dimensions=per_device_dimensions,
            position=position if position is not None else [50, 0, 0],
            device_count=int(device_count),
            cortical_id=sub,
            group_id=int(unit_index),
            data_type_configs_by_subunit={str(int(subunit_index)): config},
            per_device_dimensions=per_device_dimensions,
        )
        if isinstance(create_result, dict) and "error" in create_result:
            return {"error": "create_failed", "create_result": create_result}

        made = create_result.get("areas")
        made = [a for a in made if isinstance(a, dict)] if isinstance(made, list) else []
        if made:
            create_result["areas"] = [
                {k: a.get(k) for k in ("cortical_id", "cortical_name", "unit_id", "subunit_id")}
                for a in made
            ]
        assigned = next(
            (a.get("cortical_id") for a in made if a.get("subunit_id") == int(subunit_index)),
            None,
        )
        if assigned is None:
            # The unit already had this area (or it was only resized): the reply omits it.
            listed = await self.list_cortical_areas(cortical_type=cortical_type)
            assigned = next(
                (
                    a.get("cortical_id")
                    for a in listed
                    if a.get("cortical_subtype") == sub
                    and a.get("unit_id") == int(unit_index)
                    and a.get("subunit_id") == int(subunit_index)
                ),
                None,
            )
        if not assigned:
            return {"error": "area_not_found_after_create", "create_result": create_result}
        return {
            "cortical_id": assigned,
            "cortical_type": cortical_type,
            "config_flag": config,
            "create_result": create_result,
        }

    async def probe_area_response(
        self,
        stimulus_area: str,
        stimulus_voxels: list[list[int]],
        observe_area: str,
        settle_ms: int = 400,
        observe_window_ms: int = 500,
        lifetime_neuron_cap: int = 64,
        expected_voxels: list[list[int]] | None = None,
    ) -> dict[str, Any]:
        """Force-fire one area and measure whether a downstream area responds.

        Counts the observed area's spikes (``firing_statistics.total_spikes`` from the
        activity endpoint) in a before window and an after window of ``observe_window_ms``
        around the stimulus: the before window ends right before the stimulus, the after
        window starts ``settle_ms`` after it. ``responded`` is
        ``spikes_after - spikes_before >= 1``, so an already-firing or latched area is judged by
        the change in its spike count, not by a saturated counter. When ``expected_voxels`` is
        given and the activity payload carries per-voxel counts
        (``firing_statistics.voxel_spike_counts`` keyed ``"x,y,z"``), only those voxels are
        counted; otherwise the area total is used (``counted_over`` says which).

        Caveats: the spike counts are a sampled fire-queue view (about 30 Hz), the two windows are
        not simultaneous, and unrelated activity that raises the area's rate between the windows
        still reads as a response. For a busy area compare ``spikes_before`` and ``spikes_after``
        yourself, or repeat with and without the stimulus. The old signal (increase of the area's
        max consecutive-fire counter) is kept as ``delta_max_consecutive_fire_count`` and does
        not move when the area is already firing.

        Args:
            stimulus_area: Cortical id to force-fire (e.g. the source IPU).
            stimulus_voxels: Non-empty list of ``[x, y, z]`` voxels to fire in ``stimulus_area``.
            observe_area: Cortical id to watch for a response (e.g. the destination OPU).
            settle_ms: Wall-clock wait between stimulus and the after-window (propagation time).
            observe_window_ms: Sample window for each activity read.
            lifetime_neuron_cap: Max neurons inspected for lifetime stats per sample.
            expected_voxels: Optional ``[x, y, z]`` voxels of the observed area expected to fire.

        Returns:
            ``{"responded": bool|None, "spikes_before", "spikes_after", "counted_over",
            "delta_max_consecutive_fire_count", "before", "after", "stimulation", ...}``; on a
            stimulation failure, ``{"error": "stimulation_failed", "stimulation": ...}``.
        """
        if not isinstance(stimulus_voxels, list) or not stimulus_voxels:
            return {"error": "stimulus_voxels must be a non-empty list of [x, y, z]"}

        def _max_fire(activity: dict[str, Any]) -> int | None:
            stats = activity.get("lifetime_stats")
            if isinstance(stats, dict) and "max_consecutive_fire_count" in stats:
                value = stats.get("max_consecutive_fire_count")
                if isinstance(value, (int, float)):
                    return int(value)
            return None

        wanted: set[str] | None = None
        if expected_voxels:
            wanted = {",".join(str(int(c)) for c in v) for v in expected_voxels}

        def _spikes(activity: dict[str, Any]) -> tuple[int | None, str]:
            stats = activity.get("firing_statistics")
            if not isinstance(stats, dict):
                return None, "total"
            per_voxel = stats.get("voxel_spike_counts")
            if wanted is not None and isinstance(per_voxel, dict):
                return sum(int(per_voxel.get(k, 0) or 0) for k in wanted), "expected_voxels"
            total = stats.get("total_spikes")
            if isinstance(total, (int, float)) and not isinstance(total, bool):
                return int(total), "total"
            return None, "total"

        before = await self.monitor_activity(
            observe_area,
            duration_ms=observe_window_ms,
            include_lifetime_stats=True,
            lifetime_neuron_cap=lifetime_neuron_cap,
        )
        stimulation = await self.stimulate_area_batch(stimulus_area, stimulus_voxels)
        if not (isinstance(stimulation, dict) and stimulation.get("success")):
            return {"error": "stimulation_failed", "stimulation": stimulation}

        await asyncio.sleep(settle_ms / 1000.0)
        after = await self.monitor_activity(
            observe_area,
            duration_ms=observe_window_ms,
            include_lifetime_stats=True,
            lifetime_neuron_cap=lifetime_neuron_cap,
        )

        spikes_before, basis_before = _spikes(before)
        spikes_after, basis_after = _spikes(after)
        responded: bool | None = None
        if spikes_before is not None and spikes_after is not None:
            responded = spikes_after - spikes_before >= 1
        counted_over = basis_after if basis_before == basis_after else "total"

        before_max = _max_fire(before)
        after_max = _max_fire(after)
        delta = None if before_max is None or after_max is None else after_max - before_max

        return {
            "stimulus_area": stimulus_area,
            "observe_area": observe_area,
            "stimulus_voxels": stimulus_voxels,
            "responded": responded,
            "spikes_before": spikes_before,
            "spikes_after": spikes_after,
            "counted_over": counted_over,
            "delta_max_consecutive_fire_count": delta,
            "stimulation": stimulation,
            "before": before,
            "after": after,
            "note": (
                "responded = spikes_after - spikes_before >= 1 over two windows of the "
                "observed area; unrelated activity between windows also counts. None means "
                "spike counts were unavailable. delta_max_consecutive_fire_count is the old, "
                "secondary signal and does not move when the area is already firing."
            ),
        }

    async def update_cortical_area(
        self, cortical_id: str, updates: dict[str, Any]
    ) -> dict[str, Any]:
        """Update properties of an existing cortical area.

        Pass optional ``rate_modulated_leak`` (dict) to enable or change intrinsic
        firing-rate homeostasis for dense custom areas (same key as the REST/Brain
        Visualizer PUT body). Omitted fields keep prior behavior.
        """
        for key in ("neuron_excitability", "excitability"):
            value = updates.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if not 0.0 <= float(value) <= 1.0:
                return {
                    "error": "invalid_excitability",
                    "message": (
                        f"{key} is the fraction of bursts a neuron above threshold fires, "
                        f"0..=1 (1 = always); got {value}. Use 0.25 for 25%, not 25."
                    ),
                }
        if "memory_neuron_cap" in updates:
            cap = updates["memory_neuron_cap"]
            if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
                return {
                    "error": "invalid_memory_neuron_cap",
                    "message": (
                        "memory_neuron_cap is the most memory neurons this area may hold, "
                        f"an integer >= 0 (0 = no per-area cap); got {cap!r}."
                    ),
                }
        if "ltm_eviction" in updates:
            policy = updates["ltm_eviction"]
            if not isinstance(policy, str) or policy.strip().lower() not in ("lru", "none"):
                return {
                    "error": "invalid_ltm_eviction",
                    "message": f"ltm_eviction must be 'lru' or 'none'; got {policy!r}.",
                }
            updates = {**updates, "ltm_eviction": policy.strip().lower()}
        if "replay_trigger" in updates:
            trigger = updates["replay_trigger"]
            if not isinstance(trigger, str) or trigger.strip().lower() not in (
                "any_fire",
                "recall_only",
            ):
                return {
                    "error": "invalid_replay_trigger",
                    "message": (
                        f"replay_trigger must be 'any_fire' or 'recall_only'; got {trigger!r}."
                    ),
                }
            updates = {**updates, "replay_trigger": trigger.strip().lower()}
        updates, burst_problem = _map_burst_engine_update(updates)
        if burst_problem is not None:
            return burst_problem
        try:
            request_data = {"cortical_id": cortical_id}
            request_data.update(updates)

            response = await self._client.put(
                f"{self.base_url}/v1/cortical_area/cortical_area",
                json=request_data,
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"update_cortical_area failed: {e}")
            return {"error": str(e)}

    async def delete_cortical_area(self, cortical_id: str) -> dict[str, Any]:
        """Delete a cortical area."""
        try:
            response = await self._client.request(
                "DELETE",
                f"{self.base_url}/v1/cortical_area/cortical_area",
                json={"cortical_id": cortical_id},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"delete_cortical_area failed: {e}")
            return {"error": str(e)}

    async def _resolve_area_refs(self, *refs: str) -> tuple[list[str], str | None]:
        """Turn area ids or display names into cortical ids.

        A ref that is a known id stays as is; otherwise an exact, unique display-name match
        becomes its id. An ambiguous name returns an error naming the candidates. When the
        id/name list cannot be read, or nothing matches, the ref is kept unchanged so FEAGI
        reports the problem itself.
        """
        mapping = await self.get_cortical_id_name_mapping()
        if not isinstance(mapping, dict) or "error" in mapping:
            return list(refs), None
        resolved: list[str] = []
        for ref in refs:
            if ref in mapping:
                resolved.append(ref)
                continue
            hits = [
                cid
                for cid, name in mapping.items()
                if isinstance(name, str) and name.strip() == ref
            ]
            if len(hits) > 1:
                matches = ", ".join(hits)
                error = f"area name '{ref}' matches {len(hits)} areas ({matches}); use an id"
                return list(refs), error
            resolved.append(hits[0] if hits else ref)
        return resolved, None

    async def _resolve_known_areas(self, *refs: str) -> tuple[list[str], str | None]:
        """Like :meth:`_resolve_area_refs`, but an unknown ref is an error.

        ``manual_stimulation`` and the fire queue are keyed by cortical id only; a display
        name posted to them matches nothing and fails silently. When the id/name list cannot
        be read the refs are kept unchanged.
        """
        if all(_looks_like_cortical_id(r) for r in refs):
            return list(refs), None  # ids need no lookup (keeps plain stimulation to one post)
        ids, problem = await self._resolve_area_refs(*refs)
        if problem:
            return ids, problem
        mapping = await self.get_cortical_id_name_mapping()
        if isinstance(mapping, dict) and "error" not in mapping:
            unknown = [r for r, i in zip(refs, ids, strict=True) if i not in mapping]
            if unknown:
                return ids, f"unknown cortical area(s) {unknown}: pass an area id or its exact name"
        return ids, None

    async def get_cortical_mapping(self, src_area: str, dst_area: str) -> dict[str, Any]:
        """Get stored mapping rules from the source area properties record.

        Reads ``cortical_mapping_dst`` on the source area. Avoids
        ``POST /v1/cortical_mapping/mapping_properties``, which 400s when a
        stored non-plastic rule omits ``plasticity_constant``. ``src_area`` and
        ``dst_area`` may be cortical ids or display names.
        """
        try:
            src = src_area.strip() if isinstance(src_area, str) else ""
            dst = dst_area.strip() if isinstance(dst_area, str) else ""
            if not src or not dst:
                return {"error": "src_area and dst_area must be non-empty strings"}
            (src_id, dst_id), problem = await self._resolve_area_refs(src, dst)
            if problem:
                return {"error": problem}
            area = await self.fetch_cortical_area_properties(src_id)
            if not isinstance(area, dict) or area.get("error"):
                return area if isinstance(area, dict) else {"error": "bad_payload"}
            rules = mapping_rules_from_area_record(area, dst_id)
            return {
                "src_area": src,
                "dst_area": dst,
                "src_id": src_id,
                "dst_id": dst_id,
                "src_name": area.get("cortical_name"),
                "rule_count": len(rules),
                "rules": rules,
                "source": "cortical_area_properties",
            }
        except Exception as e:
            logger.error(f"get_cortical_mapping failed: {e}")
            return {"error": str(e)}

    async def validate_magnitude_passthrough(
        self, src_area: str, dst_area: str, class_count: int | None = None
    ) -> dict[str, Any]:
        """Check that graded magnitudes in ``src_area`` reach ``dst_area`` unchanged.

        One batch properties call plus one voxel sample per side at the far
        shared corner. See :mod:`feagi_mcp.io_passthrough` for the checks.
        With ``class_count`` the value is a class id: any scaling is fatal and the
        destination threshold must admit class 0 (``1 / class_count``).
        """
        src = src_area.strip() if isinstance(src_area, str) else ""
        dst = dst_area.strip() if isinstance(dst_area, str) else ""
        if not src or not dst:
            return {"error": "src_area and dst_area must be non-empty strings"}
        if class_count is not None and class_count_error(class_count):
            return {"error": "invalid_input", "message": class_count_error(class_count)}
        records = await self.fetch_multi_cortical_area_properties([src, dst])
        if not isinstance(records, dict) or records.get("error"):
            return records if isinstance(records, dict) else {"error": "bad_payload"}
        src_record = records.get(src)
        dst_record = records.get(dst)
        missing = [cid for cid, rec in ((src, src_record), (dst, dst_record)) if not rec]
        if missing or not isinstance(src_record, dict) or not isinstance(dst_record, dict):
            return {"error": "cortical_area_not_found", "missing": missing}
        x, y, z = edge_voxel(src_record, dst_record)
        src_voxel, dst_voxel = await asyncio.gather(
            self.get_voxel_neurons(src, x, y, z),
            self.get_voxel_neurons(dst, x, y, z),
        )
        report = evaluate_magnitude_passthrough(
            src, dst, src_record, dst_record, src_voxel, dst_voxel
        )
        for side, voxel in (("src_voxel", src_voxel), ("dst_voxel", dst_voxel)):
            if isinstance(voxel, dict) and voxel.get("error"):
                report[f"{side}_error"] = voxel
        if class_count is not None:
            threshold_finding = destination_threshold_finding(dst_record, dst, class_count)
            if threshold_finding is not None:
                report["findings"] = [
                    f
                    for f in report.get("findings", [])
                    if f.get("code") != "output_threshold_gates_magnitude"
                ] + [threshold_finding]
            report = escalate_for_exact_values(report, class_count)
        return report

    async def wire_value_passthrough(
        self,
        src_area: str,
        dst_area: str,
        class_count: int | None = None,
        value_levels: int | None = None,
    ) -> dict[str, Any]:
        """Wire a value-coded plane 1:1 so each voxel's potential reaches ``dst_area`` exactly.

        Sets the source to forward its firing-time potential, sets the destination to fire
        on the smallest value with no leak/accumulation/refractory, writes a projector
        mapping with weight 1, then runs the passthrough validator. Exactly one of
        ``class_count`` (class maps) or ``value_levels`` (depth planes) is required.
        """
        src = src_area.strip() if isinstance(src_area, str) else ""
        dst = dst_area.strip() if isinstance(dst_area, str) else ""
        if not src or not dst:
            return {"error": "src_area and dst_area must be non-empty strings"}
        if (class_count is None) == (value_levels is None):
            return {
                "error": "invalid_input",
                "message": (
                    "pass exactly one of class_count (class map) or value_levels (depth plane)"
                ),
            }
        try:
            threshold = passthrough_threshold(class_count, value_levels)
        except ValueError as e:
            return {"error": "invalid_input", "message": str(e)}
        records = await self.fetch_multi_cortical_area_properties([src, dst])
        if not isinstance(records, dict) or records.get("error"):
            return records if isinstance(records, dict) else {"error": "bad_payload"}
        missing = [cid for cid in (src, dst) if not isinstance(records.get(cid), dict)]
        if missing:
            return {"error": "cortical_area_not_found", "missing": missing}
        src_dims = list(records[src].get("cortical_dimensions") or [])
        dst_dims = list(records[dst].get("cortical_dimensions") or [])
        if src_dims != dst_dims:
            return {
                "error": "dimension_mismatch",
                "message": (
                    f"1:1 value passthrough needs equal shapes; source {src_dims}, "
                    f"destination {dst_dims}"
                ),
            }
        steps: dict[str, Any] = {}
        steps["source"] = await self.update_cortical_area(src, value_source_updates())
        steps["destination"] = await self.update_cortical_area(
            dst, value_destination_updates(threshold)
        )
        steps["mapping"] = await self.update_cortical_mapping(src, dst, [identity_projector_rule()])
        failed = {k: v for k, v in steps.items() if isinstance(v, dict) and v.get("error")}
        if failed:
            return {"error": "wiring_failed", "failed_steps": failed}
        validation = await self.validate_magnitude_passthrough(src, dst, class_count)
        return {
            "src_area": src,
            "dst_area": dst,
            "destination_threshold": threshold,
            "morphology_id": PROJECTOR_MORPHOLOGY,
            "note": (
                "neuron_mp_driven_psp and neuron_psp_uniform_distribution are area-wide on the "
                "source; they also apply to its other outgoing mappings."
            ),
            "validation": validation,
        }

    async def expand_value_to_bins(
        self,
        src_area: str,
        levels: int,
        name: str,
        brain_region_id: str,
        position: list[int],
        value_max: float = 1.0,
        src_range: list[int] | None = None,
        value_min: float = 0.0,
        coding: str = "thermometer",
    ) -> dict[str, Any]:
        """Build a ``W x H x levels`` bin area from a one-layer value plane.

        Bins span ``[value_min, value_max]``: bin ``z`` fires when the value is at least
        ``value_min + (z + 0.5) * (value_max - value_min) / levels`` (cumulative /
        thermometer code). ``src_range`` ``[first, last]`` bins only that inclusive x slice of
        a wide plane (the bin area is then ``last - first + 1`` wide). ``coding="one_hot"``
        adds a second area, ``OneHot[z] = Thermo[z] - Thermo[z + 1]``, wired as the skill's
        two-area pattern (no in-area chain). Use this where downstream areas must learn from
        depth ranges or class identity by neuron, not by potential.
        """
        src = src_area.strip() if isinstance(src_area, str) else ""
        if not src:
            return {"error": "src_area must be a non-empty string"}
        if coding not in ("thermometer", "one_hot"):
            return {
                "error": "invalid_input",
                "message": "coding must be 'thermometer' or 'one_hot'",
            }
        try:
            geometry = bins_geometry(levels, value_max, value_min)
        except ValueError as e:
            return {"error": "invalid_input", "message": str(e)}
        record = await self.fetch_cortical_area_properties(src)
        if not isinstance(record, dict) or record.get("error"):
            return record if isinstance(record, dict) else {"error": "bad_payload"}
        dims = list(record.get("cortical_dimensions") or [])
        if len(dims) != 3 or int(dims[2]) != 1:
            return {
                "error": "not_a_value_plane",
                "message": f"Source must be W x H x 1; got {dims}",
            }
        width = int(dims[0])
        bins_width = width
        slice_rows: list[list[Any]] | None = None
        if src_range is not None:
            checked = validate_src_range(src_range, width)
            if isinstance(checked, str):
                return {"error": "invalid_input", "message": checked}
            first, last = checked
            bins_width = last - first + 1
            slice_rows = slice_pattern_row(first, last)
        bins_dims = [bins_width, int(dims[1]), int(levels)]
        created = await self.create_cortical_area(
            name=name,
            cortical_type="CUSTOM",
            dimensions=bins_dims,
            position=position,
            brain_region_id=brain_region_id,
        )
        if not isinstance(created, dict) or created.get("error"):
            return {"error": "create_failed", "create_result": created}
        bins_id = created.get("cortical_id")
        if not isinstance(bins_id, str) or not bins_id:
            return {"error": "create_failed", "create_result": created}
        dst_updates = value_destination_updates(geometry["base_threshold"])
        dst_updates["neuron_fire_threshold_increment"] = [
            0.0,
            0.0,
            geometry["threshold_increment_z"],
        ]
        if coding == "one_hot":
            # Each bin neuron feeds two synapses (same bin, bin below): keep its PSP undivided.
            dst_updates["neuron_mp_driven_psp"] = False
            dst_updates["neuron_psp_uniform_distribution"] = True
        rule = identity_projector_rule()
        slice_morphology: dict[str, Any] | None = None
        if slice_rows is not None:
            morph_name = f"{name}_slice_{slice_rows[0][0]}".replace("..", "_to_").replace(" ", "_")
            slice_morphology = await self.create_morphology(
                morph_name, "patterns", {"patterns": [slice_rows]}
            )
            if (
                isinstance(slice_morphology, dict)
                and slice_morphology.get("error")
                and not _is_already_exists_error(slice_morphology)
            ):
                return {
                    "error": "create_morphology_failed",
                    "bins_area": bins_id,
                    "morphology_create": slice_morphology,
                }
            rule = {**rule, "morphology_id": morph_name}
        steps: dict[str, Any] = {
            "source": await self.update_cortical_area(src, value_source_updates()),
            "bins": await self.update_cortical_area(bins_id, dst_updates),
            "mapping": await self.update_cortical_mapping(src, bins_id, [rule]),
        }
        one_hot_id: str | None = None
        if coding == "one_hot":
            one_hot = await self._build_one_hot_stage(
                bins_id, f"{name}_OneHot", bins_dims, brain_region_id, position
            )
            steps.update(one_hot["steps"])
            one_hot_id = one_hot.get("one_hot_area")
            if one_hot.get("error"):
                steps["one_hot"] = {"error": one_hot["error"], "detail": one_hot.get("detail")}
        failed = {k: v for k, v in steps.items() if isinstance(v, dict) and v.get("error")}
        result: dict[str, Any] = {
            "src_area": src,
            "bins_area": bins_id,
            "levels": levels,
            "value_min": value_min,
            "value_max": value_max,
            "bins_dimensions": bins_dims,
            **geometry,
            "coding": (
                "cumulative: a value in level k fires bins 0..k-1"
                if coding == "thermometer"
                else (
                    "one_hot: bins_area is the thermometer stage; one_hot_area fires only "
                    "bin k for a value in level k (OneHot[z] = Thermo[z] - Thermo[z+1])"
                )
            ),
            "note": (
                "Source neuron_mp_driven_psp and neuron_psp_uniform_distribution are area-wide; "
                "uniform PSP stops the column fan-out from dividing the value."
            ),
        }
        if src_range is not None:
            result["src_range"] = list(src_range)
            result["bins_width"] = bins_width
        if one_hot_id:
            result["one_hot_area"] = one_hot_id
            result["verify"] = (
                "unverified live: hold a known value and confirm exactly one bin per position "
                "fires on every burst (record_spikes)"
            )
        if failed:
            result["error"] = "wiring_failed"
            result["failed_steps"] = failed
        return result

    async def _build_one_hot_stage(
        self,
        thermo_id: str,
        name: str,
        dims: list[int],
        brain_region_id: str,
        position: list[int],
    ) -> dict[str, Any]:
        """Create the OneHot area and the two Thermo -> OneHot rules (+1 same bin, -1 bin below).

        ``OneHot[z] = Thermo[z] - Thermo[z + 1]``: both mappings use the same axonal delay, so
        exactly the topmost firing bin survives. Rules are ``[*,*,*]->[?,?,?]`` (+1) and
        ``[*,*,*]->[?,?,?-1]`` (-1); there is no chain inside either area.
        """
        steps: dict[str, Any] = {}
        pos = list(position) if len(position) == 3 else [0, 0, 0]
        created = await self.create_cortical_area(
            name=name,
            cortical_type="CUSTOM",
            dimensions=dims,
            position=[pos[0], pos[1], pos[2] + int(dims[2]) + 2],
            brain_region_id=brain_region_id,
        )
        one_hot_id = created.get("cortical_id") if isinstance(created, dict) else None
        if not isinstance(one_hot_id, str) or not one_hot_id:
            return {"error": "create_failed", "detail": created, "steps": steps}
        thermo = await self.fetch_cortical_area_properties(thermo_id)
        psp_raw = thermo.get("neuron_post_synaptic_potential") if isinstance(thermo, dict) else None
        psp = float(psp_raw) if isinstance(psp_raw, (int, float)) and psp_raw > 0 else 1.0
        steps["one_hot_area"] = await self.update_cortical_area(
            one_hot_id, value_destination_updates(psp * THRESHOLD_LEVEL_FRACTION)
        )
        rules: list[dict[str, Any]] = []
        for morph_name, row, multiplier in (
            ("one_hot_same_bin", ONE_HOT_SAME_ROW, 1),
            ("one_hot_bin_below", ONE_HOT_BELOW_ROW, -1),
        ):
            made = await self.create_morphology(morph_name, "patterns", {"patterns": [row]})
            if isinstance(made, dict) and made.get("error") and not _is_already_exists_error(made):
                steps[f"morphology_{morph_name}"] = made
                return {"error": "create_morphology_failed", "detail": made, "steps": steps}
            rules.append(
                {
                    "morphology_id": morph_name,
                    "morphology_scalar": [1, 1, 1],
                    "postSynapticCurrent_multiplier": multiplier,
                    "plasticity_flag": False,
                    "synaptic_delay_bursts": 1,
                }
            )
        steps["one_hot_mapping"] = await self.update_cortical_mapping(thermo_id, one_hot_id, rules)
        return {"one_hot_area": one_hot_id, "steps": steps}

    async def decode_class_map(
        self, area_id: str, class_count: int, max_pixels: int = 200
    ) -> dict[str, Any]:
        """Decode the last burst of a one-layer class map into class ids.

        One fire-queue read; decoding is local. Works for classifier twins, the
        segmentation OPU, and the mask IPU.
        """
        area = area_id.strip() if isinstance(area_id, str) else ""
        if not area:
            return {"error": "area_id must be a non-empty string"}
        if class_count_error(class_count):
            return {"error": "invalid_input", "message": class_count_error(class_count)}
        cap = max(0, min(int(max_pixels), 5000))
        fire_queue = await self.get_fire_queue_detailed()
        if not isinstance(fire_queue, dict) or fire_queue.get("error"):
            return fire_queue if isinstance(fire_queue, dict) else {"error": "bad_payload"}
        return decode_fire_queue_classes(fire_queue, area, class_count, cap)

    async def create_classifier(
        self,
        name: str,
        brain_region_id: str,
        coordinates_3d: list[int],
    ) -> dict[str, Any]:
        """Create a classifier assembly (``POST /v1/cortical_area/classifier``).

        The body is name, parent region, and coordinates. Inputs are mappings.
        """
        cleaned_name = (name or "").strip()
        region = (brain_region_id or "").strip()
        if not cleaned_name or not region:
            return {"error": "invalid_input", "message": "name and brain_region_id are required"}
        if not isinstance(coordinates_3d, list) or len(coordinates_3d) != 3:
            return {"error": "invalid_input", "message": "coordinates_3d must be [x, y, z]"}
        body = {
            "name": cleaned_name,
            "brain_region_id": region,
            "coordinates_3d": coordinates_3d,
        }
        return await self._classifier_request("POST", "/v1/cortical_area/classifier", body)

    async def update_classifier(
        self, classifier_id: str, updates: dict[str, Any]
    ) -> dict[str, Any]:
        """Update a classifier (``PUT /v1/cortical_area/classifier/{id}``)."""
        cleaned = (classifier_id or "").strip()
        if not cleaned:
            return {"error": "invalid_input", "message": "classifier_id is required"}
        removed = {
            "training_mode",
            "kernel_area_id",
            "class_area_id",
            "mask_area_id",
            "kernel_size",
            "class_count",
        }
        if isinstance(updates, dict) and removed.intersection(updates):
            return {
                "error": "invalid_input",
                "message": "Classifier inputs are classifier_sample and classifier_class mappings",
            }
        return await self._classifier_request(
            "PUT", f"/v1/cortical_area/classifier/{_path_id(cleaned)}", updates
        )

    async def _classifier_request(
        self, method: str, path: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            response = await self._client.request(method, f"{self.base_url}{path}", json=body)
        except Exception as e:
            logger.error("classifier %s %s failed: %s", method, path, e)
            return {"error": str(e)}
        if response.status_code != 200:
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        return _as_json_dict(response.json())

    async def measure_audio_io_disparity(
        self,
        src_area: str,
        dst_area: str,
        duration_s: float = 2.0,
    ) -> dict[str, Any]:
        """Compare live audio input columns with the output columns they produce.

        Polls the sensor and motor taps for ``duration_s`` (clamped to 0.2..8 s)
        and keeps one frame per burst. See :mod:`feagi_mcp.audio_io_disparity`.
        """
        src = src_area.strip() if isinstance(src_area, str) else ""
        dst = dst_area.strip() if isinstance(dst_area, str) else ""
        if not src or not dst:
            return {"error": "src_area and dst_area must be non-empty strings"}
        window_s = min(8.0, max(0.2, float(duration_s)))
        src_frames: dict[int, dict[int, tuple[float, int]]] = {}
        dst_frames: dict[int, dict[int, tuple[float, int]]] = {}
        src_merged = 0
        dst_merged = 0
        polls = 0
        deadline = time.monotonic() + window_s
        while time.monotonic() < deadline:
            sensor, motor = await asyncio.gather(
                self._audio_snapshot("/v1/input/sensor_snapshot/last", src),
                self._audio_snapshot("/v1/output/motor_snapshot/last", dst),
            )
            polls += 1
            if isinstance(sensor, dict) and sensor.get("error"):
                return sensor
            if isinstance(motor, dict) and motor.get("error"):
                return motor
            src_frame, src_extra = take_audio_frame(sensor, src)
            dst_frame, dst_extra = take_audio_frame(motor, dst)
            if src_frame is not None:
                burst = int(sensor["burst_num"])
                if burst not in src_frames:
                    src_merged += src_extra
                src_frames[burst] = src_frame
            if dst_frame is not None:
                burst = int(motor["burst_num"])
                if burst not in dst_frames:
                    dst_merged += dst_extra
                dst_frames[burst] = dst_frame
        report = measure_frame_disparity(
            src_frames,
            dst_frames,
            src_merged_columns=src_merged,
            dst_merged_columns=dst_merged,
        )
        report["src_area"] = src
        report["dst_area"] = dst
        report["polls"] = polls
        report["duration_s"] = window_s
        return report

    async def _audio_snapshot(self, path: str, cortical_id: str) -> dict[str, Any]:
        """Raw sensor or motor tap, including voxel samples."""
        try:
            response = await self._client.get(
                f"{self.base_url}{path}",
                params={"cortical_id": cortical_id},
            )
        except Exception as e:
            logger.error("audio snapshot %s failed: %s", path, e)
            return {"error": str(e)}
        if response.status_code != 200:
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        payload = response.json()
        return payload if isinstance(payload, dict) else {"error": "bad_payload"}

    async def update_cortical_mapping(
        self, src_area: str, dst_area: str, mapping_rules: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Create or update connections between two cortical areas.

        The rule's multiplier key is ``postSynapticCurrent_multiplier``; the legacy alias
        ``psc_multiplier`` is rewritten to it before sending.
        """
        try:
            mapping_rules = [_normalize_mapping_rule(r) for r in mapping_rules]
            response = await self._client.put(
                f"{self.base_url}/v1/cortical_mapping/mapping_properties",
                json={
                    "src_cortical_area": src_area,
                    "dst_cortical_area": dst_area,
                    "mapping_string": mapping_rules,
                },
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"update_cortical_mapping failed: {e}")
            return {"error": str(e)}

    async def delete_cortical_mapping(self, src_area: str, dst_area: str) -> dict[str, Any]:
        """Delete connections between two cortical areas (ids or exact display names)."""
        try:
            (src_id, dst_id), problem = await self._resolve_known_areas(
                src_area.strip() if isinstance(src_area, str) else "",
                dst_area.strip() if isinstance(dst_area, str) else "",
            )
            if problem:
                return {"error": problem}
            response = await self._client.delete(
                f"{self.base_url}/v1/cortical_mapping/mapping",
                params={"src_cortical_area": src_id, "dst_cortical_area": dst_id},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error(f"delete_cortical_mapping failed: {e}")
            return {"error": str(e)}

    async def get_memory_twin_diagnostic(self, src_area: str, dst_area: str) -> dict[str, Any]:
        """Explain memory-twin eligibility and status for a mapping pair.

        Calls ``GET /v1/cortical_mapping/twin_diagnostic`` and returns a compact
        reasoned payload indicating whether a twin is expected/present and why.
        """
        src = (src_area or "").strip()
        dst = (dst_area or "").strip()
        if not src or not dst:
            return {
                "error": "invalid_input",
                "message": "src_area and dst_area are required",
            }
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/cortical_mapping/twin_diagnostic",
                params={"src_cortical_area": src, "dst_cortical_area": dst},
            )
            if response.status_code == 200:
                payload = response.json()
                if isinstance(payload, dict):
                    return cast(dict[str, Any], payload)
                return {
                    "error": "invalid_payload",
                    "message": "Expected JSON object from twin_diagnostic endpoint",
                    "payload_type": type(payload).__name__,
                }
            return {"error": f"HTTP {response.status_code}", "message": response.text}
        except Exception as e:
            logger.error("get_memory_twin_diagnostic failed: %s", e)
            return {"error": str(e)}

    async def get_mapping_plasticity_diagnostics(
        self,
        src_area: str,
        dst_area: str,
        sample_limit: int = 20,
        weight_cap: float | None = None,
    ) -> dict[str, Any]:
        """Diagnose live plasticity state for one source->destination mapping pair.

        ``weight_cap`` (optional) adds ``weight_stats.at_cap_count``: matched synapses
        whose weight is at or above it, counted over all matched synapses (not the sample).

        Combines mapping rules with realized synapse inspection and weight statistics
        filtered to likely edges from ``src_area`` into ``dst_area``.
        """
        src = (src_area or "").strip()
        dst = (dst_area or "").strip()
        if not src or not dst:
            return {
                "error": "invalid_input",
                "message": "src_area and dst_area are required",
            }
        limit = max(1, min(int(sample_limit), 200))

        (
            mapping_res,
            syn_res,
            dst_incoming_res,
            dst_area_properties,
            src_area_properties,
        ) = await asyncio.gather(
            self.get_cortical_mapping(src, dst),
            self.list_area_synapses(src, direction="outgoing", all_edges=True),
            self.list_area_synapses(dst, direction="incoming", all_edges=True),
            self.fetch_cortical_area_properties(dst),
            self.fetch_cortical_area_properties(src),
        )

        def _is_memory_area(props: Any) -> bool:
            if not isinstance(props, dict):
                return False
            nested = props.get("properties")
            if nested is not None and not isinstance(nested, dict):
                nested = None
            for key in ("cortical_type", "cortical_group", "area_type"):
                if str(props.get(key, "")).strip().lower() == "memory":
                    return True
            return bool(nested and nested.get("is_mem_type") is True) or (
                props.get("is_mem_type") is True
            )

        is_memory_destination = _is_memory_area(dst_area_properties)
        is_memory_source = _is_memory_area(src_area_properties)

        # Resolve destination membership through the endpoint that owns each
        # neuron type. Dense-neuron listing excludes dynamic memory-range IDs.
        dst_neuron_ids: set[int] = set()
        dst_memory_count: int | None = None
        dst_neuron_fetch_error: dict[str, Any] | None = None
        try:
            if is_memory_destination:
                # Memories have no neuron ids here; matching uses the incoming synapses.
                memory_page = await self.list_memory_neurons(dst, page=0, page_size=1)
                if memory_page.get("error"):
                    dst_neuron_fetch_error = memory_page
                else:
                    dst_memory_count = memory_page.get("total_memory_neuron_ids")
            else:
                dst_neuron_resp = await self._client.get(
                    f"{self.base_url}/v1/connectome/cortical_area/{_path_id(dst)}/neurons"
                )
                if dst_neuron_resp.status_code == 200:
                    raw_ids = dst_neuron_resp.json()
                    if isinstance(raw_ids, list):
                        for raw_id in raw_ids:
                            try:
                                dst_neuron_ids.add(int(raw_id))
                            except (TypeError, ValueError):
                                continue
                    else:
                        dst_neuron_fetch_error = {
                            "error": "unexpected_payload",
                            "message": "destination neuron list is not a JSON array",
                        }
                else:
                    dst_neuron_fetch_error = self._http_failure_payload(
                        endpoint=f"/v1/connectome/cortical_area/{dst}/neurons",
                        response=dst_neuron_resp,
                    )
        except Exception as e:
            dst_neuron_fetch_error = self._request_exception_payload(
                endpoint=(
                    "/v1/cortical_area/memory"
                    if is_memory_destination
                    else f"/v1/connectome/cortical_area/{dst}/neurons"
                ),
                exception=e,
            )

        rules = mapping_res.get("rules", []) if isinstance(mapping_res, dict) else []
        if not isinstance(rules, list):
            rules = []
        plastic_rules = [
            r
            for r in rules
            if isinstance(r, dict)
            and (
                bool(r.get("plasticity_flag"))
                or str(r.get("plasticity_mode", "")).lower() in {"stdp", "rstdp", "r-stdp"}
            )
        ]

        dst_idx: int | None = None
        if isinstance(dst_area_properties, dict):
            raw_idx = dst_area_properties.get("cortical_idx")
            if isinstance(raw_idx, (int, float)) and not isinstance(raw_idx, bool):
                dst_idx = int(raw_idx)

        synapses = []
        if isinstance(syn_res, dict):
            raw_syn = syn_res.get("synapses")
            if isinstance(raw_syn, list):
                synapses = [s for s in raw_syn if isinstance(s, dict)]
        # Realized synapses into the destination (the endpoint attributes dense and
        # memory neurons to the area, so every target here is in ``dst`` by construction).
        incoming_synapses: list[dict[str, Any]] = []
        if isinstance(dst_incoming_res, dict):
            raw_in = dst_incoming_res.get("synapses")
            if isinstance(raw_in, list):
                incoming_synapses = [s for s in raw_in if isinstance(s, dict)]

        def _as_int(value: Any) -> int | None:
            if isinstance(value, bool):
                return None
            if isinstance(value, int):
                return value
            if isinstance(value, float):
                return int(value)
            if isinstance(value, str):
                try:
                    return int(value.strip())
                except ValueError:
                    return None
            return None

        def _as_float(value: Any) -> float | None:
            if isinstance(value, bool):
                return None
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):
                try:
                    return float(value.strip())
                except ValueError:
                    return None
            return None

        # Source membership: neurons that own an outgoing edge from ``src`` (the endpoint
        # includes dynamic memory neurons) plus, for a memory source, its memory neurons.
        src_neuron_ids: set[int] = set()
        for syn in synapses:
            sid = _as_int(syn.get("source_neuron_id"))
            if sid is not None:
                src_neuron_ids.add(sid)
        # Targets realized in dst per its incoming endpoint (covers memory neurons that
        # the regular neuron listing never returns).
        dst_incoming_target_ids: set[int] = set()
        for syn in incoming_synapses:
            tid = _as_int(syn.get("target_neuron_id"))
            if tid is not None:
                dst_incoming_target_ids.add(tid)
        seen_pairs: set[tuple[int | None, int | None]] = set()
        candidates: list[tuple[dict[str, Any], bool]] = [(s, False) for s in synapses]
        for syn in incoming_synapses:
            sid = _as_int(syn.get("source_neuron_id"))
            if sid is not None and sid in src_neuron_ids:
                candidates.append((syn, True))

        matched: list[dict[str, Any]] = []
        skipped_without_target_identity = 0
        for syn, from_dst_incoming in candidates:
            pair = (_as_int(syn.get("source_neuron_id")), _as_int(syn.get("target_neuron_id")))
            if pair in seen_pairs:
                continue
            target_id = _as_int(syn.get("target_neuron_id"))
            reported_target_cortical_id = syn.get("target_cortical_id")
            reported_target_cortical_idx = _as_int(syn.get("target_cortical_idx"))
            target_id_matches = target_id is not None and (
                target_id in dst_neuron_ids or target_id in dst_incoming_target_ids
            )
            if from_dst_incoming:
                target_id_matches = True
            target_cortical_id_matches = (
                isinstance(reported_target_cortical_id, str) and reported_target_cortical_id == dst
            )
            target_cortical_idx_matches = (
                dst_idx is not None and reported_target_cortical_idx == dst_idx
            )

            matched_to_dst = (
                target_id_matches or target_cortical_id_matches or target_cortical_idx_matches
            )
            if (
                not matched_to_dst
                and target_id is None
                and reported_target_cortical_id is None
                and reported_target_cortical_idx is None
            ):
                skipped_without_target_identity += 1

            if not matched_to_dst:
                continue
            seen_pairs.add(pair)

            # Destination-neuron membership is authoritative when the synapse payload
            # lacks identity metadata for dynamically allocated memory neurons.
            if target_id_matches:
                target_cortical_id = dst
                target_cortical_idx = dst_idx
                target_identity_source = "destination_neuron_membership"
            elif target_cortical_id_matches:
                target_cortical_id = dst
                target_cortical_idx = dst_idx
                target_identity_source = "synapse_cortical_id"
            else:
                target_cortical_id = dst
                target_cortical_idx = dst_idx
                target_identity_source = "synapse_cortical_idx"

            matched.append(
                {
                    "source_neuron_id": _as_int(syn.get("source_neuron_id")),
                    "target_neuron_id": target_id,
                    "weight": _as_float(syn.get("weight")),
                    "postsynaptic_potential": _as_float(syn.get("postsynaptic_potential")),
                    "synapse_type": _as_int(syn.get("synapse_type")),
                    "target_cortical_id": target_cortical_id,
                    "target_cortical_idx": target_cortical_idx,
                    "target_identity_source": target_identity_source,
                    "reported_target_cortical_id": reported_target_cortical_id,
                    "reported_target_cortical_idx": reported_target_cortical_idx,
                }
            )

        memory_neuron_synapse_count = sum(
            1
            for m in matched
            if any(
                isinstance(m.get(k), int) and m[k] >= MEMORY_NEURON_ID_BASE
                for k in ("source_neuron_id", "target_neuron_id")
            )
        )
        placeholder_synapse_count = len(matched) - memory_neuron_synapse_count

        weights = [w for w in (_as_float(s.get("weight")) for s in matched) if w is not None]
        zero_weight_count = sum(1 for w in weights if w == 0.0)
        nonzero_weight_count = sum(1 for w in weights if w > 0.0)

        expected_initial_weight: dict[str, Any] | None = None
        if plastic_rules:
            src_psp: float | None = None
            src_props = await self.fetch_cortical_area_properties(src)
            if isinstance(src_props, dict):
                nested = src_props.get("properties")
                for bag in (src_props, nested if isinstance(nested, dict) else {}):
                    for key in ("postsynaptic_current", "neuron_post_synaptic_potential"):
                        val = _as_float(bag.get(key))
                        if val is not None:
                            src_psp = val
                            break
                    if src_psp is not None:
                        break
            per_rule = []
            for r in plastic_rules:
                mult = _as_float(r.get("postSynapticCurrent_multiplier"))
                if mult is None:
                    mult = _as_float(r.get("psc_multiplier"))
                if mult is None:
                    mult = 1.0
                per_rule.append(
                    {
                        "morphology_id": r.get("morphology_id"),
                        "initial_weight": abs(mult),
                        "synapse_type": "inhibitory" if mult < 0 else "excitatory",
                        "max_weight": r.get("max_weight"),
                    }
                )
            expected_initial_weight = {
                "rules": per_rule,
                "source_area_postsynaptic_current": src_psp,
                "basis": (
                    "initial weight = abs(rule postSynapticCurrent_multiplier), default 1.0; "
                    "not random; max_weight does not clamp it at creation (feagi-core "
                    "connectome_manager.rs resolve_synapse_params_for_rule)"
                ),
            }

        result: dict[str, Any] = {
            "src_area": src,
            "dst_area": dst,
            "expected_initial_weight": expected_initial_weight,
            "mapping_exists": bool(rules),
            "mapping_rules_count": len(rules),
            "plastic_rules_count": len(plastic_rules),
            "plastic_rules": plastic_rules,
            "is_associative_memory_mapping": any(
                isinstance(r, dict) and r.get("morphology_id") == "associative_memory"
                for r in rules
            ),
            "synapse_scan": {
                "outgoing_synapse_count_from_src": len(synapses),
                "matched_synapse_count_src_to_dst": len(matched),
                "weight_stats": {
                    "min": min(weights) if weights else None,
                    "max": max(weights) if weights else None,
                    "avg": (sum(weights) / len(weights)) if weights else None,
                    "sum": sum(weights) if weights else None,
                    "zero_weight_count": zero_weight_count,
                    "nonzero_weight_count": nonzero_weight_count,
                    "at_cap_count": (
                        sum(1 for w in weights if w >= weight_cap)
                        if weight_cap is not None
                        else None
                    ),
                },
                "sample": matched[:limit],
                "skipped_without_target_identity": skipped_without_target_identity,
            },
            "resolution": {
                # Regular area: neurons in the area listing. Memory area: its memories.
                "destination_neuron_count": (
                    dst_memory_count if is_memory_destination else len(dst_neuron_ids)
                ),
                "destination_cortical_idx": dst_idx,
                "destination_is_memory_area": is_memory_destination,
                "source_is_memory_area": is_memory_source,
                "incoming_synapse_count_to_dst": len(incoming_synapses),
            },
        }
        if is_memory_destination or is_memory_source:
            result["synapse_scan"]["memory_neuron_synapse_count"] = memory_neuron_synapse_count
            result["synapse_scan"]["placeholder_synapse_count"] = placeholder_synapse_count

        if isinstance(mapping_res, dict) and mapping_res.get("error"):
            result["mapping_fetch_error"] = mapping_res
        if isinstance(syn_res, dict) and syn_res.get("error"):
            result["synapse_fetch_error"] = syn_res
        if isinstance(dst_incoming_res, dict) and dst_incoming_res.get("error"):
            result["incoming_synapse_fetch_error"] = dst_incoming_res
        if dst_neuron_fetch_error is not None:
            result["destination_neuron_fetch_error"] = dst_neuron_fetch_error

        if len(matched) == 0 and not result.get("synapse_fetch_error"):
            result["note"] = (
                "No realized src->dst synapses matched. "
                "If this mapping is plastic and directional, verify source/destination order "
                "and that associative synapses were created."
            )

        return result

    async def get_area_semantic_info(self, area_id: str) -> dict[str, Any]:
        """Get semantic information about a cortical area.

        Args:
            area_id: Encoded cortical ID

        Returns:
            Dictionary with semantic metadata including type, purpose, capabilities, usage
        """
        try:
            record = await self.fetch_cortical_area_properties(area_id)
            if "error" in record:
                return record
            info = get_semantic_info(record.get("cortical_subtype"))
            info["id"] = area_id

            genome = await self.download_genome()
            if "error" in genome:
                # FEAGI's own genome format can't be read: the area record has both.
                for key, source in (("name", "cortical_name"), ("device_count", "dev_count")):
                    if source in record:
                        info[key] = record[source]
            else:
                blueprint = genome.get("blueprint", {})
                for key, value in blueprint.items():
                    if area_id in key and "__name-t" in key:
                        info["name"] = value
                        device_count_key = key.replace("__name-t", "devcnt-i")
                        info["device_count"] = blueprint.get(device_count_key, 0)
                        break

            return info
        except Exception as e:
            logger.error(f"get_area_semantic_info failed: {e}")
            return {"error": str(e)}

    @staticmethod
    def _stringify_query(query: dict[str, Any] | None) -> dict[str, str] | None:
        if not query:
            return None
        return {str(k): str(v) for k, v in query.items()}

    def _response_to_payload(self, response: httpx.Response) -> dict[str, Any] | list[Any] | Any:
        if not (200 <= response.status_code < 300):
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        if response.status_code == 204 or not response.content:
            return {"status": "success", "http_status": response.status_code}
        ct = response.headers.get("content-type", "")
        if "json" in ct:
            try:
                data = response.json()
                if isinstance(data, dict):
                    return cast(dict[str, Any], data)
                if isinstance(data, list):
                    return data
                return cast(dict[str, Any] | list[Any] | Any, data)
            except Exception:
                return {"raw": response.text}
        return {"text": response.text}

    async def brain_visualizer_operation(
        self,
        operation_id: str,
        *,
        path_params: dict[str, str] | None = None,
        query: dict[str, Any] | None = None,
        json_body: Any | None = None,
    ) -> dict[str, Any] | list[Any] | Any:
        """Run any Brain Visualizer whitelisted REST operation (see bv_operations.BV_OPERATIONS).

        This is the comprehensive escape hatch matching FEAGIHTTPAddressList routes.

        Voxel/neuron inspection: use ``get_cortical_area_voxel_neurons`` with query
        ``cortical_id``, ``x``, ``y``, ``z``, optional ``synapse_page`` (GET
        ``/v1/cortical_area/voxel_neurons``).

        Args:
            operation_id: e.g. get_system_health_check, get_cortical_area_voxel_neurons,
                put_cortical_area, post_mapping_afferents
            path_params: For paths containing {region_id}, {agent_id}, etc.
            query: URL query parameters
            json_body: JSON body for POST/PUT/PATCH, or for multipart upload op:
                post_genome_amalgamation_by_upload_multipart: {\"genome_json\": \"...\"} (string)
        """
        spec = BV_OPERATION_BY_ID.get(operation_id)
        if spec is None:
            return {
                "error": "unknown_operation_id",
                "operation_id": operation_id,
                "hint": "Use list_brain_visualizer_operations to list valid operation_id values",
            }

        try:
            path = resolve_path(spec.path_template, path_params)
        except ValueError as e:
            return {"error": "invalid_path", "message": str(e)}

        # Contract check: reject before sending when a required JSON body field is absent.
        if spec.required_body_fields and (
            not isinstance(json_body, dict)
            or any(name not in json_body for name in spec.required_body_fields)
        ):
            return {
                "error": "invalid_body",
                "operation_id": operation_id,
                "required_body_fields": list(spec.required_body_fields),
                "message": (
                    f"{operation_id} needs a JSON body with: {', '.join(spec.required_body_fields)}"
                ),
            }

        url = f"{self.base_url}{path}"
        q = self._stringify_query(query)

        try:
            if operation_id == "post_genome_amalgamation_by_upload_multipart":
                if not isinstance(json_body, dict) or "genome_json" not in json_body:
                    return {
                        "error": "invalid_body",
                        "message": 'json_body must be {"genome_json": "<utf-8 json string>"}',
                    }
                payload = str(json_body["genome_json"])
                files = {
                    "file": (
                        "genome.genome",
                        payload.encode("utf-8"),
                        GENOME_ARTIFACT_MEDIA_TYPE,
                    ),
                }
                response = await self._client.post(url, files=files)
                return self._response_to_payload(response)

            kwargs: dict[str, Any] = {}
            if q is not None:
                kwargs["params"] = q

            if spec.method == "GET":
                response = await self._client.get(url, **kwargs)
            elif spec.method == "POST":
                response = await self._client.post(url, json=json_body, **kwargs)
            elif spec.method == "PUT":
                response = await self._client.put(url, json=json_body, **kwargs)
            elif spec.method == "DELETE":
                response = await self._client.request("DELETE", url, json=json_body, **kwargs)
            else:
                return {"error": "unsupported_method", "method": spec.method}

            return self._response_to_payload(response)
        except Exception as e:
            logger.error("brain_visualizer_operation failed: %s", e)
            return {"error": "request_failed", "message": str(e)}

    # ------------------------------------------------------------------
    # Runtime taps & log surface (server-side endpoints added to feagi-core
    # to address MCP debugging gaps #4 motor-output tap, #5 sensor read,
    # #8 log tail).
    # ------------------------------------------------------------------

    async def get_motor_snapshot_last(
        self,
        agent_id: str | None = None,
        cortical_id: str | None = None,
        summary_only: bool = False,
    ) -> dict[str, Any]:
        """GET /v1/output/motor_snapshot/last - latest motor output captured by the burst loop.

        Args:
            agent_id: Optional agent filter applied to the per-agent publish stats.
            cortical_id: When set, server returns only the ``areas`` block for
                that OPU (base64 id) and recomputes ``total_*``; use this to read
                a single motor area without wading through unrelated areas.
            summary_only: When True, drop per-neuron ``areas`` samples and keep
                ``areas_summary`` (per-area, per-Z stats). Default False so
                internal callers receive raw samples.

        Returns:
            Dict with ``burst_num``, ``timestamp_ms``, ``has_data``, ``total_areas``,
            ``total_neurons``, ``areas_summary``, ``areas`` (per-cortical-area firing
            samples; omitted when ``summary_only``), and
            ``agents`` (per-agent publish stats including ``published`` and ``last_error``).
        """
        try:
            params: dict[str, str] = {}
            if isinstance(agent_id, str) and agent_id.strip():
                params["agent_id"] = agent_id.strip()
            if isinstance(cortical_id, str) and cortical_id.strip():
                params["cortical_id"] = cortical_id.strip()
            response = await self._client.get(
                f"{self.base_url}/v1/output/motor_snapshot/last",
                params=params or None,
            )
            if response.status_code == 200:
                payload = _as_json_dict(response.json())
                payload["areas_summary"] = summarize_sensor_snapshot_areas(
                    payload.get("areas"),
                    threshold=None,
                )
                payload["summary_only"] = bool(summary_only)
                if summary_only:
                    payload.pop("areas", None)
                return payload
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("get_motor_snapshot_last failed: %s", e)
            return {"error": str(e)}

    async def get_sensor_snapshot_last(
        self,
        cortical_id: str | None = None,
        summary_only: bool = True,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """GET /v1/input/sensor_snapshot/last - latest sensory input decoded this burst.

        Args:
            cortical_id: Optional base64 cortical id filter.
            summary_only: When True (default), drop per-voxel ``samples`` and
                return per-Z stats instead. Set False only when a raw XYZP dump
                is required.
            threshold: Optional potential cutoff. When set, each Z-layer row
                includes ``count_gte_threshold``. Not hardcoded; pass the IPU
                fire threshold when comparing against it.

        Returns:
            Dict with ``burst_num``, ``timestamp_ms``, ``has_data``, ``total_areas``,
            ``total_neurons``, ``encoded_potential_stats``, and either ``areas``
            (raw) or ``areas_summary`` (compact).
        """
        try:
            params: dict[str, str] = {}
            if isinstance(cortical_id, str) and cortical_id.strip():
                params["cortical_id"] = cortical_id.strip()
            response = await self._client.get(
                f"{self.base_url}/v1/input/sensor_snapshot/last",
                params=params or None,
            )
            if response.status_code == 200:
                payload = _as_json_dict(response.json())
                areas = payload.get("areas")
                payload["encoded_potential_stats"] = summarize_encoded_potentials(areas)
                payload["areas_summary"] = summarize_sensor_snapshot_areas(
                    areas,
                    threshold=threshold,
                )
                payload["summary_only"] = bool(summary_only)
                if summary_only:
                    payload.pop("areas", None)
                return payload
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("get_sensor_snapshot_last failed: %s", e)
            return {"error": str(e)}

    async def get_last_failed_mutation(self) -> dict[str, Any]:
        """GET /v1/system/last_failed_mutation - most recent failed mutating API call.

        Use when health is fine but an upload/load just failed (connectome/genome
        multipart, body-limit, validation). Returns ``mutation`` with method,
        path, status, content_type, content_length, error_message, timestamp_ms,
        or ``mutation: null`` when none have been recorded in this process.
        """
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/system/last_failed_mutation",
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("get_last_failed_mutation failed: %s", e)
            return {"error": str(e)}

    async def get_log_tail(
        self,
        level: str | None = None,
        target_prefix: str | None = None,
        since_ts_ms: int | None = None,
        limit: int | None = None,
        message_contains: str | None = None,
    ) -> dict[str, Any]:
        """GET /v1/system/log_tail - recent log records from the in-process tracing ring buffer.

        Args:
            level: Minimum severity (TRACE/DEBUG/INFO/WARN/ERROR).
            target_prefix: Restrict to tracing targets starting with this prefix.
            since_ts_ms: Only return records emitted at or after this Unix timestamp (ms).
            limit: Maximum records to return (default 200, at most 1000; the reply is also
                capped in bytes and long messages are clipped).
            message_contains: Case-insensitive substring match on ``message``.
                Prefer this over fetching an unfiltered dump.

        Returns:
            Dict with ``enabled`` (False if FEAGI_LOG_RING_BUFFER_CAPACITY=0),
            ``capacity``, ``returned``, and ``records`` (oldest-first list of
            ``timestamp_ms``/``level``/``target``/``file``/``line``/``message``/``fields``).
        """
        try:
            params: dict[str, str] = {}
            if isinstance(level, str) and level.strip():
                params["level"] = level.strip()
            if isinstance(target_prefix, str) and target_prefix.strip():
                params["target_prefix"] = target_prefix.strip()
            if isinstance(since_ts_ms, int):
                params["since_ts_ms"] = str(int(since_ts_ms))
            effective_limit = (
                min(int(limit), LOG_TAIL_MAX_LIMIT)
                if isinstance(limit, int) and limit > 0
                else LOG_TAIL_DEFAULT_LIMIT
            )
            params["limit"] = str(effective_limit)
            if isinstance(message_contains, str) and message_contains.strip():
                params["message_contains"] = message_contains.strip()
            response = await self._client.get(
                f"{self.base_url}/v1/system/log_tail",
                params=params or None,
            )
            if response.status_code == 200:
                payload = _as_json_dict(response.json())
                if payload.get("enabled") is False:
                    payload["hint"] = (
                        "The FEAGI server has no log ring buffer installed, so no logs "
                        "can be served. The buffer is a tracing layer registered at "
                        "server startup: either the running build never registers it, or "
                        "FEAGI_LOG_RING_BUFFER_CAPACITY is set to 0. Restart FEAGI with "
                        "FEAGI_LOG_RING_BUFFER_CAPACITY unset (default 2000) on a build "
                        "that installs the layer. Until then, read the FEAGI process "
                        "stdout directly instead of retrying this tool."
                    )
                filtered = filter_log_tail_records(
                    payload.get("records"),
                    message_contains,
                )
                bounded, truncated = bound_log_tail_records(filtered, effective_limit)
                payload["records"] = bounded
                payload["returned"] = len(bounded)
                payload["limit_applied"] = effective_limit
                if truncated:
                    payload["truncated"] = True
                    payload["truncated_note"] = (
                        f"Only the newest {len(bounded)} records are shown (limit "
                        f"{effective_limit}, at most {LOG_TAIL_MAX_BYTES} bytes). Narrow with "
                        "level, target_prefix, since_ts_ms or message_contains."
                    )
                return payload
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("get_log_tail failed: %s", e)
            return {"error": str(e)}

    async def compare_device_registration_store(
        self,
        agent_name: str | None = None,
    ) -> dict[str, Any]:
        """GET /v1/agent/device_registration_store - session vs descriptor registrations.

        Compact comparison of the two stores the auto-create poll uses. Does not
        return raw device-registration JSON.

        Args:
            agent_name: Optional exact ``agent_name`` filter (e.g. ``Lite6``).
        """
        endpoint = "/v1/agent/device_registration_store"
        try:
            params: dict[str, str] = {}
            if isinstance(agent_name, str) and agent_name.strip():
                params["agent_name"] = agent_name.strip()
            response = await self._client.get(
                f"{self.base_url}{endpoint}",
                params=params or None,
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return self._http_failure_payload(endpoint=endpoint, response=response)
        except Exception as e:
            logger.error("compare_device_registration_store failed: %s", e)
            return self._request_exception_payload(endpoint=endpoint, exception=e)

    async def get_agent_liveness(self) -> dict[str, Any]:
        """GET /v1/agent/liveness - inactivity ages for every registered agent.

        FEAGI deregisters agents that stay quiet longer than the heartbeat timeout, and
        that teardown closes their motor and visualization sockets. This surfaces the
        countdown so a periodic client reconnect can be attributed to inactivity
        pruning rather than to a transport fault.

        Returns:
            Dict with ``heartbeat_timeout_s``, ``stale_check_interval_s``, ``count``,
            and ``agents`` (each with ``agent_id``, ``agent_name``, ``manufacturer``,
            ``agent_version``, ``capabilities``, ``last_activity_age_s``,
            ``last_command_control_age_s``, and ``prune_in_s``).
        """
        endpoint = "/v1/agent/liveness"
        try:
            response = await self._client.get(f"{self.base_url}{endpoint}")
            if response.status_code == 200:
                return _as_json_dict(response.json())
            payload = self._http_failure_payload(endpoint=endpoint, response=response)
            if response.status_code == 404:
                payload["missing_on_this_feagi"] = True
                payload["use_instead"] = [
                    "get_registered_agents",
                    "get_sensor_snapshot_last",
                    "get_embodiment_status",
                ]
                payload["message"] = (
                    "GET /v1/agent/liveness is not on this FEAGI build. "
                    "Do not invent prune ages. Use get_registered_agents plus "
                    "get_sensor_snapshot_last(summary_only=True) for feed presence."
                )
            return payload
        except Exception as e:
            logger.error("get_agent_liveness failed: %s", e)
            return self._request_exception_payload(endpoint=endpoint, exception=e)

    # ------------------------------------------------------------------
    # Burst engine control & state inspection (deficiency #9 -
    # deterministic step-debug). These thin wrappers expose burst control
    # to the LLM without forcing it through the BV escape hatch.
    # ------------------------------------------------------------------

    async def get_burst_counter(self) -> dict[str, Any]:
        """GET /v1/burst_engine/burst_counter - current burst index."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/burst_engine/burst_counter")
            if response.status_code == 200:
                payload = response.json()
                # The old feagi-core answers with the bare number, the new one with an object
                count = payload["burst_count"] if isinstance(payload, dict) else payload
                return {"burst_counter": int(count)}
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("get_burst_counter failed: %s", e)
            return {"error": str(e)}

    async def get_burst_engine_config(self) -> dict[str, Any]:
        """GET /v1/burst_engine/config - frequency, run/pause flags, interval."""
        try:
            response = await self._client.get(f"{self.base_url}/v1/burst_engine/config")
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("get_burst_engine_config failed: %s", e)
            return {"error": str(e)}

    async def set_burst_engine_frequency(self, frequency_hz: float) -> dict[str, Any]:
        """PUT /v1/burst_engine/config. One call sets the running burst frequency."""
        try:
            if not isinstance(frequency_hz, (int, float)) or frequency_hz <= 0:
                return {"error": "frequency_hz must be positive"}
            response = await self._client.put(
                f"{self.base_url}/v1/burst_engine/config",
                json={"burst_frequency_hz": float(frequency_hz)},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("set_burst_engine_frequency failed: %s", e)
            return {"error": str(e)}

    async def get_fire_ledger_areas_window_config(self) -> dict[str, Any]:
        """GET /v1/burst_engine/fire_ledger/areas_window_config.

        Returns currently tracked cortical areas and their FireLedger window sizes.
        Useful to diagnose why STDP updates may not occur (missing/too-small windows).
        """
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/burst_engine/fire_ledger/areas_window_config"
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("get_fire_ledger_areas_window_config failed: %s", e)
            return {"error": str(e)}

    async def control_burst_engine(self, action: str) -> dict[str, Any]:
        """POST /v1/burst_engine/control - start/pause/stop the burst engine.

        Args:
            action: One of ``start``, ``resume``, ``pause``, or ``stop``.
        """
        normalized = action.strip().lower() if isinstance(action, str) else ""
        valid_actions = {"start", "resume", "pause", "stop"}
        if normalized not in valid_actions:
            return {
                "error": "invalid_action",
                "message": f"action must be one of {sorted(valid_actions)}",
            }
        try:
            response = await self._client.post(
                f"{self.base_url}/v1/burst_engine/control",
                json={"action": normalized},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("control_burst_engine failed: %s", e)
            return {"error": str(e)}

    async def pause_burst_engine(self) -> dict[str, Any]:
        """POST /v1/burst_engine/hold - explicit hold endpoint (LLM-friendly alias)."""
        try:
            response = await self._client.post(f"{self.base_url}/v1/burst_engine/hold")
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("pause_burst_engine failed: %s", e)
            return {"error": str(e)}

    async def resume_burst_engine(self) -> dict[str, Any]:
        """POST /v1/burst_engine/resume - resume after a hold."""
        try:
            response = await self._client.post(f"{self.base_url}/v1/burst_engine/resume")
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("resume_burst_engine failed: %s", e)
            return {"error": str(e)}

    async def step_burst_engine(self, n: int = 1) -> dict[str, Any]:
        """POST /v1/burst_engine/step - run n bursts while the engine is held."""
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            return {"error": "invalid_n", "message": "n must be an integer >= 1."}
        try:
            response = await self._client.post(
                f"{self.base_url}/v1/burst_engine/step", json={"n": n}
            )
            if response.status_code == 200:
                body = _as_json_dict(response.json())
                return {"burst_count": body.get("burst_count")}
            if response.status_code == 409:
                return {
                    "error": "not_held",
                    "message": (
                        "Step refused: the engine must be held first "
                        "(call pause_burst_engine) and n must be at least 1."
                    ),
                }
            return {"error": f"HTTP {response.status_code}"}
        except Exception as e:
            logger.error("step_burst_engine failed: %s", e)
            return {"error": str(e)}

    # ------------------------------------------------------------------
    # Neuron / synapse runtime inspection (deficiencies #1 inspect_neuron_state,
    # #2 list placed synapses, plus bonus voxel/neuron-id tools).
    # ------------------------------------------------------------------

    async def inspect_neuron_state_at(
        self,
        cortical_id: str,
        x: int,
        y: int,
        z: int,
    ) -> dict[str, Any]:
        """GET /v1/connectome/neuron_properties_at - neuron runtime properties at a voxel.

        Returns neuron-level state (membrane potential, threshold, refractory,
        last_input, etc.) for the neuron at the given coordinate.
        """
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/connectome/neuron_properties_at",
                params={
                    "cortical_id": str(cortical_id),
                    "x": str(int(x)),
                    "y": str(int(y)),
                    "z": str(int(z)),
                },
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("inspect_neuron_state_at failed: %s", e)
            return {"error": str(e)}

    async def get_neuron_state_by_id(self, neuron_id: str) -> dict[str, Any]:
        """GET /v1/connectome/neuron/{neuron_id}/properties - neuron state by stable id."""
        nid = str(neuron_id).strip()
        if not nid:
            return {"error": "neuron_id must be non-empty"}
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/connectome/neuron/{nid}/properties"
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("get_neuron_state_by_id failed: %s", e)
            return {"error": str(e)}

    async def list_memory_neurons(
        self,
        cortical_id: str,
        page: int = 0,
        page_size: int = MEMORY_PAGE_MAX,
    ) -> dict[str, Any]:
        """One page of an area's memories and its counts.

        Each memory is named by its ``number`` in the area (``memories[].number``).
        """
        area_id = str(cortical_id).strip()
        if not area_id:
            return {"error": "cortical_id must be non-empty"}
        if page < 0:
            return {"error": "page must be non-negative"}
        if page_size < 1 or page_size > MEMORY_PAGE_MAX:
            return {"error": f"page_size must be between 1 and {MEMORY_PAGE_MAX}"}

        endpoint = "/v1/cortical_area/memory"
        try:
            response = await self._client.get(
                f"{self.base_url}{endpoint}",
                params={
                    "cortical_id": area_id,
                    "page": str(page),
                    "page_size": str(page_size),
                },
            )
            if response.status_code == 200:
                reply = _as_json_dict(response.json())
                # Always empty on this FEAGI; ``memories`` names them.
                reply.pop("memory_neuron_ids", None)
                return reply
            return self._http_failure_payload(endpoint=endpoint, response=response)
        except Exception as e:
            logger.error("list_memory_neurons failed: %s", e)
            return self._request_exception_payload(endpoint=endpoint, exception=e)

    async def delete_memory_neurons(self, area: str, neuron_ids: list[int]) -> dict[str, Any]:
        """Delete memory neurons by id (``DELETE /v1/connectome/memory_neuron``)."""
        area_ref = str(area).strip() if isinstance(area, str) else ""
        if not area_ref:
            return {"error": "area must be non-empty"}
        if (
            not isinstance(neuron_ids, list)
            or not neuron_ids
            or any(isinstance(i, bool) or not isinstance(i, int) or i < 1 for i in neuron_ids)
        ):
            return {"error": "neuron_ids must be a non-empty list of positive integers"}

        endpoint = "/v1/connectome/memory_neuron"
        try:
            response = await self._client.request(
                "DELETE",
                f"{self.base_url}{endpoint}",
                json={"cortical_id": area_ref, "neuron_ids": neuron_ids},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return self._http_failure_payload(endpoint=endpoint, response=response)
        except Exception as e:
            logger.error("delete_memory_neurons failed: %s", e)
            return self._request_exception_payload(endpoint=endpoint, exception=e)

    async def inspect_memory_neuron(
        self, cortical_id: str, number: int, page: int = 0
    ) -> dict[str, Any]:
        """One memory: its history, what it learned from and its learned connections."""
        area_id = cortical_id.strip() if isinstance(cortical_id, str) else ""
        if not area_id:
            return {"error": "cortical_id must be non-empty"}
        if isinstance(number, bool) or not isinstance(number, int) or number < 1:
            return {"error": "number must be a positive integer"}
        if isinstance(page, bool) or not isinstance(page, int) or page < 0:
            return {"error": "page must be non-negative"}

        endpoint = "/v1/connectome/memory_neuron"
        try:
            response = await self._client.get(
                f"{self.base_url}{endpoint}",
                params={"cortical_id": area_id, "number": str(number), "page": str(page)},
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return self._http_failure_payload(endpoint=endpoint, response=response)
        except Exception as e:
            logger.error("inspect_memory_neuron failed: %s", e)
            return self._request_exception_payload(endpoint=endpoint, exception=e)

    async def get_voxel_neurons(
        self,
        cortical_id: str,
        x: int,
        y: int,
        z: int,
        synapse_page: int | None = None,
        view: str = "summary",
    ) -> dict[str, Any]:
        """GET /v1/cortical_area/voxel_neurons - all neurons + synapses at a voxel.

        Same payload Brain Visualizer uses for its voxel inspector. ``synapse_page``
        (0-based) requests a paginated incoming/outgoing synapse list.
        ``view=summary`` (default) replaces synapse lists with source-Z histograms
        and unique-weight stats. Use ``view=edges`` only when a page of raw
        synapses is required.
        """
        view_n = str(view or "summary").strip().lower()
        if view_n not in {"summary", "edges"}:
            return {"error": "view must be 'summary' or 'edges'"}
        try:
            params: dict[str, str] = {
                "cortical_id": str(cortical_id),
                "x": str(int(x)),
                "y": str(int(y)),
                "z": str(int(z)),
            }
            if isinstance(synapse_page, int) and synapse_page >= 0:
                params["synapse_page"] = str(int(synapse_page))
            response = await self._client.get(
                f"{self.base_url}/v1/cortical_area/voxel_neurons",
                params=params,
            )
            if response.status_code == 200:
                payload = _as_json_dict(response.json())
                if view_n == "summary":
                    return project_voxel_neurons_summary(payload)
                payload["view"] = "edges"
                return payload
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("get_voxel_neurons failed: %s", e)
            return {"error": str(e)}

    async def list_area_synapses(
        self,
        cortical_area_id: str,
        direction: str = "outgoing",
        view: str = "edges",
        limit: int | None = None,
        offset: int = 0,
        source_neuron_id: int | None = None,
        destination_area: str | None = None,
        all_edges: bool = False,
    ) -> dict[str, Any]:
        """List realized synapse edges for a cortical area (not just mapping rules).

        The underlying HTTP contract is split:

        - **outgoing** (default) — ``GET /v1/connectome/{id}/synapses`` — efferent
          edges *from* neurons in this area. OPU “motor” areas that only receive
          input show **0** here even with hundreds of incoming afferent synapses.
        - **incoming** — ``GET /v1/connectome/{id}/synapses/incoming`` — afferent
          edges *to* neurons in this area. Use for IPU→OPU plastic **weights** on
          a destination.
        - **both** — two round-trips; the dict contains ``outgoing`` and
          ``incoming`` lists and separate counts.

        ``view=summary`` returns unique source/target counts, unique weights/PSP
        (each list capped at ``SYNAPSE_SUMMARY_MAX_UNIQUE_VALUES`` values, with exact counts),
        and fan-in/fan-out instead of every edge. ``view=edges`` is paged with
        ``limit`` / ``offset``; without ``limit`` a page is ``SYNAPSE_EDGES_DEFAULT_PAGE`` edges
        (``direction=both``: half of that per side). Derivation: a raw edge row measured about
        275 B (198 synapses = 54.4 KB), and edges get 80% of the 20 KB reply budget, so
        floor(0.8 * 20000 / 275) = 58. The reply carries ``synapse_count`` (total after
        filters), ``returned``, ``offset``, ``limit``, ``truncated`` and ``next_offset``
        (None on the last page). ``all_edges=True`` returns every edge (no page; for internal
        counting, not for replies shown to a user).

        ``source_neuron_id`` keeps only edges from that neuron. ``destination_area`` (outgoing
        only) keeps only edges whose target neuron belongs to that area, read from the
        destination's own incoming-synapse endpoint (edges carry no target area id). Filters run
        before the summary or the paging, and the reply echoes them under ``filters``.
        """
        area = str(cortical_area_id).strip()
        if not area:
            return {"error": "cortical_area_id must be non-empty"}
        dir_n = str(direction or "outgoing").strip().lower()
        if dir_n not in {"outgoing", "incoming", "both"}:
            return {
                "error": "direction must be 'outgoing', 'incoming', or 'both'",
            }
        view_n = str(view or "edges").strip().lower()
        if view_n not in {"edges", "summary"}:
            return {"error": "view must be 'edges' or 'summary'"}
        if limit is not None and (not isinstance(limit, int) or limit < 1):
            return {"error": "limit must be a positive integer"}
        if not isinstance(offset, int) or offset < 0:
            return {"error": "offset must be a non-negative integer"}
        if all_edges and limit is not None:
            return {"error": "all_edges and limit cannot be combined"}
        if source_neuron_id is not None and (
            isinstance(source_neuron_id, bool)
            or not isinstance(source_neuron_id, int)
            or source_neuron_id < 0
        ):
            return {"error": "source_neuron_id must be a non-negative integer"}
        dest = destination_area.strip() if isinstance(destination_area, str) else None
        if destination_area is not None and not dest:
            return {"error": "destination_area must be a non-empty string"}
        if dest is not None and dir_n != "outgoing":
            return {
                "error": "destination_area applies to direction='outgoing' only "
                "(incoming edges all end in this area)"
            }
        page_limit = limit
        if limit is None and view_n == "edges" and not all_edges:
            page_limit = (
                SYNAPSE_EDGES_DEFAULT_PAGE // 2 if dir_n == "both" else SYNAPSE_EDGES_DEFAULT_PAGE
            )
        try:
            target_ids: set[int] | None = None
            if dest is not None:
                dest_in = await self._client.get(
                    f"{self.base_url}/v1/connectome/{_path_id(dest)}/synapses/incoming"
                )
                if dest_in.status_code != 200 or not isinstance(dest_in.json(), list):
                    return {
                        "error": f"destination_area {dest}: HTTP {dest_in.status_code}",
                        "message": dest_in.text,
                    }
                target_ids = {
                    int(e["target_neuron_id"])
                    for e in dest_in.json()
                    if isinstance(e, dict) and isinstance(e.get("target_neuron_id"), int)
                }
            filters: dict[str, Any] = {}
            if source_neuron_id is not None:
                filters["source_neuron_id"] = source_neuron_id
            if dest is not None:
                filters["destination_area"] = dest
            if dir_n == "both":
                r_out = await self._client.get(
                    f"{self.base_url}/v1/connectome/{_path_id(area)}/synapses"
                )
                r_in = await self._client.get(
                    f"{self.base_url}/v1/connectome/{_path_id(area)}/synapses/incoming"
                )
                if r_out.status_code != 200 and r_in.status_code != 200:
                    return {
                        "cortical_area_id": area,
                        "error": f"outgoing: HTTP {r_out.status_code}; "
                        f"incoming: HTTP {r_in.status_code}",
                        "message": r_out.text,
                    }
                out: list[Any] = list(r_out.json()) if r_out.status_code == 200 else []
                ins: list[Any] = list(r_in.json()) if r_in.status_code == 200 else []
                out = filter_synapse_edges(out, source_neuron_id=source_neuron_id)
                ins = filter_synapse_edges(ins, source_neuron_id=source_neuron_id)
                result: dict[str, Any] = {
                    "cortical_area_id": area,
                    "direction": "both",
                    "outgoing_synapse_count": len(out),
                    "incoming_synapse_count": len(ins),
                    "outgoing": _shape_synapse_view(
                        out, view_n, page_limit, offset, raw_list_when_unpaged=True
                    ),
                    "incoming": _shape_synapse_view(
                        ins, view_n, page_limit, offset, raw_list_when_unpaged=True
                    ),
                    "view": view_n,
                }
                if filters:
                    result["filters"] = filters
                if r_out.status_code != 200:
                    result["outgoing_error"] = {
                        "http": r_out.status_code,
                        "message": r_out.text,
                    }
                if r_in.status_code != 200:
                    result["incoming_error"] = {
                        "http": r_in.status_code,
                        "message": r_in.text,
                    }
                return result

            if dir_n == "outgoing":
                path = f"{self.base_url}/v1/connectome/{_path_id(area)}/synapses"
            else:
                path = f"{self.base_url}/v1/connectome/{_path_id(area)}/synapses/incoming"

            response = await self._client.get(path)
            if response.status_code == 200:
                payload = response.json()
                if isinstance(payload, list):
                    matched = filter_synapse_edges(
                        payload, source_neuron_id=source_neuron_id, target_neuron_ids=target_ids
                    )
                    shaped = _shape_synapse_view(matched, view_n, page_limit, offset)
                    extra: dict[str, Any] = {}
                    if filters:
                        extra = {"filters": filters, "unfiltered_synapse_count": len(payload)}
                    return {
                        "cortical_area_id": area,
                        "direction": dir_n,
                        "view": view_n,
                        **shaped,
                        **extra,
                    }
                return _as_json_dict(payload)
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("list_area_synapses failed: %s", e)
            return {"error": str(e)}

    async def list_area_neuron_states(
        self,
        area_id: str,
        neuron_cap: int = 64,
    ) -> dict[str, Any]:
        """Compact x/y/z + membrane + fire-count rows for neurons in one area.

        One neuron-id list fetch, then capped parallel property fetches. Use this
        instead of calling ``inspect_neuron_state_at`` once per voxel.
        """
        cid = area_id.strip() if isinstance(area_id, str) else ""
        if not cid:
            return {"error": "area_id must be a non-empty string"}
        if not isinstance(neuron_cap, int) or neuron_cap < 1:
            return {"error": "neuron_cap must be a positive integer"}
        try:
            response = await self._client.get(
                f"{self.base_url}/v1/connectome/cortical_area/{_path_id(cid)}/neurons"
            )
            if response.status_code != 200:
                return {
                    "error": f"HTTP {response.status_code}",
                    "message": response.text,
                }
            neuron_ids_raw = response.json()
            if not isinstance(neuron_ids_raw, list):
                return {
                    "error": "unexpected_payload",
                    "message": "neuron list not a JSON array",
                }
            total_in_area = len(neuron_ids_raw)
            sampled_ids = [str(nid) for nid in neuron_ids_raw[:neuron_cap]]

            async def _fetch(nid: str) -> dict[str, Any] | None:
                try:
                    r = await self._client.get(
                        f"{self.base_url}/v1/connectome/neuron/{nid}/properties"
                    )
                    if r.status_code != 200:
                        return None
                    return _as_json_dict(r.json())
                except Exception as exc:
                    logger.debug("list_area_neuron_states: neuron %s failed: %s", nid, exc)
                    return None

            properties = await asyncio.gather(*[_fetch(nid) for nid in sampled_ids])
            rows: list[dict[str, Any]] = []
            for props in properties:
                if not isinstance(props, dict):
                    continue
                rows.append(
                    {
                        "neuron_id": props.get("neuron_id"),
                        "x": props.get("x"),
                        "y": props.get("y"),
                        "z": props.get("z"),
                        "membrane_potential": props.get("membrane_potential"),
                        "consecutive_fire_count": int(props.get("consecutive_fire_count", 0) or 0),
                        "threshold": props.get("threshold"),
                    }
                )
            stats = summarize_neuron_state_rows(rows)
            return {
                "cortical_id": cid,
                "total_neurons_in_area": total_in_area,
                "returned": len(rows),
                "truncated": total_in_area > len(rows),
                "neurons": rows,
                **stats,
            }
        except Exception as e:
            logger.error("list_area_neuron_states failed: %s", e)
            return {"error": str(e)}

    # ------------------------------------------------------------------
    # Agent / monitoring helpers (#3 capabilities diagnostic, #7 batched
    # monitoring).
    # ------------------------------------------------------------------

    async def list_agent_capabilities_all(
        self, include_device_registrations: bool = True
    ) -> dict[str, Any]:
        """GET /v1/agent/capabilities/all - raw multi-agent capabilities payload.

        Diagnostic for cases where ``get_agent_device_registrations`` returns empty
        but devices are clearly active. Returns the full FEAGI response unmodified.
        """
        endpoint = "/v1/agent/capabilities/all"
        try:
            params = {
                "include_device_registrations": (
                    "true" if include_device_registrations else "false"
                )
            }
            response = await self._client.get(
                f"{self.base_url}{endpoint}",
                params=params,
            )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return self._http_failure_payload(endpoint=endpoint, response=response)
        except Exception as e:
            logger.error("list_agent_capabilities_all failed: %s", e)
            return self._request_exception_payload(endpoint=endpoint, exception=e)

    async def get_feagi_link_health(self, controller_id: str = "mujoco") -> dict[str, Any]:
        """Aggregate FEAGI reachability + registration + bridge diagnostics.

        This is a focused health snapshot for embodiment debugging. It does not
        mutate FEAGI state.
        """
        health_res, agents_res, caps_res, burst_res, bridges_res = await asyncio.gather(
            self.health_check(),
            self.get_registered_agents(),
            self.list_agent_capabilities_all(include_device_registrations=True),
            self.get_burst_engine_config(),
            self.list_controller_bridges(),
        )

        health_ok = isinstance(health_res, dict) and "error" not in health_res
        agents_ok = isinstance(agents_res, dict) and "error" not in agents_res
        caps_ok = isinstance(caps_res, dict) and "error" not in caps_res
        burst_ok = isinstance(burst_res, dict) and "error" not in burst_res

        registered_agent_ids = (
            list(agents_res.get("agent_ids", []))
            if isinstance(agents_res, dict) and isinstance(agents_res.get("agent_ids"), list)
            else []
        )
        controllers = (
            list(bridges_res.get("controllers", []))
            if isinstance(bridges_res, dict) and isinstance(bridges_res.get("controllers"), list)
            else []
        )
        controller_entry = next(
            (
                ctrl
                for ctrl in controllers
                if isinstance(ctrl, dict) and ctrl.get("controller_id") == controller_id
            ),
            None,
        )

        errors: dict[str, Any] = {}
        for key, payload in (
            ("health_check", health_res),
            ("get_registered_agents", agents_res),
            ("list_agent_capabilities_all", caps_res),
            ("get_burst_engine_config", burst_res),
        ):
            if isinstance(payload, dict) and "error" in payload:
                errors[key] = payload

        feed = (
            await gather_feed_stalled(self, capabilities=caps_res)
            if caps_ok
            else {"feed_stalled": []}
        )
        if "error" in feed:
            errors["feed_stalled"] = feed["error"]

        return {
            "timestamp_ms": int(datetime.now(timezone.utc).timestamp() * 1000),
            "feed_stalled": feed["feed_stalled"],
            "feagi_reachable": health_ok or agents_ok or caps_ok,
            "health_check_ok": health_ok,
            "agent_registry_ok": agents_ok,
            "capability_registry_ok": caps_ok,
            "burst_engine_ok": burst_ok,
            "registered_agent_count": len(registered_agent_ids),
            "registered_agent_ids": registered_agent_ids,
            "controller_id": controller_id,
            "controller_descriptor_found": controller_entry is not None,
            "controller_agent_registered": bool(
                isinstance(controller_entry, dict) and controller_entry.get("agent_registered")
            ),
            "controller_matching_agent_ids": (
                list(controller_entry.get("matching_agent_ids", []))
                if isinstance(controller_entry, dict)
                and isinstance(controller_entry.get("matching_agent_ids"), list)
                else []
            ),
            "errors": errors,
        }

    async def monitor_activity_batch(
        self,
        area_ids: list[str],
        duration_ms: int = 1000,
        include_lifetime_stats: bool = True,
        lifetime_neuron_cap: int = 64,
        summary_only: bool = True,
    ) -> dict[str, Any]:
        """Fan out :meth:`monitor_activity` over multiple areas in parallel.

        Composes the existing ``GET /v1/monitoring/cortical_activity`` endpoint
        (no new server route) but issues all requests concurrently so a typical
        4-6 area inspection completes in roughly the duration of a single call.
        Lifetime-stats enrichment is forwarded per-area; disable for very large
        batches if the extra per-neuron fan-out is unwanted.

        ``summary_only`` defaults True so a batch of active areas does not return
        every spike row and neuron id.

        Returns:
            Dict mapping ``area_id`` -> per-area activity payload (or error dict).
        """
        if not isinstance(area_ids, list) or not area_ids:
            return {"error": "area_ids must be a non-empty list"}
        clean_ids: list[str] = []
        for raw in area_ids:
            if not isinstance(raw, str) or not raw.strip():
                return {"error": "area_ids must contain non-empty strings"}
            clean_ids.append(raw.strip())
        try:
            results = await asyncio.gather(
                *(
                    self.monitor_activity(
                        aid,
                        duration_ms,
                        include_lifetime_stats=include_lifetime_stats,
                        lifetime_neuron_cap=lifetime_neuron_cap,
                        summary_only=summary_only,
                    )
                    for aid in clean_ids
                ),
                return_exceptions=True,
            )
        except Exception as e:
            logger.error("monitor_activity_batch fan-out failed: %s", e)
            return {"error": str(e)}

        per_area: dict[str, Any] = {}
        for aid, outcome in zip(clean_ids, results, strict=True):
            if isinstance(outcome, BaseException):
                per_area[aid] = {"error": "request_failed", "message": str(outcome)}
            else:
                per_area[aid] = outcome
        return {
            "duration_ms": duration_ms,
            "area_count": len(clean_ids),
            "results": per_area,
        }

    # ------------------------------------------------------------------
    # Slim/paginated views (Tier 1 MCP improvements)
    # ------------------------------------------------------------------

    async def list_morphologies_summary(
        self,
        name_substring: str | None = None,
        type_filter: str | None = None,
        class_filter: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Slim morphology listing: returns ``{name, type, class, pattern_count}`` only.

        Wraps :meth:`list_morphologies` (which returns full pattern arrays for ~70+
        morphologies) and projects to a ~30-byte-per-row summary. This avoids the
        token wall when the full payload is too large for an MCP response.

        Args:
            name_substring: Optional case-insensitive substring filter on name.
            type_filter: Exact match on ``type`` field (e.g. ``"patterns"``).
            class_filter: Exact match on ``class`` field (e.g. ``"core"`` or ``"custom"``).
            limit: Max rows to return (default 50, hard cap 500).
            offset: Skip first N rows after filtering (for pagination).

        Returns:
            Dict with ``total_unfiltered``, ``total_filtered``, ``returned``, ``offset``,
            ``limit``, and ``items`` (list of slim row dicts).
        """
        try:
            limit = max(1, min(int(limit), 500))
            offset = max(0, int(offset))
            full = await self.list_morphologies()
            if not isinstance(full, dict) or "error" in full:
                return full if isinstance(full, dict) else {"error": "bad_payload"}
            total_unfiltered = len(full)
            name_needle = (name_substring or "").lower().strip()
            type_needle = (type_filter or "").strip()
            class_needle = (class_filter or "").strip()

            rows: list[dict[str, Any]] = []
            for morph_name, morph_data in full.items():
                if not isinstance(morph_data, dict):
                    continue
                if name_needle and name_needle not in str(morph_name).lower():
                    continue
                m_type = str(morph_data.get("type", ""))
                if type_needle and m_type != type_needle:
                    continue
                m_class = str(morph_data.get("class", ""))
                if class_needle and m_class != class_needle:
                    continue
                params = morph_data.get("parameters") or {}
                pattern_count = 0
                if isinstance(params, dict):
                    if isinstance(params.get("patterns"), list):
                        pattern_count = len(params["patterns"])
                    elif isinstance(params.get("vectors"), list):
                        pattern_count = len(params["vectors"])
                rows.append(
                    {
                        "name": str(morph_name),
                        "type": m_type,
                        "class": m_class,
                        "pattern_count": pattern_count,
                        "source": str(morph_data.get("source", "")),
                    }
                )
            rows.sort(key=lambda r: r["name"])
            total_filtered = len(rows)
            window = rows[offset : offset + limit]
            return {
                "total_unfiltered": total_unfiltered,
                "total_filtered": total_filtered,
                "returned": len(window),
                "offset": offset,
                "limit": limit,
                "items": window,
            }
        except Exception as e:
            logger.error("list_morphologies_summary failed: %s", e)
            return {"error": str(e)}

    async def get_connectivity_summary(
        self,
        src_filter: str | None = None,
        dst_filter: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Slim connectivity table: ``[{src, dst, morphology, psc_mult, plasticity}]``.

        Reads the cortical_map_detailed payload (smaller than the full genome blueprint)
        and emits a tabular summary suitable for one-shot MCP responses. Filters apply
        to the underlying cortical IDs before pagination.

        Args:
            src_filter: Optional cortical ID substring filter (matched against src).
            dst_filter: Optional cortical ID substring filter (matched against dst).
            limit: Max rows to return (default 100, hard cap 2000).
            offset: Skip first N rows after filtering.

        Returns:
            Dict with ``total_filtered``, ``returned``, ``offset``, ``limit``, ``items``.
        """
        try:
            limit = max(1, min(int(limit), 2000))
            offset = max(0, int(offset))
            detailed = await self.get_cortical_map_detailed()
            if not isinstance(detailed, dict) or "error" in detailed:
                return detailed if isinstance(detailed, dict) else {"error": "bad_payload"}
            src_needle = (src_filter or "").strip()
            dst_needle = (dst_filter or "").strip()

            rows: list[dict[str, Any]] = []
            for src_id, dst_map in detailed.items():
                if src_needle and src_needle not in src_id:
                    continue
                if not isinstance(dst_map, dict):
                    continue
                for dst_id, mapping_rules in dst_map.items():
                    if dst_needle and dst_needle not in dst_id:
                        continue
                    if not isinstance(mapping_rules, list):
                        continue
                    for rule in mapping_rules:
                        if not isinstance(rule, dict):
                            continue
                        rows.append(
                            {
                                "src": src_id,
                                "dst": dst_id,
                                "morphology": rule.get("morphology_id", ""),
                                "psc_mult": rule.get("postSynapticCurrent_multiplier"),
                                "plasticity": bool(rule.get("plasticity_flag", False)),
                                "plasticity_constant": rule.get("plasticity_constant"),
                            }
                        )
            rows.sort(key=lambda r: (r["src"], r["dst"], str(r["morphology"])))
            annotate_shared_edges(rows)
            total_filtered = len(rows)
            window = rows[offset : offset + limit]
            return {
                "total_filtered": total_filtered,
                "returned": len(window),
                "offset": offset,
                "limit": limit,
                "items": window,
            }
        except Exception as e:
            logger.error("get_connectivity_summary failed: %s", e)
            return {"error": str(e)}

    # Plasticity- and dynamics-relevant fields surfaced by inspect_cortical_areas_minimal.
    # Kept short and stable so MCP consumers can rely on a known shape.
    _MINIMAL_AREA_FIELDS: tuple[str, ...] = (
        "cortical_name",
        "area_type",
        "cortical_dimensions",
        "neuron_count",
        "neuron_fire_threshold",
        "neuron_post_synaptic_potential",
        "neuron_post_synaptic_potential_max",
        "neuron_excitability",
        "neuron_leak_coefficient",
        # Constant leak c (charge per burst); the homeostat's leak current h is separate and
        # read per neuron with the neuron-state field homeostatic_leak_current.
        "neuron_constant_leak",
        "neuron_refractory_period",
        "neuron_snooze_period",
        "neuron_consecutive_fire_count",
        "neuron_plasticity_constant",
        "neuron_psp_uniform_distribution",
        "neuron_mp_charge_accumulation",
        "neuron_burst_engine_active",
        "incoming_synapse_count",
        "outgoing_synapse_count",
        # Optional homeostatic LIF leak (FEAGI dense custom areas): see rate_modulated_leak.md
        "rate_modulated_leak",
    )

    async def inspect_cortical_areas_minimal(
        self,
        cortical_ids: list[str],
    ) -> dict[str, Any]:
        """Reduce inspection payload to plasticity- and leak-related fields per area.

        Wraps :meth:`fetch_multi_cortical_area_properties` and discards verbose fields
        (visualization geometry, encoding option lists, etc.) so a
        five-area sweep fits comfortably in a single MCP response.
        For ``rate_modulated_leak``, the value is taken from the top-level record if
        present, otherwise from ``properties["rate_modulated_leak"]`` when the API
        nests genomes that way.

        Returns:
            Dict mapping ``cortical_id`` -> projected field dict.
        """
        try:
            if not isinstance(cortical_ids, list) or not cortical_ids:
                return {"error": "cortical_ids must be a non-empty list"}
            clean_ids: list[str] = []
            for raw in cortical_ids:
                if not isinstance(raw, str) or not raw.strip():
                    return {"error": "cortical_ids must contain non-empty strings"}
                clean_ids.append(raw.strip())
            full = await self.fetch_multi_cortical_area_properties(clean_ids)
            if not isinstance(full, dict) or "error" in full:
                return full if isinstance(full, dict) else {"error": "bad_payload"}
            slim: dict[str, Any] = {}
            for cid, area in full.items():
                if not isinstance(area, dict):
                    slim[cid] = {"error": "bad_area_record"}
                    continue
                projected: dict[str, Any] = {}
                for field in self._MINIMAL_AREA_FIELDS:
                    if field in area:
                        projected[field] = area[field]
                    else:
                        bag = area.get("properties")
                        if isinstance(bag, dict) and field in bag:
                            projected[field] = bag[field]
                slim[cid] = projected
            await self._fill_incoming_synapse_counts(slim)
            return slim
        except Exception as e:
            logger.error("inspect_cortical_areas_minimal failed: %s", e)
            return {"error": str(e)}

    async def _fill_incoming_synapse_counts(self, slim: dict[str, Any]) -> None:
        """Replace a 0 or missing ``incoming_synapse_count`` with the synapse listing count.

        ``cortical_area_properties`` reads the connectome manager's running counter,
        which stays 0 for synapses grown after a restart even when
        ``GET /v1/connectome/{id}/synapses/incoming`` lists them (verified live).
        """
        suspect = [
            cid
            for cid, record in slim.items()
            if isinstance(record, dict)
            and "error" not in record
            and not record.get("incoming_synapse_count")
        ]
        if not suspect:
            return
        listings = await asyncio.gather(
            *(self.list_area_synapses(cid, direction="incoming", view="summary") for cid in suspect)
        )
        for cid, listing in zip(suspect, listings, strict=True):
            if not isinstance(listing, dict) or listing.get("error"):
                continue
            count = listing.get("synapse_count")
            if isinstance(count, int) and not isinstance(count, bool):
                record = slim[cid]
                record["incoming_synapse_count"] = count
                record["incoming_synapse_count_source"] = "synapse_listing"

    @staticmethod
    def _extract_cortical_dimensions(area_payload: dict[str, Any]) -> list[int] | None:
        """Extract 3D cortical dimensions from a typical area payload."""
        dims = area_payload.get("cortical_dimensions")
        if isinstance(dims, list) and len(dims) == 3:
            return [int(dims[0]), int(dims[1]), int(dims[2])]
        props = area_payload.get("properties")
        if isinstance(props, dict):
            nested = props.get("cortical_dimensions")
            if isinstance(nested, list) and len(nested) == 3:
                return [int(nested[0]), int(nested[1]), int(nested[2])]
        return None

    async def describe_connectivity_rules(
        self,
        include_classes: list[str] | None = None,
        limit: int = 200,
        offset: int = 0,
        detail: str = "names",
        include_pattern_language: bool = False,
    ) -> dict[str, Any]:
        """Return morphology rules augmented with explicit use-case metadata.

        This closes a major guidance gap for circuit construction: LLMs can now read
        concise, deterministic "when to use" hints per morphology, especially for core
        rules.

        ``detail="names"`` (default) returns only name, class and a one-line
        description per rule. ``detail="full"`` returns the complete rows plus the
        pattern language and authoring note; ``include_pattern_language=True`` adds
        those two fields in any mode.
        """
        detail_mode = str(detail).strip().lower()
        if detail_mode not in ("names", "full"):
            return {"error": "invalid_detail", "message": "detail must be 'names' or 'full'."}
        normalized_classes: list[str] = []
        if include_classes:
            for cls in include_classes:
                if isinstance(cls, str) and cls.strip():
                    normalized_classes.append(cls.strip().lower())

        summary = await self.list_morphologies_summary(limit=500, offset=0)
        if not isinstance(summary, dict) or summary.get("error"):
            return summary if isinstance(summary, dict) else {"error": "bad_payload"}
        items = summary.get("items")
        if not isinstance(items, list):
            return {"error": "invalid_morphology_summary"}

        rows: list[dict[str, Any]] = []
        for row in items:
            if not isinstance(row, dict):
                continue
            morph_class = str(row.get("class", "")).lower()
            if normalized_classes and morph_class not in normalized_classes:
                continue
            name = str(row.get("name", ""))
            core_meta = _CORE_MORPHOLOGY_USE_CASES.get(name)
            if core_meta is None and morph_class == "core":
                # Forward-compatible metadata for newly added core morphologies.
                core_meta = {
                    "intent_tags": ["core", "review-before-use"],
                    "description": "Core morphology without explicit metadata in MCP catalog.",
                    "requires_same_dimensions": False,
                }
            if core_meta is None:
                core_meta = {
                    "intent_tags": ["custom", "genome-specific"],
                    "description": "Custom morphology from current genome.",
                    "requires_same_dimensions": False,
                }
            rows.append(
                {
                    "name": name,
                    "type": row.get("type"),
                    "class": row.get("class"),
                    "pattern_count": row.get("pattern_count"),
                    "source": row.get("source"),
                    "use_case": core_meta,
                }
            )

        rows.sort(key=lambda r: str(r.get("name", "")).lower())
        total = len(rows)
        safe_limit = max(1, min(int(limit), 500))
        safe_offset = max(0, int(offset))
        window = rows[safe_offset : safe_offset + safe_limit]
        if detail_mode == "names":
            window = [
                {
                    "name": r["name"],
                    "class": r.get("class"),
                    "description": r["use_case"].get("description", ""),
                }
                for r in window
            ]
        out: dict[str, Any] = {
            "total": total,
            "returned": len(window),
            "offset": safe_offset,
            "limit": safe_limit,
            "detail": detail_mode,
            "items": window,
        }
        if detail_mode == "full" or include_pattern_language:
            out["pattern_language"] = PATTERN_LANGUAGE
            out["authoring_note"] = (
                "Call propose_connectivity_rule before create_morphology. "
                "Reuse a core rule when it already matches. Never enumerate exact voxels "
                "for a regular * / ? / ?+N transform."
            )
        return out

    async def recommend_connectivity_rules(
        self,
        src_area: str,
        dst_area: str,
        intent: str,
        prefer_core: bool = True,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Recommend existing morphology rules for a source->destination mapping.

        Deterministic ranking policy:
        - Strong preference for core rules when ``prefer_core=True``.
        - Match intent tokens against curated use-case tags.
        - Boost coordinate-preserving rules only when dimensions are compatible.
        """
        if not isinstance(src_area, str) or not src_area.strip():
            return {"error": "src_area must be a non-empty string"}
        if not isinstance(dst_area, str) or not dst_area.strip():
            return {"error": "dst_area must be a non-empty string"}
        if not isinstance(intent, str) or not intent.strip():
            return {"error": "intent must be a non-empty string"}

        src_clean = src_area.strip()
        dst_clean = dst_area.strip()
        intent_tokens = _normalize_intent_tokens(intent)
        if not intent_tokens:
            return {"error": "intent must contain alphanumeric tokens"}

        class_filter = "core" if prefer_core else None
        summary = await self.list_morphologies_summary(
            class_filter=class_filter,
            limit=500,
            offset=0,
        )
        if not isinstance(summary, dict) or summary.get("error"):
            return summary if isinstance(summary, dict) else {"error": "bad_payload"}
        candidates = summary.get("items")
        if not isinstance(candidates, list):
            return {"error": "invalid_morphology_summary"}

        src_params, dst_params = await asyncio.gather(
            self.get_area_parameters(src_clean),
            self.get_area_parameters(dst_clean),
        )
        src_dims = (
            self._extract_cortical_dimensions(src_params) if isinstance(src_params, dict) else None
        )
        dst_dims = (
            self._extract_cortical_dimensions(dst_params) if isinstance(dst_params, dict) else None
        )
        same_dims = src_dims is not None and dst_dims is not None and src_dims == dst_dims

        scored: list[dict[str, Any]] = []
        for row in candidates:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name", "")).strip()
            if not name:
                continue
            morph_class = str(row.get("class", "")).strip().lower()
            metadata = _CORE_MORPHOLOGY_USE_CASES.get(
                name,
                {
                    "intent_tags": [morph_class or "unknown"],
                    "description": "No curated use-case metadata for this rule yet.",
                    "requires_same_dimensions": False,
                },
            )
            base_match_score = _intent_matches(metadata, intent_tokens)
            if base_match_score <= 0:
                continue
            score = base_match_score
            if prefer_core and morph_class == "core":
                score += 4

            requires_same_dims = bool(metadata.get("requires_same_dimensions", False))
            if requires_same_dims:
                if same_dims:
                    score += 2
                else:
                    score -= 3
            if score <= 0:
                continue
            scored.append(
                {
                    "name": name,
                    "type": row.get("type"),
                    "class": row.get("class"),
                    "pattern_count": row.get("pattern_count"),
                    "source": row.get("source"),
                    "score": score,
                    "use_case": metadata,
                    "dimension_fit": (
                        "compatible" if same_dims or not requires_same_dims else "incompatible"
                    ),
                }
            )

        scored.sort(
            key=lambda r: (
                -int(r.get("score", 0)),
                str(r.get("class", "")) != "core",
                str(r.get("name", "")).lower(),
            )
        )
        safe_limit = max(1, min(int(limit), 20))
        top = scored[:safe_limit]
        construction = build_connectivity_proposal(
            intent,
            src_dimensions=src_dims,
            dst_dimensions=dst_dims,
            dest_kind=await self._dest_kind(dst_clean),
        )
        if not top:
            return {
                "error": "no_rule_match_for_intent",
                "src_area": src_clean,
                "dst_area": dst_clean,
                "intent": intent,
                "src_dimensions": src_dims,
                "dst_dimensions": dst_dims,
                "message": (
                    "No existing rule matched the provided intent strongly enough. "
                    "Use construction.custom or refine intent "
                    "(e.g., 'one-to-one identity', 'sit motor', 'broadcast')."
                ),
                "construction": construction,
                "pattern_language": PATTERN_LANGUAGE,
            }

        return {
            "src_area": src_clean,
            "dst_area": dst_clean,
            "intent": intent,
            "prefer_core": bool(prefer_core),
            "src_dimensions": src_dims,
            "dst_dimensions": dst_dims,
            "recommended": top,
            "selected": top[0],
            "construction": construction,
            "pattern_language": PATTERN_LANGUAGE,
        }

    async def propose_connectivity_rule(
        self,
        intent: str,
        src_area: str | None = None,
        dst_area: str | None = None,
        src_dimensions: list[int] | None = None,
        dst_dimensions: list[int] | None = None,
        source_x_channels: list[int] | None = None,
        z_offset: int | None = None,
    ) -> dict[str, Any]:
        """Author a compact connectivity rule locally before calling FEAGI.

        Fetches area dimensions only when area ids are given and explicit dimensions
        are omitted. Rule judgment itself is local.
        """
        if not isinstance(intent, str) or not intent.strip():
            return {"error": "intent must be a non-empty string"}

        src_dims = src_dimensions
        dst_dims = dst_dimensions
        dst_id = dst_area.strip() if isinstance(dst_area, str) and dst_area.strip() else None
        src_id = src_area.strip() if isinstance(src_area, str) and src_area.strip() else None
        fetches: list[Any] = []
        fetch_keys: list[str] = []
        if src_id and src_dims is None:
            fetches.append(self.get_area_parameters(src_id))
            fetch_keys.append("src")
        if dst_id and dst_dims is None:
            fetches.append(self.get_area_parameters(dst_id))
            fetch_keys.append("dst")
        if fetches:
            fetched = await asyncio.gather(*fetches)
            for key, params in zip(fetch_keys, fetched, strict=True):
                if not isinstance(params, dict):
                    continue
                dims = self._extract_cortical_dimensions(params)
                if key == "src" and src_dims is None:
                    src_dims = dims
                if key == "dst" and dst_dims is None:
                    dst_dims = dims

        proposal = build_connectivity_proposal(
            intent.strip(),
            src_dimensions=src_dims,
            dst_dimensions=dst_dims,
            dest_kind=await self._dest_kind(dst_id),
            source_x_channels=source_x_channels,
            z_offset=z_offset,
        )
        proposal["src_area"] = src_id
        proposal["dst_area"] = dst_id
        return proposal

    async def apply_connectivity_rule(
        self,
        src_area: str,
        dst_area: str,
        intent: str,
        postsynaptic_current_multiplier: int,
        prefer_core: bool = True,
        replace_existing: bool = False,
        plasticity_flag: bool = False,
        plasticity_constant: int = 0,
        ltp_multiplier: int = 1,
        ltd_multiplier: int = 1,
        plasticity_window: int = 10,
        synaptic_delay_bursts: int = 1,
    ) -> dict[str, Any]:
        """Apply the best matching existing morphology rule to src->dst mapping.

        This path intentionally avoids custom rule creation and uses existing
        morphology IDs, with core-rule preference enabled by default.
        """
        recommendation = await self.recommend_connectivity_rules(
            src_area=src_area,
            dst_area=dst_area,
            intent=intent,
            prefer_core=prefer_core,
            limit=1,
        )
        if recommendation.get("error"):
            return recommendation
        selected = recommendation.get("selected")
        if not isinstance(selected, dict):
            return {"error": "invalid_recommendation_payload"}
        morphology_id = selected.get("name")
        if not isinstance(morphology_id, str) or not morphology_id.strip():
            return {"error": "selected_morphology_missing"}

        for name, m in (
            ("ltp_multiplier", ltp_multiplier),
            ("ltd_multiplier", ltd_multiplier),
        ):
            mi = int(m)
            if mi < -128 or mi > 127:
                return {
                    "error": (
                        f"{name} must fit in i8 range -128..127 (got {m!r}); "
                        "choose a different value"
                    )
                }
        if int(synaptic_delay_bursts) < 1:
            return {"error": "synaptic_delay_bursts must be >= 1"}

        new_rule: dict[str, Any] = {
            "morphology_id": morphology_id.strip(),
            "morphology_scalar": [1, 1, 1],
            "postSynapticCurrent_multiplier": int(postsynaptic_current_multiplier),
            "plasticity_flag": bool(plasticity_flag),
            "plasticity_constant": int(plasticity_constant),
            "ltp_multiplier": int(ltp_multiplier),
            "ltd_multiplier": int(ltd_multiplier),
            "plasticity_window": int(plasticity_window),
            "synaptic_delay_bursts": int(synaptic_delay_bursts),
        }

        src_clean = src_area.strip()
        dst_clean = dst_area.strip()
        if replace_existing:
            rules: list[dict[str, Any]] = [new_rule]
        else:
            existing = await self.get_cortical_mapping(src_clean, dst_clean)
            rules = []
            if isinstance(existing, dict):
                raw_rules = existing.get("rules")
                if isinstance(raw_rules, list):
                    for row in raw_rules:
                        if isinstance(row, dict):
                            rules.append(row)
            rules.append(new_rule)

        mapping_update = await self.update_cortical_mapping(
            src_area=src_clean,
            dst_area=dst_clean,
            mapping_rules=rules,
        )
        return {
            **_refused(mapping_update),
            "selected_rule": selected,
            "applied_rule": new_rule,
            "replace_existing": bool(replace_existing),
            "mapping_update": mapping_update,
        }

    # ------------------------------------------------------------------
    # Circuit-design primitives
    # ------------------------------------------------------------------

    async def build_reflex_mapping(
        self,
        src_area_id: str,
        dst_area_id: str,
        morphology_name: str,
        voxel_mappings: list[dict[str, Any]],
        postsynaptic_current_multiplier: int,
        plasticity_flag: bool = False,
        plasticity_constant: int = 0,
        ltp_multiplier: int = 1,
        ltd_multiplier: int = 1,
        plasticity_window: int = 10,
        synaptic_delay_bursts: int = 1,
        morphology_scalar: list[int] | None = None,
        replace_existing: bool = False,
        plasticity_mode: str | None = None,
        eligibility_decay_bursts: int | None = None,
        modulators: list[str] | None = None,
        max_weight: float | None = None,
        plasticity_eta: float | None = None,
    ) -> dict[str, Any]:
        """Create a custom ``patterns`` morphology and wire src->dst with it in one call.

        Compiles ``voxel_mappings`` (each ``{"src": [x,y,z], "dst": [x,y,z]}``) to the
        FEAGI patterns morphology JSON, registers it via :meth:`create_morphology`, then
        attaches it to a new mapping entry between ``src_area_id`` and ``dst_area_id``
        via :meth:`update_cortical_mapping`. By default the new entry is appended to
        any existing mapping rules; pass ``replace_existing=True`` to overwrite.

        Args:
            src_area_id: Base64 source cortical ID.
            dst_area_id: Base64 destination cortical ID.
            morphology_name: Unique name for the new morphology (e.g. ``"hinge_to_cart"``).
            voxel_mappings: Compact ``{"src":[...], "dst":[...]}`` pattern rows.
                Tokens: ``*``, ``?``, ``!``, ``?+``, ``?-``, ``?+=``, ``?-=``,
                ``?+N``, ``?-N``, ``?-A:?+B``, or exact ints. Do not list every
                voxel of a regular transform.
            postsynaptic_current_multiplier: Synaptic gain. Positive = excite, negative = inhibit.
            plasticity_flag: Enable STDP on this mapping rule.
            plasticity_constant: STDP base learning rate (integer; FEAGI scales internally).
            ltp_multiplier / ltd_multiplier: Each must fit server ``i8`` range ``-128..127``;
                use ``plasticity_eta`` for sub-unit step sizes on the weight commit.
            ltp_multiplier / ltd_multiplier / plasticity_window / synaptic_delay_bursts:
                Pass-through STDP parameters. ``synaptic_delay_bursts`` must be >= 1 (the
                backend rejects a zero axonal delay); it defaults to 1 (one-burst delay).
            morphology_scalar: Optional ``[x,y,z]`` scalar override; usually ``None``.
            replace_existing: If True, overwrite all current mapping rules with this one.
            max_weight: Optional cap on positive weight commits; server validates.
            plasticity_eta: Optional scale on ``w += eta * R * e`` (server default 1.0).

        Returns:
            Dict with ``morphology_create``, ``mapping_update``, and ``rule`` (the
            assembled mapping rule that was sent), or ``error`` on failure.
        """
        try:
            if not isinstance(voxel_mappings, list) or not voxel_mappings:
                return {"error": "voxel_mappings must be a non-empty list"}
            # The backend rejects synapse regeneration with a zero axonal delay
            # ("synaptic_delay_bursts must be >= 1"). Validate up front so we never create an
            # orphan morphology that the subsequent mapping update would then fail to attach.
            if int(synaptic_delay_bursts) < 1:
                return {
                    "error": (
                        "synaptic_delay_bursts must be >= 1 "
                        f"(got {synaptic_delay_bursts}); the backend rejects a zero axonal delay"
                    )
                }
            patterns: list[Any] = []
            for idx, vm in enumerate(voxel_mappings):
                if not isinstance(vm, dict):
                    return {"error": f"voxel_mappings[{idx}] must be a dict"}
                src_xyz = vm.get("src")
                dst_xyz = vm.get("dst")
                if (
                    not isinstance(src_xyz, list)
                    or not isinstance(dst_xyz, list)
                    or len(src_xyz) != 3
                    or len(dst_xyz) != 3
                ):
                    return {
                        "error": (
                            f"voxel_mappings[{idx}] must have 'src' and 'dst' lists of length 3"
                        )
                    }
                patterns.append([list(src_xyz), list(dst_xyz)])
            judgment = validate_morphology_parameters("patterns", {"patterns": patterns})
            if judgment.get("reject"):
                return {
                    "error": "invalid_connectivity_rule",
                    "judgment": judgment,
                    "pattern_language": PATTERN_LANGUAGE,
                }
            motor_warnings = motor_z_warnings_for_patterns(
                patterns, await self._dest_kind(dst_area_id)
            )
            # Validate before touching FEAGI so a bad argument never leaves an orphan morphology.
            for name, m in (
                ("ltp_multiplier", ltp_multiplier),
                ("ltd_multiplier", ltd_multiplier),
            ):
                mi = int(m)
                if mi < -128 or mi > 127:
                    return {
                        "error": (
                            f"{name} must fit in i8 range -128..127 (got {m!r}); "
                            "use plasticity_eta for sub-unit learning rates"
                        )
                    }

            morph_params = {"patterns": patterns}
            morph_create = await self.create_morphology(
                morphology_name=morphology_name,
                morphology_type="patterns",
                morphology_parameters=morph_params,
            )
            if (
                replace_existing
                and isinstance(morph_create, dict)
                and "error" in morph_create
                and _is_already_exists_error(morph_create)
            ):
                # The name is taken (mapped or not): replace its definition in place.
                morph_create = await self.update_morphology(
                    morphology_name=morphology_name,
                    morphology_type="patterns",
                    morphology_parameters=morph_params,
                )
            if isinstance(morph_create, dict) and "error" in morph_create:
                return {
                    "error": "create_morphology_failed",
                    "morphology_create": morph_create,
                }

            scalar = morphology_scalar if morphology_scalar is not None else [1, 1, 1]
            new_rule: dict[str, Any] = {
                "morphology_id": morphology_name,
                "morphology_scalar": scalar,
                "postSynapticCurrent_multiplier": int(postsynaptic_current_multiplier),
                "plasticity_flag": bool(plasticity_flag),
                "plasticity_constant": int(plasticity_constant),
                "ltp_multiplier": int(ltp_multiplier),
                "ltd_multiplier": int(ltd_multiplier),
                "plasticity_window": int(plasticity_window),
                "synaptic_delay_bursts": int(synaptic_delay_bursts),
            }

            # R-STDP optional fields. Server validates the combination; we forward as-is.
            if plasticity_mode is not None:
                mode_normalized = str(plasticity_mode).strip().lower()
                if mode_normalized not in {"off", "stdp", "rstdp", "r-stdp"}:
                    return {
                        "error": (
                            f"plasticity_mode must be one of 'off', 'stdp', 'rstdp'; "
                            f"got '{plasticity_mode}'"
                        )
                    }
                new_rule["plasticity_mode"] = mode_normalized
            if eligibility_decay_bursts is not None:
                if int(eligibility_decay_bursts) < 0:
                    return {"error": "eligibility_decay_bursts must be >= 0"}
                new_rule["eligibility_decay_bursts"] = int(eligibility_decay_bursts)
            if modulators:
                new_rule["modulators"] = [str(m) for m in modulators]
            if max_weight is not None:
                try:
                    mw = float(max_weight)
                except (TypeError, ValueError):
                    return {"error": "max_weight must be a number or None"}
                if mw != mw or mw <= 0.0:
                    return {
                        "error": (
                            f"max_weight must be strictly positive and not NaN; got {max_weight!r}"
                        )
                    }
                new_rule["max_weight"] = mw
            if plasticity_eta is not None:
                try:
                    pe = float(plasticity_eta)
                except (TypeError, ValueError):
                    return {"error": "plasticity_eta must be a number or None"}
                if pe != pe or pe <= 0.0 or not math.isfinite(pe):
                    return {
                        "error": (
                            "plasticity_eta must be finite and strictly positive; "
                            f"got {plasticity_eta!r}"
                        )
                    }
                new_rule["plasticity_eta"] = pe

            if replace_existing:
                rules: list[dict[str, Any]] = [new_rule]
            else:
                existing = await self.get_cortical_mapping(src_area_id, dst_area_id)
                rules = []
                if isinstance(existing, dict):
                    raw_rules = existing.get("rules")
                    if isinstance(raw_rules, list):
                        for r in raw_rules:
                            if isinstance(r, dict):
                                rules.append(r)
                rules.append(new_rule)

            mapping_update = await self.update_cortical_mapping(
                src_area=src_area_id,
                dst_area=dst_area_id,
                mapping_rules=rules,
            )
            return {
                **_refused(mapping_update),
                "morphology_create": morph_create,
                "mapping_update": mapping_update,
                "rule": new_rule,
                "patterns_count": len(patterns),
                "warnings": motor_warnings,
            }
        except Exception as e:
            logger.error("build_reflex_mapping failed: %s", e)
            return {"error": str(e)}

    async def build_stance_relative_mapping(
        self,
        src_area_id: str,
        dst_area_id: str,
        morphology_name: str,
        src_axis: str,
        src_bins: int,
        channels: list[dict[str, Any]],
        gain: float,
        src_fixed: list[Any] | None = None,
        deadband: float = 0.0,
        max_offset: float | None = None,
        src_center: float | None = None,
        joint_range: list[float] | None = None,
        dst_depth: int | None = None,
        n_stance_voxels: int = 0,
        coactive_z: int | dict[Any, Any] | str | None = None,
        dry_run: bool = True,
        postsynaptic_current_multiplier: int = 1,
        synaptic_delay_bursts: int = 1,
        replace_existing: bool = False,
    ) -> dict[str, Any]:
        """Compile stance-relative motor targets and (unless ``dry_run``) wire them.

        Joint units in, OPU z bins out (see ``stance_mapping.compile_stance_offset_rows``).
        The bin rule is the destination OPU's registered coding (FEAGI's coder through
        ``feagi_python_ffi``), read from the agent device registrations; ``dst_depth``, when
        given, must equal the area's z depth (it is read from the area record otherwise).
        Returns ``voxel_mappings``, ``table_text``, ``table``, ``stance`` (the continuous
        stance voxel per channel) and ``warnings``; with ``dry_run=False`` also the
        :meth:`build_reflex_mapping` result under ``build``.
        """
        try:
            record = await self._area_record(dst_area_id)
            if record is None:
                return {"error": "invalid_stance_mapping", "message": "dst area not found"}
            _, owner, _ = await self._registered_owner(record, None, None)
            depth = owner.coding.depth
            if dst_depth is not None and int(dst_depth) != depth:
                return {
                    "error": "invalid_stance_mapping",
                    "message": f"dst_depth {dst_depth} differs from the area's z depth {depth}",
                }
            compiled = compile_stance_offset_rows(
                src_axis=src_axis,
                src_bins=int(src_bins),
                src_fixed=list(src_fixed) if src_fixed else ["*", "*", "*"],
                channels=channels,
                coding=owner.coding,
                gain=float(gain),
                deadband=float(deadband),
                max_offset=max_offset,
                src_center=src_center,
                joint_range=joint_range,
                n_stance_voxels=int(n_stance_voxels),
                coactive_z=coactive_z,
            )
        except (ValueError, KeyError, TypeError) as e:
            return {"error": "invalid_stance_mapping", "message": str(e)}
        compiled["dst_depth"] = int(depth)
        compiled["dry_run"] = bool(dry_run)
        if dry_run:
            return compiled
        if not compiled["voxel_mappings"]:
            return {**compiled, "error": "no_rows", "message": "every src bin is in the deadband"}
        compiled["build"] = await self.build_reflex_mapping(
            src_area_id=src_area_id,
            dst_area_id=dst_area_id,
            morphology_name=morphology_name,
            voxel_mappings=compiled["voxel_mappings"],
            postsynaptic_current_multiplier=postsynaptic_current_multiplier,
            synaptic_delay_bursts=synaptic_delay_bursts,
            replace_existing=replace_existing,
        )
        return compiled

    async def auto_polarity_probe(
        self,
        opu_id: str,
        sensor_id: str | None = None,
        columns: list[int] | str | None = None,
        intensity_z: int = 5,
        repeats: int = 3,
        settle_ms: int = 400,
        include_mujoco_physics: bool = False,
        controller_id: str = "mujoco",
        readout: str = "sensor",
        bursts: int = 5,
        min_rise: float = 1e-3,
        detail_path: str | None = None,
        agent_id: str | None = None,
        max_listed: int = 25,
        rest_ms: int = 200,
    ) -> dict[str, Any]:
        """Force-fire each column of an OPU and report the sensor delta it produces.

        ``readout="actuators"`` runs the motor channel check instead (see
        :meth:`motor_channel_check`): per channel, which MuJoCo actuator's command rose.

        For each ``x`` in ``columns``: stimulate ``(x, 0, intensity_z)`` for ``repeats``
        bursts, wait ``settle_ms``, then compare the latest sensor snapshot for
        ``sensor_id`` against the pre-stimulation baseline. Useful for discovering
        which OPU column drives an actuator in which physical direction without
        having to hand-decode encoder voxels.

        Set ``include_mujoco_physics=True`` to append
        :meth:`embodiment_get_physics_state` after each column (actuator
        ``ctrl`` / joint ``qpos``) so the probe is grounded in MuJoCo, not just
        FEAGI’s sensor frame.

        IMPORTANT: This requires the embodiment agent to be subscribed to motor
        output for ``opu_id``. If no agent is subscribed, the cart will not move
        and the deltas will be zero.

        Args:
            opu_id: Base64 OPU cortical ID to probe (e.g. cart motor).
            sensor_id: Base64 IPU cortical ID to observe (e.g. cart-velocity sensor).
            columns: List of x-coordinates to probe. Defaults to ``[0, 1]``.
            intensity_z: Z coordinate to use during stimulation.
            repeats: Number of force-fire stimuli per column.
            settle_ms: Time to wait between stimulation and post-stim snapshot.
            include_mujoco_physics: If True, capture MuJoCo state via the controller
                introspection server (requires a discoverable URL).
            controller_id: Introspection bundle id when using physics capture.

        Returns:
            Dict with ``baseline``, per-column probe results (``stim_xyz``,
            ``post_samples``, ``observed_z_shift``), and ``inferred_direction_map``
            mapping each probed column to a coarse ``"positive_z"`` / ``"negative_z"``
            / ``"no_change"`` label based on weighted z-centroid shift.
        """
        import asyncio

        if readout == "actuators":
            return await self.motor_channel_check(
                opu_id,
                columns,
                level_z=intensity_z,
                bursts=bursts,
                settle_ms=settle_ms,
                rest_ms=rest_ms,
                min_rise=min_rise,
                controller_id=controller_id,
                agent_id=agent_id,
                detail_path=detail_path,
                max_listed=max_listed,
            )
        if readout != "sensor":
            return {"error": "readout must be 'sensor' or 'actuators'"}
        if not sensor_id:
            return {"error": "sensor_id is required when readout is 'sensor'"}
        sensor_id = str(sensor_id)
        try:
            cols = [0, 1] if not columns or isinstance(columns, str) else [int(c) for c in columns]

            async def _sensor_centroid_z() -> float | None:
                snap = await self.get_sensor_snapshot_last(sensor_id, summary_only=False)
                if not isinstance(snap, dict) or "error" in snap:
                    return None
                areas = snap.get("areas")
                if not isinstance(areas, list) or not areas:
                    return None
                samples = areas[0].get("samples") if isinstance(areas[0], dict) else None
                if not isinstance(samples, list) or not samples:
                    return None
                total_w = 0.0
                weighted = 0.0
                for s in samples:
                    if not isinstance(s, dict):
                        continue
                    z_val = float(s.get("z", 0))
                    p = float(s.get("potential", 0.0))
                    if p <= 0:
                        continue
                    weighted += z_val * p
                    total_w += p
                return weighted / total_w if total_w > 0 else None

            baseline_z = await _sensor_centroid_z()
            baseline_physics: dict[str, Any] | None = None
            if include_mujoco_physics:
                baseline_physics = await self.embodiment_get_physics_state(
                    controller_id=controller_id
                )

            results: list[dict[str, Any]] = []
            for col in cols:
                stim_payload = {opu_id: [[col, 0, int(intensity_z)]] * max(1, int(repeats))}
                stim = await self.stimulate_areas(stim_payload, mode="force_fire")
                await asyncio.sleep(max(0, int(settle_ms)) / 1000.0)
                post_z = await _sensor_centroid_z()
                shift = None if baseline_z is None or post_z is None else (post_z - baseline_z)
                row: dict[str, Any] = {
                    "stim_xyz": [col, 0, int(intensity_z)],
                    "stimulation_result": stim,
                    "baseline_z_centroid": baseline_z,
                    "post_z_centroid": post_z,
                    "observed_z_shift": shift,
                }
                if include_mujoco_physics:
                    row["mujoco_physics_after"] = await self.embodiment_get_physics_state(
                        controller_id=controller_id
                    )
                results.append(row)

            inferred: dict[str, str] = {}
            shift_threshold = 0.25
            for r in results:
                key = f"col_{r['stim_xyz'][0]}"
                shift = r.get("observed_z_shift")
                if shift is None:
                    inferred[key] = "indeterminate"
                elif shift > shift_threshold:
                    inferred[key] = "positive_z"
                elif shift < -shift_threshold:
                    inferred[key] = "negative_z"
                else:
                    inferred[key] = "no_change"

            out: dict[str, Any] = {
                "opu_id": opu_id,
                "sensor_id": sensor_id,
                "columns": cols,
                "intensity_z": int(intensity_z),
                "repeats": int(repeats),
                "settle_ms": int(settle_ms),
                "baseline_z_centroid": baseline_z,
                "results": results,
                "inferred_direction_map": inferred,
            }
            if include_mujoco_physics and baseline_physics is not None:
                out["mujoco_physics_baseline"] = baseline_physics
            return out
        except Exception as e:
            logger.error("auto_polarity_probe failed: %s", e)
            return {"error": str(e)}

    async def motor_channel_check(
        self,
        opu_id: str,
        columns: list[int] | str | None,
        *,
        level_z: int,
        bursts: int,
        settle_ms: int,
        rest_ms: int,
        min_rise: float,
        controller_id: str,
        agent_id: str | None,
        detail_path: str | None,
        max_listed: int,
    ) -> dict[str, Any]:
        """Force-fire each channel of an OPU and read which actuator command rose.

        Per channel: read the controller's per-actuator command (``measure`` with
        ``actuators: true``, through :class:`MujocoSceneControl`), hold voxel
        ``(channel * x_per_channel, 0, level_z)`` with :meth:`hold_stimulus` (one call per burst;
        at least ``bursts`` triggers and at least ``MOTOR_CHECK_MIN_HOLD_S``), poll the actuator
        commands while the stimulus is held (a muscle's command drops when its neurons stop
        firing), read once more after the last call
        plus ``settle_ms`` (latched servo targets), and compare the largest rise of every
        actuator. The expected actuator comes from the registered unit that owns the OPU: only
        that unit's channel entries are kept (``actuator_name``, else ``channel_name`` /
        ``friendly_name``), so the large registration is read once and never returned.
        """
        try:
            ticket = self.stimulus_ticket()
            if isinstance(bursts, bool) or not isinstance(bursts, int) or bursts < 1:
                return {"error": "bursts must be an integer >= 1"}
            if isinstance(level_z, bool) or not isinstance(level_z, int) or level_z < 0:
                return {"error": "intensity_z must be an integer >= 0"}
            (area_id,), problem = await self._resolve_known_areas(opu_id)
            if problem:
                return {"error": problem}
            record = await self._area_record(area_id)
            if record is None:
                return {"error": f"cortical area {area_id} not found"}
            if str(record.get("cortical_group", "")).upper() != "OPU":
                return {"error": "the motor channel check applies to OPU areas"}
            count = channel_count(record)
            depth = channel_depth(record)
            if depth is not None and level_z >= depth:
                return {"error": f"intensity_z {level_z} is outside the channel depth {depth}"}
            per_device = record.get("cortical_dimensions_per_device")
            x_step = per_device[0] if isinstance(per_device, list) and per_device else 1
            x_step = x_step if isinstance(x_step, int) and x_step >= 1 else 1
            if columns is None or columns == "all":
                if count is None:
                    return {"error": "the area does not state its channel count; pass columns"}
                channels = list(range(count))
            elif isinstance(columns, list) and columns:
                channels = [int(c) for c in columns]
                if any(c < 0 or (count is not None and c >= count) for c in channels):
                    return {"error": f"columns must be in 0..{(count or 1) - 1}"}
            else:
                return {"error": "columns must be 'all' or a non-empty list of channel indices"}

            notes: list[str] = []
            expected: dict[int, str] = {}
            try:
                agents = await self._registration_agents("OPU", agent_id)
                _, match, _ = resolve_owner(agents, record, None)
                expected = expected_actuators(match.unit_definition)
                del agents
            except RegistrationError as e:
                notes.append(f"expected actuators unavailable: {e}")
            if not expected and not notes:
                notes.append("the registration names no actuator per channel")

            config = await self.get_burst_engine_config()
            interval = config.get("burst_interval_seconds") if isinstance(config, dict) else None
            if not isinstance(interval, (int, float)) or interval <= 0:
                return {"error": "burst_interval_seconds unavailable from the neural engine"}

            control = MujocoSceneControl()

            async def _read_commands() -> dict[str, float] | str:
                outcome = await control.measure_bodies([], [], controller_id, actuators=True)
                if not outcome.get("ok"):
                    return str(outcome.get("error") or "measure failed")
                result = outcome.get("result")
                cmds = result.get("actuators") if isinstance(result, dict) else None
                if not isinstance(cmds, dict) or not cmds:
                    return "the controller's measure returned no actuators (older controller pack?)"
                return {str(k): float(v) for k, v in cmds.items()}

            async def _read_commands_checked() -> dict[str, float]:
                got = await _read_commands()
                if isinstance(got, str):
                    raise RuntimeError(got)
                return got

            first = await _read_commands()
            if isinstance(first, str):
                return {"error": "controller_readout_unavailable", "message": first}
            # Hold long enough to cover the controller's apply latency (and a few reads).
            hold_bursts = max(bursts, math.ceil(MOTOR_CHECK_MIN_HOLD_S / float(interval)))
            hold_cap = max(1, math.ceil(STIMULATION_HOLD_MAX_MS / 1000.0 / interval))
            hold_bursts = min(hold_bursts, hold_cap)
            actuator_names = sorted(first)

            rows: list[dict[str, Any]] = []
            cancelled = False
            for ch in channels:
                if cancelled := self.all_stimuli_cancelled_since(ticket):
                    break
                x = ch * x_step
                row: dict[str, Any] = {"channel": ch, "x": x}
                try:
                    await asyncio.sleep(max(0, int(rest_ms)) / 1000.0)
                    pre = await _read_commands()
                    if isinstance(pre, str):
                        raise RuntimeError(pre)
                    if cancelled := self.all_stimuli_cancelled_since(ticket):
                        break
                    hold = await self.hold_stimulus(
                        area_id, [[x, 0, level_z]], (hold_bursts - 0.5) * float(interval)
                    )
                    if not hold.get("success"):
                        raise RuntimeError(f"stimulus failed: {hold.get('error')}")
                    try:
                        if hold.get("triggers") != hold_bursts:
                            raise RuntimeError(
                                f"hold has {hold.get('triggers')} triggers, not {hold_bursts}"
                            )
                        # Read while the stimulus is still held: a non-latched actuator's command
                        # falls back when its neurons stop firing, so a later read misses it.
                        samples, ended = await self._sample_commands_during_hold(
                            _read_commands, int(hold["hold_id"]), float(interval), hold_bursts
                        )
                        if ended == "deadline":
                            notes.append(
                                f"channel {ch}: the hold ran out of time before every call was sent"
                            )
                    finally:
                        # A failed or cancelled check must not leave the channel firing.
                        await self.cancel_stimulus(int(hold["hold_id"]))
                    await asyncio.sleep(max(0, int(settle_ms)) / 1000.0)
                    # The settled read keeps the check valid for latched targets.
                    samples.append(await _read_commands_checked())
                    deltas = max_command_deltas(pre, samples)
                    row.update(classify_channel(deltas, expected.get(ch), float(min_rise)))
                    row["deltas"] = deltas
                except Exception as e:  # one bad channel must not end the sweep
                    row.update({"status": "failed", "error": str(e), "expected": expected.get(ch)})
                rows.append(row)
            cancelled = cancelled or self.all_stimuli_cancelled_since(ticket)

            reply: dict[str, Any] = {
                "opu_id": area_id,
                "readout": "actuators",
                "controller_id": controller_id,
                "actuator_count": len(actuator_names),
                "stimulus": {
                    "level_z": level_z,
                    "bursts": bursts,
                    "burst_interval_seconds": interval,
                },
                "min_rise": min_rise,
                **compact_reply(rows, max_listed),
            }
            if cancelled:
                reply["cancelled"] = True
                notes.append(
                    f"cancel_stimulus stopped the check after {len(rows)} of "
                    f"{len(channels)} channels"
                )
            if notes:
                reply["notes"] = notes
            if detail_path:
                matrix = build_matrix(actuator_names, rows)
                try:
                    out_path = Path(detail_path).expanduser()
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(json.dumps({**reply, **matrix}))
                    reply["detail_path"] = str(out_path)
                except OSError as e:
                    reply["detail_error"] = f"could not write detail_path: {e}"
            return reply
        except Exception as e:
            logger.error("motor_channel_check failed: %s", e)
            return {"error": str(e)}

    async def _sample_commands_during_hold(
        self, read: Any, hold_id: int, interval: float, bursts: int
    ) -> tuple[list[dict[str, float]], str]:
        """Read the actuator commands until the hold ends; the reads and why it ended.

        A hold that ended at its deadline missed steps, which is accepted.
        """
        deadline = time.monotonic() + (bursts + 5) * interval * 2.0 + 2.0
        samples: list[dict[str, float]] = []
        while time.monotonic() < deadline:
            hold = await self.get_stimulus_hold(hold_id)
            got = await read()
            if isinstance(got, str):
                raise RuntimeError(got)
            samples.append(got)
            if hold.get("state") != "active":
                ended = str(hold.get("ended"))
                if hold.get("state") != "finished" and ended != "deadline":
                    raise RuntimeError(f"stimulus ended early: {ended}")
                return samples, ended
            await asyncio.sleep(0)  # let the stimulus loop send even if ``read`` never waits
        raise RuntimeError("timed out waiting for the stimulus to finish")

    # ------------------------------------------------------------------
    # Controller bridge discovery
    # ------------------------------------------------------------------

    async def list_controller_bridges(self) -> dict[str, Any]:
        """List active controller bridges from descriptors and agent registry.

        Scans the runtime introspection directory for descriptor files written
        by feagi-desktop when launching controllers, then joins each descriptor
        to ``/v1/agent/list`` by exact ``agent_id`` (opaque base64
        AgentDescriptor). Substring matching on ``controller_id`` is not used.

        Returns:
            ``controllers`` with registration flags, plus ``registered_agents``
            (id + name) from the capability registry.
        """
        descriptors = discover_all_endpoints()
        agents_resp = await self.get_registered_agents()
        agent_ids: list[str] = (
            list(agents_resp.get("agent_ids", [])) if isinstance(agents_resp, dict) else []
        )
        agents_by_id: dict[str, dict[str, Any]] = {}
        registered_agents: list[dict[str, Any]] = []
        if isinstance(agents_resp, dict):
            raw_agents = agents_resp.get("agents")
            if isinstance(raw_agents, list):
                for raw_agent in raw_agents:
                    if isinstance(raw_agent, dict) and isinstance(raw_agent.get("agent_id"), str):
                        registered_agents.append(raw_agent)
                        agents_by_id[raw_agent["agent_id"]] = raw_agent

        controllers: list[dict[str, Any]] = []
        for desc in descriptors:
            entry: dict[str, Any] = {
                "controller_id": desc.controller_id,
                "introspection_url": desc.url,
                "host": desc.host,
                "port": desc.port,
                "pid": desc.pid,
                "controller_version": desc.controller_version,
                "started_at": desc.started_at,
                "descriptor_path": desc.descriptor_path,
                "descriptor_agent_id": desc.agent_id,
            }
            matching_agents = match_descriptor_to_registered_agents(
                desc.agent_id, agent_ids, registered_agents
            )
            entry["matching_agent_ids"] = matching_agents
            entry["agent_registered"] = len(matching_agents) > 0
            if matching_agents:
                matched = agents_by_id.get(matching_agents[0], {})
                entry["matched_agent_id"] = matching_agents[0]
                matched_name = matched.get("agent_name")
                if isinstance(matched_name, str) and matched_name:
                    entry["matched_agent_name"] = matched_name
            controllers.append(entry)

        result: dict[str, Any] = {
            "controllers": controllers,
            "total_descriptors": len(descriptors),
            "registered_agent_ids": agent_ids,
            "registered_agents": registered_agents,
        }
        if isinstance(agents_resp, dict) and agents_resp.get("capabilities_error"):
            result["capabilities_error"] = agents_resp["capabilities_error"]
        return result

    @staticmethod
    def _strip_ansi_codes(line: str) -> str:
        """Drop ANSI escape sequences so log parsing is deterministic."""
        return _ANSI_ESCAPE_RE.sub("", line)

    @staticmethod
    def _parse_line_timestamp_ms(clean_line: str) -> int | None:
        """Parse FEAGI/desktop log timestamp into unix milliseconds."""
        iso_match = _ISO_TS_RE.search(clean_line)
        if iso_match:
            raw_ts = iso_match.group("ts")
            try:
                parsed = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                return int(parsed.timestamp() * 1000)
            except ValueError:
                return None

        local_match = _LOCAL_TS_RE.search(clean_line)
        if local_match:
            raw_local = local_match.group("ts")
            for fmt in ("%Y-%m-%d %H:%M:%S,%f",):
                try:
                    parsed_local = datetime.strptime(raw_local, fmt)
                    parsed_utc = parsed_local.replace(tzinfo=timezone.utc)
                    return int(parsed_utc.timestamp() * 1000)
                except ValueError:
                    continue
        return None

    @staticmethod
    def _runtime_root_candidates() -> list[Path]:
        """Return runtime roots in precedence order."""
        raw_override = str(os.environ.get("FEAGI_RUNTIME_ROOT", "")).strip()
        if raw_override:
            return [Path(raw_override).expanduser()]
        return [Path.home() / ".feagi-staging", Path.home() / ".feagi"]

    @classmethod
    def _latest_runtime_session_dir(cls) -> Path | None:
        """Find the newest desktop runtime log session directory."""
        newest: tuple[float, Path] | None = None
        for root in cls._runtime_root_candidates():
            sessions_root = root / "logs" / "neurorobotics-studio" / "fds_runtime_logs"
            if not sessions_root.is_dir():
                continue
            for child in sessions_root.iterdir():
                if not child.is_dir() or not child.name.startswith("session_"):
                    continue
                try:
                    mtime = child.stat().st_mtime
                except OSError:
                    continue
                if newest is None or mtime > newest[0]:
                    newest = (mtime, child)
        return newest[1] if newest is not None else None

    @staticmethod
    def _explicit_feagi_log_file() -> Path | None:
        """Return ``FEAGI_LOG_FILE`` when set. Empty means the env is unset."""
        raw = str(os.environ.get("FEAGI_LOG_FILE", "")).strip()
        if not raw:
            return None
        return Path(raw).expanduser()

    async def _probe_health_check_async(
        self, probe_timeout_seconds: float
    ) -> tuple[bool, str | None, str]:
        """Async health probe used by ``diagnose_feagi_runtime``."""
        endpoint = f"{self.base_url}/v1/system/health_check"
        try:
            response = await self._client.get(endpoint, timeout=probe_timeout_seconds)
        except Exception as exc:
            payload = self._request_exception_payload(endpoint=endpoint, exception=exc)
            return False, str(payload.get("error_type")), endpoint
        if response.status_code == 200:
            return True, None, endpoint
        return False, f"http_{response.status_code}", endpoint

    async def _classify_ring_buffer_tail(
        self, probe_timeout_seconds: float
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Classify the HTTP ring buffer. Does not return raw records."""
        endpoint = f"{self.base_url}/v1/system/log_tail"
        check: dict[str, Any] = {"kind": KIND_RING, "endpoint": endpoint}
        try:
            response = await self._client.get(
                endpoint,
                params={"limit": str(RING_TAIL_LIMIT)},
                timeout=probe_timeout_seconds,
            )
        except Exception as exc:
            payload = self._request_exception_payload(endpoint=endpoint, exception=exc)
            check["status"] = STATUS_RING_FAILED
            check["error_type"] = payload.get("error_type")
            return None, check
        if response.status_code != 200:
            check["status"] = STATUS_RING_FAILED
            check["error_type"] = f"http_{response.status_code}"
            return None, check
        payload = _as_json_dict(response.json())
        if payload.get("enabled") is False:
            check["status"] = STATUS_RING_DISABLED
            check["capacity"] = payload.get("capacity")
            return None, check
        records = payload.get("records")
        if not isinstance(records, list):
            records = []
        diagnosis = classify_feagi_core_log_lines(lines_from_log_tail_records(records))
        check["status"] = STATUS_USED
        check["event_count"] = diagnosis["event_count"]
        check["returned"] = len(records)
        return diagnosis, check

    async def diagnose_feagi_runtime(self, probe_timeout_seconds: float) -> dict[str, Any]:
        """Classify a dead or stalled FEAGI process from local logs plus a short probe.

        Local files are read first so a process that already exited still yields
        a cause. When ``feagi-core.log`` is missing, desktop and ``FEAGI_LOG_FILE``
        are classified next. If those have no FEAGI markers and HTTP answers,
        the ring buffer is classified. The health probe uses
        ``probe_timeout_seconds`` instead of the client-wide HTTP timeout.
        """
        session_dir = self._latest_runtime_session_dir()
        candidates = local_log_candidate_paths(
            session_dir=session_dir,
            explicit_log_file=self._explicit_feagi_log_file(),
        )
        log_diagnosis, paths_checked, log_source, log_path = select_local_log_diagnosis(
            candidates,
            LOG_READ_MAX_BYTES,
        )

        http_reachable, http_error_type, endpoint = await self._probe_health_check_async(
            probe_timeout_seconds
        )
        if log_diagnosis is None and http_reachable:
            ring_diagnosis, ring_check = await self._classify_ring_buffer_tail(
                probe_timeout_seconds
            )
            paths_checked.append(ring_check)
            if ring_diagnosis is not None and int(ring_diagnosis["event_count"]) > 0:
                log_diagnosis = ring_diagnosis
                log_source = KIND_RING

        report = combine_runtime_diagnosis(
            log_diagnosis=log_diagnosis,
            http_reachable=http_reachable,
            http_error_type=http_error_type,
        )
        report["probe_timeout_seconds"] = probe_timeout_seconds
        report["health_endpoint"] = endpoint
        report["session_dir"] = str(session_dir) if session_dir is not None else None
        report["log_source"] = log_source
        report["paths_checked"] = paths_checked
        if log_path is not None:
            report["feagi_core_log"] = str(log_path)
        if log_diagnosis is None:
            report["log_missing_reason"] = log_missing_reason(paths_checked)
        # Upload/body-limit failures leave health "healthy"; surface the last
        # failed mutation in one call so agents skip a second round-trip.
        if http_reachable:
            last_failed = await self.get_last_failed_mutation()
            if "error" not in last_failed:
                report["last_failed_mutation"] = last_failed.get("mutation")
        return report

    @classmethod
    def _collect_lifecycle_events_from_log(
        cls,
        log_path: Path,
        source: str,
        controller_id: str,
    ) -> list[dict[str, Any]]:
        """Extract lifecycle events from one log file."""
        lowered_id = controller_id.lower()
        events: list[dict[str, Any]] = []
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return events

        for idx, raw in enumerate(lines, start=1):
            clean = cls._strip_ansi_codes(raw)
            low = clean.lower()
            kind: str | None = None

            if source == "desktop":
                if f"stopping controller: {lowered_id}" in low:
                    kind = "controller_stop_requested"
                elif "controller stopped" in low:
                    kind = "controller_stopped"
                elif "experiment/run/stop" in low:
                    kind = "experiment_stop_posted"
                elif f"cleared descriptor for {lowered_id}" in low:
                    kind = "introspection_descriptor_cleared"
                elif f"launching controller: {lowered_id}" in low:
                    kind = "controller_launch_requested"
            else:
                if "[recovery] observed health event: feagi_unreachable" in low:
                    kind = "recovery_feagi_unreachable"
                elif "[recovery] observed health event: feagi_back_online" in low:
                    kind = "recovery_feagi_back_online"
                elif "[recovery] reconnect requested" in low:
                    kind = "recovery_reconnect_requested"
                elif "[recovery] reconnect succeeded" in low:
                    kind = "recovery_reconnect_succeeded"
                elif "disconnect: start" in low:
                    kind = "sdk_disconnect_start"
                elif "disconnect: complete" in low:
                    kind = "sdk_disconnect_complete"
                elif "connect: complete" in low:
                    kind = "sdk_connect_complete"

            if kind is None:
                continue

            ts_ms = cls._parse_line_timestamp_ms(clean)
            events.append(
                {
                    "kind": kind,
                    "timestamp_ms": ts_ms,
                    "source": source,
                    "line_number": idx,
                    "log_path": str(log_path),
                    "message": clean.strip(),
                }
            )
        return events

    async def get_controller_lifecycle_events(
        self,
        controller_id: str = "mujoco",
        since_ts_ms: int | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        """Read controller/desktop logs and return normalized lifecycle events."""
        if not controller_id.strip():
            return {"error": "controller_id must be non-empty"}
        safe_limit = max(1, min(int(limit), 2000))
        session_dir = self._latest_runtime_session_dir()
        if session_dir is None:
            return {
                "controller_id": controller_id,
                "events": [],
                "total_events": 0,
                "session_dir": None,
                "message": "No runtime log sessions found.",
            }

        desktop_log = session_dir / "neurorobotics-studio" / "neurorobotics-studio.log"
        controller_log = session_dir / "controllers" / f"{controller_id}.log"
        events = []
        events.extend(
            self._collect_lifecycle_events_from_log(
                desktop_log,
                source="desktop",
                controller_id=controller_id,
            )
        )
        events.extend(
            self._collect_lifecycle_events_from_log(
                controller_log,
                source="controller",
                controller_id=controller_id,
            )
        )

        if since_ts_ms is not None:
            since_val = int(since_ts_ms)
            events = [
                e
                for e in events
                if e.get("timestamp_ms") is not None and int(e["timestamp_ms"]) >= since_val
            ]

        events.sort(
            key=lambda e: (
                int(e["timestamp_ms"]) if e.get("timestamp_ms") is not None else -1,
                str(e.get("source", "")),
                int(e.get("line_number", 0)),
            )
        )
        if len(events) > safe_limit:
            events = events[-safe_limit:]
        return {
            "controller_id": controller_id,
            "session_dir": str(session_dir),
            "desktop_log": str(desktop_log),
            "controller_log": str(controller_log),
            "since_ts_ms": since_ts_ms,
            "limit": safe_limit,
            "total_events": len(events),
            "events": events,
        }

    async def get_experiment_stop_cause(
        self,
        controller_id: str = "mujoco",
        since_ts_ms: int | None = None,
        limit: int = 300,
    ) -> dict[str, Any]:
        """Infer likely stop cause from lifecycle event chronology."""
        lifecycle = await self.get_controller_lifecycle_events(
            controller_id=controller_id,
            since_ts_ms=since_ts_ms,
            limit=limit,
        )
        if "error" in lifecycle:
            return lifecycle

        events = lifecycle.get("events", [])
        if not isinstance(events, list) or not events:
            return {
                **lifecycle,
                "stop_detected": False,
                "likely_cause": "no_stop_events_found",
            }

        stop_markers = {
            "controller_stop_requested",
            "experiment_stop_posted",
            "controller_stopped",
        }
        stop_idx = None
        for idx in range(len(events) - 1, -1, -1):
            if isinstance(events[idx], dict) and events[idx].get("kind") in stop_markers:
                stop_idx = idx
                break
        if stop_idx is None:
            return {
                **lifecycle,
                "stop_detected": False,
                "likely_cause": "no_stop_events_found",
            }

        stop_event = events[stop_idx]
        evidence = [stop_event]
        likely_cause = "manual_or_external_stop_command"
        stop_ts = stop_event.get("timestamp_ms")
        window_ms = 30000
        for idx in range(stop_idx - 1, -1, -1):
            prev = events[idx]
            if not isinstance(prev, dict):
                continue
            prev_kind = str(prev.get("kind", ""))
            prev_ts = prev.get("timestamp_ms")
            if (
                isinstance(stop_ts, int)
                and isinstance(prev_ts, int)
                and stop_ts - prev_ts > window_ms
            ):
                break
            if prev_kind in {
                "recovery_feagi_unreachable",
                "recovery_feagi_back_online",
                "recovery_reconnect_requested",
                "sdk_disconnect_start",
                "sdk_disconnect_complete",
            }:
                evidence.append(prev)
                likely_cause = "recovery_reconnect_transition_then_stop"

        evidence.reverse()
        return {
            **lifecycle,
            "stop_detected": True,
            "likely_cause": likely_cause,
            "stop_event": stop_event,
            "evidence_events": evidence,
        }

    async def get_agent_joint_map(self, agent_id: str) -> dict[str, Any]:
        """Extract a focused actuator-to-OPU mapping from device registrations.

        Parses both legacy ``output_units`` and current
        ``output_units_and_decoder_properties`` registration shapes and
        produces a flat channel list with cortical IDs, group/channel indices,
        control modes, and value ranges when provided.

        Musculoskeletal muscle/tendon servos often have an empty ``joint_name``
        and identify the channel via ``actuator_name`` / ``source_entity``.
        Those channels are included with ``channel_kind="muscle"``.

        Args:
            agent_id: Agent identifier (from ``get_registered_agents``).

        Returns:
            ``joints`` list and ``opu_cortical_ids`` set for stimulation targeting.
        """
        reg_resp = await self.get_agent_device_registrations(agent_id)
        if "error" in reg_resp:
            return reg_resp

        dev_reg = reg_resp.get("device_registrations", {})
        if not isinstance(dev_reg, dict):
            return {"error": "no device_registrations found", "agent_id": agent_id}

        output_units = dev_reg.get("output_units", {})
        if not isinstance(output_units, dict):
            output_units = {}
        output_units_decoders = dev_reg.get("output_units_and_decoder_properties", {})
        if not isinstance(output_units_decoders, dict):
            output_units_decoders = {}

        area_index_by_unit: dict[int, list[dict[str, Any]]] = {}
        for area in await self.list_cortical_areas():
            if not isinstance(area, dict):
                continue
            if str(area.get("cortical_group", "")).upper() != "OPU":
                continue
            unit_id = area.get("unit_id")
            if not isinstance(unit_id, int):
                continue
            area_index_by_unit.setdefault(unit_id, []).append(area)
        for unit_areas in area_index_by_unit.values():
            unit_areas.sort(key=lambda a: sid if isinstance(sid := a.get("subunit_id"), int) else 0)

        joints: list[dict[str, Any]] = []
        opu_cortical_ids: set[str] = set()

        for device_type, groups in output_units.items():
            if not isinstance(groups, dict):
                continue
            for group_id, group_data in groups.items():
                if not isinstance(group_data, dict):
                    continue
                cortical_id = group_data.get("cortical_id", "")
                if cortical_id:
                    opu_cortical_ids.add(cortical_id)
                channels = group_data.get("channels", {})
                if not isinstance(channels, dict):
                    continue
                for channel_idx, channel_data in channels.items():
                    if not isinstance(channel_data, dict):
                        continue
                    normalized_channel = (
                        int(channel_idx) if str(channel_idx).isdigit() else channel_idx
                    )
                    joint_name = channel_data.get(
                        "custom_name",
                        channel_data.get("name", f"joint_{channel_idx}"),
                    )
                    if not isinstance(joint_name, str) or not joint_name:
                        joint_name = f"joint_{channel_idx}"
                    actuator_name = _nonempty_str(channel_data.get("actuator_name"))
                    driven_joint = _nonempty_str(channel_data.get("joint_name"))
                    source_entity = _nonempty_str(channel_data.get("source_entity"))
                    channel_kind = _classify_output_channel(
                        device_type=str(device_type),
                        joint_name=driven_joint or (joint_name if joint_name else None),
                        actuator_name=actuator_name,
                    )
                    joint: dict[str, Any] = {
                        "device_type": device_type,
                        "group_id": group_id,
                        "channel_index": normalized_channel,
                        "cortical_id": cortical_id,
                        "joint_name": joint_name,
                        "channel_kind": channel_kind,
                        "control_mode": channel_data.get("control_mode", "unknown"),
                    }
                    if actuator_name:
                        joint["actuator_name"] = actuator_name
                    if source_entity:
                        joint["source_entity"] = source_entity
                    if driven_joint:
                        joint["driven_joint"] = driven_joint
                    min_val = channel_data.get("min_value")
                    max_val = channel_data.get("max_value")
                    if min_val is not None:
                        joint["min_value"] = min_val
                    if max_val is not None:
                        joint["max_value"] = max_val
                    joints.append(joint)

        subtype_hint_by_device: dict[str, str] = {
            "PositionalServo": "opse",
            "Muscle": "omus",
            "SpatialPointer": "optr",
            "RotaryServo": "opse",
            "MiscData": "omis",
        }
        for device_type, group_entries in output_units_decoders.items():
            if not isinstance(group_entries, list):
                continue
            subtype_hint = subtype_hint_by_device.get(device_type, "")
            for entry_idx, entry in enumerate(group_entries):
                if not isinstance(entry, list) or not entry:
                    continue
                meta = entry[0]
                decoder_cfg = entry[1] if len(entry) > 1 else {}
                if not isinstance(meta, dict):
                    continue

                cortical_id = ""
                raw_cortical_id = meta.get("cortical_id")
                if isinstance(raw_cortical_id, str):
                    cortical_id = raw_cortical_id

                unit_index = meta.get("cortical_unit_index")
                candidate_areas: list[dict[str, Any]] = []
                if isinstance(unit_index, int):
                    candidate_areas = area_index_by_unit.get(unit_index, [])
                if not cortical_id and candidate_areas:
                    if subtype_hint:
                        subtype_matches = [
                            a
                            for a in candidate_areas
                            if str(a.get("cortical_subtype", "")).lower() == subtype_hint
                        ]
                    else:
                        subtype_matches = candidate_areas
                    if subtype_matches:
                        selected_area = (
                            subtype_matches[entry_idx]
                            if entry_idx < len(subtype_matches)
                            else subtype_matches[0]
                        )
                        selected_cortical_id = selected_area.get("cortical_id")
                        if isinstance(selected_cortical_id, str):
                            cortical_id = selected_cortical_id
                if cortical_id:
                    opu_cortical_ids.add(cortical_id)

                io_flags = meta.get("io_configuration_flags", {})
                control_mode = "unknown"
                if isinstance(io_flags, dict):
                    frame_mode = io_flags.get("frame_change_handling")
                    if isinstance(frame_mode, str) and frame_mode:
                        control_mode = frame_mode

                min_value = None
                max_value = None
                if isinstance(decoder_cfg, dict):
                    for range_key in ("min", "min_value", "minimum"):
                        maybe_min = _extract_wrapped_value(decoder_cfg.get(range_key))
                        if isinstance(maybe_min, (int, float)):
                            min_value = float(maybe_min)
                            break
                    for range_key in ("max", "max_value", "maximum"):
                        maybe_max = _extract_wrapped_value(decoder_cfg.get(range_key))
                        if isinstance(maybe_max, (int, float)):
                            max_value = float(maybe_max)
                            break

                device_grouping = meta.get("device_grouping", [])
                if not isinstance(device_grouping, list):
                    device_grouping = []
                for channel_idx, channel in enumerate(device_grouping):
                    if not isinstance(channel, dict):
                        continue
                    channel_index: int | str = channel_idx
                    override = channel.get("channel_index_override")
                    if isinstance(override, int):
                        channel_index = override

                    device_props = channel.get("device_properties", {})
                    if not isinstance(device_props, dict):
                        device_props = {}
                    driven_joint = _nonempty_str(device_props.get("joint_name"))
                    actuator_name = _nonempty_str(device_props.get("actuator_name"))
                    source_entity = _nonempty_str(device_props.get("source_entity"))
                    # FEAGI no longer keeps bundle_id; the unit carries the same name
                    bundle_id = _nonempty_str(device_props.get("bundle_id")) or _nonempty_str(
                        meta.get("friendly_name")
                    )
                    name_candidates = [
                        actuator_name,
                        source_entity,
                        driven_joint,
                        _nonempty_str(channel.get("friendly_name")),
                        _nonempty_str(meta.get("friendly_name")),
                    ]
                    joint_name = next(
                        (name for name in name_candidates if name),
                        f"{device_type}_{channel_idx}",
                    )
                    channel_kind = _classify_output_channel(
                        device_type=str(device_type),
                        joint_name=driven_joint,
                        actuator_name=actuator_name,
                    )

                    group_id_decoder: int | str = (
                        unit_index if isinstance(unit_index, int) else "unknown"
                    )
                    joint_decoder: dict[str, Any] = {
                        "device_type": device_type,
                        "group_id": group_id_decoder,
                        "channel_index": channel_index,
                        "cortical_id": cortical_id,
                        "joint_name": joint_name,
                        "channel_kind": channel_kind,
                        "control_mode": control_mode,
                    }
                    if actuator_name:
                        joint_decoder["actuator_name"] = actuator_name
                    if source_entity:
                        joint_decoder["source_entity"] = source_entity
                    if driven_joint:
                        joint_decoder["driven_joint"] = driven_joint
                    if bundle_id:
                        joint_decoder["bundle_id"] = bundle_id
                    if min_value is not None:
                        joint_decoder["min_value"] = min_value
                    if max_value is not None:
                        joint_decoder["max_value"] = max_value
                    joints.append(joint_decoder)

        kind_counts: dict[str, int] = {}
        for joint in joints:
            kind = joint.get("channel_kind", "other")
            if not isinstance(kind, str) or not kind:
                kind = "other"
            kind_counts[kind] = kind_counts.get(kind, 0) + 1

        return {
            "agent_id": agent_id,
            "joints": joints,
            "opu_cortical_ids": sorted(opu_cortical_ids),
            "total_joints": len(joints),
            "channel_kind_counts": kind_counts,
        }

    async def _registration_agents(
        self, group: str, agent_id: str | None
    ) -> dict[str, dict[str, Any]]:
        """Normalized device registrations per agent that drives IPU or OPU areas, one read.

        Reads ``/v1/agent/capabilities/all`` once; with ``agent_id`` omitted every agent that
        reports the direction (``motor`` for OPU, ``sensory`` for IPU) is included. Raises
        :class:`~feagi_mcp.registration_units.RegistrationError` with the reason.
        """
        flag = "motor" if str(group).upper() == "OPU" else "sensory"
        caps = await self.list_agent_capabilities_all(include_device_registrations=True)
        if "error" in caps and not any(isinstance(v, dict) for v in caps.values()):
            raise RegistrationError(f"agent capabilities could not be read: {caps['error']}")
        agents: dict[str, dict[str, Any]] = {}
        for candidate, data in caps.items():
            if not isinstance(data, dict) or (agent_id is not None and candidate != agent_id):
                continue
            capabilities = data.get("capabilities")
            if agent_id is None and not (
                isinstance(capabilities, dict) and capabilities.get(flag) is True
            ):
                continue
            agents[candidate] = collect_device_registrations(data)
        if agent_id is not None and agent_id not in agents:
            raise RegistrationError(f"agent {agent_id} is not registered")
        return agents

    async def _registered_owner(
        self, area: dict[str, Any], channel: int | None, agent_id: str | None
    ) -> tuple[str, UnitMatch, ChannelRegistration | None]:
        """The agent registration that drives an IPU/OPU area (and channel).

        Raises :class:`~feagi_mcp.registration_units.RegistrationError` with the reason.
        """
        agents = await self._registration_agents(str(area.get("cortical_group", "")), agent_id)
        return resolve_owner(agents, area, channel)

    async def _area_record(self, area_id: str) -> dict[str, Any] | None:
        """The detailed cortical-area record for an id, or ``None`` when it is not listed."""
        areas = await self.list_cortical_areas()
        return next(
            (a for a in areas if isinstance(a, dict) and a.get("cortical_id") == area_id), None
        )

    async def convert_io_value(
        self,
        area: str,
        channel: int,
        bin: int | None = None,  # noqa: A002 - public parameter name of the MCP tool
        fraction: float | None = None,
        value: float | None = None,
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        """Convert one I/O channel's z bin, fraction or physical value into the others.

        Exactly one of ``bin`` / ``fraction`` / ``value``. The bin rule is FEAGI's coder
        (``feagi_python_ffi``, see :mod:`feagi_mcp.percentage_coding`) bound to the unit the
        agent's device registration states for the area; the physical value uses the channel's
        registered ``physical_range`` only, otherwise ``value`` is null and ``unit`` unknown.
        """
        try:
            problem = validate_conversion_input(bin, fraction, value)
            if problem:
                return {"error": problem}
            if isinstance(channel, bool) or not isinstance(channel, int) or channel < 0:
                return {"error": "channel must be an integer >= 0"}
            (area_id,), problem = await self._resolve_known_areas(area)
            if problem:
                return {"error": problem}
            record = await self._area_record(area_id)
            if record is None:
                return {"error": f"cortical area {area_id} not found"}
            used_agent, _, reg = await self._registered_owner(record, channel, agent_id)
            if reg is None:
                return {"error": "channel registration unavailable"}
            result = convert_channel_value(
                record, channel, reg, bin_value=bin, fraction=fraction, value=value
            )
            if "error" not in result:
                result["agent_id"] = used_agent
            return result
        except ValueError as e:
            return {"error": str(e)}
        except Exception as e:
            logger.error("convert_io_value failed: %s", e)
            return {"error": str(e)}

    async def explain_motor_channel(
        self,
        opu_area: str,
        channel: int,
        agent_id: str | None = None,
        burst: int | None = None,
    ) -> dict[str, Any]:
        """What drives one OPU channel (read-only; see :mod:`feagi_mcp.motor_channel_explain`).

        Lists every source area with synapses onto the channel's voxels (destination voxels
        decoded to fraction and physical value when the registration allows), the incoming
        mappings with a negative ``psc``, and with ``burst`` the command decoded from the
        already-recorded fire-ledger frames of that burst.
        """
        try:
            if isinstance(channel, bool) or not isinstance(channel, int) or channel < 0:
                return {"error": "channel must be an integer >= 0"}
            if burst is not None and (
                isinstance(burst, bool) or not isinstance(burst, int) or burst < 0
            ):
                return {"error": "burst must be an integer >= 0"}
            (area_id,), problem = await self._resolve_known_areas(opu_area)
            if problem:
                return {"error": problem}
            record = await self._area_record(area_id)
            if record is None:
                return {"error": f"cortical area {area_id} not found"}
            if str(record.get("cortical_group", "")).upper() != "OPU":
                return {"error": "explain_motor_channel applies to OPU areas"}
            agents: dict[str, dict[str, Any]] = {}
            registration_error: str | None = None
            try:
                agents = await self._registration_agents("OPU", agent_id)
            except RegistrationError as e:
                if agent_id is not None:
                    return {"error": str(e)}
                registration_error = str(e)
            result = await explain_channel(self, record, channel, agents, burst)
            if registration_error:
                result["registration"] = {"error": registration_error, "decode": "unavailable"}
            return result
        except ValueError as e:
            return {"error": str(e)}
        except Exception as e:
            logger.error("explain_motor_channel failed: %s", e)
            return {"error": str(e)}

    async def lint_motor_channels(
        self,
        opu_area: str | None = None,
        agent_id: str | None = None,
        max_voxel_reads: int | None = None,
    ) -> dict[str, Any]:
        """Warn, with evidence, about OPU channels with no or several writers (read-only).

        One OPU area (id or name), or every OPU area when omitted. Never says a channel is
        wrong; each warning carries the writers and inhibitory inputs found. Voxel reads are
        bounded and anything left unread is reported (see :mod:`feagi_mcp.motor_channel_explain`).
        """
        try:
            if max_voxel_reads is not None and (
                isinstance(max_voxel_reads, bool)
                or not isinstance(max_voxel_reads, int)
                or max_voxel_reads < 1
            ):
                return {"error": "max_voxel_reads must be an integer >= 1"}
            if opu_area is not None:
                (area_id,), problem = await self._resolve_known_areas(opu_area)
                if problem:
                    return {"error": problem}
                record = await self._area_record(area_id)
                if record is None:
                    return {"error": f"cortical area {area_id} not found"}
                if str(record.get("cortical_group", "")).upper() != "OPU":
                    return {"error": "lint_motor_channels applies to OPU areas"}
                records = [record]
            else:
                listed = await self.list_cortical_areas()
                records = [
                    a
                    for a in listed
                    if isinstance(a, dict) and str(a.get("cortical_group", "")).upper() == "OPU"
                ]
            agents: dict[str, dict[str, Any]] = {}
            registration_error: str | None = None
            try:
                agents = await self._registration_agents("OPU", agent_id)
            except RegistrationError as e:
                if agent_id is not None:
                    return {"error": str(e)}
                registration_error = str(e)
            budget = LINT_VOXEL_BUDGET if max_voxel_reads is None else max_voxel_reads
            result = await lint_areas(self, records, agents, budget)
            if registration_error:
                result["registration"] = {"error": registration_error, "decode": "unavailable"}
            return result
        except ValueError as e:
            return {"error": str(e)}
        except Exception as e:
            logger.error("lint_motor_channels failed: %s", e)
            return {"error": str(e)}

    async def send_motor_command(
        self,
        agent_id: str,
        joint_name: str,
        fraction: float | None = None,
        value: float | None = None,
    ) -> dict[str, Any]:
        """Stimulate the OPU voxel(s) that command one channel to a fraction or physical value.

        Resolves the channel's OPU area and channel index from the agent's device
        registrations, binds the registered unit to FEAGI's coder
        (:mod:`feagi_mcp.percentage_coding`) and fires the voxel(s) of the target bin at
        ``[channel * x_per_channel (+1 for the negative lobe), 0, z]``.

        Pass exactly one of ``fraction`` (0..1, always accepted) or ``value`` (physical units;
        needs the channel's registered ``physical_range``, otherwise an error names the
        missing range). There is no default range.

        Requires the burst engine to be running and the controller bridge to be connected
        for the stimulation to reach the physical actuator.

        Args:
            agent_id: Agent identifier (from ``get_registered_agents``).
            joint_name: Channel name as reported by ``get_agent_joint_map``
                (``joint_name``, ``actuator_name``, or ``source_entity``).
            fraction: Decoded fraction 0..1 to command.
            value: Physical value to command, in the registered ``physical_range`` unit.

        Returns:
            Stimulation result with the resolved cortical area, voxels, the bin and the
            fraction (and value) that bin decodes to.
        """
        problem = validate_command_input(fraction, value)
        if problem:
            return {"error": problem}
        joint_map = await self.get_agent_joint_map(agent_id)
        if "error" in joint_map:
            return joint_map

        joints = joint_map.get("joints", [])
        needle = joint_name.lower()
        matched = [
            j
            for j in joints
            if isinstance(j, dict) and any(alias.lower() == needle for alias in _channel_aliases(j))
        ]
        if not matched:
            available = [j.get("joint_name", "?") for j in joints if isinstance(j, dict)]
            return {
                "error": f"Joint '{joint_name}' not found for agent '{agent_id}'",
                "available_joints": available,
            }
        if len(matched) > 1:
            return {
                "error": (
                    f"Channel '{joint_name}' is ambiguous for agent '{agent_id}' "
                    f"({len(matched)} matches)"
                ),
                "matches": [
                    {
                        "joint_name": j.get("joint_name"),
                        "actuator_name": j.get("actuator_name"),
                        "channel_index": j.get("channel_index"),
                        "cortical_id": j.get("cortical_id"),
                    }
                    for j in matched
                ],
            }

        joint = matched[0]
        cortical_id = joint.get("cortical_id", "")
        channel_index = joint.get("channel_index")
        if not cortical_id:
            return {"error": f"No OPU cortical_id mapped for joint '{joint_name}'"}
        if isinstance(channel_index, bool) or not isinstance(channel_index, int):
            return {"error": f"channel index of '{joint_name}' is not an integer"}
        record = await self._area_record(cortical_id)
        if record is None:
            return {"error": f"OPU cortical area '{cortical_id}' not found"}
        try:
            _, _, reg = await self._registered_owner(record, channel_index, agent_id)
            if reg is None:
                return {"error": "channel registration unavailable"}
            command = plan_channel_command(record, reg, fraction=fraction, value=value)
        except ValueError as e:
            return {"error": str(e)}
        stim_result = await self.stimulate_area_batch(cortical_id, command["voxels"])
        return {
            "success": stim_result.get("success", False),
            "joint_name": joint_name,
            "cortical_id": cortical_id,
            "channel": channel_index,
            **command,
            "stimulation_detail": stim_result,
        }

    # Embodiment introspection (proxies to controller-side endpoints)
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_introspection_url(
        introspection_url: str | None,
        controller_id: str,
    ) -> tuple[str | None, IntrospectionEndpoint | None]:
        """Return (url, descriptor) for an explicit URL or auto-discovery.

        Explicit URLs always win; discovery is only attempted when the caller
        omits the URL. Returning the descriptor (when present) lets callers
        surface metadata such as PID and controller version for diagnostics.
        """
        if introspection_url and introspection_url.strip():
            return introspection_url.strip(), None
        descriptor = discover_endpoint(controller_id)
        if descriptor is None:
            return None, None
        return descriptor.url, descriptor

    async def embodiment_discover_introspection_endpoint(
        self,
        controller_id: str = "mujoco",
    ) -> dict[str, Any]:
        """Locate the introspection HTTP endpoint for a launched controller.

        Reads the descriptor written by feagi-desktop's launcher when it
        spawns a controller with introspection enabled. Returns a structured
        payload so MCP clients can surface diagnostics (PID, version, when
        the controller started) in addition to the URL.

        Args:
            controller_id: Controller bundle id (must match the id used by
                the launcher); defaults to ``"mujoco"``.

        Returns:
            ``{"found": bool, "controller_id": str, ...}`` — when ``found``
            is ``True`` the payload includes ``url``, ``host``, ``port``,
            ``pid``, ``controller_version``, ``started_at``,
            ``descriptor_path``, and ``schema_version``.
        """
        try:
            descriptor = discover_endpoint(controller_id)
        except ValueError as exc:
            return {
                "found": False,
                "controller_id": controller_id,
                "error": str(exc),
            }
        if descriptor is None:
            return {
                "found": False,
                "controller_id": controller_id,
                "message": (
                    "No introspection descriptor found. Ensure the "
                    "controller was launched via feagi-desktop with "
                    "introspection enabled."
                ),
            }
        return {"found": True, **descriptor.as_dict()}

    async def embodiment_get_physics_state(
        self,
        introspection_url: str | None = None,
        timeout_s: float = 2.0,
        controller_id: str = "mujoco",
    ) -> dict[str, Any]:
        """GET <introspection_url>/v1/state - raw embodiment physics state.

        Proxies to a small HTTP endpoint exposed by the embodiment controller
        (currently implemented for the MuJoCo controller). Provides ground truth
        joint positions, velocities, applied forces, and sensor scalars without
        going through the FEAGI encoder pipeline. Scalar hinge and slide joints
        are under ``joints``. Free joints, including the robot root, are under
        ``free_joints`` with world-frame ``position_m``, ``quaternion_wxyz``,
        ``linear_velocity_m_s``, and ``angular_velocity_rad_s``. Ball joints are
        under ``ball_joints``. Positions are meters.

        Args:
            introspection_url: Base URL of the controller's introspection
                server, e.g. ``"http://127.0.0.1:9173"``. When omitted, the
                URL is auto-discovered via the launcher-written descriptor
                under ``<runtime_root>/controllers/.introspection/<id>.json``.
            timeout_s: HTTP timeout.
            controller_id: Controller bundle id used during auto-discovery.

        Returns:
            Whatever the controller exposes; typically
            ``{"time": float, "mujoco_simulation_time_s": float,
            "mujoco_simulation_time_max_session_s": float, "joints": {...},
            "free_joints": {...}, "ball_joints": {...},
            "actuators": {...}, "sensors": {...}}`` (see MuJoCo introspection
            ``/v1/state`` for the full schema). ``POST /v1/set_state`` does not
            accept free or ball joint names.
        """
        url, descriptor = self._resolve_introspection_url(introspection_url, controller_id)
        if url is None:
            return {
                "error": "introspection_url_unavailable",
                "message": (
                    f"No introspection URL provided and no descriptor found "
                    f"for controller_id={controller_id!r}."
                ),
            }
        try:
            full_url = url.rstrip("/") + "/v1/state"
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                response = await client.get(full_url)
            if response.status_code == 200:
                payload = _as_json_dict(response.json())
                if descriptor is not None:
                    payload.setdefault("_introspection_source", "auto-discovered")
                    payload.setdefault("_descriptor_path", descriptor.descriptor_path)
                return payload
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("embodiment_get_physics_state failed: %s", e)
            return {"error": str(e)}

    async def embodiment_reset_simulation_time_stats(
        self,
        introspection_url: str | None = None,
        timeout_s: float = 2.0,
        controller_id: str = "mujoco",
    ) -> dict[str, Any]:
        """POST ``/v1/reset_simulation_time_stats`` on the controller introspection server.

        Zeros the **session** high-water mark ``mujoco_simulation_time_max_session_s`` so
        you can start a fresh benchmark of "longest balanced time" in this process. Does
        not change MuJoCo ``data.time``; the next ``GET /v1/state`` still reports the
        current sim clock, and the max re-accumulates from the next snapshots.

        Args:
            introspection_url: Base URL, or ``None`` to auto-discover the descriptor
                for ``controller_id``.
            timeout_s: HTTP timeout.
            controller_id: Descriptor id for discovery.
        """
        url, _descriptor = self._resolve_introspection_url(introspection_url, controller_id)
        if url is None:
            return {
                "error": "introspection_url_unavailable",
                "message": (
                    f"No introspection URL provided and no descriptor found "
                    f"for controller_id={controller_id!r}."
                ),
            }
        try:
            full_url = url.rstrip("/") + "/v1/reset_simulation_time_stats"
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                response = await client.post(
                    full_url,
                    json={},
                )
            if response.status_code == 200:
                return _as_json_dict(response.json())
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("embodiment_reset_simulation_time_stats failed: %s", e)
            return {"error": str(e)}

    async def embodiment_set_joint_state(
        self,
        introspection_url: str | None = None,
        joint_qpos: dict[str, float] | None = None,
        joint_qvel: dict[str, float] | None = None,
        timeout_s: float = 2.0,
        controller_id: str = "mujoco",
    ) -> dict[str, Any]:
        """POST <introspection_url>/v1/set_state - place joints deterministically.

        Use to test reflex polarity (e.g. "what does my circuit do when the
        pendulum is at +30 degrees?") without waiting for natural fall.

        Args:
            introspection_url: Base URL of the controller's introspection
                server. When omitted, auto-discovered via the launcher-written
                descriptor.
            joint_qpos: Mapping ``joint_name -> qpos_value``.
            joint_qvel: Mapping ``joint_name -> qvel_value``.
            timeout_s: HTTP timeout.
            controller_id: Controller bundle id used during auto-discovery.
        """
        url, descriptor = self._resolve_introspection_url(introspection_url, controller_id)
        if url is None:
            return {
                "error": "introspection_url_unavailable",
                "message": (
                    f"No introspection URL provided and no descriptor found "
                    f"for controller_id={controller_id!r}."
                ),
            }
        try:
            payload: dict[str, Any] = {}
            if joint_qpos:
                payload["joint_qpos"] = {str(k): float(v) for k, v in joint_qpos.items()}
            if joint_qvel:
                payload["joint_qvel"] = {str(k): float(v) for k, v in joint_qvel.items()}
            if not payload:
                return {"error": "joint_qpos or joint_qvel must be provided"}
            full_url = url.rstrip("/") + "/v1/set_state"
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                response = await client.post(full_url, json=payload)
            if 200 <= response.status_code < 300:
                payload_out = _as_json_dict(response.json()) or {"status": "ok"}
                if descriptor is not None:
                    payload_out.setdefault("_introspection_source", "auto-discovered")
                    payload_out.setdefault("_descriptor_path", descriptor.descriptor_path)
                return payload_out
            return {
                "error": f"HTTP {response.status_code}",
                "message": response.text,
            }
        except Exception as e:
            logger.error("embodiment_set_joint_state failed: %s", e)
            return {"error": str(e)}
