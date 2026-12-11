"""Build a circuit (region, areas, morphologies, mappings) from one JSON spec.

:func:`expand_spec` is pure: it validates the spec, expands the named templates into plain
areas, morphologies and mappings, sizes the synaptic gains from the stated neuron
parameters, and returns the plan plus the ``calls`` a real run would make.
:func:`execute_plan` runs a plan through the existing client create/mapping paths.

Spec::

    {"region": {"title", "coordinates_2d", "coordinates_3d", "parent_region_id"?}
               | {"region_id"},
     "defaults": {"origin": [x, y, z]?, "step": 40?},
     "areas": [{"name", "dimensions", "position"?, "neurons_per_voxel"?, "properties"?,
                "cortical_type"?: "CUSTOM"|"MEMORY", "mp_encoding"?, "modulators"?: [ids],
                "psp_uniform"?: bool}],
     "morphologies": [{"name", "type", "parameters"}],
     "mappings": [{"src", "dst", "rules": [...], "replace"?, "modulators"?: [ids],
                   "frozen"?: bool, "reset_weights"?: bool}],
     "delete": [{"src", "dst"}],
     "edit_areas": [{"name", "properties"}],
     "ports": {"inputs": [area names], "outputs": [area names]}?,
     "port_encoding": {area name: {"kind"?, "signed"?, "frame"?, "positioning"?}}?,
     "templates": [{"template": "port|onset_pulse|ring_cpg|servo_channel_two_rest|"
                                "phase_window_gate", "name": str, ...}]}

``delete`` removes the mappings between two live areas (run before the new mappings, so a pair
may be deleted and rebuilt in one spec). ``edit_areas`` changes ``properties`` of live areas
that are members of the existing ``region.region_id`` (new areas in that region are ordinary
``areas`` with a ``position``). A mapping with ``frozen: true`` is written as given, then frozen
through ``PUT /v1/cortical_mapping/plasticity_frozen`` (a brain-instance switch, cleared on
genome reload) and read back with the GET route; the
rules keep their ``plasticity_flag`` and mode, and FEAGI keeps the synapses and weights. The
mapping must hold a plastic rule, or FEAGI rejects the freeze and the run stops there.
A mapping with ``reset_weights: true`` (default false, never implied by ``replace``) has its
rules written and read back, then its learned weights reset to the rules' initial weight through
the native reset path (before any freeze). The run reports ``weights`` ("reset" or "kept") for
every mapping that is replaced or flagged.

``ports`` declares the block's interface: the areas written to the region's
``designated_inputs`` / ``designated_outputs`` (``PUT /v1/region/region``), the lists the Trainer
and Brain Hub packaging read. A direction given in ``ports`` replaces the templates' default for
it (``port``: the area is input and output; ``onset_pulse``: ``<name>_Onset`` output;
``ring_cpg``: ring and readouts output, ``drive`` input when it is a spec area;
``phase_window_gate``: gate output). A spec that ends with none declared gets the warning
"block has no declared ports"; nothing is guessed.

A second shape builds several regions in one call. ``regions`` is a list of specs of the form
above. ``links`` holds mappings whose ends sit in different regions (or one end is an existing
area). Area names are unique across the regions. A link that enters an output-only port or
leaves an input-only port fails the dry run with the same 409 rule as a single region. Do not
combine ``regions`` with a top-level ``region``.

``port_encoding`` sets the author encoding (kind, signed, frame, positioning) of declared ports
in the same ``PUT /v1/region/region`` as ``ports``; each key must be a declared port. Use it for
a port no IO area feeds directly (FEAGI derives the others). Vocabulary: ``port_encoding.py``.

Names in ``src``/``dst`` are spec areas or live areas (resolved when run). Membrane model used
for sizing (feagi-core ``neural_dynamics``): ``V <- V * (1 - leak) + I``, fire at ``V >= T``,
reset to 0 on fire; an area's PSP times a mapping's PSC multiplier is the input a spike adds.
"""

from __future__ import annotations

import base64
import binascii
import math
from collections.abc import Callable
from typing import Any

from feagi_mcp.connectivity_rules import validate_morphology_parameters
from feagi_mcp.percentage_coding import UnitCoding
from feagi_mcp.placement_policy import check_min_separation_to_existing, check_origin_exclusion
from feagi_mcp.port_encoding import PORT_ENCODING_FIELDS, author_entry, author_entry_error
from feagi_mcp.stance_mapping import compile_stance_offset_rows, range_fraction
from feagi_mcp.weight_watch import reset_mapping_native_first

GRID_COLUMNS = 6
DEFAULT_STEP = 40
EPS = 1e-9

_MISSING = object()


class SpecError(ValueError):
    """A spec or template parameter is invalid; the message names the field."""


def _fnum(
    t: dict[str, Any],
    key: str,
    default: Any = _MISSING,
    *,
    positive: bool = False,
    minimum: float | None = None,
) -> float:
    value = t.get(key, default)
    if value is _MISSING or value is None:
        raise SpecError(f"{t.get('template', 'spec')} '{t.get('name', '?')}': '{key}' is required")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SpecError(f"'{t.get('name', '?')}': '{key}' must be a finite number")
    if positive and value <= 0:
        raise SpecError(f"'{t.get('name', '?')}': '{key}' must be > 0")
    if minimum is not None and value < minimum:
        raise SpecError(f"'{t.get('name', '?')}': '{key}' must be >= {minimum}")
    return float(value)


def _inum(t: dict[str, Any], key: str, default: Any = _MISSING, *, minimum: int = 0) -> int:
    value = t.get(key, default)
    if value is _MISSING or value is None:
        raise SpecError(f"{t.get('template', 'spec')} '{t.get('name', '?')}': '{key}' is required")
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecError(f"'{t.get('name', '?')}': '{key}' must be an integer")
    if value < minimum:
        raise SpecError(f"'{t.get('name', '?')}': '{key}' must be >= {minimum}")
    return value


def _name(t: dict[str, Any]) -> str:
    name = t.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SpecError(f"template '{t.get('template')}': 'name' must be a non-empty string")
    return name.strip()


def _ref(t: dict[str, Any], key: str, *, required: bool = True) -> str | None:
    value = t.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SpecError(f"'{t.get('name', '?')}': '{key}' must be an area name")
    return value.strip()


def _clean(x: float) -> int | float:
    """Integral floats as ints so the rules read like hand-written ones."""
    return int(x) if float(x).is_integer() else x


def rule(morphology: str, psc: float, delay: int = 1) -> dict[str, Any]:
    """One mapping rule (the fields the live genome stores for a non-plastic rule)."""
    return {
        "morphology_id": morphology,
        "morphology_scalar": [1, 1, 1],
        "postSynapticCurrent_multiplier": _clean(psc),
        "plasticity_flag": False,
        "synaptic_delay_bursts": delay,
    }


def neuron_props(
    threshold: float,
    psp: float,
    leak: float = 0.0,
    refractory: int = 0,
    accumulate: bool = True,
    psp_uniform: bool | None = None,
) -> dict[str, Any]:
    """Neuron parameters for ``create_cortical_area`` (API names)."""
    props: dict[str, Any] = {
        "neuron_fire_threshold": threshold,
        "neuron_post_synaptic_potential": psp,
        "neuron_leak_coefficient": leak,
        "neuron_refractory_period": refractory,
        "neuron_mp_charge_accumulation": accumulate,
    }
    if psp_uniform is not None:
        props["neuron_psp_uniform_distribution"] = psp_uniform
    return props


# Spec shorthand -> the keys FEAGI's mapping API stores.
RULE_KEY_ALIASES = {
    "morphology": "morphology_id",
    "psc": "postSynapticCurrent_multiplier",
    "psc_multiplier": "postSynapticCurrent_multiplier",
    "delay": "synaptic_delay_bursts",
    "plastic": "plasticity_flag",
    "scalar": "morphology_scalar",
}
RULE_KEYS = frozenset(
    {
        "morphology_id",
        "morphology_scalar",
        "postSynapticCurrent_multiplier",
        "plasticity_flag",
        "plasticity_constant",
        "ltp_multiplier",
        "ltd_multiplier",
        "plasticity_window",
        "synaptic_delay_bursts",
        "plasticity_mode",
        "eligibility_decay_bursts",
        "modulators",
        "max_weight",
        "plasticity_eta",
    }
)


def normalize_rule(raw: Any) -> dict[str, Any]:
    """Translate a spec rule to the payload the mapping API takes, or raise ``SpecError``.

    Accepts the shorthand keys of ``RULE_KEY_ALIASES`` (``morphology``, ``psc``, ``delay``,
    ``plastic``, ``scalar``) as well as the API keys, fills the defaults a non-plastic rule needs
    (``morphology_scalar`` [1,1,1], ``synaptic_delay_bursts`` 1, ``plasticity_flag`` false) and
    checks the result, so the dry run and the real run validate the same payload.
    """
    if not isinstance(raw, dict):
        raise SpecError(f"mapping rule {raw!r} must be an object")
    out: dict[str, Any] = {}
    for key, value in raw.items():
        target = RULE_KEY_ALIASES.get(str(key), str(key))
        if target in out:
            raise SpecError(f"rule {raw!r} sets '{target}' twice (alias and API key)")
        out[target] = value
    unknown = sorted(set(out) - RULE_KEYS)
    if unknown:
        raise SpecError(f"rule {raw!r}: unknown key(s) {unknown}; allowed: {sorted(RULE_KEYS)}")
    morph = out.get("morphology_id")
    if not isinstance(morph, str) or not morph.strip():
        raise SpecError(f"rule {raw!r}: 'morphology_id' (or 'morphology') must be a string")
    psc = out.get("postSynapticCurrent_multiplier")
    if isinstance(psc, bool) or not isinstance(psc, (int, float)) or not math.isfinite(psc):
        raise SpecError(f"rule for '{morph}': 'postSynapticCurrent_multiplier' (or 'psc') needed")
    delay = out.setdefault("synaptic_delay_bursts", 1)
    if isinstance(delay, bool) or not isinstance(delay, int) or delay < 1:
        raise SpecError(f"rule for '{morph}': synaptic_delay_bursts must be an integer >= 1")
    scalar = out.setdefault("morphology_scalar", [1, 1, 1])
    if not (isinstance(scalar, list) and len(scalar) == 3):
        raise SpecError(f"rule for '{morph}': morphology_scalar must be [x, y, z]")
    out.setdefault("plasticity_flag", False)
    validate_plasticity(out)
    return out


PLASTICITY_MODES = ("off", "stdp", "rstdp")
PLASTIC_REQUIRED_FIELDS = ("ltp_multiplier", "ltd_multiplier")
MEMORY_MORPHOLOGIES = ("episodic_memory", "associative_memory")
MEMORY_KEYS = frozenset(
    {
        "temporal_depth",
        "neuron_init_lifespan",
        "neuron_lifespan_growth_rate",
        "neuron_longterm_mem_threshold",
        "memory_neuron_cap",
        "ltm_eviction",
        "replay_trigger",
        "mp_learning_enabled",
        "mp_change_mode",
        "mp_delta_quantization",
        "mp_ratio_quantization",
    }
)
_MP_QUANT_KEY = {"mp_differential": "mp_delta_quantization", "mp_ratio": "mp_ratio_quantization"}


# Spec/skill names for neuron parameters -> the API key the area endpoints take.
PROPERTY_ALIASES = {
    "firing_threshold": "neuron_fire_threshold",
    "postsynaptic_current": "neuron_post_synaptic_potential",
    "psp": "neuron_post_synaptic_potential",
}
MEMORY_PSP_DEFAULT_WARNING = (
    "area '{name}': MEMORY area without neuron_post_synaptic_potential gets the core default "
    "(postsynaptic_current 500); set it explicitly"
)


def is_memory_cortical_id(cortical_id: Any) -> bool:
    """True when the id is a MEMORY area id: byte 0 of the decoded 8-byte id is ``m``.

    Live ids are base64 of 8 bytes, so the type is never read from the base64 text itself.
    """
    if not isinstance(cortical_id, str) or not cortical_id.strip():
        return False
    try:
        raw = base64.b64decode(cortical_id.strip(), validate=True)
    except (binascii.Error, ValueError):
        return False
    return len(raw) == 8 and raw[0] == ord("m")


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_plasticity(rule_: dict[str, Any]) -> None:
    """Check the plastic fields of a normalized rule; raise ``SpecError`` on an illegal mix.

    ``plasticity_mode`` stdp/rstdp switches ``plasticity_flag`` on; ``off`` with the flag on is a
    contradiction. rstdp needs a ``modulators`` list (R(t) would stay 0 and the core rejects it).
    ``eligibility_decay_bursts`` is rstdp-only (on other rules the update returns HTTP 500).
    """
    m = rule_["morphology_id"]
    mode = rule_.get("plasticity_mode")
    if mode is not None and mode not in PLASTICITY_MODES:
        raise SpecError(f"rule for '{m}': plasticity_mode must be one of {list(PLASTICITY_MODES)}")
    if mode in ("stdp", "rstdp"):
        rule_["plasticity_flag"] = True
    elif mode == "off" and rule_.get("plasticity_flag"):
        raise SpecError(f"rule for '{m}': plasticity_mode off contradicts plasticity_flag true")
    plastic_fields = (
        "plasticity_constant",
        "ltp_multiplier",
        "ltd_multiplier",
        "plasticity_window",
        "max_weight",
        "plasticity_eta",
        "eligibility_decay_bursts",
    )
    given = [k for k in plastic_fields if k in rule_]
    if rule_.get("plasticity_flag"):
        # The core registers every plastic rule (associative_memory included) from these
        # fields and rejects the mapping when one is missing, rolling the build back.
        missing = [k for k in PLASTIC_REQUIRED_FIELDS if k not in rule_]
        if missing:
            raise SpecError(
                f"rule for '{m}': a plastic rule needs {missing} "
                f"(the core rejects it without them); set all of {list(PLASTIC_REQUIRED_FIELDS)}"
            )
    if given and not rule_.get("plasticity_flag"):
        raise SpecError(
            f"rule for '{m}': {given} need plasticity_mode stdp/rstdp (or plasticity_flag true)"
        )
    for key in ("ltp_multiplier", "ltd_multiplier"):
        if key in rule_ and not (_is_int(rule_[key]) and -128 <= rule_[key] <= 127):
            raise SpecError(f"rule for '{m}': {key} must be an integer in -128..127")
    for key in ("plasticity_constant", "plasticity_window"):
        if key in rule_ and not (_is_int(rule_[key]) and rule_[key] >= 1):
            raise SpecError(f"rule for '{m}': {key} must be an integer >= 1")
    if "plasticity_eta" in rule_ and not (
        _is_num(rule_["plasticity_eta"]) and 0 < rule_["plasticity_eta"] <= 1
    ):
        raise SpecError(f"rule for '{m}': plasticity_eta must be in (0, 1]")
    if "max_weight" in rule_ and not (_is_num(rule_["max_weight"]) and rule_["max_weight"] > 0):
        raise SpecError(f"rule for '{m}': max_weight must be a number > 0")
    if "eligibility_decay_bursts" in rule_:
        if mode != "rstdp":
            raise SpecError(f"rule for '{m}': eligibility_decay_bursts needs plasticity_mode rstdp")
        v = rule_["eligibility_decay_bursts"]
        if not (_is_int(v) and v >= 0):
            raise SpecError(f"rule for '{m}': eligibility_decay_bursts must be an integer >= 0")
    mods = rule_.get("modulators")
    if mods is not None and not (
        isinstance(mods, list) and all(isinstance(x, str) and x.strip() for x in mods)
    ):
        raise SpecError(f"rule for '{m}': modulators must be a list of modulator ids")
    if mode == "rstdp" and not mods:
        raise SpecError(
            f"rule for '{m}': plasticity_mode rstdp needs a synaptic.reward id in modulators"
        )


def memory_properties(
    name: str, cortical_type: str, props: dict[str, Any], mp_encoding: Any
) -> dict[str, Any]:
    """Validate a MEMORY area's parameters; fold ``mp_encoding`` into the API keys.

    ``mp_encoding`` is a mode string or ``{mode, delta_quantization?, ratio_quantization?}`` with
    the modes of ``set_memory_mp_encoding``. Change modes need ``temporal_depth`` >= 2.
    """
    out = dict(props)
    for alias, key in PROPERTY_ALIASES.items():
        if alias in out:
            if key in out:
                raise SpecError(f"area '{name}': sets both '{alias}' and '{key}'")
            out[key] = out.pop(alias)
    if cortical_type != "MEMORY":
        bad = sorted(set(out) & MEMORY_KEYS)
        if bad or mp_encoding is not None:
            raise SpecError(
                f"area '{name}': {bad or ['mp_encoding']} are memory parameters; "
                "set cortical_type MEMORY"
            )
        return out
    for key in ("temporal_depth", "neuron_init_lifespan", "neuron_longterm_mem_threshold"):
        if key in out and not (_is_int(out[key]) and out[key] >= 1):
            raise SpecError(f"area '{name}': {key} must be an integer >= 1")
    if "neuron_lifespan_growth_rate" in out and not (
        _is_int(out["neuron_lifespan_growth_rate"]) and out["neuron_lifespan_growth_rate"] >= 0
    ):
        raise SpecError(f"area '{name}': neuron_lifespan_growth_rate must be an integer >= 0")
    if "memory_neuron_cap" in out and not (
        _is_int(out["memory_neuron_cap"]) and out["memory_neuron_cap"] >= 0
    ):
        raise SpecError(f"area '{name}': memory_neuron_cap must be an integer >= 0")
    if "ltm_eviction" in out:
        ev = out["ltm_eviction"]
        if not (isinstance(ev, str) and ev.strip().lower() in ("lru", "none")):
            raise SpecError(f"area '{name}': ltm_eviction must be 'lru' or 'none'")
        out["ltm_eviction"] = ev.strip().lower()
    if "replay_trigger" in out:
        rt = out["replay_trigger"]
        if not (isinstance(rt, str) and rt.strip().lower() in ("any_fire", "recall_only")):
            raise SpecError(f"area '{name}': replay_trigger must be 'any_fire' or 'recall_only'")
        out["replay_trigger"] = rt.strip().lower()
    if mp_encoding is not None:
        enc: Any = {"mode": mp_encoding} if isinstance(mp_encoding, str) else mp_encoding
        mode = enc.get("mode") if isinstance(enc, dict) else None
        if mode not in ("none", "mp_learning", "mp_differential", "mp_ratio"):
            raise SpecError(
                f"area '{name}': mp_encoding mode must be none, mp_learning, mp_differential "
                "or mp_ratio"
            )
        out["mp_learning_enabled"] = mode == "mp_learning"
        out["mp_change_mode"] = mode if mode in _MP_QUANT_KEY else "none"
        for qk, ek in (
            ("mp_delta_quantization", "delta_quantization"),
            ("mp_ratio_quantization", "ratio_quantization"),
        ):
            if ek in enc:
                if _MP_QUANT_KEY.get(mode) != qk:
                    raise SpecError(f"area '{name}': {ek} does not apply to mode {mode}")
                quant = enc[ek]
                if not (_is_num(quant) and quant > 0):
                    raise SpecError(f"area '{name}': {ek} must be a number > 0")
                out[qk] = float(quant)
        depth = out.get("temporal_depth")
        if mode in _MP_QUANT_KEY and not (isinstance(depth, int) and depth >= 2):
            raise SpecError(f"area '{name}': mp_encoding {mode} needs temporal_depth >= 2")
    return out


def check_memory_wiring(plan: Plan) -> None:
    """Legal memory mappings for spec-defined areas (live areas are checked when run).

    ``episodic_memory`` must end in a MEMORY area; ``associative_memory`` must start in one.
    Rules reach here with ``synaptic_delay_bursts`` >= 1 already (delay 0 returns HTTP 500).
    """
    kind = {a["name"]: a["cortical_type"] for a in plan.areas}
    for (src, dst), mp in plan.mappings.items():
        for r in mp["rules"]:
            morph = r["morphology_id"]
            if morph == "episodic_memory" and kind.get(dst, "MEMORY") != "MEMORY":
                raise SpecError(f"{src} -> {dst}: episodic_memory must end in a MEMORY area")
            if morph == "associative_memory" and kind.get(src, "MEMORY") != "MEMORY":
                raise SpecError(
                    f"{src} -> {dst}: associative_memory is legal only FROM a MEMORY area"
                )


def apply_property_schema(
    plan: Plan, parameters: list[dict[str, Any]]
) -> tuple[list[str], list[str]]:
    """Check (and normalize) every area's ``properties`` against FEAGI's parameter schema.

    ``parameters`` is the ``parameters`` list of ``GET /v1/cortical_area/parameter_schema``
    (``key``, ``aliases``, ``type``, ``min``, ``max``, ``unit``). Unknown keys and out-of-range
    numbers are errors. A ``fraction`` parameter given as a percent (above its max, up to 100,
    the form inspect returns for some existing areas) is divided by 100 with a warning.
    Returns ``(errors, warnings)``; values are normalized in place.
    """
    by_key: dict[str, dict[str, Any]] = {}
    for param in parameters:
        by_key[param["key"]] = param
        for alias in param.get("aliases") or []:
            by_key[alias] = param
    errors: list[str] = []
    warnings: list[str] = []
    for area in [*plan.areas, *plan.edits]:
        for key, value in list(area["properties"].items()):
            known = by_key.get(key)
            if known is None:
                errors.append(
                    f"area '{area['name']}': unknown property '{key}'; valid keys: {sorted(by_key)}"
                )
                continue
            spec_param = known
            if known["key"] != key:
                area["properties"][known["key"]] = area["properties"].pop(key)
                key = known["key"]
            if spec_param.get("type") != "number":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(f"area '{area['name']}': '{key}' must be a number")
                continue
            lo, hi = spec_param.get("min"), spec_param.get("max")
            if (
                spec_param.get("unit") == "fraction"
                and isinstance(hi, (int, float))
                and hi < value <= 100
            ):
                area["properties"][key] = value / 100
                warnings.append(
                    f"area '{area['name']}': '{key}' {value:g} read as a percent "
                    f"(the API takes a fraction 0..{hi:g}); sent {value / 100:g}"
                )
                continue
            if (isinstance(lo, (int, float)) and value < lo) or (
                isinstance(hi, (int, float)) and value > hi
            ):
                errors.append(
                    f"area '{area['name']}': '{key}' {value:g} is outside the API range {lo}..{hi}"
                )
    return errors, warnings


def auto_region_2d(regions: dict[str, Any], parent_region_id: str | None) -> list[int]:
    """Brain-map position one step past the sibling regions, in the same row.

    ``regions`` is the ``regions_members`` payload. Siblings share ``parent_region_id`` (the
    root when None). The step is the gap between the two largest distinct sibling x values
    (400 with fewer than two); the row is the y of the right-most sibling.
    """
    root = next((rid for rid, r in regions.items() if r.get("parent_region_id") is None), None)
    parent = parent_region_id or root
    sibs = [
        r["coordinate_2d"]
        for r in regions.values()
        if r.get("parent_region_id") == parent
        and isinstance(r.get("coordinate_2d"), list)
        and len(r["coordinate_2d"]) == 2
    ]
    if not sibs:
        return [0, 0]
    xs = sorted({int(c[0]) for c in sibs})
    step = xs[-1] - xs[-2] if len(xs) > 1 else 400
    row_y = min(int(c[1]) for c in sibs if int(c[0]) == xs[-1])
    return [xs[-1] + step, row_y]


_DIRECTIONS = ("inputs", "outputs")


def _warn_split_psp_gates(plan: Plan) -> None:
    """Warn when a gate (area with several incoming mappings) is fed by split-PSP spec areas.

    An area without ``neuron_psp_uniform_distribution`` splits its PSP over its fan-out
    (FEAGI's default is off), so AND-style gates fed by it can stay silent with no error.
    """
    props = {a["name"]: a["properties"] for a in plan.areas}
    sources: dict[str, list[str]] = {}
    for src, dst in plan.mappings:
        sources.setdefault(dst, []).append(src)
    for dst, srcs in sources.items():
        if dst not in props or len(srcs) < 2:
            continue
        split = sorted(
            s for s in srcs if s in props and not props[s].get("neuron_psp_uniform_distribution")
        )
        if split:
            plan.warnings.append(
                f"area '{dst}' has {len(srcs)} incoming mappings and source(s) {split} keep "
                "FEAGI's default (PSP split over fan-out): a gate summing them may never reach "
                "threshold. Set 'psp_uniform': true on those areas (or size PSC for the split)"
            )


class Plan:
    """Areas, morphologies and mappings collected while expanding a spec."""

    def __init__(self) -> None:
        self.region: dict[str, Any] | None = None
        self.areas: list[dict[str, Any]] = []
        self.morphologies: list[dict[str, Any]] = []
        self.mappings: dict[tuple[str, str], dict[str, Any]] = {}
        self.deletions: list[tuple[str, str]] = []
        self.edits: list[dict[str, Any]] = []
        self.sizing: dict[str, Any] = {}
        self.warnings: list[str] = []
        # template-default and explicitly declared region ports (area names)
        self.default_ports: dict[str, list[str]] = {"inputs": [], "outputs": []}
        self.explicit_ports: dict[str, list[str]] = {}
        # author port encoding per declared port area name (all four fields, null = unknown)
        self.port_encoding: dict[str, dict[str, Any]] = {}
        # ``port`` template areas: input by default, output when the block projects out of them
        self.flex_ports: set[str] = set()
        # registered unit coding per existing OPU area name (see ``servo_channel_two_rest``)
        self.coders: dict[str, UnitCoding] = {}

    def default_port(self, direction: str, name: str) -> None:
        """Record a template's natural port (an area of this plan)."""
        if name not in self.default_ports[direction]:
            self.default_ports[direction].append(name)

    @property
    def ports(self) -> dict[str, list[str]]:
        """Final ports: an explicit direction replaces the template defaults."""
        own = {a["name"] for a in self.areas}
        defaults = {d: [n for n in self.default_ports[d] if n in own] for d in _DIRECTIONS}
        sends_out = {
            n for n in self.flex_ports if any(s == n and t not in own for s, t in self.mappings)
        }
        defaults["inputs"] = [n for n in defaults["inputs"] if n not in sends_out]
        defaults["outputs"] += [n for n in sorted(sends_out) if n in own]
        # An area the author lists explicitly in one direction is not also a default in the
        # other: a both-way port only comes from listing it under both directions.
        explicit_names = {n for names in self.explicit_ports.values() for n in names}
        return {
            d: list(self.explicit_ports[d])
            if d in self.explicit_ports
            else [n for n in defaults[d] if n not in explicit_names]
            for d in _DIRECTIONS
        }

    def port_direction_errors(self) -> list[str]:
        """Planned mappings that FEAGI would refuse for the declared ports (it answers 409).

        Mirrors feagi-core ``region_io_designation.rs``: an output cannot have an incoming
        mapping from outside the region, an input cannot have an outgoing mapping to outside
        it. An area that is both input and output (a both-way port) takes mappings in and sends
        them out. A mapping endpoint that is not a block area counts as
        outside the region.
        """
        own = {a["name"] for a in self.areas}
        ports = self.ports
        # Template defaults other than ``port`` may be fed by same-region areas the spec does
        # not create, so only ``port`` areas and explicitly declared ports are checked.
        explicit = {n for d in self.explicit_ports.values() for n in d} | self.flex_ports
        ports = {d: [n for n in ports[d] if n in explicit] for d in _DIRECTIONS}
        errs: list[str] = []
        both = set(ports["inputs"]) & set(ports["outputs"])
        for n in ports["outputs"]:
            if n in both:
                continue
            for src, dst in self.mappings:
                if dst == n and src not in own:
                    errs.append(
                        f"area '{n}' cannot be a region output: mapping {src} -> {dst} enters "
                        "it from outside the block (FEAGI refuses with 409); also list it "
                        "under inputs to make it a both-way port"
                    )
        for n in ports["inputs"]:
            if n in both:
                continue
            for src, dst in self.mappings:
                if src == n and dst not in own:
                    errs.append(
                        f"area '{n}' cannot be a region input: mapping {src} -> {dst} leaves "
                        "it to outside the block (FEAGI refuses with 409); also list it "
                        "under outputs to make it a both-way port"
                    )
        return errs

    def add_area(
        self,
        name: str,
        dims: list[int],
        props: dict[str, Any] | None = None,
        neurons_per_voxel: int = 1,
        position: list[int] | None = None,
        cortical_type: str = "CUSTOM",
        modulators: list[str] | None = None,
    ) -> None:
        if cortical_type not in ("CUSTOM", "MEMORY"):
            raise SpecError(f"area '{name}': cortical_type must be CUSTOM or MEMORY")
        mods = modulators
        if mods is not None and not (
            isinstance(mods, list) and all(isinstance(x, str) and x.strip() for x in mods)
        ):
            raise SpecError(f"area '{name}': modulators must be a list of modulator ids")
        if any(a["name"] == name for a in self.areas):
            raise SpecError(f"area '{name}' is defined twice")
        self.areas.append(
            {
                "name": name,
                "dimensions": [int(d) for d in dims],
                "position": position,
                "neurons_per_voxel": neurons_per_voxel,
                "properties": dict(props or {}),
                "cortical_type": cortical_type,
                "modulators": list(modulators or []),
            }
        )

    def add_morphology(self, name: str, mtype: str, parameters: dict[str, Any]) -> None:
        if any(m["name"] == name for m in self.morphologies):
            raise SpecError(f"morphology '{name}' is defined twice")
        judgment = validate_morphology_parameters(mtype, parameters)
        if judgment.get("reject"):
            raise SpecError(f"morphology '{name}' rejected: {'; '.join(judgment['errors'])}")
        self.morphologies.append({"name": name, "type": mtype, "parameters": parameters})

    def add_patterns(self, name: str, rows: list[Any]) -> None:
        self.add_morphology(name, "patterns", {"patterns": rows})

    def add_rules(
        self,
        src: str,
        dst: str,
        rules: list[dict[str, Any]],
        replace: bool = False,
        modulators: list[str] | None = None,
        frozen: bool = False,
        reset_weights: bool = False,
    ) -> None:
        entry = self.mappings.setdefault(
            (src, dst),
            {
                "src": src,
                "dst": dst,
                "rules": [],
                "replace": False,
                "frozen": False,
                "reset_weights": False,
            },
        )
        for raw in rules:
            if modulators and isinstance(raw, dict) and "modulators" not in raw:
                raw = {**raw, "modulators": list(modulators)}
            entry["rules"].append(normalize_rule(raw))
        entry["replace"] = entry["replace"] or replace
        # Frozen through feagi-core's plasticity_frozen route after the rules are written;
        # the rules keep their plasticity_flag and mode.
        entry["frozen"] = entry["frozen"] or frozen
        # Learned weights are reset only when the spec asks for it (never by default): after the
        # rules are written and read back, the existing native reset path runs for this mapping.
        entry["reset_weights"] = entry["reset_weights"] or reset_weights


# ---------------------------------------------------------------- templates


def _tpl_port(t: dict[str, Any], plan: Plan) -> None:
    """A ``[1,1,N]`` leaky integrator with an optional self-hold mapping.

    The area sets ``neuron_psp_uniform_distribution: true``. Without it the area splits its PSP
    across its outgoing synapses, so a source does not drive a threshold-1 target at weight 1
    and PSP 1 (observed live). All templates that make relay areas set it for the same reason.
    """
    name = _name(t)
    bins = _inum(t, "bins", minimum=1)
    threshold = _fnum(t, "threshold", positive=True)
    psp = _fnum(t, "psp", positive=True)
    leak = _fnum(t, "leak", 0.0, minimum=0.0)
    refractory = _inum(t, "refractory", 0)
    plan.add_area(
        name,
        [1, 1, bins],
        neuron_props(threshold, psp, leak, refractory, psp_uniform=True),
    )
    sizing: dict[str, Any] = {"threshold": threshold, "psp": psp}
    if t.get("self_hold", True):
        inp = _fnum(t, "input", positive=True)
        if inp >= threshold:
            plan.warnings.append(
                f"port '{name}': input {inp:g} >= threshold {threshold:g}; the port already "
                "fires on every input burst, self-hold skipped"
            )
        else:
            low = threshold - inp
            if t.get("hold_psc") is not None:
                psc = _fnum(t, "hold_psc")
            else:
                psc = round((threshold - inp / 2) / psp, 4)
            s = psp * psc
            if not (low - EPS <= s < threshold):
                raise SpecError(
                    f"port '{name}': self-hold s = psp x psc = {s:g} must satisfy "
                    f"{low:g} <= s < {threshold:g} (threshold - input <= s < threshold)"
                )
            plan.add_rules(name, name, [rule("block_to_block", psc)])
            sizing.update(
                {
                    "input": inp,
                    "hold_interval": [low, threshold],
                    "self_hold_s": round(s, 6),
                    "hold_psc": _clean(psc),
                }
            )
    # Direction-correct default: FEAGI refuses an input with outgoing cross-region mappings and
    # an output with incoming ones, so a port is an input unless the block sends out of it.
    plan.flex_ports.add(name)
    plan.default_port("inputs", name)
    plan.sizing[name] = {"template": "port", **sizing}


def _tpl_onset_pulse(t: dict[str, Any], plan: Plan) -> None:
    """gate -> Onset; a one-burst Delay copy of the gate inhibits Onset from the next burst.

    Both areas set ``neuron_psp_uniform_distribution: true``: without it the PSP is split across
    outgoing synapses and the gate does not drive a threshold-1 Onset at weight 1 and PSP 1
    (observed live).
    """
    name = _name(t)
    gate = _ref(t, "gate")
    assert gate is not None
    threshold = _fnum(t, "threshold", 1.0, positive=True)
    psp = _fnum(t, "psp", 1.0, positive=True)
    gate_psp = _fnum(t, "gate_psp", 1.0, positive=True)
    exc = _fnum(t, "exc_psc", 1.0, positive=True)
    if gate_psp * exc < threshold:
        raise SpecError(
            f"onset_pulse '{name}': gate_psp x exc_psc = {gate_psp * exc:g} is below the "
            f"threshold {threshold:g}; Onset would never fire"
        )
    inh_default = math.ceil(gate_psp * exc / psp - EPS)
    inh = _fnum(t, "inh_psc", float(inh_default), positive=True)
    if psp * inh < gate_psp * exc - EPS:
        raise SpecError(
            f"onset_pulse '{name}': inhibition {psp * inh:g} is smaller than the gate input "
            f"{gate_psp * exc:g}; Onset would keep firing"
        )
    onset, delay = f"{name}_Onset", f"{name}_Delay"
    props = neuron_props(threshold, psp, accumulate=False, psp_uniform=True)
    plan.add_area(onset, [1, 1, 1], props)
    plan.add_area(delay, [1, 1, 1], props)
    plan.add_rules(gate, onset, [rule("all_to_0-0-0", exc)])
    plan.add_rules(gate, delay, [rule("all_to_0-0-0", exc)])
    plan.add_rules(delay, onset, [rule("block_to_block", -inh)])
    plan.default_port("outputs", onset)
    plan.sizing[name] = {
        "template": "onset_pulse",
        "gate_input": gate_psp * exc,
        "inhibition": psp * inh,
        "net_second_burst": gate_psp * exc - psp * inh,
    }


def predicted_step_bursts(p_plus_d: float, leak: float, threshold: float) -> int | None:
    """Bursts for a bin to reach threshold under constant input: V_n = sum (p+d)(1-g)^i."""
    if p_plus_d <= 0:
        return None
    if leak <= 0:
        return math.ceil(threshold / p_plus_d - EPS)
    ceiling = p_plus_d / leak
    if ceiling < threshold - EPS:
        return None
    ratio = 1 - threshold * leak / p_plus_d
    if ratio <= 0:
        return 1
    n = math.log(ratio) / math.log(1 - leak)
    return max(1, math.ceil(n - EPS))


def _shift_rows(bins: int, shift: int) -> list[Any]:
    return [
        [["*", "*", f"0..{bins - shift - 1}"], ["?", "?", f"?+{shift}"]],
        [["*", "*", f"{bins - shift}..{bins - 1}"], ["?", "?", f"?-{bins - shift}"]],
    ]


_WRAP_MORPHOLOGIES = frozenset({"last_to_first", "first_to_last"})


def _tpl_ring_cpg(t: dict[str, Any], plan: Plan) -> None:
    """A self-holding ring: lateral excitation steps the active bin, inhibition clears it.

    ``wrap`` (default true) closes the ring with ``last_to_first`` / ``first_to_last``.
    ``wrap: false`` builds a one-shot chain: no wrap edges, the last bin holds while its drive
    lasts. Release check for a chain: with the drive off every bin must fall silent, so the
    self-hold plus the next-bin inhibition must be sized to allow that (adjacent active bins
    that hold each other can latch); confirm it with ``record_spikes`` after the drive stops.
    """
    name = _name(t)
    bins = _inum(t, "bins", minimum=2)
    wrap = t.get("wrap", True)
    if not isinstance(wrap, bool):
        raise SpecError(f"ring_cpg '{name}': 'wrap' must be true or false")
    threshold = _fnum(t, "threshold", positive=True)
    psp = _fnum(t, "psp", positive=True)
    leak = _fnum(t, "leak", 0.0, minimum=0.0)
    refractory = _inum(t, "refractory", 0)
    drive = _ref(t, "drive")
    assert drive is not None
    d = _fnum(t, "drive_d", positive=True)
    drive_psp = _fnum(t, "drive_psp", 1.0, positive=True)
    lateral = _fnum(t, "lateral_psc")
    if lateral <= 0:
        raise SpecError(f"ring_cpg '{name}': lateral_psc must be > 0")
    inhibit = _fnum(t, "inhibit_psc", -abs(lateral))
    if inhibit >= 0:
        raise SpecError(f"ring_cpg '{name}': inhibit_psc must be negative")
    low = threshold - d
    if t.get("hold_psc") is not None:
        hold_psc = _fnum(t, "hold_psc")
    else:
        hold_psc = round((threshold - d / 2) / psp, 4)
    s = psp * hold_psc
    if not (low - EPS <= s < threshold):
        raise SpecError(
            f"ring_cpg '{name}': self-hold s = {s:g} must satisfy {low:g} <= s < {threshold:g}"
        )
    plan.add_area(
        name,
        [1, 1, bins],
        neuron_props(threshold, psp, leak, refractory, psp_uniform=True),
        neurons_per_voxel=1,
    )
    ring_rules = [
        rule("block_to_block", hold_psc),
        rule("lateral_+z", lateral),
        rule("last_to_first", lateral),
        rule("lateral_-z", inhibit),
        rule("first_to_last", inhibit),
    ]
    if not wrap:
        ring_rules = [r for r in ring_rules if r["morphology_id"] not in _WRAP_MORPHOLOGIES]
    plan.add_rules(name, name, ring_rules)
    plan.add_rules(drive, name, [rule("0-0-0_to_all", d / drive_psp)])
    predicted = predicted_step_bursts(psp * lateral + d, leak, threshold)
    sizing: dict[str, Any] = {
        "template": "ring_cpg",
        "hold_interval": [low, threshold],
        "self_hold_s": round(s, 6),
        "hold_psc": _clean(hold_psc),
        "drive_psc": _clean(d / drive_psp),
        "predicted_step_bursts": predicted,
        "predicted_step_status": "uncalibrated: check the period with record_spikes",
        "wrap": wrap,
    }
    if not wrap:
        sizing["release_check"] = (
            "drive off: every bin must fall silent (record_spikes + analyze_run); self-hold "
            "and next-bin inhibition must allow it"
        )
        if t.get("seed") is None:
            plan.warnings.append(
                f"ring_cpg '{name}': wrap is false and there is no 'seed'; a chain with no "
                "onset seeding never starts at bin 0"
            )
    want = t.get("step_bursts")
    if want is not None and predicted != want:
        plan.warnings.append(
            f"ring_cpg '{name}': step_bursts {want} requested, model predicts {predicted} "
            "from lateral_psc, drive_d, leak and threshold; verify with record_spikes"
        )
    seed = t.get("seed")
    if seed is not None:
        seed_area = _ref(seed, "area")
        assert seed_area is not None
        b = _inum(seed, "bin", 0, minimum=0)
        if b >= bins:
            raise SpecError(f"ring_cpg '{name}': seed bin {b} is outside 0..{bins - 1}")
        seed_psp = _fnum(seed, "psp", 1.0, positive=True)
        seed_psc = _fnum(seed, "psc", float(math.ceil(threshold / seed_psp - EPS)), positive=True)
        morph = f"{name}_seed_bin{b}"
        plan.add_patterns(morph, [[["*", "*", "*"], [0, 0, b]]])
        plan.add_rules(seed_area, name, [rule(morph, seed_psc)])
        sizing["seed_psc"] = _clean(seed_psc)
    for ro in t.get("readouts") or []:
        ro_name = _ref(ro, "name")
        assert ro_name is not None
        shift = _inum(ro, "shift", 0, minimum=0)
        if shift >= bins:
            raise SpecError(f"ring_cpg '{name}': readout shift {shift} must be < bins {bins}")
        ro_thr = _fnum(ro, "threshold", 1.0, positive=True)
        ro_psc = _fnum(ro, "psc", float(math.ceil(ro_thr / psp - EPS)), positive=True)
        plan.add_area(
            ro_name, [1, 1, bins], neuron_props(ro_thr, 1.0, accumulate=False, psp_uniform=True)
        )
        if shift == 0:
            plan.add_rules(name, ro_name, [rule("block_to_block", ro_psc)])
        else:
            morph = f"{name}_readout_{ro_name}_shift{shift}"
            plan.add_patterns(morph, _shift_rows(bins, shift))
            plan.add_rules(name, ro_name, [rule(morph, ro_psc)])
    plan.default_port("outputs", name)
    for ro in t.get("readouts") or []:
        plan.default_port("outputs", str(ro["name"]).strip())
    plan.default_port("inputs", drive)
    plan.sizing[name] = sizing


def _runs(bins: list[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for b in sorted(bins):
        if runs and b == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], b)
        else:
            runs.append((b, b))
    return runs


def _tpl_servo_two_rest(t: dict[str, Any], plan: Plan) -> None:
    """Two rest voxels per channel (stance z+1 / z-1) from a tonic area, plus offset sources."""
    name = _name(t)
    opu = _ref(t, "opu")
    tonic = _ref(t, "tonic")
    assert opu is not None and tonic is not None
    depth = _inum(t, "depth", minimum=4)
    if "z0_is_max" in t:
        raise SpecError(
            f"servo_channel_two_rest '{name}': 'z0_is_max' is not accepted; the bin direction "
            "comes from the OPU's registered coding"
        )
    coding = plan.coders.get(opu)
    if coding is None:
        raise SpecError(
            f"servo_channel_two_rest '{name}': no registered coding for OPU '{opu}'; the OPU "
            "must be an existing area driven by a registered agent"
        )
    if coding.depth != depth:
        raise SpecError(
            f"servo_channel_two_rest '{name}': depth {depth} differs from OPU '{opu}' z depth "
            f"{coding.depth}"
        )
    channels = t.get("channels")
    if not isinstance(channels, list) or not channels:
        raise SpecError(f"servo_channel_two_rest '{name}': 'channels' must be a non-empty list")
    by_channel: dict[int, dict[str, Any]] = {}
    for ch in channels:
        if not isinstance(ch, dict) or "channel" not in ch or "reference" not in ch:
            raise SpecError(f"'{name}': each channel needs 'channel' and 'reference'")
        rng = ch.get("range")
        if not isinstance(rng, list) or len(rng) != 2:
            raise SpecError(f"'{name}': channel {ch.get('channel')} needs range [min, max]")
        by_channel[int(ch["channel"])] = ch
    n_channels = _inum(t, "opu_channels", max(by_channel) + 1, minimum=max(by_channel) + 1)
    tonic_psp = _fnum(t, "tonic_psp", 1.0, positive=True)
    tonic_psc = _fnum(t, "tonic_psc", positive=True)
    rest_thr = _fnum(t, "rest_threshold", 1.0, positive=True)
    rest_psp = _fnum(t, "rest_psp", 1.0, positive=True)
    opu_psc = _fnum(t, "opu_psc", 1.0, positive=True)
    allow_clamp = bool(t.get("allow_clamp", False))
    tonic_mp = tonic_psp * tonic_psc
    if tonic_mp < rest_thr:
        raise SpecError(
            f"servo_channel_two_rest '{name}': tonic input {tonic_mp:g} is below the rest "
            f"threshold {rest_thr:g}; the rest neurons would not fire"
        )
    stance: dict[int, int] = {}
    for c, ch in by_channel.items():
        lo, hi = float(ch["range"][0]), float(ch["range"][1])
        z = coding.bin_for_fraction(range_fraction(float(ch["reference"]), lo, hi))
        if z < 1 or z > depth - 2:
            raise SpecError(
                f"'{name}': channel {c} stance z={z} leaves no room for rest voxels at z+1 / z-1"
            )
        stance[c] = z
    rest = {"reflex": f"{name}_RestReflex", "pattern": f"{name}_RestPattern"}
    rest_z = {
        "reflex": {c: z + 1 for c, z in stance.items()},
        "pattern": {c: z - 1 for c, z in stance.items()},
    }
    props = neuron_props(rest_thr, rest_psp, accumulate=False, psp_uniform=True)
    for role, rest_area in rest.items():
        plan.add_area(rest_area, [n_channels, 1, depth], props)
        morph = f"{name}_tonic_to_rest_{role}"
        plan.add_patterns(
            morph, [[["*", "*", "*"], [c, 0, rest_z[role][c]]] for c in sorted(stance)]
        )
        plan.add_rules(tonic, rest_area, [rule(morph, tonic_psc)])
    to_opu = f"{name}_rest_to_opu"
    plan.add_patterns(to_opu, [[["*", "*", "*"], ["?", "?", "?"]]])
    for rest_area in rest.values():
        plan.add_rules(rest_area, opu, [rule(to_opu, opu_psc)])
    sources = t.get("sources") or []
    if not isinstance(sources, list):
        raise SpecError(f"'{name}': 'sources' must be a list")
    sizing: dict[str, Any] = {
        "template": "servo_channel_two_rest",
        "stance_z": {str(c): z for c, z in sorted(stance.items())},
        "rest_z_reflex": {str(c): z for c, z in sorted(rest_z["reflex"].items())},
        "rest_z_pattern": {str(c): z for c, z in sorted(rest_z["pattern"].items())},
        "sources": [],
    }
    exclusive_by_channel: dict[int, list[dict[str, Any]]] = {}
    for src in sources:
        role = src.get("role")
        if role not in rest and not src.get("exclusive"):
            raise SpecError(f"'{name}': source role must be 'reflex' or 'pattern'")
        area = _ref(src, "area")
        assert area is not None
        c = _inum(src, "channel", minimum=0)
        if c not in by_channel:
            raise SpecError(f"'{name}': source '{area}' uses channel {c} not in 'channels'")
        other = "pattern" if role == "reflex" else "reflex"
        src_psp = _fnum(src, "psp", 1.0, positive=True)
        exclusive = src.get("exclusive", False)
        if not isinstance(exclusive, bool):
            raise SpecError(f"'{name}': source '{area}' 'exclusive' must be true or false")
        compiled = compile_stance_offset_rows(
            src_axis=str(src.get("src_axis", "z")),
            src_bins=_inum(src, "src_bins", minimum=1),
            src_fixed=list(src.get("src_fixed") or ["*", "*", "*"]),
            channels=[
                {
                    "channel": c,
                    "reference": by_channel[c]["reference"],
                    "range": by_channel[c]["range"],
                }
            ],
            coding=coding,
            gain=_fnum(src, "gain"),
            deadband=_fnum(src, "deadband", 0.0, minimum=0.0),
            max_offset=src.get("max_offset"),
            coactive_z=None if exclusive else {c: rest_z[other][c]},
        )
        clamped = [w for w in compiled["warnings"] if "clamped" in w]
        if clamped and not allow_clamp:
            raise SpecError(f"'{name}' source '{area}': {clamped[0]}")
        plan.warnings.extend(f"'{name}' source '{area}': {w}" for w in compiled["warnings"])
        if not compiled["voxel_mappings"]:
            raise SpecError(f"'{name}' source '{area}': every source bin is in the deadband")
        off = f"{name}_{area}_offset"
        plan.add_patterns(off, [[vm["src"], vm["dst"]] for vm in compiled["voxel_mappings"]])
        plan.add_rules(area, opu, [rule(off, opu_psc)])
        if exclusive:
            _exclusive_source(
                name, area, src, c, compiled, rest, rest_z, tonic_mp, src_psp, plan, sizing
            )
            exclusive_by_channel.setdefault(c, []).append(src)
            continue
        axis = {"x": 0, "y": 1, "z": 2}[str(src.get("src_axis", "z")).lower()]
        fixed = list(src.get("src_fixed") or ["*", "*", "*"])
        inhibit_rows = []
        for a, b in _runs([r["src_bin"] for r in compiled["table"] if r["dst_z"] is not None]):
            row_src = list(fixed)
            row_src[axis] = a if a == b else f"{a}..{b}"
            inhibit_rows.append([row_src, [c, 0, rest_z[role][c]]])
        inh = math.ceil(tonic_mp / src_psp - EPS)
        inh_morph = f"{name}_{area}_inhibit_rest"
        plan.add_patterns(inh_morph, inhibit_rows)
        plan.add_rules(area, rest[role], [rule(inh_morph, -inh)])
        sizing["sources"].append(
            {
                "area": area,
                "role": role,
                "channel": c,
                "offset_rows": len(compiled["voxel_mappings"]),
                "coactive_z": rest_z[other][c],
                "inhibit_psc": -inh,
            }
        )
    for c, group in sorted(exclusive_by_channel.items()):
        declared = {str(g.get("area")): set(g.get("mutually_exclusive_with") or []) for g in group}
        for idx, first in enumerate(group):
            for second in group[idx + 1 :]:
                an, bn = str(first.get("area")), str(second.get("area"))
                if bn not in declared[an] and an not in declared[bn]:
                    plan.warnings.append(
                        f"'{name}': exclusive sources '{an}' and '{bn}' share channel {c} "
                        "without declared mutual exclusion ('mutually_exclusive_with'); "
                        "firing together would average their targets"
                    )
    plan.sizing[name] = sizing


def _exclusive_source(
    name: str,
    area: str,
    src: dict[str, Any],
    c: int,
    compiled: dict[str, Any],
    rest: dict[str, str],
    rest_z: dict[str, dict[int, int]],
    tonic_mp: float,
    src_psp: float,
    plan: Plan,
    sizing: dict[str, Any],
) -> None:
    """Exclusive source: rows land on z_target unchanged; it inhibits both rest neurons."""
    min_psc = math.ceil(tonic_mp / src_psp - EPS)
    inh = _fnum(src, "exclusive_inhibition_psc", float(min_psc), positive=True)
    if src_psp * inh < tonic_mp - EPS:
        raise SpecError(
            f"'{name}' source '{area}': exclusive_inhibition_psc {inh:g} x psp {src_psp:g} is "
            f"below the rest drive {tonic_mp:g}; the rest neurons would keep firing"
        )
    axis = {"x": 0, "y": 1, "z": 2}[str(src.get("src_axis", "z")).lower()]
    fixed = list(src.get("src_fixed") or ["*", "*", "*"])
    bins = [r["src_bin"] for r in compiled["table"] if r["dst_z"] is not None]
    for role, rest_area in rest.items():
        rows = []
        for a, b in _runs(bins):
            row_src = list(fixed)
            row_src[axis] = a if a == b else f"{a}..{b}"
            rows.append([row_src, [c, 0, rest_z[role][c]]])
        morph = f"{name}_{area}_inhibit_rest_{role}"
        plan.add_patterns(morph, rows)
        plan.add_rules(area, rest_area, [rule(morph, -inh)])
    sizing["sources"].append(
        {
            "area": area,
            "exclusive": True,
            "channel": c,
            "rows": [
                {"src_bin": r["src_bin"], "z_target": r["dst_z"]}
                for r in compiled["table"]
                if r["dst_z"] is not None
            ],
            "offset_rows": len(compiled["voxel_mappings"]),
            "inhibitions": [
                {"rest": rest[role], "z": rest_z[role][c], "psc": -_clean(inh)} for role in rest
            ],
            "inhibit_psc": -_clean(inh),
        }
    )


def _bins_of(t: dict[str, Any], key: str, size: int) -> set[int]:
    """Bins from a list of integers or an inclusive ``"a..b"`` string, inside ``0..size-1``."""
    value = t.get(key)
    if isinstance(value, str) and ".." in value:
        lo, _, hi = value.partition("..")
        try:
            bins = set(range(int(lo), int(hi) + 1))
        except ValueError:
            bins = set()
    elif isinstance(value, list) and all(
        isinstance(v, int) and not isinstance(v, bool) for v in value
    ):
        bins = set(value)
    else:
        bins = set()
    if not bins or min(bins) < 0 or max(bins) >= size:
        raise SpecError(
            f"'{t.get('name', '?')}': '{key}' must be bins inside 0..{size - 1} "
            '(a list like [3, 4, 5] or "3..5")'
        )
    return bins


def _level(current: float, leak: float, accumulate: bool) -> float:
    """Steady-state membrane potential under a constant per-burst input ``current``.

    ``V <- V * (1 - leak) + I`` with accumulation gives ``I / leak`` (unbounded without leak);
    without accumulation the potential is the input of the burst itself.
    """
    if not accumulate:
        return current
    if leak > 0:
        return current / leak
    return math.copysign(math.inf, current) if current else 0.0


def _tpl_phase_window_gate(t: dict[str, Any], plan: Plan) -> None:
    """A gate that passes a pulse to ``target`` only while the phase is inside ``window``.

    ``pulse`` (and the optional tonic ``enable``) excite the gate area; every phase bin outside
    ``window`` inhibits it. Sized from the stated PSPs and checked, with ``V <- V (1 - leak) + I``
    and fire at ``V >= T``: enable alone < T; pulse alone < T when ``enable`` is used (>= T when
    not); enable + pulse >= T; enable + pulse + inhibition < T.
    """
    name = _name(t)
    pulse = _ref(t, "pulse")
    phase = _ref(t, "phase")
    target = _ref(t, "target")
    enable = _ref(t, "enable", required=False)
    assert pulse is not None and phase is not None and target is not None
    phase_bins = _inum(t, "phase_bins", minimum=2)
    window = _bins_of(t, "window", phase_bins)
    out_of_window = [b for b in range(phase_bins) if b not in window]
    if not out_of_window:
        raise SpecError(f"phase_window_gate '{name}': 'window' covers every phase bin")
    threshold = _fnum(t, "threshold", positive=True)
    leak = _fnum(t, "leak", 0.0, minimum=0.0)
    refractory = _inum(t, "refractory", 0)
    accumulate = bool(t.get("accumulate", False))
    gate_psp = _fnum(t, "psp", 1.0, positive=True)
    pulse_psc = _fnum(t, "pulse_psc", 1.0, positive=True)
    pulse_in = _fnum(t, "pulse_psp", 1.0, positive=True) * pulse_psc
    phase_psp = _fnum(t, "phase_psp", 1.0, positive=True)
    enable_in = 0.0
    enable_psc = 0.0
    if enable is not None:
        enable_psc = _fnum(t, "enable_psc", 1.0, positive=True)
        enable_in = _fnum(t, "enable_psp", 1.0, positive=True) * enable_psc
    # inhibition (a magnitude) that keeps level(enable - inhibition) + pulse below the threshold
    if not accumulate:
        need = enable_in + pulse_in - threshold
    elif leak > 0:
        need = enable_in + leak * (pulse_in - threshold)
    else:
        need = 0.0
    if t.get("inhibit_psc") is not None:
        inh_psc = abs(_fnum(t, "inhibit_psc"))
    else:
        inh_psc = float(max(1, math.ceil(need / phase_psp + EPS)))
    inhibition = phase_psp * inh_psc
    checks = {
        "enable_alone": _level(enable_in, leak, accumulate),
        "pulse_alone": pulse_in,
        "enable_plus_pulse": _level(enable_in, leak, accumulate) + pulse_in,
        "enable_plus_pulse_minus_inhibition": _level(enable_in - inhibition, leak, accumulate)
        + pulse_in,
    }
    problems: list[str] = []
    if enable is not None:
        if checks["enable_alone"] >= threshold - EPS:
            problems.append(
                f"enable alone reaches {checks['enable_alone']:g} >= threshold {threshold:g}"
                + ("" if leak > 0 or not accumulate else " (an accumulating gate needs leak > 0)")
            )
        if checks["pulse_alone"] >= threshold - EPS:
            problems.append(f"pulse alone gives {pulse_in:g} >= threshold {threshold:g}")
    elif pulse_in < threshold - EPS:
        problems.append(f"pulse alone gives {pulse_in:g}, below threshold {threshold:g}")
    if checks["enable_plus_pulse"] < threshold - EPS:
        problems.append(
            f"enable + pulse gives {checks['enable_plus_pulse']:g} < threshold {threshold:g}"
        )
    if checks["enable_plus_pulse_minus_inhibition"] >= threshold - EPS:
        problems.append(
            "enable + pulse - inhibition gives "
            f"{checks['enable_plus_pulse_minus_inhibition']:g} >= threshold {threshold:g} "
            f"(inhibition {inhibition:g})"
        )
    if problems:
        raise SpecError(f"phase_window_gate '{name}': " + "; ".join(problems))
    plan.add_area(
        name,
        [1, 1, 1],
        neuron_props(threshold, gate_psp, leak, refractory, accumulate, psp_uniform=True),
    )
    plan.add_rules(pulse, name, [rule("all_to_0-0-0", pulse_psc)])
    if enable is not None:
        plan.add_rules(enable, name, [rule("all_to_0-0-0", enable_psc)])
    inhibit_morph = f"{name}_out_of_window_inhibit"
    rows = []
    for a, b in _runs(out_of_window):
        rows.append([["*", "*", a if a == b else f"{a}..{b}"], [0, 0, 0]])
    plan.add_patterns(inhibit_morph, rows)
    plan.add_rules(phase, name, [rule(inhibit_morph, -inh_psc)])
    target_psc = _fnum(t, "target_psc", 1.0, positive=True)
    plan.add_rules(
        name, target, [rule(str(t.get("target_morphology", "0-0-0_to_all")), target_psc)]
    )
    plan.default_port("outputs", name)
    plan.sizing[name] = {
        "template": "phase_window_gate",
        "threshold": threshold,
        "leak": leak,
        "accumulate": accumulate,
        "window_bins": sorted(window),
        "inhibited_bins": out_of_window,
        "inhibit_psc": -_clean(inh_psc),
        "inhibition": inhibition,
        "levels": {k: round(v, 6) for k, v in checks.items()},
        "model": "steady state of V <- V (1 - leak) + I; settling after a phase change ~ 1/leak",
    }


TEMPLATES: dict[str, Callable[[dict[str, Any], Plan], None]] = {
    "port": _tpl_port,
    "onset_pulse": _tpl_onset_pulse,
    "ring_cpg": _tpl_ring_cpg,
    "servo_channel_two_rest": _tpl_servo_two_rest,
    "phase_window_gate": _tpl_phase_window_gate,
}


# ------------------------------------------------------------------ expansion


def _read_ports(plan: Plan, ports: Any) -> None:
    if ports is None:
        return
    if not isinstance(ports, dict) or set(ports) - set(_DIRECTIONS):
        raise SpecError('\'ports\' must be {"inputs": [area names], "outputs": [area names]}')
    for direction, names in ports.items():
        if not (isinstance(names, list) and all(isinstance(n, str) and n.strip() for n in names)):
            raise SpecError(f"ports.{direction} must be a list of area names")
        plan.explicit_ports[direction] = list(dict.fromkeys(n.strip() for n in names))


def _read_port_encoding(plan: Plan, encoding: Any) -> None:
    """Read ``port_encoding``: each key a declared port, each entry a valid author entry."""
    if encoding is None:
        return
    if not isinstance(encoding, dict):
        raise SpecError("'port_encoding' must map declared port area names to encoding entries")
    declared = {n for names in plan.ports.values() for n in names}
    for raw_name, entry in encoding.items():
        name = raw_name.strip() if isinstance(raw_name, str) else ""
        if name not in declared:
            raise SpecError(
                f"port_encoding '{raw_name}' is not a declared port: add it to 'ports' (or use "
                "a template that declares it)"
            )
        if not isinstance(entry, dict):
            raise SpecError(f"port_encoding.{name} must be an object")
        problem = author_entry_error(entry)
        if problem:
            raise SpecError(f"port_encoding.{name}: {problem}")
        plan.port_encoding[name] = author_entry(*(entry.get(f) for f in PORT_ENCODING_FIELDS))


def _expand_region(spec: dict[str, Any]) -> dict[str, Any] | None:
    region = spec.get("region")
    if region is None:
        return None
    if not isinstance(region, dict):
        raise SpecError("'region' must be an object")
    if region.get("region_id"):
        return {"region_id": str(region["region_id"])}
    title = region.get("title")
    c2, c3 = region.get("coordinates_2d"), region.get("coordinates_3d")
    if not isinstance(title, str) or not title.strip():
        raise SpecError("region needs 'title' (or an existing 'region_id')")
    if not (isinstance(c3, list) and len(c3) == 3):
        raise SpecError("region needs coordinates_3d [x, y, z]")
    if c2 is not None and not (isinstance(c2, list) and len(c2) == 2):
        raise SpecError("region coordinates_2d must be [x, y] (omit it to place after siblings)")
    out = {"title": title.strip(), "coordinates_2d": c2, "coordinates_3d": c3}
    if region.get("parent_region_id"):
        out["parent_region_id"] = str(region["parent_region_id"])
    return out


def _place(plan: Plan, spec: dict[str, Any]) -> None:
    defaults = spec.get("defaults") or {}
    origin = defaults.get("origin") or (plan.region or {}).get("coordinates_3d")
    step = int(defaults.get("step", DEFAULT_STEP))
    for i, area in enumerate(plan.areas):
        if area["position"] is not None:
            continue
        if not (isinstance(origin, list) and len(origin) == 3):
            raise SpecError(
                f"area '{area['name']}' has no position and there is no origin: give the "
                "area a 'position', or 'defaults.origin', or a new region with coordinates_3d"
            )
        area["position"] = [
            int(origin[0]) + (i % GRID_COLUMNS) * step,
            int(origin[1]) + (i // GRID_COLUMNS) * step,
            int(origin[2]),
        ]


def calls_for(plan: Plan) -> list[dict[str, Any]]:
    """The ordered client calls a real run makes (area references by name)."""
    calls: list[dict[str, Any]] = []
    if plan.region and "title" in plan.region:
        region_args = dict(plan.region)
        if region_args.get("coordinates_2d") is None:
            region_args["coordinates_2d"] = "<one step past the sibling regions>"
        calls.append({"call": "create_brain_region", "args": region_args})
    region_ref = (plan.region or {}).get("region_id", "<region_id from create_brain_region>")
    for a in plan.areas:
        calls.append(
            {
                "call": "create_cortical_area",
                "args": {
                    "name": a["name"],
                    "cortical_type": a["cortical_type"],
                    "dimensions": a["dimensions"],
                    "position": a["position"],
                    "neurons_per_voxel": a["neurons_per_voxel"],
                    "properties": a["properties"],
                    "brain_region_id": region_ref,
                },
            }
        )
    for a in plan.areas:
        if a["modulators"]:
            calls.append(
                {
                    "call": "update_cortical_area",
                    "args": {"area": a["name"], "updates": {"modulators": a["modulators"]}},
                }
            )
    for m in plan.morphologies:
        calls.append(
            {
                "call": "create_morphology",
                "args": {
                    "morphology_name": m["name"],
                    "morphology_type": m["type"],
                    "morphology_parameters": m["parameters"],
                },
            }
        )
    for e in plan.edits:
        calls.append(
            {
                "call": "update_cortical_area",
                "args": {"area": e["name"], "updates": e["properties"]},
            }
        )
    for src, dst in plan.deletions:
        calls.append(
            {"call": "delete_cortical_mapping", "args": {"src_area": src, "dst_area": dst}}
        )
    for mp in plan.mappings.values():
        calls.append(
            {
                "call": "update_cortical_mapping",
                "args": {
                    "src_area": mp["src"],
                    "dst_area": mp["dst"],
                    "mapping_rules": mp["rules"],
                    "replace": mp["replace"],
                },
            }
        )
        if mp["reset_weights"]:
            calls.append(
                {
                    "call": "reset_mapping_weights",
                    "args": {"src_area": mp["src"], "dst_area": mp["dst"]},
                }
            )
        if mp["frozen"]:
            calls.append(
                {
                    "call": "set_mapping_plasticity_frozen",
                    "args": {"src_area": mp["src"], "dst_area": mp["dst"], "frozen": True},
                }
            )
    ports = {d: names for d, names in plan.ports.items() if names}
    if ports:
        properties: dict[str, Any] = {f"designated_{d}": names for d, names in ports.items()}
        if plan.port_encoding:
            properties["port_encoding"] = dict(plan.port_encoding)
        calls.append(
            {
                "call": "update_brain_region",
                "args": {"region_id": region_ref, "properties": properties},
            }
        )
    for i, c in enumerate(calls, start=1):
        c["n"] = i
    return calls


def coding_areas_of(spec: Any) -> list[str]:
    """Names of the existing OPU areas whose registered coding the spec's templates need.

    A ``regions`` spec is walked the same way: each region's templates, plus any top-level
    templates on the single-region shape.
    """
    chunks: list[Any] = []
    if isinstance(spec, dict):
        chunks.append(spec)
        for entry in spec.get("regions") or []:
            if isinstance(entry, dict):
                chunks.append(entry)
    names: list[str] = []
    for chunk in chunks:
        templates = chunk.get("templates") if isinstance(chunk, dict) else None
        for t in templates if isinstance(templates, list) else []:
            if isinstance(t, dict) and t.get("template") == "servo_channel_two_rest":
                opu = t.get("opu")
                if isinstance(opu, str) and opu.strip() and opu.strip() not in names:
                    names.append(opu.strip())
    return names


def _mapping_parse_error(mapping: Any, exc: BaseException) -> str:
    """Prefix a connectivity parse failure with the mapping that failed."""
    detail = str(exc)
    if (
        isinstance(mapping, dict)
        and isinstance(mapping.get("src"), str)
        and isinstance(mapping.get("dst"), str)
    ):
        src, dst = mapping["src"], mapping["dst"]
        prefix = f"mapping {src} -> {dst}: "
        if not detail.startswith(prefix):
            return prefix + detail
    return detail


def expand_spec(
    spec: Any, coders: dict[str, UnitCoding] | None = None
) -> tuple[dict[str, Any], Plan]:
    """Validate and expand a spec into ``(report, plan)``; errors come back in ``report``.

    ``coders`` maps an existing OPU area name (see :func:`coding_areas_of`) to its registered
    unit coding; ``servo_channel_two_rest`` needs it for the OPU it drives.
    """
    errors: list[str] = []
    plan = Plan()
    plan.coders = dict(coders or {})
    if not isinstance(spec, dict):
        return {"valid": False, "errors": ["spec must be a JSON object"], "warnings": []}, plan
    unknown = sorted(
        set(spec)
        - {
            "region",
            "defaults",
            "areas",
            "morphologies",
            "mappings",
            "templates",
            "delete",
            "edit_areas",
            "ports",
            "port_encoding",
        }
    )
    if unknown:
        errors.append(f"unknown spec keys: {unknown}")
    try:
        plan.region = _expand_region(spec)
    except SpecError as e:
        errors.append(str(e))
    for t in spec.get("templates") or []:
        kind = t.get("template") if isinstance(t, dict) else None
        expander = TEMPLATES.get(kind) if isinstance(kind, str) else None
        if expander is None:
            errors.append(f"unknown template {kind!r}; known: {sorted(TEMPLATES)}")
            continue
        try:
            expander(t, plan)
        except SpecError as e:
            errors.append(str(e))
    try:
        for a in spec.get("areas") or []:
            dims = a.get("dimensions")
            if not (isinstance(a.get("name"), str) and isinstance(dims, list) and len(dims) == 3):
                raise SpecError(f"area {a!r} needs 'name' and 'dimensions' [x, y, z]")
            ctype = str(a.get("cortical_type", "CUSTOM")).upper()
            area_props = memory_properties(
                a["name"], ctype, a.get("properties") or {}, a.get("mp_encoding")
            )
            if "psp_uniform" in a:
                flag = a["psp_uniform"]
                if not isinstance(flag, bool):
                    raise SpecError(f"area '{a['name']}': psp_uniform must be true or false")
                key = "neuron_psp_uniform_distribution"
                if key in area_props and area_props[key] != flag:
                    raise SpecError(
                        f"area '{a['name']}': psp_uniform and properties.{key} disagree"
                    )
                area_props[key] = flag
            if ctype == "MEMORY" and "neuron_post_synaptic_potential" not in area_props:
                plan.warnings.append(MEMORY_PSP_DEFAULT_WARNING.format(name=a["name"]))
            plan.add_area(
                a["name"],
                dims,
                area_props,
                int(a.get("neurons_per_voxel", 1)),
                a.get("position"),
                ctype,
                a.get("modulators"),
            )
        for index, morph in enumerate(spec.get("morphologies") or []):
            # A parse error must not abort the rest of the spec: ports are read later, and
            # stopping here reported "no declared ports" for a block that declared them.
            try:
                if not isinstance(morph, dict):
                    raise SpecError(f"morphologies[{index}] must be an object")
                name = str(morph.get("name"))
                parameters = morph.get("parameters")
                if not isinstance(parameters, dict):
                    raise SpecError(
                        f"morphology '{name}' rejected: each morphologies entry is "
                        f"{{name, type, parameters}}; 'parameters' must be an object"
                    )
                plan.add_morphology(name, str(morph.get("type")), parameters)
            except (SpecError, AttributeError, TypeError) as exc:
                errors.append(str(exc))
        for mp in spec.get("mappings") or []:
            try:
                if not (
                    isinstance(mp, dict)
                    and isinstance(mp.get("src"), str)
                    and isinstance(mp.get("dst"), str)
                    and isinstance(mp.get("rules"), list)
                    and mp["rules"]
                ):
                    raise SpecError(
                        f"mapping {mp!r} needs 'src', 'dst' and a non-empty 'rules' list"
                    )
                plan.add_rules(
                    mp["src"],
                    mp["dst"],
                    mp["rules"],
                    bool(mp.get("replace", False)),
                    mp.get("modulators"),
                    bool(mp.get("frozen", False)),
                    bool(mp.get("reset_weights", False)),
                )
            except (SpecError, AttributeError, TypeError) as exc:
                errors.append(_mapping_parse_error(mp, exc))
        for d in spec.get("delete") or []:
            if not (
                isinstance(d, dict)
                and isinstance(d.get("src"), str)
                and isinstance(d.get("dst"), str)
            ):
                raise SpecError(f"delete entry {d!r} needs 'src' and 'dst' area names")
            pair = (d["src"].strip(), d["dst"].strip())
            if pair in plan.deletions:
                raise SpecError(f"delete {pair[0]} -> {pair[1]} is listed twice")
            plan.deletions.append(pair)
        for item in spec.get("edit_areas") or []:
            props = item.get("properties") if isinstance(item, dict) else None
            if not (
                isinstance(item, dict)
                and isinstance(item.get("name"), str)
                and isinstance(props, dict)
                and props
            ):
                raise SpecError(
                    f"edit_areas entry {item!r} needs 'name' and non-empty 'properties'"
                )
            if any(x["name"] == item["name"] for x in plan.edits):
                raise SpecError(f"edit_areas lists '{item['name']}' twice")
            plan.edits.append({"name": item["name"].strip(), "properties": dict(props)})
        if plan.edits and not (plan.region and plan.region.get("region_id")):
            raise SpecError(
                "edit_areas needs 'region': {region_id} of the region holding the areas"
            )
        _read_ports(plan, spec.get("ports"))
        _read_port_encoding(plan, spec.get("port_encoding"))
        check_memory_wiring(plan)
        errors.extend(plan.port_direction_errors())
        _place(plan, spec)
    except (SpecError, AttributeError, TypeError) as e:
        errors.append(str(e))
    _warn_split_psp_gates(plan)
    own = {a["name"] for a in plan.areas}
    morph_names = {m["name"] for m in plan.morphologies}
    touched = {n for pair in [*plan.mappings, *plan.deletions] for n in pair}
    touched.update(e["name"] for e in plan.edits)
    external = sorted(touched - own)
    if plan.areas and not plan.region:
        plan.warnings.append(
            "no 'region': areas need a parent region; the real run requires 'region'"
        )
    ports = plan.ports
    if plan.areas and not (ports["inputs"] or ports["outputs"]):
        plan.warnings.append(
            "block has no declared ports: the region's designated inputs and outputs stay "
            "empty, so the Trainer and Brain Hub packaging cannot find it; add "
            "'ports': {'inputs': [...], 'outputs': [...]} (area names) or use a template"
        )
    touched.update(n for names in ports.values() for n in names)
    external = sorted(touched - own)
    report = {
        "valid": not errors,
        "errors": errors,
        "warnings": plan.warnings,
        "summary": {
            "areas": len(plan.areas),
            "morphologies": len(morph_names),
            "mappings": len(plan.mappings),
            "deletions": len(plan.deletions),
            "edits": len(plan.edits),
        },
        "ports": ports,
        "sizing": plan.sizing,
        "external": external,
        "calls": calls_for(plan) if not errors else [],
    }
    return report, plan


_REGION_ENTRY_KEYS = {
    "region",
    "defaults",
    "areas",
    "morphologies",
    "mappings",
    "templates",
    "delete",
    "edit_areas",
    "ports",
    "port_encoding",
}


def _region_label(plan: Plan, index: int) -> str:
    region = plan.region or {}
    title = region.get("title") or region.get("region_id")
    return str(title) if title else f"regions[{index}]"


def region_set_calls(plans: list[Plan], link_plan: Plan) -> list[dict[str, Any]]:
    """Calls for every region, in order, then the cross-region links. ``n`` is renumbered."""
    calls: list[dict[str, Any]] = []
    for plan in plans:
        calls.extend(calls_for(plan))
    calls.extend(calls_for(link_plan))
    for n, call in enumerate(calls, start=1):
        call["n"] = n
    return calls


def _anchor(position: Any) -> list[int] | None:
    """``[x, y, z]`` ints, or None when the position is missing or not a point."""
    if not isinstance(position, list) or len(position) != 3:
        return None
    try:
        return [int(position[0]), int(position[1]), int(position[2])]
    except (TypeError, ValueError):
        return None


def placement_problems_for(areas: list[dict[str, Any]]) -> list[str]:
    """Origin-exclusion and label-spacing problems among areas this spec creates.

    Existing live areas are not read. Each problem names the area and the rule it breaks.
    """
    problems: list[str] = []
    geometry: dict[str, Any] = {}
    for area in areas:
        name = area.get("name")
        label = name.strip() if isinstance(name, str) and name.strip() else "area"
        anchor = _anchor(area.get("position"))
        if anchor is None:
            continue
        origin = check_origin_exclusion(anchor)
        if origin:
            problems.append(f"{label}: {origin}")
        close = check_min_separation_to_existing(anchor, geometry)
        if close:
            problems.append(f"{label}: {close}")
        key = label if label not in geometry else f"{label}_{len(geometry)}"
        geometry[key] = {"cortical_name": label, "coordinates_3d": anchor}
    return problems


def _modulator_ids(value: Any) -> int:
    """How many modulator id strings a list holds."""
    if not isinstance(value, list):
        return 0
    return sum(1 for item in value if isinstance(item, str) and item.strip())


def modulator_count(plans: list[Plan]) -> int:
    """Modulator ids on areas and on mapping rules (mapping-level ids are copied onto rules)."""
    total = 0
    for plan in plans:
        for area in plan.areas:
            total += _modulator_ids(area.get("modulators"))
        for mapping in plan.mappings.values():
            for rule_ in mapping.get("rules") or []:
                if isinstance(rule_, dict):
                    total += _modulator_ids(rule_.get("modulators"))
    return total


def calls_by_kind(calls: list[dict[str, Any]]) -> dict[str, int]:
    """How many planned calls there are of each kind, in first-seen order."""
    counts: dict[str, int] = {}
    for call in calls:
        kind = call.get("call")
        if isinstance(kind, str) and kind:
            counts[kind] = counts.get(kind, 0) + 1
    return counts


def _summary_count(report: dict[str, Any], key: str, fallback: int) -> int:
    """An integer from the expander's ``summary``, or ``fallback`` when it is absent."""
    summary = report.get("summary")
    if isinstance(summary, dict):
        value = summary.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return fallback


def present_dry_run_report(
    report: dict[str, Any],
    plans: list[Plan],
    planned_calls: list[dict[str, Any]],
    *,
    include_calls: bool,
) -> dict[str, Any]:
    """Shape a dry-run reply. The call list is attached only when ``include_calls`` is set.

    ``errors`` and ``warnings`` stay as the expander wrote them. ``counts`` (areas, mappings,
    modulators, calls by kind) and ``placement_problems`` are always filled from the plan.
    A non-empty ``calls`` list already on ``report`` is dropped unless ``include_calls`` is set.
    An empty list (a failed validation) is left in place.
    """
    areas = [area for plan in plans for area in plan.areas]
    report["counts"] = {
        "areas": _summary_count(report, "areas", sum(len(plan.areas) for plan in plans)),
        "mappings": _summary_count(report, "mappings", sum(len(plan.mappings) for plan in plans)),
        "modulators": modulator_count(plans),
        "calls_by_kind": calls_by_kind(planned_calls),
    }
    report["placement_problems"] = placement_problems_for(areas)
    if include_calls:
        if not report.get("calls"):
            report["calls"] = planned_calls
    elif report.get("calls"):
        del report["calls"]
    return report


def stamp_region_coordinates(plans: list[Plan], regions: dict[str, Any]) -> dict[str, list[int]]:
    """Fill each new region that omitted ``coordinates_2d``, one step past the last sibling.

    Regions earlier in the spec count as siblings, so two omitted positions do not land on
    the same cell. Returns ``{title: [x, y]}`` for the ones this call placed.
    """
    working = dict(regions)
    root = next(
        (
            rid
            for rid, entry in working.items()
            if isinstance(entry, dict) and entry.get("parent_region_id") is None
        ),
        None,
    )
    placed: dict[str, list[int]] = {}
    for index, plan in enumerate(plans):
        region = plan.region or {}
        if "title" not in region or region.get("coordinates_2d") is not None:
            continue
        coords = auto_region_2d(working, region.get("parent_region_id"))
        region["coordinates_2d"] = coords
        parent = region.get("parent_region_id") or root
        working[f"__spec_{index}"] = {"parent_region_id": parent, "coordinate_2d": coords}
        placed[str(region["title"])] = coords
    return placed


def _cross_link_direction_errors(plans: list[Plan], link_plan: Plan) -> list[str]:
    """Apply the single-region 409 port rule to links, then drop the temporary edges."""
    owner = {a["name"]: plan for plan in plans for a in plan.areas}
    grouped: dict[int, list[tuple[str, str]]] = {}
    for src, dst in link_plan.mappings:
        for name in (src, dst):
            plan = owner.get(name)
            if plan is None:
                continue
            grouped.setdefault(plans.index(plan), []).append((src, dst))
    errors: list[str] = []
    for index, edges in grouped.items():
        plan = plans[index]
        added: list[tuple[str, str]] = []
        for src, dst in edges:
            key = (src, dst)
            if key in plan.mappings:
                continue
            plan.mappings[key] = link_plan.mappings[key]
            added.append(key)
        errors.extend(plan.port_direction_errors())
        for key in added:
            del plan.mappings[key]
    return errors


def expand_region_set(
    spec: Any, coders: dict[str, UnitCoding] | None = None
) -> tuple[dict[str, Any], list[Plan], Plan]:
    """Expand a ``regions`` + ``links`` spec into one plan per region and one plan of links.

    Each region entry is expanded by :func:`expand_spec`. ``links`` are mappings between
    regions (an end that no region creates is an existing area). The report's ``calls`` list
    every region's calls, then the links. On any error, ``calls`` is empty.
    """
    link_plan = Plan()
    if not isinstance(spec, dict):
        empty: dict[str, Any] = {
            "valid": False,
            "errors": ["spec must be a JSON object"],
            "warnings": [],
            "calls": [],
        }
        return empty, [], link_plan
    errors: list[str] = []
    mixed = sorted(set(spec) & _REGION_ENTRY_KEYS)
    if mixed:
        errors.append(
            f"'regions' cannot be combined with {mixed}; put those keys inside each region"
        )
    extra = sorted(set(spec) - {"regions", "links"} - set(mixed))
    if extra:
        errors.append(f"unknown spec keys: {extra}")
    entries = spec.get("regions")
    if not isinstance(entries, list) or not entries:
        errors.append("'regions' must be a non-empty list of region specs")
        entries = []
    plans: list[Plan] = []
    warnings: list[str] = []
    per_region: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"regions[{index}] must be an object")
            plans.append(Plan())
            per_region.append({"title": f"regions[{index}]", "ports": {}, "sizing": {}})
            continue
        region_report, plan = expand_spec(entry, coders)
        plans.append(plan)
        label = _region_label(plan, index)
        errors.extend(f"{label}: {err}" for err in region_report["errors"])
        warnings.extend(f"{label}: {warn}" for warn in region_report["warnings"])
        per_region.append(
            {
                "title": label,
                "ports": region_report.get("ports"),
                "sizing": region_report.get("sizing"),
                "summary": region_report.get("summary"),
            }
        )
    seen_titles: dict[str, int] = {}
    seen_areas: dict[str, str] = {}
    seen_morphs: dict[str, str] = {}
    for index, plan in enumerate(plans):
        label = per_region[index]["title"]
        if label in seen_titles:
            errors.append(f"region title '{label}' is used twice")
        seen_titles[label] = index
        for area in plan.areas:
            previous = seen_areas.get(area["name"])
            if previous:
                errors.append(f"area '{area['name']}' is defined in '{previous}' and '{label}'")
            else:
                seen_areas[area["name"]] = label
        for morph in plan.morphologies:
            previous = seen_morphs.get(morph["name"])
            if previous:
                errors.append(
                    f"morphology '{morph['name']}' is defined in '{previous}' and '{label}'"
                )
            else:
                seen_morphs[morph["name"]] = label
    raw_links = spec.get("links") or []
    if not isinstance(raw_links, list):
        errors.append("'links' must be a list of mappings")
        raw_links = []
    for link in raw_links:
        if not (
            isinstance(link, dict)
            and isinstance(link.get("src"), str)
            and isinstance(link.get("dst"), str)
            and isinstance(link.get("rules"), list)
            and link["rules"]
        ):
            errors.append(f"link {link!r} needs 'src', 'dst' and a non-empty 'rules' list")
            continue
        src, dst = link["src"].strip(), link["dst"].strip()
        src_owner = seen_areas.get(src)
        dst_owner = seen_areas.get(dst)
        if src_owner is None and dst_owner is None:
            errors.append(f"link {src} -> {dst} touches none of the regions in this spec")
            continue
        if src_owner is not None and src_owner == dst_owner:
            errors.append(
                f"link {src} -> {dst} stays inside '{src_owner}'; put it in that region's mappings"
            )
            continue
        try:
            link_plan.add_rules(
                src,
                dst,
                link["rules"],
                bool(link.get("replace", False)),
                link.get("modulators"),
                bool(link.get("frozen", False)),
                bool(link.get("reset_weights", False)),
            )
        except SpecError as exc:
            errors.append(str(exc))
    if not errors and link_plan.mappings:
        scratch = Plan()
        scratch.areas = [area for plan in plans for area in plan.areas]
        scratch.mappings = link_plan.mappings
        try:
            check_memory_wiring(scratch)
        except SpecError as exc:
            errors.append(str(exc))
    if not errors and link_plan.mappings:
        errors.extend(_cross_link_direction_errors(plans, link_plan))
    owned = set(seen_areas)
    external = sorted({name for pair in link_plan.mappings for name in pair} - owned)
    report: dict[str, Any] = {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "regions": per_region,
        "ports": {row["title"]: row["ports"] for row in per_region},
        "sizing": {row["title"]: row["sizing"] for row in per_region},
        "links": [{"src": mp["src"], "dst": mp["dst"]} for mp in link_plan.mappings.values()],
        "external": external,
        "summary": {
            "regions": len([p for p in plans if p.region or p.areas]),
            "areas": sum(len(p.areas) for p in plans),
            "mappings": sum(len(p.mappings) for p in plans) + len(link_plan.mappings),
            "links": len(link_plan.mappings),
        },
        "calls": region_set_calls(plans, link_plan) if not errors else [],
    }
    return report, plans, link_plan


# ------------------------------------------------------------------ execution


def _is_error(result: Any) -> bool:
    return isinstance(result, dict) and ("error" in result or result.get("success") is False)


def _already_exists(result: Any) -> bool:
    text = f"{result.get('error', '')} {result.get('message', '')}".lower()
    return "409" in text or "already exists" in text


async def _confirm_region_2d(
    client: Any, region_id: str, requested: list[int], created: dict[str, Any]
) -> dict[str, Any]:
    """Compare the region's stored brain-map position with the requested one; fix a mismatch.

    The create answer carries ``coordinate_2d``. When it differs from the request (something
    between the spec and the genome moved the region) the region is updated once and re-read.
    """
    actual = created.get("coordinate_2d")
    out: dict[str, Any] = {"requested": requested, "actual": actual}
    if actual == requested:
        return out
    out["mismatch"] = True
    fixed = await client.update_brain_region(region_id, {"coordinate_2d": requested})
    out["update"] = "ok" if not _is_error(fixed) else fixed
    regions = await client.get_regions_members()
    entry = regions.get(region_id) if isinstance(regions, dict) else None
    out["after_update"] = entry.get("coordinate_2d") if isinstance(entry, dict) else None
    return out


async def execute_plan(client: Any, plan: Plan) -> dict[str, Any]:
    """Run a plan through the client's create and mapping paths, then verify it.

    Stops at the first failure and rolls back what this call created (its areas, then its
    region); morphologies stay and are listed. A mapping it wrote between two areas it did
    not create gets its earlier rules back, or is deleted when it had none. Returns
    ``{created, failed, verification}`` plus ``rolled_back`` and ``restored_mappings`` after
    a failure that had changed something.
    """
    created: dict[str, Any] = {
        "region_id": None,
        "areas": {},
        "morphologies": [],
        "morphologies_reused": [],
        "mappings": [],
        "edits": [],
        "deleted_mappings": [],
        "frozen_mappings": [],
        "weights": [],
    }
    undo: list[tuple[str, str, str, list[dict[str, Any]]]] = []
    outcome = await _run_plan(client, plan, created, undo)
    if outcome.get("failed") and undo:
        outcome["restored_mappings"] = await _restore_mappings(client, undo)
    if outcome.get("failed") and (created["areas"] or created["region_id"]):
        outcome["rolled_back"] = await _rollback(client, plan, created)
    return outcome


async def _restore_mappings(
    client: Any, undo: list[tuple[str, str, str, list[dict[str, Any]]]]
) -> dict[str, Any]:
    """Put back the rules each written mapping had before this call, newest first."""
    restored: list[str] = []
    errors: list[str] = []
    for label, src_id, dst_id, prior in reversed(undo):
        if prior:
            res = await client.update_cortical_mapping(src_id, dst_id, prior)
        else:
            res = await client.delete_cortical_mapping(src_id, dst_id)
        if _is_error(res):
            errors.append(f"{label}: {res.get('message') or res.get('error')}")
        else:
            restored.append(label)
    return {"restored": restored, "errors": errors}


async def execute_region_set(client: Any, plans: list[Plan], link_plan: Plan) -> dict[str, Any]:
    """Run each region plan, then the cross-region links.

    A failure rolls back that region (via :func:`execute_plan`) and every new region earlier
    in the spec. An existing region that the spec only edited is not deleted.
    """
    made: list[tuple[Plan, dict[str, Any]]] = []
    verifications: list[Any] = []
    for plan in plans:
        outcome = await execute_plan(client, plan)
        if outcome.get("failed"):
            earlier = [
                await _rollback(client, prev_plan, prev_created)
                for prev_plan, prev_created in reversed(made)
            ]
            if earlier:
                outcome["rolled_back_earlier_regions"] = earlier
            return outcome
        made.append((plan, outcome["created"]))
        verifications.append(outcome.get("verification"))
    link_verification = None
    if link_plan.mappings:
        link_out = await execute_plan(client, link_plan)
        if link_out.get("failed"):
            link_out["rolled_back_earlier_regions"] = [
                await _rollback(client, prev_plan, prev_created)
                for prev_plan, prev_created in reversed(made)
            ]
            return link_out
        link_verification = link_out.get("verification")
    return {
        "created": {
            "regions": [created for _, created in made],
            "links": [{"src": mp["src"], "dst": mp["dst"]} for mp in link_plan.mappings.values()],
        },
        "failed": None,
        "verification": {"regions": verifications, "links": link_verification},
    }


async def _rollback(client: Any, plan: Plan, created: dict[str, Any]) -> dict[str, Any]:
    """Delete the areas (newest first) and then the region this call created."""
    errors: list[str] = []
    removed: list[str] = []
    for name, cid in reversed(list(created["areas"].items())):
        res = await client.delete_cortical_area(cid)
        if _is_error(res):
            errors.append(f"area {name}: {res.get('message') or res.get('error')}")
        else:
            removed.append(name)
    region_removed = False
    made_region = bool(plan.region and "title" in plan.region and created["region_id"])
    if made_region and not errors:
        res = await client.delete_brain_region(created["region_id"])
        if _is_error(res):
            errors.append(f"region: {res.get('message') or res.get('error')}")
        else:
            region_removed = True
    return {
        "areas_removed": removed,
        "region_removed": region_removed,
        "leftover_morphologies": list(created["morphologies"]),
        "errors": errors,
    }


async def _run_plan(
    client: Any,
    plan: Plan,
    created: dict[str, Any],
    undo: list[tuple[str, str, str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    from feagi_mcp.synapse_counts import edge_synapse_counts

    live = await client.get_cortical_id_name_mapping()
    if not isinstance(live, dict) or live.get("error"):
        return {"created": created, "failed": {"step": "read live areas", "detail": live}}
    by_name: dict[str, list[str]] = {}
    for cid, nm in live.items():
        if isinstance(nm, str):
            by_name.setdefault(nm.strip(), []).append(cid)
    conflicts = sorted(a["name"] for a in plan.areas if a["name"] in by_name)
    if conflicts:
        return {
            "created": created,
            "failed": {
                "step": "preflight",
                "error": "area names already exist",
                "names": conflicts,
            },
        }
    own = {a["name"] for a in plan.areas}
    ids: dict[str, str] = {}
    needed = [n for pair in [*plan.mappings, *plan.deletions] for n in pair]
    needed += [e["name"] for e in plan.edits]
    needed += [n for names in plan.ports.values() for n in names]
    for n in needed:
        if n in own or n in ids:
            continue
        hits = by_name.get(n) or ([n] if n in live else [])
        if len(hits) != 1:
            return {
                "created": created,
                "failed": {
                    "step": "preflight",
                    "error": "external area not found or ambiguous",
                    "name": n,
                    "matches": len(hits),
                },
            }
        ids[n] = hits[0]
    for (src, dst), mp in plan.mappings.items():
        for r in mp["rules"]:
            morph = r["morphology_id"]
            bad_src = morph == "associative_memory" and src not in own
            bad_dst = morph == "episodic_memory" and dst not in own
            if (bad_src and not is_memory_cortical_id(ids[src])) or (
                bad_dst and not is_memory_cortical_id(ids[dst])
            ):
                return {
                    "created": created,
                    "failed": {
                        "step": "preflight",
                        "error": f"{morph} needs a MEMORY area at the "
                        f"{'source' if morph == 'associative_memory' else 'destination'}",
                        "mapping": f"{src} -> {dst}",
                    },
                }
    if plan.edits:
        regions = await client.get_regions_members()
        entry = (
            regions.get((plan.region or {}).get("region_id")) if isinstance(regions, dict) else None
        )
        members = set(entry.get("areas") or []) if isinstance(entry, dict) else None
        outside = [
            e["name"] for e in plan.edits if members is None or ids[e["name"]] not in members
        ]
        if outside:
            return {
                "created": created,
                "failed": {
                    "step": "preflight",
                    "error": "edit_areas names are not members of the region",
                    "names": outside,
                },
            }
    region_id = (plan.region or {}).get("region_id")
    if plan.region and "title" in plan.region:
        res = await client.create_brain_region(**plan.region)
        if _is_error(res) or not res.get("region_id"):
            return {"created": created, "failed": {"step": "create_brain_region", "detail": res}}
        region_id = res["region_id"]
        created["region_coordinates_2d"] = await _confirm_region_2d(
            client, region_id, plan.region["coordinates_2d"], res
        )
    created["region_id"] = region_id
    if plan.areas and not region_id:
        return {
            "created": created,
            "failed": {"step": "preflight", "error": "areas need a 'region' in the spec"},
        }
    for a in plan.areas:
        res = await client.create_cortical_area(
            name=a["name"],
            cortical_type=a["cortical_type"],
            dimensions=a["dimensions"],
            position=a["position"],
            neurons_per_voxel=a["neurons_per_voxel"],
            properties=a["properties"] or None,
            brain_region_id=region_id,
        )
        cid = res.get("cortical_id") if isinstance(res, dict) else None
        if cid:
            # record before any check so a rollback also removes an area created with a failure
            created["areas"][a["name"]] = cid
            ids[a["name"]] = cid
        if _is_error(res) or not cid:
            return {
                "created": created,
                "failed": {"step": f"create_cortical_area {a['name']}", "detail": res},
            }
        if a["cortical_type"] == "MEMORY" and not is_memory_cortical_id(cid):
            return {
                "created": created,
                "failed": {
                    "step": f"create_cortical_area {a['name']}",
                    "error": "MEMORY area got a non-memory id (decoded byte 0 must be 'm')",
                    "cortical_id": cid,
                },
            }
        rejected = res.get("rejected_properties")
        if rejected:
            return {
                "created": created,
                "failed": {"step": f"neuron properties of {a['name']}", "rejected": rejected},
            }
    for m in plan.morphologies:
        res = await client.create_morphology(m["name"], m["type"], m["parameters"])
        if _is_error(res):
            if _already_exists(res):
                created["morphologies_reused"].append(m["name"])
                continue
            return {
                "created": created,
                "failed": {"step": f"create_morphology {m['name']}", "detail": res},
            }
        created["morphologies"].append(m["name"])
        problem = await _morphology_readback_problem(client, m)
        if problem is not None:
            return {
                "created": created,
                "failed": {"step": f"verify stored morphology {m['name']}", "detail": problem},
            }
    for e in plan.edits:
        res = await client.update_cortical_area(ids[e["name"]], e["properties"])
        if _is_error(res):
            return {
                "created": created,
                "failed": {"step": f"update_cortical_area {e['name']}", "detail": res},
            }
        created["edits"].append(e["name"])
    for a in plan.areas:
        if a["modulators"]:
            res = await client.update_cortical_area(ids[a["name"]], {"modulators": a["modulators"]})
            if _is_error(res):
                return {
                    "created": created,
                    "failed": {"step": f"set modulators of {a['name']}", "detail": res},
                }
    for src, dst in plan.deletions:
        res = await client.delete_cortical_mapping(ids[src], ids[dst])
        if _is_error(res):
            return {
                "created": created,
                "failed": {"step": f"delete_cortical_mapping {src} -> {dst}", "detail": res},
            }
        created["deleted_mappings"].append({"src": src, "dst": dst})
    # Ports first: a mapping that crosses a region edge is only accepted between ports (R2).
    failed = await _declare_ports(client, plan, ids, region_id, created)
    if failed:
        return {"created": created, "failed": failed}
    for mp in plan.mappings.values():
        src_id, dst_id = ids[mp["src"]], ids[mp["dst"]]
        rules = list(mp["rules"])
        between_existing = mp["src"] not in own and mp["dst"] not in own
        prior: list[dict[str, Any]] = []
        if between_existing or (
            not mp["replace"] and (mp["src"] not in own or mp["dst"] not in own)
        ):
            current = await client.get_cortical_mapping(src_id, dst_id)
            old = current.get("rules") if isinstance(current, dict) else None
            if isinstance(old, list):
                prior = [r for r in old if isinstance(r, dict)]
        if not mp["replace"]:
            rules = prior + rules
        res = await client.update_cortical_mapping(src_id, dst_id, rules)
        if _is_error(res):
            return {
                "created": created,
                "failed": {
                    "step": f"update_cortical_mapping {mp['src']} -> {mp['dst']}",
                    "detail": res,
                },
            }
        if between_existing:
            undo.append((f"{mp['src']} -> {mp['dst']}", src_id, dst_id, prior))
        if mp["replace"] or mp["reset_weights"]:
            weights = "kept"
            if mp["reset_weights"]:
                label = f"{mp['src']} -> {mp['dst']}"
                stored = await client.get_cortical_mapping(src_id, dst_id)
                stored_rules = stored.get("rules") if isinstance(stored, dict) else None
                if not isinstance(stored_rules, list) or len(stored_rules) != len(rules):
                    return {
                        "created": created,
                        "failed": {
                            "step": f"read back {label} before reset_weights",
                            "detail": {"sent_rules": len(rules), "stored": stored},
                        },
                    }
                reset = await reset_mapping_native_first(client, src_id, dst_id)
                if _is_error(reset):
                    return {
                        "created": created,
                        "failed": {"step": f"reset_weights {label}", "detail": reset},
                    }
                # The native route always resets; the recreate path reports what it measured.
                weights = "reset" if reset.get("weights_reset", True) else "kept"
            created["weights"].append({"src": mp["src"], "dst": mp["dst"], "weights": weights})
        if mp["frozen"]:
            frozen_step = f"freeze {mp['src']} -> {mp['dst']}"
            res = await client.set_mapping_plasticity_frozen(src_id, dst_id, True)
            if _is_error(res):
                return {"created": created, "failed": {"step": frozen_step, "detail": res}}
            read = await client.get_mapping_plasticity_frozen(src_id, dst_id)
            if _is_error(read) or not (isinstance(read, dict) and read.get("frozen") is True):
                return {"created": created, "failed": {"step": frozen_step, "detail": read}}
            created["frozen_mappings"].append({"src": mp["src"], "dst": mp["dst"]})
        created["mappings"].append({"src": mp["src"], "dst": mp["dst"], "rules": len(mp["rules"])})
    verification = await _verify(client, plan, ids, edge_synapse_counts)
    return {"created": created, "failed": None, "verification": verification}


async def _declare_ports(
    client: Any, plan: Plan, ids: dict[str, str], region_id: str | None, created: dict[str, Any]
) -> dict[str, Any] | None:
    """Write the plan's ports to the region's designated lists and read them back.

    Uses ``PUT /v1/region/region`` (``designated_inputs`` / ``designated_outputs``, lists of
    cortical ids). Entries already designated on the region are kept. Returns a ``failed``
    entry, or None when nothing was declared or the read-back matches.
    """
    wanted = {d: [ids[n] for n in names] for d, names in plan.ports.items() if names}
    if not wanted or not region_id:
        return None
    regions = await client.get_regions_members()
    entry = regions.get(region_id) if isinstance(regions, dict) else None
    entry = entry if isinstance(entry, dict) else {}
    props: dict[str, Any] = {}
    for d, cids in wanted.items():
        key = f"designated_{d}"
        existing = [c for c in entry.get(key) or [] if isinstance(c, str)]
        props[key] = list(dict.fromkeys([*existing, *cids]))
    encoding = {ids[n]: dict(e) for n, e in plan.port_encoding.items()}
    if encoding:
        props["port_encoding"] = encoding
    res = await client.update_brain_region(region_id, props)
    if _is_error(res):
        return {"step": "declare ports (update_brain_region)", "detail": res}
    after = await client.get_regions_members()
    entry = after.get(region_id) if isinstance(after, dict) else None
    entry = entry if isinstance(entry, dict) else {}
    missing = {
        key: [c for c in cids if c not in (entry.get(key) or [])]
        for key, cids in props.items()
        if key != "port_encoding"
    }
    missing = {k: v for k, v in missing.items() if v}
    stored = entry.get("port_encoding")
    stored = stored if isinstance(stored, dict) else {}
    unstored = [c for c in encoding if (stored.get(c) or {}).get("source") != "author"]
    if unstored:
        missing["port_encoding"] = unstored
    if missing:
        return {"step": "verify declared ports", "error": "not stored", "missing": missing}
    created["ports"] = {d: list(names) for d, names in plan.ports.items()}
    if encoding:
        created["port_encoding"] = {n: dict(e) for n, e in plan.port_encoding.items()}
    return None


def _expected_rows(morphology: dict[str, Any]) -> int:
    """Rows a patterns or vectors morphology was created with (0 for other types)."""
    kind = str(morphology.get("type") or "").strip().lower()
    key = {"patterns": "patterns", "vectors": "vectors"}.get(kind)
    params = morphology.get("parameters")
    rows = params.get(key) if key and isinstance(params, dict) else None
    return len(rows) if isinstance(rows, list) else 0


async def _morphology_readback_problem(client: Any, morphology: dict[str, Any]) -> str | None:
    """Error text when FEAGI stored fewer rows than were sent (an empty list is the usual case)."""
    expected = _expected_rows(morphology)
    if expected == 0:
        return None
    name = morphology["name"]
    read = await client.get_morphology(name, True)
    if _is_error(read) or not isinstance(read, dict):
        return f"morphology '{name}' could not be read back after creation: {read}"
    stored = int(read.get("pattern_count") or 0)
    if stored < expected:
        return (
            f"morphology '{name}' was sent {expected} {morphology['type']} row(s) but FEAGI "
            f"stored {stored}; check the row tokens (ints, '*', '?', '!', 'N..M', '?+N')"
        )
    return None


async def _verify(client: Any, plan: Plan, ids: dict[str, str], count_fn: Any) -> dict[str, Any]:
    live = await client.get_cortical_id_name_mapping()
    live_ids = set(live) if isinstance(live, dict) else set()
    own_ids = {a["name"]: ids[a["name"]] for a in plan.areas if a["name"] in ids}
    cmap = await client.get_cortical_map_detailed()
    pairs = [(ids[m["src"]], ids[m["dst"]]) for m in plan.mappings.values()]

    counts, note = await count_fn(pairs, client.fetch_synapse_edges)
    rows = []
    zero = []
    for m in plan.mappings.values():
        key = (ids[m["src"]], ids[m["dst"]])
        found = None
        if isinstance(cmap, dict) and isinstance(cmap.get(key[0]), dict):
            found = len(cmap[key[0]].get(key[1]) or [])
        n = counts.get(key)
        rows.append(
            {
                "src": m["src"],
                "dst": m["dst"],
                "rules_expected": len(m["rules"]),
                "rules_found": found,
                "synapses": n,
            }
        )
        if n == 0:
            zero.append(f"{m['src']} -> {m['dst']}")
    out: dict[str, Any] = {
        "areas": {
            "expected": len(own_ids),
            "found": sum(1 for cid in own_ids.values() if cid in live_ids),
        },
        "mappings": rows,
        "zero_synapse": zero,
    }
    if note:
        out["synapse_count_note"] = note
    return out
