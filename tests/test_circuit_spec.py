"""build_circuit_from_spec: template expansion, sizing, dry run and execution (mocked FEAGI)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from feagi_mcp.circuit_spec import (
    apply_property_schema,
    coding_areas_of,
    execute_plan,
    execute_region_set,
    expand_region_set,
    predicted_step_bursts,
)
from feagi_mcp.circuit_spec import expand_spec as _expand_spec
from feagi_mcp.feagi_client import FeagiClient
from tests.io_fixtures import servo_coding

REGION = {"title": "Test Circuit", "coordinates_2d": [0, 0], "coordinates_3d": [100, 100, 100]}
# registered unit coding of the template OPU "Opu" (91 bins), as the client resolves it
CODERS = {"Opu": servo_coding(91)}


def expand_spec(spec: Any) -> Any:
    """``expand_spec`` with the registered coding of the fixture OPU."""
    return _expand_spec(spec, CODERS)


def _all_templates_spec() -> dict[str, Any]:
    return {
        "region": REGION,
        "templates": [
            {
                "template": "port",
                "name": "Port",
                "bins": 9,
                "threshold": 2.5,
                "psp": 3,
                "leak": 0.04,
                "input": 1,
            },
            {"template": "onset_pulse", "name": "Start", "gate": "Gate"},
            {
                "template": "ring_cpg",
                "name": "Ring",
                "bins": 16,
                "threshold": 6,
                "psp": 1,
                "leak": 0.02,
                "drive": "Drive",
                "drive_d": 0.05,
                "lateral_psc": 0.5,
                "seed": {"area": "Start_Onset", "bin": 0},
                "readouts": [{"name": "Phase", "shift": 0}, {"name": "PhaseShifted", "shift": 8}],
            },
            {
                "template": "servo_channel_two_rest",
                "name": "Servo",
                "opu": "Opu",
                "depth": 91,
                "tonic": "Drive",
                "tonic_psc": 2,
                "channels": [
                    {"channel": 0, "reference": 0, "range": [-90, 90]},
                    {"channel": 1, "reference": 10, "range": [-90, 90]},
                ],
                "sources": [
                    {
                        "area": "CmdA",
                        "role": "reflex",
                        "channel": 0,
                        "src_bins": 9,
                        "src_fixed": [0, 0, 0],
                        "gain": 2,
                        "max_offset": 12,
                    },
                    {
                        "area": "CmdB",
                        "role": "pattern",
                        "channel": 1,
                        "src_bins": 9,
                        "src_fixed": [0, 0, 0],
                        "gain": -2,
                        "max_offset": 12,
                    },
                ],
            },
        ],
    }


def _rules(plan: Any, src: str, dst: str) -> list[dict[str, Any]]:
    return plan.mappings[(src, dst)]["rules"]


def _morph(plan: Any, name: str) -> dict[str, Any]:
    return next(m for m in plan.morphologies if m["name"] == name)


def test_dry_run_expands_every_template() -> None:
    report, plan = expand_spec(_all_templates_spec())
    assert report["valid"], report["errors"]
    names = {a["name"] for a in plan.areas}
    assert {
        "Port",
        "Start_Onset",
        "Start_Delay",
        "Ring",
        "Phase",
        "PhaseShifted",
        "Servo_RestReflex",
        "Servo_RestPattern",
    } <= names
    assert report["external"] == ["CmdA", "CmdB", "Drive", "Gate", "Opu"]
    kinds = [c["call"] for c in report["calls"]]
    assert kinds[0] == "create_brain_region"
    assert kinds.count("create_cortical_area") == 8
    assert kinds.index("create_cortical_area") < kinds.index("create_morphology")
    assert kinds.index("create_morphology") < kinds.index("update_cortical_mapping")
    assert [c["n"] for c in report["calls"]] == list(range(1, len(kinds) + 1))
    assert set(report["sizing"]) == {"Port", "Start", "Ring", "Servo"}
    json.dumps(report)  # the whole report is JSON-serializable
    # positions come from the region origin on a grid at least 32 apart
    pos = [a["position"] for a in plan.areas]
    assert pos[0] == [100, 100, 100] and pos[1] == [140, 100, 100]
    assert all(p is not None for p in pos)


def test_port_self_hold_is_sized_inside_the_interval() -> None:
    port = {"template": "port", "name": "P", "bins": 9, "threshold": 2.5, "psp": 3, "input": 1}
    report, plan = expand_spec({"region": REGION, "templates": [port]})
    sizing = report["sizing"]["P"]
    assert sizing["hold_interval"] == [1.5, 2.5]
    assert 1.5 <= sizing["self_hold_s"] < 2.5
    rule = _rules(plan, "P", "P")[0]
    assert rule["morphology_id"] == "block_to_block"
    assert round(3 * rule["postSynapticCurrent_multiplier"], 3) == round(sizing["self_hold_s"], 3)
    props = plan.areas[0]["properties"]
    assert props["neuron_fire_threshold"] == 2.5 and props["neuron_mp_charge_accumulation"] is True


def test_port_rejects_hold_outside_interval_and_requires_inputs() -> None:
    base = {"template": "port", "name": "P", "bins": 3, "threshold": 2.5, "psp": 3, "input": 1}
    bad = {"region": REGION, "templates": [{**base, "hold_psc": 1}]}
    assert "must satisfy" in expand_spec(bad)[0]["errors"][0]
    missing = {k: v for k, v in base.items() if k != "threshold"}
    assert (
        "'threshold' is required"
        in expand_spec({"region": REGION, "templates": [missing]})[0]["errors"][0]
    )
    no_hold = {k: v for k, v in base.items() if k != "input"} | {"self_hold": False}
    report, plan = expand_spec({"region": REGION, "templates": [no_hold]})
    assert report["valid"] and not plan.mappings


def test_onset_pulse_inhibition_cancels_the_second_burst() -> None:
    tpl = {
        "template": "onset_pulse",
        "name": "S",
        "gate": "G",
        "exc_psc": 2,
        "gate_psp": 1.5,
        "psp": 1,
    }
    report, plan = expand_spec({"region": REGION, "templates": [tpl]})
    assert report["valid"], report["errors"]
    assert report["sizing"]["S"]["net_second_burst"] == 0
    assert _rules(plan, "G", "S_Onset")[0]["postSynapticCurrent_multiplier"] == 2
    assert _rules(plan, "S_Delay", "S_Onset")[0]["postSynapticCurrent_multiplier"] == -3
    assert all(a["properties"]["neuron_mp_charge_accumulation"] is False for a in plan.areas)


def test_onset_pulse_rejects_weak_gate_and_weak_inhibition() -> None:
    base = {"template": "onset_pulse", "name": "S", "gate": "G"}
    weak = {"region": REGION, "templates": [{**base, "threshold": 5}]}
    assert "never fire" in expand_spec(weak)[0]["errors"][0]
    soft = {"region": REGION, "templates": [{**base, "exc_psc": 3, "inh_psc": 1}]}
    assert "keep firing" in expand_spec(soft)[0]["errors"][0]


def test_ring_cpg_rules_and_readout_shift() -> None:
    report, plan = expand_spec(_all_templates_spec())
    ring = {
        r["morphology_id"]: r["postSynapticCurrent_multiplier"]
        for r in _rules(plan, "Ring", "Ring")
    }
    assert set(ring) == {
        "block_to_block",
        "lateral_+z",
        "last_to_first",
        "lateral_-z",
        "first_to_last",
    }
    assert ring["lateral_+z"] == ring["last_to_first"] == 0.5
    assert ring["lateral_-z"] == ring["first_to_last"] == -0.5
    assert 5.95 <= ring["block_to_block"] < 6  # T - d <= s < T with psp 1
    area = next(a for a in plan.areas if a["name"] == "Ring")
    assert area["properties"]["neuron_psp_uniform_distribution"] is True
    assert area["neurons_per_voxel"] == 1 and area["dimensions"] == [1, 1, 16]
    assert _rules(plan, "Drive", "Ring")[0]["morphology_id"] == "0-0-0_to_all"
    assert _rules(plan, "Ring", "Phase")[0]["morphology_id"] == "block_to_block"
    shifted = _rules(plan, "Ring", "PhaseShifted")[0]["morphology_id"]
    assert _morph(plan, shifted)["parameters"]["patterns"] == [
        [["*", "*", "0..7"], ["?", "?", "?+8"]],
        [["*", "*", "8..15"], ["?", "?", "?-8"]],
    ]
    assert _rules(plan, "Start_Onset", "Ring")[0]["morphology_id"] == "Ring_seed_bin0"
    assert report["sizing"]["Ring"]["predicted_step_status"].startswith("uncalibrated")


def test_ring_cpg_requires_lateral_psc_and_valid_hold() -> None:
    base = {
        "template": "ring_cpg",
        "name": "R",
        "bins": 4,
        "threshold": 6,
        "psp": 1,
        "drive": "D",
        "drive_d": 0.05,
    }
    first = expand_spec({"region": REGION, "templates": [base]})[0]["errors"][0]
    assert "'lateral_psc' is required" in first
    far = {**base, "lateral_psc": 1, "hold_psc": 3}
    assert "self-hold" in expand_spec({"region": REGION, "templates": [far]})[0]["errors"][0]


def test_ring_step_warning_when_model_disagrees() -> None:
    spec = _all_templates_spec()
    spec["templates"][2]["step_bursts"] = 6
    report, _ = expand_spec(spec)
    assert any("step_bursts 6 requested" in w for w in report["warnings"])


def test_predicted_step_leak_aware_model() -> None:
    assert predicted_step_bursts(1.0, 0.0, 6.0) == 6
    assert predicted_step_bursts(1.0, 0.5, 6.0) is None  # ceiling 2.0 < threshold
    n = predicted_step_bursts(0.615, 0.02, 6.0)
    assert n is not None
    assert sum(0.615 * 0.98**i for i in range(n)) >= 6
    assert sum(0.615 * 0.98**i for i in range(n - 1)) < 6


def test_servo_rest_voxels_offsets_and_inhibition() -> None:
    report, plan = expand_spec(_all_templates_spec())
    sizing = report["sizing"]["Servo"]
    assert sizing["stance_z"] == {"0": 45, "1": 40}
    assert sizing["rest_z_reflex"] == {"0": 46, "1": 41}
    assert sizing["rest_z_pattern"] == {"0": 44, "1": 39}
    reflex, pattern = sizing["sources"]
    assert reflex["coactive_z"] == 44 and pattern["coactive_z"] == 41
    assert reflex["inhibit_psc"] == -2  # ceil(tonic psp 1 x psc 2 / source psp 1)
    tonic = _morph(plan, "Servo_tonic_to_rest_reflex")
    assert tonic["parameters"]["patterns"] == [
        [["*", "*", "*"], [0, 0, 46]],
        [["*", "*", "*"], [1, 0, 41]],
    ]
    # reflex rows compensate against the pattern rest voxel z-1 = 44: z_w = 2 * z_target - 44
    offsets = _morph(plan, "Servo_CmdA_offset")["parameters"]["patterns"]
    dst_z = {tuple(r[0]): r[1][2] for r in offsets}
    assert dst_z[(0, 0, 8)] == 2 * 41 - 44  # gain 2 x 4 bins = +8 deg = 4 bins below stance 45
    inhibit = _morph(plan, "Servo_CmdA_inhibit_rest")["parameters"]["patterns"]
    assert inhibit == [[[0, 0, "0..3"], [0, 0, 46]], [[0, 0, "5..8"], [0, 0, 46]]]
    assert _rules(plan, "CmdA", "Servo_RestReflex")[0]["postSynapticCurrent_multiplier"] == -2
    assert _rules(plan, "Servo_RestPattern", "Opu")[0]["morphology_id"] == "Servo_rest_to_opu"


def test_servo_inhibition_scales_with_source_psp_and_clamp_is_an_error() -> None:
    spec = _all_templates_spec()
    spec["templates"][3]["sources"][0]["psp"] = 0.5
    report, _ = expand_spec(spec)
    assert report["sizing"]["Servo"]["sources"][0]["inhibit_psc"] == -4
    clamp = _all_templates_spec()
    clamp["templates"][3]["channels"][0]["reference"] = 80
    clamp["templates"][3]["sources"][0]["max_offset"] = 40
    err = expand_spec(clamp)[0]["errors"]
    assert err and "clamped" in err[0]
    clamp["templates"][3]["allow_clamp"] = True
    assert expand_spec(clamp)[0]["valid"]


def test_spec_errors_are_collected_not_raised() -> None:
    report, _ = expand_spec({"templates": [{"template": "nope"}, {"template": "port"}], "bogus": 1})
    assert not report["valid"] and len(report["errors"]) >= 3
    assert report["calls"] == []
    assert expand_spec([])[0]["errors"] == ["spec must be a JSON object"]
    no_origin = {"areas": [{"name": "A", "dimensions": [1, 1, 1]}], "region": {"region_id": "r"}}
    assert "no origin" in expand_spec(no_origin)[0]["errors"][0]


def test_explicit_areas_morphologies_and_mappings_merge_with_templates() -> None:
    spec = {
        "region": REGION,
        "areas": [
            {
                "name": "In",
                "dimensions": [1, 1, 1],
                "position": [60, 60, 60],
                "properties": {"neuron_fire_threshold": 1},
            }
        ],
        "morphologies": [
            {
                "name": "m1",
                "type": "patterns",
                "parameters": {"patterns": [[["*", "*", "*"], [0, 0, 0]]]},
            }
        ],
        "mappings": [
            {"src": "In", "dst": "Out", "rules": [{"morphology": "m1", "psc": 2}]},
            {
                "src": "In",
                "dst": "Out",
                "rules": [{"morphology_id": "block_to_block", "postSynapticCurrent_multiplier": 1}],
            },
        ],
    }
    report, plan = expand_spec(spec)
    assert report["valid"], report["errors"]
    assert len(_rules(plan, "In", "Out")) == 2
    assert plan.areas[0]["position"] == [60, 60, 60]
    assert report["external"] == ["Out"]


class FakeBrain:
    """Records the calls of a real run; areas get ids ``id_<name>``."""

    def __init__(self, existing: dict[str, str] | None = None, fail_on: str | None = None) -> None:
        self.live = dict(existing or {})
        self.fail_on = fail_on
        self.region_moves_to: list[int] | None = None
        self.region_args: dict[str, Any] = {}
        self.log: list[tuple[str, Any]] = []
        self.sent: dict[str, Any] = {}
        self.store_empty = False
        self.designated: dict[str, Any] = {}
        self.encoding: dict[str, Any] = {}
        self.drop_encoding = False

    async def get_cortical_id_name_mapping(self) -> dict[str, str]:
        return dict(self.live)

    async def create_brain_region(self, **kw: Any) -> dict[str, Any]:
        self.log.append(("region", kw["title"]))
        self.region_args = kw
        shown = self.region_moves_to or kw["coordinates_2d"]
        return {"region_id": "region-1", "coordinate_2d": shown}

    async def update_brain_region(self, region_id: str, props: dict[str, Any]) -> dict[str, Any]:
        self.log.append(("region_update", props))
        self.region_moves_to = None
        self.designated.update({k: v for k, v in props.items() if k.startswith("designated_")})
        if not self.drop_encoding:
            for cid, entry in (props.get("port_encoding") or {}).items():
                self.encoding[cid] = {**entry, "source": "author"}
        return {"message": "Brain region updated", "region_id": region_id}

    async def delete_cortical_area(self, cid: str) -> dict[str, Any]:
        self.log.append(("delete_area", cid))
        self.live.pop(cid, None)
        return {"message": "deleted"}

    async def delete_brain_region(self, region_id: str) -> dict[str, Any]:
        self.log.append(("delete_region", region_id))
        return {"message": "deleted"}

    async def get_regions_members(self) -> dict[str, Any]:
        return {
            "region-1": {
                "coordinate_2d": self.region_args.get("coordinates_2d"),
                **self.designated,
                "port_encoding": self.encoding,
            }
        }

    async def create_cortical_area(self, **kw: Any) -> dict[str, Any]:
        self.log.append(("area", kw["name"]))
        if self.fail_on == kw["name"]:
            return {"error": "HTTP 500", "message": "boom"}
        cid = f"id_{kw['name']}"
        self.live[cid] = kw["name"]
        assert kw["brain_region_id"] == "region-1" and kw["cortical_type"] == "CUSTOM"
        return {
            "cortical_id": cid,
            "applied_properties": kw["properties"] or {},
            "rejected_properties": {},
        }

    async def create_morphology(
        self, name: str, _mtype: str, _params: dict[str, Any]
    ) -> dict[str, Any]:
        self.log.append(("morphology", name))
        if name.endswith("rest_to_opu"):
            return {"error": "HTTP 409", "message": "morphology already exists"}
        self.sent[name] = _params
        return {"success": True}

    async def get_morphology(self, name: str, _include_parameters: bool = False) -> dict[str, Any]:
        params = self.sent.get(name, {})
        rows = params.get("patterns") or params.get("vectors") or []
        count = 0 if self.store_empty else len(rows)
        return {"name": name, "pattern_count": count, "success": True}

    async def get_cortical_mapping(self, _src: str, _dst: str) -> dict[str, Any]:
        return {"rules": [{"morphology_id": "old"}]}

    async def update_cortical_mapping(self, src: str, dst: str, rules: list[Any]) -> dict[str, Any]:
        self.log.append(("mapping", (src, dst, len(rules))))
        return {"success": True}

    async def get_cortical_map_detailed(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for kind, v in self.log:
            if kind == "mapping":
                out.setdefault(v[0], {})[v[1]] = [{}] * v[2]
        return out

    async def fetch_synapse_edges(self, area_id: str, direction: str) -> list[Any]:
        # every source has one synapse onto neuron 7; the Delay area receives none
        if direction == "outgoing":
            return [{"source_neuron_id": 1, "target_neuron_id": 7}]
        return [] if area_id.endswith("Delay") else [{"source_neuron_id": 1, "target_neuron_id": 7}]


ONSET = {"region": REGION, "templates": [{"template": "onset_pulse", "name": "S", "gate": "Gate"}]}


async def test_execute_plan_creates_in_order_and_verifies() -> None:
    brain = FakeBrain(existing={"id_Gate": "Gate"})
    _, plan = expand_spec(ONSET)
    out = await execute_plan(brain, plan)
    assert out["failed"] is None
    assert out["created"]["region_id"] == "region-1"
    assert out["created"]["areas"] == {"S_Onset": "id_S_Onset", "S_Delay": "id_S_Delay"}
    order = [k for k, _ in brain.log]
    assert order == ["region", "area", "area", "region_update", "mapping", "mapping", "mapping"]
    assert brain.designated == {"designated_outputs": ["id_S_Onset"]}
    assert out["created"]["ports"] == {"inputs": [], "outputs": ["S_Onset"]}
    ver = out["verification"]
    assert ver["areas"] == {"expected": 2, "found": 2}
    rows = {(r["src"], r["dst"]): r for r in ver["mappings"]}
    assert rows[("S_Delay", "S_Onset")]["synapses"] == 1
    assert rows[("Gate", "S_Delay")]["synapses"] == 0
    assert ver["zero_synapse"] == ["Gate -> S_Delay"]
    # the external edge keeps its existing rule and appends the new one
    assert ("mapping", ("id_Gate", "id_S_Onset", 2)) in brain.log


async def test_execute_plan_aborts_before_creating_on_name_conflict() -> None:
    _, plan = expand_spec(ONSET)
    brain = FakeBrain(existing={"id_Gate": "Gate", "x": "S_Onset"})
    out = await execute_plan(brain, plan)
    assert out["failed"]["names"] == ["S_Onset"] and brain.log == []


async def test_execute_plan_missing_external_area_makes_no_change() -> None:
    _, plan = expand_spec(ONSET)
    brain = FakeBrain()
    out = await execute_plan(brain, plan)
    assert out["failed"]["name"] == "Gate" and brain.log == []


async def test_execute_plan_stops_at_first_failure_and_rolls_back() -> None:
    _, plan = expand_spec(ONSET)
    brain = FakeBrain(existing={"id_Gate": "Gate"}, fail_on="S_Delay")
    out = await execute_plan(brain, plan)
    assert out["failed"]["step"] == "create_cortical_area S_Delay"
    assert out["created"]["areas"] == {"S_Onset": "id_S_Onset"}
    assert [k for k, _ in brain.log] == [
        "region",
        "area",
        "area",
        "delete_area",
        "delete_region",
    ]
    assert out["rolled_back"] == {
        "areas_removed": ["S_Onset"],
        "region_removed": True,
        "leftover_morphologies": [],
        "errors": [],
    }
    assert "id_S_Onset" not in brain.live and "id_Gate" in brain.live


async def test_rollback_removes_an_area_created_with_rejected_properties() -> None:
    _, plan = expand_spec(ONSET)
    brain = FakeBrain(existing={"id_Gate": "Gate"})
    real_create = brain.create_cortical_area

    async def rejecting(**kw: Any) -> dict[str, Any]:
        res = await real_create(**kw)
        if kw["name"] == "S_Delay":
            res["rejected_properties"] = {"neuron_excitability": "out of range"}
        return res

    brain.create_cortical_area = rejecting  # type: ignore[method-assign]
    out = await execute_plan(brain, plan)
    assert out["failed"]["step"] == "neuron properties of S_Delay"
    assert sorted(out["rolled_back"]["areas_removed"]) == ["S_Delay", "S_Onset"]
    assert not [n for n in brain.live.values() if n.startswith("S_")]


async def test_rollback_reports_what_it_could_not_remove() -> None:
    _, plan = expand_spec(ONSET)
    brain = FakeBrain(existing={"id_Gate": "Gate"}, fail_on="S_Delay")

    async def refuse(_cid: str) -> dict[str, Any]:
        return {"error": "HTTP 500", "message": "busy"}

    brain.delete_cortical_area = refuse  # type: ignore[method-assign]
    out = await execute_plan(brain, plan)
    assert out["rolled_back"]["errors"] == ["area S_Onset: busy"]
    assert out["rolled_back"]["region_removed"] is False


async def test_preflight_failures_have_nothing_to_roll_back() -> None:
    _, plan = expand_spec(ONSET)
    out = await execute_plan(FakeBrain(), plan)
    assert "rolled_back" not in out


async def test_execute_plan_reports_reused_morphology() -> None:
    spec = _all_templates_spec()
    spec["templates"] = [spec["templates"][3]]
    live = {"id_Drive": "Drive", "id_Opu": "Opu", "id_CmdA": "CmdA", "id_CmdB": "CmdB"}
    _, plan = expand_spec(spec)
    out = await execute_plan(FakeBrain(existing=live), plan)
    assert out["failed"] is None
    assert out["created"]["morphologies_reused"] == ["Servo_rest_to_opu"]


async def test_client_tool_defaults_to_dry_run_and_rejects_bad_json() -> None:
    client = FeagiClient()
    report = await client.build_circuit_from_spec(json.dumps(ONSET))
    assert report["dry_run"] is True and report["valid"] and "calls" not in report
    assert report["counts"]["calls_by_kind"]
    detailed = await client.build_circuit_from_spec(json.dumps(ONSET), include_calls=True)
    assert detailed["calls"]
    bad = await client.build_circuit_from_spec("{nope")
    assert bad["valid"] is False and "Invalid JSON" in bad["errors"][0]
    invalid = await client.build_circuit_from_spec('{"templates": [{"template": "x"}]}', False)
    assert invalid["valid"] is False and "created" not in invalid


@pytest.mark.parametrize("bins", [1, 0])
def test_ring_needs_two_bins(bins: int) -> None:
    tpl = {
        "template": "ring_cpg",
        "name": "R",
        "bins": bins,
        "threshold": 6,
        "psp": 1,
        "drive": "D",
        "drive_d": 0.05,
        "lateral_psc": 1,
    }
    assert not expand_spec({"region": REGION, "templates": [tpl]})[0]["valid"]


def test_rule_shorthand_is_translated_and_validated_in_the_dry_run() -> None:
    spec = {
        "region": REGION,
        "areas": [{"name": "A", "dimensions": [1, 1, 1], "position": [60, 60, 60]}],
        "mappings": [
            {
                "src": "A",
                "dst": "B",
                "rules": [{"morphology": "block_to_block", "psc": 2, "delay": 3}],
            }
        ],
    }
    report, plan = expand_spec(spec)
    assert report["valid"], report["errors"]
    sent = report["calls"][-1]["args"]["mapping_rules"][0]
    assert sent == {
        "morphology_id": "block_to_block",
        "postSynapticCurrent_multiplier": 2,
        "synaptic_delay_bursts": 3,
        "morphology_scalar": [1, 1, 1],
        "plasticity_flag": False,
    }
    assert plan.mappings[("A", "B")]["rules"] == [sent]


@pytest.mark.parametrize(
    "bad,text",
    [
        ({"psc": 1}, "morphology_id"),
        ({"morphology": "", "psc": 1}, "morphology_id"),
        ({"morphology": "m"}, "postSynapticCurrent_multiplier"),
        ({"morphology": "m", "psc": 1, "delay": 0}, "synaptic_delay_bursts"),
        ({"morphology": "m", "psc": 1, "colour": "red"}, "unknown key"),
        ({"morphology": "m", "morphology_id": "n", "psc": 1}, "twice"),
    ],
)
def test_invalid_rules_fail_the_dry_run_not_the_real_run(bad: dict[str, Any], text: str) -> None:
    spec = {"region": REGION, "mappings": [{"src": "A", "dst": "B", "rules": [bad]}]}
    report, _ = expand_spec(spec)
    assert not report["valid"] and text in report["errors"][0]


async def test_region_without_coordinates_2d_is_placed_after_the_siblings() -> None:
    client = FeagiClient()
    regions = {
        "root": {"parent_region_id": None, "coordinate_2d": [0, 0]},
        "a": {"parent_region_id": "root", "coordinate_2d": [1610, 0]},
        "b": {"parent_region_id": "root", "coordinate_2d": [1610, 378]},
        "c": {"parent_region_id": "root", "coordinate_2d": [2446, 126]},
        "nested": {"parent_region_id": "a", "coordinate_2d": [9999, 9]},
    }

    async def members() -> dict[str, Any]:
        return regions

    client.get_regions_members = members  # type: ignore[method-assign]
    spec = {"region": {"title": "New Circuit", "coordinates_3d": [100, 100, 100]}}
    report = await client.build_circuit_from_spec(json.dumps(spec), include_calls=True)
    assert report["valid"], report["errors"]
    assert report["region_coordinates_2d"]["placed"] == [3282, 126]
    assert report["calls"][0]["args"]["coordinates_2d"] == [3282, 126]


async def test_given_coordinates_2d_are_sent_unchanged() -> None:
    report = await FeagiClient().build_circuit_from_spec(json.dumps(ONSET), include_calls=True)
    assert report["calls"][0]["args"]["coordinates_2d"] == [0, 0]
    assert "region_coordinates_2d" not in report


async def test_execute_plan_corrects_a_region_that_landed_elsewhere() -> None:
    _, plan = expand_spec(ONSET)
    brain = FakeBrain(existing={"id_Gate": "Gate"})
    brain.region_moves_to = [1610, 378]
    out = await execute_plan(brain, plan)
    pos = out["created"]["region_coordinates_2d"]
    assert pos["requested"] == [0, 0] and pos["actual"] == [1610, 378]
    assert pos["mismatch"] is True and pos["update"] == "ok" and pos["after_update"] == [0, 0]
    assert ("region_update", {"coordinate_2d": [0, 0]}) in brain.log


async def test_execute_plan_does_not_touch_a_region_placed_as_asked() -> None:
    _, plan = expand_spec(ONSET)
    brain = FakeBrain(existing={"id_Gate": "Gate"})
    out = await execute_plan(brain, plan)
    assert out["created"]["region_coordinates_2d"] == {"requested": [0, 0], "actual": [0, 0]}
    assert not any(k == "region_update" and "coordinate_2d" in v for k, v in brain.log)


SCHEMA = [
    {
        "key": "neuron_excitability",
        "aliases": ["excitability"],
        "type": "number",
        "unit": "fraction",
        "min": 0.0,
        "max": 1.0,
    },
    {"key": "neuron_fire_threshold", "type": "number", "unit": "mp", "suggested_max": 20.0},
    {"key": "neuron_refractory_period", "type": "number", "min": 0.0},
    {"key": "neuron_mp_charge_accumulation", "type": "boolean"},
]


def _with_props(props: dict[str, Any]) -> dict[str, Any]:
    return {
        "region": REGION,
        "areas": [
            {"name": "A", "dimensions": [1, 1, 1], "position": [60, 60, 60], "properties": props}
        ],
    }


def test_percent_excitability_is_normalized_to_a_fraction() -> None:
    from feagi_mcp.circuit_spec import apply_property_schema

    _, plan = expand_spec(_with_props({"neuron_excitability": 100, "neuron_fire_threshold": 2}))
    errors, warnings = apply_property_schema(plan, SCHEMA)
    assert errors == [] and "read as a percent" in warnings[0]
    assert plan.areas[0]["properties"] == {"neuron_excitability": 1.0, "neuron_fire_threshold": 2}
    _, ok = expand_spec(_with_props({"excitability": 0.5}))
    assert apply_property_schema(ok, SCHEMA) == ([], [])


@pytest.mark.parametrize(
    "props,text",
    [
        ({"neuron_excitability": 250}, "outside the API range"),
        ({"neuron_refractory_period": -1}, "outside the API range"),
        ({"no_such_property": 1}, "unknown property"),
        ({"neuron_fire_threshold": "2"}, "must be a number"),
    ],
)
def test_out_of_range_or_unknown_properties_are_errors(props: dict[str, Any], text: str) -> None:
    from feagi_mcp.circuit_spec import apply_property_schema

    _, plan = expand_spec(_with_props(props))
    errors, _ = apply_property_schema(plan, SCHEMA)
    assert errors and text in errors[0]


async def test_dry_run_checks_properties_against_the_live_schema() -> None:
    client = FeagiClient()

    async def schema() -> list[dict[str, Any]]:
        return SCHEMA

    client.get_area_parameter_schema = schema  # type: ignore[method-assign]
    good = await client.build_circuit_from_spec(
        json.dumps(_with_props({"neuron_excitability": 100})),
        include_calls=True,
    )
    assert good["valid"] and any("percent" in w for w in good["warnings"])
    sent = good["calls"][1]["args"]["properties"]
    assert sent == {"neuron_excitability": 1.0}
    bad = await client.build_circuit_from_spec(
        json.dumps(_with_props({"neuron_excitability": 500}))
    )
    assert not bad["valid"] and bad["calls"] == []

    async def no_schema() -> None:
        return None

    client.get_area_parameter_schema = no_schema  # type: ignore[method-assign]
    unchecked = await client.build_circuit_from_spec(json.dumps(_with_props({"x": 1})))
    assert unchecked["valid"] and any("not checked" in w for w in unchecked["warnings"])


# ------------------------------------------------- delete, edit_areas, phase_window_gate

GATE = {
    "template": "phase_window_gate",
    "name": "Gate",
    "pulse": "Pulse",
    "phase": "Phase",
    "target": "Target",
    "enable": "Enable",
    "phase_bins": 8,
    "window": "2..4",
    "threshold": 2,
    "enable_psc": 1,
    "pulse_psc": 1,
}


def _gate(**changes: Any) -> dict[str, Any]:
    t = {**GATE, **changes}
    return {"region": REGION, "templates": [t]}


def test_phase_window_gate_builds_inhibition_outside_the_window() -> None:
    report, plan = expand_spec(_gate())
    assert report["valid"], report["errors"]
    gate = next(a for a in plan.areas if a["name"] == "Gate")
    assert gate["dimensions"] == [1, 1, 1]
    assert gate["properties"]["neuron_fire_threshold"] == 2
    morph = _morph(plan, "Gate_out_of_window_inhibit")
    rows = morph["parameters"]["patterns"]
    assert rows == [[["*", "*", "0..1"], [0, 0, 0]], [["*", "*", "5..7"], [0, 0, 0]]]
    assert _rules(plan, "Phase", "Gate")[0]["postSynapticCurrent_multiplier"] == -1
    assert _rules(plan, "Pulse", "Gate")[0]["morphology_id"] == "all_to_0-0-0"
    assert _rules(plan, "Gate", "Target")[0]["morphology_id"] == "0-0-0_to_all"
    levels = report["sizing"]["Gate"]["levels"]
    assert levels["enable_alone"] == 1 < 2 and levels["enable_plus_pulse"] == 2
    assert levels["enable_plus_pulse_minus_inhibition"] == 1


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({"enable_psc": 2}, "enable alone"),
        ({"pulse_psc": 2}, "pulse alone"),
        ({"pulse_psc": 0.5}, "enable + pulse gives"),
        ({"pulse_psc": 1.5, "inhibit_psc": 0.25}, "enable + pulse - inhibition"),
        ({"accumulate": True}, "needs leak > 0"),
        ({"window": "0..7"}, "covers every phase bin"),
        ({"window": [9]}, "inside 0..7"),
    ],
)
def test_phase_window_gate_fails_the_dry_run_on_bad_arithmetic(
    changes: dict[str, Any], text: str
) -> None:
    report, _ = expand_spec(_gate(**changes))
    assert not report["valid"] and text in report["errors"][0]
    assert report["calls"] == []


def test_phase_window_gate_uses_the_leak_model_when_accumulating() -> None:
    # steady state of V <- V (1 - leak) + I: enable alone 0.3 / 0.2 = 1.5 < 2; +pulse = 2.5 >= 2
    report, _ = expand_spec(
        _gate(accumulate=True, leak=0.2, enable_psc=0.3, pulse_psc=1, inhibit_psc=1)
    )
    assert report["valid"], report["errors"]
    levels = report["sizing"]["Gate"]["levels"]
    assert levels["enable_alone"] == 1.5 and levels["enable_plus_pulse"] == 2.5
    assert levels["enable_plus_pulse_minus_inhibition"] == pytest.approx(-2.5)


def test_phase_window_gate_without_enable_needs_a_sufficient_pulse() -> None:
    ok, _ = expand_spec(_gate(enable=None, pulse_psc=2, inhibit_psc=1))
    assert ok["valid"], ok["errors"]
    weak, _ = expand_spec(_gate(enable=None, pulse_psc=1))
    assert not weak["valid"] and "below threshold" in weak["errors"][0]


def test_delete_lists_calls_and_externals_and_rejects_bad_entries() -> None:
    spec = {"delete": [{"src": "A", "dst": "B"}]}
    report, plan = expand_spec(spec)
    assert report["valid"] and plan.deletions == [("A", "B")]
    assert report["calls"] == [
        {"call": "delete_cortical_mapping", "args": {"src_area": "A", "dst_area": "B"}, "n": 1}
    ]
    assert report["external"] == ["A", "B"] and report["summary"]["deletions"] == 1
    bad, _ = expand_spec({"delete": [{"src": "A"}]})
    assert not bad["valid"] and "'src' and 'dst'" in bad["errors"][0]


class EditBrain(FakeBrain):
    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.members = ["id_Old"]

    async def get_regions_members(self) -> dict[str, Any]:
        return {"R1": {"areas": self.members, "regions": []}}

    async def update_cortical_area(self, cid: str, updates: dict[str, Any]) -> dict[str, Any]:
        self.log.append(("update_area", (cid, updates)))
        return {"message": "updated"}

    async def delete_cortical_mapping(self, src: str, dst: str) -> dict[str, Any]:
        self.log.append(("delete_mapping", (src, dst)))
        return {"message": "deleted"}


async def test_delete_runs_before_the_mapping_that_replaces_it() -> None:
    spec = {
        "region": {"region_id": "R1"},
        "delete": [{"src": "Old", "dst": "Other"}],
        "mappings": [
            {"src": "Old", "dst": "Other", "rules": [{"morphology": "block_to_block", "psc": 1}]}
        ],
    }
    report, plan = expand_spec(spec)
    assert report["valid"], report["errors"]
    brain = EditBrain(existing={"id_Old": "Old", "id_Other": "Other"})
    out = await execute_plan(brain, plan)
    assert out["failed"] is None
    assert out["created"]["deleted_mappings"] == [{"src": "Old", "dst": "Other"}]
    kinds = [k for k, _ in brain.log]
    assert kinds.index("delete_mapping") < kinds.index("mapping")


async def test_failure_restores_mappings_written_between_existing_areas() -> None:
    rule = [{"morphology": "block_to_block", "psc": 1}]
    spec = {
        "region": {"region_id": "R1"},
        "mappings": [
            {"src": "Old", "dst": "Other", "rules": rule, "replace": True},
            {"src": "Other", "dst": "Old", "rules": rule},
            {"src": "Old", "dst": "Old", "rules": rule},
        ],
    }
    report, plan = expand_spec(spec)
    assert report["valid"], report["errors"]
    brain = EditBrain(existing={"id_Old": "Old", "id_Other": "Other"})

    async def prior(src: str, _dst: str) -> dict[str, Any]:
        return {"rules": [{"morphology_id": "old"}] if src == "id_Old" else []}

    async def write(src: str, dst: str, rules: list[Any]) -> dict[str, Any]:
        brain.log.append(("mapping", (src, dst, len(rules))))
        if (src, dst) == ("id_Old", "id_Old") and len(rules) > 1:
            return {"error": "HTTP 500", "message": "boom"}
        return {"success": True}

    brain.get_cortical_mapping = prior  # type: ignore[method-assign]
    brain.update_cortical_mapping = write  # type: ignore[method-assign]
    out = await execute_plan(brain, plan)
    assert out["failed"]["step"] == "update_cortical_mapping Old -> Old"
    assert out["restored_mappings"] == {
        "restored": ["Other -> Old", "Old -> Other"],
        "errors": [],
    }
    tail = brain.log[-2:]
    assert tail == [
        ("delete_mapping", ("id_Other", "id_Old")),
        ("mapping", ("id_Old", "id_Other", 1)),
    ]
    assert out["rolled_back"]["region_removed"] is False


async def test_edit_areas_updates_members_of_the_existing_region() -> None:
    spec = {
        "region": {"region_id": "R1"},
        "edit_areas": [{"name": "Old", "properties": {"neuron_fire_threshold": 3}}],
        "areas": [{"name": "New", "dimensions": [1, 1, 2], "position": [10, 10, 10]}],
    }
    report, plan = expand_spec(spec)
    assert report["valid"], report["errors"]
    assert [c["call"] for c in report["calls"]] == ["create_cortical_area", "update_cortical_area"]
    brain = EditBrain(existing={"id_Old": "Old"})

    async def regions() -> dict[str, Any]:
        return {"R1": {"areas": brain.members, "regions": []}}

    brain.get_regions_members = regions  # type: ignore[method-assign]
    # the fake asserts new areas land in region-1; here the existing region is R1
    brain.create_cortical_area = _create_in_r1(brain)  # type: ignore[method-assign]
    out = await execute_plan(brain, plan)
    assert out["failed"] is None
    assert out["created"]["edits"] == ["Old"]
    assert ("update_area", ("id_Old", {"neuron_fire_threshold": 3})) in brain.log


def _create_in_r1(brain: EditBrain) -> Any:
    async def create(**kw: Any) -> dict[str, Any]:
        assert kw["brain_region_id"] == "R1"
        brain.log.append(("area", kw["name"]))
        brain.live[f"id_{kw['name']}"] = kw["name"]
        brain.members.append(f"id_{kw['name']}")
        return {"cortical_id": f"id_{kw['name']}", "rejected_properties": {}}

    return create


async def test_edit_areas_outside_the_region_changes_nothing() -> None:
    spec = {
        "region": {"region_id": "R1"},
        "edit_areas": [{"name": "Stranger", "properties": {"neuron_fire_threshold": 3}}],
    }
    _, plan = expand_spec(spec)
    brain = EditBrain(existing={"id_Stranger": "Stranger"})
    out = await execute_plan(brain, plan)
    assert out["failed"]["names"] == ["Stranger"] and brain.log == []


def test_edit_areas_needs_an_existing_region_and_properties() -> None:
    no_region, _ = expand_spec({"edit_areas": [{"name": "A", "properties": {"x": 1}}]})
    assert not no_region["valid"] and "region_id" in no_region["errors"][0]
    no_props, _ = expand_spec({"region": {"region_id": "R1"}, "edit_areas": [{"name": "A"}]})
    assert not no_props["valid"] and "properties" in no_props["errors"][0]


async def test_edit_properties_are_checked_against_the_live_schema() -> None:
    client = FeagiClient()

    async def schema() -> list[dict[str, Any]]:
        return SCHEMA

    client.get_area_parameter_schema = schema  # type: ignore[method-assign]
    spec = {
        "region": {"region_id": "R1"},
        "edit_areas": [{"name": "Old", "properties": {"neuron_excitability": 500}}],
    }
    bad = await client.build_circuit_from_spec(json.dumps(spec))
    assert not bad["valid"] and "outside the API range" in bad["errors"][0]


# ------------------------------------------------------------ memory and plasticity


def _mem_spec(**over: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "region": REGION,
        "areas": [
            {"name": "In", "dimensions": [1, 1, 4]},
            {"name": "Out", "dimensions": [1, 1, 4]},
            {
                "name": "Mem",
                "dimensions": [1, 1, 1],
                "cortical_type": "MEMORY",
                "properties": {
                    "temporal_depth": 4,
                    "neuron_init_lifespan": 9,
                    "ltm_eviction": "LRU",
                },
                "mp_encoding": {"mode": "mp_differential", "delta_quantization": 0.5},
            },
        ],
        "mappings": [
            {"src": "In", "dst": "Mem", "rules": [{"morphology": "episodic_memory", "psc": 1}]},
            {
                "src": "Mem",
                "dst": "Out",
                "rules": [
                    {
                        "morphology": "associative_memory",
                        "psc": 1,
                        "plasticity_mode": "stdp",
                        "plasticity_window": 3,
                        "plasticity_eta": 0.5,
                        "max_weight": 5,
                        "ltp_multiplier": 2,
                        "ltd_multiplier": 0,
                    }
                ],
            },
        ],
    }
    spec.update(over)
    return spec


def test_memory_area_and_plastic_mapping_dry_run() -> None:
    report, plan = expand_spec(_mem_spec())
    assert report["valid"], report["errors"]
    area = next(
        c
        for c in report["calls"]
        if c["call"] == "create_cortical_area" and c["args"]["name"] == "Mem"
    )
    assert area["args"]["cortical_type"] == "MEMORY"
    props = area["args"]["properties"]
    assert props["ltm_eviction"] == "lru" and props["mp_change_mode"] == "mp_differential"
    assert props["mp_delta_quantization"] == 0.5 and props["mp_learning_enabled"] is False
    assert _rules(plan, "Mem", "Out")[0]["plasticity_flag"] is True


def _assoc(**extra: Any) -> dict[str, Any]:
    rule = {"morphology": "associative_memory", "psc": 1, **extra}
    return {"mappings": [{"src": "Mem", "dst": "Out", "rules": [rule]}]}


def _epi(src: str, dst: str, **extra: Any) -> dict[str, Any]:
    rule = {"morphology": "episodic_memory", "psc": 1, **extra}
    return {"mappings": [{"src": src, "dst": dst, "rules": [rule]}]}


@pytest.mark.parametrize(
    "patch",
    [
        {"mappings": [{**_assoc()["mappings"][0], "src": "Out"}]},
        _epi("In", "Out"),
        _epi("In", "Mem", delay=0),
        _assoc(plasticity_mode="rstdp"),
        _assoc(plasticity_mode="stdp", eligibility_decay_bursts=10),
        _assoc(plasticity_eta=0.5),
    ],
)
def test_illegal_memory_and_plasticity_combinations_fail_dry_run(patch: dict[str, Any]) -> None:
    report, _ = expand_spec(_mem_spec(**patch))
    assert not report["valid"] and report["errors"]


def test_memory_params_on_custom_area_and_change_mode_depth_are_errors() -> None:
    area = {"name": "A", "dimensions": [1, 1, 1], "properties": {"temporal_depth": 4}}
    bad = _mem_spec(areas=[area])
    assert not expand_spec(bad)[0]["valid"]
    spec = _mem_spec()
    spec["areas"][2]["properties"]["temporal_depth"] = 1
    assert not expand_spec(spec)[0]["valid"]


def test_modulators_and_frozen_mapping() -> None:
    spec = _mem_spec()
    spec["areas"][2]["modulators"] = ["no_new_memory"]
    spec["mappings"][1].update({"modulators": ["reward"], "frozen": True})
    spec["mappings"][1]["rules"][0].update(
        {"plasticity_mode": "rstdp", "eligibility_decay_bursts": 10}
    )
    report, plan = expand_spec(spec)
    assert report["valid"], report["errors"]
    r = _rules(plan, "Mem", "Out")[0]
    assert r["modulators"] == ["reward"] and r["plasticity_mode"] == "rstdp"
    assert r["plasticity_flag"] is True  # frozen through the route, never by rewriting the flag
    assert plan.mappings[("Mem", "Out")]["frozen"] is True
    freeze = [c for c in report["calls"] if c["call"] == "set_mapping_plasticity_frozen"]
    assert [c["args"] for c in freeze] == [{"src_area": "Mem", "dst_area": "Out", "frozen": True}]
    names = [c["call"] for c in report["calls"]]
    assert names[names.index("set_mapping_plasticity_frozen") - 1] == "update_cortical_mapping"
    want = {"modulators": ["no_new_memory"]}
    assert any(
        c["call"] == "update_cortical_area" and c["args"]["updates"] == want
        for c in report["calls"]
    )


class MemBrain(FakeBrain):
    async def create_cortical_area(self, **kw: Any) -> dict[str, Any]:
        self.log.append(("area", kw["name"]))
        cid = _b64_id(b"m" if kw["cortical_type"] == "MEMORY" else b"c")
        self.live[cid] = kw["name"]
        return {"cortical_id": cid, "rejected_properties": {}}

    async def fetch_cortical_area_properties(self, cortical_id: str) -> dict[str, Any]:
        # the fake's memory ids are the ones _b64_id(b"m") makes
        memory = cortical_id == _b64_id(b"m")
        return {"cortical_group": "MEMORY" if memory else "CUSTOM"}

    async def update_cortical_area(self, cid: str, updates: dict[str, Any]) -> dict[str, Any]:
        self.log.append(("area_update", (cid, updates)))
        return {"success": True}


class FreezeBrain(MemBrain):
    """MemBrain with FEAGI's plasticity_frozen routes; ``read`` is what the GET route returns."""

    def __init__(self, put: dict[str, Any], read: dict[str, Any]) -> None:
        super().__init__()
        self.put, self.read = put, read

    async def set_mapping_plasticity_frozen(
        self, src: str, dst: str, frozen: bool
    ) -> dict[str, Any]:
        self.log.append(("freeze", (src, dst, frozen)))
        return self.put

    async def get_mapping_plasticity_frozen(self, src: str, dst: str) -> dict[str, Any]:
        self.log.append(("freeze_read", (src, dst)))
        return self.read


def _frozen_spec() -> dict[str, Any]:
    spec = _mem_spec()
    spec["mappings"][1]["frozen"] = True
    spec["mappings"][1]["rules"][0].update(
        {"plasticity_mode": "rstdp", "eligibility_decay_bursts": 10, "modulators": ["reward"]}
    )
    return spec


async def test_execute_plan_freezes_through_route_after_the_rules_are_written() -> None:
    _, plan = expand_spec(_frozen_spec())
    brain = FreezeBrain({"frozen": True}, {"frozen": True})
    out = await execute_plan(brain, plan)
    assert out["failed"] is None, out
    kinds = [k for k, _ in brain.log]
    assert kinds.count("freeze") == 1
    assert kinds.index("freeze") == kinds.index("freeze_read") - 1
    assert kinds[kinds.index("freeze") - 1] == "mapping"  # the rules go in first
    assert brain.log[kinds.index("freeze")][1][2] is True
    assert out["created"]["frozen_mappings"] == [{"src": "Mem", "dst": "Out"}]


@pytest.mark.parametrize(
    ("put", "read"),
    [
        ({"error": "HTTP 400", "message": "no plastic rule"}, {"frozen": True}),
        ({"frozen": True}, {"frozen": False}),
        ({"frozen": True}, {"frozen": None}),
        ({"frozen": True}, {"error": "HTTP 500"}),
    ],
)
async def test_execute_plan_stops_when_freeze_fails_or_is_not_read_back(
    put: dict[str, Any], read: dict[str, Any]
) -> None:
    _, plan = expand_spec(_frozen_spec())
    out = await execute_plan(FreezeBrain(put, read), plan)
    assert out["failed"]["step"] == "freeze Mem -> Out"


class ResetBrain(MemBrain):
    """MemBrain that stores each mapping's rules and has FEAGI's native weight-reset route."""

    def __init__(self, native: dict[str, Any] | None = None, drop_rules: bool = False) -> None:
        super().__init__()
        self.native = native if native is not None else {"synapses_reset": 4, "weight": 1.0}
        self.drop_rules = drop_rules
        self.stored: dict[tuple[str, str], list[Any]] = {}

    async def get_cortical_mapping(self, src: str, dst: str) -> dict[str, Any]:
        return {"rules": list(self.stored.get((src, dst), []))}

    async def update_cortical_mapping(self, src: str, dst: str, rules: list[Any]) -> dict[str, Any]:
        self.stored[(src, dst)] = [] if self.drop_rules else list(rules)
        return await super().update_cortical_mapping(src, dst, rules)

    async def reset_mapping_weights_native(self, src: str, dst: str) -> dict[str, Any]:
        self.log.append(("reset", (src, dst)))
        return self.native


def _reset_spec(**flags: Any) -> dict[str, Any]:
    spec = _mem_spec()
    spec["mappings"][1].update(flags)
    return spec


def test_reset_weights_is_a_per_mapping_flag_listed_in_the_dry_run() -> None:
    report, plan = expand_spec(_reset_spec(reset_weights=True))
    assert report["valid"], report["errors"]
    assert plan.mappings[("Mem", "Out")]["reset_weights"] is True
    assert plan.mappings[("In", "Mem")]["reset_weights"] is False
    resets = [c for c in report["calls"] if c["call"] == "reset_mapping_weights"]
    assert [c["args"] for c in resets] == [{"src_area": "Mem", "dst_area": "Out"}]
    names = [c["call"] for c in report["calls"]]
    assert names[names.index("reset_mapping_weights") - 1] == "update_cortical_mapping"


def test_reset_weights_defaults_to_false_and_replace_does_not_imply_it() -> None:
    report, plan = expand_spec(_reset_spec(replace=True))
    assert report["valid"], report["errors"]
    assert all(mp["reset_weights"] is False for mp in plan.mappings.values())
    assert not any(c["call"] == "reset_mapping_weights" for c in report["calls"])


async def test_execute_plan_resets_flagged_mapping_after_rules_are_read_back() -> None:
    _, plan = expand_spec(_reset_spec(replace=True, reset_weights=True))
    brain = ResetBrain()
    out = await execute_plan(brain, plan)
    assert out["failed"] is None, out
    kinds = [k for k, _ in brain.log]
    assert kinds.count("reset") == 1  # only the flagged mapping, never every mapping
    assert kinds[kinds.index("reset") - 1] == "mapping"  # the rules go in first
    assert out["created"]["weights"] == [{"src": "Mem", "dst": "Out", "weights": "reset"}]


async def test_execute_plan_reports_kept_weights_for_a_replaced_unflagged_mapping() -> None:
    _, plan = expand_spec(_reset_spec(replace=True))
    brain = ResetBrain()
    out = await execute_plan(brain, plan)
    assert out["failed"] is None, out
    assert "reset" not in [k for k, _ in brain.log]
    assert out["created"]["weights"] == [{"src": "Mem", "dst": "Out", "weights": "kept"}]


async def test_execute_plan_without_flags_makes_no_reset_and_reports_no_weights() -> None:
    _, plan = expand_spec(_mem_spec())
    brain = ResetBrain()
    out = await execute_plan(brain, plan)
    assert out["failed"] is None, out
    assert "reset" not in [k for k, _ in brain.log]
    assert out["created"]["weights"] == []


async def test_execute_plan_stops_before_reset_when_rules_do_not_read_back() -> None:
    _, plan = expand_spec(_reset_spec(reset_weights=True))
    brain = ResetBrain(drop_rules=True)
    out = await execute_plan(brain, plan)
    assert out["failed"]["step"] == "read back Mem -> Out before reset_weights"
    assert "reset" not in [k for k, _ in brain.log]


async def test_execute_plan_stops_when_the_reset_fails() -> None:
    _, plan = expand_spec(_reset_spec(reset_weights=True))
    brain = ResetBrain(native={"error": "HTTP 500", "message": "boom"})
    out = await execute_plan(brain, plan)
    assert out["failed"]["step"] == "reset_weights Mem -> Out"
    assert out["created"]["weights"] == []


async def test_execute_plan_resets_before_freezing_the_same_mapping() -> None:
    class Both(ResetBrain):
        async def set_mapping_plasticity_frozen(
            self, src: str, dst: str, frozen: bool
        ) -> dict[str, Any]:
            self.log.append(("freeze", (src, dst, frozen)))
            return {"frozen": True}

        async def get_mapping_plasticity_frozen(self, _src: str, _dst: str) -> dict[str, Any]:
            return {"frozen": True}

    spec = _frozen_spec()
    spec["mappings"][1]["reset_weights"] = True
    _, plan = expand_spec(spec)
    brain = Both()
    out = await execute_plan(brain, plan)
    assert out["failed"] is None, out
    kinds = [k for k, _ in brain.log]
    assert kinds.index("reset") < kinds.index("freeze")


async def test_execute_plan_builds_memory_area_with_modulators() -> None:
    spec = _mem_spec()
    spec["areas"][2]["modulators"] = ["m1"]
    _, plan = expand_spec(spec)
    out = await execute_plan(MemBrain(), plan)
    assert out["failed"] is None, out
    assert out["created"]["areas"]["Mem"] == _b64_id(b"m")


async def test_execute_plan_rejects_associative_from_a_live_non_memory_area() -> None:
    spec = {
        "region": REGION,
        "areas": [{"name": "Out", "dimensions": [1, 1, 1], "position": [1, 1, 1]}],
        "mappings": [
            {"src": "Live", "dst": "Out", "rules": [{"morphology": "associative_memory", "psc": 1}]}
        ],
    }
    report, plan = expand_spec(spec)
    assert report["valid"]
    out = await execute_plan(MemBrain(existing={_b64_id(b"c"): "Live"}), plan)
    assert out["failed"]["step"] == "preflight" and not out["created"]["areas"]


# ------------------------------------------- real base64 ids, property keys, defaults


def _b64_id(first: bytes) -> str:
    import base64

    return base64.b64encode(first + b"Mem___\x07").decode()


class RealIdBrain(MemBrain):
    async def create_cortical_area(self, **kw: Any) -> dict[str, Any]:
        self.log.append(("area", kw["name"]))
        cid = _b64_id(b"m" if kw["cortical_type"] == "MEMORY" else b"c")
        self.live[cid] = kw["name"]
        return {"cortical_id": cid, "rejected_properties": {}}


def test_memory_area_is_told_by_its_record_not_its_id() -> None:
    from feagi_mcp.circuit_spec import is_memory_area

    assert is_memory_area({"cortical_group": "MEMORY"})
    assert not is_memory_area({"cortical_group": "CUSTOM", "cortical_id": _b64_id(b"m")})
    assert not is_memory_area({}) and not is_memory_area(None)


async def test_execute_plan_builds_memory_area_with_real_base64_id() -> None:
    _, plan = expand_spec(_mem_spec())
    out = await execute_plan(RealIdBrain(), plan)
    assert out["failed"] is None, out
    assert out["created"]["areas"]["Mem"] == _b64_id(b"m")


async def test_live_real_memory_area_is_a_valid_episodic_destination() -> None:
    spec = {
        "region": REGION,
        "areas": [{"name": "In", "dimensions": [1, 1, 1], "position": [1, 1, 1]}],
        "mappings": [
            {"src": "In", "dst": "LiveMem", "rules": [{"morphology": "episodic_memory", "psc": 1}]}
        ],
    }
    report, plan = expand_spec(spec)
    assert report["valid"], report["errors"]
    ok = await execute_plan(RealIdBrain(existing={_b64_id(b"m"): "LiveMem"}), plan)
    assert ok["failed"] is None, ok
    _, plan2 = expand_spec(spec)
    bad = await execute_plan(RealIdBrain(existing={_b64_id(b"c"): "LiveMem"}), plan2)
    assert bad["failed"]["step"] == "preflight"


def test_firing_threshold_alias_maps_and_memory_psp_default_warns() -> None:
    spec = _mem_spec()
    spec["areas"][0]["properties"] = {"firing_threshold": 2.5}
    report, _ = expand_spec(spec)
    assert report["valid"], report["errors"]
    args = next(c for c in report["calls"] if c["args"].get("name") == "In")["args"]
    assert args["properties"] == {"neuron_fire_threshold": 2.5}
    assert any("postsynaptic_current 500" in w and "'Mem'" in w for w in report["warnings"])
    spec["areas"][2]["properties"]["neuron_post_synaptic_potential"] = 1.0
    report, _ = expand_spec(spec)
    assert not any("postsynaptic_current 500" in w for w in report["warnings"])


def test_schema_unknown_key_error_lists_valid_keys() -> None:
    spec = _mem_spec()
    spec["areas"][0]["properties"] = {"bogus_key": 1}
    _, plan = expand_spec(spec)
    errs, _ = apply_property_schema(plan, [{"key": "neuron_fire_threshold", "type": "number"}])
    assert errs and "valid keys" in errs[0] and "neuron_fire_threshold" in errs[0]


def test_create_applies_memory_keys_via_followup_update() -> None:
    from feagi_mcp.feagi_client import _is_neuron_parameter_key

    for k in ("temporal_depth", "neuron_init_lifespan", "ltm_eviction", "mp_change_mode"):
        assert _is_neuron_parameter_key(k)


def _ring_spec(**extra: Any) -> dict[str, Any]:
    ring = {
        "template": "ring_cpg",
        "name": "Chain",
        "bins": 6,
        "threshold": 6,
        "psp": 1,
        "drive": "Drive",
        "drive_d": 0.05,
        "lateral_psc": 0.5,
        "seed": {"area": "Start", "bin": 0},
        **extra,
    }
    return {"region": REGION, "templates": [ring]}


def test_ring_wrap_default_is_unchanged_and_false_drops_wrap_edges() -> None:
    _, default = expand_spec(_ring_spec())
    _, explicit = expand_spec(_ring_spec(wrap=True))
    assert default.mappings[("Chain", "Chain")] == explicit.mappings[("Chain", "Chain")]
    report, chain = expand_spec(_ring_spec(wrap=False))
    assert report["valid"], report["errors"]
    ids = [r["morphology_id"] for r in _rules(chain, "Chain", "Chain")]
    assert ids == ["block_to_block", "lateral_+z", "lateral_-z"]
    assert report["sizing"]["Chain"]["wrap"] is False
    assert "release_check" in report["sizing"]["Chain"]
    assert "release_check" not in expand_spec(_ring_spec())[0]["sizing"]["Chain"]
    assert not any("seed" in w for w in report["warnings"])


def test_ring_chain_without_seed_warns_and_bad_wrap_is_an_error() -> None:
    spec = _ring_spec(wrap=False)
    del spec["templates"][0]["seed"]
    assert any("no 'seed'" in w for w in expand_spec(spec)[0]["warnings"])
    assert expand_spec(_ring_spec(wrap="no"))[0]["errors"]


def _exclusive_spec(**src: Any) -> dict[str, Any]:
    spec = _all_templates_spec()
    servo = spec["templates"][3]
    servo["sources"].append(
        {
            "area": "CmdX",
            "channel": 0,
            "exclusive": True,
            "src_bins": 9,
            "src_fixed": [0, 0, 0],
            "gain": 2,
            "max_offset": 12,
            **src,
        }
    )
    return spec


def test_servo_default_output_unchanged_without_exclusive() -> None:
    report, plan = expand_spec(_all_templates_spec())
    assert all("exclusive" not in s for s in report["sizing"]["Servo"]["sources"])
    assert [r["morphology_id"] for r in _rules(plan, "CmdA", "Servo_RestReflex")] == [
        "Servo_CmdA_inhibit_rest"
    ]
    assert ("CmdA", "Servo_RestPattern") not in plan.mappings


def test_exclusive_rows_use_z_target_and_inhibit_both_rests() -> None:
    report, plan = expand_spec(_exclusive_spec())
    assert report["valid"], report["errors"]
    rows = _morph(plan, "Servo_CmdX_offset")["parameters"]["patterns"]
    dst_z = {tuple(r[0]): r[1][2] for r in rows}
    assert dst_z[(0, 0, 8)] == 41  # z_target, no 2 * z_target - coactive compensation
    for role, z in (("reflex", 46), ("pattern", 44)):
        rest_area = f"Servo_Rest{role.capitalize()}"
        rule_ = _rules(plan, "CmdX", rest_area)[0]
        assert rule_["postSynapticCurrent_multiplier"] == -2
        patterns = _morph(plan, rule_["morphology_id"])["parameters"]["patterns"]
        assert all(p[1] == [0, 0, z] for p in patterns)
    src = report["sizing"]["Servo"]["sources"][-1]
    assert src["exclusive"] and len(src["inhibitions"]) == 2
    assert {"src_bin": 8, "z_target": 41} in src["rows"]


def test_exclusive_row_may_sit_on_the_strip_edge() -> None:
    spec = _exclusive_spec(gain=25, max_offset=200)  # 4 bins x 25 reaches both range limits
    report, plan = expand_spec(spec)
    assert report["valid"], report["errors"]
    zs = {r[1][2] for r in _morph(plan, "Servo_CmdX_offset")["parameters"]["patterns"]}
    assert 0 in zs and 90 in zs


def test_exclusive_low_inhibition_is_rejected_and_psp_scales_default() -> None:
    err = expand_spec(_exclusive_spec(exclusive_inhibition_psc=1))[0]["errors"]
    assert err and "below the rest drive" in err[0]
    ok = expand_spec(_exclusive_spec(psp=0.5))[0]
    assert ok["sizing"]["Servo"]["sources"][-1]["inhibit_psc"] == -4
    assert expand_spec(_exclusive_spec(exclusive_inhibition_psc=3))[0]["valid"]


def test_exclusive_mixed_with_non_exclusive_and_mutual_exclusion_warning() -> None:
    report, _ = expand_spec(_exclusive_spec())  # CmdA is non-exclusive on channel 0
    reflex = report["sizing"]["Servo"]["sources"][0]
    assert reflex["role"] == "reflex" and reflex["coactive_z"] == 44
    assert not any("mutual exclusion" in w for w in report["warnings"])
    two = _exclusive_spec()
    two["templates"][3]["sources"].append({**two["templates"][3]["sources"][-1], "area": "CmdY"})
    assert any("mutual exclusion" in w for w in expand_spec(two)[0]["warnings"])
    two["templates"][3]["sources"][-1]["mutually_exclusive_with"] = ["CmdX"]
    assert not any("mutual exclusion" in w for w in expand_spec(two)[0]["warnings"])


def test_servo_template_needs_the_registered_coding_of_an_existing_opu() -> None:
    spec = _all_templates_spec()
    assert coding_areas_of(spec) == ["Opu"]
    report, _ = _expand_spec(spec)
    assert not report["valid"] and "no registered coding for OPU 'Opu'" in report["errors"][0]
    wrong_depth, _ = _expand_spec(spec, {"Opu": servo_coding(60)})
    assert "depth 91 differs from OPU 'Opu' z depth 60" in wrong_depth["errors"][0]
    spec["templates"][3]["z0_is_max"] = False
    flagged, _ = expand_spec(spec)
    assert "z0_is_max' is not accepted" in flagged["errors"][0]


def test_servo_stance_bins_come_from_the_binding() -> None:
    report, _ = expand_spec(_all_templates_spec())
    coding = CODERS["Opu"]
    assert report["sizing"]["Servo"]["stance_z"]["0"] == coding.bin_for_fraction(0.5)
    assert report["sizing"]["Servo"]["stance_z"]["1"] == coding.bin_for_fraction(100 / 180)


async def test_client_resolves_the_opu_coding_from_the_registration() -> None:
    from tests.io_fixtures import FakeFeagi, opu_area, registration

    fake = FakeFeagi()
    fake.areas = [
        opu_area(
            cortical_name="Opu",
            cortical_dimensions=[3, 1, 91],
            cortical_dimensions_per_device=[1, 1, 91],
        )
    ]
    fake.add_agent("agent-a", registration())
    client = fake.client()
    spec = json.dumps(_all_templates_spec())
    report = await client.build_circuit_from_spec(spec, dry_run=True)
    assert report["valid"], report["errors"]
    coding = CODERS["Opu"]
    assert report["sizing"]["Servo"]["stance_z"]["0"] == coding.bin_for_fraction(0.5)
    fake.agents.clear()
    unregistered = await client.build_circuit_from_spec(spec, dry_run=True)
    assert not unregistered["valid"]
    assert "OPU 'Opu': no registered agent drives Opu" in unregistered["errors"][0]
    fake.areas = []
    missing = await client.build_circuit_from_spec(spec, dry_run=True)
    assert "OPU 'Opu': unknown cortical area" in missing["errors"][0]
    await client.close()


def _patterns_spec(rows: list[Any]) -> dict[str, Any]:
    return {
        "region": REGION,
        "areas": [
            {"name": "In", "dimensions": [1, 1, 1]},
            {"name": "Out", "dimensions": [1, 1, 1]},
        ],
        "morphologies": [{"name": "m_str", "type": "patterns", "parameters": {"patterns": rows}}],
        "mappings": [{"src": "In", "dst": "Out", "rules": [{"morphology": "m_str", "psc": 2}]}],
    }


def test_patterns_string_numeral_coordinates_are_rejected_naming_the_morphology() -> None:
    report, _ = expand_spec(_patterns_spec([[["1", 0, 0], ["*", "*", "*"]]]))
    assert report["valid"] is False
    msg = " ".join(report["errors"])
    assert "m_str" in msg and "'1'" in msg and "src.x" in msg


def test_patterns_ints_and_wildcards_are_accepted() -> None:
    report, _ = expand_spec(_patterns_spec([[[1, "*", "?"], ["!", 0, "?+1"]]]))
    assert report["valid"] is True, report["errors"]


async def test_execute_plan_fails_loudly_when_feagi_stores_an_empty_pattern_list() -> None:
    brain = FakeBrain()
    brain.store_empty = True
    _, plan = expand_spec(_patterns_spec([[[1, 0, 0], ["*", "*", "*"]]]))
    out = await execute_plan(brain, plan)
    assert out["failed"]["step"] == "verify stored morphology m_str"
    assert "stored 0" in out["failed"]["detail"]
    assert not any(k == "mapping" for k, _ in brain.log)


async def test_execute_plan_accepts_a_fully_stored_pattern_list() -> None:
    brain = FakeBrain()
    _, plan = expand_spec(_patterns_spec([[[1, 0, 0], ["*", "*", "*"]]]))
    assert (await execute_plan(brain, plan))["failed"] is None


# ---- declared ports
def test_spec_ports_reach_the_region_update_call() -> None:
    spec = {
        "region": REGION,
        "areas": [
            {"name": "In", "dimensions": [1, 1, 2], "position": [0, 0, 0]},
            {"name": "Out", "dimensions": [1, 1, 2], "position": [1, 0, 0]},
        ],
        "ports": {"inputs": ["In"], "outputs": ["Out"]},
    }
    report, plan = expand_spec(spec)
    assert report["errors"] == [] and report["ports"] == {"inputs": ["In"], "outputs": ["Out"]}
    assert not any("no declared ports" in w for w in report["warnings"])
    call = report["calls"][-1]
    assert call["call"] == "update_brain_region"
    assert call["args"]["properties"] == {
        "designated_inputs": ["In"],
        "designated_outputs": ["Out"],
    }


async def test_execute_plan_sends_ids_keeps_existing_and_reads_back() -> None:
    spec = {
        "region": REGION,
        "areas": [{"name": "In", "dimensions": [1, 1, 2], "position": [0, 0, 0]}],
        "ports": {"inputs": ["In"]},
    }
    _, plan = expand_spec(spec)
    brain = FakeBrain()
    brain.designated = {"designated_inputs": ["old"]}
    out = await execute_plan(brain, plan)
    assert out["failed"] is None
    assert brain.designated == {"designated_inputs": ["old", "id_In"]}
    assert out["created"]["ports"] == {"inputs": ["In"], "outputs": []}


def test_template_default_ports() -> None:
    report, _ = expand_spec(
        {
            "region": REGION,
            "templates": [
                {
                    "template": "port",
                    "name": "P",
                    "bins": 3,
                    "threshold": 2.5,
                    "psp": 3,
                    "input": 1,
                },
                {
                    "template": "ring_cpg",
                    "name": "Ring",
                    "bins": 4,
                    "threshold": 6,
                    "psp": 1,
                    "drive": "P",
                    "drive_d": 0.05,
                    "lateral_psc": 0.5,
                    "readouts": [{"name": "Phase", "shift": 0}],
                },
            ],
        }
    )
    assert report["errors"] == []
    assert report["ports"] == {"inputs": ["P"], "outputs": ["Ring", "Phase"]}


def test_explicit_direction_replaces_template_default() -> None:
    report, _ = expand_spec(
        {
            "region": REGION,
            "templates": [{"template": "onset_pulse", "name": "S", "gate": "Gate"}],
            "ports": {"outputs": ["S_Delay"]},
        }
    )
    assert report["ports"] == {"inputs": [], "outputs": ["S_Delay"]}


def test_morphology_parse_error_keeps_declared_ports() -> None:
    """A bad morphology must not be reported as a block with no ports."""
    report, _ = expand_spec(
        {
            "region": REGION,
            "areas": [
                {"name": "In", "dimensions": [1, 1, 1], "position": [0, 0, 0]},
                {"name": "Out", "dimensions": [1, 1, 1], "position": [40, 0, 0]},
            ],
            "ports": {"inputs": ["In"], "outputs": ["Out"]},
            "morphologies": [
                {
                    "name": "bad_shift",
                    "type": "patterns",
                    "parameters": {"patterns": ["nope"]},
                }
            ],
            "mappings": [
                {
                    "src": "In",
                    "dst": "Out",
                    "rules": [{"morphology": "bad_shift", "psc": "wide"}],
                }
            ],
        }
    )
    assert report["valid"] is False
    assert report["errors"]
    assert "bad_shift" in report["errors"][0]
    assert any(err.startswith("mapping In -> Out:") for err in report["errors"])
    assert not any("no declared ports" in warning for warning in report["warnings"])
    assert report["ports"] == {"inputs": ["In"], "outputs": ["Out"]}


def test_no_ports_warns_and_makes_no_region_update() -> None:
    report, _ = expand_spec(
        {"region": REGION, "areas": [{"name": "A", "dimensions": [1, 1, 1], "position": [0, 0, 0]}]}
    )
    assert any("block has no declared ports" in w for w in report["warnings"])
    assert all(c["call"] != "update_brain_region" for c in report["calls"])


def test_bad_ports_shape_is_an_error() -> None:
    report, _ = expand_spec({"region": REGION, "ports": {"sideways": ["A"]}})
    assert report["errors"]


_PORT = {"template": "port", "name": "P", "bins": 3, "threshold": 2.5, "psp": 3, "input": 1}


def test_port_default_is_input_only() -> None:
    report, _ = expand_spec({"region": REGION, "templates": [_PORT]})
    assert report["errors"] == []
    assert report["ports"] == {"inputs": ["P"], "outputs": []}


def test_port_that_sends_out_defaults_to_output() -> None:
    report, _ = expand_spec(
        {
            "region": REGION,
            "templates": [_PORT],
            "mappings": [
                {"src": "P", "dst": "Ext", "rules": [{"morphology": "block_to_block", "psc": 1}]}
            ],
        }
    )
    assert report["errors"] == []
    assert report["ports"] == {"inputs": [], "outputs": ["P"]}


def test_output_with_incoming_outside_mapping_is_an_error() -> None:
    report, _ = expand_spec(
        {
            "region": REGION,
            "templates": [_PORT],
            "mappings": [
                {"src": "Ext", "dst": "P", "rules": [{"morphology": "block_to_block", "psc": 1}]}
            ],
            "ports": {"outputs": ["P"]},
        }
    )
    assert any("'P' cannot be a region output" in e and "Ext -> P" in e for e in report["errors"])


def test_input_with_outgoing_outside_mapping_is_an_error() -> None:
    report, _ = expand_spec(
        {
            "region": REGION,
            "templates": [_PORT],
            "mappings": [
                {"src": "P", "dst": "Ext", "rules": [{"morphology": "block_to_block", "psc": 1}]}
            ],
            "ports": {"inputs": ["P"]},
        }
    )
    assert any("'P' cannot be a region input" in e and "P -> Ext" in e for e in report["errors"])


def test_both_directions_on_one_area_is_accepted() -> None:
    report, _ = expand_spec(
        {
            "region": REGION,
            "templates": [_PORT],
            "mappings": [
                {"src": "Ext", "dst": "P", "rules": [{"morphology": "block_to_block", "psc": 1}]},
                {"src": "P", "dst": "Ext2", "rules": [{"morphology": "block_to_block", "psc": 1}]},
            ],
            "ports": {"inputs": ["P"], "outputs": ["P"]},
        }
    )
    assert not any("both input and output" in e or "relay" in e for e in report["errors"])
    assert not any("'P' cannot be" in e for e in report["errors"])


def test_explicit_output_does_not_make_template_port_both_way() -> None:
    report, plan = expand_spec(
        {"region": REGION, "templates": [_PORT], "ports": {"outputs": ["P"]}}
    )
    assert not report["errors"]
    assert plan.ports == {"inputs": [], "outputs": ["P"]}


# ---- port encoding in the spec
_ENCODED_SPEC: dict[str, Any] = {
    "region": REGION,
    "areas": [
        {"name": "In", "dimensions": [1, 1, 2], "position": [0, 0, 0]},
        {"name": "Out", "dimensions": [1, 1, 2], "position": [1, 0, 0]},
    ],
    "ports": {"inputs": ["In"], "outputs": ["Out"]},
    "port_encoding": {"In": {"kind": "SignedPercentage", "signed": True, "frame": "Absolute"}},
}


def test_spec_port_encoding_reaches_the_region_update_call() -> None:
    report, plan = expand_spec(_ENCODED_SPEC)
    assert report["errors"] == []
    assert plan.port_encoding == {
        "In": {"kind": "SignedPercentage", "signed": True, "frame": "Absolute", "positioning": None}
    }
    props = report["calls"][-1]["args"]["properties"]
    assert props["designated_inputs"] == ["In"]
    assert props["port_encoding"] == plan.port_encoding


@pytest.mark.parametrize(
    ("encoding", "expected"),
    [
        ({"Out2": {"kind": "Boolean"}}, "not a declared port"),
        ({"In": {"kind": "Float"}}, "kind must be one of"),
        ({"In": {"source": "wiring"}}, "unknown port_encoding field"),
        ({"In": {}}, "at least one"),
        ({"In": "Boolean"}, "must be an object"),
        (["In"], "must map declared port area names"),
    ],
)
def test_spec_port_encoding_errors_name_the_problem(encoding: Any, expected: str) -> None:
    report, _ = expand_spec({**_ENCODED_SPEC, "port_encoding": encoding})
    assert report["valid"] is False
    assert any(expected in e for e in report["errors"]), report["errors"]


async def test_execute_plan_sends_encoding_by_id_in_the_ports_update_and_reads_it_back() -> None:
    _, plan = expand_spec(_ENCODED_SPEC)
    brain = FakeBrain()
    out = await execute_plan(brain, plan)
    assert out["failed"] is None
    sent = [props for kind, props in brain.log if kind == "region_update"][-1]
    assert sent["port_encoding"]["id_In"]["kind"] == "SignedPercentage"
    assert out["created"]["port_encoding"]["In"]["signed"] is True
    assert brain.encoding["id_In"]["source"] == "author"


async def test_execute_plan_fails_when_the_encoding_is_not_stored() -> None:
    _, plan = expand_spec(_ENCODED_SPEC)
    brain = FakeBrain()
    brain.drop_encoding = True
    out = await execute_plan(brain, plan)
    assert out["failed"]["step"] == "verify declared ports"
    assert out["failed"]["missing"] == {"port_encoding": ["id_In"]}


def test_area_psp_uniform_field_sets_the_property_and_conflicts_fail() -> None:
    spec = {
        "region": REGION,
        "areas": [{"name": "A", "dimensions": [1, 1, 1], "psp_uniform": True}],
    }
    report, plan = expand_spec(spec)
    assert report["valid"], report["errors"]
    assert plan.areas[0]["properties"]["neuron_psp_uniform_distribution"] is True
    spec["areas"][0]["properties"] = {"neuron_psp_uniform_distribution": False}
    assert not expand_spec(spec)[0]["valid"]


def _gate_spec(uniform: bool | None) -> dict[str, Any]:
    def area(name: str) -> dict[str, Any]:
        a: dict[str, Any] = {"name": name, "dimensions": [1, 1, 1]}
        if uniform is not None:
            a["psp_uniform"] = uniform
        return a

    rule = [{"morphology": "block_to_block", "psc": 1}]
    return {
        "region": REGION,
        "areas": [area("A"), area("B"), {"name": "Gate", "dimensions": [1, 1, 1]}],
        "mappings": [
            {"src": "A", "dst": "Gate", "rules": rule},
            {"src": "B", "dst": "Gate", "rules": rule},
        ],
    }


def test_gate_fed_by_split_psp_areas_warns_and_uniform_does_not() -> None:
    warned = expand_spec(_gate_spec(None))[0]["warnings"]
    assert any("'Gate'" in w and "psp_uniform" in w for w in warned)
    quiet = expand_spec(_gate_spec(True))[0]["warnings"]
    assert not any("psp_uniform" in w for w in quiet)


async def test_spec_mapping_on_a_live_edge_appends_unless_replace() -> None:
    def spec(replace: bool) -> dict[str, Any]:
        return {
            "region": {"region_id": "R1"},
            "mappings": [
                {
                    "src": "Old",
                    "dst": "Other",
                    "replace": replace,
                    "rules": [{"morphology": "block_to_block", "psc": 1}],
                }
            ],
        }

    for replace, expected in ((False, 2), (True, 1)):
        _, plan = expand_spec(spec(replace))
        brain = FakeBrain(existing={"id_Old": "Old", "id_Other": "Other"})
        await execute_plan(brain, plan)
        assert ("mapping", ("id_Old", "id_Other", expected)) in brain.log


# ----------------------------------------------------------- several regions, one call


def _region(title: str, x: int, areas: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "region": {"title": title, "coordinates_2d": [x, 0], "coordinates_3d": [x, 0, 0]},
        "areas": areas,
    }
    entry.update(extra)
    return entry


def _box(name: str) -> dict[str, Any]:
    return {"name": name, "dimensions": [1, 1, 1]}


def _two_regions(**over: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "regions": [
            _region("Source", 0, [_box("Out")], ports={"outputs": ["Out"]}),
            _region(
                "Gate Block",
                400,
                [
                    _box("Pulse"),
                    {"name": "Phase", "dimensions": [1, 1, 8]},
                    _box("Target"),
                ],
                templates=[
                    {
                        "template": "phase_window_gate",
                        "name": "Win",
                        "pulse": "Pulse",
                        "phase": "Phase",
                        "target": "Target",
                        "phase_bins": 8,
                        "window": "2..4",
                        "threshold": 2,
                        "pulse_psc": 2,
                    }
                ],
                ports={"inputs": ["Pulse", "Phase"], "outputs": ["Target"]},
            ),
        ],
        "links": [
            {"src": "Out", "dst": "Pulse", "rules": [{"morphology": "block_to_block", "psc": 1}]}
        ],
    }
    spec.update(over)
    return spec


def test_region_set_builds_both_regions_then_the_link() -> None:
    report, plans, _links = expand_region_set(_two_regions())
    assert report["valid"], report["errors"]
    assert report["ports"]["Source"]["outputs"] == ["Out"]
    assert "Win" in report["sizing"]["Gate Block"]
    assert report["sizing"]["Gate Block"]["Win"]["inhibited_bins"] == [0, 1, 5, 6, 7]
    kinds = [c["call"] for c in report["calls"]]
    assert kinds.count("create_brain_region") == 2
    second = kinds.index("create_brain_region", 1)
    assert kinds.index("create_cortical_area") < second
    link_at = next(
        i
        for i, c in enumerate(report["calls"])
        if c["call"] == "update_cortical_mapping" and c["args"]["src_area"] == "Out"
    )
    area_calls = [i for i, c in enumerate(report["calls"]) if c["call"] == "create_cortical_area"]
    assert link_at > area_calls[-1]
    assert plans[1].areas  # the gate region kept its areas after the direction check


def test_region_set_rejects_a_duplicate_area_name() -> None:
    spec = _two_regions()
    spec["regions"][1]["areas"].append(_box("Out"))
    report, _, _ = expand_region_set(spec)
    assert not report["valid"] and any("defined in" in e for e in report["errors"])
    assert report["calls"] == []


def test_region_set_rejects_a_top_level_region_key() -> None:
    spec = _two_regions()
    spec["region"] = REGION
    report, _, _ = expand_region_set(spec)
    assert not report["valid"] and any("cannot be combined" in e for e in report["errors"])
    assert report["calls"] == []


def test_region_set_rejects_a_link_into_an_output_only_port() -> None:
    spec = _two_regions()
    spec["links"] = [
        {"src": "Out", "dst": "Target", "rules": [{"morphology": "block_to_block", "psc": 1}]}
    ]
    report, _, _ = expand_region_set(spec)
    assert not report["valid"]
    assert any("cannot be a region output" in e for e in report["errors"])
    assert report["calls"] == []


def test_region_set_rejects_a_link_that_stays_inside_one_region() -> None:
    spec = _two_regions()
    spec["links"] = [
        {"src": "Pulse", "dst": "Target", "rules": [{"morphology": "block_to_block", "psc": 1}]}
    ]
    report, _, _ = expand_region_set(spec)
    assert not report["valid"] and any("stays inside" in e for e in report["errors"])


class MultiBrain(FakeBrain):
    """One id per created region, so a multi-region run can be checked and rolled back."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.by_region: dict[str, dict[str, Any]] = {}
        self._n = 0

    async def create_brain_region(self, **kw: Any) -> dict[str, Any]:
        self._n += 1
        rid = f"region-{self._n}"
        self.log.append(("region", kw["title"]))
        self.by_region[rid] = {"coordinate_2d": kw["coordinates_2d"], "areas": []}
        return {"region_id": rid, "coordinate_2d": kw["coordinates_2d"]}

    async def update_brain_region(self, region_id: str, props: dict[str, Any]) -> dict[str, Any]:
        self.log.append(("region_update", region_id))
        entry = self.by_region.setdefault(region_id, {})
        for key, value in props.items():
            if key.startswith("designated_"):
                entry[key] = value
        return {"message": "ok", "region_id": region_id}

    async def get_regions_members(self) -> dict[str, Any]:
        return self.by_region

    async def create_cortical_area(self, **kw: Any) -> dict[str, Any]:
        self.log.append(("area", kw["name"]))
        if self.fail_on == kw["name"]:
            return {"error": "HTTP 500", "message": "boom"}
        cid = f"id_{kw['name']}"
        self.live[cid] = kw["name"]
        self.by_region[kw["brain_region_id"]]["areas"].append(cid)
        return {
            "cortical_id": cid,
            "applied_properties": kw["properties"] or {},
            "rejected_properties": {},
        }


async def test_region_set_run_writes_the_link_after_both_regions() -> None:
    report, plans, links = expand_region_set(_two_regions())
    assert report["valid"], report["errors"]
    brain = MultiBrain()
    out = await execute_region_set(brain, plans, links)
    assert out["failed"] is None
    titles = [title for kind, title in brain.log if kind == "region"]
    assert titles == ["Source", "Gate Block"]
    assert any(
        kind == "mapping" and pair[0] == "id_Out" and pair[1] == "id_Pulse"
        for kind, pair in brain.log
    )
    mapping_at = next(
        i for i, (k, v) in enumerate(brain.log) if k == "mapping" and v[0] == "id_Out"
    )
    updates = [i for i, (k, _) in enumerate(brain.log) if k == "region_update"]
    assert mapping_at > updates[-1]


async def test_region_set_failure_rolls_back_the_earlier_region() -> None:
    spec = {
        "regions": [
            _region("A", 0, [_box("Keep")], ports={"outputs": ["Keep"]}),
            _region("B", 400, [_box("Boom")], ports={"outputs": ["Boom"]}),
        ]
    }
    report, plans, links = expand_region_set(spec)
    assert report["valid"], report["errors"]
    brain = MultiBrain(fail_on="Boom")
    out = await execute_region_set(brain, plans, links)
    assert out["failed"]["step"] == "create_cortical_area Boom"
    assert "id_Keep" not in brain.live
    assert any(kind == "delete_region" for kind, _ in brain.log)
    assert out["rolled_back_earlier_regions"][0]["areas_removed"] == ["Keep"]


async def test_region_set_link_failure_removes_written_links_then_both_regions() -> None:
    spec = _two_regions()
    rule = [{"morphology": "block_to_block", "psc": 1}]
    spec["links"].append({"src": "Out", "dst": "Phase", "rules": rule})
    report, plans, links = expand_region_set(spec)
    assert report["valid"], report["errors"]
    brain = MultiBrain()

    async def empty(_src: str, _dst: str) -> dict[str, Any]:
        return {"rules": []}

    async def write(src: str, dst: str, rules: list[Any]) -> dict[str, Any]:
        brain.log.append(("mapping", (src, dst, len(rules))))
        if (src, dst) == ("id_Out", "id_Phase"):
            return {"error": "HTTP 500", "message": "boom"}
        return {"success": True}

    async def unlink(src: str, dst: str) -> dict[str, Any]:
        brain.log.append(("delete_mapping", (src, dst)))
        return {"message": "deleted"}

    brain.get_cortical_mapping = empty  # type: ignore[method-assign]
    brain.update_cortical_mapping = write  # type: ignore[method-assign]
    brain.delete_cortical_mapping = unlink  # type: ignore[attr-defined]
    out = await execute_region_set(brain, plans, links)
    assert out["failed"]["step"] == "update_cortical_mapping Out -> Phase"
    assert out["restored_mappings"]["restored"] == ["Out -> Pulse"]
    assert ("delete_mapping", ("id_Out", "id_Pulse")) in brain.log
    assert len(out["rolled_back_earlier_regions"]) == 2


# Assistant reply budget (CLAUDE.md, "Watch feagi-mcp token cost"). Compact JSON, as sent.
_DRY_RUN_REPLY_BUDGET_BYTES = 20_000


def _reply_bytes(payload: dict[str, Any]) -> int:
    """UTF-8 size of a tool reply dict, matching ``tool_reply_bytes`` for a dict."""
    return len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))


def _large_circuit_spec() -> dict[str, Any]:
    """Forty areas and eighty mappings, one origin-exclusion anchor, one modulator.

    One unknown key is injected so the dry run is invalid and must still name that error.
    """
    areas: list[dict[str, Any]] = []
    for index in range(40):
        area: dict[str, Any] = {
            "name": f"N{index:02d}",
            "dimensions": [1, 1, 1],
            "position": [0, 0, 0] if index == 0 else [200 + index * 40, 200, 200],
        }
        if index == 1:
            area["modulators"] = ["gain.a"]
        areas.append(area)
    pairs = [(i, (i + 1) % 40) for i in range(40)] + [(i, (i + 2) % 40) for i in range(40)]
    mappings = [
        {
            "src": f"N{src:02d}",
            "dst": f"N{dst:02d}",
            "rules": [{"morphology": "block_to_block", "psc": 1}],
        }
        for src, dst in pairs
    ]
    return {
        "region": {
            "title": "Wide Circuit",
            "coordinates_2d": [400, 0],
            "coordinates_3d": [200, 200, 200],
        },
        "areas": areas,
        "mappings": mappings,
        "injected_error": "not-a-field",
    }


async def test_default_dry_run_reply_stays_under_budget_and_lists_errors() -> None:
    """A 40-area spec's default dry run is compact; the call list is opt-in."""
    client = FeagiClient()
    raw = _large_circuit_spec()
    valid_body = {k: v for k, v in raw.items() if k != "injected_error"}
    valid = await client.build_circuit_from_spec(json.dumps(valid_body))
    assert valid["valid"] is True and "calls" not in valid
    assert valid["counts"]["areas"] >= 40 and valid["counts"]["mappings"] >= 80
    assert _reply_bytes(valid) < _DRY_RUN_REPLY_BUDGET_BYTES
    spec = json.dumps(raw)
    default = await client.build_circuit_from_spec(spec)
    verbose = await client.build_circuit_from_spec(spec, include_calls=True)
    assert default["dry_run"] is True and default["valid"] is False
    assert any("injected_error" in error for error in default["errors"])
    assert default["counts"]["areas"] >= 40
    assert default["counts"]["mappings"] >= 80
    assert default["counts"]["modulators"] >= 1
    assert default["counts"]["calls_by_kind"]["create_cortical_area"] >= 40
    assert default["counts"]["calls_by_kind"]["update_cortical_mapping"] >= 80
    assert default["placement_problems"]
    assert any("origin" in problem for problem in default["placement_problems"])
    assert default.get("calls") in (None, [])
    assert "block_to_block" not in json.dumps(default)
    assert _reply_bytes(default) < _DRY_RUN_REPLY_BUDGET_BYTES
    assert isinstance(verbose["calls"], list) and verbose["calls"]
    assert _reply_bytes(verbose) > _DRY_RUN_REPLY_BUDGET_BYTES
    assert any(call["call"] == "update_cortical_mapping" for call in verbose["calls"])


async def test_ports_declared_before_any_mapping() -> None:
    spec = {
        "region": REGION,
        "areas": [
            {"name": "In", "dimensions": [1, 1, 2], "position": [0, 0, 0]},
            {"name": "Out", "dimensions": [1, 1, 2], "position": [1, 0, 0]},
        ],
        "mappings": [{"src": "In", "dst": "Out", "rules": [{"morphology_id": "projector"}]}],
        "ports": {"inputs": ["In"], "outputs": ["Out"]},
    }
    _, plan = expand_spec(spec)
    brain = FakeBrain()
    out = await execute_plan(brain, plan)
    assert out["failed"] is None
    kinds = [k for k, _ in brain.log]
    assert kinds.index("region_update") < kinds.index("mapping")
    assert brain.designated == {
        "designated_inputs": ["id_In"],
        "designated_outputs": ["id_Out"],
    }
