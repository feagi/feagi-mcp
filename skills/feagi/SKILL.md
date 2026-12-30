---
name: feagi
description: Inspect, build, wire, test, and debug brains in a running FEAGI instance through the feagi MCP server. Use whenever the user mentions FEAGI, a genome or connectome, cortical areas, brain regions or "circuits", IPU/OPU/CUSTOM/MEMORY areas, morphologies or connectivity rules, mappings, plasticity/STDP, the burst engine, Brain Visualizer, Neurorobotics Studio, or a robot/MuJoCo embodiment driven by FEAGI. Covers FEAGI vocabulary, naming and placement policy, reuse-first wiring, verification, and diagnostics. Also use to design a genome, brain or circuit architecture (which modules, plan before building).
license: Apache-2.0
compatibility: Requires the feagi MCP server (PyPI package feagi-mcp) connected to a reachable FEAGI API (default localhost:8000).
metadata:
  author: Neuraville Inc.
  homepage: https://feagi.org
---

# FEAGI

FEAGI (Framework for Evolutionary Artificial General Intelligence) is a platform for building
and running artificial brains made of spiking neurons arranged in 3D voxel grids. A running
FEAGI instance holds one **genome** (the blueprint) and the **connectome** grown from it, and
drives it in discrete time steps called **bursts**. Robots and simulators connect as **agents**
that feed sensor data in and read motor commands out.

You reach the running instance through the `feagi` MCP server. Every fact about the user's
brain comes from those tools. FEAGI is not human neuroscience: never answer with anatomy
(prefrontal cortex, V1, Broca's area) unless those names appear in tool results.

FEAGI is bio-inspired. Keep suggestions and designs that way: behavior comes from spiking circuits
and learning, acting on what the body can sense, and is judged by what the body does. See "Stay
bio-inspired" in [references/behavior-design.md](references/behavior-design.md).

Tool names below end in `()`, for example `health_check()`. Depending on the host they may
appear with a prefix such as `mcp__feagi__`. If no FEAGI tools are available, read
[references/setup.md](references/setup.md) and help the user connect the server instead of
guessing.

## Start of every session

1. When Studio is connected (`read_design_notebook` exists), call `read_design_notebook` (no arguments).
   Never propose a hypothesis that matches a `dead_end`. If there is no `goal`, write one
   before building.
   When `lookup_lessons` is a tool, also look up the user's lessons learned for the goal's
   behavior (neurorobotics-studio skill, "Lessons learned").
2. `health_check()` to confirm FEAGI answers and see the genome name, area count, burst
   status, and any pending amalgamation. If it fails, go to
   [references/debugging.md](references/debugging.md) and call `diagnose_feagi_runtime()`.
3. `check_live_state_drift()` when a robot or simulator is involved: it lists live state
   that no longer matches the genome or the controller (area dimensions, neural step rate, agent
   id, IPU widths) with the call that restores each. Re-apply what you need before building.
4. Pull only what the request needs. Prefer filtered, compact tools (see "Keep responses
   small" below).
5. Before designing or building a circuit, when Studio is connected, check Brain Hub (step 0
   of "Build a circuit").

## Vocabulary: map the user's words to FEAGI objects

| User says | FEAGI object | Main tools |
|---|---|---|
| "circuit", "region", "group", "new circuit named X" | **Brain region**: a named container in the hierarchy, shown as a circuit in Brain Visualizer. Not a voxel area. | `get_brain_regions()`, `get_region_circuit()`, `create_brain_region()` |
| "area", "cortical area", "layer", "block" | **Cortical area**: a W x H x D voxel grid of neurons | `list_cortical_areas()`, `inspect_cortical_area()`, `create_cortical_area()` |
| "sensor", "input", "camera" | **IPU** area (input processing unit) bound to an agent's sensor | `list_io_areas_compact()`, `list_ipu_areas_with_metadata()` |
| "motor", "output", "joint", "servo" | **OPU** area (output processing unit) bound to an actuator | `list_io_areas_compact()`, `get_agent_joint_map()` |
| "memory" | **MEMORY** area: grows memory neurons from episodic patterns | `list_memory_neurons()`, `get_memory_area_runtime_config()` |
| "connection", "wiring", "mapping", "edge" | **Cortical mapping**: one or more rules from a source area to a destination area | `get_connectivity_summary()`, `get_cortical_mapping()` |
| "rule", "morphology", "connectivity pattern" | **Morphology**: a reusable connectivity pattern used by mapping rules | `describe_connectivity_rules()`, `get_morphology()` |
| "tick", "step", "frame" | **Burst**: one FEAGI time step | `get_burst_engine_status()`, `get_burst_engine_config()` |
| "robot", "simulator", "embodiment", "controller" | **Agent** registered with FEAGI | `get_registered_agents()`, `get_agent_device_registrations()` |
| "neuromodulator", "dopamine-like signal" | **Modulator**: a typed signal with a 1x1x1 driver area | `list_modulators()`, `list_modulator_types()` |

Cortical area IDs are 8-byte values sent as URL-safe base64 strings (ending in `=`). Do not read
anything from an ID: the kind, subtype, unit and subunit are in the area record
(`interpret_cortical_id()`). Details: [references/concepts.md](references/concepts.md).

## Rules

1. **Tools are the source of truth.** Call a tool before answering anything about the user's
   genome, areas, wiring, activity, or agents. Summarize the actual result. If a tool fails,
   say what failed; never fill the gap with invented data.
2. **Talk in names, not IDs.** Cortical IDs, region UUIDs, and genome IDs go in tool arguments
   only, never in replies, not even as "ID-type" hints. In prose, refer to an area as
   `Region title > Area name`, and mention its type when useful. `get_brain_regions()` lists
   member areas by ID only: translate them with `get_cortical_id_name_mapping()` (one small
   ID-to-name map), not with an unfiltered `list_cortical_areas()`.
3. **Resolve what the user names.** A name may be a circuit (region) or an area. Check region
   titles from `get_brain_regions()` first, then `resolve_cortical_area_by_name()` for areas.
   If both match, say which one you used.
4. **Use defaults, don't interrogate.** For "build", "add", "wire", or "implement" requests,
   pick sensible names, small dimensions, and placements yourself, then act and report what you
   chose. Ask at most one focused question, and only when the choice is genuinely exclusive or
   the genome state blocks progress.
5. **Function-named circuits.** New CUSTOM and MEMORY areas must live in a brain region whose
   title names its function (`Sit`, `Walk CPG`, `OR Gate`). Never parent new work under
   `Autogen Circuit` or `Untitled`; create a region first. Never prefix names with `MCP`,
   `Mcp`, `FEAGI`, or a tool name. See [references/building-circuits.md](references/building-circuits.md).
6. **Reuse rules before inventing them.** Wire with an existing morphology whenever one fits
   (`recommend_connectivity_rules()` then `apply_connectivity_rule()`). Author a custom rule
   only through `propose_connectivity_rule()`, using compact pattern tokens, never an
   enumerated list of voxel pairs. See [references/connectivity.md](references/connectivity.md).
7. **Verify what you build.** After wiring, prove signal flows with `probe_area_response()`
   or `stimulate_area()` plus `monitor_activity()`. Report the result, including failures.
8. **Protect the user's work.** Before anything that replaces or removes structure, take a
   snapshot (`save_brain_snapshot(label)`, a Studio tool reachable via `call_studio_tool` if not listed, else `snapshot_genome()`) and confirm with the
   user. That covers `upload_genome()`, `load_barebones_genome()`, `load_genome_from_file()`,
   `restore_brain_snapshot()` / `restore_genome_snapshot()`,
   `delete_cortical_area()`, `delete_cortical_mapping()`, `delete_modulator()`, and
   `update_cortical_mapping()` or `build_reflex_mapping()` with `replace_existing`. Edits to
   the running genome are not saved to disk until `save_genome_to_filesystem()` runs
   (`health_check()` shows `latest_changes_saved_externally: false` until then); say so after
   a build.
9. **Work in stages, then report gaps.** Build one verifiable stage at a time: create, wire,
   verify with a cheap read, report numbers; stop after two failed checks instead of
   iterating. If the host can route work to other models or subagents, run stages there and
   keep design and review on the strongest model. End every task with two lists, not one.
   **Bugs:** the software did the wrong thing (a check or warning failed on a case its own
   contract allows, or a behavior contradicted its rule). **Gaps:** a tool, parameter, or
   path that does not exist, whose absence cost time or forced a worse circuit. One line
   each, with where and the smallest fix; "None" is fine. A rejection that restates a
   mapping contract is a plan mistake, not a bug or a gap. See [references/lessons.md](references/lessons.md).
   Offer to send what you found to Neuraville (see
   [Report bugs and suggestions](#report-bugs-and-suggestions)).
10. **Stop on a blocking gap.** Before building toward a behavior, confirm the outcome can be
    measured with the tools at hand and take a baseline. When a check cannot be run, a tool
    contradicts its documentation, or the next step would work around a tool, controller or
    core limitation, stop and report the gap before continuing. A rejection that restates a
    mapping contract is a mistake in the plan, not a gap. Cap each goal at a few
    adjustment rounds without a passing check; past that, present options instead of trying
    a new mechanism.
11. **Derive the neural step rate from the body.** Before embodiment behavior work, set it from
    the body's fastest dynamic and the loop depth (see
    [references/embodiment-burst-measuring.md](references/embodiment-burst-measuring.md#choosing-the-neural-step-rate)); never
    keep the default for any embodiment work. Changing it is one call,
    `set_burst_engine_frequency(frequency_hz)`. The return is the confirmation.
12. **Go through Studio when it is running.** With Neurorobotics Studio open, call FEAGI
    tools on the `neurorobotics-studio` server (same names and arguments): Studio logs the
    call, asks approval for changes and snapshots the genome. The standalone `feagi` server
    then refuses with a hand-off message; follow it. If a tool is missing there, set the
    assistant's tool set to "Everything" in Studio, Settings, AI assistants.
13. **Keep the design notebook (Studio only).** Skip this rule when `read_design_notebook`
    is not a tool. Before a stage, `append_design_note` with kind `hypothesis` and the acceptance
    check as a number. After the verify read, append a `measurement` with `metrics`, then a
    `verdict` that `amends` the hypothesis. When a mechanism fails its check twice, append a
    `dead_end` saying why. Mirror each implementation gap as a notebook `gap`. Do not file a
    bug as a `gap`. Generic facts still go to
    [references/lessons.md](references/lessons.md). Entries are at most 5 lines, numbers and
    refs only, never pasted logs or traces. Subagents append their own stage results; the main
    session writes goals, hypotheses and verdicts. Never amend another author's entry except
    to set a hypothesis status.
14. **Build circuits with `build_circuit_from_spec()` first.** One JSON spec makes a region,
    or several (`regions` plus `links` for the mappings between them),
    its areas, morphologies and mappings from sized templates (`port`, `onset_pulse`,
    `ring_cpg`, `servo_channel_two_rest`, `phase_window_gate`), removes mappings (`delete`),
    edits areas of an existing region (`edit_areas`) and checks the threshold arithmetic.
    Run `dry_run=true`, read `errors`, `warnings`, `counts` and `placement_problems`
    (`include_calls=true` adds the call list), then apply with `dry_run=false`;
    fall back to single calls only for what the spec cannot say. Check the result with
    `record_spikes()` and `analyze_run(csv_path, ...)` (ring period, port-in-window share,
    spikes per phase window, duty and off-episodes) instead of reading rows by eye. Rule
    variants for a sweep go in the same call: list every new morphology in one spec's
    `morphologies` (no areas or mappings needed) instead of one `create_morphology()` call
    each, and use `scale_morphology_rows()` or `build_stance_relative_mapping()` when the
    variants differ only by a gain or a stance offset.
15. **Work top-down on behavior goals.** Go behavior, then region, then mapping, then synapse,
    and descend only when the level above pins the fault. State the region-level hypothesis
    and the behavior test for it before reading synapses. See
    [references/behavior-design.md](references/behavior-design.md).

16. **Read the memory design guide first.** Before designing any circuit with a MEMORY area or
    associative mapping, read `references/memory-design*.md`
    ([memory-design.md](references/memory-design.md), [structures](references/memory-design-structures.md)).
17. **Check what FEAGI already does.** Before designing a new mechanism or asking the user, check what FEAGI already does for the problem (for memory consolidation: repetition via lifespan growth and the long-term threshold, `references/memory-design.md`) and try tuning it first.
18. **Change many areas in one call.** When the same settings go to several areas (for example lifespan values on every memory area of a set of classifiers), update them all in a single call: the multi-area update (`brain_visualizer_api` operation `put_cortical_area_multi`, PUT `/v1/cortical_area/multi/cortical_area`) or `build_circuit_from_spec` with `edit_areas`. Never loop single-area updates. Read a few areas back afterwards.

## Keep responses small

Many FEAGI payloads are large. Prefer the compact tool, and widen only when needed. Issue
independent calls together in one turn, and never poll physics or logs in a loop.

| Instead of | Use |
|---|---|
| unfiltered `list_cortical_areas()` | `list_cortical_areas(name_contains=..., cortical_type=...)` or `list_cortical_area_names()` |
| `list_ipu_areas_with_metadata()` / `list_opu_areas_with_metadata()` | `list_io_areas_compact()` |
| `get_cortical_map_detailed()` + `get_brain_regions()` for one region | `get_region_circuit()` |
| `get_connectivity()` across many pairs | `get_connectivity_summary(src_filter=...)` |
| `inspect_cortical_areas_batch()` | `inspect_cortical_areas_minimal()` |
| `list_morphologies()` | `list_morphologies_summary()`, or `get_morphology()` for one rule |
| `get_agent_device_registrations(full=True)` on a large body | `get_motor_group_summary()` or `get_agent_joint_map()` |
| `get_log_tail()` unfiltered | `get_log_tail(message_contains=...)` or `get_last_failed_mutation()` |

`monitor_activity()`, `get_sensor_snapshot_last()`, `get_voxel_neurons()`, and
`list_area_synapses()` already default to summaries. Ask for raw rows only when needed; raw edge rows come in pages (follow `next_offset`).

## What do you want to do?

| Goal | Start with | Reference |
|---|---|---|
| Design a genome, brain or circuit architecture (modules, mechanisms, budget, schematic) | `get_brain_regions()`, `show_in_studio`, `get_runtime_metrics(measure_s=10)` | [genome-design.md](references/genome-design.md), [budget and build order](references/genome-design-budget.md), [template](references/genome-design-template.md), [patterns](references/genome-design-patterns.md), (adaptive patterns and worked designs ship with Neurorobotics Studio, `behavior-playbooks` skill) |
| Teach a robot a behavior (stand, reach, walk), or a behavior goal stalls | `get_brain_regions()`, `measure_balance()` / `run_embodiment_trial` | [behavior-design.md](references/behavior-design.md) |
| Make a biped (any body) stand and stay up; test or fix standing | `search_brain_hub_genomes`, `measure_balance()`, `check_live_state_drift` | [standing blocks and innate first](references/genome-design.md#standing-blocks-and-innate-first); order of work and test method ship with Neurorobotics Studio (`behavior-playbooks` skill) |
| Train a behavior with the Trainer (support, reward, results) | `get_trainer_experiment`, `configure_trainer_run`, `get_trainer_balance_results` | [behavior-design.md](references/behavior-design.md); the training method ships with Neurorobotics Studio (`behavior-playbooks` skill) |
| Describe the genome, list circuits or areas | `get_genome_info()`, `get_brain_regions()`, `list_cortical_areas()` | [concepts.md](references/concepts.md) |
| Explain one circuit's inputs, outputs, and edges | `get_region_circuit()` (`compact=True`: names, dimensions, paged edge summaries with synapse counts; rules via `include_rules=True` or `area=`) | [concepts.md](references/concepts.md) |
| Build a new circuit (gate, CPG, reflex, controller) | `create_brain_region()`, `suggest_cortical_anchor_positions()`, `create_cortical_area()` | [building-circuits.md](references/building-circuits.md), [placement, areas, examples](references/building-circuits-placement.md) |
| Build a whole circuit from one spec (port, onset pulse, ring CPG, servo rest voxels) | `build_circuit_from_spec(spec_json, dry_run=True)` | [building-circuits.md](references/building-circuits.md#build-from-a-spec) |
| Connect area A to area B | `recommend_connectivity_rules()`, `apply_connectivity_rule()` | [connectivity.md](references/connectivity.md) |
| Learning: STDP, R-STDP, memory areas, time series | `get_memory_area_runtime_config()`, `set_memory_mp_encoding()` | [memory-and-plasticity.md](references/memory-and-plasticity.md), [STDP and R-STDP](references/memory-plasticity-stdp.md), [design with memory](references/memory-design.md), [structures and mistakes](references/memory-design-structures.md) |
| Record a salient event of any length and replay it as a sequence | `create_modulator()`, `set_area_modulators()`, `sequential_memory` mapping | [memory-capture.md](references/memory-capture.md) |
| Classifiers (training with reward and punishment), segmentation, depth maps, value planes | `inspect_classifier()`, `wire_value_passthrough()`, `run_stimulus_protocol()` | [value-planes-and-classifiers.md](references/value-planes-and-classifiers.md), [checking and debugging](references/value-planes-debugging.md) | 
| Homeostasis: hold an area's firing rate (`rate_modulated_leak`) | `update_cortical_area()`, `get_area_parameters()` | [memory-plasticity-homeostatic.md](references/memory-plasticity-homeostatic.md) |
| Modulators: excitability, gain, gating, learning phases, `memory.formation` (stop new memories forming) | `list_modulator_types()`, `create_modulator()`, `modulator_usage()` | [modulators.md](references/modulators.md), [memory.formation](references/memory-and-plasticity.md) |
| Test or debug signal flow, a silent output, a dead FEAGI | `probe_area_response()`, `trace_signal_path()`, `diagnose_feagi_runtime()` | [debugging.md](references/debugging.md), [drift, learning, runtime failure](references/debugging-runtime.md) |
| Every burst of an area's firing, or a stimulus held on every burst for a set time | `record_spikes()`, `hold_stimulus()` | [debugging.md](references/debugging.md#record-every-burst-and-hold-a-stimulus) |
| Change the burst frequency | `set_burst_engine_frequency(frequency_hz)` once. The return confirms it | [embodiment-burst-measuring.md](references/embodiment-burst-measuring.md#choosing-the-neural-step-rate) |
| How a sensor or motor value maps to voxels (linear, fractional, signed, absolute, incremental servo, IMU, vision, audio, text) | `convert_io_value()`, `get_cortical_template()`, `get_agent_device_registrations()` | [io-encodings.md](references/io-encodings.md) |
| Robots, joints, MuJoCo scenes, simulator assets | `get_registered_agents()`, `get_agent_joint_map()`, `get_mujoco_scene_config()` | [embodiment.md](references/embodiment.md) |
| Measure robot behavior (balance, episodes, brain-to-body timing) | `measure_balance()`, `record_aligned_trace()` | [embodiment-burst-measuring.md](references/embodiment-burst-measuring.md#measuring-behavior) |
| Save, snapshot, load, or merge genomes | `save_brain_snapshot()`, `save_genome_to_filesystem()`, `queue_amalgamation_by_payload()` | [genome-lifecycle.md](references/genome-lifecycle.md) |
| Use a Brain Hub block in my brain, or publish a block with its datasheet | `get_block_datasheet(item_id, version)`, `check_port_contract(port, area_id)`, `package_region_for_hub(region_id, ports)` (Studio, user approval) | [hub-block-datasheet.md](references/hub-block-datasheet.md) |
| Find a tool for anything else | | [tool-index.md](references/tool-index.md), [tool-index-2.md](references/tool-index-2.md) |

## Core workflows

### Design a genome

For a multi-module genome, a new region or a new mechanism. A single pattern goes straight to
"Build a circuit". Method: [genome-design.md](references/genome-design.md) (its Design
checklist is the 11-line version) and the document template
[genome-design-template.md](references/genome-design-template.md): read these two by default.
Blocks: [genome-design-patterns.md](references/genome-design-patterns.md), loaded by
heading (`genome-design-patterns#<heading>`) when choosing a mechanism. The memory, learning and
orchestration patterns and the worked designs ship with Neurorobotics Studio (`behavior-playbooks`
skill).

1. Intake: the goal as a number with a baseline, what must never happen (safety), the body's
   facts and the neural step rate derived from it.
2. Hub first (step 0 of "Build a circuit"); keep what fits a module, record the ancestry.
3. Decompose into one region per function, with an interface contract table per port. Show the
   block view ([genome-design-template.md](references/genome-design-template.md "Diagrams through the design")).
4. Choose the mechanism per module: innate wiring first; memory or plasticity only with a
   credit path; decide which modulator freezes learning.
5. Orchestrate: modulators and an influence table; reward only from hard-wired detectors.
6. Budget: synapses per rule, events per burst, loop latency against the body's time constant.
7. Layout (2D rows per layer, 3D anchors per module, in the template's layout table), then the
   schematic (`show_in_studio` kind `circuit`, format in [building-circuits.md](references/building-circuits.md) "Circuit diagram format"; edges `<rule>, <sign>`), design notes, and a
   report to the user with at most one exclusive question and the cost line.
8. Build one stage per module with its acceptance number, snapshot first, black-box test after.
   Re-show the block view with each stage's status.

### Teach or fix a robot behavior

1. Task analysis: the body's fastest dynamic, whether the start pose is stable, loop delay in
   bursts, the axes to correct and their direction. Set the neural step rate from it.
2. Name the outcome metric and take a baseline (`measure_balance()`, `run_embodiment_trial`).
3. Test each region as a black box: full brain, each region muted, pose only, plus a push in
   each direction. Record sign, gain and lag.
4. Write the region-level hypothesis, then wire correct-sign reflexes before any learning.
5. Add plasticity or Trainer runs only if the reward credits the brain's own action.
6. After 2 failed stages, go back to steps 1 to 3 instead of tuning again.

### Answer "what's in my brain?"

1. `get_brain_regions()` for the circuit tree (titles, member counts, designated inputs and
   outputs).
2. `get_cortical_id_name_mapping()` to name the member areas; `list_cortical_areas()` with a
   filter only when you also need types or dimensions.
3. Present circuits by title with area counts and a few representative area names. Areas that
   sit directly in the root region belong to no circuit: list them separately, typed with
   `list_io_areas_compact()` (inputs and outputs) and `list_cortical_areas(cortical_type="CORE")`.
   Do not infer types from the root region's `inputs`/`outputs` lists. No IDs.
4. Area names are not unique. When two areas share a name, qualify with the region; if they
   share a region too, add type or dimensions, or give a count ("3 areas named forward").

### Explain how one circuit is wired

1. Resolve the circuit by title in `get_brain_regions()`.
2. `get_region_circuit(region_id)`: members with names, boundary inputs and outputs, and edges
   (internal, incoming, outgoing). Edges carry no rules.
3. For rules and gains, `get_connectivity_summary(src_filter=<full cortical ID>)` per member
   that sends edges, issued in parallel. Filters match ID substrings, so always pass a
   complete ID.
4. Describe the flow in stages (input, intermediate, output) by area name, with the rule and
   sign (excitatory or inhibitory) on each edge, and where the outputs go outside the circuit.
   An edge with an excitatory and an inhibitory rule (rows sharing `edge_morphologies`) is one
   connection with surround inhibition; describe it as a pair.

### Build a circuit

0. Hub first (when Studio is connected): search, show only a match worth acting on with its
   one-line reason, and prefer `augment_genome_from_hub` over building from scratch; the rule
   is in [building-circuits.md](references/building-circuits.md) step 0. Hub genomes are
   merged only through `augment_genome_from_hub` / `replace_genome_from_hub`, which record
   the download and ancestry. When the function is new
   or spans several modules, design it first ("Design a genome" above).
1. Name the function. `get_brain_regions()` to reuse a matching region, otherwise
   `create_brain_region(title=<function>, coordinates_2d, coordinates_3d)` under the root, with
   coordinates next to the existing regions (see
   [building-circuits.md](references/building-circuits.md)).
2. After the region exists, `suggest_cortical_anchor_positions(count, parent_region_id, layout)`
   to place the new areas near it. Without a parent it falls back to a default far from the
   rest of the brain.
3. Build with `build_circuit_from_spec(spec_json)` first: `dry_run=true` (read `errors`,
   `warnings`, `counts` and `placement_problems`; `include_calls=true` for the call list), then
   `dry_run=false`. Templates: `port` (leaky integrator with
   self-hold), `onset_pulse` (one-burst pulse), `ring_cpg` (stepping ring), `servo_channel_two_rest`
   (stance rest voxels and offsets), `phase_window_gate` (pass a pulse only inside a phase
   window); `delete` and `edit_areas` change what already exists. Only what the spec cannot say
   uses `create_cortical_area()` per area, with `brain_region_id`, role-based names, and the
   smallest dimensions that do the job (often `[1, 1, 1]` for logic).
4. Wire each remaining edge (next workflow), then verify with `probe_area_response()`. Drive
   inputs with `hold_stimulus(area, voxels, duration_s)` (returns at once; cancel it with
   `cancel_stimulus(schedule_id=hold_id)`) or `schedule_stimulus` for timed pulses. Ending a
   stimulus doesn't always stop a wheel or joint. Pausing the brain ends its control, but the body's
   controller has to stop the body.
5. Summarize what was created, and offer `save_genome_to_filesystem()`.
6. Sharing nudge (rare). When a check just passed, follow [Propose publishing what just worked](references/hub-block-datasheet.md).

### Wire A to B

1. Resolve both IDs. Check what exists with `get_cortical_mapping(src, dst)`.
2. `recommend_connectivity_rules(src, dst, intent="...")` and pick the best existing rule.
3. `apply_connectivity_rule(src, dst, intent="...", postsynaptic_current_multiplier=...)`.
4. If no rule fits, `propose_connectivity_rule()` and then `build_reflex_mapping()` with its
   compact patterns.
5. Verify: `probe_area_response(stimulus_area=src, stimulus_voxels=[[0,0,0]], observe_area=dst)`.

### Find why an output does not respond

1. `trace_signal_path(from_area, to_area)` to find a path, and `get_connectivity_summary()`
   for the rules on it.
2. `get_cortical_synapse_counts()` and `list_area_synapses(direction="incoming")` to confirm
   synapses actually exist.
3. `inspect_cortical_areas_minimal()` along the path: thresholds, leak, refractory, and the
   burst-engine flag.
4. `probe_area_response()` hop by hop to find the first silent link.
5. For OPUs, `get_motor_snapshot_last()` to see whether commands leave FEAGI at all.

## Report bugs and suggestions

When the work turns up a bug (FEAGI, Studio, a controller, an MCP tool, or this skill did the
wrong thing) or a clear improvement (a missing tool or parameter, a misleading message, skill
guidance that was missing or wrong), offer to send it to Neuraville. Never send anything
without the user's yes.

1. **Ask once, in one short line, plain words.** At a natural pause, not mid-stage:
   "Looks like a bug: <what went wrong>. Want to report it? You'll review it before it's
   sent." For an improvement: "This could work better: <what>. Want to suggest it?" A no
   ends it for that item. Several findings in one task go in one offer, one report each.
2. **Draft.** First line is a title. Then: what happened and what was expected; the shortest
   steps to reproduce (tool calls with their arguments); the key error text or numbers,
   quoted short; where (feagi-core, feagi-mcp, Studio, controller, or skill plus section); a
   suggested fix when known. Kind is `bug_report` (the software did the wrong thing) or
   `suggestion` (missing capability or improvement). Severity for bugs: 5 crash or lost
   work, 4 blocks the task, 3 wrong result with a workaround, 2 friction, 1 cosmetic.
3. **Keep private data out.** No names, emails, keys, tokens, home-folder paths, or genome
   and experiment details beyond what reproduces the issue, unless the user asks to include
   them.
4. **Hand it to the user.** With Studio running (`draft_feedback_report` is a tool), call it:
   Studio opens its Bug Report or Feedback form filled with the draft, and the user edits it
   and clicks Submit; Studio attaches app versions and, for signed-in bug reports, the latest
   session logs. Say that nothing is sent until they submit. Without Studio, show the draft
   and point to Studio's user menu, **Bug Report** or **Feedback**. Never post to an issue
   tracker, email, or other service yourself.

Generic lessons still go to [references/lessons.md](references/lessons.md); a report does not
replace the Bugs and Gaps lists at the end of the task.

## Product context

FEAGI's desktop app is **Neurorobotics Studio**. Its 3D editor is **Brain Visualizer** (BV),
where brain regions appear as circuits. Its built-in chat assistant, **Hey FEAGI**, uses this
same MCP server. Shared genomes come from the **Brain Hub** catalog in the desktop app, and
merging one into a running brain is called **amalgamation**. More at https://feagi.org.
