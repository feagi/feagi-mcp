# Changelog

All notable changes to FEAGI MCP will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-29

### Changed
- **hold_stimulus** / **schedule_stimulus** / **renew_stimulus** / **cancel_stimulus**: the MCP server sends the stimuli itself, one `manual_stimulation` call per burst; FEAGI's `stimulus_schedule` endpoints are not used. Stimuli end when the server stops, the brain is paused or replaced, or an area is deleted or resized. A repeat needs `repeat_bursts`; holds have no maximum length; `cancel_stimulus()` with no argument cancels all. Replies give `triggers` and `calls_sent` instead of burst numbers, and `schedule_stimulus` no longer takes `detail`.
- **check_live_state_drift**: no longer looks for leftover stimulus schedules.
- **monitor_activity** / **monitor_activity_batch**: work with FEAGI 0.1.3 by reading its firing history (a voxel counts once per burst).
- **download_genome**: FEAGI 0.1.3 sends the genome in its own file format, so the tool writes it to a `.genome` file (new `file_path` argument) and returns the path instead of JSON.
- **snapshot_genome** / **restore_genome_snapshot** / **load_genome_from_file**: keep and load the genome file as FEAGI sends it. Older JSON `.genome` files still load.

### Added
- **scripts/check_sdk_pin.py**: compares the `feagi-core` pin with the Python SDK version, from the checkout next to this one or from PyPI (`--pypi`). The tests run the first, the PyPI publish workflow the second.

### Changed
- **Dependencies**: pin `feagi-core==3.0.0` (Python SDK 3; FEAGI `0.1.3`, Brain Visualizer `3.0.0b1`, `feagi-python-ffi==0.1.0`). `feagi-rust-py-libs` is no longer installed.
- **get_genome_info**: reads the health check and the genome name; returns `loaded`, `status`, `genome_title`, `genome_name`, `cortical_area_count` and `simulation_timestep`.
- **inspect_memory_neuron**: takes `cortical_id` and `number` (and `page`) instead of `neuron_id`.
- **list_memory_neurons**: the `detail` argument is gone; a page holds at most 32 memories.
- **create_io_area_for_unit**: the reply has different keys; read the new area's id from `cortical_id`.
- **interpret_cortical_id**: a sensor or motor id is now read from the area, so it needs a running FEAGI.
- **add_mujoco_scene_object**: new `pallet_standard` argument, which needs a simulator controller that has pallets.

### Removed
- **compute_io_cortical_id**: FEAGI chooses the id; use `create_io_area_for_unit` and read it from the reply.

### Not working with FEAGI 0.1.3
These need something FEAGI 0.1.3 does not serve:
- Reading the downloaded genome: `get_connectivity`, `trace_signal_path`, and parts of `check_live_state_drift` and `validate_brain_region_hierarchy`.
- Synapses and neurons: `list_area_synapses`, `list_area_neuron_states`, `inspect_neuron_state_at`, `get_neuron_state_by_id`, `get_voxel_neurons`, `explain_motor_channel`, `lint_motor_channels`, `diagnose_mapping_plasticity`, `watch_mapping_weights`, and the voxel check in `validate_magnitude_passthrough`.
- Classifiers and memory: `create_classifier`, `update_classifier`, `inspect_classifier`, `decode_class_map`, `diagnose_memory_twin_mapping`, `delete_memory_neurons`.
- Connectome files: `download_connectome`, `upload_connectome`.
- Weight checks: `freeze_mapping_plasticity` still freezes, but returns `weights_preserved: null` because the weights can't be read.
- Engine and diagnostics: `record_aligned_trace`, `step_burst_engine`, `get_fire_queue_detailed`, `get_fire_ledger_areas_window_config`, `get_runtime_metrics`, `get_log_tail`, `get_last_failed_mutation`, `get_agent_liveness`, `get_motor_snapshot_last`, `measure_audio_io_disparity`, and `compare_device_registration_store` without `save_as` or `compare_to`.

## [0.1.17] - 2026-12-11

### Added
- **compare_device_registration_store**: `save_as` and `compare_to` compare the registered sensors and motors with a saved moment and return only what was added, removed or changed, matched by agent name, unit index and channel (list order and a new `agent_id` are not differences). The reply stays under 20 KB and counts what it leaves out; without the new arguments the tool is unchanged.
- **add_mujoco_scene_object** / **configure_mujoco_scene**: the `conveyor` shape (`length_mm`, `width_mm`, `height_from_floor_mm`, `position_mm` X/Y, `direction`, `speed_mm_s`) and the `feeder` item (`kind="feeder"`, `position_mm`, `interval_s`, `pool_size`, pooled object `shape`/`size_mm`/`mass_g`/`rgba`/`friction`). Fields and ranges mirror the simulator controller and are refused with a message naming the field; fields a kind does not use are refused. `shape`, `size_mm`, `position_mm` and `dynamic` are now optional arguments (checked per kind); plain-object documents are unchanged.

### Changed
- **Dependencies**: pin `feagi-core==2.6.29` (Python SDK; Brain Visualizer `2.16.0`, `feagi-rust-py-libs==0.0.134`).
- **get_agent_device_registrations**: the default reply is one entry per sensor or motor unit (number, name, coding, channel names and ranges), under 20 KB; `full=true` returns the raw record as before. One 31-channel agent's raw record was 24.9 KB.

### Fixed
- **configure_mujoco_scene** (`apply_scene_objects`): size padding is chosen per item kind and no longer assumes every item has a `size_mm` (a conveyor has none). Listing 50 feeders and conveyors is 13.0 KB.

## [0.1.16] - 2026-12-03

### Changed
- **Dependencies**: pin `feagi-core==2.6.28` (Python SDK; Brain Visualizer `2.14.7`, `feagi-rust-py-libs==0.0.133`).
- **get_region_circuit(compact)**: edges are summary rows (`src`, `dst`, `scope`, `synapses`) by default and paged (`limit`, `offset`; reply carries `edge_count`, `returned`, `limit`, `next_offset`; default 100 rows, 40 with rules). Rules appear with `include_rules=True` or when scoped to one `area`. Members are listed on the first page; synapse counts are read for the returned page only. A 30-area region came back as 31 KB, about half of it rule lists; the default reply is now about 12.5 KB.
- **list_area_synapses(view="edges")**: without `limit` a page is 58 edges (29 per side for `direction="both"`), derived from the 20 KB reply budget and a measured ~275 B per edge row. The reply carries `limit` and `next_offset`. Before, it returned every edge (198 synapses = 54.4 KB).

### Added
- **list_area_synapses**: `source_neuron_id` and `destination_area` filters (run before the summary or paging; the reply echoes `filters` and `unfiltered_synapse_count`). The summary caps `unique_weights` and `unique_postsynaptic_potentials` (evenly sampled, min and max kept) and reports `unique_weight_count` plus `unique_weights_truncated`. A 56 KB reply came from `view="edges"` with no `limit`, which returns every edge.
- **build_circuit_from_spec**: per-mapping `reset_weights` (default false, never implied by `replace`) resets a mapping's learned weights after its rules are written and read back; `created.weights` reports `reset` or `kept` for every replaced or flagged mapping.
- **record_spikes**: `start_at_burst` (absolute burst number of the first recorded burst); a start older than the Fire Ledger window, too far back to read, or never recorded for an area is refused with an error.
- **build_circuit_from_spec**: a `regions` list plus `links` builds several regions, their ports and phase gates, then the mappings between them, in one call.
- **schedule_stimulus**: `repeat_bursts` (bounded repeat) and `label`, both stored by FEAGI; a receipt that does not echo them cancels the schedule and errors.

### Fixed
- **record_spikes** / **get_spike_recording**: the default reply is per-area totals (spike count, active bursts, run-length stats count/min/median/p90/max, and with `modal_summary` the distinct-pattern count plus the top patterns with counts) and a `truncated` flag. `max_runs` caps only the inlined run lists; the stats cover every run. A reply that would pass the 20 KB assistant budget (a 10,000-burst, 7-area recording with `max_runs=500` was 285.5 KB) omits those lists and writes the full runs and patterns to `detail_path`, same as `run_stimulus_protocol`. `csv_path` still receives every spike.
- **schedule_stimulus**: the reply no longer includes FEAGI's per-entry `applied_potentials` echo (one float per entry; a long `steps_file` crossed the 20 KB assistant budget). Every requested entry potential is still checked. The default reply is counts (`entries`, `scheduled`, `verified`, `mismatched`), the burst range (`start_burst`, `end_burst`), and the first mismatches. `detail=True` writes the per-entry list and every mismatch to `detail_path`. `hold_stimulus` and `stimulate_area_batch` already return a fixed summary, not a per-entry list.
- **update_cortical_area**: `neuron_burst_engine_active` (the name area records return) is sent as `burst_engine_active`, the field the update API applies. The returned name was forwarded as-is; FEAGI ignored it and answered success. Other neuron parameters are already accepted under the returned name, so this one is mapped the same way. A non-boolean value, or both names with different values, is an error.
- **build_circuit_from_spec**: a morphology or connectivity parse error no longer aborts before ports are read, so a block that declared ports is not reported as having none. The error names the mapping that failed.
- **run_stimulus_protocol**: the default reply is a per-step, per-area summary under the 20 KB assistant budget. Per-burst rows are only with `compact=False`, and a reply over the budget is written to `detail_path` instead of being rejected. Stimulus timing is unchanged. The docstring states that posts are wall-clock and points to `schedule_stimulus` plus `record_spikes` for burst-exact trials.
- **schedule_stimulus**: an entry's own `potential` is now sent (it overrides the call-level `potential`, which stays the default for entries without one) and validated like the call-level value; before, the entry key was silently dropped. FEAGI echoes one `applied_potential` per schedule (the first entry's), so only that value is verified; the docstring and skill say so.

### Changed
- **hold_stimulus**: one server-side stimulus schedule (repeat every burst for `duration_s` as bursts); returns at once with the integer `hold_id` (the schedule id) and the burst window. `start_delay_s` (0 to 30 s) becomes the entry's `burst_offset`; a receipt whose `start_burst` is earlier than the burst counter plus the delay cancels the schedule and errors. Removed `background` and `verify`; no client-side posting. A receipt that does not echo the end and label (older FEAGI) cancels the schedule and errors.
- **get_stimulus_hold**: read-only (removed `cancel`); `hold_id` is an int; reports `active`, `finished` or `ended_early`.
- **cancel_stimulus** / **renew_stimulus**: by id or by label through FEAGI's endpoints. `renew_stimulus(seconds, schedule_id=None, label=None)`.

## [0.1.15] - 2026-11-27

### Changed
- **Dependencies**: pin `feagi-core==2.6.27` (Python SDK; Brain Visualizer `2.14.6`, `feagi-rust-py-libs==0.0.132`).

## [0.1.14] - 2026-11-24

### Changed
- **`set_mujoco_safety_boundary` renamed `set_safety_boundary`** (no alias). One safety boundary per experiment and robot, enforced by the real arm and every sim, stored with its `frame` (`embodiment_base` or `world`) and a `pain` flag (default on). New optional params `frame` and `pain` are passed through to the controller command. Users edit it in Studio under Embodiment settings > Safety boundary.
- **Dependencies**: pin `feagi-core==2.6.26`, the latest published Python SDK (Brain Visualizer `2.14.5`, `feagi-rust-py-libs==0.0.130`). `uv.lock` now resolves that pin; it had been left at `2.6.22`.

## [0.1.13] - 2026-11-21

### Changed
- **Dependencies**: pin `feagi-core==2.6.26` (Python SDK; Brain Visualizer `2.14.5`, `feagi-rust-py-libs==0.0.130`).

## [0.1.12] - 2026-11-20

### Changed
- **Dependencies**: pin `feagi-core==2.6.25` (Python SDK; Brain Visualizer `2.14.5`, `feagi-rust-py-libs==0.0.129`).

## [0.1.11] - 2026-11-20

### Changed
- **Dependencies**: pin `feagi-core==2.6.24` (Python SDK; Brain Visualizer `2.14.5`, `feagi-rust-py-libs==0.0.129`).

## [0.1.10] - 2026-11-16

### Changed
- **Dependencies**: pin `feagi-core==2.6.22` (Python SDK; Brain Visualizer `2.14.5`, `feagi-rust-py-libs==0.0.127`).

## [0.1.9] - 2026-11-12

### Changed
- **Dependencies**: pin `feagi-core==2.6.20` (Python SDK; Brain Visualizer `2.14.4`, `feagi-rust-py-libs==0.0.126`).

## [0.1.8] - 2026-11-12

### Added
- **record_spikes**: burst-exact firing of up to 16 areas from the Fire Ledger (`/v1/burst_engine/fire_history`); compact per-area summary, optional CSV.
- **hold_stimulus** / **get_stimulus_hold**: hold voxels firing on every burst (background option) with a ledger landing check.
- **build_circuit_from_spec**: region, areas, morphologies and mappings from one JSON spec with `port`, `onset_pulse`, `ring_cpg` and `servo_channel_two_rest` templates; dry run by default.
- **get_runtime_metrics(measure_s)**: `burst_timing` block naming the feagi-core gap (no burst duration or missed-burst counters) and a counter-vs-wall-clock rate measurement.
- **get_region_circuit(compact)** / **get_cortical_map_detailed(compact)**: names, dimensions, rules and synapse counts only.
- **validate_genome(file_path)**; **download_region_genome** keeps only referenced morphologies (`prune_morphologies`), including those of mappings entering the region, which are listed as `entering_mappings` because the core export cuts them.
- **explain_motor_channel** / **lint_motor_channels**: writers, decoded destination voxels, inhibitory inputs and (with `burst`) the recorded command of an OPU channel; lint warns with evidence.
- **convert_io_value** takes `fraction`; bins, fractions and physical values come from FEAGI's coder (`feagi_rust_py_libs >= 0.0.122`) and the channel's registered `physical_range`.

### Changed
- **send_motor_command** takes `fraction` or `value` (not `target_value`); `value` needs the registered `physical_range`, there is no 0-180 default, and the voxel is `[channel, 0, bin]`.
- **build_stance_relative_mapping** / `servo_channel_two_rest` read the OPU's registered coding; `z0_is_max` is removed.
- **Skill**: the behavior playbooks (standing, standing tests, training method, measured lessons, adaptive circuit patterns, worked genome designs) moved to Neurorobotics Studio (`behavior-playbooks` skill); the open `feagi` skill keeps a short standing summary in `genome-design.md`.
- **Development**: pre-commit now runs `mypy src/` on commit and `pytest` on push, matching CI; `mypy` pinned to `2.4.1` in the `dev` extra.

## [0.1.7] - 2026-11-09

### Changed
- **Dependencies**: pin `feagi-core==2.6.15` (Python SDK; Brain Visualizer `2.13.0`, `feagi-rust-py-libs==0.0.123`).

## [0.1.6] - 2026-11-06

### Changed
- **Dependencies**: pin `feagi-core==2.6.14` (Python SDK; Brain Visualizer `2.12.0`, `feagi-rust-py-libs==0.0.122`).

## [0.1.5] - 2026-11-02

### Changed
- **Dependencies**: pin `feagi-core==2.6.13` (Python SDK; Brain Visualizer `2.11.0`).

## [0.1.4] - 2026-10-28

### Changed
- **Dependencies**: pin `feagi-core==2.6.12` (Python SDK; pins `feagi-rust-py-libs==0.0.120` and Brain Visualizer `2.9.0`).

## [0.1.3] - 2026-10-27

### Changed
- **Dependencies**: pin `feagi-core==2.6.11` (Python SDK; pins `feagi-rust-py-libs==0.0.120` and Brain Visualizer `2.9.0`).

## [0.1.2] - 2026-10-26

### Changed
- **Dependencies**: pin `feagi-core==2.6.10` (Python SDK; pins `feagi-rust-py-libs==0.0.120` and Brain Visualizer `2.8.0`).

## [0.1.1] - 2026-10-22

### Changed
- **Dependencies**: pin `feagi-core==2.6.9` (Python SDK; pins `feagi-rust-py-libs==0.0.119` and Brain Visualizer `2.7.0`).

## [0.1.0] - 2026-10-22

### Changed
- **Dependencies**: pin `feagi-core==2.6.8` (Python SDK; pins `feagi-rust-py-libs==0.0.118` and Brain Visualizer `2.7.0`).

### Added
- **FEAGI agent skill** (`skills/feagi/`): a host-neutral Agent Skill that teaches agents
  FEAGI concepts and IDs, circuit naming and placement policy, reuse-first connectivity and
  the pattern language, memory/plasticity/modulators, value planes and classifiers,
  embodiment and MuJoCo scene tools, genome lifecycle, and debugging. Includes a generated
  index of all MCP tools (`scripts/generate_skill_tool_index.py`).
- **Claude Code plugin and marketplace** (`.claude-plugin/`): installs the skill and starts
  this server via `uvx feagi-mcp@<version>`.
- **`feagi_mcp.skill_bundle`**: skill location (`skill_dir()`) and tool categories. Wheels
  ship the skill as `feagi_mcp/skills/feagi` so other hosts can load it from an install.
- **`tests/test_skill_bundle.py`**: fails on a stale tool index, an uncategorized tool, a
  skill reference to a missing tool or parameter, broken links, vendor-specific wording, or
  plugin/package version drift.

## [0.0.21] - 2026-10-20

### Added
- **`get_region_circuit`**: one brain region as a circuit in one call: recursive
  members with names and roles, boundary inputs/outputs, `[src, dst]` edges split
  into internal/incoming/outgoing, and isolated areas. Replaces fetching the full
  `get_cortical_map_detailed` rule payload plus `get_brain_regions` and joining them
  by hand. Three public GETs run concurrently; the view is computed locally.

### Changed
- **Dependencies**: pin `feagi-core==2.2.6` (Python SDK; pins `feagi-rust-py-libs==0.0.117` and Brain Visualizer `2.6.9`).

## [0.0.20] - 2026-10-02

### Changed
- **Dependencies**: pin `feagi-core==2.2.4` (Python SDK; Brain Visualizer ≥2.6.3 via optional BV packages).

### Fixed
- **`create_cortical_area` MEMORY**: the custom-area endpoint ignores
  `cortical_type` and creates a custom area unless `sub_group_id` is
  `MEMORY`. MEMORY creates now send that field and reject a returned id
  whose first byte is not `m`.

### Added
- **Memory wiring and churn diagnostics** (`inspect_classifier`,
  `get_memory_area_runtime_config`): `episodic_upstream` / `scan_sources` per
  memory area, derived locally from the mapping table, plus lifetime
  `created_total` / `deleted_total` from one `health_check`. Findings
  `memory_no_episodic_upstream` (scan-only edge; kernel memory blocks scan) and
  `memory_neurons_expire_unmatched` (all created neurons died before LTM).
- **`get_connectivity_summary` `edge_morphologies`**: rows on a src->dst edge
  with more than one rule list every morphology on that edge.
- **`set_memory_mp_encoding`**: one-call MP encoding setter for memory areas.
  Sends `mp_learning_enabled` and `mp_change_mode` together so they cannot
  conflict, accepts only the quantization that matches the mode, rejects bad
  input before any request, and reads back `effective_mp_mode` (one PUT + one
  GET).
- **`get_memory_area_runtime_config` `mp_encoding`**: configured vs. effective
  MP mode (`pattern_only` / `mp_learning` / `mp_differential` / `mp_ratio`),
  `auto_disabled` when FEAGI dropped a change mode for temporal_depth < 2,
  `replay_enabled`, and the active quantization. Derived from the memory
  endpoint the tool already calls; no extra requests.
- **`update_cortical_area`** docs: memory `mp_change_mode`,
  `mp_delta_quantization`, `mp_ratio_quantization` keys.

## [0.0.18] - 2026-09-24

### Added
- **`get_mujoco_scene_config` / `configure_mujoco_scene` / `add_mujoco_scene_object` / `set_mujoco_safety_boundary`**: live MuJoCo scene settings through the controller control server. Uses optional `control_url` on the introspection descriptor. Positions are millimeters; dynamic object weight is `mass_g` in grams.
- **`diagnose_feagi_runtime`**: local-first stall diagnosis. Reads
  ``FEAGI_LOG_FILE`` (if set), the latest desktop ``feagi-core.log``, then
  ``neurorobotics-studio.log``. When those have no FEAGI markers and HTTP
  answers, classifies ``/v1/system/log_tail`` (no record dump). Always
  returns ``paths_checked``. Health probe uses ``FEAGI_PROBE_TIMEOUT_SECONDS``.
- **`inspect_classifier` `scan_blockers` / `scan_ready`**: ST/LT counts plus
  why episodic scan will not stamp the twin (`kernel_memory_no_ltm`,
  field/twin burst off). Do not use `diagnose_memory_twin_mapping` for this.
- **`list_classifiers` / `inspect_classifier`**: first-class genome classifier
  catalog and one-call assembly inspect (slots, twin, required mappings).
  Use these instead of walking `_kernel_mem` / `_twin` cortical-area names.
- **`get_sensor_snapshot_last` `summary_only`** (default True): drop per-voxel
  ``samples`` and return ``areas_summary`` with per-Z count/min/max/mean.
  Optional ``threshold`` adds ``count_gte_threshold`` per layer. Pass the IPU
  fire threshold; it is not hardcoded.
- **`get_voxel_neurons(view="summary")`**: source-Z histogram, unique source
  areas, and unique weights instead of a synapse-page dump.
- **Area name aliases**: ``vision`` / ``simple vision`` / ``camera`` match
  ``iimg`` / ``isvi`` / ``isvm`` / ``isig`` titles and subtypes.
- **`list_area_neuron_states`**: compact x/y/z + membrane + fire-count rows
  for one area, plus uniqueness stats. Prefer this over per-voxel
  ``inspect_neuron_state_at``.
- **`list_area_synapses(view="summary")`**: unique sources/targets, unique
  weights/PSP, and fan-in/fan-out. MCP tool default is summary so a 320-edge
  projector does not dump every synapse.
- **`get_sensor_snapshot_last` `encoded_potential_stats`**: unique P and
  `all_equal`. Analog window samples are not stored in FEAGI.
- **`compare_device_registration_store`**: compact session vs descriptor
  device-registration comparison (`GET /v1/agent/device_registration_store`).
  Use this when IPU areas (especially ``isvi`` / ``SegmentedVision``) return
  after a camera-mode change; auto-create prefers the descriptor store, which
  ``list_agent_capabilities_all`` does not show.
- **`get_log_tail(message_contains=...)`**: case-insensitive message filter,
  applied on FEAGI and again locally so agents do not ingest an unfiltered
  ring-buffer dump.
- **`get_motor_group_summary` / `explain_cortical_area_naming`**: compact
  motor-bundle titles, channel counts, and cortical-title provenance. Prefer
  these over `get_agent_device_registrations` (megabyte dumps on
  musculoskeletal agents).
- **`propose_connectivity_rule`**: local authoring judgment for morphologies.
  Returns a reuse-or-compact ``*`` / ``?`` / ``?+N`` plan. Sit/motor subsets
  require ``source_x_channels``. Z offsets toward a PositionalServo absolute
  OPU are rejected (``z=0`` is max command).
- **`list_io_areas_compact`**: one-fetch IPU/OPU inventory with locally decoded
  4-char subtype, dimensions, per-device dimensions, ``dev_count``, and a
  ``dimension_dev_count_mismatch`` flag. Prefer this over
  ``list_ipu_areas_with_metadata`` (which labels encoder types ``unknown`` and
  repeats long capability text per area).
- **Circuit naming policy**: `create_brain_region` rejects placeholder titles
  (Autogen Circuit, Untitled, generic container words).
  `create_cortical_area` (CUSTOM/MEMORY) and `clone_cortical_area` (when a
  parent is set) refuse those parents and require a function-based circuit
  title (Sit, Walk CPG, OR Gate).
- **Absolute pattern range ``N..M``**: source-side contiguous channels collapse
  to one ``["1..98", "*", "*"]`` row instead of one exact-X row per channel.
- **`get_morphology`**: fetch one rule via
  ``POST /v1/morphology/morphology_properties``. Compact rules include
  ``parameters`` by default. Enumerated dumps omit them unless
  ``include_parameters=True``; local ``judgment`` includes ``compact_form``
  when rows collapse to ``N..M``. Use this instead of ``list_morphologies``.
- **`update_morphology`**: ``PUT /v1/morphology/morphology`` with the same
  compactness gate as ``create_morphology``. Rebuilds mappings that use the
  rule.
- **`monitor_activity` / `monitor_activity_batch` ``summary_only``** (default
  True): drop ``spike_history`` and ``firing_statistics.active_neurons``. Set
  False only when a raw spike dump is required.

### Changed
- **`get_embodiment_status`**: when ``GET /v1/embodiment/status`` is missing,
  return live ``get_registered_agents`` plus ``list_io_areas_compact``
  (``status=live_registry``). No genome dump.
- **`get_agent_liveness`**: HTTP 404 reports ``missing_on_this_feagi`` and
  ``use_instead`` tools. It does not invent prune ages.
- **`get_area_parameters`** reads cortical-area properties instead of
  genome blueprint key suffixes (those produced stubs such as ``{i, t, f, b}``).
- **`get_cortical_mapping`** reads ``cortical_mapping_dst`` on the source
  area. Avoids ``mapping_properties`` HTTP 400 when ``plasticity_constant``
  is omitted on a non-plastic rule.
- **`create_morphology` / `build_reflex_mapping`** reject enumerated exact
  voxel dumps that share one offset, and reject high dest Z on PositionalServo
  absolute areas. ``recommend_connectivity_rules`` / ``describe_connectivity_rules``
  now attach ``pattern_language`` and a ``construction`` plan.
- **`list_cortical_areas` catalog rows** now include ``cortical_subtype``,
  ``cortical_dimensions_per_device``, and ``dev_count`` when the list payload
  has them.
- **`get_agent_device_registrations`** now reads the sibling
  ``device_registrations`` field on ``/v1/agent/capabilities/all``. Live FEAGI
  does not nest that blob under ``capabilities``, so musculoskeletal agents
  previously looked unregistered to MCP.
- **`get_agent_joint_map`** lists muscle/tendon ``PositionalServo`` channels
  that have an empty ``joint_name``. Identity comes from ``actuator_name`` /
  ``source_entity``, with ``channel_kind`` and ``channel_kind_counts``.
- **`interpret_cortical_id` / `compute_io_cortical_id` / `list_io_areas_compact`**:
  subunit is flag bits 4-7 of bytes 4-5 (0-15); unit index is little-endian
  u16 in bytes 6-7. Matches Rust ``CorticalID``. Live ``ungrouped-1``
  (``b3BzZREBAAA=``) decodes as subunit 1 / Incremental; live Positional
  Servo Speed (``b3BzZSEAAAA=``) decodes as subunit 2.
- **`send_motor_command`** matches ``actuator_name`` and ``source_entity``
  as well as ``joint_name``, and reports ambiguity instead of silently
  driving the first duplicate.

## [0.0.17] - 2026-09-22

### Changed
- **Dependencies**: pin `feagi-core==2.2.2` (Python SDK from PyPI; aligns with Brain Visualizer 2.5.1 and embodiment controllers).

## [0.0.16] - 2026-09-21

### Changed
- **Dependencies**: require `feagi-core>=2.2.0` (Python SDK from PyPI; aligns with Brain Visualizer 2.5.x).

## [0.0.15] - 2026-09-18

### Changed
- **Dependencies**: require `feagi-core>=2.1.56` (Python SDK from PyPI; pulls `feagi-rust-py-libs>=0.0.112`).

## [0.0.14] - 2026-09-12

### Added
- **`list_cortical_areas` / `list_cortical_area_names`**: optional `name_contains`,
  `cortical_id_contains`, `cortical_type`, and `limit` filters applied locally
  after one list fetch. `list_cortical_areas` returns compact catalog rows
  instead of full neuron-parameter records.

### Changed
- **Dependencies**: require `feagi-core>=2.1.51` (Python SDK from PyPI).

## [0.0.13] - 2026-09-06

### Added
- **`download_connectome`** / **`upload_connectome`**: MCP tools and `FeagiClient` methods for
  saving and restoring running NPU state via FEAGI connectome endpoints.
- **`list_memory_neurons`** / **`inspect_memory_neuron`**: Paginated memory-neuron listing and
  per-neuron lifecycle/synapse inspection.
- **`genome_artifact`**: Explicit encoding boundary for external `.genome` files (UTF-8 JSON
  codec); snapshot manager and upload paths use the shared artifact contract.

### Changed
- **Dependencies**: declare `feagi-core>=2.1.44` (Python SDK from PyPI).
- **Introspection discovery**: when `FEAGI_RUNTIME_ROOT` is set, search only that root
  (do not merge descriptors from `~/.feagi-staging` / `~/.feagi`).
- **Snapshots**: store standard genome artifacts in `<label>.genome` with snapshot metadata in
  `<label>.snapshot.json`.
- Release preparation: aligned package metadata and runtime version declarations to `0.0.13`
  across `pyproject.toml`, `src/feagi_mcp/__init__.py`, and `mcp-manifest.json`.

## [0.0.12] - 2026-09-02

### Changed
- Release preparation: aligned package metadata and runtime version declarations to `0.0.12`
  across `pyproject.toml`, `src/feagi_mcp/__init__.py`, and `mcp-manifest.json`.

## [0.0.11] - 2026-08-20

### Changed
- Release preparation: aligned package metadata and runtime version declarations to `0.0.11`
  across `pyproject.toml`, `src/feagi_mcp/__init__.py`, and `mcp-manifest.json`.

## [0.0.8] - 2026-08-05

### Added
- **`rename_morphology`**: MCP tool and `FeagiClient.rename_morphology` — rename custom
  connectivity rules via `PUT /v1/morphology/rename` with cortical mapping updates on the
  FEAGI server.

### Changed
- **Composer simulator packs**: HTTP clients follow redirects (308 from trailing-slash or
  host aliases) for list and bundle download requests.
- **Dependencies**: cap `mcp` at `<2.0.0` — MCP 2.x removes `mcp.server.fastmcp`, which
  this server still uses (CI/PyPI publish was resolving 2.0 and failing mypy/runtime).

## [0.0.7] - 2026-07-23

## [0.0.5] - 2026-06-17

### Added
- **`stimulate_area_batch`**: MCP tool and `FeagiClient.stimulate_area_batch` — fire many
  ``[x,y,z]`` voxels in one cortical area in a single ``manual_stimulation`` HTTP call
  (wraps existing `stimulate_areas`). Use for mirroring encoder patterns onto an OPU
  without one round trip per voxel.
- **`interpret_cortical_id`**: client-side decode of 8-byte cortical IDs (hex, byte 6/7 indices,
  mapping hints for BV unit_id, ROS deviceGroupId, Python motor XYZP). **`inspect_cortical_area`**
  now attaches ``cortical_id_interpretation`` on every response.
- **Composer shared simulator packs** (optional ``FEAGI_COMPOSER_BASE_URL``): tools
  ``composer_list_simulator_packs``, ``composer_get_simulator_pack_versions``,
  ``composer_get_simulator_pack_resolved``, ``composer_download_simulator_pack_bundle``;
  client module ``composer_simulator_packs.py`` and tests ``test_composer_simulator_packs.py``.

### Changed
- **`inspect_cortical_areas_minimal`**: includes optional `rate_modulated_leak` (homeostatic LIF leak) from the area record or `properties`; **`update_cortical_area`** / **FeagiClient** docstrings and **`docs/NEW_TOOLS.md`** document the same object shape and flat key `cx-hmlk-d`.
- **Documentation**: MCP tool and catalog text for **`GET /v1/cortical_area/voxel_neurons`** (`get_cortical_area_voxel_neurons`): when to use voxel/neuron inspection, incoming/outgoing synapses, and debugging; `list_brain_visualizer_operations`, `brain_visualizer_api`, `feagi_client.brain_visualizer_operation`, `README.md`, `docs/API_REFERENCE.md`, and `bv_operations` description.
- **Documentation**: Cortical area naming policy for MCP (no `Mcp` prefix; role/circuit-first names) in `docs/NEW_TOOLS.md` and tool/client docstrings.
- **`create_cortical_area`**: Added `brain_region_id` for CUSTOM/MEMORY areas (required by FEAGI `custom_cortical_area` API). The client returns a clear error if it is missing; may be supplied via `properties["brain_region_id"]` instead.
- **`create_cortical_area`**: For CUSTOM/MEMORY, MCP validates placement — anchors must be outside a **20-voxel** origin exclusion sphere (BV axis visibility) and **32 voxels** from existing area anchors (label overlap). Optional `skip_placement_validation=True` to bypass.

### Added (2026-03-30)
- **Semantic Metadata System**:
  - `area_metadata.py` - Comprehensive metadata for all cortical area types
  - `get_area_semantic_info` - Get detailed semantic info for any cortical area
  - `list_opu_areas_with_metadata` - List OPU areas with type, purpose, capabilities, devices
  - `list_ipu_areas_with_metadata` - List IPU areas with type, purpose, capabilities, devices
  - Enhanced `get_embodiment_status` to include semantic metadata in responses
- **Documentation**:
  - `docs/SEMANTIC_METADATA_ENHANCEMENT.md` - Complete enhancement guide
- **Test Coverage**:
  - `tests/test_area_metadata.py` - 6 new tests for metadata system
  - All metadata tests pass (6/6)

### Added (2026-03-29)
- **Agent Introspection Tools** (11 new tools total):
  - `get_agent_properties` - Get agent type, capabilities, version, connection info
  - `get_agent_device_registrations` - Inspect motor/sensor structure, group_ids, control modes
  - `list_opu_areas` - Filter only motor output areas
  - `list_ipu_areas` - Filter only sensory input areas
  - `get_registered_agents` - List all connected agents
- **Genome Editing Tools**:
  - `create_cortical_area` - Add OPU/IPU/CUSTOM/MEMORY areas programmatically
  - `update_cortical_area` - Modify cortical area properties
  - `delete_cortical_area` - Remove cortical areas
- **Connection Management Tools**:
  - `get_cortical_mapping` - Get connection configuration between two areas
  - `update_cortical_mapping` - Create/update connections with morphology rules
  - `delete_cortical_mapping` - Remove connections between areas
- **Documentation**:
  - `docs/NEW_TOOLS.md` - Comprehensive guide to new capabilities
  - `examples/fix_spot_walking_example.py` - Real-world usage example
- **Test Coverage**:
  - `tests/test_new_tools.py` - 11 new unit tests for all new tools
  - All tests pass (16/16)

### Changed
- Fixed unused argument warnings in `stimulate_area` (ruff ARG002)
- Formatted code with ruff for consistency

## [0.0.1] - 2026-03-31

### Added
- PyPI publication via GitHub Actions (`.github/workflows/publish_pypi_feagi_mcp.yml`), triggered when a **GitHub Release** is published (same pattern as `feagi-python-sdk`).
- Initial **0.0.1** release on PyPI.

### Changed
- **License**: Apache License 2.0 full text in `LICENSE`, aligned with `feagi-python-sdk`; `license-files` includes `LICENSE` in distributions.

## [Unreleased] (Previous)

### Added
- Initial MCP server implementation with FastMCP
- Core monitoring tools:
  - `monitor_activity` - Real-time neural activity observation
  - `get_connectivity` - Synaptic connection inspection
  - `trace_signal_path` - Multi-hop path tracing
  - `get_area_parameters` - Cortical area parameter retrieval
- Genome management tools:
  - `upload_genome` - Load neural architectures
  - `download_genome` - Retrieve current configuration
  - `validate_genome` - Pre-upload validation
  - `get_genome_info` - Metadata retrieval
- Embodiment tools:
  - `get_embodiment_status` - Controller connection status
  - `stimulate_area` - Direct neural stimulation
- Utility tools:
  - `health_check` - FEAGI connectivity verification
  - `list_cortical_areas` - Brain region enumeration
- Configuration management via environment variables
- Comprehensive documentation:
  - README with usage examples
  - API reference for all tools
  - Cursor integration guide
  - Circuit design templates
  - Development guide
  - Contributing guidelines
- Test suite with pytest
- Example scripts for circuit design workflows
- Type hints throughout for IDE support

### Known Limitations
- `monitor_activity` awaits FEAGI API implementation (returns placeholder)
- `stimulate_area` awaits FEAGI API implementation  
- `/v1/cortical_area/list` sometimes returns malformed JSON (fallback implemented)
- `/v1/embodiment/status` not yet available (fallback to genome analysis)

## Draft notes - 2026-03-29

Superseded by the published 0.0.1 release. This heading was 0.1.0 before that number was used.

### Added
- Initial release
- Core MCP server architecture
- FEAGI REST API client
- Basic tool set for observation and control
- Documentation and examples
