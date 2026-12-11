# Testing and debugging

Part 1 of 2: verifying connections, watching activity, finding silence. Live state drift, learning, FEAGI failures, silent-versus-active runs, gotchas: [debugging-runtime.md](debugging-runtime.md).

## Contents

- Verify a new connection
- Watch activity
- Record every burst and hold a stimulus
- Look inside areas and neurons
- Find a broken path
- Common causes of silence

## Verify a new connection

`probe_area_response(stimulus_area, stimulus_voxels, observe_area, settle_ms, observe_window_ms)`
force-fires voxels in one area and reports whether another area fired more afterward
(`responded`, plus before and after counters). It needs no robot. Run it after every wiring
step, hop by hop for multi-stage circuits, and report the result.

For manual tests:

- `stimulate_area()` / `stimulate_area_batch()` fire one area for one burst by default;
  `bursts=N` (or `duration_ms`) holds the stimulus for N consecutive bursts. Separate calls
  run one after another, never together.
- A forced fire is a probe: it bypasses threshold and refractory, and a neuron that already
  fired naturally in that burst keeps its own potential. `potential=` sets the membrane
  potential the forced neurons fire with (default is the server's); mechanisms that read firing
  potential see it, and outputs that read strength clamp or scale it. A FEAGI too old to apply
  it makes the call error rather than fire at the default.
- To present several areas together (sample + label, two inputs of a gate) for a few seconds, use `run_stimulus_protocol(steps, record_areas)`: one request per post carries all stimuli. Its posts are wall-clock, not burst-exact: at high burst rates they land on only some bursts (measured once at 200 Hz: about one burst in three), a step's length counts posts rather than bursts, and a call stops at its wall-clock timeout. The default reply is per-step, per-area counts; `compact=False` asks for per-burst rows, written to `detail_path` when that reply would be too large. Stimulus and record areas may be names or ids; an unknown name or a stimulus that matches no voxel is an error. Run one protocol call at a time.
- For timed trials (exact burst lengths, many trials, or longer than a few seconds) use `schedule_stimulus(steps_file=..., repeat_period_bursts=..., label=...)`: it fires inside the burst loop on exact bursts, with one call for the whole trial set, and pair it with `record_spikes()` for per-burst data ([embodiment-burst-measuring.md](embodiment-burst-measuring.md)). For a long hold use `hold_stimulus()`. `potential=` is the call-level default for every entry; an entry may carry its own `potential` that overrides it. When FEAGI echoes `applied_potentials`, every entry that requested a potential is checked against it. The reply is a summary: counts (`entries`, `scheduled`, `verified`, `mismatched`), the burst range (`start_burst`, `end_burst`), and the first mismatches. It does not include the per-entry list. `detail=True` writes that list to `detail_path`.
- `monitor_activity(area_id, duration_ms)` or `monitor_activity_batch(area_ids, ...)` then
  shows counts and rates.

The burst engine must be running for anything to propagate: check
`get_burst_engine_status()`.

## Watch activity

| Need | Tool |
|---|---|
| Firing counts and rates over a window | `monitor_activity()`, `monitor_activity_batch()` (summaries by default) |
| Which neurons fired last burst, per area | `get_fire_queue_detailed()` |
| What sensors delivered last burst | `get_sensor_snapshot_last(cortical_id=..., threshold=...)` |
| What motors received last burst | `get_motor_snapshot_last(cortical_id=...)` |
| Burst rate, counter, run state | `get_burst_engine_config()`, `get_burst_counter()`, `get_burst_engine_status()` |
| System-wide counters | `get_runtime_metrics()`, `health_check()` |
| Every burst of up to 64 areas, totals (runs in `detail_path` if large) | `record_spikes()` |
| A stimulus held on every burst for a set time (returns at once) | `hold_stimulus()` |
| Firing summary of a short stimulus sequence (wall-clock posts; per-burst rows on request) | `run_stimulus_protocol()` |
| Burst-exact timed trials, many trials or long runs | `schedule_stimulus()` + `record_spikes()` |

`get_fire_queue_detailed()` returns `timestep` (the burst the sample belongs to) and
`current_burst`. `monitor_activity()` polls about every 50 ms, counts each burst once and
reports `bursts_unsampled`; above 20 Hz it misses bursts (about one burst in five is seen at
200 Hz, as with `get_fire_queue_detailed()`), so use `record_spikes()` when every burst matters.

`monitor_activity()` rates are sampled over the window, not counted per burst. A rate near
half the burst frequency on a one-neuron loop does not mean the neuron fires every other
burst; a `block_to_block` self-mapping with delay 1 fires every burst. For per-burst cadence,
read `get_fire_queue_detailed()` on consecutive bursts or use `probe_area_response()`.

Burst control: `control_burst_engine(action)` with `start`, `resume`, `pause`, or `stop`;
`pause_burst_engine()` and `resume_burst_engine()` hold and release; `step_burst_engine(n)` runs n bursts while held;
`set_burst_engine_frequency(frequency_hz)` is the whole rate change. The return confirms
the setpoint. Do not open the source tree or sample the burst counter unless the user asks
whether the engine is keeping that period. Pausing affects every connected robot, so say
so before you do it.

## Record every burst and hold a stimulus

`record_spikes(areas, bursts=200, csv_path=None)` reads FEAGI's Fire Ledger
(`/v1/burst_engine/fire_history`): one frame per burst per area, silent bursts included. The
reply is per-area totals, never rows: `total_spikes`, active bursts (`fired_bursts`),
`fire_fraction`, `run_lengths` (count, min, median, p90, max of every fire run), and
`top_voxels`. `max_runs` (default 20) caps inlined run intervals only; the stats cover every
run. Over 20 KB the lists are omitted, `truncated` is set, and full runs and patterns go to
`detail_path` (same as `run_stimulus_protocol`). Spikes go to `csv_path`. Up to 64 areas and
20000 bursts. A call longer than about 50 s is refused; use `background=True` and
`get_spike_recording(recording_id)` for the same summary once `state` is `done`
(`cancel=True` returns what was recorded).

`hold_stimulus(area, voxels, duration_s, start_delay_s=0)` starts one stimulus schedule inside FEAGI's burst loop
and returns at once with `hold_id` (the integer schedule id), the inclusive burst window
`start_burst`..`end_burst`, `bursts` and `label`. FEAGI fires the voxels on every burst of the
window and ends the hold itself; nothing runs in the MCP server, so a trace or `record_spikes`
can run beside it. The hold starts on the next burst, or `start_delay_s` seconds later (>= 0, rounded up to
whole bursts; `start_delay_bursts` in the reply); a receipt that starts it earlier than the
delay allows cancels it and errors. Trust it by reading the firing over `start_burst`..`end_burst` with `record_spikes`. `get_stimulus_hold(hold_id)` is
read-only: `active`, `finished` or `ended_early` (cancelled, or FEAGI cleared its schedules on a
genome load or engine stop). If FEAGI does not echo the requested end and label (an older build),
the schedule is cancelled and the call errors. A hold lasts at most 600 s per call; extend it with
`renew_stimulus(seconds, schedule_id=hold_id)`. Stop it with `cancel_stimulus(schedule_id=hold_id)`.
For pulses on exact bursts use `schedule_stimulus(entries=[{burst_offset, stimuli}])`
(`repeat_period_bursts` repeats them, `repeat_bursts` bounds the repeat, `get_stimulus_schedule()`
lists active ones). Give holds and schedules of one set a common `label` (FEAGI stores it):
`cancel_stimulus(label=...)` stops them all and `renew_stimulus(seconds, label=...)` extends the
bounded ones. `record_spikes(modal_summary=True)` adds `distinct_patterns`, the top patterns
with counts, and empty-run length stats. Full pattern lists are in `detail_path` when
`truncated` is set. Summarize a recorded CSV with `analyze_run`.

Recipe, a held stimulus and its response in one window:

1. `hold_stimulus(area, voxels, duration_s=10, start_delay_s=1)`.
2. `record_spikes([stimulated_area, response_areas...], bursts=<covers 12 s>)` in the same turn.
3. Read `fire_fraction` and `first_fire_burst` of the response areas against the hold's
   `start_burst`; the stimulated area's own `fire_fraction` over the window shows the hold landed.

`record_spikes` uses a per-area ledger subscription and releases it when done (a second user in
the same server process keeps it alive). A subscription also lapses on its own after five minutes
without a read.

## Look inside areas and neurons

- Area parameters: `get_area_parameters()`, `inspect_cortical_areas_minimal()`, or the full
  record with `inspect_cortical_area()`.
- Neuron states across an area: `list_area_neuron_states(area_id)` (position, membrane
  potential, fire count).
- One voxel: `inspect_neuron_state_at(cortical_id, x, y, z)`, or
  `get_voxel_neurons(cortical_id, x, y, z)` for neurons with summarized synapses
  (`view="edges"` and `synapse_page` for raw pages).
- One neuron by stable id: `get_neuron_state_by_id()`.
- Realized synapses: `list_area_synapses(cortical_area_id, direction="incoming" | "outgoing" | "both")`
  and `get_cortical_synapse_counts()`.

## Find a broken path

1. `trace_signal_path(from_area, to_area, max_hops)`: is there any path?
2. `get_connectivity_summary(src_filter=...)`: which rules sit on each hop?
3. `get_cortical_synapse_counts()` per hop: did the rules produce synapses?
4. `inspect_cortical_areas_minimal()` along the path: threshold, leak, refractory, burst
   engine flag.
5. `probe_area_response()` hop by hop until one stays silent. Fix that hop, then re-probe the
   whole path.
6. For a robot output, `get_motor_snapshot_last(cortical_id=<OPU>)`: if FEAGI emits commands
   but the robot does not move, the problem is on the embodiment side (see
   [embodiment.md](embodiment.md)).

## Common causes of silence

| Symptom | Likely cause | Check or fix |
|---|---|---|
| Destination never fires | Rule exists but no synapses (dimension mismatch, source filter matches nothing) | `get_cortical_synapse_counts()`; rules that need same dimensions (`block_to_block`, `lateral_*`, `transpose_*`) |
| Destination never fires | PSC too low for the threshold, or threshold too high | Raise `postsynaptic_current_multiplier` or lower the threshold |
| Area never fires at all | Burst engine flag off for the area | `inspect_cortical_areas_minimal()` |
| Output saturates or loses magnitude | `mp_driven_psp` off, fan-out, threshold, or accumulation | `validate_magnitude_passthrough()` |
| Activity dies after one hop | Refractory or leak too strong, or single-burst stimulus | Lengthen `duration_ms`, adjust leak |
| Runaway firing | Excitatory loop without inhibition, excitability too high | Add inhibition (negative PSC), raise threshold, add leak |
| Hidden area drifts to runaway or silence while weights learn | No rate regulation | `rate_modulated_leak` (memory-and-plasticity.md); it cannot stop single-burst threshold crossings |
| CPG does not oscillate | Leak or PSC too low | Raise leak or self-mapping PSC |
| CPG oscillates too fast | Leak too high | Lower leak |
| Servo barely moves | Drive mapped to high Z on a positional servo | Map to the bins `convert_io_value` shows as the high command (see [connectivity.md](connectivity.md)) |
| Memory area stays empty | No `episodic_memory` upstream, or area is CUSTOM (`c` ID) | `get_memory_area_runtime_config()` |
| Learning does nothing | Plasticity off, window too short, or no co-activation | `diagnose_mapping_plasticity()` |
| Classifier does not stamp output | Scan blockers | `inspect_classifier()` |
