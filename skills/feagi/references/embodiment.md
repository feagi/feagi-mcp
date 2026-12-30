# Robots, simulators, and embodiment

Part 1 of 2: agents, joints, simulator ground truth, scene settings, asset packs. Neural step rate, measuring behavior, death and falls: [embodiment-burst-measuring.md](embodiment-burst-measuring.md).

## Contents

- Agents and device registrations
- Robots without built-in support
- Driving joints
- Matching the genome to the robot
- Simulator ground truth
- Force sensing (Force Sensor input)
- MuJoCo scene settings
- Simulator asset packs

## Agents and device registrations

A robot or simulator connects to FEAGI as an **agent** and registers its devices: sensors
become IPU areas and actuators become OPU areas, grouped by `group_id` (unit index).

| Need | Tool |
|---|---|
| Which agents are connected | `get_registered_agents()`, `get_agent_liveness()` |
| Controllers running on this machine (MuJoCo, xArm, ROS 2) | `list_controller_bridges()`, `get_embodiment_status()` |
| One agent's details | `get_agent_properties(agent_id)` |
| Motor groups at a glance | `get_motor_group_summary()` |
| Joint or actuator to OPU mapping, with ranges | `get_agent_joint_map(agent_id)` |
| Every sensor and motor unit | `get_agent_device_registrations(agent_id)` (`full=True`: raw, large) |
| How agents connect (ZMQ/WebSocket endpoints) | `get_agent_connection_endpoints()` |

## Robots without built-in support

When the user's robot (or sensor, or simulator) has no built-in integration in Neurorobotics
Studio, suggest writing a controller with the FEAGI Python SDK instead of a workaround:

- SDK: `pip install feagi` (source: https://github.com/feagi/feagi). A controller registers
  the robot's sensors and actuators as an agent; they then appear as IPU and OPU areas like
  any built-in embodiment.
- Sample controllers: https://github.com/feagi/embodiment-controllers. Start from
  `embodiments/template/`, or from the closest vendor folder under `embodiments/`
  (micro:bit, ESP32, Arduino, Raspberry Pi, Petoi, and others).
- Other FEAGI repositories (SDKs for other languages, tools): https://github.com/feagi.

Once the controller connects, check it with `get_registered_agents()` and
`get_agent_device_registrations(agent_id)` before wiring the brain.

## Driving joints

`send_motor_command(agent_id, joint_name, fraction=... | value=...)` moves one joint. Pass
exactly one of `fraction` (0..1, always accepted) or `value` (physical units; the channel must
register a `physical_range`, otherwise the call is an error and there is no default range).
It looks up the OPU, asks FEAGI's coder for the bin that decodes to the target, and fires that
voxel. Read the bin, fraction and physical range of any channel with `convert_io_value`. Prerequisites: the controller bridge is running, the agent is registered, and the burst
engine is running. Get joint names and ranges from `get_agent_joint_map()` first.

To learn which OPU column moves a sensor in which direction before wiring a reflex, use
`auto_polarity_probe(opu_id, sensor_id)`; add `include_mujoco_physics=True` to compare with
simulator ground truth.

## Matching the genome to the robot

When a robot does not respond, check that the genome's OPUs are the ones the agent reads:

1. `get_registered_agents()` for the agent id.
2. `get_motor_group_summary()` or `get_agent_joint_map()` for group ids and control modes.
3. `list_io_areas_compact()` for the OPUs the genome has, with `dev_count` and mismatches.
4. `explain_cortical_area_naming()` for any OPU whose title is unclear.
5. Missing OPU: `create_io_area_for_unit()` with the right subtype and `unit_index`, then
   wire it.
6. Verify with `get_motor_snapshot_last(cortical_id=...)` and watch the robot.

## Simulator ground truth

- Check the experiment first: `get_experiment_status()`, or `_experiment` on the physics,
  motor and bridge tools. When `state` is `stopped`, the controller keeps serving the last
  frame, so a constant `time` means the experiment is stopped, not that the simulator froze.
  Ask the user to run the experiment before testing behavior on the robot.
- `embodiment_discover_introspection_endpoint()` finds a controller's introspection URL.
- `embodiment_get_physics_state()` reads actuator controls and joint positions from the
  simulator.
- `embodiment_set_joint_state(joint_qpos=..., joint_qvel=...)` places joints directly (for
  example to tilt a pendulum before a test).
- `embodiment_reset_episode(keyframe=None)` resets to a named keyframe or the model default and
  starts a new episode (use it before polarity probes when the robot is down).
- `embodiment_reset_simulation_time_stats()` resets the simulation-speed benchmark.

MuJoCo motor OPU depth (z neurons per channel, default 20) is set by the controller at registration from the mapping JSON's optional `motor_z_resolution` (2 to 1024); the controller can override it per experiment with `motor_z_resolution` in `--startup-overrides-json` (the `[MOTOR_Z]` log line names the source; sensor depth has no override yet).

Registration never resizes an existing motor or sensor area, in either direction: a declared-vs-live size mismatch on any axis leaves the area untouched, and a missing area is created at the declared size. HTTP registration (`POST /v1/agent/register`, `/v1/agent/device_registrations`) returns 409 `registration_depth_conflict` with the area diff list; the ZMQ path used by controllers registers successfully and only logs a warning, so the controller is not told. The experiment's brain owns the depth. Studio checks `GET /v1/agent/registration_diff` after every controller launch (conflict = `live_dimensions` present and different from `declared_dimensions`) and shows a card: built-for depth (recommended; the experiment genome OPU `block_boundaries` z), keep the brain's depth, the robot's declared depth, or Stop. Any resize deletes that area's neurons and learned synapses; keeping the live depth loses nothing. The choice can be remembered per experiment. An MCP-started launch fails with an error naming each area and its depths: ask the user which to use, never choose for them (a resize is user-approved destruction of neurons). To resize by hand: `PUT /v1/cortical_area/cortical_area` with `dimensions`, `cortical_dimensions_per_device`, `dev_count`.

After a `motor_z_resolution` change, rebuild every z pattern that feeds a servo OPU angle-preserving: a source z maps to `z * (N_new - 1) / (N_old - 1)` (rounded), and trim the stance bin by `atan(dx / h)` expressed in bins of the new resolution (`dx` the horizontal offset, `h` the height of the link). Rewrite the patterns (`build_circuit_from_spec` with `delete`, or `servo_channel_two_rest` with the new `depth`) rather than leaving the old z values, which now mean other angles.

How servo, motor and sensor channels decode (absolute, incremental and speed areas, the mean of active z, held targets): [io-encodings.md](io-encodings.md).

## Force sensing (Force Sensor input)

Actuator, torque and contact force arrive on the generic **Force Sensor** input (unit `frc`), not
MiscData. One signed value in [-1, 1] per channel; one channel per sensor axis in the MuJoCo
controller. The sign follows the sensor's frame or actuator direction; probe it. Layout and decode:
[io-encodings.md](io-encodings.md). `sensory_hold_last_frame` defaults on (signed percentage
type), so a missed controller frame re-injects the last one for one burst; confirm it survives a
Stop/Start. A genome that wired these sensors through MiscData must be rewired to the Force area.

Normalization (MuJoCo controller, read from code): `raw / cutoff`, clamped to [-1, 1]. Cutoff
precedence per sensor: mapping `sensor_cutoffs` entry, then the MJCF `<sensor cutoff>`, then an
adaptive running max of |raw| when neither is declared. Declare a cutoff for reproducible runs.

Measured once on one pack at 200 Hz, before the move (derive your own):

- The old MiscData force frame arrived on about 86% of bursts: controller loop and burst clock are
  independent. Rare 2- and 4-burst gaps remain; values with |v| <= 0.0001 are dropped by the
  encoder. Re-measure on Force.
- Neurons that fired read 0 in `neuron_state` (the membrane resets on fire), so sample
  potentials just before the fire or count spikes instead.
- On a small biped the knee separated a loaded foot from a lifted one better than the ankle.

## MuJoCo scene settings

These change the **running** MuJoCo simulation, the same settings as the desktop MuJoCo
Settings dialog. They are not cortical areas and not asset-pack XML.

- Read first: `get_mujoco_scene_config()`.
- **Safety box**: `set_safety_boundary(enabled, workspace_min_mm, workspace_max_mm, frame, pain)`.
  Corners are millimeters `[x, y, z]`. With no numbers given, choose a box and say so.
- **Add an object**: `add_mujoco_scene_object(object_id, shape, size_mm, position_mm, dynamic, mass_g, friction)`.
  Millimeters; `size_mm` is `[radius]` (sphere), `[radius, half_length]` (capsule) or three
  half-extents (box). Weight: `dynamic=True` plus `mass_g` (grams). `friction` is
  `[sliding, torsional, rolling]`. Other objects stay. Ids: `a-z0-9_`, start with a letter.
- **Conveyor** (`shape="conveyor"`): a moving belt surface that carries objects by friction.
  Fields: `length_mm`, `width_mm`, `height_from_floor_mm`, `position_mm` `[x, y]`,
  `direction` (`+x`/`-x`/`+y`/`-y`), `speed_mm_s`; no `size_mm`/`dynamic`.
- **Feeder** (`kind="feeder"`): a release point that drops pooled objects one per `interval_s`
  (`pool_size` of them, then it stops). Fields: `position_mm` `[x, y, z]`, `interval_s`,
  `pool_size` and the object's `shape`, `size_mm`, `mass_g`, `rgba`, `friction`.
  Independent; chained only by placement. Task-environment experiments refuse scene items.
- **Cameras, IMU/motors, environment feedback, body attachments**: read the config, then
  `configure_mujoco_scene(action, body)` with a full replacement document (`apply_*` actions
  replace the whole list). Body-mounted cameras use `offset_mm` in the body frame so the
  camera sits outside the mesh. Attaching MJCF (for example a hand) through `xml_mounts`
  needs a choice from the user first: `io_mode=full` (motors and sensors, needs a restart so
  FEAGI creates areas, a stable `device_id`, and a `feagi_group` above the host's limb count)
  or `io_mode=geometry` (mesh only).
- `configure_mujoco_scene(action="save_mujoco_general", ...)` with `controllerLoopRateHz`
  sets how often the embodiment reads sensors and applies commands on the **next** launch. It
  does not change the physics timestep or the neural step rate.
- Saved MuJoCo scene settings are per robot (embodiment) within an experiment: settings saved
  for one robot do not apply to another robot in the same experiment.
- A missing control URL: ask the user to restart the MuJoCo controller. Never invent MJCF.
- With Environment Feedback on, the simulator controller fires its Shock input when it rejects
  a move at the safety box. Wire that Shock through the body adapter to a `bump` port, so
  exploring circuits back off instead of repeating rejected moves. Check the platform controller
  for an equivalent before relying on it on a real body (unverified).

## Simulator asset packs

The Composer catalog lists shared simulator asset packs (props, scenes). Listing needs
`FEAGI_COMPOSER_BASE_URL` set for the MCP server.

- "What assets can I add?": `composer_list_simulator_packs(engine="mujoco")` first. Present
  each pack by title with one plain sentence from its description; skip raw IDs and versions
  unless the user needs them. Never invent packs.
- Details: `composer_get_simulator_pack_versions(pack_id)`,
  `composer_get_simulator_pack_resolved(pack_id, semver)`.
- Install: `composer_download_simulator_pack_bundle(output_directory, pack_id, semver)` next
  to the scene XML, add an MJCF `<include file="..."/>`, and restart the MuJoCo controller.
  Packs are not hot-spawned into a running viewer; primitives from
  `add_mujoco_scene_object()` are.
