# Changelog

All notable changes to omniteleop are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- **Homing did not wait for the torso.** Except with `ruckig` interpolation,
  `omni-robot` started the torso move and went straight on, so the arms were
  planned against the old torso pose and the e-stop at the end of homing could
  stop the torso part way. It now waits up to 15 s for the torso to arrive. If
  the torso does not get there, `omni-robot` stops it and exits with an error
  instead of carrying on.

## [0.5.3] - 2026-12-08

Changes since the v0.5.2 public release.

### Upgrade notes

- **The license is now Apache 2.0.** OmniTeleop was dual-licensed under
  AGPL-3.0 and a commercial license; it now uses the Apache License,
  Version 2.0, like the Dexmate SDK. See `LICENSE` and `NOTICE`.
- **Joy-Con recording uses new buttons.** Hold the left Joy-Con's capture
  button to start an episode and the right Joy-Con's home button to stop it
  (0.5 s each). The old L + R hold no longer does anything.
- **F5D6 hands no longer have a "home" pose button.** Capture and home now
  control recording. The `home` pose was identical to `open`, which is still
  on its own button, so no pose is lost. Delete any `home:` entries under
  `hands.<side>.poses` in your own configs.
- **Default rates went up.** All bundled configs now run input and command
  processing at 60 Hz (was 20 Hz) and record at 30 Hz (was 20 Hz). Custom
  configs keep whatever rates they set.
- **`sync_interval` was removed.** Nothing reads `input_handlers.vr.sync_interval`
  or `rates.sync_interval` any more (see Fixed). Leaving it in a config is
  harmless.
- **The recorder refuses partly-covered components.** If a recording
  component is on but the dexdata spec declares only some of its topics,
  recording now fails at startup instead of silently dropping the missing
  topics from every episode. Usually this means dexdata needs upgrading.
- **`teleop_mode` was removed.** The follower only ever ran the exoskeleton
  + Joy-Con stack (`'vr'` stopped it with an error), and VR runs in
  `omni-paddle`, so the setting chose nothing. A leftover `teleop_mode` in
  your own config is ignored with a warning.
- **Unused VR settings were removed.** `input_handlers.vr` now holds only
  what `omni-paddle` reads. `socket`, `device_type`, `tracking_space`,
  `position_offset`, `use_relative_control`, `stick_deadzone`, `base` and
  `torso` did nothing, and the old `button_timings` keys are replaced by the
  two below. Leaving any of them in a config is harmless.
- **VR paddle motion is scaled down.** In the bundled configs the robot hand
  now moves 0.8× the controller's translation and turns 0.6× its rotation.
  Set `position_scale` and `rotation_scale` to `1.0` under
  `input_handlers.vr` to get the old one-to-one mapping.

### Added

- **Guides with screenshots and button maps.** `guides/` explains the two
  ways to run OmniTeleop, the app and individual nodes, with annotated
  screenshots, node diagrams and sketches of the Joy-Con and VR controller
  buttons. The README links to them.
- **Paddle motion scaling.** `input_handlers.vr.position_scale` scales
  controller translation to robot hand translation. It was in the configs
  before but nothing read it. The new `input_handlers.vr.rotation_scale`
  scales the rotation angle about the same axis. Both apply to the paddle
  leader and can be overridden with `omni-paddle --position-scale` and
  `--rotation-scale`. Values below 1 make the robot move less than your hand.

- **VR paddle tuning in the config.** `input_handlers.vr.clutch_threshold`
  (how far the index trigger must be pressed to engage an arm, default 0.5),
  `gripper_rate` (hand speed in rad/s while A or B is held, default 0.8) and
  `button_timings.estop_hold_duration` / `combo_grace_period` (the
  double-thumbstick e-stop hold, defaults 1.0 s and 0.1 s) were hardcoded.
  The VR reader and intervention deployer now take their VR topic from
  `topics.vr_controllers` instead of a fixed `vr/controllers`.
- **Chassis recording.** Episodes from wheeled robots now include
  `/chassis/action/velocity`. It is on by
  default and switched off automatically for robots without a base (vega_1u).
  A chassis that was never commanded is recorded as a zero twist, so the
  channel is always present.
- **Recording warm-up.** Camera streams (head and wrist) and video encoders
  start up before the episode clock starts. Holding the record button also
  sends an `arm` message on `recorder/control`, so the cameras wake up during
  the hold.
- **Action timing and provenance.** Recorded actions carry the publisher's
  timestamp. Each saved episode gets an `action_source_stats.json` next to
  `episode.mcap`, which records, frame by frame, whether each action was a new
  command, a repeat of the previous one, or filled in because the component
  was never commanded.
- **Recorder rate report.** The end-of-episode summary gives the rate the
  loop actually achieved, measured between ticks, and names the slowest tick
  when it is more than twice the target period. The first tick's time is
  broken down by stream in the log.
- **`omniteleop/tools/check_av_sync.py`.** An offline tool that checks
  whether the action, state and video timestamps in a recorded episode line
  up. It reads only the timestamp index, so it is fast. Run
  `python -m omniteleop.tools.check_av_sync recordings/episode_XXXX`.
- **Torso pitch compensation in more places.** When
  `leader_arms.compensate_torso_pitch` is on, the startup home pose, the
  exo-to-robot alignment check that gates motion, and the app's ALIGN display
  now all account for torso lean, matching the live arm commands. Before
  this, a leaning torso could leave the alignment check, or the app, stuck on
  "Aligning".

### Changed

- The app has the 2026 Dexmate look: the new logo, a neutral grey palette,
  green start and launch buttons, black primary buttons, and status colors
  that follow the rebrand (success is mint, info blue, warning orange, error
  red). The old yellow is gone.
- The app's backend starts the recorder in Joy-Con mode instead of pedal
  mode.
- `vega_1p_gripper`: wrist wrench recording is off. This robot has no
  force-torque sensors, so these channels only ever held zeros.
- `vega_1u_gripper`: wrist camera recording is off, and the arms start in an
  L-shaped pose adjusted for torso pitch instead of all zeros.

### Fixed

- **`omni-*` commands ignored their flags.** Every console command started
  with its defaults whatever you passed: `omni-paddle --unlock-torso`,
  `omni-robot --publish-telemetry` and the rest did nothing, and `--help`
  started the node instead of printing help. They now parse the command
  line.
- **Choppy arm motion in VR teleoperation.** The paddle, VR reader and
  intervention-deployer leaders overwrote the IK's joint state with measured
  joint positions every 1–2 s during tracking. Measured positions lag the
  command, so each overwrite made the command jump backwards and the arms
  stop, reverse briefly and start again. The faster the operator moved, the
  worse it got. Joint feedback is now used only while no arm is being
  tracked.
- **Button combos fired repeatedly while held.** A held combo fired again
  every hold period: holding record started and then saved an episode, and
  holding e-stop toggled it back off. Each combo now fires once per press.
- **Long first frame in recordings.** The first frame no longer stalls for
  up to about 1.8 s while camera streams and video encoders start, so short
  episodes no longer show a gap at the start and a low average rate.
- **Wasted wrench reads.** Wrench sensors are no longer read on every tick
  when no wrench topic is being recorded.
- **Torso warnings filling the paddle leader log.** With the torso locked
  (the default unless you pass `--unlock-torso`), the paddle leader asked the
  motion planner for torso positions on every tick and logged "Torso joints
  are not active" and "All torso joints are locked" each time. It now leaves
  a locked torso alone.
