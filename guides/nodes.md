# Run OmniTeleop with individual nodes

Every part of OmniTeleop is a command you can run in its own terminal. This
is what [the app](app.md) does for you; doing it by hand gives you every
flag, lets you put leaders on another computer, and is easy to script.

## 1. Before you start

```bash
pip install -e .            # from the repository root
pip install -e ".[data]"    # MCAP recording
pip install -e ".[vr]"      # VR (needs dexstream)
```

Set these in **every** terminal:

```bash
export ROBOT_CONFIG=vega_1p_gripper                            # your robot's config
export ZENOH_CONFIG=~/.dexmate/comm/zenoh/<certificate>.dzcfg  # how to reach it
export ROBOT_NAME=<robot name>                                 # if you have several
dextop topic list                                              # should list the robot's topics
```

Configs live in `src/omniteleop/configs/`, one per robot: `vega_1`,
`vega_1p`, `vega_1u`, each with a `_gripper` or `_f5d6` hand variant.

Every command prints its options with `--help`.

## 2. Exoskeleton + Joy-Cons

<p align="center"><img src="images/nodes-exoskeleton.svg" alt="Exoskeleton node graph" width="900"></p>

```bash
omni-robot      # 1  follower: drives the robot
omni-cmd        # 2  follower: safety checks, Joy-Con modes
omni-arm        # 3  leader: exoskeleton arms (USB)
omni-joycon     # 4  leader: Joy-Cons (Bluetooth)
```

If `omni-arm` reports `Failed to open port`, your user can't open the
exoskeleton's USB adapter yet (`ls /dev/ttyUSB*` shows its name):

```bash
sudo chmod 666 /dev/ttyUSB0        # until the adapter is unplugged
sudo usermod -aG dialout $USER     # or once for good, then log out and back in
```

Move your arms to the robot's pose: `omni-cmd` waits until they match
before anything moves. Then:

<p align="center"><img src="images/joycon-buttons.svg" alt="Joy-Con buttons" width="900"></p>
<p align="center"><img src="images/joycon-modes.svg" alt="Joy-Con modes" width="900"></p>

## 3. VR

<p align="center"><img src="images/nodes-vr.svg" alt="VR node graph" width="900"></p>

```bash
omni-robot      # 1  follower: drives the robot
omni-paddle     # 2  leader: VR controllers, IK, hands
```

Start `omni-robot` first: `omni-paddle` waits up to 10 s for the robot's
joint feedback.

<p align="center"><img src="images/vr-buttons.svg" alt="VR controller buttons" width="900"></p>

Useful `omni-paddle` flags:

| Flag | Effect |
|---|---|
| `--visualize` | 3D viewer of the IK. Without `omni-robot`, nothing moves: a sim-only run. |
| `--unlock-torso` | Let the IK use the torso too. |
| `--position-scale 0.8` / `--rotation-scale 0.6` | How far the robot moves for your hand's motion (defaults come from the config). |

## 4. Record

**Exoskeleton (Joy-Cons):** hold **Capture** to start, **Home** to save.

```bash
omni-mcap-recorder
```

**VR (no Joy-Cons):** type `s` start · `e` end and save · `d` discard · `q` quit.

```bash
omni-mcap-recorder --record-mode keyboard
```

Episodes are saved under `~/recordings/`. Use `omni-recorder` instead of
`omni-mcap-recorder` for the MDP (pickle) format. What gets recorded is set
in the config's `recorder:` section.

## 5. Replay and inspect

```bash
python -m omniteleop.record.replay_record --episode-path ~/recordings/episode_XXXX
python -m omniteleop.tools.check_av_sync ~/recordings/episode_XXXX   # timing check
```

Keep `omni-robot` running and stop the leaders and `omni-cmd`: the replay
sends the recorded commands to `omni-robot` in their place. It waits for you
to press **Enter** before the robot moves.

## 6. Watch the joints live

```bash
omni-robot --publish-telemetry     # instead of plain omni-robot
omni-telemetry                     # opens the Rerun viewer
```

## Command reference

| Command | Role | Handy flags |
|---|---|---|
| `omni-robot` | Follower: drives the robot | `--publish-telemetry`, `--namespace` |
| `omni-cmd` | Follower (exoskeleton): safety, collisions, Joy-Con modes | `--visualize`, `--lock-hand-collision-avoidance` |
| `omni-arm` | Leader: exoskeleton arms | `--com-port`, `--publish-rate` |
| `omni-joycon` | Leader: Joy-Cons | `--deadzone`, `--backend` |
| `omni-paddle` | Leader: VR controllers | `--visualize`, `--unlock-torso`, `--position-scale`, `--rotation-scale` |
| `omni-mcap-recorder` | Records MCAP episodes | `--record-mode` (`joycon`, `keyboard`, `pedal`) |
| `omni-recorder` | Records MDP episodes | `--record-mode` (`joycon`, `keyboard`, `pedal`) |
| `omni-telemetry` | Rerun telemetry viewer | `--telemetry-topic` |

Every node accepts `--namespace`, to run several robots on one network;
all but `omni-telemetry` accept `--debug` for verbose logs.
