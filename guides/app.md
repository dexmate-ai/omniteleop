# Run OmniTeleop with the app

The app is a web page that starts, watches and stops every node for you. Use
it to teleoperate, record episodes and replay them.

> Screens on this page use demo data.

<p align="center"><img src="images/app-overview.png" alt="The app while teleoperating" width="900"></p>

| | |
|---|---|
| **1** E-Stop | Stops the robot at once. The button turns into **Clear E-Stop**. |
| **2** Status | What is running, what is enabled, and which robot parts are live. |
| **3** Start / Stop | Start opens the launch form; Stop shuts every node down. |
| **4** Recording | Label the episode, then Start, Save or Discard. |
| **5** Cameras | Live head and wrist cameras while teleop runs. |

<p><img src="images/app-header.png" alt="Header buttons" width="230"></p>

**1** backend connected (green) · **2** dark mode · **3** settings (backend
URL, for a browser on another computer) · **4** Doctor (recovery actions) ·
**5** process logs

---

## 1. Before you start

- Install: `pip install -e .` from the repository root. For MCAP recording
  add `pip install -e ".[data]"`; for VR add `pip install -e ".[vr]"`.
- The robot is on, on the same network, and reachable:
  `dextop topic list` shows its topics.
- Your Zenoh certificate is in `~/.dexmate/comm/zenoh/` (the app finds it).
- Plug in what your leader needs:

| Leader | You need |
|---|---|
| **Exoskeleton** | Exoskeleton on USB, two Joy-Cons paired over Bluetooth |
| **VR** | Quest 3 streaming its controllers (`dexstream`) |
| **VR — sim only** | Quest 3 only. No robot needed. |

On Linux the exoskeleton's USB port may need permission first, or `omni-arm`
fails with `Failed to open port`: run `sudo chmod 666 /dev/ttyUSB0` (until
the adapter is unplugged), or `sudo usermod -aG dialout $USER` once and log
out and back in.

## 2. Start the app

```bash
./src/omniteleop/app/launch.sh
```

Open **http://localhost:5006**. The dot in the header turns green when the
page reaches the app.

## 3. Launch teleop

Press **Start** and fill in the form:

<p align="center"><img src="images/app-launch.png" alt="Launch form" width="360"></p>

1. **ROBOT_CONFIG**: your robot's config, for example `vega_1p_gripper`
   (one file per robot in `src/omniteleop/configs/`). Always fill it in:
   left empty it reuses the last launch's value, or `vega_1p_gripper`.
   `ROBOT_NAME` and `ZENOH_CONFIG` are found automatically when empty.
2. **Leader Mode**: Exoskeleton, VR, or VR — sim only.
3. **Enable recording** to start a recorder too.
4. **Recording format**: MCAP (recommended) or MDP.
5. **Launch**.

Then watch the badge in the Status card:

<p align="center"><img src="images/app-states.svg" alt="Status badge stages" width="900"></p>

With the exoskeleton, **Aligning** waits until your arms match the robot's
pose, so the robot never jumps to meet you.

## 4. Drive the robot

**Exoskeleton:** the robot's arms follow yours. The Joy-Cons do the rest:

<p align="center"><img src="images/joycon-buttons.svg" alt="Joy-Con buttons" width="900"></p>
<p align="center"><img src="images/joycon-modes.svg" alt="Joy-Con modes" width="900"></p>

**VR:** squeeze a trigger and that arm follows your hand.

<p align="center"><img src="images/vr-buttons.svg" alt="VR controller buttons" width="900"></p>

In VR mode the Observations card shows the commands the IK sends next to the
robot's joints:

<p align="center"><img src="images/app-vr.png" alt="VR commands and robot joints" width="360"></p>

## 5. Record episodes

<p align="center"><img src="images/app-recording.png" alt="Recording" width="360"></p>

1. The badge reads **Recording** while an episode runs.
2. The episode name. Files go to `~/recordings/`.
3. **Annotator**, **Task label** and **Task description** are saved with
   the episode. Fill them in before you start; they lock while recording.
4. **Start**, then **Save** to keep the episode or **Discard** to drop it.

With the exoskeleton you can stay hands-on: **hold Capture** (left Joy-Con)
to start and **hold Home** (right Joy-Con) to save.

## 6. Stop in an emergency

<p align="center"><img src="images/app-estop.png" alt="E-stop engaged" width="360"></p>

Press **E-Stop** in the app, click both Joy-Con sticks for 1 s, or click both
VR thumbsticks for 1 s. The badge reads **Paused** and the robot holds still.
**1** Clear E-Stop resumes, **2** the badge returns to Active.

## 7. When something is wrong

| What you see | What to do |
|---|---|
| <img src="images/app-diagnosis.png" alt="Diagnosis window" width="380"> | **Diagnosis** opens by itself and lists each check and any missing topic. Fix the failing item (here: pair the Joy-Cons) and launch again. |
| <img src="images/app-doctor.png" alt="Doctor window" width="380"> | **Doctor** (header) stops teleop and offers recovery: clear robot errors, send the arms to zero, open or close the hands. |

**debug** (header) shows each node's log in its own tab. Warnings are
orange, errors red:

<p align="center"><img src="images/app-debug.png" alt="Process logs" width="900"></p>

## 8. Replay an episode

<p align="center"><img src="images/app-replay.png" alt="Replay tab" width="900"></p>

1. Pick an episode (recordings are grouped by day), or paste a path and
   **Validate**.
2. Check frames, rate and cameras.
3. **Start Replay**. The robot first moves to the episode's starting pose;
   press **Begin Motion** when it is ready.
4. Follow progress. The episode's cameras play alongside.

Starting a replay stops a running teleop session.

## Launch options

| Option | Use it when |
|---|---|
| `--rpi-mode` | The exoskeleton and Joy-Cons are plugged into another computer running `omni-arm` and `omni-joycon`. The app starts only the follower. |
| `--unlock-torso` | VR: let the IK use the torso as well as the arms. Off by default, so the same launch works on upper-body robots. |
| `--lock-hand-collision-avoidance` | Freeze the hands at their open pose in the collision model. |

<p><img src="images/app-dark.png" alt="Dark mode" width="440"><br>
<sub>Dark mode, from the moon button in the header.</sub></p>

Want each node in its own terminal instead? See
[Run with individual nodes](nodes.md).
