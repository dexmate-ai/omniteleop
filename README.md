<div align="center">
  <h1>🎮 Omniteleop - Teleoperation Stack for Dexmate Robots</h1>
</div>

![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)

## 📦 Installation

```shell
cd omniteleop/
pip install -e .
```

## ✨ Features

- 🕹️ **JoyCon Controller Support** - Use Nintendo JoyCon for robot control
- 💪 **Exoskeleton Arm Control** - Intuitive arm teleoperation via Dynamixel exoskeleton
- 🥽 **VR Teleoperation** - Relative delta commands to control humanoid arm and torso.
- 🛡️ **Safety System** - Built-in emergency stop and joint limits enforcement
- 📹 **Data Collection** - Record teleoperation data for policy learning
- 🔄 **Trajectory Replay** - Replay recorded robot trajectories
- 📊 **Telemetry Viewer** - Real-time visualization of joint data
- 😎 **GUI** - Easy to use WebApp that provides an intuitive, visual layer to the entire repository.

## 🚀 Quick Start

<p align="center"><img src="guides/images/two-ways.svg" alt="Two ways to run OmniTeleop" width="820"></p>

```shell
./src/omniteleop/app/launch.sh   # then open http://localhost:5006
```

## 📚 Guides

<table>
<tr>
<td width="50%" valign="top">
<a href="guides/app.md"><img src="guides/images/app-overview.png" alt="The OmniTeleop app"></a>
<h3><a href="guides/app.md">Run with the app →</a></h3>
Launch, drive, record and replay from a web page. Start here.
</td>
<td width="50%" valign="top">
<a href="guides/nodes.md"><img src="guides/images/nodes-exoskeleton.svg" alt="OmniTeleop nodes"></a>
<h3><a href="guides/nodes.md">Run with individual nodes →</a></h3>
One terminal per node, every flag, scriptable.
</td>
</tr>
</table>

| Leader | What you hold | Button map |
|---|---|---|
| Exoskeleton | Exoskeleton arms + two Joy-Cons | [Joy-Con buttons](guides/images/joycon-buttons.svg) · [modes](guides/images/joycon-modes.svg) |
| VR | Quest 3 controllers | [VR buttons](guides/images/vr-buttons.svg) |
| VR, sim only | Quest 3 controllers, no robot needed | [VR buttons](guides/images/vr-buttons.svg) |

```shell
omni-robot          # follower: drives the robot
omni-cmd            # follower: safety checks (exoskeleton)
omni-arm            # leader: exoskeleton arms
omni-joycon         # leader: Joy-Cons
omni-paddle         # leader: VR controllers
omni-mcap-recorder  # record episodes (MCAP); omni-recorder for MDP
omni-telemetry      # live joint plots (Rerun)
```

> **Exoskeleton on Linux:** if `omni-arm` can't open its USB port, run
> `sudo chmod 666 /dev/ttyUSB0` (or add yourself to the `dialout` group).

## 📄 License

OmniTeleop is licensed under the **Apache License, Version 2.0**; see
[LICENSE](./LICENSE) and keep [NOTICE](./NOTICE) with redistributions. For
support, contact [contact@dexmate.ai](mailto:contact@dexmate.ai).

---

<div align="center">
  <h3>🤝 Ready to teleoperate robots?</h3>
  <p>
    <a href="mailto:contact@dexmate.ai">📧 Contact Us</a>
  </p>
</div>

