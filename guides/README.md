# OmniTeleop guides

<p align="center"><img src="images/two-ways.svg" alt="Two ways to run OmniTeleop" width="900"></p>

| Guide | Read it if you want to |
|---|---|
| [Run with the app](app.md) | Teleoperate, record and replay from a web page. Start here. |
| [Run with individual nodes](nodes.md) | Start each node yourself, use every flag, or script a setup. |

Both work with the same leaders:

| Leader | Devices | Nodes |
|---|---|---|
| Exoskeleton | Exoskeleton arms (USB) + two Joy-Cons | `omni-arm`, `omni-joycon` → `omni-cmd` → `omni-robot` |
| VR | Quest 3 controllers | `omni-paddle` → `omni-robot` |
| VR, sim only | Quest 3 controllers, no robot | `omni-paddle --visualize` |

Button maps for the [Joy-Cons](images/joycon-buttons.svg),
[Joy-Con modes](images/joycon-modes.svg) and the
[VR controllers](images/vr-buttons.svg) are in both guides.
