"""Torso pitch compensation for arm shoulder joints.

A leaning torso carries the shoulders with it, so an arm holding the same
joint angles swings forward or back with the lean. Offsetting the shoulder
pitch by the torso's lean keeps the arm where it was, which is what lets a
leader arm held level command a robot arm that looks level.

Three places need the same answer and must not drift apart: the arm
processor compensating live commands, the startup home pose, and the exo
alignment gate, which compares a raw exo reading against a robot that is
already compensated. Each reads the torso from a different source — the
motion manager, the config's home pose, the robot's own feedback — so only
the arithmetic lives here.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from omniteleop.common.config import exo_handler_config

# The torso's three joints oppose each other through the chain: the middle
# joint bends back against the two that bend forward, so the net lean at the
# shoulders is the outer pair less the middle one.
_TORSO_JOINT_COUNT = 3


def torso_pitch(torso_positions: Sequence[float]) -> float:
    """Net forward lean at the shoulders, in radians.

    Args:
        torso_positions: The torso's three joint positions.

    Returns:
        The lean, positive forward. 0.0 if fewer than three joints were given,
        since a partial reading cannot say which way the torso is leaning.
    """
    if len(torso_positions) < _TORSO_JOINT_COUNT:
        return 0.0
    return torso_positions[0] + torso_positions[2] - torso_positions[1]


def compensate_shoulder_pitch(
    positions: Sequence[float], pitch: float, side: str
) -> list[float]:
    """Offset an arm's shoulder pitch to cancel the torso's lean.

    Args:
        positions: The arm's joint positions; the first is the shoulder pitch.
        pitch: Torso lean from :func:`torso_pitch`.
        side: ``"left"`` or ``"right"``. The two shoulders face opposite ways,
            so the same lean is applied to them with opposite signs.

    Returns:
        A new list; the input is left alone.
    """
    compensated = list(positions)
    if not compensated:
        return compensated
    compensated[0] += pitch if side == "left" else -pitch
    return compensated


def compensation_enabled(config: Mapping[str, Any] | Any, has_torso: bool) -> bool:
    """Whether this robot compensates at all.

    Off unless the robot has a torso to lean and the exoskeleton's leader
    arms ask for it, so a config that never enabled this keeps behaving
    exactly as it did.

    Args:
        config: Full configuration (anything with a ``get``).
        has_torso: Whether the robot has a torso at all.
    """
    if not has_torso:
        return False
    handler_config = exo_handler_config(config)
    return bool(handler_config.get("leader_arms", {}).get("compensate_torso_pitch", False))
