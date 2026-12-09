"""Robot-side sensor + action descriptors.

Each descriptor is the *single* place that knows how one logical signal
crosses the robot ↔ spec boundary:

* ``topics`` — the dexdata Spec topic(s) this descriptor produces.
* ``is_present(robot)`` — whether the live hardware can satisfy it.
* ``enable_in_config(robot_configs)`` — set the dexcontrol flags needed
  to wire this sensor up at ``Robot(...)`` construction time. Default
  no-op; cameras override.
* ``collect(robot | action, keep)`` — yield one :class:`Reading` per
  enabled output for this tick.

The recorder no longer enumerates body parts. It iterates the registries
(:data:`STATE_SENSORS`, :data:`ACTION_PRODUCERS`), restricts each to the
topics in the active Spec, and pumps the resulting Readings into the
Writer. Adding a new body part = one new row here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np
from loguru import logger


@dataclass(frozen=True)
class Reading:
    """One signal's value for one tick."""

    topic: str
    value: np.ndarray
    publish_ts_ns: int  # sensor-claimed capture time; 0 for synthetic/action


def _obs_timestamp_ns(value: dict) -> int:
    """Extract the sensor capture timestamp (ns) from a camera get_obs dict.

    The dexcontrol camera get_obs(include_timestamp=True) return shape is not
    uniform across transports: the Zenoh path passes the stream dict through
    with a ``timestamp_ns`` key, while the RTC path wraps the frame as
    ``{"data": ..., "timestamp": None}``. Accept either key (and a missing /
    None value → 0) so recording never crashes on the timestamp lookup.
    """
    ts = value.get("timestamp_ns")
    if ts is None:
        ts = value.get("timestamp")
    return int(ts) if ts is not None else 0


def _component_timestamp_ns(part: Any) -> int:
    """Best-effort sensor-capture timestamp (ns) for a joint/wrench component.

    ``RobotComponent.get_timestamp_ns()`` does ``get_state()["timestamp_ns"]``,
    which raises ``KeyError('timestamp_ns')`` when the driver's decoded state
    message doesn't carry that key (varies by component / firmware). The
    timestamp is only best-effort alignment metadata for the Reading, so a
    failure must not abort the whole record-loop tick — fall back to 0 and let
    the recorder's own tick timestamp stand in.
    """
    try:
        return int(part.get_timestamp_ns())
    except Exception:  # noqa: BLE001 — timestamp is best-effort metadata
        return 0


# ────────────────────────────────────────────────────────────────────────────
# State sensors — collect from the live robot.
# ────────────────────────────────────────────────────────────────────────────


class StateSensor(Protocol):
    @property
    def topics(self) -> frozenset[str]: ...
    def is_present(self, robot: Any) -> bool: ...
    def enable_in_config(self, robot_configs: Any) -> None: ...
    def wait_for_active(self, robot: Any, timeout: float) -> bool: ...
    def collect(self, robot: Any, keep: set[str]) -> list[Reading]: ...


class _AlwaysActive:
    """Warm-up default for sensors with no stream to await.

    Joint, wrench and chassis state are served by dexcontrol the moment the
    Robot is built, so there is nothing to block on. Only the cameras — whose
    first ``get_obs`` pays a subscription hand-shake plus a frame wait —
    override this.
    """

    def wait_for_active(self, robot: Any, timeout: float) -> bool:
        return True


@dataclass(frozen=True)
class JointStateSensor(_AlwaysActive):
    """qpos and (optionally) qvel for one dexcontrol joint component."""

    component: str
    qvel: bool = False

    @property
    def topics(self) -> frozenset[str]:
        out = {f"/robot/state/{self.component}/qpos"}
        if self.qvel:
            out.add(f"/robot/state/{self.component}/qvel")
        return frozenset(out)

    def is_present(self, robot: Any) -> bool:
        return robot.has_component(self.component)

    def enable_in_config(self, robot_configs: Any) -> None:
        # Joint components are always wired in dexcontrol; no flag to flip.
        return None

    def collect(self, robot: Any, keep: set[str]) -> list[Reading]:
        part = getattr(robot, self.component)
        ts = _component_timestamp_ns(part)
        out: list[Reading] = []
        qpos_topic = f"/robot/state/{self.component}/qpos"
        if qpos_topic in keep:
            out.append(
                Reading(qpos_topic, np.asarray(part.get_joint_pos(), dtype=np.float32), ts)
            )
        if self.qvel:
            qvel_topic = f"/robot/state/{self.component}/qvel"
            if qvel_topic in keep:
                out.append(
                    Reading(qvel_topic, np.asarray(part.get_joint_vel(), dtype=np.float32), ts)
                )
        return out


@dataclass(frozen=True)
class WrenchSensor(_AlwaysActive):
    """6-DOF wrench (force + torque) at one arm's wrist FT sensor.

    Source on the robot is under the *arm* (``robot.left_arm.wrench_sensor``),
    but the Spec puts these topics under the *hand* — encoding the physical
    mounting location. This sensor bridges that side/long-name gap in one
    place instead of inline per call site.
    """

    side: str  # "left" or "right"

    @property
    def _arm(self) -> str:
        return f"{self.side}_arm"

    @property
    def _hand(self) -> str:
        return f"{self.side}_hand"

    @property
    def topics(self) -> frozenset[str]:
        return frozenset({
            f"/robot/state/{self._hand}/wrench/force",
            f"/robot/state/{self._hand}/wrench/torque",
        })

    def is_present(self, robot: Any) -> bool:
        if not robot.has_component(self._arm):
            return False
        return getattr(robot, self._arm).wrench_sensor is not None

    def enable_in_config(self, robot_configs: Any) -> None:
        return None

    def collect(self, robot: Any, keep: set[str]) -> list[Reading]:
        force_topic = f"/robot/state/{self._hand}/wrench/force"
        torque_topic = f"/robot/state/{self._hand}/wrench/torque"
        # Check before reading, as the camera and joint sensors do: the
        # record loop calls collect() on every present sensor, and warm-up
        # skips one whose topics are not recorded — so an unconditional read
        # here was a wasted read every tick, and tick 0 paid the wrench
        # subscriber's idle-pause resume (up to ~190 ms, 09-25).
        if force_topic not in keep and torque_topic not in keep:
            return []
        sensor = getattr(robot, self._arm).wrench_sensor
        w = np.asarray(sensor.get_wrench_state(), dtype=np.float32)
        ts = _component_timestamp_ns(sensor)
        out: list[Reading] = []
        if force_topic in keep:
            out.append(Reading(force_topic, w[:3].copy(), ts))
        if torque_topic in keep:
            out.append(Reading(torque_topic, w[3:].copy(), ts))
        return out


@dataclass(frozen=True)
class HeadCamera:
    """One Zenoh sensor producing up to three modality streams.

    Batches the requested modalities into one ``get_obs`` call so toggling
    on left_rgb + right_rgb + depth costs one network hop, not three.
    Depth is passed through at native resolution and dtype (float32 meters,
    0 = invalid); resizing would corrupt the invalid mask.
    """

    image_resolution: tuple[int, int]  # (width, height), cv2.resize convention

    _MODALITY_TOPIC = {
        "left_rgb":  "/camera/head_left/rgb/video",
        "right_rgb": "/camera/head_right/rgb/video",
        "depth":     "/camera/head_left/depth",
    }

    @property
    def topics(self) -> frozenset[str]:
        return frozenset(self._MODALITY_TOPIC.values())

    def is_present(self, robot: Any) -> bool:
        return getattr(robot.sensors, "head_camera", None) is not None

    def enable_in_config(self, robot_configs: Any) -> None:
        if "head_camera" in robot_configs.sensors:
            robot_configs.sensors["head_camera"].enabled = True

    def wait_for_active(self, robot: Any, timeout: float) -> bool:
        return bool(robot.sensors.head_camera.wait_for_active(timeout=timeout))

    def collect(self, robot: Any, keep: set[str]) -> list[Reading]:
        wanted = [mod for mod, topic in self._MODALITY_TOPIC.items() if topic in keep]
        if not wanted:
            return []
        obs = robot.sensors.head_camera.get_obs(
            obs_keys=wanted, include_timestamp=True
        )
        out: list[Reading] = []
        for mod, value in obs.items():
            if value is None:
                continue
            topic = self._MODALITY_TOPIC[mod]
            ts = _obs_timestamp_ns(value)
            payload = value["data"]
            if mod == "depth":
                out.append(Reading(topic, payload, ts))
            else:
                # dexcontrol yields RGB and dexdata's CompressedVideo handler
                # expects RGB — no conversion.
                img = cv2.resize(payload, self.image_resolution)
                out.append(Reading(topic, img, ts))
        return out


@dataclass(frozen=True)
class WristCamera:
    """Single-stream wrist RGB camera."""

    side: str  # "left" or "right"
    image_resolution: tuple[int, int]

    @property
    def _sensor_attr(self) -> str:
        return f"{self.side}_wrist_camera"

    @property
    def topic(self) -> str:
        return f"/camera/{self.side}_wrist/rgb/video"

    @property
    def topics(self) -> frozenset[str]:
        return frozenset({self.topic})

    def is_present(self, robot: Any) -> bool:
        return getattr(robot.sensors, self._sensor_attr, None) is not None

    def enable_in_config(self, robot_configs: Any) -> None:
        if self._sensor_attr in robot_configs.sensors:
            robot_configs.sensors[self._sensor_attr].enabled = True

    def wait_for_active(self, robot: Any, timeout: float) -> bool:
        stream = getattr(robot.sensors, self._sensor_attr)
        return bool(stream.wait_for_active(timeout=timeout))

    def collect(self, robot: Any, keep: set[str]) -> list[Reading]:
        if self.topic not in keep:
            return []
        value = getattr(robot.sensors, self._sensor_attr).get_obs(include_timestamp=True)
        if value is None:
            return []
        # dexcontrol yields RGB and dexdata's CompressedVideo handler
        # expects RGB — no conversion.
        img = cv2.resize(value["data"], self.image_resolution)
        return [Reading(self.topic, img, _obs_timestamp_ns(value))]


def state_sensors(image_resolution: tuple[int, int]) -> tuple[StateSensor, ...]:
    """The full state-side registry. Returned as a tuple so each caller's
    list is independent (sensors carry per-recorder config like resolution)."""
    return (
        JointStateSensor("left_arm", qvel=True),
        JointStateSensor("right_arm", qvel=True),
        JointStateSensor("head"),
        JointStateSensor("torso"),
        JointStateSensor("left_hand"),
        JointStateSensor("right_hand"),
        WrenchSensor(side="left"),
        WrenchSensor(side="right"),
        HeadCamera(image_resolution=image_resolution),
        WristCamera(side="left", image_resolution=image_resolution),
        WristCamera(side="right", image_resolution=image_resolution),
    )


def warmup_sensors(
    sensors: "tuple[StateSensor, ...]",
    robot: Any,
    keep: "set[str] | frozenset[str]",
    timeout: float = 5.0,
) -> list[str]:
    """Block until every stream we intend to record is delivering.

    Cameras are read synchronously inside the record loop, so a stream that
    is still handshaking when recording starts stalls tick 0 — on the
    09-10-2026 episodes that cost ~0.7 s, which on a 7 s episode dragged a
    30 Hz recording down to a reported 23 Hz. Warming every recorded camera
    here moves that cost off the loop.

    ``wait_for_active`` alone is not enough and was measured not to be: it
    returns once the stream is *declared* active, without pulling a frame,
    so the genuine first-frame wait still landed in record tick 0 — 2.7 s of
    it on 09-10-2026 19:04, against ~0.25 s when the process had been up for
    a while. So each stream is also made to deliver one real frame here,
    which is the only thing that proves it is warm.

    Each stream is also read once *before* the wait. dexcontrol's AUTO
    policy idle-pauses a camera after 5 s without access, and a paused
    stream only resumes on a data read — ``wait_for_active`` checks the raw
    subscriber, so on its own it times out on a healthy camera and reports
    it "inactive". Measured on 09-25-2026: 15 s of warm-up timeouts per
    episode start, and ~1.2 s of camera resume still landing in record tick 0.

    Returns the topics whose stream never went active, sorted; recording is
    still allowed to proceed (the caller decides how loudly to complain).
    """
    keep = set(keep)
    inactive: list[str] = []
    for sensor in sensors:
        relevant = sensor.topics & keep
        if not relevant or not sensor.is_present(robot):
            continue
        # Read once before waiting. A camera stream idle-paused by
        # dexcontrol's AUTO policy (5 s without access) reports inactive to
        # wait_for_active — which checks the raw subscriber — and is only
        # resumed by a data read (get_obs goes through the policy manager).
        # Without this read the wait times out on a healthy camera and tick 0
        # pays the resume instead.
        started = time.perf_counter()
        try:
            sensor.collect(robot, keep)
        except Exception:  # noqa: BLE001 — the wake is best-effort; the wait decides
            pass
        try:
            active = sensor.wait_for_active(robot, timeout)
        except Exception as e:  # noqa: BLE001 — a warm-up must never abort startup
            logger.warning(f"{type(sensor).__name__} warm-up failed: {e}")
            active = False
        if not active:
            inactive.extend(relevant)
            continue  # nothing to fetch from a stream that is not delivering
        try:
            sensor.collect(robot, keep)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"{type(sensor).__name__} first fetch failed: {e}")
            inactive.extend(relevant)
            continue
        elapsed_ms = (time.perf_counter() - started) * 1e3
        if elapsed_ms > 100.0:
            logger.info(
                f"{type(sensor).__name__} first frame took {elapsed_ms:.0f} ms "
                f"— paid here instead of in record tick 0"
            )
    return sorted(inactive)


# ────────────────────────────────────────────────────────────────────────────
# Action producers — read from the caller-supplied resolved-action dict.
# ────────────────────────────────────────────────────────────────────────────


class ActionProducer(Protocol):
    @property
    def topics(self) -> frozenset[str]: ...
    def collect(
        self, action: dict[str, Any], keep: set[str], meta: dict[str, Any] | None = None
    ) -> list[Reading]: ...


def _meta_pub_ts_ns(meta: dict[str, Any] | None, component: str) -> int:
    """Command-publish timestamp for this component from
    ``BaseRecorder._resolve_action``'s ``meta``; 0 when there is none."""
    if not meta:
        return 0
    return int(meta.get(component, {}).get("pub_ts_ns", 0) or 0)


@dataclass(frozen=True)
class JointActionProducer:
    """Reads ``action[component]['pos']`` → ``/robot/action/{component}/qpos``."""

    component: str

    @property
    def topic(self) -> str:
        return f"/robot/action/{self.component}/qpos"

    @property
    def topics(self) -> frozenset[str]:
        return frozenset({self.topic})

    def collect(
        self, action: dict[str, Any], keep: set[str], meta: dict[str, Any] | None = None
    ) -> list[Reading]:
        if self.topic not in keep:
            return []
        data = action.get(self.component)
        if not isinstance(data, dict) or "pos" not in data:
            return []
        pub_ts = _meta_pub_ts_ns(meta, self.component)
        return [Reading(self.topic, np.asarray(data["pos"], dtype=np.float32), pub_ts)]


@dataclass(frozen=True)
class ChassisActionProducer:
    """Reads ``action['chassis']`` (``{vx, vy, wz}`` dict) → planar twist."""

    topic: str = "/chassis/action/velocity"

    @property
    def topics(self) -> frozenset[str]:
        return frozenset({self.topic})

    def collect(
        self, action: dict[str, Any], keep: set[str], meta: dict[str, Any] | None = None
    ) -> list[Reading]:
        if self.topic not in keep:
            return []
        chassis = action.get("chassis")
        if chassis is None:
            # Only a missing key means "nothing to say". A zero twist is real
            # data, and an empty dict must not be silently dropped either —
            # both are falsy, which is why this is not `if not chassis`.
            return []
        value = np.asarray(
            [
                float(chassis.get("vx", 0.0)),
                float(chassis.get("vy", 0.0)),
                float(chassis.get("wz", 0.0)),
            ],
            dtype=np.float32,
        )
        pub_ts = _meta_pub_ts_ns(meta, "chassis")
        return [Reading(self.topic, value, pub_ts)]


ACTION_PRODUCERS: tuple[ActionProducer, ...] = (
    JointActionProducer("left_arm"),
    JointActionProducer("right_arm"),
    JointActionProducer("head"),
    JointActionProducer("torso"),
    JointActionProducer("left_hand"),
    JointActionProducer("right_hand"),
    ChassisActionProducer(),
)
