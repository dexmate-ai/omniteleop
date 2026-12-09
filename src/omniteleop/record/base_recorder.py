"""BaseRecorder: shared skeleton for MDPRecorder and MCAPRecorder.

Owns control modes (keyboard/pedal/joycon), action tracking from the robot
commands topic, lifecycle methods (start/end/discard episode), and the
record-loop thread skeleton. Four subclass hooks plug in storage:
_setup_storage, _collect_observation, _write_frame, _finalize_storage.

Subclasses implement their own initialize() that sets up the robot (and may
call super().initialize() to attach the shared subscribers).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger

from dexcomm import Node
from dexcomm.codecs import DictDataCodec
from dexcomm.utils import RateLimiter

from omniteleop.common import get_config

# Optional deps — keyboard pedal mode and rerun visual indicator.
try:
    from pynput import keyboard as pynput_keyboard
    PYNPUT_AVAILABLE = True
except ImportError:
    PYNPUT_AVAILABLE = False

try:
    import rerun as rr
    RERUN_AVAILABLE = True
except ImportError:
    RERUN_AVAILABLE = False


JOINT_COMPONENTS = ("left_arm", "right_arm", "torso", "head", "left_hand", "right_hand")

# Fallbacks for toggles the robot YAML's ``recorder.components`` omits.
#
# Core joints (arms/torso/head) default on; optional sensors default off. End
# effectors also default OFF: a hand/gripper is per-variant hardware — the
# vega_1u / vega_1p / vega_1 configs describe robots with no end effector at
# all — so recording one is an explicit opt-in, never an assumption. Every
# hand-equipped config (``*_f5d6``, ``*_gripper``) sets these keys explicitly.
DEFAULT_RECORD_COMPONENTS: Dict[str, bool] = {
    "left_arm": True,
    "right_arm": True,
    "torso": True,
    "head": True,
    # Chassis defaults ON: a robot either has a wheeled base or it doesn't,
    # and prune_to_spec turns this off for the base-less vega_1u variants.
    # Not a JOINT_COMPONENT — it has no qpos action and MDPRecorder must not
    # try to read it as one.
    "chassis": True,
    "left_hand": False,
    "right_hand": False,
    "head_left_rgb": True,
    "head_right_rgb": True,
    "head_left_depth": False,
    "left_wrist_rgb": False,
    "right_wrist_rgb": False,
    "left_wrist_wrench": False,
    "right_wrist_wrench": False,
}


class BaseRecorder:
    """Shared recorder skeleton. See module docstring."""

    def __init__(
        self,
        namespace: str = "",
        debug: bool = False,
        record_mode: str = "joycon",
        show_rerun: bool = False,
    ):
        self.debug = debug
        self.record_mode = record_mode
        self.show_rerun = show_rerun and RERUN_AVAILABLE

        # Zenoh node (subscribers attached in initialize()).
        self._node = Node(name=self._node_name(), namespace=namespace)
        self.subscriber = None
        self.control_subscriber = None

        # Config.
        self.config = get_config()
        recorder_config = self.config.get("recorder", {})

        save_dir_str = recorder_config.get("save_dir", "recordings")
        save_path = Path(save_dir_str)
        if not save_path.is_absolute():
            save_path = Path.home() / save_path
        self.save_dir = save_path

        self.episode_prefix = recorder_config.get("episode_prefix", "episode")
        self.record_rate = recorder_config.get("record_rate", 20.0)
        resolution = recorder_config.get("image_resolution", [640, 480])
        self.image_resolution = tuple(resolution) if isinstance(resolution, list) else (640, 480)
        self.jpeg_quality = recorder_config.get("jpeg_quality", 90)
        self.auto_stop_on_estop = recorder_config.get("auto_stop_on_estop", True)

        components_config = recorder_config.get("components", {}) or {}
        self.record_components: Dict[str, bool] = {
            name: bool(components_config.get(name, default))
            for name, default in DEFAULT_RECORD_COMPONENTS.items()
        }

        # Episode state.
        self.episode_num = 0
        self.episode_dir: Optional[Path] = None
        self.is_recording = False
        self.episode_start_time: Optional[float] = None
        self.episode_start_timestamp_ns: Optional[int] = None

        # Command + action tracking.
        self.latest_command = None
        self.command_lock = threading.Lock()
        self.current_action: Dict[str, Any] = {}
        self.last_action: Dict[str, Any] = {}
        self.action_lock = threading.Lock()
        self._warmup_lock = threading.Lock()
        self._last_warmup_monotonic: Optional[float] = None
        self._action_fresh: Dict[str, bool] = {}
        self._action_pub_ts: Dict[str, int] = {}
        self._action_commanded: Dict[str, bool] = {}
        self._episode_action_counts: Dict[str, Dict[str, int]] = {}
        self._episode_action_runs: Dict[str, list[list[int]]] = {}

        # Record thread.
        self.record_thread: Optional[threading.Thread] = None
        self.record_running = False
        self.rate_limiter = RateLimiter(self.record_rate)

        # Tick clock — measures the rate the loop actually achieved, from the
        # same stamps that become MCAP log_time, so the reported number is
        # the one a consumer can verify against the file.
        self._first_tick_ns: Optional[int] = None
        self._last_tick_ns: Optional[int] = None
        self._slowest_gap_ns = 0
        self._tick_count = 0
        # Where tick 0's time went, in ms. Tick 0 is structurally different
        # from every other tick — first fetch on each stream, first write on
        # each channel — and it is the tick that drags a short episode's
        # average rate down, so it is always accounted for.
        self._first_tick_profile: Dict[str, float] = {}

        # Pedal-mode state.
        self.pedal_key_press_times: Dict[str, float] = {}
        self.pedal_key_lock = threading.Lock()
        self.pedal_hold_duration = 1.0
        self.pedal_running = False

        # Stats.
        self.total_transitions = 0
        self.total_episodes = 0
        self.transitions_in_episode = 0

        # Rerun init (best-effort; disable on failure).
        if self.show_rerun:
            try:
                rr.init(f"{self.__class__.__name__} Status", spawn=True)
            except Exception as e:
                logger.warning(f"Failed to initialize rerun: {e}")
                self.show_rerun = False

    # Subclasses may override to name their node differently.
    def _node_name(self) -> str:
        return self.__class__.__name__.lower()

    # ─── Component availability ────────────────────────────────────────────

    def _drop_unavailable_components(self, robot: Any) -> None:
        """Turn off joint toggles whose hardware this robot doesn't have.

        ``record_components`` is what the YAML *asks* for; the live robot is
        the authority on what exists. Reading an absent component raises in
        dexcontrol ("Component 'left_hand' is not available on this robot"),
        which would otherwise blow up every record-loop tick, so reconcile
        once at init and warn instead.

        Subclasses call this right after building their ``Robot``; that is the
        point where ``record_components`` is final, so this also logs the
        effective set.
        """
        has_component = getattr(robot, "has_component", None)
        if has_component is None:
            return
        for comp in JOINT_COMPONENTS:
            if not self.record_components.get(comp, False):
                continue
            try:
                present = bool(has_component(comp))
            except Exception as e:  # noqa: BLE001 — never block startup on this
                logger.debug(f"has_component({comp}) failed: {e}")
                continue
            if present:
                continue
            self.record_components[comp] = False
            logger.warning(
                f"recorder.components.{comp} is enabled but this robot has no "
                f"{comp} — not recording its state or actions"
            )

        enabled = [k for k, v in self.record_components.items() if v]
        disabled = [k for k, v in self.record_components.items() if not v]
        logger.info(f"Recording: {', '.join(enabled) or 'nothing'}")
        logger.info(f"Not recording: {', '.join(disabled) or 'nothing'}")

    # ─── Action resolution (pure logic) ────────────────────────────────────

    def _resolve_action(
        self, joint_pos: Dict[str, Any]
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Resolve action per priority: current_action > last_action >
        observation (joint_pos). Mutates last_action.

        Returns ``(resolved, meta)`` with ``meta[component] =
        {"source": 0|1|2, "pub_ts_ns": int}`` — 0=new command, 1=repeat,
        2=never commanded this episode (latched observation fallback);
        pub_ts_ns is the publisher's stamp, or 0 if none. Source 2 must hold
        for every tick before the first command, not just the latching one:
        the fallback lands in ``last_action``, so otherwise the repeat branch
        would report a fabricated frame as a genuine repeat.
        """
        resolved: Dict[str, Any] = {}
        meta: Dict[str, Any] = {}
        with self.action_lock:
            for comp in JOINT_COMPONENTS:
                if not self.record_components.get(comp, False):
                    continue
                if comp in self.current_action:
                    resolved[comp] = self.current_action[comp]
                    fresh = self._action_fresh.get(comp, False)
                    meta[comp] = {
                        "source": 0 if fresh else 1,
                        "pub_ts_ns": self._action_pub_ts.get(comp, 0),
                    }
                    self._action_fresh[comp] = False
                elif comp in self.last_action:
                    resolved[comp] = self.last_action[comp]
                    meta[comp] = {
                        "source": 1,
                        "pub_ts_ns": self._action_pub_ts.get(comp, 0),
                    }
                elif comp in joint_pos:
                    resolved[comp] = {"pos": joint_pos[comp]}
                    meta[comp] = {"source": 2, "pub_ts_ns": 0}
                if comp in meta and not self._action_commanded.get(comp, False):
                    meta[comp]["source"] = 2
                if comp in resolved:
                    self.last_action[comp] = resolved[comp]

            if "chassis" in self.current_action:
                resolved["chassis"] = self.current_action["chassis"]
                fresh = self._action_fresh.get("chassis", False)
                meta["chassis"] = {
                    "source": 0 if fresh else 1,
                    "pub_ts_ns": self._action_pub_ts.get("chassis", 0),
                }
                self._action_fresh["chassis"] = False
                self.last_action["chassis"] = self.current_action["chassis"]
            elif "chassis" in self.last_action:
                resolved["chassis"] = self.last_action["chassis"]
                meta["chassis"] = {
                    "source": 1,
                    "pub_ts_ns": self._action_pub_ts.get("chassis", 0),
                }
            else:
                # Third branch, mirroring the joint ladder's observation
                # fallback above. A joint copies its observed position; a
                # planar base cannot (steering angle is not a velocity) and
                # does not need to — an uncommanded base was told to hold
                # still, which is exactly a zero twist. Without this the key
                # is absent, ChassisActionProducer emits nothing, the MCAP
                # channel is never created, and the episode comes out
                # *missing* /chassis/action/velocity instead of carrying it
                # as zeros.
                resolved["chassis"] = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
                meta["chassis"] = {"source": 2, "pub_ts_ns": 0}
            if "chassis" in meta and not self._action_commanded.get("chassis", False):
                meta["chassis"]["source"] = 2
        return resolved, meta

    def _accumulate_action_stats(self, action_meta: Dict[str, Any]) -> None:
        """Tally this tick's per-component action_source into the running
        per-episode counts, and extend the per-component run-length encoding
        of the per-tick sources.

        The RLE is the only per-frame provenance an episode carries: the
        counts alone cannot say *which* rows were fabricated. It stays cheap
        because sources change rarely — a component never commanded over a
        whole episode encodes as a single ``[[2, n_frames]]`` pair.
        """
        label = {0: "new", 1: "repeated", 2: "fallback"}
        for comp, m in action_meta.items():
            source = m.get("source")
            key = label.get(source)
            if key is None:
                continue
            counts = self._episode_action_counts.setdefault(
                comp, {"new": 0, "repeated": 0, "fallback": 0}
            )
            counts[key] += 1
            runs = self._episode_action_runs.setdefault(comp, [])
            if runs and runs[-1][0] == source:
                runs[-1][1] += 1
            else:
                runs.append([source, 1])

    def _log_action_stats_summary(self) -> None:
        """Log the episode's new/repeated/fallback split per component."""
        if not self._episode_action_counts:
            return
        lines = []
        for comp, c in sorted(self._episode_action_counts.items()):
            n = sum(c.values())
            if n == 0:
                continue
            lines.append(
                f"    {comp:<12} new={c['new']:5d} ({100*c['new']/n:4.1f}%)  "
                f"repeated={c['repeated']:5d} ({100*c['repeated']/n:4.1f}%)  "
                f"fallback={c['fallback']:5d} ({100*c['fallback']/n:4.1f}%)"
            )
        if lines:
            logger.info("📊 Action source breakdown (ground truth):\n" + "\n".join(lines))

    # ─── Subclass hooks (abstract) ─────────────────────────────────────────

    def _setup_storage(self, metadata: Dict[str, Any]) -> None:
        """Open the episode's storage. Subclasses must set `self.episode_dir`."""
        raise NotImplementedError

    def _collect_observation(self) -> Dict[str, Any]:
        """Collect one frame of robot state.

        The returned dict must contain at least `"joint_pos"` (the record-loop
        reads it for the observation-as-action fallback). All other keys are
        subclass-defined and passed through to `_write_frame` unchanged.
        """
        raise NotImplementedError

    def _write_frame(
        self,
        timestamp_ns: int,
        resolved_action: Dict[str, Any],
        observation: Dict[str, Any],
        safety_flags: Dict[str, Any],
        action_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        raise NotImplementedError

    def _finalize_storage(self, success: bool) -> None:
        raise NotImplementedError

    # ─── Initialization (shared subscribers) ───────────────────────────────

    def initialize(self) -> None:
        """Attach zenoh subscribers. Subclasses override to set up the robot;
        they should call super().initialize() first."""
        commands_topic = self.config.get_topic("robot_commands")
        self.subscriber = self._node.create_subscriber(
            commands_topic,
            callback=self._on_command_received,
            decoder=DictDataCodec.decode,
        )

        # Attach recorder_control subscriber in every mode so an external
        # orchestrator (e.g. the app backend GUI) can drive start/stop/discard
        # via zenoh alongside whatever physical input the mode uses.
        control_topic = self.config.get_topic("recorder_control")
        self.control_subscriber = self._node.create_subscriber(
            control_topic,
            callback=self._on_control_received,
            decoder=DictDataCodec.decode,
        )
        logger.info(f"Subscribed to recorder_control topic ({self.record_mode} mode)")

        if self.record_mode == "keyboard":
            logger.info("Keyboard mode: start/stop via stdin (s/e/d/q)")
        elif self.record_mode == "pedal":
            if not PYNPUT_AVAILABLE:
                raise ImportError("pynput is required for pedal mode")
            logger.info("Pedal mode: hold a=start, b=end, c=discard for 1s")

    # ─── Zenoh callbacks ───────────────────────────────────────────────────

    def _on_command_received(self, data: Dict[str, Any]) -> None:
        with self.command_lock:
            self.latest_command = data
        # 0/missing = publisher sends no timestamp; treated as "none".
        pub_ts = int(data.get("timestamp_ns") or 0) or None
        with self.action_lock:
            components = data.get("components", {})
            for name, value in components.items():
                self.current_action[name] = value
                self._action_fresh[name] = True
                self._action_commanded[name] = True
                if pub_ts is not None:
                    self._action_pub_ts[name] = pub_ts
        safety_flags = data.get("safety_flags", {})
        if self.auto_stop_on_estop and self.is_recording and safety_flags.get("emergency_stop", False):
            logger.info("Emergency stop detected, ending episode")
            self.end_episode()
        if safety_flags.get("exit_requested", False) and self.is_recording:
            logger.info("Exit signal received")
            self.end_episode()

    def _on_control_received(self, data: Dict[str, Any]) -> None:
        command = data.get("command", "")
        if command == "start" and not self.is_recording:
            self.start_episode(data.get("metadata", {}))
        elif command == "stop" and self.is_recording:
            self.end_episode()
        elif command == "discard" and self.is_recording:
            self.discard_episode()
        elif command == "arm" and not self.is_recording:
            self._warmup_for_episode()

    # ─── Pre-episode warm-up ───────────────────────────────────────────────

    def _warmup_streams(self) -> None:
        """Block until every stream this recorder reads is delivering.

        Base has no streams. Subclasses that read cameras synchronously in
        the record loop override this so the subscription hand-shake is paid
        here rather than inside tick 0.
        """
        return None

    def _warmup_for_episode(self) -> None:
        """Pay the stream hand-shake before the episode clock starts.

        dexcontrol's AUTO subscription policy pauses a subscriber after 5 s
        without access, so a warm-up done at construction has decayed by the
        time the operator presses record; tick 0 then blocks ~1.8 s on the
        first camera fetch and that gap lands inside the data. Called from
        start_episode (always) and on an "arm" control message (when the
        operator begins the record hold), serialised by a lock so an arm
        still in flight when start arrives is simply waited for. A warm-up
        that finished within the last 2 s is not repeated: the streams are
        still awake (2 s < the 5 s idle window), and repeating it would
        re-pay a 5 s timeout per inactive camera on every start.

        Best-effort: a failure is logged and recording proceeds, with tick 0
        paying the hand-shake as it did before this existed.
        """
        with self._warmup_lock:
            now = time.monotonic()
            last = self._last_warmup_monotonic
            if last is not None and now - last < 2.0:
                return
            started = time.perf_counter()
            try:
                self._warmup_streams()
            except Exception as e:  # noqa: BLE001 — warm-up must never block recording
                logger.warning(f"Pre-episode warm-up failed ({e}) — tick 0 will pay the hand-shake")
            elapsed_ms = (time.perf_counter() - started) * 1e3
            self._last_warmup_monotonic = time.monotonic()
        if elapsed_ms >= 100.0:
            logger.info(
                f"Pre-episode warm-up took {elapsed_ms:.0f} ms — paid before "
                f"tick 0, not inside it"
            )

    # ─── Episode lifecycle ─────────────────────────────────────────────────

    def start_episode(self, metadata: Optional[Dict[str, Any]] = None) -> None:
        if self.is_recording:
            logger.warning("Already recording, ending current episode first")
            self.end_episode()

        # Before is_recording/episode_start_time, so the hand-shake never
        # reaches the tick timeline or duration. A stop arriving during the
        # warm-up is dropped by _on_control_received's is_recording guard
        # (the operator presses again); nothing half-started is left behind.
        self._warmup_for_episode()
        if self.is_recording:
            logger.warning("Recording started while warming up; ignoring duplicate start")
            return

        self.is_recording = True
        self.transitions_in_episode = 0
        self._reset_tick_clock()
        self.episode_start_time = time.time()
        self.episode_start_timestamp_ns = time.time_ns()

        with self.action_lock:
            self.current_action.clear()
            self.last_action.clear()
            self._action_fresh.clear()
            self._action_pub_ts.clear()
            self._action_commanded.clear()
        self._episode_action_counts = {}
        self._episode_action_runs = {}

        self._setup_storage(metadata or {})

        self.record_running = True
        self.record_thread = threading.Thread(
            target=self._record_loop, daemon=True, name=f"{self.__class__.__name__}Loop"
        )
        self.record_thread.start()

        logger.opt(colors=True).info(
            "\n" + "=" * 80 + "\n"
            f"<white><bold><bg green>🎬 RECORDING STARTED - Episode {self.episode_num}</bg green></bold></white>\n"
            f"  📁 Directory: {self.episode_dir.name if self.episode_dir else 'N/A'}\n"
            f"  📊 Record Rate: {self.record_rate} Hz\n"
            f"  📝 Metadata: {metadata if metadata else 'None'}\n" + "=" * 80
        )

        self._show_rerun_indicator("start", {
            "episode_num": self.episode_num,
            "directory": self.episode_dir.name if self.episode_dir else "N/A",
            "record_rate": self.record_rate,
            "metadata": metadata if metadata else "None",
        })

    def end_episode(self) -> None:
        if not self.is_recording:
            logger.warning("Not currently recording")
            return
        self.record_running = False
        if self.record_thread:
            self.record_thread.join(timeout=2.0)
        self.is_recording = False
        duration = time.time() - (self.episode_start_time or time.time())
        avg_rate = self._measured_rate() or 0.0

        self._log_action_stats_summary()
        self._finalize_storage(success=True)

        self.total_episodes += 1
        self.episode_num += 1

        logger.opt(colors=True).info(
            "\n" + "=" * 80 + "\n"
            f"<white><bold><bg blue>💾 EPISODE SAVED - Episode {self.episode_num - 1}</bg blue></bold></white>\n"
            f"  📁 Directory: {self.episode_dir.name if self.episode_dir else 'N/A'}\n"
            f"  📊 Transitions: {self.transitions_in_episode}\n"
            f"  ⏱️  Duration: {duration:.1f}s\n"
            f"  📈 Avg Rate: {self._rate_summary()}\n"
            f"  🎯 Total Episodes: {self.total_episodes}\n"
            f"  📦 Total Transitions: {self.total_transitions}\n" + "=" * 80
        )

        self._show_rerun_indicator("end", {
            "episode_num": self.episode_num - 1,
            "directory": self.episode_dir.name if self.episode_dir else "N/A",
            "transitions": self.transitions_in_episode,
            "duration": f"{duration:.1f}",
            "avg_rate": f"{avg_rate:.1f}",
            "total_episodes": self.total_episodes,
            "total_transitions": self.total_transitions,
        })

    def discard_episode(self) -> None:
        if not self.is_recording:
            logger.warning("Not currently recording")
            return
        self.record_running = False
        if self.record_thread:
            self.record_thread.join(timeout=2.0)
        self.is_recording = False
        duration = time.time() - (self.episode_start_time or time.time())

        avg_rate = self._measured_rate() or 0.0
        discarded_dir_name = self.episode_dir.name if self.episode_dir else "N/A"

        self._finalize_storage(success=False)

        self.episode_num += 1

        logger.opt(colors=True).info(
            "\n" + "=" * 80 + "\n"
            f"<white><bold><bg red>🗑️ EPISODE DISCARDED - Episode {self.episode_num - 1}</bg red></bold></white>\n"
            f"  📁 Directory: {discarded_dir_name}\n"
            f"  📊 Transitions: {self.transitions_in_episode}\n"
            f"  ⏱️  Duration: {duration:.1f}s\n"
            f"  📈 Avg Rate: {self._rate_summary()}\n"
            f"  ⚠️  Data was NOT saved\n" + "=" * 80
        )

        self._show_rerun_indicator("discard", {
            "episode_num": self.episode_num - 1,
            "directory": discarded_dir_name,
            "transitions": self.transitions_in_episode,
            "duration": f"{duration:.1f}",
            "avg_rate": f"{avg_rate:.1f}",
        })

    # ─── Tick clock ────────────────────────────────────────────────────────

    def _reset_tick_clock(self) -> None:
        self._first_tick_ns = None
        self._last_tick_ns = None
        self._slowest_gap_ns = 0
        self._tick_count = 0
        self._first_tick_profile = {}

    def _note_tick(self, timestamp_ns: int) -> None:
        if self._first_tick_ns is None:
            self._first_tick_ns = timestamp_ns
        elif self._last_tick_ns is not None:
            gap = timestamp_ns - self._last_tick_ns
            if gap > self._slowest_gap_ns:
                self._slowest_gap_ns = gap
        self._last_tick_ns = timestamp_ns
        self._tick_count += 1

    def _measured_rate(self) -> Optional[float]:
        """Hz achieved between the first and last tick, or None if the episode
        is too short to have a rate.

        Deliberately measured tick-to-tick rather than over the wall clock:
        storage setup and thread start-up happen before tick 0 and are not the
        loop's rate. A genuine stall *inside* the episode is still counted —
        this reports honestly, it does not flatter.
        """
        if self._first_tick_ns is None or self._last_tick_ns is None:
            return None
        span_ns = self._last_tick_ns - self._first_tick_ns
        if span_ns <= 0 or self._tick_count < 2:
            return None
        return (self._tick_count - 1) * 1e9 / span_ns

    def _record_first_tick_profile(
        self, t_collect: float, t_resolve: float, t_write: float, t_done: float
    ) -> None:
        """Store and log where tick 0 spent its time.

        ``_collect_observation`` may add its own per-sensor rows first; they
        are kept and logged alongside the phase totals.
        """
        self._first_tick_profile.update({
            "collect_ms": (t_resolve - t_collect) * 1e3,
            "resolve_ms": (t_write - t_resolve) * 1e3,
            "write_ms": (t_done - t_write) * 1e3,
        })
        breakdown = ", ".join(
            f"{k.removesuffix('_ms')} {v:.0f} ms"
            for k, v in sorted(
                self._first_tick_profile.items(), key=lambda kv: -kv[1]
            )
            if v >= 1.0
        )
        logger.info(f"⏱️  First tick took {(t_done - t_collect) * 1e3:.0f} ms — {breakdown}")

    def _slowest_tick_ms(self) -> float:
        return self._slowest_gap_ns / 1e6

    def _rate_summary(self) -> str:
        """``Avg Rate`` line body: achieved rate plus, when some tick badly
        overran the period, the worst one — the number that explains a low
        average instead of leaving the operator to guess."""
        rate = self._measured_rate()
        if rate is None:
            return "n/a"
        text = f"{rate:.1f} Hz (target {self.record_rate:.0f} Hz)"
        slowest_ms = self._slowest_tick_ms()
        if slowest_ms > 2000.0 / self.record_rate:  # worse than 2x the period
            text += f" — slowest tick {slowest_ms:.0f} ms"
        return text

    # ─── Record loop ───────────────────────────────────────────────────────

    def _record_loop(self) -> None:
        logger.info(f"Record loop started at {self.record_rate}Hz")
        while self.record_running and self.is_recording:
            try:
                timestamp_ns = time.time_ns()
                self._note_tick(timestamp_ns)
                with self.command_lock:
                    safety_flags = (self.latest_command or {}).get("safety_flags", {})
                t_collect = time.perf_counter()
                observation = self._collect_observation()
                t_resolve = time.perf_counter()
                resolved, action_meta = self._resolve_action(observation.get("joint_pos", {}))
                if self.transitions_in_episode == 0:
                    logger.info(
                        f"📊 First action - from command: {list(self.current_action.keys())}, "
                        f"resolved: {list(resolved.keys())}"
                    )
                t_write = time.perf_counter()
                self._write_frame(timestamp_ns, resolved, observation, safety_flags, action_meta)
                t_done = time.perf_counter()
                if self._tick_count == 1:
                    self._record_first_tick_profile(t_collect, t_resolve, t_write, t_done)
                self._accumulate_action_stats(action_meta)
                self.transitions_in_episode += 1
                self.total_transitions += 1
            except Exception as e:
                logger.error(f"Error in record loop: {e}")
            self.rate_limiter.sleep()
        logger.info("Record loop stopped")

    # ─── Control modes ─────────────────────────────────────────────────────

    def run(self) -> None:
        if self.record_mode == "keyboard":
            self._run_keyboard_mode()
        elif self.record_mode == "pedal":
            self._run_pedal_mode()
        else:
            self._run_subscriber_mode()

    def _run_keyboard_mode(self) -> None:
        logger.info("⌨️ Recorder running in keyboard mode")
        logger.info(
            "🎮 Commands: 's' = start recording, 'e' = end episode, 'd' = delete/discard, 'q' = quit"
        )
        try:
            while True:
                if self.is_recording:
                    stats = self.get_statistics()
                    logger.info(
                        f"📹 Recording episode {stats['current_episode_num']}: "
                        f"{stats['transitions_in_episode']} transitions"
                    )
                else:
                    logger.info("⏸️  Idle - Press 's' to start recording")

                cmd = input("Command (s/e/d/q): ").strip().lower()
                if cmd == "s" and not self.is_recording:
                    logger.info("▶️ Starting new episode...")
                    self.start_episode()
                elif cmd == "e" and self.is_recording:
                    logger.info("⏹️ Ending current episode...")
                    self.end_episode()
                elif cmd == "d" and self.is_recording:
                    logger.info("🗑️ Discarding current episode...")
                    self.discard_episode()
                elif cmd == "q":
                    logger.info("👋 Quitting recorder...")
                    break
                elif cmd == "s" and self.is_recording:
                    logger.warning(
                        "⚠️ Already recording! Press 'e' to end or 'd' to discard current episode first."
                    )
                elif cmd == "e" and not self.is_recording:
                    logger.warning("⚠️ Not recording! Press 's' to start a new episode.")
                elif cmd == "d" and not self.is_recording:
                    logger.warning("⚠️ Not recording! Press 's' to start a new episode.")
                else:
                    logger.warning(f"❓ Unknown command: '{cmd}'")
        except KeyboardInterrupt:
            logger.info("⚡ Recorder interrupted by user")

    def _run_subscriber_mode(self) -> None:
        logger.info("🎧 Recorder running (waiting for commands)")
        try:
            while True:
                if self.is_recording:
                    stats = self.get_statistics()
                    logger.info(
                        f"📹 Recording episode {stats['current_episode_num']}: "
                        f"{stats['transitions_in_episode']} transitions"
                    )
                time.sleep(5.0)
        except KeyboardInterrupt:
            logger.info("⚡ Recorder interrupted by user")

    def _run_pedal_mode(self) -> None:
        if not PYNPUT_AVAILABLE:
            logger.error("❌ Pedal mode requires pynput. Install with: pip install pynput")
            return
        logger.info("🎹 Recorder running in pedal mode")
        logger.info(
            "🎮 Pedal controls: Hold 'a' for 1s = start, 'b' for 1s = end, 'c' for 1s = discard"
        )
        logger.info("Press 'esc' to quit\n")
        self.pedal_running = True
        check_thread = threading.Thread(target=self._check_pedal_hold_duration, daemon=True)
        check_thread.start()
        try:
            with pynput_keyboard.Listener(
                on_press=self._on_pedal_key_press, on_release=self._on_pedal_key_release
            ) as listener:
                while self.pedal_running:
                    if self.is_recording:
                        stats = self.get_statistics()
                        logger.info(
                            f"📹 Recording episode {stats['current_episode_num']}: "
                            f"{stats['transitions_in_episode']} transitions"
                        )
                    else:
                        logger.info("⏸️  Idle - Hold 'a' for 1s to start recording")
                    time.sleep(5.0)
                    if not listener.running:
                        break
        except KeyboardInterrupt:
            logger.info("⚡ Recorder interrupted by user")
        finally:
            self.pedal_running = False
            logger.info("👋 Exiting pedal mode...")

    def _on_pedal_key_press(self, key) -> None:
        try:
            if hasattr(key, "char") and key.char:
                c = key.char.lower()
                if c in {"a", "b", "c"}:
                    with self.pedal_key_lock:
                        self.pedal_key_press_times.setdefault(c, time.time())
        except AttributeError:
            pass

    def _on_pedal_key_release(self, key) -> bool:
        try:
            if hasattr(key, "char") and key.char:
                c = key.char.lower()
                with self.pedal_key_lock:
                    self.pedal_key_press_times.pop(c, None)
        except AttributeError:
            pass
        if PYNPUT_AVAILABLE and key == pynput_keyboard.Key.esc:
            self.pedal_running = False
            return False
        return True

    def _check_pedal_hold_duration(self) -> None:
        while self.pedal_running:
            now = time.time()
            with self.pedal_key_lock:
                fired = []
                for c, t0 in list(self.pedal_key_press_times.items()):
                    if now - t0 >= self.pedal_hold_duration:
                        if c == "a" and not self.is_recording:
                            self.start_episode()
                        elif c == "b" and self.is_recording:
                            self.end_episode()
                        elif c == "c" and self.is_recording:
                            self.discard_episode()
                        fired.append(c)
                for c in fired:
                    self.pedal_key_press_times.pop(c, None)
            time.sleep(0.1)

    # ─── Rerun indicator ───────────────────────────────────────────────────

    def _show_rerun_indicator(self, status: str, info: Dict[str, Any]) -> None:
        if not self.show_rerun or not RERUN_AVAILABLE:
            return
        color = {"start": [0, 255, 0], "end": [0, 128, 255], "discard": [255, 0, 0]}.get(status, [128, 128, 128])
        rect_size = 5000.0

        lines = []
        if status == "start":
            lines.append(f"🎬 RECORDING STARTED - Episode {info.get('episode_num', 'N/A')}")
            lines.append(f"📁 Directory: {info.get('directory', 'N/A')}")
            lines.append(f"📊 Record Rate: {info.get('record_rate', 'N/A')} Hz")
            lines.append(f"📝 Metadata: {info.get('metadata', 'None')}")
            label = f"🎬 RECORDING STARTED - Episode {info.get('episode_num', 'N/A')}"
        elif status == "end":
            lines.append(f"💾 EPISODE SAVED - Episode {info.get('episode_num', 'N/A')}")
            lines.append(f"📁 Directory: {info.get('directory', 'N/A')}")
            lines.append(f"📊 Transitions: {info.get('transitions', 'N/A')}")
            lines.append(f"⏱️  Duration: {info.get('duration', 'N/A')}s")
            lines.append(f"📈 Avg Rate: {info.get('avg_rate', 'N/A')} Hz")
            lines.append(f"🎯 Total Episodes: {info.get('total_episodes', 'N/A')}")
            lines.append(f"📦 Total Transitions: {info.get('total_transitions', 'N/A')}")
            label = f"💾 EPISODE SAVED - Episode {info.get('episode_num', 'N/A')}"
        elif status == "discard":
            lines.append(f"🗑️ EPISODE DISCARDED - Episode {info.get('episode_num', 'N/A')}")
            lines.append(f"📁 Directory: {info.get('directory', 'N/A')}")
            lines.append(f"📊 Transitions: {info.get('transitions', 'N/A')}")
            lines.append(f"⏱️  Duration: {info.get('duration', 'N/A')}s")
            lines.append(f"📈 Avg Rate: {info.get('avg_rate', 'N/A')} Hz")
            lines.append("⚠️  Data was NOT saved")
            label = f"🗑️ EPISODE DISCARDED - Episode {info.get('episode_num', 'N/A')}"
        else:
            label = f"[{status.upper()}] ep={info.get('episode_num', '?')}"

        try:
            rr.log("status_indicator/background", rr.Boxes3D(
                half_sizes=[[rect_size, rect_size, rect_size]],
                centers=[[0, 0, 0]],
                colors=[color],
                quaternions=[0, 0, 0, 1],
                fill_mode="solid",
                labels=[label],
                show_labels=True,
            ))
            rr.log("status_indicator/text", rr.TextLog(
                "\n".join(lines),
                level=rr.TextLogLevel.INFO,
            ))
        except Exception as e:
            logger.debug(f"Failed to show rerun indicator: {e}")

    # ─── Stats + cleanup ───────────────────────────────────────────────────

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_transitions": self.total_transitions,
            "total_episodes": self.total_episodes,
            "current_episode_num": self.episode_num,
            "is_recording": self.is_recording,
            "transitions_in_episode": self.transitions_in_episode,
        }

    def cleanup(self) -> None:
        if self.record_mode == "pedal":
            self.pedal_running = False
        if self.is_recording:
            self.end_episode()
        # Subclasses shut down the robot; base does not hold a reference.
        logger.info(f"{self.__class__.__name__} shutdown: {self.total_episodes} episodes, "
                    f"{self.total_transitions} transitions")
