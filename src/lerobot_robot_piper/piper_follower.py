import contextlib
import logging
import math
import signal
import threading
import time
from functools import cached_property
from typing import Any

import numpy as np

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.processor import RobotAction, RobotObservation
from lerobot.robots.robot import Robot
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError

from .config_piper_follower import PiperFollowerConfig

logger = logging.getLogger(__name__)

# Piper joint limits in degrees
JOINT_LIMITS_DEG = {
    "joint_1": (-150.0, 150.0),
    "joint_2": (0.0, 180.0),
    "joint_3": (-170.0, 0.0),
    "joint_4": (-100.0, 100.0),
    "joint_5": (-70.0, 70.0),
    "joint_6": (-120.0, 120.0),
}
GRIPPER_RANGE_MM = (0.0, 100.0)  # hardware max_range_config=100 (was 70)

JOINT_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]


def clamp_to_limits(goal_deg: dict[str, float]) -> dict[str, float]:
    """Clamp joint positions (deg) and gripper (mm) to the Piper's safe ranges.

    Keys are bare joint names (``joint_1`` .. ``joint_6``) and ``gripper``.
    """
    out = dict(goal_deg)
    for name, (lo, hi) in JOINT_LIMITS_DEG.items():
        if name in out:
            out[name] = float(np.clip(out[name], lo, hi))
    if "gripper" in out:
        out["gripper"] = float(np.clip(out["gripper"], *GRIPPER_RANGE_MM))
    return out


def apply_slew_limit(
    goal_deg: dict[str, float], current_deg: dict[str, float], max_delta: float
) -> dict[str, float]:
    """Limit each joint/gripper move to ``±max_delta`` per step, relative to ``current_deg``.

    Only keys present in both ``goal_deg`` and ``current_deg`` are limited. This is the
    per-step slew-rate guard against sudden large commands (sensor glitch, leader jump).
    """
    out = dict(goal_deg)
    for name in out:
        if name in current_deg:
            diff = float(np.clip(out[name] - current_deg[name], -max_delta, max_delta))
            out[name] = current_deg[name] + diff
    return out


class PiperFollower(Robot):
    """LeRobot-compatible driver for AgileX Piper robot arm.

    Units at API level:
      - Joint positions: degrees
      - Gripper position: mm (stroke)

    The piper_sdk uses 0.001 degree and 0.001 mm internally.
    """

    config_class = PiperFollowerConfig
    name = "piper_follower"

    def __init__(self, config: PiperFollowerConfig):
        super().__init__(config)
        self.config = config
        self.piper: Any = None  # piper_sdk C_PiperInterface_V2, set on connect()
        self._is_connected = False
        self.cameras = make_cameras_from_configs(config.cameras)

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        features: dict[str, type | tuple] = {
            f"{name}.pos": float for name in JOINT_NAMES
        }
        features["gripper.pos"] = float
        for cam_name in self.cameras:
            cam_cfg = self.config.cameras[cam_name]
            features[cam_name] = (cam_cfg.height, cam_cfg.width, 3)
        return features

    @cached_property
    def action_features(self) -> dict[str, type]:
        features: dict[str, type] = {f"{name}.pos": float for name in JOINT_NAMES}
        features["gripper.pos"] = float
        return features

    @property
    def is_connected(self) -> bool:
        return self._is_connected and all(
            cam.is_connected for cam in self.cameras.values()
        )

    @property
    def is_calibrated(self) -> bool:
        return True

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        from piper_sdk import C_PiperInterface_V2

        self.piper = C_PiperInterface_V2(self.config.can_port)
        self.piper.ConnectPort()
        self._resume_if_estopped()

        # Enable all motors using EnablePiper (blocks until confirmed)
        logger.info("Enabling Piper arm...")
        self._enable_confirmed()

        # Prevent startup rush: the arm controller remembers the last
        # JointCtrl target from the previous session. If we enable MOVE_J
        # at full speed, it rushes to that old position.
        # Fix: enable at minimum speed, immediately send hold-in-place to
        # overwrite the stale target, then ramp up to normal speed.
        joint_msgs = self.piper.GetArmJointMsgs()
        js = joint_msgs.joint_state

        # Start MOVE_J at 1% speed — even if the stale target fires, movement is minimal
        self.piper.MotionCtrl_2(0x01, 0x01, 1, 0xAD)

        # Immediately overwrite stale target with current position (send multiple
        # times to ensure at least one is processed before the stale command)
        for _ in range(5):
            self.piper.JointCtrl(
                js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6
            )
        time.sleep(0.1)

        # Now safe to switch to normal speed
        self.piper.MotionCtrl_2(0x01, 0x01, self.config.speed_rate, 0xAD)

        # Enable gripper
        gripper_msgs = self.piper.GetArmGripperMsgs()
        current_grip = abs(gripper_msgs.gripper_state.grippers_angle)
        self.piper.GripperCtrl(current_grip, self.config.gripper_effort, 0x01, 0)

        for cam in self.cameras.values():
            cam.connect()

        self._is_connected = True
        logger.info("PiperFollower connected on %s", self.config.can_port)

        if self.config.go_home_on_connect:
            self._move_to_home()

    def _move_to_home(self) -> None:
        """Safe move (brake, peak-speed smoothstep, watchdog) to home_position_deg after connect."""
        logger.info("Moving to home position...")
        try:
            res = self._safe_move(self.config.home_position_deg, "home")
            logger.info("Home move: %s", res)
        except Exception as e:
            logger.warning("Failed to reach home position: %s", e)

    def _arm_status(self, wait_s: float = 2.0):
        """Fresh 0x2A1 status (ctrl_mode, arm_status), or None if no feedback arrived within wait_s."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait_s:
            try:
                st = self.piper.GetArmStatus()
                if float(getattr(st, "time_stamp", 0) or 0) > 0:
                    return int(st.arm_status.ctrl_mode), int(st.arm_status.arm_status)
            except Exception as e:
                logger.debug("arm status unavailable: %s", e)
            time.sleep(0.05)
        return None

    def _resume_if_estopped(self) -> None:
        """If the arm reports e-stop (arm_status 0x01, e.g. left in damping by final_stop="damp"),
        send the resume (MotionCtrl_1 emergency_stop=0x02). Waits for real status feedback first."""
        st = self._arm_status(2.0)
        if st is None:
            logger.warning(
                "No arm status feedback in 2 s: sending resume (0x02) anyway."
            )
        elif st[1] != 0x01:
            return
        else:
            logger.warning(
                "Piper reports E-STOP (damping): sending resume (0x02) before enabling."
            )
        self.piper.MotionCtrl_1(0x02, 0, 0)
        time.sleep(0.5)

    def _enable_confirmed(self, timeout_s: float = 5.0, stable_s: float = 1.0) -> None:
        """Re-send EnableArm(7) until all six joint drivers report enabled continuously for stable_s.
        (EnablePiper() alone returned a stale True right after the damping stop, then the drivers dropped out.)"""
        t0 = time.monotonic()
        ok_since = None
        last_send = -1.0
        sends = 0
        en = None
        while time.monotonic() - t0 < timeout_s:
            now = time.monotonic()
            try:
                en = list(self.piper.GetArmEnableStatus())
            except Exception as e:
                logger.debug("enable status unavailable: %s", e)
                en = None
            if en is not None and len(en) == 6 and all(en) and sends > 0:
                ok_since = ok_since or now
                if now - ok_since >= stable_s:
                    logger.info(
                        "Piper arm enabled (all 6 joint drivers on for %.1f s, %d enable command(s)).",
                        stable_s,
                        sends,
                    )
                    return
            else:
                ok_since = None
                if now - last_send >= 0.2:
                    self.piper.EnableArm(7)
                    last_send = now
                    sends += 1
            time.sleep(0.02)
        raise RuntimeError(
            f"Failed to enable all 6 Piper joint drivers in {timeout_s:.0f} s (status {en})"
        )

    def _check_enabled(self) -> None:
        """Called from send_action: re-enable if a joint driver dropped out (joints would silently stop following)."""
        now = time.monotonic()
        if now - getattr(self, "_en_check_t", 0.0) < 0.25:
            return
        self._en_check_t = now
        try:
            en = list(self.piper.GetArmEnableStatus())
        except Exception:
            return
        if len(en) == 6 and not all(en):
            if now - getattr(self, "_en_warn_t", 0.0) > 2.0:
                logger.warning("Joint driver(s) not enabled %s: re-enabling.", en)
                self._en_warn_t = now
            self.piper.EnableArm(7)

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def _read_arm_deg(self) -> dict[str, float]:
        """Joint angles (deg) + gripper (mm) straight from CAN. Never touches cameras,
        so it keeps working when a camera dies (needed for the safe return to rest)."""
        joint_msgs = self.piper.GetArmJointMsgs()
        gripper_msgs = self.piper.GetArmGripperMsgs()
        js = joint_msgs.joint_state
        # SDK returns 0.001 degree / 0.001 mm
        vals = [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6]
        out = {f"{n}.pos": v / 1000.0 for n, v in zip(JOINT_NAMES, vals)}
        out["gripper.pos"] = gripper_msgs.gripper_state.grippers_angle / 1000.0
        return out

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        arm = self._read_arm_deg()
        j1, j2, j3, j4, j5, j6 = (arm[f"{n}.pos"] for n in JOINT_NAMES)
        grip = arm["gripper.pos"]

        if self.config.unit == "rad":
            j1 = math.radians(j1)
            j2 = math.radians(j2)
            j3 = math.radians(j3)
            j4 = math.radians(j4)
            j5 = math.radians(j5)
            j6 = math.radians(j6)
            grip = grip / 1000.0  # mm → meters

        obs: RobotObservation = {
            "joint_1.pos": j1,
            "joint_2.pos": j2,
            "joint_3.pos": j3,
            "joint_4.pos": j4,
            "joint_5.pos": j5,
            "joint_6.pos": j6,
            "gripper.pos": grip,
        }

        for cam_key, cam in self.cameras.items():
            obs[cam_key] = cam.read_latest()

        return obs

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        return self._send_action_impl(action)

    def _send_action_impl(self, action: RobotAction) -> RobotAction:
        """send_action without the connected-check (which also requires every camera),
        so the safe return to rest still works after a camera failure."""
        goal = {
            key.removesuffix(".pos"): val
            for key, val in action.items()
            if key.endswith(".pos")
        }

        # If unit is rad, convert to degrees for internal processing
        if self.config.unit == "rad":
            for name in JOINT_NAMES:
                if name in goal:
                    goal[name] = math.degrees(goal[name])
            if "gripper" in goal:
                goal["gripper"] = goal["gripper"] * 1000.0  # meters → mm

        # Clamp to joint limits (always in degrees)
        goal = clamp_to_limits(goal)

        self._check_enabled()

        # Safety: limit relative movement per step (in degrees)
        if self.config.max_relative_target is not None:
            # current arm state in deg/mm, read from CAN only (no camera dependency)
            max_delta = self.config.max_relative_target
            if self.config.unit == "rad":
                max_delta = math.degrees(max_delta)
            arm = self._read_arm_deg()
            current_deg = {k.removesuffix(".pos"): v for k, v in arm.items()}
            goal = apply_slew_limit(goal, current_deg, max_delta)

        if self.config.use_mit_mode:
            # MIT mode: send per-joint (pos, vel, kp, kd, t_ref). pos_ref in radians.
            # move_mode=0x04 (MOVE M) per SDK demo V2_piper_ctrl_joint_mit.py.
            self.piper.MotionCtrl_2(0x01, 0x04, 0, 0xAD)
            for i, name in enumerate(JOINT_NAMES):
                self.piper.JointMitCtrl(
                    motor_num=i + 1,
                    pos_ref=math.radians(goal.get(name, 0.0)),
                    vel_ref=0.0,
                    kp=self.config.joint_kp,
                    kd=self.config.joint_kd,
                    t_ref=0.0,
                )
        else:
            # Position control: firmware's internal high-kp controller.
            # 0xAD here is trajectory smoothing flag in MOVE J context (see doc/03).
            j = [int(round(goal.get(name, 0.0) * 1000)) for name in JOINT_NAMES]
            self.piper.MotionCtrl_2(0x01, 0x01, self.config.speed_rate, 0xAD)
            self.piper.JointCtrl(j[0], j[1], j[2], j[3], j[4], j[5])

        # Gripper: convert mm to 0.001 mm
        gripper_val = int(round(goal.get("gripper", 0.0) * 1000))
        self.piper.GripperCtrl(abs(gripper_val), self.config.gripper_effort, 0x01, 0)

        return {
            f"{name}.pos": goal.get(name, 0.0) for name in JOINT_NAMES + ["gripper"]
        }

    def disconnect(self) -> None:
        # Not decorated with @check_if_not_connected: is_connected also requires every camera,
        # and a dead camera must NOT stop the arm from returning to rest before power-off.
        if not self._is_connected or self.piper is None:
            raise DeviceNotConnectedError(
                f"{self.__class__.__name__} is not connected."
            )
        # Move to rest position before releasing the arm to prevent it from dropping
        res = self._move_to_rest()

        if res == "blocked":
            logger.error(
                "Rest move was BLOCKED: the arm is left ENABLED and holding where it is. "
                "Support it and power it off by hand."
            )
        elif self.config.final_stop == "damp" and res == "ok":
            self._damp_and_wait()
            self.piper.GripperCtrl(0, 0, 0x00, 0)
        else:  # "disable", or the rest move failed (CAN error): old behaviour
            self.piper.DisableArm()
            self.piper.GripperCtrl(0, 0, 0x00, 0)
        for cam in self.cameras.values():
            try:
                cam.disconnect()
            except Exception as e:  # dead camera: still finish shutting the rest down
                logger.warning("camera disconnect failed: %s", e)
        self._is_connected = False
        logger.info("PiperFollower disconnected.")

    _CONTROL_RATE = 100.0  # Hz
    _MIN_DURATION = 0.3  # seconds
    _SETTLE_DEG = 1.0
    _SETTLE_S = 1.5

    def _get_current_deg(self) -> dict[str, float]:
        """Current joint positions in degrees (gripper mm). CAN only, no cameras."""
        return self._read_arm_deg()

    def _send_action_deg(self, action_deg: dict[str, float]) -> None:
        """Send action in degrees, converting if unit=rad."""
        if self.config.unit == "rad":
            action = {}
            for k, v in action_deg.items():
                if k == "gripper.pos":
                    action[k] = v / 1000.0  # mm → meters
                else:
                    action[k] = math.radians(v)
        else:
            action = action_deg
        self._send_action_impl(action)

    @contextlib.contextmanager
    def _shield_sigint(self, label: str):
        """During a safe move, Ctrl-C only logs a message instead of aborting the move half-way
        (main thread only; signal handlers cannot be changed from other threads)."""
        if threading.current_thread() is not threading.main_thread():
            yield
            return

        def _handler(*_):
            logger.warning(
                "Ctrl-C ignored: moving to %s, please wait (cut the power for an emergency).",
                label,
            )

        prev = signal.signal(signal.SIGINT, _handler)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, prev)

    def _safe_move(self, target: dict[str, float], label: str) -> str:
        """Brake, then smoothstep (deg/mm) to ``target`` with peak joint speed
        ``safe_move_peak_deg_s``, watching tracking error. Returns "ok" or "blocked"."""
        cfg = self.config
        keys = [f"{n}.pos" for n in JOINT_NAMES] + ["gripper.pos"]
        jkeys = keys[:6]
        dt = 1.0 / self._CONTROL_RATE
        # what the arm can actually reach (send_action clamps to the limits; e.g. rest joint_2 -2.1 -> 0.0)
        clamped = clamp_to_limits(
            {k.removesuffix(".pos"): v for k, v in target.items()}
        )
        target = {k: clamped[k.removesuffix(".pos")] for k in keys}
        with self._shield_sigint(label):
            # 1. brake: target follows the measured pose
            current = self._get_current_deg()
            t_end = time.monotonic() + cfg.safe_move_brake_s
            while time.monotonic() < t_end:
                current = self._get_current_deg()
                self._send_action_deg(current)
                time.sleep(dt)

            # 2. smoothstep, peak speed = 1.5 x mean speed
            max_delta = max(abs(target[k] - current[k]) for k in jkeys)
            duration = max(
                1.5 * max_delta / cfg.safe_move_peak_deg_s, self._MIN_DURATION
            )
            steps = max(int(duration * self._CONTROL_RATE), 1)
            lag_since = None
            t_next = time.monotonic()
            for i in range(steps):
                t = (i + 1) / steps
                t = t * t * (3 - 2 * t)  # smoothstep
                action = {k: current[k] + t * (target[k] - current[k]) for k in keys}
                self._send_action_deg(action)
                # 3. watchdog
                now_deg = self._get_current_deg()
                lag = max(abs(now_deg[k] - action[k]) for k in jkeys)
                if lag > cfg.safe_move_track_deg:
                    lag_since = lag_since or time.monotonic()
                    if time.monotonic() - lag_since > cfg.safe_move_stuck_s:
                        hold = self._get_current_deg()
                        self._send_action_deg(hold)
                        worst = max(jkeys, key=lambda k: abs(now_deg[k] - action[k]))
                        logger.error(
                            "Move to %s BLOCKED: %s lags its command by %.0f deg; holding here.",
                            label,
                            worst.removesuffix(".pos"),
                            lag,
                        )
                        return "blocked"
                else:
                    lag_since = None
                t_next += dt
                time.sleep(max(0.0, t_next - time.monotonic()))

            # settle (watchdog still on: a short / fast path can end before the stuck time)
            t_end = time.monotonic() + self._SETTLE_S
            while time.monotonic() < t_end:
                self._send_action_deg(dict(target))
                now_deg = self._get_current_deg()
                err = max(abs(now_deg[k] - target[k]) for k in jkeys)
                if err < self._SETTLE_DEG:
                    break
                if err > cfg.safe_move_track_deg:
                    lag_since = lag_since or time.monotonic()
                    if time.monotonic() - lag_since > cfg.safe_move_stuck_s:
                        self._send_action_deg(self._get_current_deg())
                        logger.error(
                            "Move to %s BLOCKED while settling (error %.0f deg); holding here.",
                            label,
                            err,
                        )
                        return "blocked"
                else:
                    lag_since = None
                time.sleep(dt)
            err = max(abs(self._get_current_deg()[k] - target[k]) for k in jkeys)
            logger.info("Reached %s (max joint error %.2f deg).", label, err)
            return "ok"

    def _move_to_rest(self) -> str:
        """Safe move to rest_position_deg before releasing the arm. Returns "ok", "blocked" or "failed"."""
        logger.info("Moving to rest position...")
        try:
            return self._safe_move(self.config.rest_position_deg, "rest")
        except Exception as e:
            logger.warning("Failed to reach rest position: %s", e)
            return "failed"

    def _damp_and_wait(self, max_s: float = 4.0, still_deg: float = 0.2) -> None:
        """Firmware quick stop (damping), then wait until the arm has settled (or max_s)."""
        jkeys = [f"{n}.pos" for n in JOINT_NAMES]
        start = self._get_current_deg()
        self.piper.MotionCtrl_1(0x01, 0, 0)
        t0 = time.monotonic()
        prev = start
        while time.monotonic() - t0 < max_s:
            time.sleep(0.25)
            cur = self._get_current_deg()
            if (
                max(abs(cur[k] - prev[k]) for k in jkeys) < still_deg
                and time.monotonic() - t0 > 0.5
            ):
                break
            prev = cur
        end = self._get_current_deg()
        logger.info(
            "Damping: settled after %.1fs, joint change %s deg (connect() resumes it next time).",
            time.monotonic() - t0,
            [round(end[k] - start[k], 1) for k in jkeys],
        )
