import os
import signal
import sys
import threading
import time
import types
from types import SimpleNamespace as NS

from lerobot_robot_piper import PiperFollower, PiperFollowerConfig
from lerobot_robot_piper.piper_follower import (
    GRIPPER_RANGE_MM,
    JOINT_LIMITS_DEG,
    apply_slew_limit,
    clamp_to_limits,
)


# --- config / schema -------------------------------------------------------


def test_config_defaults():
    cfg = PiperFollowerConfig()
    assert cfg.can_port == "piper_left"
    assert cfg.unit == "deg"
    assert cfg.max_relative_target is None
    assert cfg.speed_rate == 50
    assert cfg.rest_position_deg == {
        "joint_1.pos": 0.113,
        "joint_2.pos": -2.135,
        "joint_3.pos": -0.377,
        "joint_4.pos": 0.701,
        "joint_5.pos": 33.602,
        "joint_6.pos": 0.0,
        "gripper.pos": 0.1,
    }


def test_features_schema():
    robot = PiperFollower(PiperFollowerConfig())
    expected = [f"joint_{i}.pos" for i in range(1, 7)] + ["gripper.pos"]
    assert list(robot.action_features) == expected
    # observation has the same joint/gripper keys (plus cameras, none here)
    for k in expected:
        assert k in robot.observation_features


# --- clamp_to_limits -------------------------------------------------------


def test_clamp_over_and_under_limits():
    goal = {"joint_1": 999.0, "joint_3": 999.0, "gripper": 999.0}
    out = clamp_to_limits(goal)
    assert out["joint_1"] == JOINT_LIMITS_DEG["joint_1"][1]  # clamped to upper
    assert out["joint_3"] == JOINT_LIMITS_DEG["joint_3"][1]  # joint_3 upper is 0.0
    assert out["gripper"] == GRIPPER_RANGE_MM[1]


def test_clamp_leaves_in_range_untouched():
    goal = {"joint_1": 10.0, "gripper": 35.0}
    out = clamp_to_limits(goal)
    assert out["joint_1"] == 10.0
    assert out["gripper"] == 35.0


def test_clamp_does_not_mutate_input():
    goal = {"joint_1": 999.0}
    clamp_to_limits(goal)
    assert goal["joint_1"] == 999.0


# --- apply_slew_limit ------------------------------------------------------


def test_slew_limits_large_jump():
    goal = {"joint_1": 100.0}
    current = {"joint_1": 0.0}
    out = apply_slew_limit(goal, current, max_delta=5.0)
    assert out["joint_1"] == 5.0  # capped to current + max_delta


def test_slew_allows_small_move():
    goal = {"joint_1": 3.0}
    current = {"joint_1": 0.0}
    out = apply_slew_limit(goal, current, max_delta=5.0)
    assert out["joint_1"] == 3.0


def test_slew_negative_direction():
    goal = {"joint_2": -100.0}
    current = {"joint_2": 0.0}
    out = apply_slew_limit(goal, current, max_delta=5.0)
    assert out["joint_2"] == -5.0


def test_slew_ignores_keys_without_current():
    goal = {"joint_1": 100.0, "joint_6": 50.0}
    current = {"joint_1": 0.0}  # no joint_6
    out = apply_slew_limit(goal, current, max_delta=5.0)
    assert out["joint_1"] == 5.0
    assert out["joint_6"] == 50.0  # untouched (no reference position)


# --- safe moves / final stop (fake SDK, no hardware) ------------------------


class FakePiperSDK:
    """First-order lag toward the last JointCtrl target (0.001 deg). Optional wall on joint_2."""

    def __init__(
        self, start_deg=(0, 0, 0, 0, 0, 0), grip_mm=0.0, wall_j2=None, status=0x00
    ):
        self.q = [float(v) for v in start_deg]
        self.tgt = list(self.q)
        self.grip = grip_mm
        self.t = time.monotonic()
        self.wall_j2 = wall_j2
        self.status = status
        self.calls = []
        self.joint_cmds = []
        self.enabled = False

    def _step(self):
        now = time.monotonic()
        k = min(1.0, (now - self.t) / 0.05)
        self.t = now
        if self.status == 0x01:  # damping: frozen in this fake
            return
        self.q = [q + (g - q) * k for q, g in zip(self.q, self.tgt)]
        if self.wall_j2 is not None and self.q[1] < self.wall_j2:
            self.q[1] = self.wall_j2

    # SDK surface used by the plugin
    def ConnectPort(self):
        self.calls.append("ConnectPort")

    def EnablePiper(self):
        self.calls.append("EnablePiper")
        return True

    def EnableArm(self, motor_num=7):
        self.calls.append("EnableArm")
        self.enabled = True

    def GetArmEnableStatus(self):
        return [self.enabled] * 6

    def GetArmStatus(self):
        return NS(time_stamp=1.0, arm_status=NS(ctrl_mode=0x01, arm_status=self.status))

    def GetArmJointMsgs(self):
        self._step()
        return NS(
            joint_state=NS(
                **{f"joint_{i + 1}": int(q * 1000) for i, q in enumerate(self.q)}
            )
        )

    def GetArmGripperMsgs(self):
        return NS(gripper_state=NS(grippers_angle=int(self.grip * 1000)))

    def MotionCtrl_1(self, estop, track, teach):
        self.calls.append(("MotionCtrl_1", estop))
        if estop == 0x01:
            self.status = 0x01
        elif estop == 0x02:
            self.status = 0x00

    def MotionCtrl_2(self, *a):
        pass

    def JointCtrl(self, *j):
        self._step()
        self.tgt = [v / 1000.0 for v in j]
        self.joint_cmds.append((time.monotonic(), list(self.tgt)))

    def GripperCtrl(self, *a):
        self.calls.append(("GripperCtrl",) + a)

    def DisableArm(self, *a):
        self.calls.append("DisableArm")


def _robot(fake, **cfg):
    cfg.setdefault("safe_move_peak_deg_s", 120.0)
    robot = PiperFollower(PiperFollowerConfig(**cfg))
    robot.piper = fake
    robot._is_connected = True
    return robot


REACH = (20.0, 40.0, -30.0, 0.0, 45.0, 0.0)


def test_rest_move_peak_speed_and_damp_final_stop():
    fake = FakePiperSDK(start_deg=REACH)
    robot = _robot(fake)
    robot.disconnect()
    rest = clamp_to_limits(
        {k.removesuffix(".pos"): v for k, v in robot.config.rest_position_deg.items()}
    )
    assert all(abs(fake.q[i] - rest[f"joint_{i + 1}"]) < 1.0 for i in range(6))
    speeds = [
        max(abs(b[1][i] - a[1][i]) for i in range(6)) / max(b[0] - a[0], 1e-3)
        for a, b in zip(fake.joint_cmds, fake.joint_cmds[1:])
    ]
    cmds = fake.joint_cmds
    path_speed = max(abs(cmds[-1][1][1] - cmds[0][1][1]), 1.0)  # sanity: it did move
    assert path_speed > 30
    # peak commanded speed ~ safe_move_peak_deg_s (allow timer jitter)
    assert sorted(speeds)[int(0.95 * len(speeds))] <= 120.0 * 1.3
    assert ("MotionCtrl_1", 0x01) in fake.calls
    assert "DisableArm" not in fake.calls
    assert not robot._is_connected


def test_disable_final_stop_keeps_old_behaviour():
    fake = FakePiperSDK(start_deg=REACH)
    _robot(fake, final_stop="disable").disconnect()
    assert "DisableArm" in fake.calls
    assert ("MotionCtrl_1", 0x01) not in fake.calls


def test_blocked_rest_move_holds_and_does_not_release():
    fake = FakePiperSDK(start_deg=REACH, wall_j2=30.0)
    robot = _robot(fake)
    assert robot._move_to_rest() == "blocked"
    assert abs(fake.tgt[1] - 30.0) < 3.0  # holding at the wall, not pushing through it
    fake2 = FakePiperSDK(start_deg=REACH, wall_j2=30.0)
    _robot(fake2).disconnect()
    assert "DisableArm" not in fake2.calls and ("MotionCtrl_1", 0x01) not in fake2.calls


def test_ctrl_c_during_rest_move_is_ignored():
    fake = FakePiperSDK(start_deg=REACH)
    robot = _robot(fake)
    threading.Timer(0.4, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    assert robot._move_to_rest() == "ok"  # no KeyboardInterrupt, move finished
    assert (
        signal.getsignal(signal.SIGINT) is signal.default_int_handler
    )  # handler restored


def test_connect_resumes_from_estop(monkeypatch):
    fake = FakePiperSDK(start_deg=(0, 0, 0, 0, 0, 0), status=0x01)
    monkeypatch.setitem(
        sys.modules,
        "piper_sdk",
        types.SimpleNamespace(C_PiperInterface_V2=lambda port: fake),
    )
    robot = PiperFollower(PiperFollowerConfig())
    robot.connect()
    assert ("MotionCtrl_1", 0x02) in fake.calls
    assert fake.calls.index(("MotionCtrl_1", 0x02)) < fake.calls.index("EnableArm")


def test_connect_does_not_resume_when_normal(monkeypatch):
    fake = FakePiperSDK(status=0x00)
    monkeypatch.setitem(
        sys.modules,
        "piper_sdk",
        types.SimpleNamespace(C_PiperInterface_V2=lambda port: fake),
    )
    PiperFollower(PiperFollowerConfig()).connect()
    assert ("MotionCtrl_1", 0x02) not in fake.calls
