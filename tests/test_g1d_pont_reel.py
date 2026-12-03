from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import threading
import time
import unittest
from typing import Any

import mujoco

ROOT_DIR: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "mujoco") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "mujoco"))

import g1d_pont_reel as pont
from ik_grasp_planner import compute_case_gripper_targets


class TestPontReelSafety(unittest.TestCase):
    """Safety tests for joint bounds, rate limits, stale state hold, and gripper sizing."""

    def test_case_gripper_never_exceeds_ouverture_max(self) -> None:
        raw: dict[str, Any] = json.loads((ROOT_DIR / "config" / "cases_plateau9.json").read_text())
        for key, entry in raw["cases"].items():
            targets = compute_case_gripper_targets(
                case_size_xy_m=tuple(entry["taille"]),
                angle_mors_deg=float(entry.get("angle_mors", 0.0)),
                case_max_opening_m=float(entry["ouverture_max"]),
                object_diam_m=float(entry["cylindre"][0]),
            )
            self.assertLessEqual(
                targets.pre_open_m,
                float(entry["ouverture_max"]) + 1e-6,
                msg=f"case {key} exceeded ouverture_max",
            )
            self.assertGreaterEqual(targets.q_close, 0.0)

    def test_joint_limits_clamping_and_velocity_limit(self) -> None:
        bridge: pont.G1DRealBridge = pont.G1DRealBridge("lo", domain_id=1, envoyer=False)
        with bridge._lock:
            bridge._published = {mid: 0.0 for mid in pont.JOINT_LIMITS}
            bridge._targets = dict(bridge._published)
            bridge._t_state = time.monotonic()

        bridge.set_target(33, 99.0)
        self.assertEqual(bridge._targets[33], 5.2)
        bridge.set_target(33, -5.0)
        self.assertEqual(bridge._targets[33], 0.0)

        bridge.set_target(26, 1.5)
        t_pub: threading.Thread = threading.Thread(target=bridge.publish_loop, daemon=True)
        t_pub.start()
        time.sleep(0.05)
        bridge.stop()
        t_pub.join(timeout=1.0)
        q_after: float = bridge.published_pose()[26]
        self.assertGreater(q_after, 0.0)
        self.assertLessEqual(q_after, 0.08)

    def test_stale_lowstate_holds_pose(self) -> None:
        bridge: pont.G1DRealBridge = pont.G1DRealBridge("lo", domain_id=1, envoyer=False)
        with bridge._lock:
            bridge._published = {mid: 0.25 for mid in pont.JOINT_LIMITS}
            bridge._targets = {mid: 1.0 for mid in pont.JOINT_LIMITS}
            bridge._t_state = time.monotonic() - 1.0

        t_pub: threading.Thread = threading.Thread(target=bridge.publish_loop, daemon=True)
        t_pub.start()
        time.sleep(0.05)
        bridge.stop()
        t_pub.join(timeout=1.0)
        self.assertAlmostEqual(bridge.published_pose()[26], 0.25, places=6)

    def test_blocked_arm_raises_runtime_error(self) -> None:
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_

        bridge: pont.G1DRealBridge = pont.G1DRealBridge("lo", domain_id=1, envoyer=True)
        ls_msg = unitree_hg_msg_dds__LowState_()
        with bridge._lock:
            bridge._state = ls_msg
            bridge._t_state = time.monotonic()
            bridge._published = {mid: 0.50 for mid in pont.JOINT_LIMITS}
            bridge._targets = {mid: 0.50 for mid in pont.JOINT_LIMITS}
        t_pub: threading.Thread = threading.Thread(target=bridge.publish_loop, daemon=True)
        t_pub.start()
        try:
            with self.assertRaises(RuntimeError):
                pont.wait_until_reached(
                    bridge,
                    t_pub,
                    {22: 0.50},
                    timeout_s=2.0,
                    stall_tol_rad=0.25,
                    stall_timeout_s=0.15,
                )
        finally:
            bridge.stop()
            t_pub.join(timeout=1.0)

    def test_safe_shutdown_return_skip_and_error_reporting(self) -> None:
        bridge: pont.G1DRealBridge = pont.G1DRealBridge("lo", domain_id=1, envoyer=False)
        with bridge._lock:
            bridge._published = {mid: 0.0 for mid in pont.JOINT_LIMITS}
            bridge._targets = dict(bridge._published)
            bridge._t_state = time.monotonic()

        dead_thread: threading.Thread = threading.Thread(target=lambda: None)
        dead_thread.start()
        dead_thread.join(timeout=1.0)

        import numpy as np

        start_pose: dict[int, float] = dict(bridge._published)
        q_clear: np.ndarray = np.zeros(7, dtype=float)
        q_above: np.ndarray = np.ones(7, dtype=float) * 0.3

        errs_done: list[str] = pont.safe_shutdown_return(
            bridge, dead_thread, start_pose, "right", q_clear, q_above, in_cell=False, needs_return=False
        )
        self.assertEqual(errs_done, [])

        errs_dead: list[str] = pont.safe_shutdown_return(
            bridge, dead_thread, start_pose, "right", q_clear, q_above, in_cell=False, needs_return=True
        )
        self.assertEqual(len(errs_dead), 1)
        self.assertIn("ClearReturn", errs_dead[0])


class TestPontAgainstMujocoLoopback(unittest.TestCase):
    """Run g1d_pont_reel.py --envoyer against a MuJoCo simulator reading rt/lowcmd."""

    def test_pont_envoyer_case7_above_against_mujoco_dds(self) -> None:
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

        xml_path: pathlib.Path = ROOT_DIR / "mujoco" / "unitree_G1_D_plateau.xml"
        model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(xml_path))
        data: mujoco.MjData = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)

        ChannelFactoryInitialize(1, "lo")
        pub_ls = ChannelPublisher("rt/lowstate", LowState_)
        pub_ls.Init()
        ls_msg = unitree_hg_msg_dds__LowState_()
        ls_msg.mode_machine = 1

        rx_count: list[int] = [0]
        last_cmd: dict[int, float] = {}
        lock: threading.Lock = threading.Lock()

        def on_cmd(msg: Any) -> None:
            with lock:
                rx_count[0] += 1
                for mid in pont.RIGHT_ARM_MOTORS:
                    last_cmd[mid] = float(msg.motor_cmd[mid].q)
                last_cmd[pont.RIGHT_GRIPPER_MOTOR] = float(msg.motor_cmd[pont.RIGHT_GRIPPER_MOTOR].q)

        sub_lc = ChannelSubscriber("rt/lowcmd", LowCmd_)
        sub_lc.Init(on_cmd, 10)

        right_q_idx: list[int] = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"right_{s}")])
            for s in pont.ARM_SUFFIXES
        ]
        stop_ev: threading.Event = threading.Event()

        def sim_loop() -> None:
            while not stop_ev.is_set():
                with lock:
                    for idx, mid in enumerate(pont.RIGHT_ARM_MOTORS):
                        if mid in last_cmd:
                            data.qpos[right_q_idx[idx]] = last_cmd[mid]
                mujoco.mj_forward(model, data)
                for idx, mid in enumerate(pont.RIGHT_ARM_MOTORS):
                    ls_msg.motor_state[mid].q = float(data.qpos[right_q_idx[idx]])
                ls_msg.motor_state[pont.RIGHT_GRIPPER_MOTOR].q = last_cmd.get(pont.RIGHT_GRIPPER_MOTOR, 5.2)
                pub_ls.Write(ls_msg)
                time.sleep(0.01)

        t_sim: threading.Thread = threading.Thread(target=sim_loop, daemon=True)
        t_sim.start()
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT_DIR / "g1d_pont_reel.py"),
                    "--interface",
                    "lo",
                    "--domain",
                    "1",
                    "--case",
                    "7",
                    "--jusqua",
                    "Above",
                    "--envoyer",
                ],
                input="\n",
                text=True,
                capture_output=True,
                timeout=25,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertGreater(rx_count[0], 100)
            self.assertIn("stage=Above", proc.stdout)
        finally:
            stop_ev.set()
            t_sim.join(timeout=1.0)


if __name__ == "__main__":
    unittest.main()
