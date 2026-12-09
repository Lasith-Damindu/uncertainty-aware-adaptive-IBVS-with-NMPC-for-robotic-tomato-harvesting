#!/usr/bin/env python3
"""pick_truth_logger -- one CSV row per pick attempt, scored against Gazebo.

A PURE OBSERVER. It commands nothing and the sequencer does not know it is
there, so a run with it and a run without it are the same run.

What a row answers: where did perception say the fruit was, where was the
nearest fruit really, how far apart are those two and in which direction, and
what happened to the attempt.

  perceived target   /grasp_sequencer/fsm_state (target_xyz, base_link)
  true fruit centre  the simulator's link poses (LinkPoseCache, WORLD frame)
  joints             /joint_states
  finger load        /gripper/{left,right}/load, peak |F| per sequencer stage
  outcome            picks_succeeded in fsm_state, or the sequencer's own
                     ERROR line on /rosout, quoted verbatim as the reason

FRAMES. The perceived target is in base_link and the truth is in WORLD. The
offset between them is DERIVED at every pick start from one link both sides
agree on -- the simulator's `jaw_link` pose minus the same point from forward
kinematics -- rather than copied from the launch arguments, so it stays right
when the base moves. `base_yaw_world` is still a parameter because one point
cannot observe a rotation.

ERROR DECOMPOSITION. error = truth - perceived, split along the camera's line
of sight to the perceived target at pick start:
  depth_err_m    signed component along the ray (+ = fruit is farther)
  lateral_err_m  magnitude of what is left, perpendicular to the ray
A range/extrinsic fault shows up in the first, a blob-centre fault in the
second.

Rows are written and flushed the moment an attempt ends, so a SIGKILL loses at
most the attempt in flight; SIGINT writes that one too, marked `incomplete`.
"""
import csv
import json
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import WrenchStamped
from rcl_interfaces.msg import Log
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from potato_arm_kinematics import arm_kin as K
from visual_servo_core import vs_common as V

from ua_ibvs_sim.link_poses import LinkPoseCache

LATCHED = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)

ARM_JOINTS = ("base_z", "base_y", "shoulder_y", "elbow_y", "wrist_rot")

COLUMNS = (
    ["pick", "target_id", "outcome", "reason", "last_stage",
     "t_start_sim_s", "t_end_sim_s",
     "perceived_x_m", "perceived_y_m", "perceived_z_m",
     "truth_name", "truth_x_m", "truth_y_m", "truth_z_m",
     "err_norm_m", "lateral_err_m", "depth_err_m",
     "err_x_m", "err_y_m", "err_z_m",
     "second_truth_name", "second_truth_dist_m",
     "base_x_world_m", "base_y_world_m", "base_z_world_m"]
    + ["q_start_%s_rad" % j for j in ARM_JOINTS]
    + ["q_end_%s_rad" % j for j in ARM_JOINTS]
    + ["jaw_end_x_m", "jaw_end_y_m", "jaw_end_z_m",
       "jaw_end_to_perceived_m", "jaw_end_to_truth_m",
       "truth_displaced_m", "min_limit_margin_rad", "min_limit_joint",
       "peak_load_left_N", "peak_load_right_N",
       "peak_load_free_N", "peak_load_grasp_N",
       "peak_load_by_stage_json", "fruit_contacted"])


class PickTruthLogger(Node):
    def __init__(self):
        super().__init__("pick_truth_logger")
        d = self.declare_parameter
        d("output_csv", "")
        d("output_dir", "results/pick_truth")
        d("sequencer", "grasp_sequencer")
        d("fruit_prefix", "fruit_")
        d("jaw_link", "jaw_center_link")
        d("base_yaw_world", 0.0)
        d("gripper_len_m", K.GRIPPER_LEN_DEFAULT)
        # Stages counted as "the jaw is meant to be touching fruit". Load in
        # every other stage is reported as free-motion load.
        d("grasp_stages", ["grasp", "advance", "close", "detach", "retreat"])
        p = lambda n: self.get_parameter(n).value          # noqa: E731

        self.seq = p("sequencer")
        self.fruit_prefix = p("fruit_prefix")
        self.jaw_link = p("jaw_link")
        self.base_yaw = float(p("base_yaw_world"))
        self.gripper_len = float(p("gripper_len_m"))
        self.grasp_stages = set(p("grasp_stages"))

        path = p("output_csv") or os.path.join(
            p("output_dir"), time.strftime("pick_truth_%Y%m%d_%H%M%S.csv"))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = os.path.abspath(path)
        self._fh = open(self.path, "w", newline="")
        self._csv = csv.DictWriter(self._fh, fieldnames=COLUMNS)
        self._csv.writeheader()
        self._fh.flush()

        self.q = None
        self.stage = "init"
        self.pick = None            # the attempt in flight, or None
        self._attempted = 0
        self._succeeded = 0
        self.rows = 0

        self.poses = LinkPoseCache(self)
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self.create_subscription(String, "/%s/fsm_state" % self.seq,
                                 self._on_fsm, LATCHED)
        self.create_subscription(String, "/%s/stage" % self.seq,
                                 self._on_stage, LATCHED)
        self.create_subscription(Log, "/rosout", self._on_log, 100)
        for side in ("left", "right"):
            self.create_subscription(
                WrenchStamped, "/gripper/%s/load" % side,
                lambda m, s=side: self._on_load(s, m), 20)
            self.create_subscription(
                Contacts, "/gripper/%s/contacts" % side, self._on_contacts, 20)
        self.get_logger().info("pick_truth_logger: writing %s" % self.path)

    # ------------------------------------------------------------- helpers
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _base_off(self):
        """WORLD position of base_link, from the jaw link both frames share."""
        jaw_w = self.poses.position(self.jaw_link)
        if jaw_w is None or self.q is None:
            return None
        return np.asarray(jaw_w, float) - self._rot(
            K.jaw_position(self.q, self.gripper_len))

    def _rot(self, v):
        c, s = np.cos(self.base_yaw), np.sin(self.base_yaw)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])

    def _to_base(self, p_world, base_off):
        v = np.asarray(p_world, float) - base_off
        c, s = np.cos(-self.base_yaw), np.sin(-self.base_yaw)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])

    def _fruit_base(self, base_off):
        return {n: self._to_base(p, base_off)
                for n, p in self.poses.matching(self.fruit_prefix).items()
                if not n.endswith(("_visual", "_collision"))}

    # ----------------------------------------------------------- callbacks
    def _on_js(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if all(j in pos for j in ARM_JOINTS):
            self.q = np.array([pos[j] for j in ARM_JOINTS])

    def _on_stage(self, msg):
        # "<stage>|<detail>": only the stage name keys the per-stage peaks.
        self.stage = msg.data.split("|")[0].strip() or self.stage

    def _on_load(self, side, msg):
        if self.pick is None:
            return
        f = msg.wrench.force
        n = float(np.sqrt(f.x * f.x + f.y * f.y + f.z * f.z))
        pk = self.pick
        pk["peak_" + side] = max(pk["peak_" + side], n)
        pk["by_stage"][self.stage] = max(pk["by_stage"].get(self.stage, 0.0), n)

    def _on_contacts(self, msg):
        if self.pick is None:
            return
        for c in msg.contacts:
            for name in (c.collision1.name, c.collision2.name):
                model = name.split("::")[0]
                if model.startswith(self.fruit_prefix):
                    self.pick["contacted"].add(model)

    def _on_log(self, msg):
        if msg.name != self.seq or self.pick is None:
            return
        # rclpy exposes the Log.msg level constants as single BYTES.
        if msg.level >= int.from_bytes(Log.ERROR, "little"):
            self._end("failed", msg.msg)

    def _on_fsm(self, msg):
        try:
            s = json.loads(msg.data)
        except ValueError:
            return
        attempted = int(s.get("picks_attempted", 0))
        succeeded = int(s.get("picks_succeeded", 0))
        if succeeded > self._succeeded:
            self._succeeded = succeeded
            self._end("success", "")
        if attempted > self._attempted:
            self._attempted = attempted
            self._end("incomplete", "next pick began with no verdict")
            self._begin(attempted, s)
        elif s.get("state") in ("done", "idle") and self.pick is not None:
            self._end("incomplete", "sequencer reached %s with no verdict"
                      % s.get("state"))

    # ------------------------------------------------------- attempt record
    def _begin(self, index, s):
        xyz = s.get("target_xyz")
        base_off = self._base_off()
        if xyz is None or base_off is None or self.q is None:
            self.get_logger().warn(
                "pick %d: cannot score it (target_xyz=%s, joints=%s, %s pose=%s)"
                % (index, xyz, self.q is not None, self.jaw_link,
                   base_off is not None))
            return
        perceived = np.asarray(xyz, float)
        fruit = self._fruit_base(base_off)
        ranked = sorted(fruit, key=lambda n: np.linalg.norm(fruit[n] - perceived))
        pk = dict(index=index, target_id=s.get("target"), t0=self._now(),
                  perceived=perceived, base_off=base_off, q0=self.q.copy(),
                  peak_left=0.0, peak_right=0.0, by_stage={}, contacted=set(),
                  truth_name=None, truth=None, second=None)
        if ranked:
            pk["truth_name"], pk["truth"] = ranked[0], fruit[ranked[0]]
            if len(ranked) > 1:
                pk["second"] = (ranked[1], float(
                    np.linalg.norm(fruit[ranked[1]] - perceived)))
        self.pick = pk
        if pk["truth"] is not None:
            e = pk["truth"] - perceived
            self.get_logger().info(
                "pick %d target %s: perceived %s, nearest truth %s %s, |err| %.4f m"
                % (index, pk["target_id"], np.round(perceived, 4),
                   pk["truth_name"], np.round(pk["truth"], 4), np.linalg.norm(e)))

    def _end(self, outcome, reason):
        pk, self.pick = self.pick, None
        if pk is None:
            return
        row = dict.fromkeys(COLUMNS, "")
        f = lambda v: "%.5f" % v                           # noqa: E731
        row.update(pick=pk["index"], target_id=pk["target_id"], outcome=outcome,
                   reason=reason, last_stage=self.stage,
                   t_start_sim_s="%.3f" % pk["t0"], t_end_sim_s="%.3f" % self._now())
        for a, v in zip("xyz", pk["perceived"]):
            row["perceived_%s_m" % a] = f(v)
        for a, v in zip("xyz", pk["base_off"]):
            row["base_%s_world_m" % a] = f(v)
        for j, v in zip(ARM_JOINTS, pk["q0"]):
            row["q_start_%s_rad" % j] = f(v)

        q = self.q if self.q is not None else pk["q0"]
        jaw = K.jaw_position(q, self.gripper_len)
        for j, v in zip(ARM_JOINTS, q):
            row["q_end_%s_rad" % j] = f(v)
        for a, v in zip("xyz", jaw):
            row["jaw_end_%s_m" % a] = f(v)
        row["jaw_end_to_perceived_m"] = f(np.linalg.norm(pk["perceived"] - jaw))
        margin = np.minimum(q - V.LIMITS[:len(q), 0], V.LIMITS[:len(q), 1] - q)
        i = int(np.argmin(margin))
        row["min_limit_margin_rad"], row["min_limit_joint"] = f(margin[i]), ARM_JOINTS[i]

        if pk["truth"] is not None:
            truth, e = pk["truth"], pk["truth"] - pk["perceived"]
            _, p_cam = V.camera_pose(pk["q0"])
            ray = pk["perceived"] - p_cam
            ray = ray / max(float(np.linalg.norm(ray)), 1e-9)
            depth = float(e @ ray)
            row.update(truth_name=pk["truth_name"], err_norm_m=f(np.linalg.norm(e)),
                       depth_err_m=f(depth),
                       lateral_err_m=f(np.linalg.norm(e - depth * ray)))
            for a, v, ev in zip("xyz", truth, e):
                row["truth_%s_m" % a], row["err_%s_m" % a] = f(v), f(ev)
            row["jaw_end_to_truth_m"] = f(np.linalg.norm(truth - jaw))
            now_w = self.poses.position(pk["truth_name"])
            base_off = self._base_off()
            if now_w is not None and base_off is not None:
                row["truth_displaced_m"] = f(np.linalg.norm(
                    self._to_base(now_w, base_off) - truth))
        if pk["second"]:
            row["second_truth_name"] = pk["second"][0]
            row["second_truth_dist_m"] = f(pk["second"][1])

        by_stage = pk["by_stage"]
        free = [v for k, v in by_stage.items() if k not in self.grasp_stages]
        grasp = [v for k, v in by_stage.items() if k in self.grasp_stages]
        row.update(peak_load_left_N="%.3f" % pk["peak_left"],
                   peak_load_right_N="%.3f" % pk["peak_right"],
                   peak_load_free_N="%.3f" % max(free) if free else "",
                   peak_load_grasp_N="%.3f" % max(grasp) if grasp else "",
                   peak_load_by_stage_json=json.dumps(
                       {k: round(v, 3) for k, v in sorted(by_stage.items())}),
                   fruit_contacted=" ".join(sorted(pk["contacted"])))
        self._csv.writerow(row)
        self._fh.flush()
        self.rows += 1
        self.get_logger().info(
            "pick %s %s (%s): lateral %s m, depth %s m, peak load L %s / R %s N"
            % (row["pick"], outcome, reason or "-", row["lateral_err_m"],
               row["depth_err_m"], row["peak_load_left_N"], row["peak_load_right_N"]))

    def close(self):
        self._end("incomplete", "logger stopped during the attempt")
        self._fh.close()


def main():
    rclpy.init()
    node = PickTruthLogger()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        print("pick_truth_logger: %d row(s) in %s" % (node.rows, node.path))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
