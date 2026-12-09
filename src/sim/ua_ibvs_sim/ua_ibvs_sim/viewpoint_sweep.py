#!/usr/bin/env python3
"""Drive the arm through a grid of viewpoints and stamp each dwell in SIM time.

    ros2 run ua_ibvs_sim viewpoint_sweep --ros-args -p dwell_sim_s:=6.0

WHY THIS EXISTS
---------------
`occlusion_meter` measures fruit-pixel occlusion from wherever the camera
happens to be. Run at the arm's spawn pose it produced a number that could not
characterise a canopy: MEASURED 2026-09-09, only **3 of 16 anchors** ever
entered the frame, so "median occlusion 0.594" described one viewpoint, not the
crop. A canopy configuration cannot be compared against another on that.

The binding constraint is the FIELD OF VIEW, not the meter's 12 px floor. At the
640x360 / hfov 1.481 rad camera this was measured with (D-55 replaced it; the
Gemini 305 renders 640x400 at 94 deg, a wider frustum) the focal length was
350.2 px, so the floor is
reached only at a range of 4.3-5.2 m for this cultivar's 24.1-29.1 mm fruit --
far outside a workspace that is under 2 m. The vertical FOV is 54.4 deg, which
at a 0.4 m working range spans 0.41 m of a crop 1.50 m tall. One viewpoint can
hold at most about a quarter of the crop, and no floor change fixes that. So the
camera has to move.

WHAT IT DOES
------------
Walks a coarse grid of joint offsets about the arm's nominal configuration,
settles at each on the velocity interface, and writes one row per viewpoint:
the sim-time window it dwelled, the camera pose in world, and the joint vector.
`occlusion_meter` runs alongside writing its own sim-stamped samples; the two
are joined on `t_sim` afterwards. Nothing here reads the meter, and the meter
does not know this exists.

SIM TIME THROUGHOUT. Dwell length, settle timeout and the emitted windows are
all sim seconds, so the sweep is identical on a fast machine and a slow one.
Wall clock appears only as a safety cap on a settle that is not converging.
"""
import csv
import math
import os
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

try:
    import tf2_ros
except ImportError:                                        # pragma: no cover
    tf2_ros = None


class ViewpointSweep(Node):
    def __init__(self):
        super().__init__("viewpoint_sweep")
        self.set_parameters([Parameter("use_sim_time", value=True)])
        d = self.declare_parameter
        d("out_csv", os.environ.get("SWEEP_CSV", "/tmp/viewpoints.csv"))
        d("camera_frame", "camera_left_optical_frame")
        d("world_frame", "world")
        #: Nominal configuration. Defaults to the potato_arm spawn pose, which
        #: is what the description is rendered at; check_holds_pose asserts it.
        d("nominal_q", [0.0, -2.0995, 2.7322, 1.3708, 0.0])
        #: THE ARM JOINTS, BY NAME AND IN THE CONTROLLER'S ORDER. It must match
        #: `arm_velocity_controller`'s own `joints` list in
        #: config/controllers_potato_arm.yaml, because the command is a bare
        #: Float64MultiArray with no names in it. Selecting "everything in
        #: /joint_states that is not a finger" does NOT work here: this rig's
        #: gripper joints are called `gripper` and `gripper_mimic`, so a
        #: name-prefix filter silently appends two entries and every command
        #: lands on the wrong joint.
        d("arm_joints", ["base_z", "base_y", "shoulder_y", "elbow_y", "wrist_rot"])
        #: THE GRID. Offsets in radians applied to the joints named below. A
        #: coarse product is deliberate: this is a canopy characterisation, not
        #: a trajectory study, and every extra viewpoint costs dwell_sim_s of
        #: sim time on a machine that is renderer bound.
        d("sweep_joints", [0, 1, 3])
        d("sweep_offsets_j0", [-0.35, 0.0, 0.35])      # base yaw: sweep across
        d("sweep_offsets_j1", [-0.20, 0.0, 0.20])      # shoulder: raise / lower
        d("sweep_offsets_j3", [-0.25, 0.25])           # wrist pitch: look up/down
        d("dwell_sim_s", 6.0)
        d("settle_tol_rad", 0.03)
        d("settle_timeout_sim_s", 20.0)
        d("settle_gain", 1.6)
        d("max_speed", 0.6)
        d("wall_cap_s", 3600.0)

        p = lambda n: self.get_parameter(n).value          # noqa: E731
        self.p = p
        self.q = None
        self.names = None
        self.cmd = self.create_publisher(
            Float64MultiArray, "/arm_velocity_controller/commands", 1)
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self.tf_buf = tf2_ros.Buffer() if tf2_ros else None
        self.tf_lis = tf2_ros.TransformListener(self.tf_buf, self) if tf2_ros else None

    # ------------------------------------------------------------------ util
    def _on_js(self, msg):
        if self.names is None:
            want = list(self.p("arm_joints"))
            missing = [n for n in want if n not in msg.name]
            if missing:
                self.get_logger().error(
                    "/joint_states does not carry %s. It has %s. Refusing to "
                    "guess an order: the command is a nameless array and a "
                    "wrong order drives the wrong joint."
                    % (missing, list(msg.name)))
                return
            self.names = want
        idx = [msg.name.index(n) for n in self.names]
        self.q = np.array([msg.position[i] for i in idx], float)

    def sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_sim(self, seconds):
        """Spin for `seconds` of SIM time, with a wall-clock escape."""
        import time as _t
        t0, w0 = self.sim_now(), _t.time()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.sim_now() - t0 >= seconds:
                return True
            if _t.time() - w0 > max(120.0, seconds * 200.0):
                self.get_logger().warn(
                    "spin_sim(%.1f) gave up after %.0f wall s with %.2f sim s "
                    "elapsed -- the clock is not advancing"
                    % (seconds, _t.time() - w0, self.sim_now() - t0))
                return False

    def camera_pose(self):
        if self.tf_buf is None:
            return None
        try:
            t = self.tf_buf.lookup_transform(
                self.p("world_frame"), self.p("camera_frame"),
                rclpy.time.Time())
        except Exception:                                  # noqa: BLE001
            return None
        tr, r = t.transform.translation, t.transform.rotation
        # yaw/pitch of the optical axis, for reporting the viewpoint's aim
        x, y, z, w = r.x, r.y, r.z, r.w
        fwd = (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
        return (tr.x, tr.y, tr.z,
                math.atan2(fwd[1], fwd[0]),
                math.asin(max(-1.0, min(1.0, -fwd[2]))))

    def settle(self, target):
        """P-control to `target` on the velocity interface. SIM-time budget."""
        tol, gain = self.p("settle_tol_rad"), self.p("settle_gain")
        vmax = self.p("max_speed")
        t0 = self.sim_now()
        worst = float("inf")
        while rclpy.ok() and self.sim_now() - t0 < self.p("settle_timeout_sim_s"):
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.q is None:
                continue
            err = target - self.q
            worst = float(np.max(np.abs(err)))
            if worst < tol:
                break
            v = np.clip(gain * err, -vmax, vmax)
            self.cmd.publish(Float64MultiArray(data=[float(x) for x in v]))
        # A velocity controller HOLDS its last command (the development notes: an
        # uncommanded velocity controller is what cost the first pick), so the
        # arm must be explicitly stopped or it drifts through the dwell.
        self.cmd.publish(Float64MultiArray(data=[0.0] * len(self.q)))
        return worst

    # ------------------------------------------------------------------ main
    def run(self):
        self.get_logger().info("waiting for /joint_states ...")
        while rclpy.ok() and self.q is None:
            rclpy.spin_once(self, timeout_sec=0.2)
        nom = np.asarray(self.p("nominal_q"), float)
        if len(nom) != len(self.q):
            nom = self.q.copy()
            self.get_logger().warn(
                "nominal_q has %d entries but the arm reports %d joints; "
                "sweeping about the CURRENT pose instead"
                % (len(self.p("nominal_q")), len(self.q)))
        grid = []
        for a in self.p("sweep_offsets_j0"):
            for b in self.p("sweep_offsets_j1"):
                for c in self.p("sweep_offsets_j3"):
                    q = nom.copy()
                    for j, off in zip(self.p("sweep_joints"), (a, b, c)):
                        if j < len(q):
                            q[j] += off
                    grid.append(q)
        self.get_logger().info(
            "sweeping %d viewpoints, dwell %.1f SIM s each (%.0f sim s total)"
            % (len(grid), self.p("dwell_sim_s"),
               len(grid) * (self.p("dwell_sim_s") + 4.0)))

        out = open(self.p("out_csv"), "w", newline="")
        w = csv.writer(out)
        w.writerow(["viewpoint", "t_start_sim", "t_end_sim", "settle_err_rad",
                    "cam_x", "cam_y", "cam_z", "cam_yaw", "cam_pitch", "q"])
        for i, q in enumerate(grid):
            err = self.settle(q)
            cam = self.camera_pose()
            t0 = self.sim_now()
            self.spin_sim(self.p("dwell_sim_s"))
            t1 = self.sim_now()
            row = [i, "%.4f" % t0, "%.4f" % t1, "%.4f" % err]
            row += (["%.5f" % v for v in cam] if cam else ["", "", "", "", ""])
            row += [" ".join("%.4f" % v for v in q)]
            w.writerow(row)
            out.flush()
            self.get_logger().info(
                "viewpoint %2d/%d  sim %.1f-%.1f s  settle err %.4f rad  cam %s"
                % (i + 1, len(grid), t0, t1, err,
                   "(%.3f, %.3f, %.3f)" % cam[:3] if cam else "TF UNAVAILABLE"))
        out.close()
        self.get_logger().info("sweep complete -> %s" % self.p("out_csv"))


def main(args=None):
    rclpy.init(args=args)
    n = ViewpointSweep()
    try:
        n.run()
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
