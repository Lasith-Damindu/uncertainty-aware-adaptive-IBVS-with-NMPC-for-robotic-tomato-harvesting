#!/usr/bin/env python3
"""Record every state element of a pick-and-place run into one .xlsx workbook.

openpyxl IS OPTIONAL, AND ITS ABSENCE MUST NOT COST THE RUN. If the module is
missing the same tables are written as one CSV per sheet, into a directory
named after the workbook, and the node says so at WARN. It previously logged
an ERROR and returned, which on this Jetson -- where openpyxl is not installed
-- meant every pick_place run recorded nothing at all while a
"pipeline_recorder: will write ..." line in the log said otherwise. See
`write`.

WHY A WORKBOOK AND NOT A BAG. A rosbag is the right tool for replaying a run;
it is the wrong tool for reading one. What this rig actually needs answering
after a trial -- where was the fruit, when did the servo converge, what was the
joint state at the moment the jaws closed, how far did the planned path differ
from the executed one, how hard did the pedicel have to be pulled -- are all
table questions, and they cross topics. So this node joins the topics on TIME
and lays them out as sheets that open in Excel/LibreOffice with no ROS
installed anywhere.

WHAT IS AND IS NOT SAMPLED. /joint_states arrives far faster than anything here
needs, so it is decimated to ~joint_rate_hz; everything event-shaped (stage
changes, the verdict, servo ticks, detections, abscission events) is recorded
in full, because those are exactly the rows you go looking for. The decimation
rate is recorded in the run_info sheet so a reader can tell a gap from a pause.

TIME IS SIMULATED TIME. Every column named t_sim is /clock seconds since the
recorder started, which is the only clock the controllers see -- the Jetson
runs this world well below real time and wall-clock timestamps would imply a
control rate that never happened.

The workbook is written when the verdict lands, and again on shutdown. Rows are
buffered in memory: a run is a few thousand rows, and rewriting a zip archive
every tick would cost more than the simulation.

ROS 2 PORT NOTES (docs/migration/ROS2_PORT.md M-32)
----------------------------------------------------
* `/gazebo/model_states` -> ua_ibvs_sim.link_poses.LinkPoseCache, and the fruit
  are matched by the `fruit_` prefix rather than `tomato_` because the crop is
  now spawned as independent models by fruit_field.
* `rospy.on_shutdown` has no ROS 2 equivalent. `write()` is called from the
  result callback (as it already was) and again from an atexit hook, and it is
  IDEMPOTENT so being called twice is harmless -- a run that ends by Ctrl-C
  still gets its workbook.
* `rospy.Timer(..., oneshot=True)` -> a one-shot rclpy timer that cancels
  itself on first fire.
* THE ABSCISSION SHEET IS NEW, because the quantity it records did not exist
  under Classic. The pedicel is now a real joint with a ripeness-dependent
  detachment threshold (ROS2_PORT.md M-30), so "how much tension did this pick
  need, against how much the fruit could take" is a measurable per-fruit result
  and it is the one number that distinguishes a ripe pick from an unripe one.
"""
import atexit
import csv
import datetime
import os
import re
import threading

import numpy as np
import rclpy
from visual_servo_core import node_runtime as RT
from geometry_msgs.msg import WrenchStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String

from potato_arm_kinematics import arm_kin as K
from potato_arm_msgs.msg import PotatoDetectionArray
# The abscission node's event format is parsed by ua_ibvs_sim.abscission_events,
# the package that publishes it. This file used to carry its own regex for an
# older "detach|fruit|F=..N >= thr=..N|..|k=..|damping=.." format and silently
# dropped every detachment (readiness T1.3).
from ua_ibvs_sim.abscission_events import FIELDS as ABSC_FIELDS
from ua_ibvs_sim.abscission_events import parse_detach_event
from ua_ibvs_sim.link_poses import LinkPoseCache
from visual_servo_core import vs_common as V
from visual_servo_core import joint_spec  # noqa: E402

# "e_uv=(+0.8,+11.2)px e_r=+0.5px Z~0.212 cond=92.0  CONVERGED"
SERVO_RE = re.compile(
    r"e_uv=\(([-+0-9.]+),([-+0-9.]+)\)px\s+e_r=([-+0-9.]+)px\s+"
    r"Z~([0-9.]+)\s+cond=([0-9.eE+]+)")



class Recorder(Node):

    def __init__(self):
        super().__init__("pipeline_recorder")
        d = self.declare_parameter
        d("method", "ibvs")
        d("scene", "unknown")
        d("arm", "unknown")
        d("out_dir", os.path.join(os.path.expanduser("~"), "potato_arm_runs"))
        d("filename", "")
        d("joint_rate_hz", 10.0)
        d("fruit_rate_hz", 2.0)
        d("fruit_prefix", "fruit_")

        def p(n):
            return self.get_parameter(n).value

        self.method = p("method")
        self.scene = p("scene")
        self.arm = p("arm")
        self.out_dir = os.path.expanduser(p("out_dir"))
        self.joint_rate = float(p("joint_rate_hz"))
        self.fruit_rate = float(p("fruit_rate_hz"))
        self.fruit_prefix = p("fruit_prefix")
        name = p("filename") or ("run_%s_%s_%s.xlsx" % (
            self.method, self.scene,
            datetime.datetime.now().strftime("%Y%m%d_%H%M%S")))
        self.path = os.path.join(self.out_dir, name)

        self.t0 = None
        self.joints, self.dets, self.servo = [], [], []
        self.stages, self.fruit, self.absc = [], [], []
        # PER-GRASP CONTACT METRICS (Phase 4, MATH_SPEC Part 13).
        # `grasps` is one row per grasp ATTEMPT, opened at the `close` stage
        # and closed at `retreat`/`lift`. An attempt is recorded even when
        # nothing was touched -- a row of zeros with contact_time 0.000 is the
        # signature of a KNOCK, and suppressing it would hide exactly the
        # failure this instrumentation exists to expose.
        self.grasps = []
        self._grasp_open = None
        self.pad_force = [0.0, 0.0]
        self.pad_slip = [0.0, 0.0]
        self.tac_rows = []
        self.wrist = None
        self._acc = None
        self.result = ""
        self.planned = self.executed = None
        self.converged_at = None
        self._last_joint = -1e9
        self._last_fruit = -1e9
        self._written = False
        self._lock = threading.Lock()
        self._result_timer = None

        # D-16 Option B phase 2: the arm's vocabulary, resolved once.

        self.joint_names = self._resolve_joints()


        self.create_subscription(JointState, "/joint_states", self._on_js, 5)
        self.create_subscription(PotatoDetectionArray, "~/detections",
                                 self._on_det, 5)
        self.create_subscription(String, "~/servo_state", self._on_servo, 20)
        self.create_subscription(Bool, "~/converged", self._on_conv, 5)
        self.create_subscription(String, "~/stage", self._on_stage, 20)
        self.create_subscription(String, "~/result", self._on_result, 5)
        self.create_subscription(Path, "~/planned_path", self._on_planned, 2)
        self.create_subscription(Path, "~/executed_path", self._on_executed, 2)
        self.create_subscription(String, "~/abscission", self._on_absc, 20)
        # Phase 4. Remapped in the launch file to tactile_node's outputs; if
        # tactile_node is not running these never fire and every grasp row is
        # written as TODO(measure) rather than as zero -- an unmeasured value
        # and a measured zero are different claims.
        # THE CONTROL INPUT u(t). This recorder logged STATE (joint_states),
        # OUTPUT (detections, servo error) and the commanded jaw PATH, but
        # never the command actually sent to the plant, so the dataset had no
        # input and no system-identification value. This is the exact topic
        # CommandPublisher writes, in the controller's own units and joint
        # order -- the same order _resolve_joints() reads off the controller,
        # because a Float64MultiArray carries no names (D-16).
        self.u_rows = []
        self.create_subscription(Float64MultiArray,
                                 "/arm_velocity_controller/commands",
                                 self._on_u, 20)
        self.create_subscription(Float64MultiArray, "~/pad_force",
                                 self._on_pad_force, 20)
        self.create_subscription(Float64MultiArray, "~/pad_slip",
                                 self._on_pad_slip, 20)
        self.create_subscription(WrenchStamped, "~/wrist_wrench",
                                 self._on_wrist, 20)
        self.poses = LinkPoseCache(self)
        self.create_timer(1.0 / max(self.fruit_rate, 1e-6), self._sample_fruit)

        # ROS 2 has no on_shutdown hook. atexit covers Ctrl-C and a clean
        # rclpy.shutdown alike, and write() is idempotent so the result-driven
        # write and this one cannot produce two half-files.
        atexit.register(self.write)
        self.get_logger().info("pipeline_recorder: will write %s" % self.path)

    # ------------------------------------------------------------------ clock
    def _t(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = now
        return now - self.t0

    # -------------------------------------------------------------- callbacks

    def _resolve_joints(self):
        """This arm's joint names, from the controller that receives commands.

        D-16 Option B phase 2: the vocabulary is no longer a module constant.
        Falls back to vs_common.JOINT_ORDER and says so ONCE -- never per
        message -- so a node started without a controller_manager (hardware, or
        a bring-up race) still runs the potato_arm exactly as before instead of
        refusing to exist.
        """
        try:
            names, _limits = joint_spec.resolve(self)
            self.get_logger().info(
                "joints resolved from the controller: %s" % names)
            return names
        except Exception as exc:                                # noqa: BLE001
            self.get_logger().warning(
                "could not resolve this arm's joints (%s). Falling back to the "
                "potato_arm vocabulary %s. This is correct for arm:=potato_arm "
                "and WRONG for any other arm -- see DESIGN_DECISIONS D-16."
                % (exc, list(V.JOINT_ORDER)))
            return list(V.JOINT_ORDER)

    def _on_js(self, m):
        t = self._t()
        if t - self._last_joint < 1.0 / max(self.joint_rate, 1e-6):
            return
        self._last_joint = t
        idx = {n: i for i, n in enumerate(m.name)}
        if not all(j in idx for j in self.joint_names):
            return
        q = np.array([m.position[idx[j]] for j in self.joint_names])
        jaw = K.jaw_position(q, K.GRIPPER_LEN_DEFAULT)
        row = [round(t, 4)]
        row += [round(float(m.position[idx[j]]), 6) for j in self.joint_names]
        for extra in ("gripper", "gripper_mimic"):
            row.append(round(float(m.position[idx[extra]]), 6)
                       if extra in idx else None)
        row += [round(float(jaw[0]), 6), round(float(jaw[1]), 6),
                round(float(jaw[2]), 6),
                round(float(np.degrees(V.tool_pitch(q))), 4)]
        # Effort is what tells a jammed arm from a moving one, and it is the
        # first thing to look at when a leg "arrived" but the fruit did not.
        row += [round(float(m.effort[idx[j]]), 4)
                if idx.get(j) is not None and len(m.effort) > idx[j] else None
                for j in self.joint_names]
        with self._lock:
            self.joints.append(row)

    def _on_det(self, m):
        t = self._t()
        rows = []
        for i, dd in enumerate(m.detections):
            r_px = 0.25 * ((dd.u_max - dd.u_min) + (dd.v_max - dd.v_min))
            rows.append([
                round(t, 4), i, dd.class_name, round(float(dd.confidence), 4),
                round(float(dd.u_center), 2), round(float(dd.v_center), 2),
                round(float(dd.u_min), 1), round(float(dd.v_min), 1),
                round(float(dd.u_max), 1), round(float(dd.v_max), 1),
                round(float(r_px), 3), bool(dd.table_frame_valid),
                round(float(dd.table_x_m), 5) if dd.table_frame_valid else None,
                round(float(dd.table_y_m), 5) if dd.table_frame_valid else None,
                round(float(dd.table_z_m), 5) if dd.table_frame_valid else None,
                round(float(dd.long_axis_m), 5),
                round(float(dd.axis_angle_deg), 2),
                bool(dd.axis_angle_measured)])
        with self._lock:
            self.dets.extend(rows)

    def _on_servo(self, m):
        t = self._t()
        g = SERVO_RE.search(m.data)
        with self._lock:
            if g:
                self.servo.append([round(t, 4), float(g.group(1)),
                                   float(g.group(2)), float(g.group(3)),
                                   float(g.group(4)), float(g.group(5)),
                                   "CONVERGED" in m.data, m.data])
            else:
                self.servo.append([round(t, 4), None, None, None, None, None,
                                   "CONVERGED" in m.data, m.data])

    def _on_conv(self, m):
        if m.data and self.converged_at is None:
            self.converged_at = self._t()

    def _on_stage(self, m):
        # opened at `close`, shut at the first stage after it
        _n = m.data.split("|")[0]
        if _n == "close":
            self._open_grasp(self._t(),
                             m.data.split("|", 1)[1] if "|" in m.data else "")
        elif _n in ("retreat", "lift", "done", "harvest_done") \
                and self._grasp_open is not None:
            self._close_grasp(self._t(), _n)
        parts = m.data.split("|", 1)
        with self._lock:
            self.stages.append([round(self._t(), 4), parts[0],
                                parts[1] if len(parts) > 1 else ""])

    # ------------------------------------------------ Phase 4 contact metrics
    def _on_u(self, m):
        """One row per published command. This IS u(t)."""
        self.u_rows.append([self._t()] + [float(v) for v in m.data])

    def _on_pad_force(self, m):
        if len(m.data) >= 2:
            self.pad_force = [float(m.data[0]), float(m.data[1])]
            # TIME SERIES, not just the per-grasp summary below. F_p only
            # became a real measurement on 2026-09-05 (D-39/D-40); before that
            # it was structurally zero, so there was nothing worth sampling.
            # Slip is carried from the last ~/pad_slip message rather than
            # re-derived, so the two sheets cannot disagree.
            self.tac_rows.append(
                [self._t(), self.pad_force[0], self.pad_force[1],
                 self.pad_slip[0], self.pad_slip[1]])
            if self._acc is not None:
                for i in (0, 1):
                    f = self.pad_force[i]
                    self._acc["peak"][i] = max(self._acc["peak"][i], f)
                    if f > self._acc["f_min"]:
                        self._acc["sum"][i] += f
                        self._acc["n"][i] += 1

    def _on_pad_slip(self, m):
        if len(m.data) >= 2:
            self.pad_slip = [float(m.data[0]), float(m.data[1])]

    def _on_wrist(self, m):
        self.wrist = m

    def _open_grasp(self, t, detail=""):
        """A `close` stage begins a grasp attempt.

        `detail` carries the jaw-frame offset of the nearest fruit at the
        moment the jaws closed (grasp_sequencer). It is the discriminator a
        knock-vs-grasp model trains on: the jaws span 0.060 m, so a lateral
        offset much past 0.030 m cannot be an enclosure whatever the force
        sensors say.
        """
        self._grasp_open = t
        self._near = {"fruit": "", "d": None, "along": None, "lateral": None}
        for tok in detail.split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k == "nearest":
                self._near["fruit"] = v
            elif k in ("d", "along", "lateral"):
                try:
                    self._near[k] = float(v)
                except ValueError:
                    pass
        self._acc = {"peak": [0.0, 0.0], "sum": [0.0, 0.0], "n": [0, 0],
                     # matches tactile_node's f_min_n default; both cite
                     # MATH_SPEC (56). source: TODO-CITE.
                     "f_min": 0.05,
                     "slip0": list(self.pad_slip)}

    def _close_grasp(self, t, why):
        """`retreat` (or the run ending) closes it. Never fabricates a value."""
        if self._grasp_open is None:
            return
        a = self._acc
        TODO = "TODO(measure)"
        have = self.wrist is not None or any(a["n"])
        # The offset is absent whenever the sequencer published `close` with
        # no fruit within 0.20 m of the jaw. That is a real outcome -- a close
        # on nothing -- so it is recorded as unmeasured, never as 0.0.
        n = getattr(self, "_near", None) or {}
        row = [round(self._grasp_open, 4), round(t, 4), why,
               n.get("fruit", "") or TODO,
               n.get("d") if n.get("d") is not None else TODO,
               n.get("along") if n.get("along") is not None else TODO,
               n.get("lateral") if n.get("lateral") is not None else TODO]
        for i in (0, 1):
            row.append(round(a["peak"][i], 5) if have else TODO)
            row.append(round(a["sum"][i] / a["n"][i], 5)
                       if a["n"][i] else (0.0 if have else TODO))
        # slip is CUMULATIVE in tactile_node, so this attempt's slip is the
        # difference across the attempt, not the running total.
        for i in (0, 1):
            row.append(round(self.pad_slip[i] - a["slip0"][i], 6)
                       if have else TODO)
        row.append(round(t - self._grasp_open, 4))
        if self.wrist is not None:
            w = self.wrist.wrench
            row += [round(w.force.x, 5), round(w.force.y, 5),
                    round(w.force.z, 5), round(w.torque.x, 6),
                    round(w.torque.y, 6), round(w.torque.z, 6)]
        else:
            row += [TODO] * 6
        self.grasps.append(row)
        self._grasp_open = None
        self._acc = None

    def _on_absc(self, m):
        try:
            e = parse_detach_event(m.data)
        except ValueError as exc:
            # A detach the parser cannot read is a format change: loud, and the
            # raw text is still kept so the event is not lost.
            self.get_logger().error("abscission event not parsed (%s); kept raw" % exc)
            e = {"fruit": m.data.split("|")[1] if "|" in m.data else "?", "raw": m.data}
        if e is None:
            return                       # spawn|... events, not detachments
        with self._lock:
            self.absc.append([round(self._t(), 4), e["fruit"]]
                             + [e.get(f) for f in ABSC_FIELDS] + [e.get("eval", "")])

    def _on_result(self, m):
        self.result = m.data
        # Write as soon as the verdict lands, not only at shutdown. When the
        # sequencer is left running (shutdown_when_done:=false, which is what
        # the one-command demo does so the viewers stay open) shutdown may be
        # minutes away, and the workbook is the thing the run was for. A short
        # delay first, so the last joint states and the final fruit pose are in.
        if self._result_timer is not None:
            return
        self._written = False            # allow a later, fuller rewrite

        def _fire():
            self._result_timer.cancel()
            self.write()
        self._result_timer = self.create_timer(3.0, _fire)

    def _on_planned(self, m):
        self.planned = m

    def _on_executed(self, m):
        self.executed = m

    def _sample_fruit(self):
        """Ground-truth fruit positions, on OUR clock rather than theirs.

        Under Classic this was decimated inside the /gazebo/model_states
        callback. The bridged pose stream has no single rate -- it is the merge
        of two topics, one of which only carries entities that are MOVING (see
        LinkPoseCache) -- so sampling it on a timer is both simpler and the
        only way to get evenly spaced rows.
        """
        t = self._t()
        rows = [[round(t, 4), n, round(p[0], 5), round(p[1], 5), round(p[2], 5)]
                for n, p in sorted(self.poses.matching(self.fruit_prefix).items())]
        if rows:
            with self._lock:
                self.fruit.extend(rows)

    # ------------------------------------------------------------------ write
    def _tables(self, joints, dets, servo, stages, fruit, absc,
                grasps):
        """Every sheet as (title, header, rows, column_widths).

        Built once, independently of the output format, so the .xlsx workbook
        and the .csv fallback below cannot disagree about what a run contains.
        """
        path_rows = {}
        for title, msg in (("planned_path", self.planned),
                           ("executed_path", self.executed)):
            rows = []
            if msg:
                for i, ps in enumerate(msg.poses):
                    rows.append([i, round(ps.pose.position.x, 6),
                                 round(ps.pose.position.y, 6),
                                 round(ps.pose.position.z, 6)])
            path_rows[title] = rows

        return [
            ("run_info", ["key", "value"], [
                ["written",
                 datetime.datetime.now().isoformat(timespec="seconds")],
                ["scene", self.scene],
                ["arm", self.arm],
                ["servo_method", self.method],
                ["result", self.result],
                ["servo_converged_at_t_sim_s", self.converged_at],
                ["joint_sample_rate_hz", self.joint_rate],
                ["fruit_sample_rate_hz", self.fruit_rate],
                ["planned_path_points",
                 len(self.planned.poses) if self.planned else 0],
                ["executed_path_points",
                 len(self.executed.poses) if self.executed else 0],
                ["joint_rows", len(joints)],
                ["detection_rows", len(dets)],
                ["servo_rows", len(servo)],
                ["stage_rows", len(stages)],
                ["detach_events", len(absc)],
                ["physics_engine", "DART (Gazebo Fortress). NOT comparable "
                                   "with any ROS 1 / ODE result at the same "
                                   "seed -- see ROS2_PORT.md M-14."],
                ["NOTE", "t_sim columns are SIMULATED seconds since recorder "
                         "start (/clock), not wall clock"]], [30, 64]),

            ("joint_states",
             ["t_sim_s"] + list(self.joint_names)
             + ["gripper", "gripper_mimic",
                "jaw_x_m", "jaw_y_m", "jaw_z_m", "tool_pitch_deg"]
             + ["eff_" + j for j in self.joint_names],
             joints, [10] + [11] * 16),

            ("detections",
             ["t_sim_s", "idx", "class", "confidence", "u_center", "v_center",
              "u_min", "v_min", "u_max", "v_max", "r_px", "depth_valid",
              "base_x_m", "base_y_m", "base_z_m", "long_axis_m",
              "axis_angle_deg", "axis_measured"],
             dets, [10, 6, 10, 11, 10, 10, 8, 8, 8, 8, 8, 12, 11, 11, 11]),

            ("servo",
             ["t_sim_s", "e_u_px", "e_v_px", "e_r_px", "Z_m", "cond",
              "converged", "raw"],
             servo, [10, 10, 10, 10, 10, 10, 11, 60]),

            ("stages", ["t_sim_s", "stage", "detail"], stages, [10, 16, 60]),

            ("fruit_ground_truth",
             ["t_sim_s", "model", "world_x_m", "world_y_m", "world_z_m"],
             fruit, [10, 16, 12, 12, 12]),

            # WHAT IT TOOK TO PULL EACH FRUIT OFF. `tension_N` against
            # `threshold_N` is the whole ripeness-selectivity result: a
            # controller that detaches green fruit is generating more force
            # than a green pedicel should ever yield to.
            ("abscission",
             ["t_sim_s", "fruit"] + list(ABSC_FIELDS) + ["eval"],
             absc, [10, 12] + [11] * len(ABSC_FIELDS) + [6]),

            # ONE ROW PER GRASP ATTEMPT (Phase 4, MATH_SPEC Part 13).
            #
            # `contact_s` 0.000 with zero peak forces is a KNOCK: the jaws
            # closed and nothing was ever loaded. That is a real and common
            # outcome here and it is recorded, not filtered.
            #
            # slip_*_m is the CUMULATIVE tangential path length over this
            # attempt (Eq. 56), not a net displacement: a fruit that slides
            # out and is re-gripped has slipped twice.
            #
            # wrist_* is the resultant at the load cell AT THE MOMENT THE
            # ATTEMPT CLOSED, in jaw_center_link. It includes the weight of
            # everything distal to the joint, so it is not the grasp force --
            # the per-pad columns are.
            #
            # TODO(measure) means tactile_node was not publishing. It is NOT
            # written as 0.0: an unmeasured value and a measured zero are
            # different claims and the difference matters here.
            ("grasp_contact",
             ["t_open_s", "t_close_s", "ended_by",
              # GROUND TRUTH AT THE MOMENT OF CLOSING. `lateral_m` against the
              # 0.030 m half-span is what separates a grasp from a knock, and
              # it is the label, not a feature to be predicted from itself.
              "nearest_fruit", "offset_d_m", "offset_along_m", "offset_lateral_m",
              "peak_left_N", "mean_left_N", "peak_right_N", "mean_right_N",
              "slip_left_m", "slip_right_m", "contact_s",
              "wrist_fx_N", "wrist_fy_N", "wrist_fz_N",
              "wrist_tx_Nm", "wrist_ty_Nm", "wrist_tz_Nm"],
             grasps, [10, 11, 12, 14, 11, 14, 16, 12, 12, 13, 13, 12, 13, 10,
                      11, 11, 11, 12, 12, 12]),

            ("control_input",
             ["t_sim_s"] + ["u_%s" % j for j in self.joint_names],
             self.u_rows, [10] + [13] * len(self.joint_names)),
            ("tactile",
             ["t_sim_s", "F_left_N", "F_right_N", "slip_left_m",
              "slip_right_m"],
             self.tac_rows, [10, 12, 12, 13, 13]),
            ("planned_path", ["i", "jaw_x_m", "jaw_y_m", "jaw_z_m"],
             path_rows["planned_path"], [6, 12, 12, 12]),
            ("executed_path", ["i", "jaw_x_m", "jaw_y_m", "jaw_z_m"],
             path_rows["executed_path"], [6, 12, 12, 12]),
        ]

    def write(self):
        """Write the run record. IDEMPOTENT -- safe to call more than once.

        A WORKBOOK IF openpyxl IS PRESENT, CSVs IF IT IS NOT, NEVER NOTHING.
        This used to log an ERROR and return, which meant a run on a machine
        without openpyxl produced no record at all -- MEASURED on this Jetson,
        where the module is absent and every pick_place run therefore recorded
        nothing while appearing to have recorded something. Losing the charts
        to a missing optional dependency is acceptable; losing the run is not,
        because the run costs ~19 minutes of wall clock here and cannot be
        reconstructed from the console log.
        """
        with self._lock:
            if self._written:
                return
            self._written = True
            joints = list(self.joints)
            dets, servo = list(self.dets), list(self.servo)
            grasps = list(self.grasps)
            stages, fruit, absc = (list(self.stages), list(self.fruit),
                                   list(self.absc))

        tables = self._tables(joints, dets, servo, stages, fruit, absc,
                              grasps)
        os.makedirs(self.out_dir, exist_ok=True)

        try:
            from openpyxl import Workbook
            from openpyxl.chart import LineChart, Reference
        except ImportError:
            written = self._write_csv(tables)
            self.get_logger().warning(
                "openpyxl is not installed, so the run was recorded as %d CSV "
                "files in %s instead of one workbook (the error-vs-time and "
                "jaw-path charts are lost; the data is not). "
                "`pip3 install --user openpyxl` restores the workbook."
                % (written, self._csv_dir()))
            self._log_totals(joints, dets, servo, stages, absc)
            return

        wb = Workbook()
        ws_by_title = {}
        for i, (title, header, rows, widths) in enumerate(tables):
            ws = wb.active if i == 0 else wb.create_sheet(title)
            if i == 0:
                ws.title = title
            ws.append(header)
            for r in rows:
                ws.append(r)
            if i:
                ws.freeze_panes = "A2"
            for j, w in enumerate(widths or []):
                ws.column_dimensions[chr(ord("A") + j)].width = w
            ws_by_title[title] = ws

        js, sv = ws_by_title["joint_states"], ws_by_title["servo"]

        # A chart, because the one question always asked of the servo sheet is
        # "did the error actually go to zero" and 900 rows do not answer it.
        if len(servo) > 2:
            ch = LineChart()
            ch.title = "IBVS/PBVS feature error (%s)" % self.method
            ch.y_axis.title = "pixels"
            ch.x_axis.title = "simulated seconds"
            ch.add_data(Reference(sv, min_col=2, max_col=4, min_row=1,
                                  max_row=len(servo) + 1),
                        titles_from_data=True)
            ch.set_categories(Reference(sv, min_col=1, min_row=2,
                                        max_row=len(servo) + 1))
            ch.height, ch.width = 9, 22
            sv.add_chart(ch, "J2")

        if len(joints) > 2:
            ch2 = LineChart()
            ch2.title = "Jaw position in base_link"
            ch2.y_axis.title = "metres"
            ch2.x_axis.title = "simulated seconds"
            first = 1 + len(self.joint_names) + 2 + 1     # jaw_x column index
            ch2.add_data(Reference(js, min_col=first, max_col=first + 2,
                                   min_row=1, max_row=len(joints) + 1),
                         titles_from_data=True)
            ch2.set_categories(Reference(js, min_col=1, min_row=2,
                                         max_row=len(joints) + 1))
            ch2.height, ch2.width = 9, 22
            js.add_chart(ch2, "V2")

        wb.save(self.path)
        self.get_logger().info("pipeline_recorder: wrote %s" % self.path)
        self._log_totals(joints, dets, servo, stages, absc)

    def _csv_dir(self):
        """Directory the CSV fallback writes into: the workbook path, sans
        extension. One directory per run, so two runs never interleave."""
        return os.path.splitext(self.path)[0]

    def _write_csv(self, tables):
        """One CSV per sheet. Returns how many files were written."""
        out = self._csv_dir()
        os.makedirs(out, exist_ok=True)
        n = 0
        for title, header, rows, _widths in tables:
            with open(os.path.join(out, "%s.csv" % title), "w",
                      newline="") as fh:
                w = csv.writer(fh)
                w.writerow(header)
                for r in rows:
                    w.writerow(r)
            n += 1
        return n

    def _log_totals(self, joints, dets, servo, stages, absc):
        self.get_logger().info(
            "pipeline_recorder: %d joint rows, %d detections, %d servo, "
            "%d stages, %d detach events"
            % (len(joints), len(dets), len(servo), len(stages), len(absc)))

def main(args=None):
    RT.init(args)
    node = Recorder()
    try:
        RT.spin(node)
    finally:
        node.write()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
