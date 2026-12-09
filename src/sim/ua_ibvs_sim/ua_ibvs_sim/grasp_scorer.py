#!/usr/bin/env python3
"""Score every grasp against the simulator's ground truth. SCORING ONLY.

    ros2 run ua_ibvs_sim grasp_scorer

The sequencer verifies grasps from sensors (grasp_check) and publishes that
runtime verdict on /grasp_sequencer/grasp_verdict. This node judges the same
grasp from /sim/link_poses and writes both side by side, one JSON line per
grasp, to `out_path` and to ~/score. Nothing subscribes to it at runtime
(user decision 2026-10-29, readiness plan T1.1/T1.7); it exists so a pick rate
can be reported and the sensor verdict's agreement with ground truth measured.

Snapshots follow the sequencer's own stages:
  stage `grasp`        (the advance starts)  -> BEFORE poses
  stage `verify_grasp` (after the retreat)   -> AFTER poses and the jaw centre
  ~/grasp_verdict      (the runtime verdict) -> its target_base_m (the ranked
                                                candidate) is mapped onto the
                                                BEFORE poses, and the grasp scored
NOT /grasp_sequencer/target_point: the sequencer publishes that only after a
successful legacy verification, from ground truth, so it never carries the
candidate (MEASURED 2026-10-29: every target came out null).
"""
import json
import math
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray, String

from ua_ibvs_sim import abscission_events as AE
from ua_ibvs_sim import grasp_scoring as GS
from ua_ibvs_sim.link_poses import LinkPoseCache

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


class GraspScorer(Node):
    def __init__(self):
        super().__init__("grasp_scorer")
        d = self.declare_parameter
        d("base_x_world", 0.0)
        d("base_y_world", 0.0)
        d("base_z_world", 0.0)
        d("jaw_link", "jaw_center_link")
        d("fruit_prefix", "fruit_")
        d("success_move_m", 0.02)
        d("grasp_radius_m", 0.06)
        #: report Sec. VI-E: a non-target fruit displaced more than 20 mm.
        d("collateral_m", 0.020)
        d("out_path", "")
        #: per-pad normal force [left, right] N (tactile_node), for the peak
        #: force of each grasp against the fruit's bruise force (T2.4)
        d("pad_force_topic", "/tactile_node/pad_force")
        #: the pedicel monitor's break events ("detach|<fruit>|...")
        d("abscission_events_topic", AE.EVENTS_TOPIC)
        #: the servo's hand-off range records (readiness T3.1, H1), scored
        #: against ground truth into handoff_scores.jsonl beside out_path
        d("handoff_topics", ["/ibvs_node/handoff", "/hybrid_node/handoff"])
        #: T3.7 placement check: the crate model (interior derived from its
        #: SDF) and the GT name of its pose
        d("crate_model", "crate")
        #: D-79: "crate" = the world crate model (bench); "base_bucket" = the
        #: bucket mounted on the arm base (bucket_link, interior derived from
        #: /robot_description), which is where the greenhouse drop point is
        d("placement_target", "crate")
        #: T4.1: tangential slip per pad (tactile_node), for the carry record
        d("pad_slip_topic", "/tactile_node/slip")
        #: D-98: a SECOND placement record, at settle. Settled = within
        #: settle_tol_m of its position over the last settle_window_s (a
        #: residual speed below 2 mm / 0.5 s = 4 mm/s); no settle within
        #: settle_timeout_s is recorded as such, with the last pose. The
        #: PLACEMENT_SCORE at the next stage is unchanged and stays the
        #: pre-registered metric.
        d("settle_window_s", 0.5)
        d("settle_tol_m", 0.002)
        d("settle_timeout_s", 10.0)
        d("settle_rate_hz", 20.0)
        #: D-100 (b): the settle window starts once the fruit is FREE, i.e. its
        #: distance from the jaw has grown by more than one fruit radius over
        #: the distance at the release (D-99: the fruit sat in the opening jaw
        #: ~0.77 s, and the window measured that rest). pick_place passes the
        #: crop's derived radius (anchor table meta.fruit_radius_m); a fruit
        #: still welded never becomes free and is recorded as such.
        d("fruit_radius_m", 0.0193)
        p = lambda n: self.get_parameter(n).value
        self.base_off = np.array([p("base_x_world"), p("base_y_world"), p("base_z_world")], float)
        self.jaw = p("jaw_link")
        self.prefix = p("fruit_prefix")
        self.move, self.radius, self.coll = (float(p("success_move_m")),
                                             float(p("grasp_radius_m")), float(p("collateral_m")))
        self.out_path = p("out_path")
        self.settle_window, self.settle_tol, self.settle_timeout = (
            float(p("settle_window_s")), float(p("settle_tol_m")), float(p("settle_timeout_s")))
        self.settle = None           # D-98: the released fruit being watched
        self.fruit_r = float(p("fruit_radius_m"))
        self.last_target = None      # mapped target of the last verified grasp
        self.poses = LinkPoseCache(self)
        self.pending = None          # BEFORE taken, waiting for verify_grasp
        self.snapped = None          # BEFORE + AFTER taken, waiting for the verdict
        self.breaks = []             # (t_sim, fruit) for every pedicel break
        self.pad = []                # (t_sim, max pad force N)
        self.specs = {}              # fruit -> /fruit/specs entry
        from visual_servo_core import cultivar as _c
        import yaml as _yaml
        self.safe_grip_N = float(_yaml.safe_load(open(_c._share(*_c.BIOPHYSICS)))
                                 ["contact"]["safe_grip_force_N"])
        self.n = 0
        self.targets = set()         # fruit the grasps were mapped to
        self.episode_done = False
        # T3.7: the fruit carried at release, scored when the sequencer moves on
        self.place_pending = None
        # T4.1: the carry, from the verified grasp to the release
        self.carry = None
        self.crate_name = p("crate_model")
        self.crate_interior = None
        self.placement_target = str(p("placement_target"))
        if self.placement_target == "base_bucket":
            self.crate_name = "bucket_link"
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(String, "/robot_description", self._on_description, qos)
        try:
            if self.placement_target == "base_bucket":
                raise StopIteration                       # derived in _on_description
            from ament_index_python.packages import get_package_share_directory
            sdf = os.path.join(get_package_share_directory("ua_ibvs_sim"), "models",
                               self.crate_name, "model.sdf")
            self.crate_interior = GS.crate_interior(open(sdf).read())
        except StopIteration:
            pass
        except Exception as exc:                          # noqa: BLE001
            self.get_logger().error("placement check OFF: crate interior not derived (%s)" % exc)
        self.pub = self.create_publisher(String, "~/score", 10)
        self.create_subscription(String, "/grasp_sequencer/stage", self._on_stage, LATCHED)
        self.create_subscription(String, "/grasp_sequencer/grasp_verdict", self._on_verdict, 10)
        self.create_subscription(String, p("abscission_events_topic"), self._on_break, 50)
        self.create_subscription(Float64MultiArray, p("pad_force_topic"), self._on_pad, 50)
        self.create_subscription(Float64MultiArray, p("pad_slip_topic"), self._on_slip, 50)
        self.create_subscription(String, "/fruit/specs", self._on_specs, QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        for t in p("handoff_topics"):
            self.create_subscription(String, t, self._on_handoff, 10)
        self.create_timer(1.0 / max(1e-6, float(p("settle_rate_hz"))), self._settle_tick)
        self.get_logger().info("grasp_scorer: ground truth for SCORING ONLY; base_off %s; "
                               "writing %s" % (np.round(self.base_off, 4).tolist(),
                                               self.out_path or "(topic only)"))

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _fruit(self):
        return {n: tuple(q) for n, q in self.poses.matching(self.prefix).items()
                if not (n.endswith("_visual") or n.endswith("_collision"))}

    def _on_pad(self, m):
        if len(m.data):
            self.pad.append((self._now(), float(max(m.data))))
            if self.carry is not None and len(m.data) >= 2:
                self.carry["pad_min_N"] = min(self.carry["pad_min_N"], float(min(m.data)))

    def _on_slip(self, m):
        """T4.1: slip is cumulative within a contact; the carry's is its rise."""
        if self.carry is None or len(m.data) < 2:
            return
        s = float(max(m.data))
        if self.carry["slip_start_m"] is None:
            self.carry["slip_start_m"] = s
        self.carry["slip_max_m"] = max(self.carry["slip_max_m"], s - self.carry["slip_start_m"])

    def _on_specs(self, m):
        try:
            self.specs = {s["name"]: s for s in json.loads(m.data)}
        except (ValueError, KeyError, TypeError) as exc:
            self.get_logger().error("unreadable /fruit/specs: %s" % exc)

    def _on_handoff(self, m):
        """T3.1: score the servo's hand-off range against ground truth."""
        try:
            rec = json.loads(m.data)
        except ValueError as exc:
            self.get_logger().error("unreadable handoff record: %s" % exc)
            return
        fruit = {n: tuple(np.asarray(q, float) - self.base_off) for n, q in self._fruit().items()}
        radii = {n: float(s.get("r_equatorial_m")) for n, s in self.specs.items()
                 if s.get("r_equatorial_m") is not None}
        out = GS.score_handoff(rec, fruit, radii)
        line = json.dumps(out, default=float)
        self.get_logger().info("HANDOFF_SCORE %s" % line)
        if self.out_path:
            path = os.path.join(os.path.dirname(self.out_path) or ".", "handoff_scores.jsonl")
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "a") as fh:
                fh.write(line + "\n")

    def _on_break(self, m):
        try:
            e = AE.parse_detach_event(m.data)
        except ValueError as exc:
            self.get_logger().error("abscission event not parsed: %s" % exc)
            return
        if e is not None:
            self.breaks.append((self._now(), e["fruit"]))

    def _on_stage(self, m):
        name = m.data.split("|", 1)[0]
        if name == "grasp":
            self._flush("superseded by a new grasp before verification")
            self.n += 1
            self.pending = dict(grasp=self.n, t_before=self._now(), before=self._fruit())
        elif name == "verify_grasp" and self.pending is not None:
            pend, self.pending = self.pending, None
            self.snapped = dict(pend, t_after=self._now(), after=self._fruit(),
                                jaw=self.poses.position(self.jaw))
        elif name in ("contact_retreat", "lost_target_retreat", "recovery", "harvest_done", "done"):
            self._flush("no verification: sequencer went to %s" % name)
        if name in ("harvest_done", "done"):
            if self.settle is not None:
                self._settle_tick(ended_by=name)
            self._score_episode(name)
        # T3.7: note the carried fruit at release; score it at the next stage
        if self.place_pending is not None and name != "place_release":
            self._score_placement(name)
        if name == "verify_grasp":
            self.carry = dict(t_start=self._now(), pad_min_N=float("inf"),
                              slip_start_m=None, slip_max_m=0.0)
        if name == "place_release":
            jaw = self.poses.position(self.jaw)
            fruit = self._fruit()
            if jaw is not None and fruit:
                held = min(fruit, key=lambda n: np.linalg.norm(np.asarray(fruit[n]) - jaw))
                dist = float(np.linalg.norm(np.asarray(fruit[held]) - jaw))
                # D-108: where the fruit and the jaw are AT the release (the
                # PLACEMENT_SCORE pose is ~1 s later, after any roll), so a
                # landing away from the aim separates release offset from roll
                self.place_pending = dict(fruit=held, t_release=self._now(), jaw_dist_m=dist,
                                          carry=self._carry_summary(),
                                          at_release=dict(fruit=self._crate_pos(fruit[held]),
                                                          jaw=self._crate_pos(jaw)))
                # D-98: from the release, watch the pick's TARGET (else the
                # fruit nearest the jaw) until it settles
                self.settle = dict(fruit=self.last_target or held, released_fruit=held,
                                   t_release=self._now(), samples=[])
                self.last_target = None

    def _carry_summary(self):
        """T4.1: slip and grip over the carry (verified grasp -> release)."""
        c, self.carry = self.carry, None
        if c is None:
            return None
        return dict(t_start=c["t_start"], t_end=self._now(),
                    slip_max_m=c["slip_max_m"] if c["slip_start_m"] is not None else None,
                    pad_min_N=c["pad_min_N"] if c["pad_min_N"] != float("inf") else None)

    def _on_description(self, msg):
        try:
            self.crate_interior = GS.base_bucket_interior(msg.data)
            parent, xyz, yaw = GS.base_bucket_mount(msg.data)
            # base_link is level and unrotated in this scene (scene_geometry);
            # a parent other than base_link is refused rather than guessed.
            if parent != "base_link":
                raise RuntimeError("bucket mounted on %s, not base_link" % parent)
            self.bucket_world = (self.base_off + np.asarray(xyz, float), float(yaw))
            self.get_logger().info("placement check: base bucket interior %s (from "
                                   "/robot_description)" % json.dumps(self.crate_interior))
        except Exception as exc:                          # noqa: BLE001
            self.get_logger().error("placement check OFF: base bucket interior not "
                                    "derived (%s)" % exc)

    def _score_placement(self, next_stage):
        """T3.7: is the fruit released over the crate inside it? SCORING ONLY."""
        pend, self.place_pending = self.place_pending, None
        rec = dict(kind="placement", t_release=pend["t_release"], t_scored=self._now(),
                   next_stage=next_stage, fruit=pend["fruit"],
                   fruit_to_jaw_at_release_m=pend["jaw_dist_m"],
                   carried=pend["jaw_dist_m"] <= self.radius, carry=pend.get("carry"),
                   at_release=pend.get("at_release"))
        rec.update(self._inside(pend["fruit"]))
        line = json.dumps(rec, default=float)
        self.get_logger().info("PLACEMENT_SCORE %s" % line)
        if self.out_path:
            path = os.path.join(os.path.dirname(self.out_path) or ".", "placement_scores.jsonl")
            with open(path, "a") as fh:
                fh.write(line + "\n")

    def _crate_pos(self, pos):
        """D-108: a world position in the crate / bucket frame (the frame of
        PLACEMENT_SCORE crate_xyz); None when a pose is missing."""
        if pos is None:
            return None
        sc = self._score_pos(pos)
        return sc.get("crate_xyz")

    def _inside(self, name):
        """GS.score_placement for fruit `name` against the crate / bucket now."""
        return self._score_pos(self.poses.position(name), name)

    def _score_pos(self, pos, name="(position)"):
        """GS.score_placement for a world position against the crate / bucket now."""
        bucket = getattr(self, "bucket_world", None)
        if self.placement_target == "base_bucket" and bucket is not None:
            crate = bucket[0]
            q = (0.0, 0.0, math.sin(bucket[1] / 2.0), math.cos(bucket[1] / 2.0))
        else:
            crate = self.poses.position(self.crate_name)
            q = self.poses.orientation(self.crate_name)
        if pos is None or crate is None or q is None or self.crate_interior is None:
            return dict(inside=None, why="no pose for %s or %s, or no crate interior"
                        % (name, self.crate_name))
        x, y, z, w = q
        yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        return dict(GS.score_placement(pos, crate, yaw, self.crate_interior), fruit_world=list(pos))

    def _settle_tick(self, ended_by=None):
        """D-98: sample the released fruit; record PLACEMENT_SETTLED once.

        D-110: ended_by = the stage that ends the episode while a fruit is
        still being watched (PP20 it9 mod9 seed 9 left no record); the record
        is written then, settled or not, with its current position scored.
        """
        st = self.settle
        if st is None:
            return
        t, pos = self._now(), self.poses.position(st["fruit"])
        jaw_now = self.poses.position(self.jaw)
        if pos is not None and jaw_now is not None:
            st.setdefault("dists", []).append((t, float(np.linalg.norm(np.asarray(pos) - jaw_now))))
            st["d0"] = st["dists"][0][1]
            if st.get("t_free") is None:
                st["t_free"] = GS.free_at(st["dists"], self.fruit_r)
        if pos is not None:
            st["n_all"] = st.get("n_all", 0) + 1
            st["z_all"] = st.get("z_all", []) + [float(pos[2])]
            if st.get("t_free") is not None:
                st["samples"].append((t, tuple(float(v) for v in pos)))
        ts = GS.settled_at(st["samples"], self.settle_window, self.settle_tol)
        if ts is None and t - st["t_release"] < self.settle_timeout and ended_by is None:
            return
        self.settle = None
        zs = [p[2] for _, p in st["samples"]]
        jaw = self.poses.position(self.jaw)
        rec = dict(kind="placement_settled", fruit=st["fruit"], released_fruit=st["released_fruit"],
                   t_release=st["t_release"], t_settled=ts, settled=ts is not None,
                   settle_s=None if ts is None else ts - st["t_release"],
                   window_s=self.settle_window, tol_m=self.settle_tol,
                   timeout_s=self.settle_timeout, n_samples=len(zs),
                   free=st.get("t_free") is not None, t_free=st.get("t_free"),
                   free_s=None if st.get("t_free") is None else st["t_free"] - st["t_release"],
                   d_release_m=st.get("d0"), fruit_radius_m=self.fruit_r,
                   z_world_first=(st.get("z_all") or [None])[0],
                   z_world_min=min(st["z_all"]) if st.get("z_all") else None,
                   z_world_last=(st.get("z_all") or [None])[-1],
                   fruit_to_jaw_m=None if jaw is None or pos is None else float(
                       np.linalg.norm(np.asarray(pos) - jaw)))
        rec["ended_by"] = ended_by
        rec["t_record"] = t
        rec.update(self._inside(st["fruit"]))
        line = json.dumps(rec, default=float)
        self.get_logger().info("PLACEMENT_SETTLED %s" % line)
        if self.out_path:
            path = os.path.join(os.path.dirname(self.out_path) or ".", "placement_settled.jsonl")
            with open(path, "a") as fh:
                fh.write(line + "\n")

    def _on_verdict(self, m):
        try:
            v = json.loads(m.data)
        except ValueError:
            v = {"raw": m.data}
        snap, self.snapped = self.snapped, None
        if snap is None:
            self._write(dict(sensor=v, verified=None, why="verdict with no snapshots"))
            return
        rec = dict(grasp=snap["grasp"], t_before=snap["t_before"], t_after=snap["t_after"],
                   sensor=v)
        tb = v.get("target_base_m")
        if snap["jaw"] is None or tb is None:
            rec.update(verified=None, agree=None,
                       why="no %s pose" % self.jaw if snap["jaw"] is None
                       else "verdict carries no target_base_m")
            self._write(rec)
            return
        tw = np.asarray(tb, float) + self.base_off
        tname, tdist = GS.map_target(tw, snap["before"])
        if tname is not None:
            self.targets.add(tname)
        self.last_target = tname
        detached = {f for t, f in self.breaks if snap["t_before"] <= t <= snap["t_after"]}
        off_plant = {f for t, f in self.breaks if t < snap["t_before"]}
        s = GS.score_grasp(snap["before"], snap["after"], snap["jaw"], tname,
                           self.move, self.radius, self.coll, detached, off_plant)
        rec.update(target_world=tw.tolist(), target_map_dist_m=tdist,
                   jaw_world=list(snap["jaw"]), **s)
        # T2.4: the grasp's peak pad force against this fruit's bruise force
        win = [(t, f) for t, f in self.pad if snap["t_before"] <= t <= snap["t_after"]]
        rec["grip"] = GS.grip_force_vs_bruise(max(f for _, f in win) if win else None,
                                              self.specs.get(tname), self.safe_grip_N)
        # the grip without single-sample impulses (detachment snap): 100 ms median
        sus = GS.sustained_peak(win)
        rec["grip"]["peak_pad_force_sustained_N"] = None if sus is None else round(sus, 3)
        rec["grip"]["sustained_below_safe_grip"] = None if sus is None else bool(
            sus < self.safe_grip_N)
        rec["agree"] = bool(v.get("held")) == bool(rec["verified"])
        self._write(rec)

    def _score_episode(self, why):
        """Episode-level detachments, once (at harvest_done/done, else at shutdown)."""
        if self.episode_done:
            return
        self.episode_done = True
        rec = dict(kind="episode", t=self._now(), end=why, grasps=self.n,
                   targets=sorted(self.targets),
                   **GS.episode_detachments(self.breaks, self.targets))
        line = json.dumps(rec, default=float)
        self.get_logger().info("EPISODE_SCORE %s" % line)
        if self.out_path:
            path = os.path.join(os.path.dirname(self.out_path) or ".", "episode_scores.jsonl")
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "a") as fh:
                fh.write(line + "\n")

    def _flush(self, why):
        if self.snapped is not None:
            snap, self.snapped = self.snapped, None
            self._write(dict(grasp=snap["grasp"], t_before=snap["t_before"],
                             t_after=snap["t_after"], verified=None, sensor=None,
                             why="no runtime verdict: %s" % why))
        if self.pending is not None:
            pend, self.pending = self.pending, None
            self._write(dict(grasp=pend["grasp"], t_before=pend["t_before"],
                             verified=None, why=why))

    def _write(self, rec):
        line = json.dumps(rec, default=float)
        self.pub.publish(String(data=line))
        self.get_logger().info("GRASP_SCORE %s" % line)
        if self.out_path:
            os.makedirs(os.path.dirname(self.out_path) or ".", exist_ok=True)
            with open(self.out_path, "a") as fh:
                fh.write(line + "\n")


def main():
    rclpy.init()
    node = GraspScorer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node._flush("shutdown")
        node._score_episode("shutdown")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
