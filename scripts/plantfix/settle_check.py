"""Step 1 plant-model check: bring up a scene world (no jaw), hang its whole
crop with fruit_field, run abscission_node_enhanced, let it settle, then
record every pedicel (pj1/pj2) and knuckle (abscission_x/y) angle against its
joint limit and every abscission event (spontaneous drops).

Usage (in the container): settle_check.py OUT_DIR PLANT_MODEL_DIR ANCHORS_YAML
                          [sim_seconds=20] [abscission params k:=v ...] [bend=fruit_a,...]
                          [qs]   (quasi-static bend: each increment from rest)
The world is the hanging rig's: greenhouse_harvest.world with its plant
include pointed at PLANT_MODEL_DIR, renamed to the bench world, and the bench
jaw parked above the stem (fruit_field's grip plugin needs a jaw link to
become ready; without one it excludes the fruit).
"""
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

import rclpy
import yaml
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String

out, model_dir, anchors = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3]
sim_s = float(sys.argv[4]) if len(sys.argv) > 4 else 20.0
extra = [a for a in sys.argv[5:] if not a.startswith(("bend=", "ff.", "qs")) and a != "logall"]
# ff.<param>:=<value> goes to fruit_field (e.g. ff.remove_detached_fruit:=true,
# benches only); logall logs every knuckle during the bends (knock-on traces)
ff_user = [a[3:] for a in sys.argv[5:] if a.startswith("ff.")]
log_all = "logall" in sys.argv[5:]
# qs (user decision 2026-10-28: a quasi-static bend for light fruit, so it
# measures the threshold, not a dynamic flip): each +0.5 % torque increment
# only once the fruit and its knuckle are still (wait_still, QS_HOLD_S), up to
# QS_MAX_S; after QS_GIVE_UP increments in a row that never settle, the bend
# goes on at the plain ramp and the record says from where. Without qs: the
# continuous 0.1 s ramp of step 1. MEASURED (v4_cherry_02 fruit_29): the swing
# grew 2.6x per s at ~0.9 Hz from T = 0.41 x the limit, and the knuckle reached
# 1.19 x (raw) with the static moment at 0.44 x.
qs = "qs" in sys.argv[5:]
QS_HOLD_S, QS_MAX_S, QS_GIVE_UP = 0.3, 3.0, 5
# bend=fruit_00,fruit_03: after the settle window, ramp a horizontal outward
# force on each listed fruit (0.05 N steps, 0.5 s sim each) until it breaks
bend = sum((a[5:].split(",") for a in sys.argv[5:]
            if a.startswith("bend=") and not a.startswith("bend=auto")), [])
bend_auto = any(a.startswith("bend=auto") for a in sys.argv[5:])
os.makedirs(out, exist_ok=True)
from ua_ibvs_sim import fruit_bench_world as W
from visual_servo_control.fruit_bench import plant_axis, xacro_urdf
from ua_ibvs_sim import fruit_field as FF
share0 = subprocess.run(["ros2", "pkg", "prefix", "--share", "ua_ibvs_sim"], capture_output=True,
                        text=True).stdout.strip()
scene = open(os.path.join(share0, "worlds", "greenhouse_harvest.world")).read()
assert scene.count("<uri>model://tomato_plant_aoc</uri>") == 1
ax = plant_axis(scene, open(os.path.join(model_dir, "model.sdf")).read(), "tomato_plant_aoc")
scene = scene.replace("<uri>model://tomato_plant_aoc</uri>", "<uri>%s</uri>" % model_dir)
world_sdf = os.path.join(out, "world.sdf")
open(world_sdf, "w").write(W.hanging_world_sdf(scene, W.jaw_from_urdf(xacro_urdf()),
                                               (ax[0], ax[1], ax[3] + 0.20, 0.0),
                                               carriage_limit_m=2.5))
txt = open(world_sdf).read()
world = re.search(r'<world name="([^"]+)"', txt).group(1)
lim = {}
if model_dir:
    m = ET.parse(os.path.join(model_dir, "model.sdf")).getroot().find("model")
    for j in m.findall("joint"):
        l_ = j.find("axis/limit")
        if l_ is not None and ("_pj" in j.get("name") or "_abscission_" in j.get("name")):
            lim[j.get("name")] = (float(l_.find("lower").text), float(l_.find("upper").text))
n_anchor = len(yaml.safe_load(open(anchors))["fruit_anchors"])
bridge = os.path.join(out, "bridge.yaml")
yaml.safe_dump([
    {"ros_topic_name": "/clock", "gz_topic_name": "/clock", "ros_type_name": "rosgraph_msgs/msg/Clock",
     "gz_type_name": "ignition.msgs.Clock", "direction": "GZ_TO_ROS"},
    {"ros_topic_name": "/sim/link_poses", "gz_topic_name": "/world/%s/dynamic_pose/info" % world,
     "ros_type_name": "tf2_msgs/msg/TFMessage", "gz_type_name": "ignition.msgs.Pose_V",
     "direction": "GZ_TO_ROS"},
    {"ros_topic_name": "/sim/link_poses_all", "gz_topic_name": "/world/%s/pose/info" % world,
     "ros_type_name": "tf2_msgs/msg/TFMessage", "gz_type_name": "ignition.msgs.Pose_V",
     "direction": "GZ_TO_ROS"},
    {"ros_topic_name": "/plant/joint_states",
     "gz_topic_name": "/world/%s/model/tomato_plant_aoc/joint_state" % world,
     "ros_type_name": "sensor_msgs/msg/JointState", "gz_type_name": "ignition.msgs.Model",
     "direction": "GZ_TO_ROS"}]
    # break_eval sim: the pedicel plugins' arm/state topics (fruit_field's names)
    + [{"ros_topic_name": t_, "gz_topic_name": t_, "ros_type_name": "std_msgs/msg/String",
        "gz_type_name": "ignition.msgs.StringMsg", "direction": d_,
        "subscriber_queue": 256, "publisher_queue": 256}
       for t_, d_ in ((FF.ABSCISSION_ARM_TOPIC, "ROS_TO_GZ"),
                      (FF.ABSCISSION_STATE_TOPIC, "GZ_TO_ROS"))], open(bridge, "w"))
# the old node-side check needs the old pedicel weld, and vice versa
ff_extra = (["pedicel_plugin:=upstream"] if "break_eval:=node" in extra else []) + ff_user
share = subprocess.run(["ros2", "pkg", "prefix", "--share", "ua_ibvs_sim"], capture_output=True,
                       text=True).stdout.strip()
procs = []


def dead():
    """Names of rig processes that have exited (all must live to the end)."""
    return ["%s(rc=%s)" % (os.path.basename(str(p.args[min(3, len(p.args) - 1)])), p.returncode)
            for p in procs if p.poll() is not None]


def start(name, cmd):
    procs.append(subprocess.Popen(cmd, stdout=open(os.path.join(out, name + ".log"), "w"),
                                  stderr=subprocess.STDOUT, start_new_session=True))


t_wall0 = time.time()
start("gz", ["ign", "gazebo", "-s", "-r", "-v", "2", world_sdf])
start("bridge", ["ros2", "run", "ros_gz_bridge", "bridge_node", "--ros-args", "-p",
                 "config_file:=" + bridge])
start("fruit_field", ["ros2", "run", "ua_ibvs_sim", "fruit_field", "--ros-args",
                      "-p", "use_sim_time:=true", "-p", "world:=" + world, "-p", "anchors:=" + anchors,
                      "-p", "plant_model:=tomato_plant_aoc", "-p", "num_fruit:=%d" % n_anchor,
                      "-p", "reach_bias:=0.0", "-p", "clutter_physics:=dynamic",
                      "-p", "arm_model:=" + W.JAW, "-p", "jaw_link:=jaw_center_link"]
      + sum((["-p", e] for e in ff_extra), []))
start("abscission", ["ros2", "run", "ua_ibvs_sim", "abscission_node_enhanced", "--ros-args",
                     "-p", "use_sim_time:=true", "-p", "world:=" + world, "-p", "anchors:=" + anchors,
                     "-p", "physics_config:=" + os.path.join(share, "config", "fruit_physics.yaml")]
      + sum((["-p", e] for e in extra), []))
rclpy.init()
node = rclpy.create_node("settle_check")
st = {"sim": 0.0, "js": None, "ready": False, "events": [], "status": ""}
lk = threading.Lock()


def on_clock(m):
    st["sim"] = m.clock.sec + m.clock.nanosec * 1e-9


def on_js(m):
    with lk:
        st["js"] = (st["sim"], dict(zip(m.name, m.position)),
                    dict(zip(m.name, m.velocity)) if m.velocity else {})
        if st.get("all_log") is not None:   # logall: every knuckle, during the bends
            st["all_log"].write(json.dumps([round(st["sim"], 4)] + [
                round(q_, 5) for n_, q_ in zip(m.name, m.position) if "_abscission_" in n_]) + "\n")
        kid = st.get("kn_log_id")
        if kid:     # every joint_state sample of the bent fruit's knuckle
            q = dict(zip(m.name, m.position))
            qx, qy = q.get(kid + "_abscission_x"), q.get(kid + "_abscission_y")
            if qx is not None and qy is not None:
                st["kn_log"].append((st["sim"], qx, qy))


def on_ev(m):
    with lk:
        st["events"].append((round(st["sim"], 3), m.data[:400]))


latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
node.create_subscription(Clock, "/clock", on_clock, 10)
node.create_subscription(JointState, "/plant/joint_states", on_js, 10)
node.create_subscription(String, "/abscission_node_enhanced/events", on_ev,
                         QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
node.create_subscription(Bool, "/fruit_field/ready", lambda m: st.__setitem__("ready", m.data), latched)
node.create_subscription(String, "/abscission_node_enhanced/status",
                         lambda m: st.__setitem__("status", m.data), 10)
# link poses from the bridge (the abscission node's own source): the bend test
# read them with `ign topic -e pose/info`, which took minutes per call at this
# rig's RTF 0.034 and ran the gate out of its 5000 s cap after one step
sys.path.insert(0, os.path.join(share, "..", "..", "lib", "python3.10", "site-packages"))
from ua_ibvs_sim.link_poses import LinkPoseCache  # noqa: E402
poses = LinkPoseCache(node)
threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
res = dict(world=world, anchors=anchors, n_anchor=n_anchor, extra=extra)


def manifest():
    """What this run ran (reproducibility, user decision 2026-10-28): the main
    checkout's commit and dirty files (the user's own uncommitted edits
    included), and the SHA-256 of every input file that decides the result."""
    import hashlib
    repo = "/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting"
    git = lambda *a: subprocess.run(["git", "-C", repo] + list(a), capture_output=True,  # noqa: E731
                                    text=True).stdout.strip()
    pfx = subprocess.run(["ros2", "pkg", "prefix", "harvest_gazebo_plugins"],
                         capture_output=True, text=True).stdout.strip()
    inputs = [os.path.join(share0, "config", "fruit_physics.yaml"),
              os.path.join(repo, "src/sim/tomato_plantation_description/config/tomato_biophysics.yaml"),
              os.path.join(share0, "models", "tomato_fruit", "model.sdf.template"),
              os.path.join(model_dir, "model.sdf"), anchors, world_sdf, bridge, __file__,
              os.path.join(pfx, "lib", "libharvest_pedicel_break.so")]
    sha = {}
    for f_ in inputs:
        try:
            sha[f_] = hashlib.sha256(open(f_, "rb").read()).hexdigest()
        except OSError as exc:
            sha[f_] = "unreadable: %s" % exc
    return dict(commit=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                dirty=git("status", "--porcelain", "--untracked-files=no").splitlines(),
                sha256=sha, argv=sys.argv, started_wall=time.strftime("%Y-%m-%dT%H:%M:%S"))


res["manifest"] = manifest()
try:
    t0 = time.time()
    while not st["ready"] and time.time() - t0 < 900 and not dead():
        time.sleep(2)
    res["crop_ready_wall_s"] = round(time.time() - t_wall0, 1)
    s_ready = st["sim"]
    res["sim_at_ready"] = round(s_ready, 2)
    # settle window: sim_s after the crop is hung, or -- when the node logs
    # that the plant is static (settle_mode static) -- 5 s sim after that
    alog = os.path.join(out, "abscission.log")
    t_static = None
    while time.time() - t0 < 3600:
        if t_static is None and os.path.exists(alog):
            mm = re.search(r"plant (?:NOT )?static.*?(?:at sim t=([\d.]+)s|settle_max_s)",
                           open(alog).read())
            if mm:
                t_static = st["sim"]
                res["static_log"] = mm.group(0)[:200]
        if t_static is not None and st["sim"] >= t_static + 5.0:
            break
        # time mode: sim_s after ready; static mode (the node's default): wait
        # for its "plant static" line, at most 120 s sim, so nothing is bent
        # before breaking is enabled and the rest angles are learned unloaded
        static_mode = not any(e == "settle_mode:=time" for e in extra)
        if t_static is None and st["sim"] >= s_ready + (120.0 if static_mode else sim_s):
            res["static_timeout"] = static_mode
            break
        if dead():
            break
        time.sleep(2)
    # breaking must be on before anything is bent (break_eval sim: every
    # pedicel plugin armed); at most 30 s sim more, then recorded as not
    t_wait = st["sim"]
    while ("breaking=on" not in st["status"] and not dead() and st["sim"] < t_wait + 30.0
           and t_static is not None):
        time.sleep(2)
    mm = re.search(r"breaking enabled at sim t=[\d.]+s \([^)]*\)",
                   open(alog).read() if os.path.exists(alog) else "")
    res["breaking_enabled_log"] = mm.group(0) if mm else None
    res["sim_end"] = round(st["sim"], 2)
    with lk:
        js = st["js"]
        res["events"] = list(st["events"])
    res["status"] = st["status"][:2000]
    rows = {}
    if js:
        _, q, v = js
        for n, a in q.items():
            if "_pj" not in n and "_abscission_" not in n:
                continue
            lo, hi = lim.get(n, (None, None))
            margin = None if lo is None else round(min(a - lo, hi - a), 4)
            rows[n] = dict(q=round(a, 4), v=round(v.get(n, 0.0), 4), stop_margin=margin)
    res["joints"] = rows
    res["at_stop"] = sorted(n for n, r in rows.items() if r["stop_margin"] is not None
                            and r["stop_margin"] < 0.02)
    res["spontaneous_detach"] = [e for e in res["events"] if "detach|" in e[1]]
    if bend or bend_auto:
        sys.path.insert(0, os.path.join(share, "..", "..", "lib", "python3.10", "site-packages"))
        from ua_ibvs_sim import gz_services as G
        import numpy as np
        A = {a["name"]: a for a in yaml.safe_load(open(anchors))["fruit_anchors"]}
        meta = yaml.safe_load(open(anchors))["meta"]
        m_lim = float(meta["detach_bending_moment_Nm"])

        def link_pos(names):
            r = {}
            for n in names:
                p_ = poses.position(n)
                if p_ is not None:
                    r[n] = np.array([float(v) for v in p_])
            return r
        # (1) CLEARANCE of the bent fruit to every other collision body near
        # it (other fruit spheres, calyx spheres n00..n05, the stem cylinder),
        # from the bridged poses: <= 0 means touching. Radii from the plant SDF.
        _m = ET.parse(os.path.join(model_dir, "model.sdf")).getroot().find("model")
        calyx = {}
        for _l in _m.findall("link"):
            for _c in _l.findall("collision"):
                _sp = _c.find("geometry/sphere")
                if _sp is not None:
                    _o = [float(v) for v in (_c.findtext("pose") or "0 0 0").split()[:3]]
                    calyx[_l.get("name")] = (np.array(_o), float(_sp.findtext("radius")))
        stem_r = 0.016

        def qrot(q, v):
            x, y, z, w = q
            u = np.array([x, y, z])
            return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)

        def clearances(fr, n_keep=4):
            pf = poses.position(fr)
            if pf is None:
                return None
            pf = np.array(pf)
            rf = float(A[fr]["radius_m"])
            own = A[fr]["id"] + "_"
            out_ = []
            for n2, a2 in A.items():
                if n2 == fr:
                    continue
                p2 = poses.position(n2)
                if p2 is not None and np.linalg.norm(np.array(p2) - pf) < 0.15:
                    out_.append((float(np.linalg.norm(np.array(p2) - pf)) - rf - float(a2["radius_m"]), n2))
            for ln, (off, r2) in calyx.items():
                if ln.startswith(own):
                    continue    # its own calyx moves with it (internal)
                p2, q2 = poses.position(ln), poses.orientation(ln)
                if p2 is None or q2 is None:
                    continue
                c2 = np.array(p2) + qrot(q2, off)
                d = float(np.linalg.norm(c2 - pf))
                if d < 0.15:
                    out_.append((d - rf - r2, ln))
            out_.append((float(np.hypot(pf[0] - ax[0], pf[1] - ax[1])) - rf - stem_r, "stem"))
            out_.sort()
            return [(round(c, 4), n) for c, n in out_[:n_keep]]
        res["bend"] = []
        n_ev_bend0 = len(st["events"])
        if log_all:
            with lk:
                st["all_log"] = open(os.path.join(out, "all_knuckles.jsonl"), "w")
                st["all_log"].write(json.dumps(["names"] + [
                    n_ for n_ in st["js"][1] if "_abscission_" in n_]) + "\n")
        # option 3 (user): bend only fruit with room. bend=auto -> the fruit
        # with the largest clearance; bend=auto:STAGE[,STAGE] -> per ripeness
        # stage, the fruit of that stage with the largest clearance. Below
        # MIN_CLEAR at rest the fruit rests on a neighbour (fruit_00 on fruit_01's
        # calyx carried ~0.09 Nm, knuckle 0.31x) and is recorded UNTESTABLE.
        MIN_CLEAR = 0.010
        if bend_auto:
            spec = list(bend)
            stages = []
            for b_ in sys.argv[5:]:
                if b_.startswith("bend=auto"):
                    stages = [x for x in b_[len("bend=auto"):].lstrip(":").split(",") if x]
            cl_all = {}
            for n2 in A:
                c_ = clearances(n2, n_keep=1)
                if c_:
                    cl_all[n2] = c_[0]
            res["bend_clearance_all"] = cl_all
            groups = [(st_, [n2 for n2 in cl_all if A[n2]["ripeness"] == st_]) for st_ in dict.fromkeys(stages)] \
                or [("any", list(cl_all))]
            bend = []
            for st_, names in groups:
                best = max(names, key=lambda n2: cl_all[n2][0], default=None)
                if best is None or cl_all[best][0] < MIN_CLEAR:
                    res["bend"].append(dict(stage=st_, untestable=True, best=best,
                                            clearance=None if best is None else cl_all[best],
                                            reason="no fruit of this stage with >= %.0f mm clearance"
                                                   % (MIN_CLEAR * 1000)))
                else:
                    bend.append(best)
            bend = spec + bend
        # PURE TORQUE about a horizontal axis across the pedicel (a horizontal
        # force mostly swings the soft pj joints and never loads the knuckle).
        # Moment on the knuckle = applied torque + the fruit's gravity moment
        # about the knuckle in the CURRENT pose, minus the gravity moment at
        # rest (the node measures bend from rest). Every step is appended to
        # bend_steps.jsonl at once.
        g = 9.80665
        steps_log = open(os.path.join(out, "bend_steps.jsonl"), "a")
        def wait_still(fr, kid, hold=1.0, max_s=30.0):
            """Before a bend: this fruit and its knuckle still (the node's own
            thresholds, 0.02 rad/s and 0.002 m/s, for `hold` s). MEASURED
            (v3_truss_tov_01): fruit_02's bend began while the plant still
            swung from fruit_16's release, and the M_ext safety stop ended it
            after 2 steps at 0.26x."""
            t0, since = st["sim"], None
            while st["sim"] < t0 + max_s and not dead():
                with lk:
                    js = st["js"]
                v = js[2] if js else {}
                wq = max(abs(v.get(kid + "_abscission_x", 0.0)), abs(v.get(kid + "_abscission_y", 0.0)))
                vf, _ = poses.velocity(fr)
                sf = math.sqrt(sum(c * c for c in vf)) if vf is not None else 0.0
                if wq < 0.02 and sf < 0.002:
                    since = st["sim"] if since is None else since
                    if st["sim"] - since >= hold:
                        return round(st["sim"] - t0, 2), True
                else:
                    since = None
                time.sleep(0.2)
            return round(st["sim"] - t0, 2), False

        for fr in bend:
            kn = A[fr]["id"] + "_knuckle"
            # a fruit knocked off by an earlier bend's falling fruit cannot be
            # bent (v3_truss_tov_01: fruit_16's release -> fruit_08 -> fruit_02)
            with lk:
                gone = [e for e in st["events"] if ("detach|%s|" % fr) in e[1]]
            if gone:
                res["bend"].append(dict(fruit=fr, untestable=True,
                                        why="detached before its bend: %s" % gone[0][1][:200]))
                continue
            still_s, still = wait_still(fr, A[fr]["id"])
            p0 = link_pos([fr, kn])
            if fr not in p0 or kn not in p0:
                res["bend"].append(dict(fruit=fr, error="no pose for %s / %s" % (fr, kn)))
                continue
            m = float(A[fr]["mass_kg"])
            W = np.array([0.0, 0.0, -m * g])
            M_rest = np.cross(p0[fr] - p0[kn], W)
            radial = np.r_[p0[fr][:2] - np.array(ax[:2]), 0.0]
            radial /= max(np.linalg.norm(radial), 1e-9)
            # horizontal, across the pedicel, signed so the fruit swings OUTWARD:
            # z x radial swung it INTO the stem (17 mm gap on fruit_00), and the
            # stem contact, not the knuckle, carried the torque (knuckle ~0.17 rad,
            # node M stuck at 52.5 mNm up to 1.31x the limit)
            a = np.cross(radial, np.array([0.0, 0.0, 1.0]))
            n_ev = len(st["events"])
            rec = dict(fruit=fr, mass_kg=m, steps=[], clearance_rest=clearances(fr),
                       still_wait_s=still_s, still=still)
            with lk:
                st["kn_log"] = []
                st["kn_log_id"] = A[fr]["id"]
            res["bend"].append(rec)     # kept in settle.json even if a later step raises
            # QUASI-STATIC: clear-then-apply per step (and a 0 -> 0.95 jump)
            # set the barely damped fruit swinging; the knuckle moment then raced
            # past the limit faster than the node's 3-tick confirmation (base_new:
            # 1.23x / 1.54x). Now: ramp in to 0.95 in 10 sub-steps, then add only
            # the INCREMENT each step (persistent wrenches SUM, see gz_services),
            # 1 % of the limit per step. Not G.set_wrench: it passes timeout_ms
            # (3000) into clear_wrench's `repeats` (~3000 CLI clears per call).
            # SLOW CONTINUOUS RAMP from zero: +0.5 % of the limit every 0.1 s
            # sim (0.047 limit/s). A free fruit on the soft pj springs swings to
            # the pj stop first; the 2 s ramp-in to 0.95 slammed it there and the
            # impact broke fruit_17 at 1.12x. Increments only (wrenches SUM).
            T, broke = 0.0, False
            ok, why = G.clear_wrench(world, "%s::fruit" % fr)
            dT = 0.005 * m_lim
            qs_on, qs_unsettled = qs, 0
            rec["qs"] = dict(hold_s=QS_HOLD_S, max_s=QS_MAX_S, give_up=QS_GIVE_UP) if qs else None
            while not broke and not dead() and len(rec["steps"]) < 340:
                ok, why = G.apply_wrench(world, "%s::fruit" % fr, torque=tuple(dT * a))
                T += dT
                t_s = st["sim"]
                while st["sim"] < t_s + 0.1 and not dead():
                    time.sleep(0.05)
                qs_wait = None
                if qs_on:
                    with lk:
                        gone_ = any(("detach|%s|" % fr) in e[1] for e in st["events"][n_ev:])
                    if not gone_:
                        qs_wait = wait_still(fr, A[fr]["id"], hold=QS_HOLD_S, max_s=QS_MAX_S)
                        qs_unsettled = 0 if qs_wait[1] else qs_unsettled + 1
                        if qs_unsettled >= QS_GIVE_UP:
                            qs_on = False
                            rec["qs"]["gave_up_at_T"] = round(T, 5)
                            rec["qs"]["gave_up_at_T_ratio"] = round(T / m_lim, 4)
                pp = link_pos([fr, kn])
                with lk:
                    ev = [e for e in st["events"][n_ev:] if ("detach|%s|" % fr) in e[1]]
                M_ext = None
                if fr in pp and kn in pp:
                    M_vec = T * a + np.cross(pp[fr] - pp[kn], W) - M_rest
                    M_ext = float(math.hypot(M_vec[0], M_vec[1]))
                step = dict(fruit=fr, T=round(T, 5), M_ext=None if M_ext is None else round(M_ext, 5),
                            ok=ok, sim=round(st["sim"], 3), wall=round(time.time() - t_wall0, 1),
                            broke=bool(ev))
                if qs_wait is not None:
                    step["qs_wait_s"], step["qs_still"] = qs_wait
                # what the NODE sees: its status line for this fruit, and the
                # knuckle joint angles (to tell "not loaded" from "not breaking")
                mm = re.search(r"%s F=[^,]*" % re.escape(fr), st["status"])
                step["node_status"] = mm.group(0) if mm else None
                with lk:
                    js_ = st["js"]
                if js_:
                    step["knuckle_q"] = {n: round(q_, 4) for n, q_ in js_[1].items()
                                         if n.startswith(A[fr]["id"] + "_abscission_")
                                         or n.startswith(A[fr]["id"] + "_pj")}
                step["clearance"] = clearances(fr)
                rec["steps"].append(step)
                steps_log.write(json.dumps(step) + "\n")
                steps_log.flush()
                if ev:
                    broke = True
                    rec["event"] = ev[0][1][:300]
                    held = [s_ for s_ in rec["steps"][:-1] if s_["M_ext"] is not None]
                    rec["M_ext_last_held"] = held[-1]["M_ext"] if held else None
                    rec["M_ext_at_break"] = M_ext
                    rec["ratio_to_limit"] = None if M_ext is None else round(M_ext / m_lim, 4)
                elif M_ext is not None and M_ext > 1.6 * m_lim:
                    break
            G.clear_wrench(world, "%s::fruit" % fr)
            rec["broke"] = broke
            if qs:
                # quasi-static means the break came within one increment of a
                # state at rest: was the fruit still after the increment before?
                gated = [s_ for s_ in rec["steps"] if "qs_still" in s_ and not s_["broke"]]
                rec["qs"]["settled_increments"] = sum(1 for s_ in gated if s_["qs_still"])
                rec["qs"]["gated_increments"] = len(gated)
                rec["qs"]["settled_before_break"] = gated[-1]["qs_still"] if gated else None
            # (2) judge from the KNUCKLE'S OWN moment, k_knuckle * |theta - rest|
            # at full joint_state rate (rest = first sample, before any wrench;
            # the node learned its rest at the static moment, 5 s sim earlier)
            # keep logging 0.5 s sim past the break, so the release (the
            # knuckle unloading) is in the log for delay_release_s
            t_end = st["sim"] + 0.5
            while broke and st["sim"] < t_end and not dead():
                time.sleep(0.2)
            with lk:
                st["kn_log_id"] = None
                kl = list(st["kn_log"])
            k_kn = float(meta.get("k_knuckle_Nm_per_rad", 0.169153177))
            if kl:
                r0 = kl[0][1:]
                Mk = [(t_, k_kn * math.hypot(qx - r0[0], qy - r0[1])) for t_, qx, qy in kl]
                with open(os.path.join(out, "knuckle_%s.jsonl" % fr), "w") as f_:
                    for (t_, qx, qy), (_, mk) in zip(kl, Mk):
                        f_.write(json.dumps(dict(sim=round(t_, 4), qx=round(qx, 5), qy=round(qy, 5),
                                                 M=round(mk, 5))) + "\n")
                ev_t = None
                if broke:
                    with lk:
                        ev_ = [e for e in st["events"][n_ev:] if ("detach|%s|" % fr) in e[1]]
                    ev_t = ev_[0][0] if ev_ else None
                before = [mk for t_, mk in Mk if ev_t is None or t_ < ev_t]
                cross = next((t_ for t_, mk in Mk if mk >= m_lim), None)
                # physical release, same method for both evaluators
                # (release_delay.py): from the limit on, the first sample from
                # which the knuckle runs at >= 2.5 rad/s for 5 samples -- a
                # severed knuckle unwinds at its 3.0 rad/s velocity limit. Not
                # separable from a swing that itself reaches that speed.
                rel = None
                if cross is not None:
                    i0 = next(i for i, (t_, _qx, _qy) in enumerate(kl) if t_ >= cross)
                    w = [math.hypot(kl[i + 1][1] - kl[i][1], kl[i + 1][2] - kl[i][2])
                         / max(kl[i + 1][0] - kl[i][0], 1e-4) for i in range(len(kl) - 1)]
                    rel = next((kl[k][0] for k in range(i0, len(w) - 5)
                                if all(x >= 2.5 for x in w[k:k + 5])), None)
                # the plugin's own timing (break_eval sim): first step over the
                # envelope, the severing step, its dt, and its exact peak moment
                pl = {}
                if broke:
                    with lk:
                        evs = [e[1] for e in st["events"][n_ev:] if ("detach|%s|" % fr) in e[1]]
                    if evs and "|eval=sim|" in evs[0]:
                        kv = dict(f_.split("=", 1) for f_ in evs[0].split("|") if "=" in f_)
                        num = lambda k: float(re.sub(r"[^0-9.eE+-]", "", kv[k]))  # noqa: E731
                        pl = dict(t_first_over=num("t_first_over"), t_sever=num("t_exact"),
                                  steps_over=int(kv["steps_over"]), dt=num("dt"),
                                  peak_M=num("peak_M"))
                        if "peak_M_raw" in kv:   # bend filter: the raw peak too
                            pl["peak_M_raw"] = num("peak_M_raw")
                            pl["ratio_peak_M_raw"] = round(pl["peak_M_raw"] / m_lim, 4)
                            pl["filter"] = kv.get("filter")
                        pl["delay_s"] = round(pl["t_sever"] - pl["t_first_over"] + pl["dt"], 5)
                        pl["ratio_peak_M"] = round(pl["peak_M"] / m_lim, 4)
                rec["knuckle"] = dict(
                    k_knuckle=k_kn, n_samples=len(Mk), rest=[round(v, 5) for v in r0],
                    M_max_before_break=round(max(before), 5) if before else None,
                    ratio_max_before_break=round(max(before) / m_lim, 4) if before else None,
                    t_first_at_limit=cross, t_detach_event=ev_t,
                    delay_s=None if (cross is None or ev_t is None) else round(ev_t - cross, 4),
                    t_release=rel,
                    delay_release_s=None if (cross is None or rel is None) else round(rel - cross, 4),
                    plugin=pl,
                    within_5pct=(bool(broke) and bool(before)
                                 and 0.95 <= max(before) / m_lim <= 1.05))
        res["bend_limit_Nm"] = m_lim
        # KNOCK-ON breaks: detaches of fruit that were not being bent, once the
        # bends began (a falling test fruit hitting its neighbours)
        bent = set(b_.get("fruit") for b_ in res["bend"])
        with lk:
            if st.get("all_log") is not None:
                st["all_log"].close()
                st["all_log"] = None
            res["knock_on"] = [e_ for e_ in st["events"][n_ev_bend0:]
                               if e_[1].startswith("detach|") and e_[1].split("|")[1] not in bent]
finally:
    res["dead_processes"] = dead()
    res["valid"] = not res["dead_processes"]
    if res["dead_processes"]:
        res["invalid_reason"] = "rig process(es) exited before the end: %s" % res["dead_processes"]
    json.dump(res, open(os.path.join(out, "settle.json"), "w"), indent=1)
    for p in procs:
        try:
            os.killpg(p.pid, 2)
        except ProcessLookupError:
            pass
    time.sleep(4)
    for p in procs:
        try:
            os.killpg(p.pid, 9)
        except ProcessLookupError:
            pass
print(json.dumps({k: v for k, v in res.items() if k != "joints"}, indent=1)[:4000])
