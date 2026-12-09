#!/usr/bin/env python3
"""
Seeded scene randomisation + episode metadata.

Design note: the target plant is welded to the world by a fixed joint (so the
stem does not topple), which means a set-pose call cannot move it.
Randomisation is therefore done by remove + respawn at the sampled pose. This is
slower but correct; teleporting a world-welded model silently does nothing and
would have produced an entire dataset with an unrandomised target.

NEITHER THE JOINT COUNT NOR THE SCENE IS ASSUMED. The joint names come from the
arm_velocity_controller's own `joints` parameter (the controller config that is
actually loaded), and the placement/start block is selected by the `arm`
parameter. The shipped generic6r target at x = 0.32 is 0.497 m from the
potato_arm's base and out of its reach - hardcoding one scene would have turned
every potato_arm episode into a censored failure blamed on the controller. See
DESIGN_DECISIONS D-16.

Publishes:
  /sim/episode_start  std_msgs/Bool    (transient local)  - controllers engage
  /sim/episode_meta   std_msgs/String  (transient local)  - JSON, mirrored to
                                                            log_dir

ROS 2 / FORTRESS PORT NOTES (docs/migration/ROS2_PORT.md M-18)
--------------------------------------------------------------
THE START POSE IS NOW DRIVEN, NOT TELEPORTED, AND THAT IS A REAL CHANGE.

Classic had /gazebo/set_model_configuration, which wrote joint angles straight
into the physics state while paused. Fortress has no equivalent at all. The arm
deliberately exposes only a VELOCITY command interface (a position interface
would add an undocumented integrator inside the plant - see
config/controllers.yaml), so the only way to reach a sampled start
configuration is to command it there and wait.

So settle_to_pose() runs a proportional velocity move to the sampled q0 and
then VERIFIES the result. If it does not converge inside the timeout the
episode is REFUSED rather than started from wherever the arm happened to stop:
an episode that believes it randomised the start pose, and did not, contributes
a whole condition's worth of results from one pose while claiming a
distribution.

The consequences to be aware of when comparing with ROS 1 results:
  * the arm passes through intermediate configurations on its way to q0, so
    the plant is excited before t=0 in a way it was not under Classic;
  * settle_s now covers that motion as well as physics settling, and the
    metadata records the MEASURED convergence error so a marginal start is
    visible in the result file rather than assumed away.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import rclpy
from rcl_interfaces.srv import GetParameters
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String

from ua_ibvs_sim import gz_services as GZ
from ua_ibvs_sim import sim_config

LATCHED_QOS = QoSProfile(depth=1,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST)


def git_sha(path):
    try:
        return subprocess.check_output(
            ["git", "-C", path, "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                    # noqa: BLE001
        return "unknown"


class TargetRandomizer(Node):

    def __init__(self):
        super().__init__("target_randomizer")

        self.declare_parameter("arm", "generic6r")
        self.declare_parameter("world", "ibvs_bench")
        self.declare_parameter("model_package_share", "")
        self.declare_parameter("log_dir", "~/ua_ibvs_results")
        # How the driven start pose is judged to have arrived.
        self.declare_parameter("settle_tol_rad", 0.02)
        self.declare_parameter("settle_timeout_s", 25.0)
        self.declare_parameter("settle_gain", 1.2)

        self.cfg, self.params_sha, self.params_path = \
            sim_config.declare_and_load(self)
        self.seed = int((self.cfg.get("episode", {}) or {}).get("seed", 0))
        self.rng = np.random.default_rng(self.seed)
        self.log_dir = os.path.expanduser(
            self.get_parameter("log_dir").value)
        self.world = self.get_parameter("world").value

        # Which arm, and therefore which scene block and how many joints.
        self.arm = self.get_parameter("arm").value
        arms = (self.cfg.get("target", {}) or {}).get("arms", {}) or {}
        if self.arm not in arms:
            raise RuntimeError(
                "no target.arms['%s'] block in %s; have %s. Refusing to fall "
                "back to another arm's scene - its target may be outside this "
                "arm's reach."
                % (self.arm, self.params_path, sorted(arms.keys())))
        self.scene = arms[self.arm]

        self.joints = self._controller_joints()

        for key in ("nominal_q", "jitter_q"):
            n = len(self.scene[key])
            if n != len(self.joints):
                raise RuntimeError(
                    "target.arms['%s'].%s has %d entries but the controller "
                    "drives %d joints %s - a length mismatch here would "
                    "silently mis-assign every start angle"
                    % (self.arm, key, n, len(self.joints), self.joints))

        self.get_logger().info(
            "[randomizer] seed=%d arm=%s joints=%s world=%s"
            % (self.seed, self.arm, self.joints, self.world))

        if not GZ.world_ready(self.world, timeout_ms=60000):
            raise RuntimeError(
                "world '%s' does not answer /world/%s/control after 60 s; the "
                "simulator is not up, or the world name differs from the one "
                "in worlds/*.world" % (self.world, self.world))

        self.pub_cmd = self.create_publisher(
            Float64MultiArray, "/arm_velocity_controller/commands", 1)
        self.pub_start = self.create_publisher(
            Bool, "/sim/episode_start", LATCHED_QOS)
        self.pub_meta = self.create_publisher(
            String, "/sim/episode_meta", LATCHED_QOS)

        self.q = None
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)

    # ------------------------------------------------------------- plumbing
    def _on_js(self, msg):
        idx = {n: i for i, n in enumerate(msg.name)}
        try:
            self.q = np.array([msg.position[idx[j]] for j in self.joints],
                              dtype=float)
        except KeyError:
            pass

    def _controller_joints(self):
        cli = self.create_client(GetParameters,
                                 "/arm_velocity_controller/get_parameters")
        if not cli.wait_for_service(timeout_sec=60.0):
            raise RuntimeError(
                "/arm_velocity_controller is not up after 60 s, so the arm's "
                "joint names are unknown. controllers.yaml was not loaded, or "
                "the controller failed to activate.")
        fut = cli.call_async(GetParameters.Request(names=["joints"]))
        rclpy.spin_until_future_complete(self, fut, timeout_sec=15.0)
        res = fut.result()
        if res is None or not res.values or not res.values[0].string_array_value:
            raise RuntimeError(
                "arm_velocity_controller has no `joints` parameter set")
        return list(res.values[0].string_array_value)

    def wait_msg(self, topic, mtype, timeout, qos=10):
        box = {}
        sub = self.create_subscription(mtype, topic,
                                       lambda m: box.setdefault("msg", m), qos)
        deadline = time.time() + timeout
        try:
            while time.time() < deadline and rclpy.ok() and "msg" not in box:
                rclpy.spin_once(self, timeout_sec=0.1)
        finally:
            self.destroy_subscription(sub)
        return box.get("msg")

    # ---------------------------------------------------------------- sampling
    def sample_target_pose(self):
        s = self.scene
        nom = np.asarray(s["nominal_xyz"], dtype=float)
        jit = np.asarray(s["jitter_xyz"], dtype=float)
        xyz = nom + self.rng.uniform(-jit, jit)
        yaw = float(self.rng.uniform(-s["jitter_yaw"], s["jitter_yaw"]))
        return xyz, yaw

    def sample_arm_q(self):
        s = self.scene
        nom = np.asarray(s["nominal_q"], dtype=float)
        jit = np.asarray(s["jitter_q"], dtype=float)
        return nom + self.rng.uniform(-jit, jit)

    # ---------------------------------------------------------------- actions
    def _model_sdf_path(self):
        override = self.get_parameter("model_package_share").value
        roots = []
        if override:
            roots.append(override)
        try:
            from ament_index_python.packages import get_package_share_directory
            roots.append(get_package_share_directory("ua_ibvs_sim"))
        except Exception:                                # noqa: BLE001
            pass
        roots.append(os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..")))
        for r in roots:
            p = os.path.join(r, "models", "tomato_plant", "model.sdf")
            if os.path.isfile(p):
                return p
        raise RuntimeError(
            "tomato_plant/model.sdf not found under any of: %s" % roots)

    def respawn_target(self, name, xyz, yaw):
        sdf_path = self._model_sdf_path()
        # remove is a no-op when the model is absent, and the reply says so;
        # it is not an error worth stopping for.
        ok, detail = GZ.remove(self.world, name)
        if not ok:
            self.get_logger().info(
                "[randomizer] remove %s: %s (continuing; it may not have "
                "existed yet)" % (name, detail))
        self.spin_for(0.4)          # deletion is asynchronous inside the sim

        ok, detail = GZ.spawn_sdf_file(self.world, name, sdf_path,
                                       x=float(xyz[0]), y=float(xyz[1]),
                                       z=float(xyz[2]), yaw=yaw)
        if not ok:
            raise RuntimeError(
                "spawning %s at %s failed: %s. An episode with no target is "
                "not an episode." % (name, np.round(xyz, 4).tolist(), detail))
        self.spin_for(0.4)

    def spin_for(self, seconds):
        end = time.time() + seconds
        while time.time() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)

    def settle_to_pose(self, q_target):
        """Drive the arm to q_target on the velocity interface and VERIFY it.

        Returns (ok, worst_error_rad, worst_joint). See the module header for
        why this replaced set_model_configuration and what it changes.
        """
        tol = float(self.get_parameter("settle_tol_rad").value)
        timeout = float(self.get_parameter("settle_timeout_s").value)
        gain = float(self.get_parameter("settle_gain").value)
        n = len(self.joints)

        deadline = time.time() + timeout
        worst = float("inf")
        wj = self.joints[0]
        while time.time() < deadline and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.q is None:
                continue
            err = q_target - self.q
            k = int(np.argmax(np.abs(err)))
            worst, wj = float(np.abs(err[k])), self.joints[k]
            if worst <= tol:
                self.pub_cmd.publish(Float64MultiArray(data=[0.0] * n))
                return True, worst, wj
            # Proportional, saturated well inside the joint velocity limit so
            # this move cannot itself trip a limit.
            u = np.clip(gain * err, -0.8, 0.8)
            self.pub_cmd.publish(
                Float64MultiArray(data=[float(v) for v in u]))

        self.pub_cmd.publish(Float64MultiArray(data=[0.0] * n))
        return False, worst, wj

    # ---------------------------------------------------------------- run
    def _camera_info_source(self):
        """"simulator" | "synthesised" | "unknown" - never guessed.

        THE TIMEOUT MUST OUTLAST THE PROBE. camera_info_node measures whether
        the simulator publishes before it decides anything, so the verdict is
        not available for probe_s after startup. Waiting too little duly
        records "unknown" on a run whose topic later reads "synthesised",
        which is exactly the audit gap the field exists to close: MATH_SPEC
        1.1 makes fx load-bearing for every 1/Z term, so a result that cannot
        say where fx came from is unusable.

        The topic is transient-local, so a value published before this call
        still arrives immediately; the timeout only covers the case where the
        probe is still running.
        """
        timeout = 30.0
        msg = self.wait_msg("/sim/camera_info_source", String, timeout,
                            qos=LATCHED_QOS)
        if msg is None:
            self.get_logger().warn(
                "[randomizer] /sim/camera_info_source silent for %.1f s; "
                "recording 'unknown' rather than assuming" % timeout)
            return "unknown"
        return msg.data

    def run(self):
        GZ.pause(self.world, True)

        xyz, yaw = self.sample_target_pose()
        q0 = self.sample_arm_q()

        self.respawn_target(
            (self.cfg.get("target", {}) or {}).get("model_name",
                                                   "target_plant"),
            xyz, yaw)

        # The arm has to be RUNNING to be driven to its start pose - see the
        # module header. Under Classic this happened while paused.
        GZ.pause(self.world, False)

        ok_settle, worst_err, worst_joint = self.settle_to_pose(q0)
        if not ok_settle:
            raise RuntimeError(
                "the arm did not reach its sampled start pose: worst joint %s "
                "off by %.4f rad, tolerance %.4f. Refusing to start an episode "
                "from an unknown configuration - see D-16 and the module "
                "header." % (worst_joint, worst_err,
                             float(self.get_parameter("settle_tol_rad").value)))

        settle = float((self.cfg.get("episode", {}) or {}).get("settle_s", 1.0))
        self.spin_for(settle)

        pkg_dir = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), ".."))

        meta = {
            "seed": self.seed,
            "arm": self.arm,
            "arm_joints": self.joints,
            "target_xyz": [float(v) for v in xyz],
            "target_yaw": yaw,
            "arm_q0": [float(v) for v in q0],
            "settle_s": settle,
            # MEASURED, not assumed: how close the driven start pose actually
            # got. Under ROS 1 this was exact by construction.
            "start_pose_worst_error_rad": worst_err,
            "start_pose_worst_joint": worst_joint,
            "start_pose_method": "driven_velocity_settle",
            "git_sha": git_sha(pkg_dir),
            "sim_params": self.cfg,
            "sim_params_path": self.params_path,
            "sim_params_sha256": self.params_sha,
            "ros_distro": os.environ.get("ROS_DISTRO", "unknown"),
            "simulator": "gazebo_fortress",
            # Which source supplied the intrinsics. MATH_SPEC 1.1 makes fx
            # load-bearing for every 1/Z term, so a result that does not say
            # where fx came from cannot be audited.
            "camera_info_source": self._camera_info_source(),
            "ros_time_at_start": self.get_clock().now().nanoseconds * 1e-9,
        }

        try:
            os.makedirs(self.log_dir, exist_ok=True)
            out = os.path.join(self.log_dir,
                               "episode_seed%04d.json" % self.seed)
            with open(out, "w") as fh:
                json.dump(meta, fh, indent=2)
            self.get_logger().info("[randomizer] metadata -> %s" % out)
        except OSError as exc:
            self.get_logger().warn(
                "[randomizer] could not write metadata: %s" % exc)

        self.pub_meta.publish(String(data=json.dumps(meta)))
        self.pub_start.publish(Bool(data=True))
        self.get_logger().info(
            "[randomizer] episode start; target=%s yaw=%.3f start pose within "
            "%.4f rad (%s)" % (np.round(xyz, 4).tolist(), yaw, worst_err,
                               worst_joint))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TargetRandomizer()
        node.run()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:        # fail loudly: a silent randomiser is worse
        print("[randomizer] fatal: %s" % exc, file=sys.stderr)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        raise SystemExit(1)
    finally:
        if node is not None and rclpy.ok():
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
