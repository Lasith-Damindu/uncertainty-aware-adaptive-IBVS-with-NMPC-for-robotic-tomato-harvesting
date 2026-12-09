#!/usr/bin/env python3
"""
Seeded disturbance generator: occlusion, illumination, and optional wind.

All streams are deterministic schedules evaluated against ONE episode clock,
so a given (seed, sim_params.yaml) pair reproduces the identical disturbance
trajectory. That is what makes paired statistical tests across controller
variants legitimate - the controllers face literally the same scene.

WIND IS OPTIONAL (Phase 1a). Controlled by `wind.enabled` in sim_params.yaml
(default: false). When enabled, an Ornstein-Uhlenbeck gust is published as a
PERSISTENT wrench on /world/<w>/wrench/persistent:
    dF = -(F / tau) dt + sigma * sqrt(2 / tau) dW

The wind stream uses the RNG stream at seed+100003 (the same decorrelation
offset used before D-32). Occlusion and illumination draw no random numbers;
they are fixed `events:` lists. The tick rate is `disturbances.tick_rate_hz`
(50 Hz default), shared by all streams.

ROS 2 / FORTRESS PORT NOTES (docs/migration/ROS2_PORT.md M-17)
--------------------------------------------------------------
OCCLUSION uses /world/<w>/set_pose instead of /gazebo/set_model_state, and
ILLUMINATION uses /world/<w>/light_config instead of
/gazebo/set_light_properties. Both are service calls at whole-tenths of a
second, so the `ign service` round trip is not on any hot path.

WIND uses /world/<w>/wrench/persistent (set) and /world/<w>/wrench/clear.
Persistent wrenches ACCUMULATE rather than replace, so changing the force
requires clear-then-set. This node clears before every set to avoid the
ordering hazard that made the original wind stream unreportable.
"""
import sys
import time

import numpy as np
import rclpy
import tf2_ros
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Bool

from ua_ibvs_sim import gz_services as GZ
from ua_ibvs_sim import sim_config

try:
    from ros_gz_interfaces.msg import Entity, EntityWrench
except ImportError:  # pragma: no cover
    Entity = EntityWrench = None


class DisturbanceManager(Node):

    def __init__(self):
        super().__init__("disturbance_manager")

        self.declare_parameter("world", "ibvs_bench")
        # `wind_plants` is GONE, not renamed (D-32). It named the models whose
        # `fruit` link the gust was addressed to, and nothing else read it.
        # Launch files that still pass it will be rejected by rclpy as an
        # undeclared parameter, which is the loud failure we want: a caller
        # setting it believes this node still makes wind.

        self.declare_parameter("wind_enabled", False)

        self.cfg, self.params_sha, _p = sim_config.declare_and_load(self)
        seed = int((self.cfg.get("episode", {}) or {}).get("seed", 0))

        # Wind uses the RNG stream at seed+100003 (same decorrelation offset as
        # pre-D-32). Occlusion and illumination draw no random numbers; they are
        # fixed `events:` lists. This keeps the wind stream reproducible and
        # independent of the other streams.
        self.wind_rng = np.random.RandomState(seed + 100003)

        self.world = self.get_parameter("world").value

        self.t0 = None
        self.started = False
        self.create_subscription(Bool, "/sim/episode_start", self._on_start, 1)

        self.occ_cfg = self.cfg.get("occlusion", {}) or {}
        self.light_cfg = self.cfg.get("illumination", {}) or {}
        self.wind_cfg = self.cfg.get("wind", {}) or {}
        # Launch argument overrides YAML config
        self.wind_enabled = bool(self.get_parameter("wind_enabled").value or self.wind_cfg.get("enabled", False))

        # RELOCATED FROM wind.rate_hz (D-32). Read from its own block rather
        # than defaulted in Python: the development notes' config convention puts tuning
        # constants in YAML, and this one sets how finely an event boundary is
        # resolved. Missing key is an ERROR, not a silent default -- a
        # sim_params.yaml written before D-32 has no `disturbances:` block, and
        # silently running it at a guessed rate would make two runs with
        # different event quantisation look like one condition.
        dist_cfg = self.cfg.get("disturbances")
        if not dist_cfg or "tick_rate_hz" not in dist_cfg:
            raise RuntimeError(
                "sim_params.yaml has no `disturbances.tick_rate_hz`. It was "
                "relocated there from `wind.rate_hz` when wind was removed "
                "(D-32); a file written before that carries `wind.rate_hz` "
                "instead. Add `disturbances: {tick_rate_hz: 50.0}` to keep "
                "event timing identical to the pre-D-32 runs.")
        self.rate_hz = float(dist_cfg["tick_rate_hz"])
        self.dt = 1.0 / self.rate_hz
        self.fired_occ = set()
        self.fired_light = set()
        self.occ_active_until = None

        # Wind state (Ornstein-Uhlenbeck process)
        self.wind_force = np.zeros(3, dtype=float)
        self.wind_target = None  # link to apply wind to (e.g., "target_plant::fruit")

        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)

        # THE OCCLUDER MUST EXIST BEFORE THE FIRST TICK COMMANDS IT.
        #
        # Fortress's SetPose replies `data: true` even when it cannot resolve
        # the entity: the Boolean means "command queued", not "command
        # executed". Resolution happens later, inside UserCommands, and its
        # only trace is a console line the client never sees. MEASURED on
        # arm:=potato_arm: 16 x "[Err] [UserCommands.cc:1465] Unable to update
        # the pose for entity id:[0], name[occluder]" across three occlusion
        # events, with _move_occluder reporting success every single time and
        # the benchmark quietly testing no occlusion at all.
        #
        # So the return code cannot be trusted and the entity is resolved HERE,
        # once, against the world's own pose stream. A missing occluder
        # disables the stream loudly rather than erroring on every tick.
        #
        # This is a CHECK, not a repair. It does not spawn an occluder: the bio
        # scene drops it deliberately (harvest_bench.world's header -- that
        # plant's own canopy is the occlusion, and adding a synthetic leaf
        # would make the occlusion fraction a sum of one controlled and one
        # uncontrolled term), and quietly manufacturing one would substitute a
        # different experiment for the one that was asked for.
        if self.occ_cfg.get("enabled", False):
            occ_name = self.occ_cfg.get("model_name", "occluder")
            entities = GZ.world_entities(self.world, timeout_ms=10000)
            if entities is None:
                self.get_logger().error(
                    "[disturb] world %r did not answer on "
                    "/world/%s/pose/info within 10 s, so the occluder %r could "
                    "not be resolved. OCCLUSION IS DISABLED for this run "
                    "rather than commanded blind -- SetPose reports success "
                    "even when the entity does not exist. Do not report "
                    "occlusion robustness from this run."
                    % (self.world, self.world, occ_name))
                self.occ_cfg = dict(self.occ_cfg, enabled=False)
            elif occ_name not in entities:
                self.get_logger().error(
                    "[disturb] occluder %r IS NOT IN WORLD %r. OCCLUSION IS "
                    "DISABLED for this run; the %d scheduled event(s) will not "
                    "fire and this benchmark is NOT testing occlusion. Do not "
                    "report occlusion robustness from it. The world publishes "
                    "%d entities: %s. The bench world (worlds/ibvs_bench.world)"
                    " carries a model://occluder_leaf named %r; the bio world "
                    "(worlds/harvest_bench.world) deliberately does not -- see "
                    "its header. If you meant the bench scene, launch with "
                    "scene:=bench."
                    % (occ_name, self.world,
                       len(self.occ_cfg.get("events", []) or []),
                       len(entities), ", ".join(sorted(entities)), occ_name))
                self.occ_cfg = dict(self.occ_cfg, enabled=False)
            else:
                self.get_logger().info(
                    "[disturb] occluder %r resolved in world %r; %d event(s) "
                    "scheduled" % (occ_name, self.world,
                                   len(self.occ_cfg.get("events", []) or [])))

        if self.light_cfg.get("enabled", False):
            ok = GZ.world_ready(self.world, timeout_ms=10000)
            if not ok:
                self.get_logger().warn(
                    "[disturb] world %s does not answer; illumination sweeps "
                    "DISABLED. Do not report illumination robustness from "
                    "this run." % self.world)
                self.light_cfg = dict(self.light_cfg, enabled=False)

        # Wind publisher (only if enabled and bridge available)
        self.wind_pub = None
        self.wind_clear_pub = None
        if self.wind_enabled:
            if EntityWrench is not None:
                self.wind_pub = self.create_publisher(
                    EntityWrench, "/world/%s/wrench/persistent" % self.world, 1)
                self.wind_clear_pub = self.create_publisher(
                    Entity, "/world/%s/wrench/clear" % self.world, 1)
                # Wait for bridge discovery
                deadline = time.time() + 10.0
                while (time.time() < deadline
                       and self.wind_pub.get_subscription_count() == 0):
                    time.sleep(0.1)
                if self.wind_pub.get_subscription_count() == 0:
                    self.get_logger().warn(
                        "nothing is subscribed to /world/%s/wrench/persistent "
                        "after 10 s; wind will not be applied. Is ros_gz_bridge running?"
                        % self.world)
                    self.wind_enabled = False
                    self.wind_pub = None
                    self.wind_clear_pub = None
            else:
                self.get_logger().warn(
                    "ros_gz_interfaces not available; wind disabled")
                self.wind_enabled = False

        self.create_timer(self.dt, self._tick)
        self.get_logger().info(
            "[disturb] seed=%d occlusion=%s illumination=%s wind=%s rate=%.1f Hz"
            % (seed, self.occ_cfg.get("enabled", False),
               self.light_cfg.get("enabled", False), self.wind_enabled, self.rate_hz))

    def _on_start(self, msg):
        if msg.data and not self.started:
            self.started = True
            self.t0 = self.get_clock().now().nanoseconds * 1e-9
            self.get_logger().info("[disturb] episode clock started")

    def _fruit_position(self):
        link = (self.cfg.get("target", {}) or {}).get("fruit_link",
                                                      "target_plant::fruit")
        # gz names links scoped by model; accept either spelling.
        for name in (link, link.split("::")[-1]):
            p = GZ.link_pose(self.world, name)
            if p is not None:
                return np.asarray(p, dtype=float)
        return None

    def _camera_position(self):
        try:
            tr = self.tf_buf.lookup_transform(
                "world", "gemini305_left_camera_optical_frame", Time(),
                Duration(seconds=0.2))
            t = tr.transform.translation
            return np.array([t.x, t.y, t.z])
        except Exception:                                # noqa: BLE001
            return None

    def _move_occluder(self, xyz):
        name = self.occ_cfg.get("model_name", "occluder")
        ok, detail = GZ.set_pose(self.world, name, float(xyz[0]),
                                 float(xyz[1]), float(xyz[2]))
        if not ok:
            self.get_logger().warn(
                "[disturb] occluder move failed: %s" % detail,
                throttle_duration_sec=5.0)

    def step_occlusion(self, t):
        if not self.occ_cfg.get("enabled", False):
            return
        events = self.occ_cfg.get("events", []) or []

        for i, ev in enumerate(events):
            if i in self.fired_occ:
                continue
            if t >= float(ev["t_start_s"]):
                self.fired_occ.add(i)
                self.occ_active_until = t + float(ev["duration_s"])
                self.get_logger().info(
                    "[disturb] occlusion #%d for %.2fs at t=%.2f"
                    % (i, float(ev["duration_s"]), t))

        if self.occ_active_until is None:
            return

        if t >= self.occ_active_until:
            self.occ_active_until = None
            self._move_occluder(self.occ_cfg.get("parked_pose",
                                                 [0.2, -0.6, 0.38]))
            return

        fruit = self._fruit_position()
        cam = self._camera_position()
        if fruit is None or cam is None:
            self.get_logger().warn(
                "[disturb] cannot place occluder: missing fruit or camera pose",
                throttle_duration_sec=5.0)
            return
        # 35% of the way from the fruit toward the camera: close enough to fill
        # the view, far enough not to collide with the gripper
        self._move_occluder(fruit + 0.35 * (cam - fruit))

    # ------------------------------------------------------------ illumination
    def step_illumination(self, t):
        if not self.light_cfg.get("enabled", False):
            return
        base = np.asarray(
            self.light_cfg.get("base_diffuse", [0.72, 0.72, 0.70]), dtype=float)
        for i, ev in enumerate(self.light_cfg.get("events", []) or []):
            if i in self.fired_light or t < float(ev["t_start_s"]):
                continue
            self.fired_light.add(i)
            s = float(ev["scale"])
            c = np.clip(base * s, 0.0, 1.0)
            ok, detail = GZ.set_light_diffuse(
                self.world, self.light_cfg.get("light_name",
                                               "workspace_light"),
                float(c[0]), float(c[1]), float(c[2]))
            if ok:
                self.get_logger().info(
                    "[disturb] illumination x%.2f at t=%.2f" % (s, t))
            else:
                self.get_logger().warn(
                    "[disturb] set_light failed: %s" % detail)

    # ------------------------------------------------------------ wind (Phase 1a)
    def step_wind(self, t):
        if not self.wind_enabled:
            return
        # Initialize target link from config or default to first fruit
        if self.wind_target is None:
            link = (self.cfg.get("target", {}) or {}).get("fruit_link",
                                                          "target_plant::fruit")
            self.wind_target = link

        # OU process: dF = -(F / tau) dt + sigma * sqrt(2 / tau) dW
        tau = float(self.wind_cfg.get("tau_s", 2.0))
        sigma = float(self.wind_cfg.get("sigma_N", 0.5))
        # Force components: only horizontal (x, y) by default
        # dW ~ N(0, sqrt(dt))
        dW = self.wind_rng.normal(0.0, np.sqrt(self.dt), size=2)
        drift = -self.wind_force[:2] / tau * self.dt
        diffusion = sigma * np.sqrt(2.0 / tau) * dW
        self.wind_force[:2] += drift + diffusion
        # z-component stays zero (no vertical gust)

        # Clear then set to avoid accumulation ordering hazard
        if self.wind_clear_pub is not None:
            self.wind_clear_pub.publish(Entity(name=self.wind_target, type=Entity.LINK))
        if self.wind_pub is not None:
            m = EntityWrench()
            m.entity = Entity(name=self.wind_target, type=Entity.LINK)
            m.wrench.force.x = float(self.wind_force[0])
            m.wrench.force.y = float(self.wind_force[1])
            m.wrench.force.z = float(self.wind_force[2])
            self.wind_pub.publish(m)

    # ------------------------------------------------------------------- run
    def _tick(self):
        if not (self.started and self.t0 is not None):
            return
        t = self.get_clock().now().nanoseconds * 1e-9 - self.t0
        self.step_occlusion(t)
        self.step_illumination(t)
        self.step_wind(t)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = DisturbanceManager()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:                             # noqa: BLE001
        print("[disturb] fatal: %s" % exc, file=sys.stderr)
        if rclpy.ok():
            rclpy.shutdown()
        raise SystemExit(1)
    finally:
        # CLEAR WIND WRENCH ON SHUTDOWN. A persistent wrench survives the
        # publisher that set it, so we must clear it explicitly.
        if node is not None and node.wind_enabled and node.wind_clear_pub is not None:
            node.wind_clear_pub.publish(Entity(name=node.wind_target or "target_plant::fruit", type=Entity.LINK))
        # The occluder is left where it is, exactly as before: its pose is not
        # a latched force and the next run re-parks it.
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
