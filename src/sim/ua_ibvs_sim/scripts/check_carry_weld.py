#!/usr/bin/env python3
"""Fixture: does the carry weld actually hold a body to the jaw through motion?

WHY THIS FIXTURE EXISTS RATHER THAN A PICK-AND-PLACE RUN. Verifying the weld
through the full pipeline needs a successful pick, and the pipeline succeeds
about one run in three (D-41), so a failed run tells you nothing about the weld.
This spawns a probe body AT THE GRIPPER, welds it, and drives the arm -- no
detector, no servo, no sequencer.

WHAT IT MEASURES, AND WHY TWO METRICS
=====================================
1. FOLLOW RATIO, in world: |fruit displacement| / |jaw displacement| over a
   sweep. A welded body tracks the jaw, ratio ~1. A free body left behind gives
   ~0. This is frame-independent and immune to the trap below.

2. CO-STAMPED RELATIVE DRIFT: |(fruit-jaw) - (fruit-jaw)_0|, using only pose
   pairs whose stamps are within `max_skew_s`.

   THE SECOND METRIC IS A TRAP WITHOUT THE CO-STAMPING, and it cost a full
   debugging pass here. LinkPoseCache merges `pose/info` (everything, slow) with
   `dynamic_pose/info` (moving entities only, fast), so a moving jaw and a
   near-resting fruit carry poses from instants hundreds of milliseconds apart.
   MEASURED: a weld the plugin reported as `attached`, and which held 20 N at
   0.0 m displacement in an isolated probe, read as 83.7 mm of "drift" purely
   from mismatched sample times. Reject the skewed pairs or the number is
   fiction.

Run against a live bringup:
    ros2 launch ua_ibvs_sim bringup.launch.py arm:=potato_arm scene:=bio gui:=false
    python3 scripts/check_carry_weld.py
Exit 0 = the weld held and released on command.
"""
import math
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from ament_index_python.packages import get_package_prefix
from pathlib import Path
import yaml
from ua_ibvs_sim import gz_services
from ua_ibvs_sim.link_poses import LinkPoseCache

WORLD = "ibvs_bench"
PROBE = "weld_probe"
JAW = "jaw_center_link"
ARM = "robovam_sim"
MAX_SKEW_S = 0.030
TOL_M = 0.003
# Probe body. PARAMETERISED so the fixture can be re-run at a new cultivar's
# mass and radius instead of silently re-certifying the old one: the weld was
# first verified at cocktail scale (0.035 kg, 20 mm) and the benchmark moves to
# Bathiya (0.085 kg, 28.5 mm equatorial radius). Usage:
#     check_carry_weld.py [mass_kg] [radius_m]
MASS_KG = float(sys.argv[1]) if len(sys.argv) > 1 else 0.035
RADIUS_M = float(sys.argv[2]) if len(sys.argv) > 2 else 0.020
# Solid sphere I = 2/5 m r^2
INERTIA = 0.4 * MASS_KG * RADIUS_M ** 2

SDF = """<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{n}">
    <link name="fruit">
      <inertial><mass>{m}</mass>
        <inertia><ixx>{I}</ixx><ixy>0</ixy><ixz>0</ixz>
                 <iyy>{I}</iyy><iyz>0</iyz><izz>{I}</izz></inertia></inertial>
      <collision name="c"><geometry><sphere><radius>{r}</radius></sphere></geometry></collision>
      <visual name="v"><geometry><sphere><radius>{r}</radius></sphere></geometry>
        <material><ambient>0.3 0.05 0.04 1</ambient><diffuse>0.77 0.14 0.11 1</diffuse></material>
      </visual>
    </link>
    <plugin filename="{plugin}" name="harvest::GripperJoint">
      <parent_link>fruit</parent_link>
      <child_model>{arm}</child_model>
      <child_link>{jaw}</child_link>
      <attach_topic>/grip/{n}/attach</attach_topic>
      <detach_topic>/grip/{n}/detach</detach_topic>
      <output_topic>/grip/{n}/state</output_topic>
      <state_period_wall_s>{state_period}</state_period_wall_s>
    </plugin>
  </model>
</sdf>"""


class Fix(Node):
    def __init__(self):
        super().__init__("check_carry_weld")
        self.poses = LinkPoseCache(self)
        self.cmd = self.create_publisher(
            Float64MultiArray, "/arm_velocity_controller/commands", 1)

    def spin(self, s):
        end = time.time() + s
        while time.time() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)

    def rel(self):
        """Co-stamped jaw->probe offset EXPRESSED IN THE JAW FRAME, or None.

        THE WORLD-FRAME OFFSET IS NOT THE INVARIANT, and using it produced a
        false failure. A weld holds the offset fixed in the JAW's frame; in
        world coordinates that vector ROTATES with the wrist, so differencing
        it reports rotation as drift. MEASURED: with the probe at the jaw
        centre (zero lever) the world metric read 0.05 mm, but moved 79 mm
        below the jaw the SAME rigid weld read 15.7 mm of "drift" and a follow
        ratio of 1.149 -- a point on a lever moves further than the pivot,
        which is rigid-body motion, not slippage.

        Rotating into the jaw frame removes both artefacts. It is the third
        measurement-methodology bug found in this area, after pose-stream skew
        and the model-vs-link lookup; the pattern is assuming a simpler motion
        than the rig actually has.
        """
        a, b = self.poses.position(PROBE), self.poses.position(JAW)
        q = self.poses.orientation(JAW)
        if a is None or b is None or q is None:
            return None
        ta, tb = self.poses.stamp(PROBE), self.poses.stamp(JAW)
        if ta is None or tb is None or abs(ta - tb) > MAX_SKEW_S:
            return None
        d = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
        # rotate d by the conjugate of the jaw quaternion (x, y, z, w)
        x, y, z, w = q[0], q[1], q[2], q[3]
        # v' = q* . v . q  for unit q
        tx = 2.0 * (-y * d[2] + z * d[1])
        ty = 2.0 * (-z * d[0] + x * d[2])
        tz = 2.0 * (-x * d[1] + y * d[0])
        return (d[0] + w * tx + (-y * tz + z * ty),
                d[1] + w * ty + (-z * tx + x * tz),
                d[2] + w * tz + (-x * ty + y * tx))

    def sweep(self, seconds=2.5, cycles=6, speed=0.8):
        worst, n = 0.0, 0
        ref = None
        while ref is None and rclpy.ok():
            self.spin(0.2)
            ref = self.rel()
        f0, j0 = self.poses.position(PROBE), self.poses.position(JAW)
        for k in range(cycles):
            v = speed if k % 2 == 0 else -speed
            self.cmd.publish(Float64MultiArray(data=[0.0, v, v, -v, 0.0]))
            end = time.time() + seconds
            while time.time() < end and rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.05)
                cur = self.rel()
                if cur:
                    n += 1
                    worst = max(worst, math.dist(cur, ref))
        self.cmd.publish(Float64MultiArray(data=[0.0] * 5))
        self.spin(2.0)
        f1, j1 = self.poses.position(PROBE), self.poses.position(JAW)
        return worst, n, math.dist(f0, f1), math.dist(j0, j1)


def main():
    rclpy.init()
    n = Fix()
    print("probe: mass %.4f kg, radius %.4f m (I=%.3e)" % (MASS_KG, RADIUS_M, INERTIA))
    n.spin(6.0)
    jaw = n.poses.position(JAW)
    if jaw is None:
        print("SKIP: %s not on the pose stream - is the arm up?" % JAW)
        return 2

    gz_services.remove(WORLD, PROBE)
    time.sleep(1.0)
    # SPAWN CLEAR OF THE FINGERS, NOT AT THE JAW CENTRE.
    # A probe spawned at the jaw centre intersects the closed fingers, and at
    # cultivar radius (28.5 mm vs the fingers' 30 mm length) it is then held by
    # CONTACT. MEASURED: the release test read "fell 0.0000 m" and reported the
    # weld as still attached when the plugin had correctly detached -- a false
    # FAIL caused by the fixture, not the weld. Offsetting below the jaw keeps
    # the weld test valid (a weld forms at whatever relative pose exists) and
    # makes the release unambiguous, because an unsupported body can only fall.
    drop = RADIUS_M + 0.05
    from ament_index_python.packages import get_package_share_directory
    config_path = Path(get_package_share_directory("ua_ibvs_sim")) / "config/fruit_startup.yaml"
    cfg = yaml.safe_load(config_path.read_text())["/**"]["ros__parameters"]
    plugin = Path(get_package_prefix("harvest_gazebo_plugins")) / "lib/libharvest_gripper_joint.so"
    ok, detail = gz_services.spawn_sdf(
        WORLD, PROBE, SDF.format(n=PROBE, arm=ARM, jaw=JAW,
                                 m=MASS_KG, r=RADIUS_M, I=INERTIA, plugin=plugin,
                                 state_period=cfg["grip_state_period_wall_s"]),
        x=jaw[0], y=jaw[1], z=jaw[2] - drop)
    print("spawn %.3f m below the jaw, clear of the fingers (%.4f, %.4f, %.4f): ok=%s %s"
          % (drop, jaw[0], jaw[1], jaw[2] - drop, ok, detail))
    n.spin(4.0)
    if n.poses.position(PROBE) is None:
        print("FAIL: probe never appeared on the pose stream. the development notes: a "
              "`data: true` from /create is not evidence an entity exists.")
        return 1

    print("\n--- A. WELDED (the plugin loads attached) ---")
    wa, na, fa, ja = n.sweep()
    print("  co-stamped drift %.5f m over %d pairs (tol %.5f)" % (wa, na, TOL_M))
    print("  world: jaw moved %.4f m, probe moved %.4f m -> follow ratio %.3f"
          % (ja, fa, fa / ja if ja > 1e-6 else 0.0))

    print("\n--- B. RELEASED (explicit detach) ---")
    z_before = n.poses.position(PROBE)[2]
    ok, d = gz_services.sever_and_confirm("/grip/%s/detach" % PROBE,
                                          "/grip/%s/state" % PROBE)
    print("  sever: ok=%s %s" % (ok, d))
    n.spin(6.0)
    z_after = n.poses.position(PROBE)[2]
    fell = z_before - z_after
    # RELEASE IS TESTED BY FALLING, NOT BY A FOLLOW RATIO. After the sweep the
    # arm has usually run out of travel, so the jaw barely moves and a ratio
    # divides by ~0 -- MEASURED: jaw 0.0008 m gave a meaningless "ratio 3.457".
    # An unsupported body at jaw height has only one thing it can do.
    print("  probe z %.4f -> %.4f (fell %.4f m)" % (z_before, z_after, fell))

    gz_services.remove(WORLD, PROBE)
    ra = fa / ja if ja > 1e-6 else 0.0
    print("\n=== VERDICT ===")
    # A WELD PROVEN OVER A 6 mm EXCURSION PROVES ALMOST NOTHING. The claim is
    # that the fruit survives FAST joint motion, so the jaw has to have
    # actually moved; otherwise this reports a pass for an arm that stood still.
    MIN_EXCURSION_M = 0.05
    if ja < MIN_EXCURSION_M:
        print("  INCONCLUSIVE: the jaw moved only %.4f m < %.4f m required, so "
              "the weld was never loaded. Check the velocity controller is "
              "active and nothing else is commanding the arm." % (ja, MIN_EXCURSION_M))
        rclpy.shutdown()
        return 2
    held = na >= 20 and wa <= TOL_M and ra > 0.8
    freed = fell > 0.5
    print("  welded : drift %.5f m <= %.5f AND follow %.3f > 0.8 -> %s"
          % (wa, TOL_M, ra, "HELD" if held else "NOT HELD"))
    print("  released: fell %.4f m > 0.5 m -> %s"
          % (fell, "FREE" if freed else "STILL ATTACHED"))
    rclpy.shutdown()
    if held and freed:
        print("  PASS")
        return 0
    print("  FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
