#!/usr/bin/env python3
"""Exercise the tactile chain under a KNOWN load and report what it measures.

    ros2 run ua_ibvs_sim verify_tactile          (or: python3 verify_tactile.py)

WHY THIS EXISTS. `tactile_node` implements MATH_SPEC Part 13 and is wired
correctly -- the `<sensor type="contact">` pads are declared in
potato_arm_gazebo.xacro, they publish on gz-transport under
`.../sensor/dmtac_*_pad/contact` (VERIFIED live), config/gz_bridge.yaml carries
them to /gripper/{left,right}/contacts, and tactile_node subscribes to exactly
those names with the right type.

AND IT HAS NEVER READ ANYTHING BUT ZERO. MEASURED 2026-09-04 across all 24
stored `grasp_contact.csv` files: `wrist_fx_N` / `wrist_fz_N` are nonzero in
every one (-0.09 .. -0.44 N), while peak_left_N, peak_right_N, mean_left_N,
mean_right_N, slip_left_m and slip_right_m are zero in ALL of them. The load
cell works; the pads have never been touched.

That is not a sensor fault. It is the honest consequence of the grasps never
having succeeded: every "grasp" in this workspace's history was a knock-off,
which is why the corrected success criterion in grasp_sequencer now returns
"0 picked, 1 failed". A pad that reports 0.0 N when nothing touches it is
CORRECT.

But it leaves Part 13 unvalidated: no F_p from (53), no slip from (56), has
ever been produced under load, so no grasp-force result from this workspace has
ever been checked against anything. This script closes that gap WITHOUT waiting
for a successful grasp. It places a fruit between the fingers, closes the
gripper, and reports what the pads and the load cell say.

WHAT IT DOES NOT DO. It does not prove the grasp pipeline works -- it proves
the INSTRUMENT works. Those are different claims and conflating them is exactly
what the displacement metric did. It also cannot validate a tactile IMAGE:
(53) is a scalar per pad, a real DM-Tac returns a spatial array, and
potato_arm_gazebo.xacro's correspondence note says so.
"""
import math
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import WrenchStamped
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState

from ua_ibvs_sim import gz_services as GZ

SENSOR_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)


class Verify(Node):
    def __init__(self):
        super().__init__("verify_tactile")
        self.declare_parameter("settle_s", 6.0)
        self.declare_parameter("close_width_m", 0.004)
        self.declare_parameter("world", "ibvs_bench")
        self.declare_parameter("fruit", "fruit_00")
        self.declare_parameter("jaw_link", "jaw_center_link")
        # Place the fruit at the jaw before closing, so the test does not
        # depend on a grasp succeeding. Set false to measure whatever the
        # pipeline itself has left between the fingers.
        self.declare_parameter("place_fruit", True)
        # Slightly under the 0.030 m the jaws open to, so the fingers must
        # actually close onto it rather than passing either side.
        self.declare_parameter("target_size_m", 0.020)
        self.pad_force = None
        self.slip = None
        self.wrench = None
        self.jaw_open = None
        self.jaw_effort = None
        self.jaw_vel = None
        self.samples = []
        self.effort_samples = []

        self.create_subscription(Float64MultiArray, "/tactile_node/pad_force",
                                 self._on_force, SENSOR_QOS)
        self.create_subscription(Float64MultiArray, "/tactile_node/slip",
                                 self._on_slip, SENSOR_QOS)
        self.create_subscription(WrenchStamped, "/tactile_node/wrist_wrench",
                                 self._on_wrench, SENSOR_QOS)
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self.pub_grip = self.create_publisher(
            Float64MultiArray, "/gripper_controller/commands", 10)

    def _on_force(self, m):
        self.pad_force = list(m.data)
        if self.pad_force:
            self.samples.append(tuple(self.pad_force))

    def _on_slip(self, m):
        self.slip = list(m.data)

    def _on_wrench(self, m):
        f = m.wrench.force
        self.wrench = (f.x, f.y, f.z)

    def _on_js(self, m):
        """Also capture the joint's OWN reported effort.

        This is the measurement that tells a weak controller apart from an
        under-reading sensor: if the joint reports effort at its 5.0 N limit
        while the finger load cell reads 0.046 N, the sensor is wrong; if both
        agree at 0.046 N, the gripper genuinely is not squeezing.
        """
        for i, n in enumerate(m.name):
            if "gripper" in n and "mimic" not in n:
                self.jaw_open = m.position[i] if i < len(m.position) else None
                self.jaw_vel = m.velocity[i] if i < len(m.velocity) else None
                if i < len(m.effort):
                    self.jaw_effort = m.effort[i]
                    self.effort_samples.append(abs(float(m.effort[i])))
                return

    def close(self, width):
        msg = Float64MultiArray()
        msg.data = [float(width), float(width)]
        self.pub_grip.publish(msg)


def main():
    rclpy.init()
    n = Verify()
    settle = float(n.get_parameter("settle_s").value)
    width = float(n.get_parameter("close_width_m").value)

    t0 = time.time()
    while time.time() - t0 < 8.0 and n.pad_force is None:
        rclpy.spin_once(n, timeout_sec=0.1)

    print("=== TACTILE CHAIN VERIFICATION (MATH_SPEC Part 13) ===")

    # PUT SOMETHING BETWEEN THE FINGERS THAT CANNOT LEAVE.
    #
    # The first version of this test moved a FRUIT to the jaw with set_pose and
    # read zero. MEASURED why: the fruit is still hanging on the plant, so
    # abscission_node's pedicel spring pulled it straight back -- it ended
    # 0.033 m from the jaw centre, outside the 0.030 m the jaws even open to.
    # A fruit cannot be parked at the jaw while it is attached, and detaching
    # one to test the sensor would make the test depend on the very mechanism
    # it is supposed to instrument.
    #
    # So the target is a STATIC box spawned at the jaw: it has no pedicel, no
    # mass to fall with, and nothing pulls it away. If the pads cannot read a
    # rigid static body clamped between them, they cannot read a fruit either,
    # and the result is unambiguous.
    world = n.get_parameter("world").value
    target = "tactile_test_target"
    if bool(n.get_parameter("place_fruit").value):
        jaw = GZ.link_pose(world, n.get_parameter("jaw_link").value)
        if jaw is None:
            print("  SKIP placement: no pose for the jaw link on %s." % world)
        else:
            jx, jy, jz = jaw[0], jaw[1], jaw[2]
            side = float(n.get_parameter("target_size_m").value)
            sdf = (
                '<?xml version="1.0"?><sdf version="1.7">'
                '<model name="%s"><static>true</static><link name="link">'
                '<collision name="c"><geometry><box><size>%g %g %g</size>'
                '</box></geometry></collision>'
                '<visual name="v"><geometry><box><size>%g %g %g</size>'
                '</box></geometry><material>'
                '<ambient>0.1 0.1 0.9 1</ambient><diffuse>0.2 0.2 1 1</diffuse>'
                '</material></visual>'
                '</link></model></sdf>' % (target, side, side, side, side, side, side))
            GZ.remove(world, target)
            ok = GZ.spawn_sdf(world, target, sdf, x=jx, y=jy, z=jz)
            print("  spawned STATIC %.3f m target at the jaw (%.4f, %.4f, %.4f): %s"
                  % (side, jx, jy, jz, "OK" if ok else "SPAWN FAILED"))
            # the development notes: a `data: true` reply is NOT evidence the entity exists.
            got = GZ.link_pose(world, target)
            print("  target confirmed in pose/info: %s"
                  % ("yes at %s" % (tuple(round(v, 4) for v in got),)
                     if got else "*** NOT PRESENT - the reading below proves nothing ***"))
            for _ in range(30):
                rclpy.spin_once(n, timeout_sec=0.05)

    print("  baseline, gripper as found:")
    print("    pad_force F_p (53) : %s N" % n.pad_force)
    print("    slip      s   (56) : %s m" % n.slip)
    print("    wrist     W   (54) : %s N" % (n.wrench,))
    print("    jaw opening        : %s m" % n.jaw_open)

    print("  commanding jaws to %.4f m and holding %.1f s ..." % (width, settle))
    t0 = time.time()
    while time.time() - t0 < settle:
        n.close(width)
        rclpy.spin_once(n, timeout_sec=0.05)

    peak = [0.0, 0.0]
    for s in n.samples:
        for i in range(min(2, len(s))):
            peak[i] = max(peak[i], abs(s[i]))
    print("  after closing:")
    print("    pad_force F_p (53) : %s N" % n.pad_force)
    print("    PEAK over the hold : %s N" % peak)
    print("    slip      s   (56) : %s m" % n.slip)
    print("    wrist     W   (54) : %s N" % (n.wrench,))
    print("    jaw opening        : %s m" % n.jaw_open)
    print("    joint effort       : %s N" % n.jaw_effort)
    if n.effort_samples:
        print("    PEAK joint effort  : %.5f N   (GRIP_FORCE_MAX_N = 6.0 N,"
              " = contact.safe_grip_force_N)" % max(n.effort_samples))
        print("    -> load cell %.5f N vs joint effort %.5f N: %s"
              % (max(peak), max(n.effort_samples),
                 "AGREE - F_p is reading the real actuator force"
                 if abs(max(peak) - max(n.effort_samples)) < 0.5 * max(1e-9, max(n.effort_samples))
                 else "DISAGREE - F_p is not measuring the grip force"))
    print()
    live = max(peak) > 0.0
    print("  VERDICT: pads %s under load."
          % ("REGISTERED FORCE" if live else "read ZERO"))
    if not live:
        print("    A zero here means nothing was between the fingers, OR the")
        print("    chain is broken. Distinguish by checking that")
        print("    `ign topic -l | grep dmtac` lists both contact topics and")
        print("    that a fruit is actually inside the jaw gap. Do NOT report")
        print("    a grasp-force result until this prints a nonzero peak.")
    try:
        GZ.remove(n.get_parameter("world").value, "tactile_test_target")
    except Exception:
        pass
    n.destroy_node()
    try:
        rclpy.shutdown()
    except Exception:
        pass
    return 0 if live else 2


if __name__ == "__main__":
    sys.exit(main())
