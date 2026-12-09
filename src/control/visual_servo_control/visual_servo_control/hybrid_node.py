#!/usr/bin/env python3
"""HYBRID (2.5D) visual servoing to a tomato, eye-in-hand.

WHY A HYBRID AT ALL. This is not a third method for its own sake -- it is the
method the measurements on this rig ask for. Each pure law fails in a way the
other does not:

  PBVS  reconstructs the fruit in 3D from stereo and servos a metric error.
        Accurate while it has depth -- measured 7.9 mm position error -- but a
        stereo camera returns nothing inside its depth floor or where matching
        fails. On the camera D-55 replaced, the floor was 0.20 m and the
        pre-grasp standoff put the fruit SURFACE at almost exactly that, so
        PBVS lost the measurement at the moment it converged and failed every
        trial of the sweep. The Gemini 305's floor is 0.04 m (gemini305.yaml),
        below the standoff, so on this camera the dropouts left are matching
        GAPS, which ua_ibvs_sim's stereo_depth_audit measures. Those numbers
        predate D-55; re-measure before quoting them for the 305.

  IBVS  needs no depth sensor: it recovers range from the apparent radius of a
        fruit of assumed size, so it keeps working to the RGB near plane. It
        completes grasps. But the radius is a poor ranger -- the detector's
        blob is measurably smaller than the true disc (28.8 px against a
        predicted 30.7 px at the home pose, ~6% low, which biases range LONG by
        ~6%) -- and it is noisy, which is what leaves a few px of limit cycle.

The split this file makes:

  LATERAL  (u, v) from the image, always. Centring needs no depth at all, and
           the image keeps working closer than any stereo sensor.
  RANGE    metric Z from the stereo detection WHILE IT IS VALID; the moment it
           drops out -- inside the depth floor or in a matching gap, exactly
           where PBVS dies -- fall back to the radius estimate and carry on.
           With stereo:=true that Z is GENUINE stereo (SGBM on the 305's two
           rendered imagers); without it, the render's depth through
           depth_perturb. The periodic summary reports which carried range.

So the hybrid is metric where metric is available and image-only where it is
not, and it never has to stop. Both range features are expressed against the
SAME goal, so the switch does not move the target: it only changes which sensor
measures the distance to it.

============================================================================
IT IS A SUBCLASS OF IBVS, AND THAT IS THE POINT (DESIGN_DECISIONS D-25)
============================================================================
Under ROS 1 this was a 325-line file that reimplemented the entire control
loop: its own frame gate, its own adaptive gain, its own occlusion latch, its
own null-space roll, its own safety clamps. Every one of those was a COPY of
ibvs_node's, and the two had already drifted -- the ROS 1 hybrid never grew the
occlusion latch that the measured "range reads FURTHER AWAY exactly when the
arm should be stopping" failure forced into ibvs_node.

That is precisely the failure mode potato_arm_vel.xacro's header describes for
a forked Gazebo layer: "the two would agree on the day they were written and
disagree forever after, with nothing to detect it." So the port does not carry
the fork across. IBVS gained ONE narrow hook, `_range_feature`, whose default
implementation is the arithmetic that was already inline there; this file
overrides that hook and nothing else. The lateral task, the gains, the latch
and every guard are shared by construction rather than by discipline.

WHAT THIS MEANS FOR RESULTS. The hybrid is now IBVS-with-a-different-ranger,
exactly as its own header always claimed it was. Any ROS 1 hybrid number
predates the shared latch and is not comparable; re-measure. See ROS2_PORT.md
M-34.
"""
import numpy as np
import rclpy
from visual_servo_core import node_runtime as RT

from visual_servo_core import vs_common as V

from visual_servo_control import radius_hold as RH
from visual_servo_control.ibvs_node import IBVS


def interaction_matrix_depth(u, v, Z, K_mat):
    """1x6 row for the DEPTH of a point, in the camera optical frame.

    Same convention as vs_common.interaction_matrix_point, i.e. the point moves
    as P_dot = -v - omega x P for a camera moving with (v, omega):

        Z_dot = -v_z - omega_x*y*Z + omega_y*x*Z

    so the row is [0, 0, -1, -y*Z, +x*Z, 0]. Note this is the exact metric
    counterpart of the radius row: r = fx*R/Z gives r_dot = -(r/Z)*Z_dot, which
    is why the two range features can be swapped in and out mid-approach
    without changing the task -- only the sensor measuring it changes.
    """
    fx, fy = K_mat[0, 0], K_mat[1, 1]
    cx, cy = K_mat[0, 2], K_mat[1, 2]
    x = (u - cx) / fx
    y = (v - cy) / fy
    return np.array([[0.0, 0.0, -1.0, -y * Z, x * Z, 0.0]])


class Hybrid(IBVS):

    def __init__(self):
        # IBVS supplies the shared control loop, but its default node name is
        # ibvs_node. Keep the direct hybrid executable's private topics under
        # hybrid_node as the launch file and sequencer expect.
        super().__init__(node_name="hybrid_node")
        # Declared here rather than in params.PARAMS because they exist only
        # for this law; a parameter on the pure IBVS node that silently did
        # nothing would be worse than no parameter.
        self.declare_parameter("use_stereo", True)
        self.use_stereo = bool(self.get_parameter("use_stereo").value)
        # D-86: switch = stereo while valid, else radius (as before); fused =
        # while BOTH are valid and the radius is the held per-fruit one, the
        # inverse-variance mean of the two ranges.
        self.declare_parameter("range_fusion", "switch")
        self.range_fusion = str(self.get_parameter("range_fusion").value)
        if self.range_fusion not in ("switch", "fused"):
            raise ValueError("range_fusion must be switch or fused, got %r" % self.range_fusion)
        # 1-sigma of the two rangers, for the fused weights: stereo disparity
        # (px, at the camera's baseline) and the blob radius (px).
        self.declare_parameter("fusion_disparity_sigma_px", 0.25)
        self.declare_parameter("fusion_radius_sigma_px", 0.5)
        self.fusion_sd = float(self.get_parameter("fusion_disparity_sigma_px").value)
        self.fusion_sr = float(self.get_parameter("fusion_radius_sigma_px").value)
        self.stereo_ticks = 0
        self.radius_ticks = 0
        self.fused_ticks = 0
        self._z_used = None
        self._last_mode = None
        self.get_logger().info(
            "hybrid: lateral from the image, range from stereo while valid "
            "and from the apparent radius below the depth floor "
            "(use_stereo=%s)" % self.use_stereo)

    def _range_feature(self, d, r_px, r_star, Z_radius):
        """Metric range while stereo holds; the IBVS radius task once it does not.

        RETURNS THE TASK IN PIXELS IN BOTH MODES, and that conversion is the
        one non-obvious thing here.

        UNITS. interaction_matrix_point is scaled by (fx, fy), so its two rows
        are in PIXELS. interaction_matrix_depth is metric, so stacking it raw
        mixes pixels with metres: MEASURED, its row peaks at ~1.0 against ~1624
        for the pixel rows -- a factor of 1600 -- and the stacked condition
        number went from 88..98 in radius mode to 12463..19651 in stereo mode.
        The damped pseudo-inverse then effectively ignored the range task and
        e_v oscillated +/-13 px instead of decaying: the servo never converged.

        So the metric range task is converted into the pixel-radius task it is
        equivalent to. r = fx*R/Z gives dr = -(r/Z) dZ, so scaling the depth row
        AND its error by -(r/Z) yields EXACTLY interaction_matrix_area
        (verified to 2e-16). That is what this module's header claims -- the two
        range features are the same task and only the sensor changes -- and
        with this scaling they really are, so the switch no longer disturbs the
        conditioning.
        """
        Z_stereo = self._stereo_range(d)
        if Z_stereo is None:
            self.radius_ticks += 1
            self._note_mode("radius")
            self._z_used = Z_radius
            # EXACTLY the pure-IBVS task. Not a reimplementation of it: the
            # base class's own method, so a change there reaches both laws.
            return super()._range_feature(d, r_px, r_star, Z_radius)

        Z_fused = self._fused_range(Z_stereo, Z_radius, r_px)
        if Z_fused is not None:
            Z_stereo = Z_fused
            self.fused_ticks += 1
            self._note_mode("fused")
        else:
            self.stereo_ticks += 1
            self._note_mode("stereo")
        self._z_used = Z_stereo
        # The goal range, expressed metrically. r_star is the radius the fruit
        # subtends at the pre-grasp standoff, so inverting Z = fx*R/r on it
        # recovers that standoff without needing a second parameter that could
        # disagree with the one the goal pixel was built from.
        # R is the one r_star was built from: the prior, or the held per-fruit
        # radius under radius_hold (T3.1).
        fx = self.K[0, 0]
        R = self.range_radius_m or self.fruit_r
        Z_star = fx * R / max(r_star, 1e-6)
        s = -(r_px / Z_stereo)
        return s * (Z_stereo - Z_star), s * interaction_matrix_depth(
            d.u_center, d.v_center, Z_stereo, self.K)

    def _fused_range(self, Z_stereo, Z_radius, r_px):
        """D-86: inverse-variance mean of the stereo and the radius range, or
        None when the law should use stereo alone.

        Only with range_fusion:=fused, a valid radius range, and the radius
        HELD for this fruit (radius_hold): with the cultivar prior the radius
        range is biased by R_prior / R_true (up to 13 %), and a mean with a
        biased term is worse than stereo alone. Variances, first order:

            stereo  Z = fx b / disp  ->  sigma_Z = Z^2 sigma_d / (fx b)
            radius  Z = fx R / r     ->  sigma_Z = Z sigma_r / r

        so stereo dominates close in (its error falls with Z^2) and the two
        are comparable at the standoff; the mean follows whichever is tighter.
        """
        if self.range_fusion != "fused" or Z_radius is None:
            return None
        if self.rhold is None or self.rhold.estimate() is None:
            return None
        z, _ = RH.fused_range(Z_stereo, Z_radius, r_px, self.K[0, 0], 2.0 * V.CAM_EYE_Y,
                              self.fusion_sd, self.fusion_sr)
        return z

    def _range_used(self, z_depth, Z_radius):
        return None if self._z_used is None else float(self._z_used)

    def _stereo_range(self, d):
        """Camera-frame Z of the detection from stereo, or None.

        None means "stereo has nothing usable here" -- inside the camera's
        depth floor or in a matching gap -- and is not an error. It is counted,
        not warned about: the design premise is that it can happen during any
        approach.
        """
        if not self.use_stereo or not d.table_frame_valid:
            return None
        R_opt, p_cam = V.camera_pose(self.q)
        p_fruit = np.array([d.table_x_m, d.table_y_m, d.table_z_m])
        z = float((R_opt.T @ (p_fruit - p_cam))[2])
        return z if z > 1e-3 else None

    def _note_mode(self, mode):
        """Log the sensor handover once, when it happens.

        WHICH SENSOR IS CARRYING THE RANGE IS THE RESULT THIS LAW EXISTS TO
        PRODUCE, so the moment it changes is recorded with the tick counts on
        both sides. Logging it every frame would bury it; logging it never
        would leave "the hybrid converged" with no evidence that the handover
        the method is named for ever occurred.
        """
        self.range_source = mode
        if mode == self._last_mode:
            return
        self._last_mode = mode
        self.get_logger().info(
            "hybrid: range handover -> %s (stereo %d ticks, radius %d ticks, fused %d ticks "
            "so far)" % (mode, self.stereo_ticks, self.radius_ticks, self.fused_ticks))

    def _summary(self):
        """IBVS's periodic summary, plus WHICH SENSOR carried the range.

        The base method logs and returns nothing, so this adds a second line
        rather than decorating a string. The split matters more than the rest
        of the summary for this law: "converged in 2.1 s" says nothing about
        whether the hybrid did anything a pure IBVS would not have done, and
        stereo/radius tick counts are the evidence that it did.
        """
        super()._summary()
        total = self.stereo_ticks + self.radius_ticks + self.fused_ticks
        if total:
            self.get_logger().info(
                "hybrid range source: stereo %d frames (%.0f%%), radius %d "
                "frames (%.0f%%), fused %d frames (%.0f%%), currently %s"
                % (self.stereo_ticks, 100.0 * self.stereo_ticks / total,
                   self.radius_ticks, 100.0 * self.radius_ticks / total,
                   self.fused_ticks, 100.0 * self.fused_ticks / total,
                   self._last_mode or "-"))


def main(args=None):
    RT.init(args)
    node = Hybrid()
    try:
        RT.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
