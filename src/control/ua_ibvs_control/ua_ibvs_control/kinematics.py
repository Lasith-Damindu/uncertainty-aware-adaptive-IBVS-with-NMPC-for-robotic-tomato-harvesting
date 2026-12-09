"""Forward kinematics and the geometric Jacobian of a serial revolute chain.

Supplies the eJ_e(q) that MATH_SPEC Eq. (11) needs and the FK that test T2
finite-differences against. ROS-free and numpy-only, like geometry.py.

NO GEOMETRY IS DECLARED HERE. The chain is built from the URDF, which is the
one place this workspace keeps link lengths (potato_arm_description's header
insists it is kept in sync with arm_kin.py). A second copy of a link length in
a controller is how the model and the robot drift apart without anything
raising — the arm merely misses.

WHY NOT PyKDL. It is installed, but kdl_parser_py is not, so a URDF still has
to be walked by hand to build a KDL chain; and KDL orders twists
[angular; linear] while MATH_SPEC 0.3 and Eq. (6) order them [linear; angular].
Adopting KDL would mean a silent reordering at the boundary — the exact class
of bug T2 exists to catch — to save about forty lines. Written out instead.

DOF IS WHATEVER THE URDF SAYS. n = 6 for ua_ibvs_sim's generic6r stand-in and
n = 5 for the real potato_arm. Nothing in this file or in geometry.py assumes
6; see DESIGN_DECISIONS D-16.
"""

import numpy as np

__all__ = ["rpy_to_matrix", "transform", "Joint", "SerialChain"]


def rpy_to_matrix(rpy):
    """URDF fixed-axis roll-pitch-yaw -> rotation matrix: R = Rz(y)Ry(p)Rx(r).

    URDF's rpy is EXTRINSIC (fixed-axis) xyz, which composes in the order
    above. The intrinsic reading gives the transpose for non-commuting angles,
    is also orthonormal, and also does not raise.
    """
    r, p, y = (float(v) for v in rpy)
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    return Rz @ Ry @ Rx


def transform(R, t):
    """4x4 homogeneous transform from a 3x3 rotation and a 3-vector."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def _axis_angle_matrix(axis, theta):
    """Rodrigues' rotation about a unit axis."""
    a = np.asarray(axis, dtype=float).reshape(3)
    n = np.linalg.norm(a)
    if n < 1e-12:
        raise ValueError("joint axis has zero length")
    a = a / n
    K = np.array([[0.0, -a[2], a[1]],
                  [a[2], 0.0, -a[0]],
                  [-a[1], a[0], 0.0]], dtype=float)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


class Joint(object):
    """One URDF joint: a fixed origin, then a rotation about `axis` by q.

    `movable` False makes it a fixed joint — it contributes a transform and no
    Jacobian column.
    """

    def __init__(self, name, xyz, rpy, axis=None, movable=True,
                 lower=None, upper=None):
        self.name = name
        self.xyz = np.asarray(xyz, dtype=float).reshape(3)
        self.R0 = rpy_to_matrix(rpy)
        self.movable = bool(movable)
        self.axis = None if axis is None else \
            np.asarray(axis, dtype=float).reshape(3)
        self.lower = lower
        self.upper = upper

    def transform(self, q):
        R = self.R0
        if self.movable:
            R = R @ _axis_angle_matrix(self.axis, float(q))
        return transform(R, self.xyz)


class SerialChain(object):
    """A serial chain of joints, with FK and the base-frame geometric Jacobian.

    Only revolute joints contribute Jacobian columns. Prismatic joints are
    rejected rather than approximated: this rig has none in its servo chain
    (the gripper is prismatic but is not servoed), and a wrong column type is
    a plausible-looking wrong answer.
    """

    def __init__(self, joints):
        self.joints = list(joints)
        self.movable = [j for j in self.joints if j.movable]

    # ------------------------------------------------------------- building

    @classmethod
    def from_urdf(cls, urdf_xml, base_link, tip_link,
                  movable_types=("revolute", "continuous")):
        """Build the chain from base_link to tip_link out of a URDF string.

        Uses urdf_parser_py, which ships with ROS Noetic. Raises if the two
        links are not connected — an empty chain would otherwise present as a
        Jacobian of zeros, i.e. an arm that "cannot move the camera".
        """
        from urdf_parser_py.urdf import URDF        # ROS-only, import-local

        robot = URDF.from_xml_string(urdf_xml)
        parent_of = {}
        joint_to_child = {}
        for j in robot.joints:
            parent_of[j.child] = j.parent
            joint_to_child[j.child] = j

        # walk UP from the tip, which is unique; walking down from the base is
        # not, because the base may branch (camera mast, table, fingers).
        chain, link = [], tip_link
        seen = set()
        while link != base_link:
            if link in seen:
                raise ValueError("cycle in URDF above %s" % tip_link)
            seen.add(link)
            if link not in parent_of:
                raise ValueError(
                    "no path from %r to %r: reached %r, which has no parent "
                    "joint" % (base_link, tip_link, link))
            chain.append(joint_to_child[link])
            link = parent_of[link]
        chain.reverse()

        joints = []
        for j in chain:
            if j.type in ("prismatic",):
                raise ValueError(
                    "joint %r is prismatic; this chain builder handles "
                    "revolute joints only and will not approximate it"
                    % j.name)
            movable = j.type in movable_types
            org = j.origin
            xyz = org.xyz if (org is not None and org.xyz is not None) \
                else [0.0, 0.0, 0.0]
            rpy = org.rpy if (org is not None and org.rpy is not None) \
                else [0.0, 0.0, 0.0]
            lo = hi = None
            if j.limit is not None:
                lo, hi = j.limit.lower, j.limit.upper
            joints.append(Joint(j.name, xyz, rpy,
                                axis=(j.axis if movable else None),
                                movable=movable, lower=lo, upper=hi))
        return cls(joints)

    @classmethod
    def from_urdf_xml(cls, urdf_xml, base_link, tip_link,
                      movable_types=("revolute", "continuous")):
        """`from_urdf`, but with the standard library instead of ROS.

        WHY A SECOND BUILDER. `from_urdf` above needs `urdf_parser_py`, which
        ships with ROS Noetic and is NOT installed in this workspace's Humble
        container (verified 2026-08-23: `ModuleNotFoundError`). Installing it
        is not available here, so the chain is walked with
        `xml.etree.ElementTree`, which is stdlib and is already how
        `visual_servo_core.joint_spec` reads joint limits.

        Same contract as `from_urdf`: same walk (UP from the unique tip, since
        the base branches into the camera mast, the table and the fingers),
        same refusal on a prismatic joint, same refusal on a disconnected pair.
        NO GEOMETRY IS DECLARED -- every origin, axis and limit is read from
        the description (D-16, Option B, phase 3).
        """
        import xml.etree.ElementTree as ET

        root = ET.fromstring(urdf_xml)
        parent_of, joint_of = {}, {}
        for j in root.findall("joint"):
            child = j.find("child")
            parent = j.find("parent")
            if child is None or parent is None:
                continue
            c = child.get("link")
            parent_of[c] = parent.get("link")
            joint_of[c] = j

        chain, link, seen = [], tip_link, set()
        while link != base_link:
            if link in seen:
                raise ValueError("cycle in URDF above %s" % tip_link)
            seen.add(link)
            if link not in parent_of:
                raise ValueError(
                    "no path from %r to %r: reached %r, which has no parent "
                    "joint" % (base_link, tip_link, link))
            chain.append(joint_of[link])
            link = parent_of[link]
        chain.reverse()

        def _triple(node, attr, default):
            if node is None or node.get(attr) is None:
                return list(default)
            return [float(v) for v in node.get(attr).split()]

        joints = []
        for j in chain:
            jtype = j.get("type")
            name = j.get("name")
            if jtype == "prismatic":
                raise ValueError(
                    "joint %r is prismatic; this chain builder handles "
                    "revolute joints only and will not approximate it" % name)
            movable = jtype in movable_types
            org = j.find("origin")
            xyz = _triple(org, "xyz", (0.0, 0.0, 0.0))
            rpy = _triple(org, "rpy", (0.0, 0.0, 0.0))
            axis_el = j.find("axis")
            axis = _triple(axis_el, "xyz", (1.0, 0.0, 0.0)) if movable else None
            lo = hi = None
            lim = j.find("limit")
            if lim is not None:
                if lim.get("lower") is not None:
                    lo = float(lim.get("lower"))
                if lim.get("upper") is not None:
                    hi = float(lim.get("upper"))
            joints.append(Joint(name, xyz, rpy, axis=axis, movable=movable,
                                lower=lo, upper=hi))
        return cls(joints)

    # ------------------------------------------------------------------ dof

    @property
    def dof(self):
        return len(self.movable)

    @property
    def joint_names(self):
        return [j.name for j in self.movable]

    def _check_q(self, q):
        q = np.atleast_1d(np.asarray(q, dtype=float))
        if q.shape != (self.dof,):
            raise ValueError("chain has %d movable joints %s but q has shape "
                             "%s" % (self.dof, self.joint_names, q.shape))
        return q

    # ------------------------------------------------------------------- fk

    def fk(self, q, upto=None):
        """Homogeneous transform base -> tip (or -> the `upto`-th movable joint).

        `upto` counts MOVABLE joints and stops BEFORE applying that joint's own
        rotation, which is what the Jacobian needs: the axis and origin of
        joint i must be read in the frame that precedes it.
        """
        q = self._check_q(q)
        T = np.eye(4)
        k = 0
        for j in self.joints:
            if j.movable:
                if upto is not None and k == upto:
                    return T @ transform(j.R0, j.xyz)
                T = T @ j.transform(q[k])
                k += 1
            else:
                T = T @ j.transform(0.0)
        return T

    def joint_axes_and_origins(self, q):
        """Per-joint (unit axis, origin) in the BASE frame, for the Jacobian."""
        q = self._check_q(q)
        axes, origins = [], []
        T = np.eye(4)
        k = 0
        for j in self.joints:
            if j.movable:
                Tj = T @ transform(j.R0, j.xyz)
                a = Tj[:3, :3] @ (j.axis / np.linalg.norm(j.axis))
                axes.append(a)
                origins.append(Tj[:3, 3])
                T = T @ j.transform(q[k])
                k += 1
            else:
                T = T @ j.transform(0.0)
        return np.array(axes), np.array(origins)

    # ------------------------------------------------------------- jacobian

    def jacobian_base(self, q, point=None):
        """Geometric Jacobian bJ_e in the BASE frame, twists as [v; omega].

        For a revolute joint i with unit axis z_i and origin p_i, both in the
        base frame, and the reference point p:

            J_v,i = z_i x (p - p_i)        J_w,i = z_i

        Args:
            q: (n,) joint positions, radians.
            point: (3,) reference point in the BASE frame. Defaults to the tip
                origin. The linear half of a twist is the velocity OF A POINT,
                so this argument is not cosmetic: MATH_SPEC Eq. (11) wants the
                twist of F_e, and Eq. (13) the twist of the moving target.

        Returns:
            (6, n) Jacobian, ordered [linear; angular] to match Eq. (6).
        """
        q = self._check_q(q)
        p = np.asarray(self.fk(q)[:3, 3] if point is None else point,
                       dtype=float).reshape(3)
        axes, origins = self.joint_axes_and_origins(q)
        J = np.zeros((6, self.dof))
        for i in range(self.dof):
            J[:3, i] = np.cross(axes[i], p - origins[i])
            J[3:, i] = axes[i]
        return J

    def jacobian_ee(self, q):
        """eJ_e: Eq. (12) applied to jacobian_base, using this chain's own FK.

        Returns (6, n) in the END-EFFECTOR frame. Kept here rather than left to
        the caller so R_eb can only ever be the transpose of THIS chain's FK
        rotation — the one place the base/EE rotation could be inverted.
        """
        from .geometry import jacobian_base_to_ee
        R_be = self.fk(q)[:3, :3]
        return jacobian_base_to_ee(self.jacobian_base(q), R_be.T)
