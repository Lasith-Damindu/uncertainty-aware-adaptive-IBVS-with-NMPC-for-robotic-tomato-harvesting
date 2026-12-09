"""Find the base placement that maximises fruit BOTH jaw-reachable AND inside
the camera's home-pose field of view. D-54 -- see camera_fk's module header
for why this exists and what it measured that D-53's reach-only search
missed.
"""
import math

import numpy as np

from ua_ibvs_sim import camera_fk
from ua_ibvs_sim.anchor_attachment import anchor_world_positions

#: Same reach shell grasp_sequencer_node / fruit_field apply (D-53); MUST
#: stay numerically equal to their own declared defaults.
R_MIN, R_MAX, DZ_ABS = 0.24, 0.32, 0.06


def fov_half_angles(cam_width, cam_height, hfov):
    """(half-HFOV tan, half-VFOV tan). VFOV derived from HFOV and the pixel
    aspect ratio -- one declared FOV number, not two independently restated
    ones that could disagree (see pick_place.launch.py's own "ONE number"
    convention for camera_hfov)."""
    vfov = 2 * math.atan(math.tan(hfov / 2) * cam_height / cam_width)
    return math.tan(hfov / 2), math.tan(vfov / 2)


def best_reach_fov_base(sdf_path, anchors_path, sim_pkg,
                        cam_width=None, cam_height=None, cam_hfov=None,
                        cam_max_range_m=0.6, z_range=None,
                        xy_step=0.03, z_step=0.03, xy_margin=0.36,
                        refine_step=0.002):
    """(base_x, base_y, base_z, n_reachable, n_in_fov, n_both, n_total).

    Grid search, exhaustive over the declared steps -- same shape as
    `anchor_attachment.best_reach_base`, extended with the camera frustum
    test. `z_range` defaults to the crop's own (lowest, highest) world z
    with a 0.3 m margin either side; base_z is NOT pinned to the documented
    mounting height here, because a placement search that maximises VISIBLE
    reachable fruit is explicitly asking whether a different height helps --
    unlike D-53's default, which deliberately kept the documented height.

    cam_width / cam_height / cam_hfov default to the simulated Gemini 305's
    own (gemini305.yaml), the camera bringup.launch.py actually renders. They
    were literals of the camera D-55 replaced, which would have kept this
    search placing the base for a narrower frustum than the one flown.
    """
    if None in (cam_width, cam_height, cam_hfov):
        from ua_ibvs_sim import gemini305 as G305
        geo = G305.sim_geometry(G305.load())
        cam_width = geo["width"] if cam_width is None else cam_width
        cam_height = geo["height"] if cam_height is None else cam_height
        cam_hfov = geo["hfov_rad"] if cam_hfov is None else cam_hfov
    urdf = camera_fk.render_urdf(sim_pkg)
    home_q = camera_fk.default_home_q(sim_pkg)
    cam_pos_rel, _fwd, camR = camera_fk.fk(
        urdf, "camera_left_optical_frame", home_q)

    half_tan_h, half_tan_v = fov_half_angles(cam_width, cam_height, cam_hfov)

    pos = anchor_world_positions(sdf_path, anchors_path)
    pts = np.array([p for _fid, (p, _a) in pos.items()])
    if len(pts) == 0:
        raise RuntimeError("best_reach_fov_base: no anchors in %s" % anchors_path)

    if z_range is None:
        z_range = (float(pts[:, 2].min()) - 0.3, float(pts[:, 2].max()) + 0.3)

    def counts(bx, by, bz):
        base = np.array([bx, by, bz])
        cam_pos = base + cam_pos_rel
        local = (pts - cam_pos) @ camR
        z, x, y = local[:, 2], local[:, 0], local[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            in_h = np.abs(x / np.where(z == 0, np.nan, z)) < half_tan_h
            in_v = np.abs(y / np.where(z == 0, np.nan, z)) < half_tan_v
        in_fov = (z > 0.02) & (z < cam_max_range_m) & in_h & in_v

        p = pts - base
        r_xy = np.hypot(p[:, 0], p[:, 1])
        reachable = ((r_xy >= R_MIN) & (r_xy <= R_MAX)
                    & (np.abs(p[:, 2]) <= DZ_ABS))
        both = reachable & in_fov
        return int(reachable.sum()), int(in_fov.sum()), int(both.sum())

    xs, ys = pts[:, 0], pts[:, 1]
    best = (-1, None)
    bz = z_range[0]
    while bz <= z_range[1]:
        bx = xs.min() - xy_margin
        while bx <= xs.max() + xy_margin:
            by = ys.min() - xy_margin
            while by <= ys.max() + xy_margin:
                r, f, b = counts(bx, by, bz)
                if b > best[0]:
                    best = (b, (bx, by, bz, r, f))
                by += xy_step
            bx += xy_step
        bz += z_step
    n0, (bx0, by0, bz0, r0, f0) = best

    best2 = (-1, None)
    for dz in np.arange(-z_step, z_step + 1e-9, refine_step):
        for dx in np.arange(-xy_step, xy_step + 1e-9, refine_step):
            for dy in np.arange(-xy_step, xy_step + 1e-9, refine_step):
                r, f, b = counts(bx0 + dx, by0 + dy, bz0 + dz)
                if b > best2[0]:
                    best2 = (b, (bx0 + dx, by0 + dy, bz0 + dz, r, f))
    n, (bx, by, bz, r, f) = best2
    # PLAIN PYTHON floats, not numpy.float64: xs.min()/pts arithmetic above
    # returns numpy scalars, and a ROS 2 launch params YAML file written
    # with one embedded (via yaml.dump's default numpy tag) fails to parse
    # at node startup with a cryptic "Sequence should be of same type ...
    # 'bool'" from rcl's C parser -- MEASURED, D-54's own live verification
    # run hit this the first time base_xyz_world's result was piped straight
    # into a Node's `parameters=[...]` dict.
    return float(bx), float(by), float(bz), r, f, n, len(pts)
