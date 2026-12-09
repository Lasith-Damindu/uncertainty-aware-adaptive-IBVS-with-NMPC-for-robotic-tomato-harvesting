"""Opt-in Plan B diagnostic crop: sampled FK witnesses, not a reach shell.

Export the offline map with ``python3 -m ua_ibvs_sim.near_arm_layout --output DIR``.
The AABB is a bounding region only; membership is witnessed by each stored q.
"""
import argparse
import json
import os

import numpy as np

from potato_arm_kinematics import arm_kin as K
from potato_arm_kinematics.arm_ticks import check_ticks, joint_ticks
from visual_servo_core import vs_common as V
from ua_ibvs_sim import approach_pose, camera_fk, canopy_visibility, gemini305


def sample_volume(samples=100000, seed=42):
    """Planner-bounded, servo-tick-feasible jaw centres in base_link."""
    if samples <= 0:
        raise ValueError("layout_samples must be positive")
    rng = np.random.default_rng(seed)
    q = rng.uniform(K.JOINT_BOUNDS[:, 0], K.JOINT_BOUNDS[:, 1], (samples, 4))
    q = np.asarray([v for v in q if check_ticks(joint_ticks(v))[0]])
    if not len(q):
        raise ValueError("no tick-feasible reachability samples")
    xyz = np.asarray([K.jaw_position(v) for v in q])
    return xyz, q


def export_volume(directory, xyz, q, samples, seed):
    os.makedirs(directory, exist_ok=True)
    np.savez_compressed(os.path.join(directory, "reachable_base_link.npz"),
                        xyz_base_m=xyz, q_rad=q)
    metadata = dict(frame_id="base_link", samples_requested=samples,
                    samples_retained=len(xyz), seed=seed,
                    joint_order=K.JOINT_NAMES, joint_bounds_rad=K.JOINT_BOUNDS.tolist(),
                    gripper_len_m=K.GRIPPER_LEN_DEFAULT,
                    bounding_region=dict(kind="AABB_not_membership_test",
                                         min_m=xyz.min(axis=0).tolist(),
                                         max_m=xyz.max(axis=0).tolist()))
    with open(os.path.join(directory, "reachable_bounds.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def surface_distance(point, occ, tri_index):
    """Sphere-centre distance to canopy triangles, cylinders and spheres."""
    distance = approach_pose._min_triangle_distance(point, occ["tri"], tri_index)
    if len(occ["cyl"]):
        c = occ["cyl"]
        ab = c[:, 3:6] - c[:, :3]
        t = np.clip(np.einsum("ij,ij->i", point - c[:, :3], ab)
                    / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
        distance = min(distance, float(np.min(
            np.linalg.norm(c[:, :3] + t[:, None] * ab - point, axis=1) - c[:, 6])))
    if len(occ["sph"]):
        s = occ["sph"]
        distance = min(distance, float(np.min(
            np.linalg.norm(s[:, :3] - point, axis=1) - s[:, 3])))
    return distance


def standoff_witness(p, standoff_m, joint_margin_rad, elbow_min=None, base_z_range=None,
                     camera_z_min=None):
    """D-70: the shared test in vs_common (the sequencer's standoff transit
    uses the same one, D-71). MEASURED 2026-11-02: with only the grasp pose
    checked, a fruit at r_xy 0.256 m needed shoulder_y and base_y at their
    limits at a 0.14 m standoff and the servo could not converge."""
    return V.standoff_witness(p, standoff_m, joint_margin_rad,
                              elbow_min=elbow_min, base_z_range=base_z_range,
                              camera_z_min=camera_z_min)


def choose_layout(sim_pkg, sdf_path, base_xyz, home_q, radii, samples=100000,
                  seed=42, separation_m=0.08, clearance_m=0.01, output="",
                  standoff_m=0.0, joint_margin_rad=0.0, reach_shell=None,
                  standoff_elbow_min=None, standoff_base_z_range=None,
                  standoff_camera_z_min=None):
    """Return exactly len(radii) visible, clear, IK-feasible FK samples or fail.

    Separation is centre-to-centre. Clearance is additional to the largest
    fruit radius, so the entire fruit sphere clears the stem/canopy geometry.
    Existing plant anchor links remain the detachable supports; FruitField
    derives new link-local offsets from their LIVE poses, not from guessed TF.
    """
    home_q = np.asarray(home_q, float)
    if (home_q.shape != (5,) or not np.all(np.isfinite(home_q))
            or np.any(home_q < V.LIMITS[:, 0]) or np.any(home_q > V.LIMITS[:, 1])):
        raise ValueError("near_arm home_q outside controller/planner limits: %s" % home_q)
    if not radii or min(radii) <= 0 or separation_m < 0.08 or clearance_m < 0:
        raise ValueError("near_arm requires fruit, separation >= 0.08 m and clearance >= 0")
    xyz, q = sample_volume(samples, seed)
    if output:
        export_volume(output, xyz, q, samples, seed)
    urdf = camera_fk.render_urdf(sim_pkg)
    cam, _, rotation = camera_fk.fk(urdf, "camera_left_optical_frame",
                                   dict(zip(V.JOINT_ORDER, home_q)))
    geo = gemini305.sim_geometry(gemini305.load())
    local = (xyz - cam) @ rotation
    radius = max(radii)
    half_h = np.tan(geo["hfov_rad"] / 2)
    half_v = half_h * geo["height"] / geo["width"]
    # Full fruit silhouette, not just its centre, must fit inside the image.
    in_fov = ((local[:, 2] > max(0.12, geo["min_range_m"] + radius))
              & (local[:, 2] < geo["max_range_m"] - radius)
              & (np.abs(local[:, 0]) + radius < (local[:, 2] - radius) * half_h)
              & (np.abs(local[:, 1]) + radius < (local[:, 2] - radius) * half_v))
    within_limits = np.all((q >= V.LIMITS[:4, 0]) & (q <= V.LIMITS[:4, 1]), axis=1)
    keep = in_fov & within_limits
    if reach_shell is not None:
        # The sequencer's own reach test (grasp_sequencer._reachable_fruit):
        # rmin <= r_xy <= rmax and |z| <= z_abs, base frame. Same numbers,
        # passed in by fruit_field, so the two cannot disagree (D-70).
        rmin, rmax, zabs = reach_shell
        r_xy = np.hypot(xyz[:, 0], xyz[:, 1])
        keep &= (r_xy >= rmin) & (r_xy <= rmax) & (np.abs(xyz[:, 2]) <= zabs)
    indices = np.flatnonzero(keep)
    occ = canopy_visibility.load_occluders(sdf_path)
    tri_index = approach_pose.triangle_index(occ["tri"])
    base = np.asarray(base_xyz, float)
    cam_world = cam + base
    chosen, records = [], []
    rejected = dict(ik=0, standoff=0, clearance=0, occluded=0, separation=0)
    # Start near the current jaw. Subsequent points maximise separation.
    scores = -np.linalg.norm(xyz[indices] - K.jaw_position(home_q[:4]), axis=1)
    while len(indices) and len(chosen) < len(radii):
        if chosen:
            scores = np.min(np.linalg.norm(
                xyz[indices, None, :] - np.asarray(chosen)[None, :, :], axis=2), axis=1)
        order = np.argsort(-scores, kind="stable")
        accepted = None
        for offset in order:
            i = indices[offset]
            p = xyz[i]
            if chosen and scores[offset] < separation_m:
                rejected["separation"] += 1
                continue
            solved, info = K.ik_best_pitch(p)
            if (solved is None or np.any(solved < V.LIMITS[:4, 0])
                    or np.any(solved > V.LIMITS[:4, 1])):
                rejected["ik"] += 1
                continue
            witness = None
            if standoff_m > 0.0:
                witness = standoff_witness(p, standoff_m, joint_margin_rad,
                                           standoff_elbow_min, standoff_base_z_range,
                                           standoff_camera_z_min)
                if witness is None:
                    rejected["standoff"] += 1
                    continue
            world = p + base
            distance = surface_distance(world, occ, tri_index)
            if distance < radius + clearance_m:
                rejected["clearance"] += 1
                continue
            crop_spheres = np.asarray([list(v + base) + [radius] for v in chosen] +
                                      [list(world) + [radius]])
            combined = dict(occ, sph=np.vstack([occ["sph"], crop_spheres])
                            if len(occ["sph"]) else crop_spheres)
            if not all(canopy_visibility.line_of_sight(cam_world, v + base,
                                                       combined, radius, skip_m=0.0)
                       for v in chosen + [p]):
                rejected["occluded"] += 1
                continue
            accepted = offset
            chosen.append(p)
            records.append(dict(xyz_base_m=p.tolist(), xyz_world_m=world.tolist(),
                                fk_witness_q_rad=q[i].tolist(), ik_q_rad=solved.tolist(),
                                ik_error_m=float(np.linalg.norm(K.jaw_position(solved) - p)),
                                canopy_surface_gap_m=distance - radius,
                                camera_depth_m=float(local[i, 2])))
            if witness is not None:
                records[-1].update(standoff_q_rad=witness[1].tolist(),
                                   standoff_grasp_q_rad=witness[0].tolist(),
                                   standoff_pitch_deg=witness[2])
            break
        if accepted is None:
            break
        # Remove candidates already examined, including the selected point.
        examined = order[:int(np.flatnonzero(order == accepted)[0]) + 1]
        indices = np.delete(indices, examined)
    summary = dict(plan="B", layout="near_arm", frame_id="base_link",
                   samples=samples, seed=seed, base_xyz_m=base.tolist(), home_q_rad=home_q.tolist(),
                   requested=len(radii), selected=len(chosen), fov_samples=int(in_fov.sum()),
                   separation_min_m=separation_m, canopy_gap_min_m=clearance_m,
                   standoff_m=standoff_m, standoff_joint_margin_rad=joint_margin_rad,
                   standoff_elbow_min=standoff_elbow_min,
                   standoff_base_z_range=standoff_base_z_range,
                   standoff_camera_z_min=standoff_camera_z_min,
                   reach_shell=None if reach_shell is None else list(reach_shell),
                   rejected=rejected, fruit=records)
    if len(chosen) > 1:
        summary["measured_separation_min_m"] = min(
            float(np.linalg.norm(a - b)) for i, a in enumerate(chosen) for b in chosen[i+1:])
    if output:
        with open(os.path.join(output, "near_arm_layout.json"), "w") as f:
            json.dump(summary, f, indent=2)
    if len(chosen) != len(radii):
        raise RuntimeError("near_arm cannot fit the requested crop: " + json.dumps(summary))
    return chosen, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    xyz, q = sample_volume(args.samples, args.seed)
    print(json.dumps(export_volume(args.output, xyz, q, args.samples, args.seed), indent=2))


if __name__ == "__main__":
    main()
