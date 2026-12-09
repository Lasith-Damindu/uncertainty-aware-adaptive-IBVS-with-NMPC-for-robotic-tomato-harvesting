#!/usr/bin/env python3
"""
Build offline reachability map for the potato_arm.

Samples joint space with forward kinematics to map the reachable volume,
computes manipulability index, and reports which fruit positions fall outside.

Usage:
    python -m ua_ibvs_sim.reachability_map --anchors config/fruit_anchors.yaml \
        --base-xyz 0 0 0.38 --samples 100000 --output reachability.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

# Add package to path
pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, pkg_dir)

from potato_arm_kinematics import arm_kin as K
from potato_arm_kinematics.arm_ticks import joint_ticks, check_ticks


def sample_joint_space(n_samples, joint_bounds):
    """Uniform random sampling in joint space."""
    q_samples = np.zeros((n_samples, 4))
    for i in range(4):
        lo, hi = joint_bounds[i]
        q_samples[:, i] = np.random.uniform(lo, hi, n_samples)
    return q_samples


def compute_reachable_volume(q_samples, gripper_len=K.GRIPPER_LEN_DEFAULT):
    """Compute reachable jaw positions and manipulability from joint samples."""
    reachable_positions = []
    manipulabilities = []
    joint_configs = []

    for q in q_samples:
        # Check joint bounds (already sampled within bounds, but verify)
        if not K.in_bounds(q, margin=1e-6):
            continue

        # Check servo tick feasibility
        ticks_ok, _ = check_ticks(joint_ticks(q))
        if not ticks_ok:
            continue

        # Compute jaw position
        jaw_pos = K.jaw_position(q, gripper_len)
        reachable_positions.append(jaw_pos)

        # Compute manipulability (Yoshikawa's measure)
        J = K.jacob_jaw(q, gripper_len)
        if np.linalg.matrix_rank(J) == 3:
            # 3x4 Jacobian, manipulability = sqrt(det(J @ J.T))
            m = np.sqrt(np.linalg.det(J @ J.T))
        else:
            m = 0.0
        manipulabilities.append(m)
        joint_configs.append(q.copy())

    return (np.array(reachable_positions) if reachable_positions else np.empty((0, 3)),
            np.array(manipulabilities) if manipulabilities else np.empty(0),
            np.array(joint_configs) if joint_configs else np.empty((0, 4)))


def test_fruit_reachability(fruit_positions, reachable_positions, q_configs,
                            reach_min=0.24, reach_max=0.32, reach_z_abs=0.06,
                            angle_tol_deg=45.0, gripper_len=0.1654):
    """
    Test if each fruit position is reachable.

    Criteria:
    1. Radial distance from base in [reach_min, reach_max]
    2. Vertical offset |z| <= reach_z_abs
    3. At least one IK solution exists with approach direction within angle_tol_deg
       of vertical (tool pointing down)
    """
    results = {}

    for name, pos in fruit_positions.items():
        # Convert to base frame
        p = np.array(pos)
        r_xy = math.hypot(p[0], p[1])
        dz = abs(p[2])

        # Quick shell test
        shell_ok = (reach_min <= r_xy <= reach_max) and (dz <= reach_z_abs)

        if not shell_ok:
            results[name] = {
                "reachable": False,
                "reason": "outside reach shell",
                "r_xy": r_xy,
                "dz": dz,
                "shell_ok": False,
                "ik_solutions": 0,
                "best_manipulability": 0.0,
                "approach_angle_deg": None
            }
            continue

        # Try IK with best pitch (closest to vertical)
        q, info = K.ik_best_pitch(p, gripper_len)
        if q is None:
            results[name] = {
                "reachable": False,
                "reason": info.get("reason", "no IK solution"),
                "r_xy": r_xy,
                "dz": dz,
                "shell_ok": True,
                "ik_solutions": 0,
                "best_manipulability": 0.0,
                "approach_angle_deg": None
            }
            continue

        # Check approach direction angle from vertical
        approach = K.tool_axis(q)
        # Angle between tool axis and -Z (vertical down)
        cos_angle = np.clip(np.dot(approach, [0, 0, -1]), -1, 1)
        angle_deg = math.degrees(math.acos(cos_angle))

        # Check approach angle tolerance
        angle_ok = angle_deg <= angle_tol_deg

        # Compute manipulability
        J = K.jacob_jaw(q, gripper_len)
        if np.linalg.matrix_rank(J) == 3:
            m = np.sqrt(np.linalg.det(J @ J.T))
        else:
            m = 0.0

        results[name] = {
            "reachable": angle_ok,
            "reason": "approach angle > tolerance" if not angle_ok else "ok",
            "r_xy": r_xy,
            "dz": dz,
            "shell_ok": True,
            "ik_solutions": 1,  # ik_best_pitch returns 1 best solution
            "best_manipulability": float(m),
            "approach_angle_deg": float(angle_deg),
            "joint_config": q.tolist(),
            "pitch_deg": info.get("pitch_deg", 0),
            "off_vertical_deg": info.get("off_vertical_deg", 0)
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Build reachability map for potato_arm")
    parser.add_argument("--anchors", required=True, help="Path to fruit_anchors.yaml")
    parser.add_argument("--base-xyz", nargs=3, type=float, default=[0, 0, 0.38],
                        help="Base link position in world (x, y, z)")
    parser.add_argument("--samples", type=int, default=100000,
                        help="Number of joint space samples")
    parser.add_argument("--output", default="reachability.json", help="Output JSON file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--reach-min", type=float, default=0.24, help="Min radial reach (m)")
    parser.add_argument("--reach-max", type=float, default=0.32, help="Max radial reach (m)")
    parser.add_argument("--reach-z-abs", type=float, default=0.06, help="Max |z| offset (m)")
    parser.add_argument("--angle-tol", type=float, default=45.0,
                        help="Max approach angle from vertical (deg)")
    parser.add_argument("--gripper-len", type=float, default=K.GRIPPER_LEN_DEFAULT,
                        help="Gripper length for jaw position")

    args = parser.parse_args()

    np.random.seed(args.seed)

    # Load fruit anchors
    with open(args.anchors) as f:
        anchors_data = yaml.safe_load(f)

    fruit_positions = {}
    for anchor in anchors_data.get("fruit_anchors", []):
        name = anchor["name"]
        fruit_positions[name] = anchor.get("offset", [0, 0, 0])  # relative to base

    print(f"[reachability] Loaded {len(fruit_positions)} fruit anchors")
    print(f"[reachability] Sampling {args.samples} joint configurations...")

    t0 = time.time()
    # Sample joint space
    q_samples = sample_joint_space(args.samples, K.JOINT_BOUNDS)

    # Compute reachable positions
    reachable_pos, manipulabilities, q_configs = compute_reachable_volume(
        q_samples, args.gripper_len)
    t1 = time.time()

    print(f"[reachability] {len(reachable_pos)} valid configurations in {t1-t0:.2f}s")
    print(f"[reachability] Manipulability: min={manipulabilities.min():.2e}, "
          f"max={manipulabilities.max():.2e}, mean={manipulabilities.mean():.2e}")

    # Compute reachable volume bounds
    if len(reachable_pos) > 0:
        x_min, x_max = reachable_pos[:, 0].min(), reachable_pos[:, 0].max()
        y_min, y_max = reachable_pos[:, 1].min(), reachable_pos[:, 1].max()
        z_min, z_max = reachable_pos[:, 2].min(), reachable_pos[:, 2].max()
        print(f"[reachability] Reachable volume bounds:")
        print(f"  x: [{x_min:.4f}, {x_max:.4f}] (span {x_max-x_min:.4f})")
        print(f"  y: [{y_min:.4f}, {y_max:.4f}] (span {y_max-y_min:.4f})")
        print(f"  z: [{z_min:.4f}, {z_max:.4f}] (span {z_max-z_min:.4f})")

    # Test each fruit
    print(f"\n[reachability] Testing fruit reachability...")
    results = test_fruit_reachability(
        fruit_positions, reachable_pos, q_configs,
        args.reach_min, args.reach_max, args.reach_z_abs, args.angle_tol,
        args.gripper_len)

    reachable_count = sum(1 for r in results.values() if r["reachable"])
    print(f"[reachability] {reachable_count}/{len(results)} fruit reachable")

    # Report unreachable
    for name, r in results.items():
        if not r["reachable"]:
            print(f"  {name}: {r['reason']} (r_xy={r['r_xy']:.3f}, dz={r['dz']:.3f})")

    # Build output
    output = {
        "metadata": {
            "base_xyz": args.base_xyz,
            "samples": args.samples,
            "reachable_configs": int(len(reachable_pos)),
            "reach_min": args.reach_min,
            "reach_max": args.reach_max,
            "reach_z_abs": args.reach_z_abs,
            "angle_tol_deg": args.angle_tol,
            "gripper_len": args.gripper_len,
            "reachable_fruit": reachable_count,
            "total_fruit": len(results)
        },
        "volume_bounds": {
            "x_min": float(x_min), "x_max": float(x_max),
            "y_min": float(y_min), "y_max": float(y_max),
            "z_min": float(z_min), "z_max": float(z_max)
        } if len(reachable_pos) > 0 else {},
        "manipulability_stats": {
            "min": float(manipulabilities.min()),
            "max": float(manipulabilities.max()),
            "mean": float(manipulabilities.mean()),
            "median": float(np.median(manipulabilities))
        } if len(manipulabilities) > 0 else {},
        "fruit": results
    }

    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"[reachability] Wrote {args.output}")

    # Exit code: 0 if >= 90% reachable
    if reachable_count / len(results) >= 0.9:
        return 0
    else:
        return 1


if __name__ == "__main__":
    import yaml
    sys.exit(main())
def reachability_diagnostic(base_xyz, anchors_file, reach_min=0.24, reach_max=0.32,
                            reach_z_abs=0.06, angle_tol_deg=45.0, gripper_len=0.1654,
                            samples=100000, seed=42):
    """Reachability diagnostic for a given base position and anchor table.
    
    Returns a dict with per-fruit reachability and summary statistics.
    """
    import numpy as np
    import yaml
    import math
    import time
    from potato_arm_kinematics import arm_kin as K
    from potato_arm_kinematics.arm_ticks import joint_ticks, check_ticks
    
    np.random.seed(seed)
    
    with open(anchors_file) as f:
        anchors_data = yaml.safe_load(f)
    
    fruit_positions = {}
    for anchor in anchors_data.get("fruit_anchors", []):
        name = anchor["name"]
        # offset is relative to plant origin, need to add plant pose
        # plant is at (0.403, -0.031, 0.038) in harvest_bench.world
        plant_pose = np.array([0.403, -0.031, 0.038])
        offset = np.array(anchor.get("offset", [0, 0, 0]))
        fruit_positions[name] = plant_pose + offset
    
    base_pos = np.array(base_xyz)
    # Transform fruit positions to base frame
    fruit_base = {name: pos - base_pos for name, pos in fruit_positions.items()}
    
    # Sample joint space
    q_samples = np.zeros((samples, 4))
    for i in range(4):
        lo, hi = K.JOINT_BOUNDS[i]
        q_samples[:, i] = np.random.uniform(lo, hi, samples)
    
    # Compute reachable positions
    reachable_pos = []
    manipulabilities = []
    q_configs = []
    
    for q in q_samples:
        if not K.in_bounds(q, margin=1e-6):
            continue
        ticks_ok, _ = check_ticks(joint_ticks(q))
        if not ticks_ok:
            continue
        jaw_pos = K.jaw_position(q, gripper_len)
        reachable_pos.append(jaw_pos)
        J = K.jacob_jaw(q, gripper_len)
        if np.linalg.matrix_rank(J) == 3:
            m = np.sqrt(np.linalg.det(J @ J.T))
        else:
            m = 0.0
        manipulabilities.append(m)
        q_configs.append(q.copy())
    
    reachable_pos = np.array(reachable_pos) if reachable_pos else np.empty((0, 3))
    manipulabilities = np.array(manipulabilities) if manipulabilities else np.empty(0)
    q_configs = np.array(q_configs) if q_configs else np.empty((0, 4))
    
    # Test each fruit
    results = {}
    for name, pos in fruit_base.items():
        p = np.array(pos)
        r_xy = math.hypot(p[0], p[1])
        dz = abs(p[2])
        shell_ok = (reach_min <= r_xy <= reach_max) and (dz <= reach_z_abs)
        
        if not shell_ok:
            results[name] = {
                "reachable": False,
                "reason": "outside reach shell",
                "position_base": pos.tolist(),
                "r_xy": r_xy,
                "dz": dz,
                "shell_ok": False,
                "ik_solutions": 0,
                "best_manipulability": 0.0,
                "approach_angle_deg": None,
            }
            continue
        
        q, info = K.ik_best_pitch(p, gripper_len)
        if q is None:
            results[name] = {
                "reachable": False,
                "reason": info.get("reason", "no IK solution"),
                "position_base": pos.tolist(),
                "r_xy": r_xy,
                "dz": dz,
                "shell_ok": True,
                "ik_solutions": 0,
                "best_manipulability": 0.0,
                "approach_angle_deg": None,
            }
            continue
        
        approach = K.tool_axis(q)
        cos_angle = np.clip(np.dot(approach, [0, 0, -1]), -1, 1)
        angle_deg = math.degrees(math.acos(cos_angle))
        angle_ok = angle_deg <= angle_tol_deg
        
        J = K.jacob_jaw(q, gripper_len)
        if np.linalg.matrix_rank(J) == 3:
            m = np.sqrt(np.linalg.det(J @ J.T))
        else:
            m = 0.0
        
        results[name] = {
            "reachable": angle_ok,
            "reason": "approach angle > tolerance" if not angle_ok else "ok",
            "position_base": pos.tolist(),
            "r_xy": r_xy,
            "dz": dz,
            "shell_ok": True,
            "ik_solutions": 1,
            "best_manipulability": float(m),
            "approach_angle_deg": float(angle_deg),
            "joint_config": q.tolist(),
            "pitch_deg": info.get("pitch_deg", 0),
            "off_vertical_deg": info.get("off_vertical_deg", 0)
        }
    
    reachable_count = sum(1 for r in results.values() if r["reachable"])
    
    return {
        "base_xyz": base_xyz,
        "fruit": results,
        "summary": {
            "total_fruit": len(results),
            "reachable_fruit": reachable_count,
            "unreachable_fruit": len(results) - reachable_count,
            "reachable_fraction": reachable_count / len(results) if results else 0,
            "reachable_volume_bounds": {
                "x": [float(reachable_pos[:, 0].min()), float(reachable_pos[:, 0].max())] if len(reachable_pos) > 0 else [],
                "y": [float(reachable_pos[:, 1].min()), float(reachable_pos[:, 1].max())] if len(reachable_pos) > 0 else [],
                "z": [float(reachable_pos[:, 2].min()), float(reachable_pos[:, 2].max())] if len(reachable_pos) > 0 else [],
            },
            "manipulability_stats": {
                "min": float(manipulabilities.min()) if len(manipulabilities) > 0 else 0,
                "max": float(manipulabilities.max()) if len(manipulabilities) > 0 else 0,
                "mean": float(manipulabilities.mean()) if len(manipulabilities) > 0 else 0,
                "median": float(np.median(manipulabilities)) if len(manipulabilities) > 0 else 0,
            }
        }
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Reachability diagnostic")
    parser.add_argument("--base-xyz", nargs=3, type=float, required=True)
    parser.add_argument("--anchors", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    result = reachability_diagnostic(
        base_xyz=args.base_xyz,
        anchors_file=args.anchors,
        samples=args.samples,
        seed=args.seed
    )
    
    with open(args.output, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"Reachable: {result['summary']['reachable_fruit']}/{result['summary']['total_fruit']}")
    for name, r in result['fruit'].items():
        print(f"  {name}: {'REACHABLE' if r['reachable'] else 'UNREACHABLE'} - {r['reason']} (r_xy={r['r_xy']:.3f}, dz={r['dz']:.3f}, manipulability={r.get('best_manipulability', 0):.2e})")
