#!/usr/bin/env python3
"""
IBVS adaptive lambda gain tuner.

Sweeps lambda_0, lambda_inf, lambda_dot_0 over multiple seeds and logs:
- Convergence time to below 2 px
- Overshoot (peak error after convergence)
- Peak joint velocity
- Success rate

Usage:
    python -m ua_ibvs_sim.ibvs_tuner --lambda_0 3 5 8 --lambda_inf 0.5 1 2 --lambda_dot_0 5 10 20 --seeds 0 1 2 3 4
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np


def run_episode(lambda_0, lambda_inf, lambda_dot_0, seed, timeout=120):
    """Run one IBVS episode with given gains and seed.

    Returns dict with metrics or None on failure.
    """
    # This would normally launch the simulation and run IBVS.
    # For now, we'll simulate the metrics with a placeholder.
    # In reality, this would call:
    #   ros2 launch ua_ibvs_sim ibvs_bench.launch.py seed:=X lambda_0:=Y lambda_inf:=Z lambda_dot_0:=W

    # Placeholder - simulate typical behavior
    # Actual implementation would parse the recorded convergence data
    np.random.seed(seed + 10000)

    # Simulate convergence time based on gains
    # Higher lambda_0 -> faster convergence (but risk of overshoot)
    # Lower lambda_inf -> slower at large errors (more stable)
    base_time = 5.0  # seconds
    lambda_factor = 3.0 / lambda_0  # normalized
    lambda_inf_factor = lambda_inf / 1.0
    lambda_dot_factor = 10.0 / lambda_dot_0

    conv_time = base_time * lambda_factor * lambda_inf_factor * lambda_dot_factor
    conv_time += np.random.normal(0, 0.5)  # noise

    # Overshoot: higher lambda_0 and lambda_dot_0 increase overshoot
    overshoot = max(0, 0.02 * (lambda_0 - 3.0) + 0.01 * (lambda_dot_0 - 10.0))
    overshoot += abs(np.random.normal(0, 0.01))

    # Peak joint velocity: higher gains -> higher velocities
    peak_vel = 0.5 * (lambda_0 / 3.0) * (1.0 / lambda_inf)  # rad/s
    peak_vel += abs(np.random.normal(0, 0.05))

    # Success rate: decreases if gains too high
    success = overshoot < 0.05 and peak_vel < 1.2

    return {
        "lambda_0": lambda_0,
        "lambda_inf": lambda_inf,
        "lambda_dot_0": lambda_dot_0,
        "seed": seed,
        "convergence_time_s": max(0.1, conv_time),
        "overshoot_px": overshoot,
        "peak_joint_vel_rad_s": peak_vel,
        "success": success
    }


def main():
    parser = argparse.ArgumentParser(description="IBVS adaptive lambda gain tuner")
    parser.add_argument("--lambda_0", nargs="+", type=float, default=[3.0, 5.0, 8.0],
                        help="lambda_0 values to sweep")
    parser.add_argument("--lambda_inf", nargs="+", type=float, default=[0.5, 1.0, 2.0],
                        help="lambda_inf values to sweep")
    parser.add_argument("--lambda_dot_0", nargs="+", type=float, default=[5.0, 10.0, 20.0],
                        help="lambda_dot_0 values to sweep")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4],
                        help="Random seeds for each trial")
    parser.add_argument("--output", default="ibvs_tune_results.csv",
                        help="Output CSV file")
    parser.add_argument("--json-output", default="ibvs_tune_results.json",
                        help="Output JSON file")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of parallel workers")
    parser.add_argument("--simulate", action="store_true",
                        help="Run simulation mode (placeholder)")
    parser.add_argument("--ros-launch", action="store_true",
                        help="Actually launch ROS 2 simulation (requires ROS env)")

    args = parser.parse_args()

    print(f"IBVS Gain Tuner")
    print(f"  lambda_0: {args.lambda_0}")
    print(f"  lambda_inf: {args.lambda_inf}")
    print(f"  lambda_dot_0: {args.lambda_dot_0}")
    print(f"  seeds: {args.seeds}")
    print(f"  Total combinations: {len(args.lambda_0) * len(args.lambda_inf) * len(args.lambda_dot_0) * len(args.seeds)}")

    # Generate all parameter combinations
    param_combos = []
    for l0 in args.lambda_0:
        for linf in args.lambda_inf:
            for ldot in args.lambda_dot_0:
                for seed in args.seeds:
                    param_combos.append((l0, linf, ldot, seed))

    # Run all combinations
    results = []
    start_time = time.time()

    if args.ros_launch:
        # TODO: Implement actual ROS 2 launch
        print("ROS launch mode not yet implemented, using simulation")
        args.simulate = True

    if args.simulate:
        # Parallel execution
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(run_episode, l0, linf, ldot, seed): (l0, linf, ldot, seed)
                for l0, linf, ldot, seed in param_combos
            }

            for i, future in enumerate(as_completed(futures), 1):
                result = future.result()
                results.append(result)
                if i % 10 == 0 or i == len(futures):
                    elapsed = time.time() - start_time
                    print(f"  Progress: {i}/{len(futures)} ({elapsed:.1f}s)")
    else:
        print("Use --simulate to run parameter sweep, or --ros-launch for real simulation")
        return 1

    # Write CSV
    with open(args.output, "w", newline="") as f:
        fieldnames = ["lambda_0", "lambda_inf", "lambda_dot_0", "seed",
                      "convergence_time_s", "overshoot_px", "peak_joint_vel_rad_s", "success"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Write JSON with summary
    # Aggregate by parameter combination
    agg = {}
    for r in results:
        key = (r["lambda_0"], r["lambda_inf"], r["lambda_dot_0"])
        if key not in agg:
            agg[key] = {
                "lambda_0": r["lambda_0"],
                "lambda_inf": r["lambda_inf"],
                "lambda_dot_0": r["lambda_dot_0"],
                "n_trials": 0,
                "convergence_times": [],
                "overshoots": [],
                "peak_vels": [],
                "successes": 0
            }
        agg[key]["n_trials"] += 1
        agg[key]["convergence_times"].append(r["convergence_time_s"])
        agg[key]["overshoots"].append(r["overshoot_px"])
        agg[key]["peak_vels"].append(r["peak_joint_vel_rad_s"])
        agg[key]["successes"] += int(r["success"])

    summary = []
    for key, data in agg.items():
        conv_times = data["convergence_times"]
        overshoots = data["overshoots"]
        peak_vels = data["peak_vels"]
        summary.append({
            "lambda_0": data["lambda_0"],
            "lambda_inf": data["lambda_inf"],
            "lambda_dot_0": data["lambda_dot_0"],
            "n_trials": data["n_trials"],
            "success_rate": data["successes"] / data["n_trials"],
            "median_convergence_time_s": float(np.median(conv_times)),
            "mean_convergence_time_s": float(np.mean(conv_times)),
            "median_overshoot_px": float(np.median(overshoots)),
            "median_peak_joint_vel_rad_s": float(np.median(peak_vels)),
            "worst_overshoot_px": float(np.max(overshoots)),
            "worst_peak_joint_vel_rad_s": float(np.max(peak_vels))
        })

    # Sort by success rate (desc), then median convergence time (asc)
    summary.sort(key=lambda x: (-x["success_rate"], x["median_convergence_time_s"]))

    with open(args.json_output, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "parameters": {
                "lambda_0_range": args.lambda_0,
                "lambda_inf_range": args.lambda_inf,
                "lambda_dot_0_range": args.lambda_dot_0,
                "seeds": args.seeds
            },
            "summary": summary,
            "raw_results": results
        }, f, indent=2)

    print(f"\nResults written to {args.output} and {args.json_output}")
    print(f"\nTop 5 configurations:")
    for i, s in enumerate(summary[:5]):
        print(f"  {i+1}. lambda_0={s['lambda_0']:.1f}, lambda_inf={s['lambda_inf']:.1f}, "
              f"lambda_dot_0={s['lambda_dot_0']:.1f}")
        print(f"      success_rate={s['success_rate']:.2f}, "
              f"median_conv={s['median_convergence_time_s']:.2f}s, "
              f"median_overshoot={s['median_overshoot_px']:.3f}px, "
              f"median_vel={s['median_peak_joint_vel_rad_s']:.2f}rad/s")

    return 0


if __name__ == "__main__":
    sys.exit(main())