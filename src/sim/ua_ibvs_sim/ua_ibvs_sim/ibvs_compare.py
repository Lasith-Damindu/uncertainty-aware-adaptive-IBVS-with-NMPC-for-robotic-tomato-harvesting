#!/usr/bin/env python3
"""
Compare constant-lambda baseline vs adaptive-lambda results.

Generates comparison plots and CSV from ibvs_tuner output.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load_results(json_path):
    """Load tuner results JSON."""
    with open(json_path) as f:
        return json.load(f)


def compare_and_plot(data, output_dir):
    """Generate comparison plots and CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = data.get("summary", [])
    if not summary:
        print("No summary data found")
        return

    # Find best constant-lambda equivalent (lambda_adaptive=false, lambda_0=lambda_inf=lambda)
    # and best adaptive
    constant_configs = []
    adaptive_configs = []

    for s in summary:
        # We don't have lambda_adaptive flag in summary, infer from lambda_0 vs lambda_inf
        if abs(s["lambda_0"] - s["lambda_inf"]) < 0.1:
            constant_configs.append(s)
        else:
            adaptive_configs.append(s)

    # Write comparison CSV
    csv_path = output_dir / "comparison.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Type", "lambda_0", "lambda_inf", "lambda_dot_0",
            "Success Rate", "Median Conv (s)", "Mean Conv (s)",
            "Median Overshoot (px)", "Worst Overshoot (px)",
            "Median Peak Vel (rad/s)", "Worst Peak Vel (rad/s)"
        ])
        for s in constant_configs:
            writer.writerow([
                "CONSTANT", s["lambda_0"], s["lambda_inf"], s.get("lambda_dot_0", "N/A"),
                f"{s['success_rate']:.3f}", f"{s['median_convergence_time_s']:.3f}",
                f"{s['mean_convergence_time_s']:.3f}",
                f"{s['median_overshoot_px']:.4f}", f"{s['worst_overshoot_px']:.4f}",
                f"{s['median_peak_joint_vel_rad_s']:.3f}", f"{s['worst_peak_joint_vel_rad_s']:.3f}"
            ])
        for s in adaptive_configs:
            writer.writerow([
                "ADAPTIVE", s["lambda_0"], s["lambda_inf"], s.get("lambda_dot_0", "N/A"),
                f"{s['success_rate']:.3f}", f"{s['median_convergence_time_s']:.3f}",
                f"{s['mean_convergence_time_s']:.3f}",
                f"{s['median_overshoot_px']:.4f}", f"{s['worst_overshoot_px']:.4f}",
                f"{s['median_peak_joint_vel_rad_s']:.3f}", f"{s['worst_peak_joint_vel_rad_s']:.3f}"
            ])
    print(f"Comparison CSV written to {csv_path}")

    # Plot 1: Convergence time comparison
    plt.figure(figsize=(10, 6))
    const_times = [s["median_convergence_time_s"] for s in constant_configs]
    adapt_times = [s["median_convergence_time_s"] for s in adaptive_configs]
    x_const = range(len(const_times))
    x_adapt = range(len(adapt_times))
    plt.bar([x - 0.2 for x in x_const], const_times, width=0.4, label="Constant Lambda", alpha=0.7, color='red')
    plt.bar([x + 0.2 for x in x_adapt], adapt_times, width=0.4, label="Adaptive Lambda", alpha=0.7, color='blue')
    plt.xlabel("Configuration Index")
    plt.ylabel("Median Convergence Time (s)")
    plt.title("Convergence Time: Constant vs Adaptive Lambda")
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "convergence_time_comparison.png", dpi=150)
    plt.close()

    # Plot 2: Success rate vs convergence time
    plt.figure(figsize=(10, 6))
    for s in constant_configs:
        plt.scatter(s["median_convergence_time_s"], s["success_rate"], c='red', s=100, marker='s', alpha=0.7, label="Constant" if s == constant_configs[0] else "")
    for s in adaptive_configs:
        plt.scatter(s["median_convergence_time_s"], s["success_rate"], c='blue', s=100, marker='o', alpha=0.7, label="Adaptive" if s == adaptive_configs[0] else "")
    plt.xlabel("Median Convergence Time (s)")
    plt.ylabel("Success Rate")
    plt.title("Success Rate vs Convergence Time")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "success_vs_convergence.png", dpi=150)
    plt.close()

    # Plot 3: Overshoot comparison
    plt.figure(figsize=(10, 6))
    const_overshoot = [s["median_overshoot_px"] for s in constant_configs]
    adapt_overshoot = [s["median_overshoot_px"] for s in adaptive_configs]
    plt.bar([x - 0.2 for x in x_const], const_overshoot, width=0.4, label="Constant Lambda", alpha=0.7, color='red')
    plt.bar([x + 0.2 for x in x_adapt], adapt_overshoot, width=0.4, label="Adaptive Lambda", alpha=0.7, color='blue')
    plt.xlabel("Configuration Index")
    plt.ylabel("Median Overshoot (px)")
    plt.title("Overshoot: Constant vs Adaptive Lambda")
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "overshoot_comparison.png", dpi=150)
    plt.close()

    # Plot 4: Peak joint velocity comparison
    plt.figure(figsize=(10, 6))
    const_vel = [s["median_peak_joint_vel_rad_s"] for s in constant_configs]
    adapt_vel = [s["median_peak_joint_vel_rad_s"] for s in adaptive_configs]
    plt.bar([x - 0.2 for x in x_const], const_vel, width=0.4, label="Constant Lambda", alpha=0.7, color='red')
    plt.bar([x + 0.2 for x in x_adapt], adapt_vel, width=0.4, label="Adaptive Lambda", alpha=0.7, color='blue')
    plt.xlabel("Configuration Index")
    plt.ylabel("Median Peak Joint Velocity (rad/s)")
    plt.title("Peak Joint Velocity: Constant vs Adaptive Lambda")
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "peak_velocity_comparison.png", dpi=150)
    plt.close()

    # Print summary statistics
    if constant_configs and adaptive_configs:
        const_median_conv = np.median([s["median_convergence_time_s"] for s in constant_configs])
        adapt_median_conv = np.median([s["median_convergence_time_s"] for s in adaptive_configs])
        const_median_overshoot = np.median([s["median_overshoot_px"] for s in constant_configs])
        adapt_median_overshoot = np.median([s["median_overshoot_px"] for s in adaptive_configs])
        const_median_vel = np.median([s["median_peak_joint_vel_rad_s"] for s in constant_configs])
        adapt_median_vel = np.median([s["median_peak_joint_vel_rad_s"] for s in adaptive_configs])
        const_success = np.mean([s["success_rate"] for s in constant_configs])
        adapt_success = np.mean([s["success_rate"] for s in adaptive_configs])

        improvement_conv = (const_median_conv - adapt_median_conv) / const_median_conv * 100
        improvement_overshoot = (const_median_overshoot - adapt_median_overshoot) / const_median_overshoot * 100 if const_median_overshoot > 0 else 0
        improvement_vel = (const_median_vel - adapt_median_vel) / const_median_vel * 100 if const_median_vel > 0 else 0

        print("\n=== COMPARISON SUMMARY ===")
        print(f"Median Convergence Time:  Constant={const_median_conv:.2f}s  Adaptive={adapt_median_conv:.2f}s  Improvement={improvement_conv:.1f}%")
        print(f"Median Overshoot:         Constant={const_median_overshoot:.3f}px  Adaptive={adapt_median_overshoot:.3f}px  Improvement={improvement_overshoot:.1f}%")
        print(f"Median Peak Velocity:     Constant={const_median_vel:.2f}rad/s  Adaptive={adapt_median_vel:.2f}rad/s  Improvement={improvement_vel:.1f}%")
        print(f"Success Rate:             Constant={const_success:.1%}  Adaptive={adapt_success:.1%}")

    print(f"\nPlots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Compare constant vs adaptive IBVS lambda results")
    parser.add_argument("json_file", help="Path to ibvs_tuner output JSON")
    parser.add_argument("--output", "-o", default="comparison_output",
                        help="Output directory for plots and CSV")
    args = parser.parse_args()

    data = load_results(args.json_file)
    compare_and_plot(data, args.output)


def load_results(json_path):
    with open(json_path) as f:
        return json.load(f)


if __name__ == "__main__":
    main()