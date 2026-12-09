#!/usr/bin/env python3
"""
Plot fruit physics CSV logs with state transitions.

Usage:
    python3 plot_fruit_physics.py ~/ua_ibvs_results/fruit_logs/fruit_00_pick.csv
    python3 plot_fruit_physics.py ~/ua_ibvs_results/fruit_logs/  # plot all in dir
"""
import sys
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


STATE_COLORS = {
    "ATTACHED": "#2ecc71",
    "GRASPED": "#3498db",
    "DETACHING": "#f39c12",
    "DETACHED_HELD": "#9b59b6",
    "TRANSPORT": "#8e44ad",
    "RELEASING": "#e67e22",
    "FALLING": "#e74c3c",
    "IN_BUCKET": "#27ae60",
    "SLIPPED": "#c0392b",
    "MISSED_BUCKET": "#7f8c8d",
}

STATE_ORDER = [
    "ATTACHED", "GRASPED", "DETACHING", "DETACHED_HELD",
    "TRANSPORT", "RELEASING", "FALLING", "IN_BUCKET",
    "SLIPPED", "MISSED_BUCKET"
]


def plot_csv(csv_path, output_path=None):
    """Plot a single fruit pick CSV."""
    df = pd.read_csv(csv_path)
    
    if df.empty:
        print(f"Empty CSV: {csv_path}")
        return
    
    fruit_name = os.path.basename(csv_path).replace("_pick.csv", "")
    
    fig, axes = plt.subplots(5, 2, figsize=(14, 16), sharex=True)
    axes = axes.flatten()
    
    time = df["sim_time"].values
    
    # 1. Position (XYZ)
    ax = axes[0]
    for i, coord in enumerate(["pose_x", "pose_y", "pose_z"]):
        ax.plot(time, df[coord], label=f"{coord[-1]}", linewidth=1)
    ax.set_ylabel("Position (m)")
    ax.set_title(f"{fruit_name} - Position")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add state background
    _add_state_background(ax, time, df["state"])
    
    # 2. Velocity magnitude
    ax = axes[1]
    vel_mag = np.sqrt(df["vel_x"]**2 + df["vel_y"]**2 + df["vel_z"]**2)
    ax.plot(time, vel_mag, "k-", linewidth=1)
    ax.set_ylabel("Speed (m/s)")
    ax.set_title("Velocity Magnitude")
    ax.grid(True, alpha=0.3)
    _add_state_background(ax, time, df["state"])
    
    # 3. Pedicel loads
    ax = axes[2]
    ax.plot(time, df["tensile_n"], "r-", label="Tensile (N)", linewidth=1)
    ax.plot(time, df["bending_nm"] * 1000, "b-", label="Bending (mNm)", linewidth=1)
    ax.plot(time, df["torsional_nm"] * 1000, "g-", label="Torsion (mNm)", linewidth=1)
    ax.set_ylabel("Load")
    ax.set_title("Pedicel Loads")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _add_state_background(ax, time, df["state"])
    
    # 4. Peak loads (cumulative max)
    ax = axes[3]
    ax.plot(time, df["tensile_n"].cummax(), "r--", label="Peak Tensile (N)", linewidth=1)
    ax.plot(time, (df["bending_nm"] * 1000).cummax(), "b--", label="Peak Bending (mNm)", linewidth=1)
    ax.plot(time, (df["torsional_nm"] * 1000).cummax(), "g--", label="Peak Torsion (mNm)", linewidth=1)
    ax.set_ylabel("Peak Load")
    ax.set_title("Cumulative Peak Loads")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _add_state_background(ax, time, df["state"])
    
    # 5. Bucket contact & impact
    ax = axes[4]
    ax.plot(time, df["bucket_contact"], "b-", label="In Bucket Contact", linewidth=1)
    ax.set_ylabel("Contact (bool)")
    ax.set_title("Bucket Contact")
    ax.grid(True, alpha=0.3)
    _add_state_background(ax, time, df["state"])
    
    # 6. Slip detection
    ax = axes[5]
    ax.plot(time, df["slip"], "r-", label="Slip Detected", linewidth=1)
    ax.set_ylabel("Slip (bool)")
    ax.set_title("Slip Detection")
    ax.grid(True, alpha=0.3)
    _add_state_background(ax, time, df["state"])
    
    # 7. Impact metrics (only at landing)
    ax = axes[6]
    impact_times = df[df["impact_speed"] > 0]["sim_time"]
    impact_speeds = df[df["impact_speed"] > 0]["impact_speed"]
    if len(impact_times) > 0:
        ax.scatter(impact_times, impact_speeds, c="red", s=50, zorder=5, label="Impact")
    ax.plot(time, df["peak_landing_force"], "orange", label="Peak Landing Force (N)", linewidth=1)
    ax.set_ylabel("Force / Speed")
    ax.set_title("Landing Impact Metrics")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _add_state_background(ax, time, df["state"])
    
    # 8. State timeline
    ax = axes[7]
    _plot_state_timeline(ax, time, df["state"])
    ax.set_xlabel("Simulation Time (s)")
    ax.set_title("State Timeline")
    
    # 9. 3D trajectory
    ax = axes[8]
    _plot_3d_trajectory(fig, ax, df)
    
    # 10. State durations table
    ax = axes[9]
    _plot_state_durations(ax, df)
    
    plt.suptitle(f"Fruit Physics: {fruit_name}", fontsize=14)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"Saved to {output_path}")
    else:
        plt.show()


def _add_state_background(ax, time, states):
    """Add colored background for state regions."""
    if len(time) == 0:
        return
    
    prev_state = states.iloc[0]
    start_t = time[0]
    
    for i, (t, state) in enumerate(zip(time, states)):
        if state != prev_state:
            color = STATE_COLORS.get(prev_state, "#cccccc")
            ax.axvspan(start_t, t, alpha=0.15, color=color)
            start_t = t
            prev_state = state
    
    # Last region
    color = STATE_COLORS.get(prev_state, "#cccccc")
    ax.axvspan(start_t, time[-1], alpha=0.15, color=color)


def _plot_state_timeline(ax, time, states):
    """Plot horizontal state timeline."""
    y_pos = {s: i for i, s in enumerate(STATE_ORDER)}
    
    prev_state = states.iloc[0]
    start_t = time[0]
    
    for i, (t, state) in enumerate(zip(time, states)):
        if state != prev_state:
            y = y_pos.get(prev_state, 0)
            color = STATE_COLORS.get(prev_state, "#cccccc")
            ax.barh(y, t - start_t, left=start_t, height=0.8, color=color, alpha=0.7, edgecolor="black")
            start_t = t
            prev_state = state
    
    # Last segment
    y = y_pos.get(prev_state, 0)
    color = STATE_COLORS.get(prev_state, "#cccccc")
    ax.barh(y, time[-1] - start_t, left=start_t, height=0.8, color=color, alpha=0.7, edgecolor="black")
    
    ax.set_yticks(range(len(STATE_ORDER)))
    ax.set_yticklabels(STATE_ORDER)
    ax.invert_yaxis()
    ax.set_xlabel("Time (s)")
    ax.set_xlim(time[0], time[-1])


def _plot_3d_trajectory(fig, ax, df):
    """Plot 3D trajectory colored by state."""
    from mpl_toolkits.mplot3d import Axes3D
    
    ax = fig.add_subplot(5, 2, 9, projection="3d")
    
    states = df["state"].values
    x, y, z = df["pose_x"], df["pose_y"], df["pose_z"]
    
    prev_state = states[0]
    start_idx = 0
    
    for i, state in enumerate(states):
        if state != prev_state:
            color = STATE_COLORS.get(prev_state, "#cccccc")
            ax.plot(x[start_idx:i], y[start_idx:i], z[start_idx:i], color=color, linewidth=2, alpha=0.7)
            start_idx = i
            prev_state = state
    
    # Last segment
    color = STATE_COLORS.get(prev_state, "#cccccc")
    ax.plot(x[start_idx:], y[start_idx:], z[start_idx:], color=color, linewidth=2, alpha=0.7)
    
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("3D Trajectory")


def _plot_state_durations(ax, df):
    """Plot state duration summary."""
    states = df["state"].values
    time = df["sim_time"].values
    
    durations = {}
    prev_state = states[0]
    start_t = time[0]
    
    for t, state in zip(time, states):
        if state != prev_state:
            dur = t - start_t
            durations[prev_state] = durations.get(prev_state, 0) + dur
            start_t = t
            prev_state = state
    
    # Last state
    dur = time[-1] - start_t
    durations[prev_state] = durations.get(prev_state, 0) + dur
    
    # Plot
    state_list = [s for s in STATE_ORDER if s in durations]
    durs = [durations[s] for s in state_list]
    colors = [STATE_COLORS[s] for s in state_list]
    
    bars = ax.barh(range(len(state_list)), durs, color=colors, alpha=0.7, edgecolor="black")
    ax.set_yticks(range(len(state_list)))
    ax.set_yticklabels(state_list)
    ax.invert_yaxis()
    ax.set_xlabel("Duration (s)")
    ax.set_title("State Durations")
    
    # Add value labels
    for bar, d in zip(bars, durs):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2, f"{d:.2f}s", va="center")


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 plot_fruit_physics.py <csv_file_or_dir> [output_dir]")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    if os.path.isdir(input_path):
        csv_files = glob.glob(os.path.join(input_path, "*_pick.csv"))
        for csv_file in csv_files:
            out = None
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                out = os.path.join(output_dir, os.path.basename(csv_file).replace(".csv", ".png"))
            plot_csv(csv_file, out)
    else:
        out = None
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            out = os.path.join(output_dir, os.path.basename(input_path).replace(".csv", ".png"))
        plot_csv(input_path, out)


if __name__ == "__main__":
    main()