#!/usr/bin/env python3
"""Anchor-count RTF sweep for tomato_plant_aoc model.

Generates model variants at specified anchor counts, launches headless,
measures RTF from /clock topic, and reports the curve.
"""
import argparse
import os
import subprocess
import sys
import time
import yaml

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UA_IBVS_SIM = os.path.join(PKG, "src", "sim", "ua_ibvs_sim")
MAKE_AOC = os.path.join(UA_IBVS_SIM, "scripts", "make_aoc_plant.py")
MODEL_DIR = os.path.join(UA_IBVS_SIM, "models", "tomato_plant_aoc")
WORLD_FILE = os.path.join(UA_IBVS_SIM, "worlds", "greenhouse_harvest.world")


def run_cmd(cmd, timeout=120, cwd=None, env=None):
    """Run command and return (returncode, stdout, stderr)."""
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True,
            timeout=timeout, cwd=cwd, env=env
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "TIMEOUT"


def generate_model(num_single_fruit, seed=0):
    """Generate tomato_plant_aoc model with specified single fruit count."""
    cmd = (
        f"source /opt/ros/humble/setup.bash && "
        f"cd {UA_IBVS_SIM} && "
        f"python3 {MAKE_AOC} --num-single-fruit {num_single_fruit} --single-fruit-seed {seed}"
    )
    return run_cmd(cmd, timeout=180)


def measure_rtf(duration_s=30, warmup_s=10):
    """Launch simulation headless, warm up, then sample /clock for RTF."""
    # Build launch command
    launch_cmd = (
        f"source /opt/ros/humble/setup.bash && "
        f"cd /home/jetson/ros2_ws && "
        f"source install/setup.bash && "
        f"PYTHONPATH=/home/jetson/ros2_ws/build/ua_ibvs_sim:$PYTHONPATH "
        f"timeout {duration_s + warmup_s + 10} "
        f"ros2 launch potato_arm_bringup pick_place.launch.py "
        f"scene:=bio world:=greenhouse_harvest.world crop:=harvest "
        f"gui:=false rviz:=false harvest_all:=true 2>&1"
    )
    
    print(f"  Launching sim for {duration_s + warmup_s}s (warmup {warmup_s}s)...")
    ret, out, err = run_cmd(launch_cmd, timeout=duration_s + warmup_s + 30)
    
    # Parse RTF from controller_startup logs or clock topic
    # The controller_startup logs "CLOCK_NOT_ADVANCING" if stalled
    # Better: parse /clock topic Hz from the launch output
    
    rtf = None
    clock_hz = None
    
    # Look for clock Hz in output
    for line in out.split('\n'):
        if '/clock' in line and 'Hz' in line:
            # e.g. "/clock: 100.0 Hz" or similar
            import re
            m = re.search(r'/clock.*?(\d+\.?\d*)\s*Hz', line)
            if m:
                clock_hz = float(m.group(1))
                break
    
    # If no direct Hz, check for CLOCK_NOT_ADVANCING
    if "CLOCK_NOT_ADVANCING" in out:
        rtf = 0.0
        clock_hz = 0.0
    
    return rtf, clock_hz, out, err


def measure_rtf_via_topic(duration_s=20):
    """Alternative: launch sim in background, then use ros2 topic hz /clock."""
    # This is more reliable but requires managing background processes
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anchors', nargs='+', type=int,
                    default=[16, 32, 48, 64, 80, 96, 112],
                    help='Total anchor counts to test')
    ap.add_argument('--warmup', type=int, default=15,
                    help='Warmup seconds before measuring')
    ap.add_argument('--measure', type=int, default=20,
                    help='Measurement window seconds')
    ap.add_argument('--output', default='rtf_sweep_results.yaml',
                    help='Output YAML file')
    args = ap.parse_args()

    # Base truss-derived anchors = 12
    TRUSS_ANCHORS = 12
    
    results = []
    
    for total_anchors in args.anchors:
        single_fruit = max(0, total_anchors - TRUSS_ANCHORS)
        print(f"\n{'='*60}")
        print(f"Testing N={total_anchors} (truss={TRUSS_ANCHORS}, single={single_fruit})")
        print(f"{'='*60}")
        
        # Generate model
        print("  Generating model...")
        ret, out, err = generate_model(single_fruit)
        if ret != 0:
            print(f"  FAILED to generate model: {err}")
            results.append({
                'total_anchors': total_anchors,
                'truss_anchors': TRUSS_ANCHORS,
                'single_fruit': single_fruit,
                'rtf': None,
                'clock_hz': None,
                'error': 'model generation failed',
                'details': err[:500]
            })
            continue
        print("  Model generated successfully")
        
        # Rebuild ua_ibvs_sim to pick up new model
        print("  Rebuilding ua_ibvs_sim...")
        ret, out, err = run_cmd(
            "source /opt/ros/humble/setup.bash && "
            "cd /home/jetson/ros2_ws && "
            "colcon build --packages-select ua_ibvs_sim --symlink-install --parallel-workers 2",
            timeout=120
        )
        if ret != 0:
            print(f"  FAILED to rebuild: {err[:500]}")
            results.append({
                'total_anchors': total_anchors,
                'truss_anchors': TRUSS_ANCHORS,
                'single_fruit': single_fruit,
                'rtf': None,
                'clock_hz': None,
                'error': 'rebuild failed',
                'details': err[:500]
            })
            continue
        
        # Kill any existing Gazebo
        run_cmd("/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/scripts/gz_kill.sh", timeout=30)
        time.sleep(2)
        
        # Measure RTF
        print(f"  Measuring RTF (warmup={args.warmup}s, measure={args.measure}s)...")
        rtf, clock_hz, out, err = measure_rtf(
            duration_s=args.measure, warmup_s=args.warmup
        )
        
        result = {
            'total_anchors': total_anchors,
            'truss_anchors': TRUSS_ANCHORS,
            'single_fruit': single_fruit,
            'rtf': rtf,
            'clock_hz': clock_hz,
            'error': None
        }
        results.append(result)
        
        print(f"  Result: RTF={rtf}, clock_hz={clock_hz}")
        
        if rtf == 0.0:
            print(f"  PHYSICS STALLED at N={total_anchors}")
    
    # Save results
    with open(args.output, 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for r in results:
        print(f"N={r['total_anchors']:3d}: RTF={r['rtf']}, clock_hz={r['clock_hz']}, error={r['error']}")
    
    return results


if __name__ == '__main__':
    main()