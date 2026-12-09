#!/usr/bin/env python3
"""Automated RTF sweep for AOC anchor counts."""
import os
import subprocess
import sys
import time
import yaml

def run_cmd(cmd, timeout=60, cwd=None, env=None):
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True,
            timeout=timeout, cwd=cwd, env=env
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "TIMEOUT"

def generate_model(num_single_fruit):
    cmd = (
        f"bash -c 'source /opt/ros/humble/setup.bash && "
        f"cd /home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/src/sim/ua_ibvs_sim && "
        f"python3 scripts/make_aoc_plant.py --num-single-fruit {num_single_fruit}'"
    )
    return run_cmd(cmd, timeout=180)

def rebuild():
    cmd = (
        f"bash -c 'source /opt/ros/humble/setup.bash && "
        f"cd /home/jetson/ros2_ws && "
        f"colcon build --packages-select ua_ibvs_sim --symlink-install --parallel-workers 2'"
    )
    return run_cmd(cmd, timeout=120)

def test_clock(single_fruit, duration=15):
    total = 12 + single_fruit
    env = os.environ.copy()
    env['IGN_GAZEBO_RESOURCE_PATH'] = '/home/jetson/ros2_ws/install/ua_ibvs_sim/share/ua_ibvs_sim/models'
    
    # Kill existing
    run_cmd("/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/scripts/gz_kill.sh", timeout=30)
    time.sleep(2)
    
    # Start Gazebo
    gz_cmd = (
        f"bash -c 'source /opt/ros/humble/setup.bash && "
        f"cd /home/jetson/ros2_ws && "
        f"source install/setup.bash && "
        f"timeout 40 ign gazebo -r -v 3 -s "
        f"/home/jetson/ros2_ws/install/ua_ibvs_sim/share/ua_ibvs_sim/worlds/greenhouse_harvest.world "
        f"--force-version 6'"
    )
    
    gz_proc = subprocess.Popen(gz_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, 
                                executable='/bin/bash', env=env, preexec_fn=os.setsid)
    
    try:
        time.sleep(12)
        
        # Start bridge
        bridge_cmd = (
            f"bash -c 'source /opt/ros/humble/setup.bash && "
            f"cd /home/jetson/ros2_ws && "
            f"source install/setup.bash && "
            f"ros2 run ros_gz_bridge parameter_bridge "
            f"--ros-args -p config_file:=/home/jetson/ros2_ws/install/ua_ibvs_sim/share/ua_ibvs_sim/config/gz_bridge.yaml'"
        )
        bridge_proc = subprocess.Popen(bridge_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        executable='/bin/bash', env=env, preexec_fn=os.setsid)
        
        time.sleep(4)
        
        # Measure clock Hz
        hz_cmd = (
            f"bash -c 'source /opt/ros/humble/setup.bash && "
            f"cd /home/jetson/ros2_ws && "
            f"source install/setup.bash && "
            f"timeout {duration} ros2 topic hz /clock --window 100'"
        )
        ret, out, err = run_cmd(hz_cmd, timeout=duration + 5, env=env)
        
        # Parse average rate from output
        import re
        rates = re.findall(r'average rate:\s*(\d+\.?\d*)', out)
        if rates:
            avg_rate = sum(float(r) for r in rates) / len(rates)
        else:
            avg_rate = 0.0
        
        return avg_rate, out
    
    finally:
        # Cleanup
        try:
            os.killpg(os.getpgid(gz_proc.pid), 15)
        except:
            pass
        try:
            os.killpg(os.getpgid(bridge_proc.pid), 15)
        except:
            pass
        run_cmd("/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/scripts/gz_kill.sh", timeout=30)

def main():
    # Test points: single_fruit = 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 96, 100
    test_points = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 96, 100]
    
    results = []
    
    for single in test_points:
        total = 12 + single
        print(f"\n{'='*60}")
        print(f"Testing {total} anchors (12 truss + {single} single)")
        print(f"{'='*60}")
        
        # Generate model
        print("  Generating model...")
        ret, out, err = generate_model(single)
        if ret != 0:
            print(f"  FAILED: {err[:200]}")
            results.append({'total': total, 'single': single, 'rtf': None, 'clock_hz': None, 'error': 'gen_failed'})
            continue
        
        # Rebuild
        print("  Rebuilding...")
        ret, out, err = rebuild()
        if ret != 0:
            print(f"  REBUILD FAILED: {err[:200]}")
            results.append({'total': total, 'single': single, 'rtf': None, 'clock_hz': None, 'error': 'rebuild_failed'})
            continue
        
        # Test
        print("  Testing clock...")
        clock_hz, out = test_clock(single)
        rtf = clock_hz / 200.0 if clock_hz > 0 else 0.0  # normalize to baseline ~200Hz
        
        result = {
            'total': total,
            'single': single,
            'clock_hz': round(clock_hz, 1),
            'rtf': round(rtf, 3),
            'error': None if clock_hz > 0 else 'stalled'
        }
        results.append(result)
        print(f"  Result: clock_hz={clock_hz:.1f}, RTF={rtf:.3f}")
        
        if clock_hz == 0:
            print(f"  STALLED at {total} anchors")
            # Fill remaining with stalled
            for s in test_points[test_points.index(single)+1:]:
                results.append({'total': 12+s, 'single': s, 'clock_hz': 0, 'rtf': 0, 'error': 'stalled'})
            break
    
    # Save
    with open('/home/jetson/ros2_ws/rtf_sweep_results.yaml', 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    
    print(f"\n{'='*60}")
    print("RTF SWEEP SUMMARY")
    print(f"{'='*60}")
    for r in results:
        print(f"  N={r['total']:3d} (single={r['single']:3d}): clock={r['clock_hz']:.1f} Hz, RTF={r['rtf']:.3f}, error={r['error']}")

if __name__ == '__main__':
    main()