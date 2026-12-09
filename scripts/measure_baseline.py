#!/usr/bin/env python3
"""Measure baseline for 40-anchor configuration.
Run with: source /opt/ros/humble/setup.bash && source /home/jetson/ros2_ws/install/setup.bash && export IGN_GAZEBO_RESOURCE_PATH=/home/jetson/ros2_ws/install/ua_ibvs_sim/share/ua_ibvs_sim/models && export PYTHONPATH=/home/jetson/ros2_ws/build/ua_ibvs_sim:$PYTHONPATH && python3 scripts/measure_baseline.py
"""
import os
import sys
import time
import subprocess
import csv
import psutil
import signal
from datetime import datetime

import rclpy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image

def run_cmd(cmd, timeout=300, env=None):
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True,
            timeout=timeout, env=env, executable='/bin/bash'
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "TIMEOUT"

def get_gzserver_pid():
    """Find live gzserver/ruby process PID (not defunct)."""
    for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'status']):
        try:
            if proc.info['status'] == psutil.STATUS_ZOMBIE:
                continue
            if proc.info['name'] in ('ruby', 'gzserver', 'ign') or \
               (proc.info['cmdline'] and any('ign gazebo' in ' '.join(proc.info['cmdline']) for _ in [0])):
                return proc.info['pid']
        except:
            pass
    return None

def measure_resources(pid, duration=60, interval=0.5):
    """Measure CPU and memory for a process over duration."""
    cpu_samples = []
    mem_samples = []
    try:
        p = psutil.Process(pid)
        # Prime the cpu_percent
        p.cpu_percent(interval=None)
        start = time.time()
        while time.time() - start < duration:
            try:
                cpu = p.cpu_percent(interval=interval)
                mem = p.memory_info().rss / 1024 / 1024  # MB
                cpu_samples.append(cpu)
                mem_samples.append(mem)
            except psutil.NoSuchProcess:
                break
    except Exception as e:
        print(f"Resource measurement error: {e}")
        pass
    return cpu_samples, mem_samples

class MeasurementContext:
    """Shared rclpy context for all measurements."""
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node('measurement_node')
        self.clock_stamps = []
        self.color_stamps = []
        self.depth_stamps = []
        self._clock_sub = self.node.create_subscription(Clock, '/clock', self._clock_cb, 10)
        self._color_sub = self.node.create_subscription(Image, '/gemini305/color/image_raw', self._color_cb, 10)
        self._depth_sub = self.node.create_subscription(Image, '/gemini305/depth/image_perturbed', self._depth_cb, 10)
    
    def _clock_cb(self, msg):
        self.clock_stamps.append(msg.clock.sec + msg.clock.nanosec * 1e-9)
    
    def _color_cb(self, msg):
        self.color_stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
    
    def _depth_cb(self, msg):
        self.depth_stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
    
    def spin_for(self, duration):
        start = time.time()
        while time.time() - start < duration:
            rclpy.spin_once(self.node, timeout_sec=0.1)
    
    def wait_for_clock(self, timeout=60):
        """Wait for first /clock message and return time to first tick."""
        start = time.time()
        while not self.clock_stamps and time.time() - start < timeout:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        if self.clock_stamps:
            return time.time() - start
        return None
    
    def measure_rtf_and_skew(self, duration=60):
        """Measure RTF from /clock and depth-color skew over duration."""
        self.clock_stamps.clear()
        self.color_stamps.clear()
        self.depth_stamps.clear()
        
        start = time.time()
        while time.time() - start < duration:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        
        # RTF
        rtf = 0
        if len(self.clock_stamps) >= 2:
            sim_elapsed = self.clock_stamps[-1] - self.clock_stamps[0]
            wall_elapsed = time.time() - start
            rtf = sim_elapsed / wall_elapsed if wall_elapsed > 0 else 0
        
        # Skew
        skew_median = 0
        skew_worst = 0
        min_len = min(len(self.color_stamps), len(self.depth_stamps))
        if min_len > 0:
            skews = [abs(self.color_stamps[i] - self.depth_stamps[i]) for i in range(min_len)]
            skews.sort()
            skew_median = skews[len(skews)//2]
            skew_worst = max(skews)
        
        return rtf, skew_median, skew_worst
    
    def activate_bridges(self, duration=3):
        """Spin to activate lazy bridge topics."""
        start = time.time()
        while time.time() - start < duration:
            rclpy.spin_once(self.node, timeout_sec=0.1)
    
    def shutdown(self):
        self.node.destroy_node()
        rclpy.shutdown()

def measure_resources(pid, duration=60, interval=0.5):
    """Measure CPU and memory for a process over duration."""
    cpu_samples = []
    mem_samples = []
    try:
        p = psutil.Process(pid)
        # Prime the cpu_percent
        p.cpu_percent(interval=None)
        start = time.time()
        while time.time() - start < duration:
            try:
                cpu = p.cpu_percent(interval=interval)
                mem = p.memory_info().rss / 1024 / 1024  # MB
                cpu_samples.append(cpu)
                mem_samples.append(mem)
            except psutil.NoSuchProcess:
                break
    except Exception as e:
        print(f"Resource measurement error: {e}")
        pass
    return cpu_samples, mem_samples

def wait_for_clock(ctx, timeout=60):
    """Wait for first /clock message and return time to first tick."""
    return ctx.wait_for_clock(timeout)

def get_clock_rtf_and_skew(ctx, duration=60):
    """Measure RTF from /clock and depth-color skew over duration."""
    return ctx.measure_rtf_and_skew(duration)

def activate_bridges(ctx, duration=5):
    """Spin to activate lazy bridge topics."""
    ctx.activate_bridges(duration)

def get_gzserver_pid():
    """Find live gzserver/ruby process PID (not defunct)."""
    for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'status']):
        try:
            if proc.info['status'] == psutil.STATUS_ZOMBIE:
                continue
            if proc.info['name'] in ('ruby', 'gzserver', 'ign') or \
               (proc.info['cmdline'] and any('ign gazebo' in ' '.join(proc.info['cmdline']) for _ in [0])):
                return proc.info['pid']
        except:
            pass
    return None

def measure_resources(pid, duration=60, interval=0.5):
    """Measure CPU and memory for a process over duration."""
    cpu_samples = []
    mem_samples = []
    try:
        p = psutil.Process(pid)
        # Prime the cpu_percent
        p.cpu_percent(interval=None)
        start = time.time()
        while time.time() - start < duration:
            try:
                cpu = p.cpu_percent(interval=interval)
                mem = p.memory_info().rss / 1024 / 1024  # MB
                cpu_samples.append(cpu)
                mem_samples.append(mem)
            except psutil.NoSuchProcess:
                break
    except Exception as e:
        print(f"Resource measurement error: {e}")
        pass
    return cpu_samples, mem_samples

def kill_gazebo():
    """Kill all gazebo processes."""
    run_cmd("/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/scripts/gz_kill.sh", timeout=30)
    time.sleep(2)
    # Verify
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if proc.info['name'] in ('ruby', 'gzserver') or \
               (proc.info['cmdline'] and 'ign gazebo' in ' '.join(proc.info['cmdline'])):
                proc.kill()
        except:
            pass
    time.sleep(1)

def run_cmd(cmd, timeout=300, env=None):
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True,
            timeout=timeout, env=env, executable='/bin/bash'
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "TIMEOUT"

def main():
    run_id = 0
    results_dir = "/home/jetson/ros2_ws/results/baseline"
    os.makedirs(results_dir, exist_ok=True)
    
    csv_file = os.path.join(results_dir, "baseline_40anchors.csv")
    git_commit = subprocess.run(
        "git rev-parse HEAD", shell=True, capture_output=True, text=True, cwd="/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting"
    ).stdout.strip()[:8]
    
    launch_args = "scene:=bio crop:=harvest harvest_all:=true gui:=false rviz:=false depth_max_skew_s:=0.35"
    
    # Check if CSV exists and has header
    file_exists = os.path.exists(csv_file)
    if not file_exists:
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['run_id', 'anchors', 'time_to_first_tick_s', 'rtf', 
                           'cpu_mean', 'cpu_peak', 'mem_peak_mb', 
                           'skew_median_s', 'skew_worst_s', 'git_commit', 'launch_args'])
    
    for run_num in range(3):
        run_id = run_num + 1
        print(f"\n{'='*60}")
        print(f"BASELINE RUN {run_id}/3")
        print(f"{'='*60}")
        
        kill_gazebo()
        
        env = os.environ.copy()
        env['IGN_GAZEBO_RESOURCE_PATH'] = '/home/jetson/ros2_ws/install/ua_ibvs_sim/share/ua_ibvs_sim/models'
        
        # Start launch
        launch_cmd = (
            f"source /opt/ros/humble/setup.bash && "
            f"cd /home/jetson/ros2_ws && "
            f"source install/setup.bash && "
            f"PYTHONPATH=/home/jetson/ros2_ws/build/ua_ibvs_sim:$PYTHONPATH "
            f"ros2 launch potato_arm_bringup pick_place.launch.py {launch_args}"
        )
        
        print(f"Starting launch...")
        launch_proc = subprocess.Popen(
            launch_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            executable='/bin/bash', env=env, preexec_fn=os.setsid
        )
        
        # Wait for Gazebo + controllers to be fully ready
        print("Waiting for Gazebo + controllers to be ready...")
        time.sleep(55)  # Wait for Gazebo + controller startup to complete
        
        # Create measurement context
        ctx = MeasurementContext()
        
        time_to_tick = wait_for_clock(ctx, timeout=60)
        if time_to_tick is None:
            print("ERROR: Clock never started")
            os.killpg(os.getpgid(launch_proc.pid), signal.SIGTERM)
            kill_gazebo()
            ctx.shutdown()
            continue
        
        print(f"Time to first tick: {time_to_tick:.3f}s")
        
        # Activate bridge topics
        print("Activating bridge topics...")
        activate_bridges(ctx, duration=5)
        time.sleep(3)
        
        # Find gzserver PID (live ruby process running ign gazebo, not defunct)
        gz_pid = get_gzserver_pid()
        if gz_pid:
            print(f"gzserver PID: {gz_pid}")
            # Verify it's the physics process by checking CPU
            try:
                p = psutil.Process(gz_pid)
                test_cpu = p.cpu_percent(interval=0.5)
                print(f"Test CPU: {test_cpu}%")
            except:
                pass
            print("Measuring resources for 60s...")
            cpu_samples, mem_samples = measure_resources(gz_pid, duration=60)
        else:
            print("WARNING: Could not find gzserver PID")
            cpu_samples, mem_samples = [], []
        
        # Measure RTF and skew
        print("Measuring RTF and skew...")
        rtf, skew_median, skew_worst = get_clock_rtf_and_skew(ctx, duration=60)
        
        # Cleanup context
        ctx.shutdown()
        
        cpu_mean = sum(cpu_samples) / len(cpu_samples) if cpu_samples else 0
        cpu_peak = max(cpu_samples) if cpu_samples else 0
        mem_peak = max(mem_samples) if mem_samples else 0
        
        print(f"Run {run_id} Results:")
        print(f"  Time to first tick: {time_to_tick:.3f}s")
        print(f"  RTF: {rtf:.4f}")
        print(f"  CPU mean: {cpu_mean:.1f}%, peak: {cpu_peak:.1f}%")
        print(f"  Memory peak: {mem_peak:.1f} MB")
        print(f"  Skew median: {skew_median*1000:.2f}ms, worst: {skew_worst*1000:.2f}ms")
        
        # Write row
        with open(csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                run_id, 40, f"{time_to_tick:.3f}", f"{rtf:.4f}",
                f"{cpu_mean:.1f}", f"{cpu_peak:.1f}", f"{mem_peak:.1f}",
                f"{skew_median*1000:.2f}", f"{skew_worst*1000:.2f}",
                git_commit, launch_args
            ])
        
        # Kill launch
        try:
            os.killpg(os.getpgid(launch_proc.pid), signal.SIGTERM)
        except:
            pass
        kill_gazebo()
        time.sleep(3)
    
    # Generate summary
    print("\nGenerating summary...")
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    rtf_vals = [float(r['rtf']) for r in rows]
    skew_med_vals = [float(r['skew_median_s']) for r in rows]
    skew_worst_vals = [float(r['skew_worst_s']) for r in rows]
    
    import statistics
    summary = f"""# Baseline Summary: 40 Anchors (12 truss + 28 single)

## Runs: {len(rows)}
## Git Commit: {git_commit}
## Launch Args: {launch_args}

## RTF (Real-Time Factor)
- Mean: {statistics.mean(rtf_vals):.4f}
- Std Dev: {statistics.stdev(rtf_vals) if len(rtf_vals) > 1 else 0:.4f}
- Raw: {', '.join(f'{v:.4f}' for v in rtf_vals)}

## Depth-Color Skew (median)
- Mean: {statistics.mean(skew_med_vals)*1000:.2f} ms
- Std Dev: {statistics.stdev(skew_med_vals) if len(skew_med_vals) > 1 else 0:.2f} ms
- Raw (ms): {', '.join(f'{v*1000:.2f}' for v in skew_med_vals)}

## Depth-Color Skew (worst)
- Mean: {statistics.mean(skew_worst_vals)*1000:.2f} ms
- Std Dev: {statistics.stdev(skew_worst_vals) if len(skew_worst_vals) > 1 else 0:.2f} ms
- Raw (ms): {', '.join(f'{v*1000:.2f}' for v in skew_worst_vals)}

## Baseline RTF for comparison: **{statistics.mean(rtf_vals):.4f}**

Later changes should be compared against this baseline RTF.
"""
    
    summary_file = os.path.join(results_dir, "summary.md")
    with open(summary_file, 'w') as f:
        f.write(summary)
    
    print(summary)
    print(f"\nResults saved to {csv_file}")
    print(f"Summary saved to {summary_file}")

if __name__ == '__main__':
    main()