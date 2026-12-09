"""Collect dense-scene diagnostics without commanding the arm or changing rates.

Run alongside the requested launch:
  ros2 run ua_ibvs_sim dense_scene_audit --wall-seconds 900 --output dense.json

Wall rates / CPU / RTF are host diagnostics, not comparable harvesting results.
The output includes the power-state precondition instead of assuming it was met.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from visual_servo_core import node_runtime as RT

from . import gz_services


def cpu_snapshot():
    result = {}
    names = ('ign gazebo', 'ignition-gazebo', 'gz sim', 'gz-sim', 'tomato_detector',
             'robot_state_publisher', 'fruit_field', 'grasp_sequencer', 'parameter_bridge')
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            command = (path.parent / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            label = next((name for name in names if name in command), None)
            if label is None:
                continue
            fields = path.read_text().rsplit(')', 1)[1].split()
            # fields starts at process field 3 (state); utime/stime are 14/15.
            result[(path.parent.name, fields[19])] = (label, int(fields[11]) + int(fields[12]))
        except (OSError, ValueError, IndexError):
            continue
    return result


class Audit(Node):
    def __init__(self):
        super().__init__('dense_scene_audit')
        self.counts = Counter()
        self.first, self.last = {}, {}
        self.latest = {}
        self.clock_first = self.clock_last = None
        self.started = time.monotonic()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Clock, '/clock', self.clock, qos_profile_sensor_data)
        self.tf_frames = set()
        self.create_subscription(TFMessage, '/tf', self.tf_sample, qos_profile_sensor_data)
        for topic, kind in (('/gemini305/color/image_raw', Image),
                            ('/gemini305/depth/image_perturbed', Image),
                            ('/joint_states', JointState)):
            self.create_subscription(kind, topic, lambda m, t=topic: self.sample(t, m), qos_profile_sensor_data)
        for topic in ('/fruit_field/startup_metrics_json', '/tomato_detector/metrics_json',
                      '/grasp_sequencer/metrics_json'):
            self.create_subscription(String, topic, lambda m, t=topic: self.status(t, m),
                                     latched if topic.startswith('/fruit_field/') else 10)

    def clock(self, msg):
        stamp = msg.clock.sec + 1e-9 * msg.clock.nanosec
        current = (time.monotonic(), stamp)
        if self.clock_first is None or (self.clock_last and stamp < self.clock_last[1]):
            self.clock_first = current
        self.clock_last = current

    def tf_sample(self, msg):
        if msg.transforms:
            self.sample('/tf', msg.transforms[0])
            self.tf_frames.update((t.header.frame_id, t.child_frame_id) for t in msg.transforms)

    def sample(self, topic, msg):
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        current = (time.monotonic(), stamp)
        self.first.setdefault(topic, current)
        self.last[topic] = current
        self.counts[topic] += 1

    def status(self, topic, msg):
        try:
            data = json.loads(msg.data)
            self.latest[topic] = data.get('performance', data)
        except ValueError:
            self.counts['invalid_status_json'] += 1

    def result(self):
        rates = {}
        for topic, (wall, stamp) in self.last.items():
            first_wall, first_stamp = self.first[topic]
            n = self.counts[topic] - 1
            rates[topic] = dict(samples=n + 1,
                hz_wall=n/(wall-first_wall) if wall > first_wall else None,
                hz_ros=n/(stamp-first_stamp) if stamp > first_stamp else None)
        rtf = None
        if self.clock_last and self.clock_last[0] > self.clock_first[0]:
            rtf = ((self.clock_last[1]-self.clock_first[1]) /
                   (self.clock_last[0]-self.clock_first[0]))
        graph = {topic: dict(publishers=self.count_publishers(topic),
                            subscribers=self.count_subscribers(topic))
                 for topic, _ in self.get_topic_names_and_types()}
        return dict(wall_seconds=time.monotonic()-self.started, rtf_diagnostic=rtf,
                    dynamic_tf_edges=sorted(self.tf_frames),
                    stream_rates=rates, latest_metrics=self.latest, ros_graph=graph,
                    ros_publisher_count=sum(x['publishers'] for x in graph.values()),
                    ros_subscriber_count=sum(x['subscribers'] for x in graph.values()))


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wall-seconds', type=float, default=900.)
    parser.add_argument('--output', default='dense_scene_audit.json')
    parser.add_argument('--power-state-confirmed', action='store_true',
                        help='record only if nvpmodel/jetson_clocks were actually applied')
    options, ros_args = parser.parse_known_args(args)
    if options.wall_seconds <= 0:
        parser.error('--wall-seconds must be positive')
    RT.init(ros_args)
    node = Audit()
    previous, last_sample, cpu = cpu_snapshot(), time.monotonic(), defaultdict(list)
    try:
        while rclpy.ok() and not RT.stopped() and time.monotonic() - node.started < options.wall_seconds:
            rclpy.spin_once(node, timeout_sec=.1)
            now = time.monotonic()
            if now - last_sample >= 1.:
                current = cpu_snapshot()
                totals = Counter()
                for pid, (name, ticks) in current.items():
                    if pid in previous:
                        totals[name] += 100*(ticks-previous[pid][1])/os.sysconf('SC_CLK_TCK')/(now-last_sample)
                for name, percent in totals.items():
                    cpu[name].append(percent)
                previous, last_sample = current, now
    except KeyboardInterrupt:
        pass
    finally:
        result = node.result()
        result.update(power_state_confirmed=options.power_state_confirmed,
                      cpu_percent_one_core={name: dict(mean=sum(xs)/len(xs), max=max(xs), samples=len(xs))
                                            for name, xs in cpu.items()})
        if gz_services.GZ_BIN:
            result['native_grip_topics'] = {}
            for topic in ('/grip/fruit_111/detach', '/grip/fruit_111/state'):
                ok, detail = gz_services._run(['topic', '-i', '-t', topic], timeout_s=5.)
                result['native_grip_topics'][topic] = dict(ok=ok, info=detail,
                    note='Fortress CLI lists publishers only; ROS DDS QoS does not apply')
        Path(options.output).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
