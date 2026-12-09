"""Native Fortress transport test, runnable after colcon builds the plugin.

No ROS graph is involved: StringMsg/Empty go directly to the Gazebo plugin.
Skipped explicitly when the actual runtime or built library is absent.
"""
import os
from pathlib import Path
import signal
import subprocess
import time

import pytest
import yaml

from ua_ibvs_sim import gz_services as gz


def test_late_native_state_subscriber_and_repeated_detach(tmp_path, monkeypatch):
    if gz.GZ_BIN is None:
        pytest.skip('Gazebo Fortress ign/gz runtime unavailable')
    try:
        from ament_index_python.packages import get_package_prefix
        lib = Path(get_package_prefix('harvest_gazebo_plugins')) / 'lib/libharvest_gripper_joint.so'
    except (ImportError, LookupError):
        pytest.skip('build/install harvest_gazebo_plugins before native integration test')
    if not lib.is_file():
        pytest.skip('compiled harvest_gripper_joint library unavailable')
    config_path = Path(__file__).resolve().parents[1] / 'config/fruit_startup.yaml'
    cfg = yaml.safe_load(config_path.read_text())['/**']['ros__parameters']
    # Isolated native partition: never connect tests to a user's live plant.
    monkeypatch.setenv('IGN_PARTITION', 'grip_test_' + str(os.getpid()))
    sdf = tmp_path / 'grip.world'
    sdf.write_text(f'''<sdf version="1.6"><world name="grip_test">
      <gravity>0 0 0</gravity>
      <physics name="p" type="ignored"><max_step_size>0.002</max_step_size></physics>
      <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
      <model name="arm"><static>true</static><link name="jaw"/></model>
      <model name="fruit"><pose>0 0 1 0 0 0</pose><link name="fruit"/>
        <plugin filename="{lib}" name="harvest::GripperJoint">
          <parent_link>fruit</parent_link><child_model>arm</child_model><child_link>jaw</child_link>
          <attach_topic>/grip/test/attach</attach_topic><detach_topic>/grip/test/detach</detach_topic>
          <output_topic>/grip/test/state</output_topic>
          <state_period_wall_s>{cfg['grip_state_period_wall_s']}</state_period_wall_s>
        </plugin></model></world></sdf>''')
    with (tmp_path / 'gazebo.log').open('w') as log:
        proc = subprocess.Popen([gz.GZ_BIN, 'gazebo', '-s', '-r', str(sdf)],
                                stdout=log, stderr=log, start_new_session=True)
        try:
            # Deliberately miss the upstream plugin's one-time initial event.
            time.sleep(2.)
            metrics = {}
            ok, detail = gz.sever_and_confirm('/grip/test/detach', '/grip/test/state',
                timeout_s=cfg['grip_detach_ack_timeout_s'],
                ready_timeout_s=cfg['grip_plugin_ready_timeout_s'],
                retry_period_s=cfg['grip_detach_retry_period_s'], metrics=metrics)
            assert ok, detail + '\n' + (tmp_path / 'gazebo.log').read_text()
            assert metrics['ready_evidence'] == 'received_state'
            # Close/reopen a state subscriber AFTER detach: current detached
            # state must be replayed without any attach/extra detach request.
            second = {}
            ok, detail = gz.sever_and_confirm('/grip/test/detach', '/grip/test/state', metrics=second)
            assert ok, detail
            assert second['detach_requests'] == 0
        finally:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
