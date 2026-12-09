"""Run the real spawning/cleanup methods without ROS/Gazebo processes."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest


def field(outcomes, removal=True):
    path = Path(__file__).resolve().parents[1] / 'ua_ibvs_sim/fruit_field.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FruitField')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and
               n.name in ('_spawn_all', '_startup_summary')]
    logs, removed, events, ready = [], [], [], []
    calls = []
    gz = NS(watch_state=lambda _: NS(close=lambda: None), spawn_sdf=lambda *a, **k: (True, ''),
        detach=lambda t: calls.append(('detach', t)) or (True, ''),
        remove_confirmed=lambda w, n, t: (calls.append(('remove', n)) or removed.append(n) or removal, 'tested'))
    namespace = dict(np=np, json=json, String=NS, Bool=NS, gz_services=gz,
        RT=NS(stopped=lambda: False),
        grip_topics=lambda n: {'state': '/grip/'+n+'/state', 'detach': '/grip/'+n+'/detach'})
    fake = ast.ClassDef(name='Field', bases=[], keywords=[], body=methods, decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fake], type_ignores=[])), str(path), 'exec'), namespace)
    node = namespace['Field']()
    node.prefix, node.world, node.plant_model, node.clutter_physics = 'fruit_', 'world', 'plant', 'dynamic'
    node.startup_records, node.spawned = {}, {}
    node.grip_cleanup_timeout = 15.
    node.poses = NS(position=lambda _: (0., 0., 0.))
    node._anchor_frame = lambda _: (np.zeros(3), np.eye(3))
    node._sdf_for = lambda *_: '<sdf/>'
    node._is_clutter = lambda _: False
    node.get_logger = lambda: NS(info=logs.append, error=logs.append)
    node.get_parameter = lambda _: NS(value=len(outcomes))
    node.pub_events = NS(publish=lambda msg: events.append(msg.data))
    node.pub_startup = NS(publish=lambda msg: setattr(node, 'summary', json.loads(msg.data)))
    node.pub_ready = NS(publish=lambda msg: ready.append(msg.data))
    node.pub_oracle_manifest = NS(publish=lambda msg: None)   # _spawn_all publishes it too
    def sever(name, xyz, watch):
        outcome = outcomes[int(name.split('_')[-1])]
        node.startup_records[name].update(outcome=outcome,
            ready_wall_s=None if outcome == 'PLUGIN_READY_TIMEOUT' else 1.)
        return outcome == 'ACTIVE'
    node._sever_grip_weld = sever
    chosen = [dict(name=str(i), link='anchor', offset=[0,0,0], radius_m=.02, mass_kg=.04)
              for i in range(len(outcomes))]
    node._spawn_all(chosen)
    node.calls = calls
    return node, removed, events, ready


def test_a_failed_fruit_is_let_go_by_both_welds_before_it_is_removed():
    """plantfix v_truss_tov_03 / v3_cherry_00: removing a fruit whose grip weld
    was never released (PLUGIN_READY_TIMEOUT) aborted the simulator."""
    node, removed, events, ready = field(['ACTIVE', 'PLUGIN_READY_TIMEOUT'])
    assert node.calls[-3:] == [('detach', '/grip/fruit_01/detach'),
                               ('detach', '/fruit/fruit_01/detach'), ('remove', 'fruit_01')]


@pytest.mark.parametrize('failure', ['PLUGIN_READY_TIMEOUT', 'DETACH_ACK_TIMEOUT', 'DETACH_REJECTED_FAILED'])
def test_hard_failure_removes_fruit_and_never_announces_it_pickable(failure):
    node, removed, events, ready = field(['ACTIVE', failure, 'ACTIVE'])
    assert removed == ['fruit_01']
    assert set(node.spawned) == {'fruit_00', 'fruit_02'}
    assert all('fruit_01' not in e for e in events)
    assert node.summary['active_pickable'] == 2
    assert node.summary['failures'] == {'fruit_01': failure}
    assert ready == [True]  # Failed fruit is confirmed removed.


def test_failed_removal_blocks_scene_readiness_and_reports_unattempted_fruit():
    node, removed, events, ready = field(['DETACH_ACK_TIMEOUT', 'ACTIVE'], removal=False)
    assert not events and not node.spawned
    assert ready == [False]
    assert node.summary['failures'] == {'fruit_00': 'REMOVE_FAILED', 'fruit_01': 'NOT_ATTEMPTED'}


def test_112_fruits_accounted_individually_in_summary():
    node, removed, events, ready = field(['ACTIVE'] * 109 +
        ['PLUGIN_READY_TIMEOUT', 'DETACH_ACK_TIMEOUT', 'DETACH_REJECTED_FAILED'])
    assert node.summary['requested'] == node.summary['successfully_spawned'] == 112
    assert node.summary['plugin_ready'] == 111
    assert node.summary['active_pickable'] == 109
    assert len(node.summary['failures']) == len(removed) == 3
    assert len(events) == 109 and ready == [True]
