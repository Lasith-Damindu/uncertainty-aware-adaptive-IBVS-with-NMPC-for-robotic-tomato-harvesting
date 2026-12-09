"""Actual detector method bodies, with ROS I/O replaced by in-memory sinks."""
import ast
from collections import Counter, deque
import math
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from visual_servo_core import blob_geom as G, blob_gate as BG, blob_split as S
from visual_servo_control.active_perception import Policy, configuration
from visual_servo_control.perception_frames import FrameInbox


def detector():
    path = Path(__file__).resolve().parents[1] / 'tomato_detector/tomato_detector_node.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TomatoDetector')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and
               n.name in ('_process_image', '_radius_px', '_deproject', '_publish_metrics')]
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
             n.name in ('_secs', '_f', 'hsv_from_rgb', '_hsv_from_rgb_py', 'label_blobs', '_label_blobs_py')]
    fake = ast.ClassDef(name='Detector', bases=[], keywords=[], body=methods, decorator_list=[])
    namespace = dict(np=np, math=math, G=G, HAVE_CV2=S.HAVE_CV2, cv2=S.cv2,
        split_blob=S.split_blob, PotatoDetectionArray=lambda: NS(detections=[]),
        PotatoDetection=NS, String=NS, Float64=NS, json=json)
    exec(compile(ast.fix_missing_locations(ast.Module(body=funcs+[fake], type_ignores=[])), str(path), 'exec'), namespace)
    node = namespace['Detector']()
    params_tree = ast.parse((path.parent / 'params.py').read_text())
    assignment = next(n for n in params_tree.body if isinstance(n, ast.Assign) and
                      any(isinstance(t, ast.Name) and t.id == 'PARAMS' for t in n.targets))
    values = eval(compile(ast.Expression(assignment.value), str(path), 'eval'))
    node.cfg = {row[0]: row[1] for row in values}
    node.fruit_d = 2 * node.cfg['fruit_radius_m']
    # Choose a range giving an expected 20 px radius, no gate modifications.
    node.K = np.diag([200., 200., 1.])
    z = 200. * (node.fruit_d / 2) / 20.
    node._ensure_K = lambda *_: node.K
    node._morph = lambda mask, cfg: mask
    node._depth_at = lambda *_: z - node.fruit_d / 2
    node._depth_for = lambda stamp: (None, stamp)
    node.min_px = node.cfg['min_blob_px']
    node._detector_stats = Counter()
    node.bank = BG.GateBank()
    configure = next(n for n in ast.walk(cls) if isinstance(n, ast.Call) and
                     isinstance(n.func, ast.Attribute) and n.func.attr == 'configure')
    eval(compile(ast.Expression(configure), str(path), 'eval'), dict(self=node, c=node.cfg))
    node._log_events = lambda *_: None
    node._say = lambda *_a, **_kw: None
    node.get_logger = lambda: NS(debug=lambda *_: None)
    node._frames, node._accept_hist = 0, deque(maxlen=200)
    node._frame_tf_stamp = 1.
    node._tf_metrics = lambda: dict(node._detector_stats)
    node.base_frame = 'base_link'
    node.pub = NS(publish=lambda msg: setattr(node, 'output', msg))
    node._m = {}
    node._last_summary = math.inf
    node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=0))
    node.metrics_pub = NS(get_subscription_count=lambda: 1,
        publish=lambda msg: setattr(node, 'metadata', json.loads(msg.data)))
    node._publish_debug = lambda *_: None
    return node


def test_unsplittable_blob_stays_rejected_and_wire_status_triggers_local_search():
    node = detector()
    # Thin merged/occluded silhouette: positive excess-area evidence, no
    # separable circular centres or distance-transform markers.
    img = np.zeros((100, 340, 3), dtype=np.uint8)
    img[40:55, 20:270, 0] = 255
    c = configuration()
    policy = Policy(c)
    policy.detect(0.)
    for frame in range(c.no_target_frames):
        t = .1 * (frame + 1)
        stamp = NS(sec=0, nanosec=round(t * 1e9))
        msg = NS(width=340, height=100, encoding='rgb8', data=img.tobytes(),
                 header=NS(stamp=stamp, frame_id='camera'))
        node._process_image(msg, np.eye(4))
        assert not node.output.detections
        assert node.metadata['n_clusters'] == 1
        assert node.metadata['n_candidates'] == 1
        assert node.metadata['n_accepted'] == 0
        inbox = FrameInbox()
        inbox.add(message=node.output)
        inbox.add(metrics=node.metadata)
        joined = inbox.drain()
        assert len(joined) == 1
        policy.feed(joined[0][0], t, min)
    assert policy.state == 'local_search'
    assert node._detector_stats['cluster_split_failures'] == c.no_target_frames

    # A newly accepted individual from GateBank stops the remaining pattern.
    from visual_servo_control.active_perception import Frame
    assert policy.next_view(t) is not None
    policy.settled(t + .1)
    policy.feed(Frame(t + .2, 1, 1, 0, {7: object()}), t + .2, min)
    assert policy.state == 'select_target' and policy.locked == 7


def test_detector_uses_single_executor_and_callback_contains_no_blocking_wait():
    path = Path(__file__).resolve().parents[1] / 'tomato_detector/tomato_detector_node.py'
    tree = ast.parse(path.read_text())
    listener = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and
                isinstance(n.func, ast.Attribute) and n.func.attr == 'TransformListener']
    assert len(listener) == 1
    assert next(k.value.value for k in listener[0].keywords if k.arg == 'spin_thread') is False
    for method in ('_on_image', '_tf_at_stamp', '_process_pending'):
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == method)
        assert not any(isinstance(n, ast.While) for n in ast.walk(fn))
        assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                       and n.func.attr == 'sleep' for n in ast.walk(fn))
