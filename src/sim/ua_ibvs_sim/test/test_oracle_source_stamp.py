"""Oracle snapshots preserve fractional source time and never publish zero."""
import json
from types import SimpleNamespace as NS

from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage

from ua_ibvs_sim.fruit_ground_truth import FruitGroundTruth
from ua_ibvs_sim.link_poses import LinkPoseCache, ORACLE_POSE_TOPICS, POSE_TOPICS


def publisher_fixture():
    published, warnings, subscriptions = [], [], []
    node = NS(get_logger=lambda: NS(warning=warnings.append),
              create_subscription=lambda _, topic, *args: subscriptions.append(topic))
    cache = LinkPoseCache(node, topics=ORACLE_POSE_TOPICS)
    node.poses = cache
    node.pub_oracle = NS(publish=lambda msg: published.append(json.loads(msg.data)))
    node.pub_mk = None
    node.prefix = "fruit_"
    node.base_x = node.base_y = node.base_z = 0.
    node.oracle_labels = {"fruit_%02d" % i: dict(radius_m=.025) for i in range(4)}
    node.labels = {}  # Avoid unrelated legacy text/marker publication.
    node._warned = set(node.oracle_labels)
    node._warned_zero_oracle_stamp = False
    return node, published, warnings, subscriptions


def poses(sec, nanosec):
    message = TFMessage()
    for i in range(4):
        transform = TransformStamped()
        transform.header.stamp.sec, transform.header.stamp.nanosec = sec, nanosec
        transform.child_frame_id = "fruit_%02d" % i
        transform.transform.translation.x = .3+.01*i
        message.transforms.append(transform)
    return message


def test_four_fruit_snapshots_keep_advancing_source_stamps_without_a_receipt_clock():
    node, published, warnings, subscriptions = publisher_fixture()
    assert tuple(subscriptions) == ORACLE_POSE_TOPICS
    assert POSE_TOPICS == ("/sim/link_poses_all", "/sim/link_poses")
    for sec in (0, 1, 2):
        node.poses._on_poses(poses(sec, 234567890))
        FruitGroundTruth._tick(node)
    stamps = [batch["stamp_ns"] for batch in published]
    assert stamps == [234567890, 1234567890, 2234567890]
    assert all(stamp > 0 for stamp in stamps)
    for batch in published:
        assert len(batch["fruit"]) == 4
        assert all(sample["stamp_ns"] == batch["stamp_ns"] for sample in batch["fruit"])
    assert not warnings


def test_zero_stamp_is_warned_once_and_suppressed_then_valid_source_recovers():
    node, published, warnings, _ = publisher_fixture()
    node.poses._on_poses(poses(0, 0))
    FruitGroundTruth._tick(node)
    FruitGroundTruth._tick(node)
    assert not published
    assert len(warnings) == 1 and "stamp_ns=0" in warnings[0]
    node.poses._on_poses(poses(0, 2000000))
    FruitGroundTruth._tick(node)
    assert published[0]["stamp_ns"] == 2000000
