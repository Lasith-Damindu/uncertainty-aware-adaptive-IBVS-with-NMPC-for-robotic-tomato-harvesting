"""Regression coverage for actual ROS messages, camera geometry and source age."""
import numpy as np
import pytest

pytest.importorskip("rclpy")
from rclpy.serialization import serialize_message, deserialize_message
from potato_arm_msgs.msg import PotatoDetectionArray
from visual_servo_core import vs_common as V
from visual_servo_control.active_perception import Policy, configuration
from visual_servo_control.oracle_perception import oracle_frame
from visual_servo_control.perception_frames import sensors_fresh

Q = np.array([0., -2.0995, 2.7322, 1.3708, 0.])
CAMERA_K = np.array([[500., 0., 320.], [0., 510., 180.], [0., 0., 1.]])


def snapshot(q=Q, stamp_ns=1234567890):
    rotation, origin = V.camera_pose(q)
    optical = np.array([[0., 0., .25], [.01, -.01, .28],
                        [-.01, .02, .30], [.02, .01, .32]])
    fruit = [dict(id="fruit_%02d" % i, stamp_ns=stamp_ns,
                  xyz_base_m=(origin+rotation@point).tolist(), radius_m=.02+.001*i)
             for i, point in enumerate(optical)]
    return dict(schema_version=1, base_frame="base_link", stamp_ns=stamp_ns,
                fruit=fruit), optical


@pytest.mark.parametrize("roll", [0., .6, -.5])
def test_four_targets_survive_real_ros_serialization_and_optical_projection(roll):
    q = Q.copy()
    q[4] = roll
    batch, points = snapshot(q)
    frame, message, meta = oracle_frame(batch, q, 1.24, CAMERA_K, (6., 36.))
    decoded = deserialize_message(serialize_message(message), PotatoDetectionArray)
    assert list(frame.targets) == ["fruit_00", "fruit_01", "fruit_02", "fruit_03"]
    assert len(decoded.detections) == meta["n_accepted"] == 4
    assert decoded.header.stamp.sec == 1 and decoded.header.stamp.nanosec == 234567890
    for detection, point, sample in zip(decoded.detections, points, batch["fruit"]):
        expected = [320+500*point[0]/point[2], 180+510*point[1]/point[2]]
        np.testing.assert_allclose([detection.u_center, detection.v_center], expected, atol=2e-5)
        np.testing.assert_allclose(detection.u_max-detection.u_min,
                                   2*500*sample["radius_m"]/point[2], atol=4e-5)
    assert sensors_fresh(meta, 1.25, configuration())[0]
    # A replay must not create a second observation vote or freshen source age.
    policy = Policy(configuration())
    policy.detect(1.)
    assert policy.feed(frame, 1.25, lambda targets: min(targets))
    assert policy.locked == "fruit_00"
    assert not policy.feed(frame, 1.3, lambda targets: min(targets))
    assert not sensors_fresh(meta, 2., configuration())[0]


def test_negative_base_z_is_valid_and_behind_camera_target_is_excluded():
    batch, _ = snapshot()
    batch["fruit"][0]["xyz_base_m"] = [.2991, .1980, -.0377]
    rotation, origin = V.camera_pose(Q)
    batch["fruit"][1]["xyz_base_m"] = (origin-.1*rotation[:, 2]).tolist()
    frame, message, _ = oracle_frame(batch, Q, 1.24, CAMERA_K, (6., 36.))
    assert "fruit_00" in frame.targets and "fruit_01" not in frame.targets
    assert len(message.detections) == 3
    assert frame.targets["fruit_00"]["detection"].table_z_m < 0


def test_oracle_respects_existing_tf_skew_and_post_motion_barrier():
    batch, _ = snapshot()
    _, _, skewed = oracle_frame(batch, Q, 1., CAMERA_K, (6., 36.))
    assert not sensors_fresh(skewed, 1.25, configuration())[0]
    _, _, meta = oracle_frame(batch, Q, 1.24, CAMERA_K, (6., 36.))
    assert not sensors_fresh(meta, 1.25, configuration(), after=1.235)[0]
