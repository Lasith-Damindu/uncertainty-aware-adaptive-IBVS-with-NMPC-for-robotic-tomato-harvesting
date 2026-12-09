"""Adapt a source-stamped simulator snapshot to the managed-servo wire contract.

Only target_source:=oracle uses this adapter. Pixel features use the same
optical-frame FK and small-angle radius model as the existing visual servo.
"""
import numpy as np
from potato_arm_msgs.msg import PotatoDetection, PotatoDetectionArray

from visual_servo_core import vs_common as V
from .active_perception import Frame


def oracle_frame(batch, q, joint_stamp, camera_k, radius_bounds_mm):
    if batch.get("schema_version") != 1 or batch.get("base_frame") != "base_link":
        raise ValueError("oracle requires schema_version=1 and base_frame=base_link")
    stamp_ns = int(batch["stamp_ns"])
    stamp = stamp_ns * 1e-9
    if stamp_ns < 0 or not np.isfinite(joint_stamp):
        raise ValueError("oracle pose/joint source stamps must be finite and nonnegative")
    R_opt, camera = V.camera_pose(q)
    message = PotatoDetectionArray()
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp_ns, 10**9)
    message.header.frame_id = "base_link"
    meta = dict(schema_version=1, target_source="oracle", stamp=stamp,
                stamp_ns=stamp_ns, base_frame="base_link", depth_stamp=stamp,
                tf_stamp=float(joint_stamp), n_tracks=0, n_candidates=0,
                n_clusters=0, n_accepted=0, tracks=[], detection_track_ids=[],
                r_obs_min_mm=float(radius_bounds_mm[0]),
                r_obs_max_mm=float(radius_bounds_mm[1]))
    targets = {}
    for sample in batch["fruit"]:
        name = sample["id"]
        xyz = np.asarray(sample["xyz_base_m"], dtype=float)
        radius = float(sample["radius_m"])
        if (name in targets or xyz.shape != (3,) or not np.all(np.isfinite(xyz))
                or not np.isfinite(radius) or radius <= 0):
            raise ValueError("invalid/duplicate oracle fruit: %s" % name)
        # A negative BASE z is valid. Visibility is determined in OPTICAL z.
        optical = R_opt.T @ (xyz - camera)
        if optical[2] <= radius:
            continue
        uv = (camera_k @ optical)[:2] / optical[2]
        ru = float(camera_k[0, 0] * radius / optical[2])
        rv = float(camera_k[1, 1] * radius / optical[2])
        detection = PotatoDetection()
        detection.header = message.header
        detection.class_id, detection.class_name, detection.confidence = 3, "tomato", 1.0
        detection.u_center, detection.v_center = map(float, uv)
        detection.u_min, detection.u_max = float(uv[0]-ru), float(uv[0]+ru)
        detection.v_min, detection.v_max = float(uv[1]-rv), float(uv[1]+rv)
        detection.table_frame_valid = True
        detection.table_x_m, detection.table_y_m, detection.table_z_m = map(float, xyz)
        detection.long_axis_m = detection.short_axis_m = 2 * radius
        source_stamp = int(sample["stamp_ns"]) * 1e-9
        target_meta = dict(meta, stamp=source_stamp, depth_stamp=source_stamp)
        targets[name] = dict(detection=detection, metrics=target_meta,
                             radius_m=radius, xyz_camera_m=optical.tolist())
        meta["tracks"].append(dict(id=name, state="ACCEPT", present=True,
                                   r_obs_mm=1000*radius))
        meta["detection_track_ids"].append(name)
        message.detections.append(detection)
    for key in ("n_tracks", "n_candidates", "n_accepted"):
        meta[key] = len(targets)
    return Frame(stamp, len(targets), len(targets), 0, targets), message, meta
