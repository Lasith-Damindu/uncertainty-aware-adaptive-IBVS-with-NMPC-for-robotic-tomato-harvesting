#!/usr/bin/env python3
"""Bounded, exact-stamp join of existing detections and detector metrics."""
from collections import OrderedDict, deque
import math
import threading

from .active_perception import Frame


def stamp_ns(stamp):
    return int(stamp.sec) * 1000000000 + int(stamp.nanosec)


class FrameInbox:
    def __init__(self, capacity=32):
        self.capacity = capacity
        self.detections, self.metrics = OrderedDict(), OrderedDict()
        self.ready = deque(maxlen=capacity)
        self.lock = threading.Lock()

    def add(self, message=None, metrics=None):
        with self.lock:
            if message is not None:
                key = stamp_ns(message.header.stamp)
                self.detections[key] = message
            else:
                if metrics is None or metrics.get("schema_version") != 1:
                    return
                key = metrics["stamp_ns"]
                self.metrics[key] = metrics
            if key in self.detections and key in self.metrics:
                msg, meta = self.detections.pop(key), self.metrics.pop(key)
                ids = meta.get("detection_track_ids", [])
                if len(ids) == len(msg.detections) and len(set(ids)) == len(ids):
                    present = {t["id"] for t in meta["tracks"]
                               if t["state"] == "ACCEPT" and t.get("present")}
                    if set(ids) <= present:
                        targets = {tid: {"detection": det, "metrics": meta}
                                   for tid, det in zip(ids, msg.detections)}
                        self.ready.append((Frame(key * 1e-9, meta["n_tracks"],
                                                 meta["n_candidates"], meta["n_clusters"],
                                                 targets), msg, meta))
            for cache in (self.detections, self.metrics):
                while len(cache) > self.capacity:
                    cache.popitem(last=False)

    def drain(self):
        with self.lock:
            items = sorted(self.ready, key=lambda row: row[0].stamp)
            self.ready.clear()
            return items

def sensors_fresh(meta, now, c, after=-math.inf):
    image = meta.get("stamp")
    if image is None:
        return False, "stale image: no stamp"
    if not isinstance(image, (int, float)) or not math.isfinite(image):
        return False, "stale image: stamp not a finite number (%s)" % type(image).__name__
    if image <= after or not 0 <= now-image <= c.search_data_max_age_s:
        return False, "stale image"
    for key, skew in (("depth_stamp", c.search_depth_max_skew_s),
                      ("tf_stamp", c.search_tf_max_skew_s)):
        t = meta.get(key)
        if t is None:
            return False, "stale %s: no stamp" % key
        if not isinstance(t, (int, float)) or not math.isfinite(t):
            return False, "stale %s: stamp not a finite number (%s)" % (key, type(t).__name__)
        if t <= after or abs(image-t) > skew or not 0 <= now-t <= c.search_data_max_age_s:
            return False, "stale %s (image=%s sample=%s max_skew=%s)" % (key, image, t, skew)
    if meta.get("base_frame") != "base_link":
        return False, "detector base frame must be base_link"
    return True, "ok"
