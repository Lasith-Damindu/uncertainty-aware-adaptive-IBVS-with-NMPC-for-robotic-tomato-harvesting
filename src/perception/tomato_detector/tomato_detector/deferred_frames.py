"""Bounded newest-frame TF deferral. No ROS calls, threads, waits or sleeps."""
from collections import Counter, deque
from dataclasses import dataclass
import math


@dataclass
class Pending:
    message: object
    stamp: float
    received_wall: float


class DeferredFrames:
    def __init__(self, capacity, max_age, wall_timeout, latest_max_skew):
        if type(capacity) is not int or not 1 <= capacity <= 2:
            raise ValueError("max_pending_images must be 1 or 2")
        if any(not math.isfinite(x) or x <= 0 for x in
               (max_age, wall_timeout, latest_max_skew)):
            raise ValueError("TF age/skew/time budgets must be finite and positive")
        if latest_max_skew > max_age:
            raise ValueError("latest TF skew must not exceed maximum image age")
        self.capacity, self.max_age = capacity, max_age
        self.wall_timeout, self.latest_max_skew = wall_timeout, latest_max_skew
        self.pending = deque()
        self.counts = Counter()
        self.last_now = None
        self.last_processed = -math.inf

    def add(self, message, stamp, wall):
        self.counts["images_received"] += 1
        if self.pending and stamp <= self.pending[-1].stamp:
            self.counts["tf_pending_dropped"] += 1
            return
        if len(self.pending) == self.capacity:
            self.pending.popleft()
            self.counts["tf_pending_dropped"] += 1
        self.pending.append(Pending(message, stamp, wall))

    def poll(self, now, wall, exact, latest):
        """Return (Pending, matrix or None, mode, TF stamp) or None.

        exact/latest are NON-BLOCKING lookups. Prefer the newest frame whose
        exact TF is available. Older frames are superseded, never replayed into
        GateBank out of order. Expired frames may still supply 2-D detections;
        their original stamps survive so controllers reject stale observations.
        """
        if self.last_now is not None and now < self.last_now:
            self.counts["tf_pending_dropped"] += len(self.pending)
            self.pending.clear()
            self.last_processed = -math.inf
        self.last_now = now
        for index in range(len(self.pending) - 1, -1, -1):
            item = self.pending[index]
            if item.stamp <= self.last_processed or item.stamp > now + self.max_age:
                del self.pending[index]
                self.counts["tf_pending_dropped"] += 1
                continue
            matrix = exact(item.message)
            expired = (now - item.stamp >= self.max_age or
                       wall - item.received_wall >= self.wall_timeout)
            mode, tf_stamp = "exact", item.stamp
            if matrix is None:
                if not expired:
                    continue
                self.counts["tf_pending_expired"] += 1
                mode, tf_stamp = "missing", None
                candidate = latest(item.message)
                if candidate is not None:
                    value, stamp = candidate
                    if math.isfinite(stamp) and abs(item.stamp - stamp) <= self.latest_max_skew:
                        matrix, tf_stamp, mode = value, stamp, "fallback_latest"
            # Drop all older frames as well as the frame being processed.
            for _ in range(index + 1):
                self.pending.popleft()
            self.counts["tf_pending_dropped"] += index
            self.last_processed = item.stamp
            self.counts["tf_" + mode] += 1
            return item, matrix, mode, tf_stamp
        return None

    def metrics(self):
        result = {key: self.counts[key] for key in
                  ("images_received", "tf_exact", "tf_fallback_latest", "tf_missing",
                   "tf_pending_dropped", "tf_pending_expired")}
        total = sum(result[k] for k in ("tf_exact", "tf_fallback_latest", "tf_missing"))
        result.update(tf_processed=total, tf_pending=len(self.pending))
        for key in ("tf_exact", "tf_fallback_latest", "tf_missing"):
            result[key + "_percent"] = 100 * result[key] / total if total else None
        return result
