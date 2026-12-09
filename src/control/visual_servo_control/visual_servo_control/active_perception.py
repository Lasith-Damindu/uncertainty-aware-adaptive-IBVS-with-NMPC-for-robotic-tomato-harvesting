"""Perception policy of the existing sequencer; no ROS or motion side effects.

The worker in grasp_sequencer_node owns this policy and executes its states.
Only source-stamped frames advance counters. Search poses are absolute offsets
from a saved reference; execution/settling closes the observation barrier.
"""
from dataclasses import dataclass, field
import math
from pathlib import Path
from types import SimpleNamespace

import yaml


def defaults():
    try:
        from ament_index_python.packages import get_package_share_directory
        path = Path(get_package_share_directory("visual_servo_control"))
    except ImportError:
        path = Path(__file__).resolve().parents[1]
    with (path / "config/active_search.yaml").open() as stream:
        return yaml.safe_load(stream)["/**"]["ros__parameters"]


def configuration(values=None):
    d = defaults()
    if values:
        d.update(values)
    for key, value in d.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(value) or value < 0:
                raise ValueError("%s must be finite and nonnegative" % key)
    positive = ("no_target_frames", "search_observation_frames", "target_loss_frames",
                "max_reacquire_attempts", "final_verify_frames", "max_search_time_s",
                "search_observation_timeout_s", "search_data_max_age_s",
                "search_joint_max_age_s", "search_controller_max_age_s",
                "search_motion_timeout_s", "search_arrive_tol_rad",
                "search_joint_velocity_rad_s", "search_joint_acceleration_rad_s2",
                "search_cartesian_velocity_mps", "search_collision_resolution_rad",
                "search_settle_velocity_rad_s", "search_settle_time_s",
                "target_loss_timeout_s", "final_verify_timeout_s",
                "search_startup_timeout_s", "max_search_cartesian_step_m")
    for key in positive:
        if d[key] <= 0:
            raise ValueError("%s must be positive" % key)
    for key in ("no_target_frames", "search_observation_frames", "target_loss_frames",
                "max_reacquire_attempts", "final_verify_frames", "max_local_search_poses",
                "max_global_search_poses"):
        if isinstance(d[key], bool) or not isinstance(d[key], int):
            raise ValueError("%s must be an integer" % key)
    for key in ("search_motion_velocity_scale", "search_motion_acceleration_scale",
                "reacquire_step_scale"):
        if not 0 < d[key] <= 1:
            raise ValueError("%s must be in (0, 1]" % key)
    for mode in ("local", "global"):
        n = d["max_%s_search_poses" % mode]
        if not 1 <= n <= 9:
            raise ValueError("max_%s_search_poses must be in [1, 9]" % mode)
    if d["max_reacquire_attempts"] > 9:
        raise ValueError("max_reacquire_attempts must be <= 9")
    lo, hi = d["search_workspace_min_m"], d["search_workspace_max_m"]
    if len(lo) != 3 or len(hi) != 3 or any(
            not math.isfinite(a) or not math.isfinite(b) or a >= b
            for a, b in zip(lo, hi)):
        raise ValueError("search workspace requires three finite min < max bounds")
    for mode in ("local", "global"):
        y, z = (d["%s_search_step_%s_m" % (mode, axis)] for axis in ("y", "z"))
        x = d["local_search_step_x_m"] if mode == "local" else 0.0
        if math.sqrt(x*x + 4*y*y + 4*z*z) > d["max_search_cartesian_step_m"]:
            raise ValueError("%s pattern exceeds max_search_cartesian_step_m" % mode)
    if d["reacquire_retreat_m"] > d["max_search_cartesian_step_m"]:
        raise ValueError("reacquire retreat exceeds maximum step")
    if d["active_search_enabled"] and not (d["local_search_enabled"] or
                                          d["global_search_enabled"]):
        raise ValueError("active search needs at least one enabled pattern")
    if d["search_arrive_tol_rad"] >= d["search_tracking_error_rad"]:
        raise ValueError("arrival tolerance must be smaller than tracking-error limit")
    return SimpleNamespace(**d)


def pattern(c, mode):
    """(x,y,z,pitch) offsets in base_link, ALWAYS relative to one saved pose."""
    local = mode != "global_search"
    scale = c.reacquire_step_scale if mode == "reacquire" else 1.0
    x = c.local_search_step_x_m if local else 0.0
    y = c.local_search_step_y_m if local else c.global_search_step_y_m
    z = c.local_search_step_z_m if local else c.global_search_step_z_m
    pitch = c.local_search_pitch_rad if local else 0.0
    signs = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1),
             (1, 1), (-1, 1), (1, -1), (-1, -1)]
    n = (c.max_reacquire_attempts if mode == "reacquire" else
         c.max_local_search_poses if local else c.max_global_search_poses)
    return [(scale*x if i else 0.0, scale*a*y, scale*b*z,
             scale*b*pitch) for i, (a, b) in enumerate(signs[:n])]


@dataclass
class Frame:
    stamp: float
    tracks: int = 0
    candidates: int = 0
    clusters: int = 0
    targets: dict = field(default_factory=dict)
    # Targets contain only present, accepted individuals; geometry/TF/depth
    # validity is a separate requirement at final verification.


class Policy:
    SEARCH = ("local_search", "global_search", "reacquire")

    def __init__(self, config, transition=None):
        self.c = config
        self.state = "init"
        self.transition = transition or (lambda *args: None)
        self.locked = None
        self.locked_seen = None
        self.completed = set()
        self.no_target = self.loss = self.index = self.verify_count = 0
        self.last_stamp = self.barrier = -math.inf
        self.search_started = self.loss_since = self.verify_started = None
        self.observations = 0
        self.observing = True
        self.latest = None
        self.failure = ""
        self.reacquire_attempt = 0

    def go(self, state, reason=""):
        old = self.state
        self.state = state
        if old != state:
            self.transition(old, state, reason)

    def detect(self, now):
        self.locked = None
        self.locked_seen = None
        self.no_target = self.loss = self.index = self.verify_count = 0
        self.reacquire_attempt = 0
        self.loss_since = None
        self.search_started = now
        self.barrier = now
        self.observing = True
        self.go("detect", "fresh observation required")

    def start_search(self, mode, now, reason):
        if not self.c.active_search_enabled:
            self.go("recovery", "active search disabled: " + reason)
            return
        if mode == "local_search" and not self.c.local_search_enabled:
            mode = "global_search"
        if mode == "global_search" and not self.c.global_search_enabled:
            self.go("recovery", "global search disabled: " + reason)
            return
        self.index = self.observations = 0
        self.observing = True
        if self.search_started is None or (mode == "reacquire" and self.state != "reacquire"):
            self.search_started = now
        self.go(mode, reason)

    def begin_view(self):
        self.observing = False
        self.observations = 0

    def settled(self, now):
        self.barrier = max(self.barrier, now)
        self.observations = 0
        self.observing = True

    def next_view(self, now):
        if self.state not in self.SEARCH:
            return None
        if now - self.search_started >= self.c.max_search_time_s:
            self.go("retreat" if self.state == "reacquire" else "recovery",
                    "search time exhausted")
            return None
        poses = pattern(self.c, self.state)
        if self.index >= len(poses):
            if self.state == "local_search":
                self.start_search("global_search", now, "local search exhausted")
            else:
                self.go("retreat" if self.state == "reacquire" else "recovery",
                        "%s exhausted: %d poses checked" % (self.state, self.index))
            return None
        offset = poses[self.index]
        self.index += 1
        if self.state == "reacquire":
            self.reacquire_attempt = self.index
        return offset

    def skipped(self, reason):
        self.failure = reason

    def feed(self, frame, now, choose, verify=lambda target: False):
        if (not self.observing or frame.stamp <= max(self.last_stamp, self.barrier)
                or not 0 <= now - frame.stamp <= self.c.search_data_max_age_s):
            return False
        self.last_stamp = frame.stamp
        self.latest = frame
        self.observations += 1
        targets = {k: v for k, v in frame.targets.items() if k not in self.completed}
        if self.locked in targets:
            self.locked_seen = frame.stamp
        if targets:
            self.no_target = 0
        if self.state in ("detect", "local_search", "global_search"):
            if targets:
                tid = choose(targets)
                if tid is not None:
                    self.locked = tid
                    self.locked_seen = frame.stamp
                    self.go("select_target", "locked track=%s" % tid)
            else:
                self.no_target += 1
                if self.state == "detect" and self.no_target >= self.c.no_target_frames:
                    self.start_search("local_search" if (frame.tracks or frame.candidates
                                                          or frame.clusters)
                                      else "global_search", now,
                                      "tracks=%d candidates=%d clusters=%d eligible_accepted=0 for %d frames" %
                                      (frame.tracks, frame.candidates, frame.clusters, self.no_target))
        elif self.state == "approach":
            if self.locked in targets:
                self.loss = 0
                self.loss_since = None
            else:
                self.loss += 1
                if self.loss_since is None:
                    self.loss_since = now
                if self.loss >= self.c.target_loss_frames:
                    self.start_search("reacquire", now,
                                      "target %s lost for %d frames" % (self.locked, self.loss))
        elif self.state == "reacquire" and self.locked in targets:
            self.loss = 0
            self.loss_since = None
            self.go("approach", "target %s reacquired" % self.locked)
        elif self.state == "final_verify":
            if self.locked in targets and verify(targets[self.locked]):
                self.verify_count += 1
                if self.verify_count >= self.c.final_verify_frames:
                    self.go("grasp", "fresh target confirmed for %d frames" % self.verify_count)
            else:
                self.start_search("reacquire", now, "final verification invalid/lost")
        return True

    def tick(self, now):
        if self.state == "approach":
            since = self.loss_since if self.loss_since is not None else self.last_stamp
            if now - since >= self.c.target_loss_timeout_s:
                self.start_search("reacquire", now, "target-loss timeout")
        elif self.state == "final_verify" and now - self.verify_started >= self.c.final_verify_timeout_s:
            self.start_search("reacquire", now, "final verification timeout")
        elif self.state == "reacquire" and now - self.search_started >= self.c.max_search_time_s:
            self.go("retreat", "reacquisition search deadline exhausted")
        elif self.state in ("detect", "local_search", "global_search"):
            if now - self.search_started >= self.c.max_search_time_s:
                self.go("recovery", "search deadline exhausted (including missing sensor data)")

    def final_verify(self, now):
        self.settled(now)
        self.verify_count = 0
        self.verify_started = now
        self.go("final_verify", "servo stopped; requiring fresh locked-target observations")

    def released(self):
        if self.locked is not None:
            self.completed.add(self.locked)
        self.go("search_next", "release verified; return to observation")
