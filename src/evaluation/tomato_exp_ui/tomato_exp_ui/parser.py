"""Turn `pick_place.launch.py`'s stdout into structured events.

Every pattern here matches a log line the EXISTING pipeline already prints
(grasp_sequencer_node, fruit_field) -- this module adds no new logging to the
pipeline itself, it only reads what is already there, which is what "the UI
orchestrates, it doesn't replace control logic" means in practice.
"""
import re
import time
from dataclasses import dataclass, field

RE_REACHABLE = re.compile(
    r"harvest: (\d+) fruit reachable, (\d+) picked so far")
RE_STAGE = re.compile(
    r"sequencer stage: (\w+)(?: \((.*)\))?$")
RE_ATTEMPT_RESULT = re.compile(
    r"sequencer: (\w+) \| (SUCCESS|FAIL) \| (.*)")
# The sequencer visually servos to whatever the detector tracks -- it does
# not pre-commit to a named fruit id before an attempt, only reports which
# one(s) it displaced afterwards (_finish's own "displacements: id=val, ..."
# suffix). The largest displacement is read as the effective target: it is
# the fruit the grasp actually acted on, which is the closest this log gets
# to "current target" without inventing an announcement the pipeline itself
# does not make.
RE_DISPLACEMENT = re.compile(r"(\S+)=([\d.]+)")
RE_HARVEST_DONE = re.compile(
    r"sequencer: HARVEST \| (\d+) picked, (\d+) failed, ([\d.]+) min \(sim\) "
    r"\| (\d+) still reachable")
RE_FIELD_REACH = re.compile(
    r"\[field\] num_fruit (\d+) requested, (\d+) spawned "
    r"\(of (\d+) anchors, (\d+) reachable\)")
RE_BASE_DERIVED = re.compile(
    r"\[scene_geometry\] base_xy_world: DERIVED base=\(([-\d.]+), ([-\d.]+), "
    r"([-\d.]+)\)")
RE_CONTROLLER_ACTIVE = re.compile(
    r"\[spawner_(\w+)\].*Configured and activated")

# Failure signatures worth surfacing distinctly from a bare "ERROR" line, so
# the UI's known-fix retry logic can act on the CATEGORY rather than grep the
# raw text again. Order matters: more specific patterns first.
ERROR_PATTERNS = [
    ("controller_manager_unreachable", re.compile(
        r"Could not contact service /controller_manager")),
    ("fatal", re.compile(r"\[FATAL\]")),
    ("traceback", re.compile(r"Traceback \(most recent call last\)")),
    ("node_died", re.compile(r"process has died")),
    ("gripper_weld_stuck", re.compile(r"could not sever the spawn-time "
                                      r"gripper weld")),
]


@dataclass
class RunState:
    reachable: int = 0
    picked: int = 0
    failed: int = 0
    stage: str = ""
    stage_detail: str = ""
    current_target: str = ""
    controllers_active: list = field(default_factory=list)
    base_pose: tuple = None
    harvest_done: bool = False
    attempt_index: int = 0


class LogParser:
    """Stateful: feed it lines one at a time via `feed`."""

    def __init__(self):
        self.state = RunState()
        self._attempt_start_t = None

    def feed(self, line):
        """Returns a list of (event_type, payload) tuples for this line.

        event_type in: "reachable", "stage", "attempt_result", "harvest_done",
        "field_reach", "base_derived", "controller_active", "error".
        """
        events = []
        s = self.state

        m = RE_BASE_DERIVED.search(line)
        if m:
            s.base_pose = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
            events.append(("base_derived", s.base_pose))

        m = RE_FIELD_REACH.search(line)
        if m:
            requested, spawned, anchors, reachable = (int(x) for x in m.groups())
            events.append(("field_reach", {
                "requested": requested, "spawned": spawned,
                "anchors_total": anchors, "reachable": reachable}))

        m = RE_CONTROLLER_ACTIVE.search(line)
        if m:
            name = m.group(1)
            if name not in s.controllers_active:
                s.controllers_active.append(name)
            events.append(("controller_active", name))

        m = RE_REACHABLE.search(line)
        if m:
            s.reachable, s.picked = int(m.group(1)), int(m.group(2))
            s.attempt_index += 1
            self._attempt_start_t = time.time()
            events.append(("reachable", {"reachable": s.reachable,
                                         "picked": s.picked}))

        m = RE_STAGE.search(line)
        if m:
            s.stage, s.stage_detail = m.group(1), m.group(2) or ""
            events.append(("stage", {"stage": s.stage, "detail": s.stage_detail}))

        m = RE_ATTEMPT_RESULT.search(line)
        if m:
            method, verdict, reason = m.groups()
            if verdict == "FAIL":
                s.failed += 1
            displacements = {}
            if "displacements:" in reason:
                disp_txt = reason.split("displacements:", 1)[1]
                displacements = {k: float(v) for k, v in
                                 RE_DISPLACEMENT.findall(disp_txt)}
            if displacements:
                s.current_target = max(displacements, key=displacements.get)
            t_end = time.time()
            events.append(("attempt_result", {
                "index": s.attempt_index,
                "method": method,
                "verdict": verdict,
                "reason": reason,
                "target": s.current_target,
                "displacements": displacements,
                "t_start_wall": self._attempt_start_t,
                "t_end_wall": t_end,
            }))

        m = RE_HARVEST_DONE.search(line)
        if m:
            s.harvest_done = True
            picked, failed, mins, still = m.groups()
            events.append(("harvest_done", {
                "picked": int(picked), "failed": int(failed),
                "minutes_sim": float(mins), "still_reachable": int(still)}))

        for category, pat in ERROR_PATTERNS:
            if pat.search(line):
                events.append(("error", {"category": category, "line": line}))
                break

        return events
