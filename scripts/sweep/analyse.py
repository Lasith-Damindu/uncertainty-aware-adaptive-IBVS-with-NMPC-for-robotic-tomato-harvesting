#!/usr/bin/env python3
"""Turn the sweep's raw output into a PASS/FAIL matrix with failure signatures.

A VERDICT HERE NAMES THE MEASUREMENT THAT PRODUCED IT. the development notes: "Every reject
/ failure message prints the MEASURED value and the THRESHOLD compared against.
Never a bare verdict." So a combination does not fail "health check" -- it fails
`controllers: gripper_controller=inactive (expected active)`.
"""
import json
import os
import re
import sys
from collections import Counter, OrderedDict

#: Controllers the potato_arm bring-up spawns, and the state string that means
#: working. the development notes: "A controller's state string is `active`, not `running`."
WANT_CONTROLLERS = ("joint_state_broadcaster", "arm_velocity_controller",
                    "gripper_controller")

#: Topic -> the scenes it must be live on. A topic that is legitimately absent
#: in a configuration is not a failure, and saying which configuration is the
#: only way that stays true when the matrix changes.
MUST_BE_LIVE = OrderedDict([
    ("/clock", "always"),
    ("/joint_states", "always"),
    ("/gemini305/color/image_raw", "always"),
    ("/gemini305/color/camera_info", "always"),
    ("/tomato_detector/detections", "always"),
    ("/sim/link_poses", "always"),
    ("/plant/joint_states", "bio"),
    ("/gemini305/right/image_raw", "stereo"),
    ("/gemini305/stereo/depth/image_raw", "stereo"),
])


#: A FAIL is not one thing. "the world never came up" and "the world came up,
#: ran the pipeline, and hung one fruit fewer than asked" are both failures --
#: they are not the same failure, and a matrix that renders them identically is
#: not usable for deciding what to fix next.
FAIL_CLASSES = (
    ("A-did-not-come-up",
     ("controllers:", "topic ", "tf ", "launch-exited-early", "physics-crash",
      "second-gz-server", "stale-gz-refused", "cm-service", "cm-switch",
      "xacro-failed", "launch-setup-raised", "model-uri-unresolved",
      "no run.json", "sweep-outer-timeout")),
    ("B-node-died", ("node-died",)),
    ("C-crop-short", ("crop:",)),
    ("D-orphans", ("ORPHAN",)),
)


def fail_class(hard):
    """Worst class present among a combination's hard signatures."""
    for name, prefixes in FAIL_CLASSES:
        if any(h.startswith(p) for h in hard for p in prefixes):
            return name
    return "E-other"


def verdict(rec, rundir):
    """(status, [signatures]) for one combination, each naming its evidence."""
    cid = rec["combo_id"]
    combo = rec.get("combo", {})
    scene = combo.get("scene", "?")
    stereo = str(combo.get("resolved_stereo", "False")) == "True"
    sig = []

    if rec.get("runner_rc") == 124:
        return "FAIL", ["sweep-outer-timeout: "
                        + rec.get("sweep_note", "")], \
               ["sweep-outer-timeout"]

    rj = os.path.join(rundir, cid, "run.json")
    if not os.path.exists(rj):
        return ("FAIL",
                ["no run.json: the runner produced nothing (rc=%s)"
                 % rec.get("runner_rc")],
                ["no run.json"])
    r = json.load(open(rj))
    scan = r.get("log_scan", {})

    # ---- 1. did the launch even survive its window
    if r.get("died_early"):
        sig.append("launch-exited-early at t=%(t)ss rc=%(rc)s"
                   % r["died_early"])

    # ---- 2. known signatures from the log
    for h in scan.get("known_hits", []):
        s = h["signature"]
        if s in ("node-died",):            # covered with names below
            continue
        if s == "duplicate-joint-renamed":
            # TRIAGED AND NOT OURS TO FIX. The known-failure list's remedy for
            # this signature is "unique per-fruit joint names", which assumes
            # the colliding name is declared in our SDF. It is not:
            #   * no file under src/ declares name="fixed";
            #   * the literal `fixed` is in BOTH
            #     libignition-gazebo6-detachable-joint-system.so and
            #     libignition-gazebo-physics-system.so, i.e. the engine names
            #     the joint it creates;
            #   * one fruit hosts exactly TWO DetachableJoints (pedicel->plant
            #     and grip->arm, models/tomato_fruit/model.sdf.template), so
            #     two engine-created joints named `fixed` land in one DART
            #     skeleton and the second is renamed `fixed(1)`.
            # It is logged at Msg (informational) level, the two joints remain
            # distinct entities, and both work -- the grip weld's detach is
            # CONFIRMED from the plugin's own state topic and abscission severs
            # the pedicel. Reported, not failed.
            sig.append("UPSTREAM duplicate-joint-renamed: the engine names "
                       "both DetachableJoints `fixed`; informational, not ours")
            continue
        if s == "rsp-description-fetch-stall":
            # It RETRIES and usually recovers; only a run where no
            # controller_manager ever appeared is a failure, and the controller
            # check below is what decides that. Recorded as a WARN either way.
            sig.append("WARN rsp-description-fetch-stall (D-55): %d occurrence(s)"
                       % len(re.findall(
                           r"robot_state_publisher service not available",
                           open(os.path.join(rundir, cid, "launch.log"),
                                errors="replace").read())))
            continue
        sig.append(s)

    # ---- 3. nodes that died under their own power
    for d in scan.get("deaths_own_exit", []):
        m = re.search(r"\[([a-z_0-9]+)-\d+\]: process has died .*exit code (\d+)",
                      d)
        sig.append("node-died %s exit=%s" % (m.group(1), m.group(2)) if m
                   else "node-died " + d[:80])

    # ---- 4. controllers
    probes = r.get("probes", [])
    ctrl = {}
    for p in probes:
        c = p.get("controllers") or {}
        if isinstance(c, dict) and "error" not in c:
            ctrl = c
    if not ctrl:
        errs = [p.get("controllers", {}).get("error") for p in probes]
        sig.append("controllers: no probe got an answer (%s)"
                   % (next((e for e in errs if e), "no probe ran")))
    else:
        for name in WANT_CONTROLLERS:
            st = ctrl.get(name)
            if st != "active":
                sig.append("controllers: %s=%s (expected active)"
                           % (name, st or "ABSENT"))

    # ---- 5. topic liveness, over the union of the probes
    live, present = {}, set()
    for p in probes:
        for t, c in (p.get("topics") or {}).items():
            present.add(t)
            live[t] = max(live.get(t, 0), c.get("n", 0) or 0)
    if probes:
        for t, when in MUST_BE_LIVE.items():
            if when == "bio" and scene != "bio":
                continue
            if when == "stereo" and not stereo:
                continue
            if t not in present:
                sig.append("topic %s ABSENT from the graph" % t)
            elif live[t] == 0:
                sig.append("topic %s present but 0 msgs in any probe window" % t)

    # ---- 6. TF
    tf = {}
    for p in probes:
        tf.update(p.get("tf_lookups") or {})
    for k, v in sorted(tf.items()):
        if v != "ok":
            sig.append("tf %s: %s" % (k, v))

    # ---- 7. the crop actually hung (bio only)
    if scene == "bio":
        txt = open(os.path.join(rundir, cid, "launch.log"),
                   errors="replace").read()
        m = re.findall(r"fruit field: (\d+) of (\d+) requested fruit hung", txt)
        if not m:
            sig.append("crop: fruit_field never reported a hung count")
        else:
            got, want = int(m[-1][0]), int(m[-1][1])
            if got < want:
                sig.append("crop: %d of %d fruit hung (%d lost to unsevered "
                           "welds)" % (got, want, want - got))

    # ---- 7b. things that are NOT failures but must not pass silently.
    # A run can bring everything up correctly and still not do the job, and a
    # bare PASS would hide that. Each of these is reported with its MEASURED
    # count, per the development notes' logging convention.
    txt = open(os.path.join(rundir, cid, "launch.log"),
               errors="replace").read()
    for pat, label in (
        # The bench world welds its fruit into the plant; bringup.launch.py's
        # own docstring says "its fruit cannot be picked". So the sequencer
        # refusing is CORRECT behaviour, not a defect -- but a combination
        # where no grasp can ever happen must say so in the matrix.
        (r"no pickable fruit: every entity matching",
         "BY-DESIGN scene:=bench has no graspable fruit (welded into the "
         "plant); the sequencer refuses and says so"),
        # Perception timing. These are real and worth carrying into the report:
        # the detector is discarding depth because it cannot pair it with an
        # image inside its tolerance.
        (r"no depth frame within [\d.]+ s of the image",
         "WARN detector discarded depth (image/depth pairing outside "
         "tolerance)"),
        (r"TF at image stamp unavailable; using latest",
         "WARN detector used a stale TF (image leads transform)"),
        (r"openpyxl is not installed",
         "WARN recorder fell back to per-sheet CSVs (documented: the "
         "container has no network and no openpyxl)"),
    ):
        n = len(re.findall(pat, txt))
        if n:
            sig.append("%s x%d" % (label, n))

    # The detector prints its own pairing statistics; carry the LAST one
    # verbatim into the matrix rather than re-deriving it. 0% exact across
    # every scene is a systematic offset, not jitter -- see RESULTS.md.
    mp = re.findall(r"depth pairing: ([^|\n]*)", txt)
    if mp:
        sig.append("MEASURED depth pairing: " + mp[-1].strip())

    # ---- 8. cleanliness
    if r.get("post_live_gz"):
        sig.append("ORPHAN gazebo after teardown: %d" % len(r["post_live_gz"]))
    if r.get("post_live_ws"):
        sig.append("ORPHAN workspace nodes after teardown: %d"
                   % len(r["post_live_ws"]))

    hard = [s for s in sig
            if not (s.startswith("WARN") or s.startswith("BY-DESIGN")
                    or s.startswith("MEASURED")
                    or s.startswith("UPSTREAM"))]
    return ("FAIL" if hard else "PASS"), sig, hard


def main():
    rundir = sys.argv[1]
    matrix = json.load(open(sys.argv[2]))
    out = open(sys.argv[3], "w") if len(sys.argv) > 3 else sys.stdout

    recs = []
    resf = os.path.join(rundir, "results.jsonl")
    if os.path.exists(resf):
        for line in open(resf):
            try:
                recs.append(json.loads(line))
            except Exception:                              # noqa: BLE001
                pass
    byid = {r["combo_id"]: r for r in recs}
    allc = matrix["combos"] + matrix["tier2"]

    rows, sigcount = [], Counter()
    failclass = {k: [] for k, _p in FAIL_CLASSES}
    failclass['E-other'] = []
    for c in allc:
        cid = c["combo_id"]
        if cid not in byid:
            rows.append((cid, c, "NOT RUN", []))
            continue
        st, sg, hard = verdict(byid[cid], rundir)
        rows.append((cid, c, st, sg))
        if st == "FAIL":
            failclass[fail_class(hard)].append(cid)
        for s in sg:
            sigcount[re.sub(r"\d+", "N", s)[:110]] += 1

    n_pass = sum(1 for _c, _x, s, _g in rows if s == "PASS")
    n_fail = sum(1 for _c, _x, s, _g in rows if s == "FAIL")
    n_not = sum(1 for _c, _x, s, _g in rows if s == "NOT RUN")

    out.write("# Sweep results\n\n")
    out.write("%d combinations: **%d PASS, %d FAIL, %d not yet run**.\n\n"
              % (len(rows), n_pass, n_fail, n_not))
    out.write("## Failure signatures, by how many combinations they block\n\n")
    out.write("| combos | signature |\n|---|---|\n")
    for s, n in sigcount.most_common():
        out.write("| %d | %s |\n" % (n, s.replace("|", "/")))

    # ---- aggregate the detector's OWN pairing statistic across the matrix.
    # depth_perturb's header already records this as a known issue, measured
    # over "7 of 7 pairs". The sweep gives a far larger population, which is
    # worth handing to whoever does the ordering fix it asks for.
    ex, sk, skews = 0, 0, []
    for cid, _c, _st, sg in rows:
        lg = os.path.join(rundir, cid, "launch.log")
        if not os.path.exists(lg):
            continue
        for m in re.finditer(
                r"depth pairing: (\d+) exact \+ (\d+) skewed of \d+ "
                r"\([\d.]+% exact\), skew median ([\d.]+) s worst ([\d.]+) s",
                open(lg, errors="replace").read()):
            ex += int(m.group(1))
            sk += int(m.group(2))
            skews.append((float(m.group(3)), float(m.group(4))))
    if ex + sk:
        med = sorted(x for x, _y in skews)
        wor = max(y for _x, y in skews)
        out.write("\n## Aggregate: RGB/depth pairing across every combination\n\n")
        out.write("KNOWN ISSUE, confirmed still present, not introduced here -- "
                  "`depth_perturb.py`'s own header records it and says *\"Fix "
                  "the ORDERING, not the queue\"*; its `depth=1` profile "
                  "cannot be deepened because `depth=10` was MEASURED to stall "
                  "Gazebo outright (2 of 2 attempts).\n\n")
        out.write("| quantity | value |\n|---|---|\n")
        out.write("| pairs reported | %d |\n" % (ex + sk))
        out.write("| **exact** (identical stamps) | **%d (%.1f%%)** |\n"
                  % (ex, 100.0 * ex / (ex + sk)))
        out.write("| skewed but inside tolerance | %d |\n" % sk)
        out.write("| median of the per-report medians | %.3f s |\n"
                  % med[len(med) // 2])
        out.write("| worst observed | %.3f s |\n" % wor)
        out.write("\nAt `camera_rate:=12.0` one frame period is 0.083 s, so "
                  "the skew is a whole number of frames, not jitter.\n")

    if n_fail:
        out.write("\n## FAILs grouped by what actually went wrong\n\n")
        out.write("| class | combos | ids |\n|---|---|---|\n")
        for k in sorted(failclass):
            if failclass[k]:
                ids = ", ".join(failclass[k])
                out.write("| %s | %d | %s |\n"
                          % (k, len(failclass[k]),
                             ids if len(ids) < 300 else ids[:300] + " ..."))
        out.write("\n`A` means the run never became a working system. `C` "
                  "means it did -- controllers active, camera live, pipeline "
                  "running -- and hung fewer fruit than were asked for.\n")

    out.write("\n## Per-combination verdict\n\n")
    out.write("| combo | scene | world | crop | h_all | stereo | method | "
              "status | signatures |\n|---|---|---|---|---|---|---|---|---|\n")
    for cid, c, st, sg in rows:
        out.write("| %s | %s | %s | %s | %s | %s | %s | **%s** | %s |\n"
                  % (cid, c.get("scene", "-"),
                     (c.get("resolved_world") or "-").replace(".world", ""),
                     c.get("crop", "-"), c.get("harvest_all", "-"),
                     c.get("resolved_stereo", "-"), c.get("method", "-"), st,
                     "; ".join(sg).replace("|", "/")[:400] or "-"))
    if out is not sys.stdout:
        out.close()
    print("PASS %d  FAIL %d  NOT RUN %d" % (n_pass, n_fail, n_not))


if __name__ == "__main__":
    main()
