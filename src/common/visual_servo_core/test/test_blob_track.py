"""Tracker cases. Run standalone:

    python3 src/common/visual_servo_core/test/test_blob_track.py

Covers the acceptance criterion "no target jumped warning under normal IBVS
motion", and the two things the old nearest-centroid rule got wrong: a dropped
frame must not lose the track, and a second fruit must not steal it.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from visual_servo_core import blob_track as T          # noqa: E402

DT = 1.0 / 6.0            # the camera actually runs at 6 Hz
D_MAX = 140.0


def run(steps, tracker=None, d_max=D_MAX):
    tk = tracker or T.Tracker(miss_tolerance=3)
    log = []
    for dets in steps:
        log.append(tk.step(dets, DT, d_max))
    return tk, log


def main():
    bad = 0

    print("1. a fruit moving under normal servo motion keeps ONE id")
    # 20 px/frame is a brisk but ordinary approach: at 6 Hz that is 120 px/s.
    steps = [[(100.0 + 20 * k, 180.0 + 5 * k, 20.0 + 0.4 * k)]
             for k in range(12)]
    tk, log = run(steps)
    acquired = [a for a, _l, _f in log for a in a]
    lost = [x for _a, l, _f in log for x in l]
    fails = [f for _a, _l, fs in log for f in fs]
    ok = len(acquired) == 1 and not lost and not fails
    bad += 0 if ok else 1
    print("   acquired=%s lost=%s assoc_failures=%d   %s"
          % (acquired, lost, len(fails), "ok" if ok else "*** FAIL ***"))

    print("\n2. a dropped frame is coasted, not lost")
    steps = [[(100.0, 180.0, 20.0)], [(120.0, 185.0, 20.4)],
             [],                                   # dropped frame
             [(160.0, 195.0, 21.2)]]
    tk, log = run(steps)
    lost = [x for _a, l, _f in log for x in l]
    ok = not lost and len(tk.tracks) == 1 and tk.tracks[0].id == 0
    bad += 0 if ok else 1
    print("   lost=%s surviving=%s   %s"
          % (lost, [t.id for t in tk.tracks], "ok" if ok else "*** FAIL ***"))

    print("\n3. a track is dropped only after miss_tolerance frames")
    steps = [[(100.0, 180.0, 20.0)]] + [[]] * 5
    tk, log = run(steps)
    lost_at = next((i for i, (_a, l, _f) in enumerate(log) if l), None)
    ok = lost_at == 4          # 1 good frame + misses 1,2,3 tolerated, 4th not
    bad += 0 if ok else 1
    print("   lost at frame %s (want 4)   %s"
          % (lost_at, "ok" if ok else "*** FAIL ***"))

    print("\n4. a second fruit does not steal the first one's id")
    steps = []
    for k in range(8):
        steps.append([(100.0 + 10 * k, 180.0, 20.0),
                      (300.0 - 10 * k, 182.0, 19.0)])
    tk, log = run(steps)
    ids = sorted(t.id for t in tk.tracks)
    fails = [f for _a, _l, fs in log for f in fs]
    ok = ids == [0, 1] and not fails
    bad += 0 if ok else 1
    print("   ids=%s assoc_failures=%d   %s"
          % (ids, len(fails), "ok" if ok else "*** FAIL ***"))

    print("\n5. a genuine teleport IS rejected by the gate")
    steps = [[(100.0, 180.0, 20.0)]] * 4 + [[(600.0, 40.0, 20.0)]]
    tk, log = run(steps)
    fails = [f for _a, _l, fs in log for f in fs]
    acquired = [a for a, _l, _f in log for a in a]
    ok = len(fails) == 1 and len(acquired) == 2      # rejected, then new track
    bad += 0 if ok else 1
    if fails:
        tid, d, dmax, chi2 = fails[0]
        print("   track %d d=%.1f d_max=%.1f chi2=%.1f   %s"
              % (tid, d, dmax, chi2, "ok" if ok else "*** FAIL ***"))
    else:
        print("   *** FAIL *** teleport was accepted")

    print("\n6. the filter's prediction leads a constant-velocity target")
    tk = T.Tracker()
    for k in range(6):
        tk.step([(100.0 + 20 * k, 180.0, 20.0)], DT, D_MAX)
    t = tk.tracks[0]
    t.predict(DT)
    ok = abs(t.uv[0] - (100.0 + 20 * 6)) < 4.0
    bad += 0 if ok else 1
    print("   predicted u=%.1f, truth %.1f   %s"
          % (t.uv[0], 100.0 + 20 * 6, "ok" if ok else "*** FAIL ***"))

    print("\n%s" % ("ALL PASS" if bad == 0 else "%d FAILURE(S)" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
