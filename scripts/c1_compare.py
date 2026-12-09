"""Rebuilt C1 vs the stored Table XI, cell by cell (median lateral / axial, conv %)."""
import sys
from visual_servo_control import kinematic_study as KS

REPORT = {  # (conv %, lateral mm, axial mm, SS px) from Report_results/E1/C1_reference.md
 ("nominal", "closed, hybrid"): (100, 0.9, 1.2, 3.4), ("nominal", "closed, ibvs"): (100, 1.0, 1.1, 3.9),
 ("nominal", "open, stereo"): (100, 0.1, 1.2, None), ("nominal", "open, radius"): (100, 0.1, 1.0, None),
 ("noise", "closed, hybrid"): (100, 0.9, 1.0, 3.6), ("noise", "closed, ibvs"): (100, 0.5, 1.1, 2.2),
 ("noise", "open, stereo"): (100, 1.5, 0.8, None), ("noise", "open, radius"): (100, 1.9, 6.3, None),
 ("small fruit", "closed, hybrid"): (100, 0.9, 1.1, 3.7), ("small fruit", "closed, ibvs"): (100, 7.4, 23.8, 2.0),
 ("small fruit", "open, stereo"): (100, 1.4, 1.4, None), ("small fruit", "open, radius"): (100, 3.9, 31.2, None),
 ("large fruit", "closed, hybrid"): (100, 0.9, 0.9, 3.6), ("large fruit", "closed, ibvs"): (100, 3.9, 12.9, 2.1),
 ("large fruit", "open, stereo"): (100, 1.6, 1.0, None), ("large fruit", "open, radius"): (100, 2.5, 16.1, None),
 ("drift 5 mm/s", "closed, hybrid"): (62, 2.8, 2.5, 5.1), ("drift 5 mm/s", "closed, ibvs"): (28, 3.5, 2.6, 6.0),
 ("drift 5 mm/s", "open, stereo"): (100, 15.0, 10.7, None), ("drift 5 mm/s", "open, radius"): (100, 15.0, 9.8, None),
 ("combined", "closed, hybrid"): (62, 3.2, 1.9, 5.5), ("combined", "closed, ibvs"): (14, 10.0, 23.0, 8.2),
 ("combined", "open, stereo"): (100, 14.8, 9.4, None), ("combined", "open, radius"): (100, 15.2, 31.4, None),
}
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
for k, v in [a.split("=") for a in sys.argv[2:]]:
    KS.CHOICES[k] = v
print("choices", {k: KS.CHOICES.get(k) for k in ("silhouette", "ltm_mode", "drift_plane")}, "n", n)
only = [c for c in ("nominal", "noise", "small fruit", "large fruit", "drift 5 mm/s", "combined")
        if KS.CHOICES.get("only", "") in ("", c)]
for (cond, law), ref in REPORT.items():
    if cond not in only:
        continue
    s = KS.summarise(KS.run_cell(cond, law, n=n))
    lat = s["lateral_mm"][0]
    print("%-13s %-15s conv %3.0f%% (%3d) | lat %5s (%5s) | ax %5s (%5s) | ss %4s (%4s)" % (
        cond, law, 100 * s["conv"], ref[0], "%.1f" % lat if lat is not None else "-", ref[1],
        "%.1f" % s["axial_mm"] if s["axial_mm"] is not None else "-", ref[2],
        "%.1f" % s["ss_px"] if s["ss_px"] is not None else "-", ref[3]))
