#!/usr/bin/env python3
"""E2 gain ablation (P3, report H3), readiness Phase 6. Inside the container,
setup_env.sh sourced:

    python3 scripts/experiments/e2_gain_ablation.py <out_dir> [--n 50] [--jobs 3]

Arms: live | replaced | gated (visual_servo_control.gain_modes, the node's own
apply()), hybrid law, paired trials (common random numbers AND the same burst
per trial seed across arms). EVALUATION SEEDS 2 000 000+.

OUTLIER BURSTS (user decision 2026-10-30, "geometric"). One burst per trial,
onset U[0.5, 2.0] s, duration one of the disturbance programme's occlusion
events (sim_params.yaml occlusion.events durations: 0.5, 1.0, 2.0 s), type
merged blob or leaf edge 50/50, side one of four, all drawn from the trial
seed. The burst replaces the detection by what the detector would report,
from its bounding box (centre = box centre, r = (w + h)/4):
  merged blob  a touching neighbour of the same size on one side: the box
               grows by 2r on that side -> centre moves r toward it, r x 1.5
  leaf edge    a leaf covers a cap of depth r on one side: the box loses r on
               that side -> centre moves r/2 AWAY from the leaf, r x 0.75

THE GAIN CHAIN is the uncertainty node's, per frame and per track, with its
launched tuning (ua_ibvs_perception/config/uncertainty.yaml): Tracker.step on
the frame's detection -> frame_chi2; c_det = the bbox surrogate; c_depth from
the fused range sigma (stereo branch: the spec's per-pixel sigma k Z^2 over
the 0.6 r sampling disk, as masked_depth's standard error; radius branch:
radius_range_sigma); c_temporal from the track's last chi2; aggregate ->
schedule_lambda -> frame_gain. The servo matches by nearest track within one
apparent radius (gain_modes.match) and applies gain_modes.apply; replaced is
still capped by step_frac, as in the node.

H3 criteria (report Table XVIII, unchanged): P95 joint-rate step (per frame,
max per-joint |delta q_dot|, pooled over the arm's frames) at least 30 % lower
than live; drift lateral error and convergence within 10 % of live (relative);
the replaced arm is expected to fail. Primary condition: "drift + noise"
(5 mm/s drift with the noise condition's image noise); "drift 5 mm/s" is
reported beside it.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as ST  # noqa: E402

from ament_index_python.packages import get_package_share_directory  # noqa: E402
from ua_ibvs_perception import depth_fuse as DF  # noqa: E402
from ua_ibvs_perception import track as T  # noqa: E402
from ua_ibvs_perception import uncertainty as U  # noqa: E402
from visual_servo_control import gain_modes as GM  # noqa: E402
from visual_servo_control import kinematic_study as KS  # noqa: E402

#: evaluation seeds; E2_SEED0 overrides ONLY for a plumbing smoke test (tuning seeds)
SEED0 = int(os.environ.get("E2_SEED0", 2_000_000))
ARMS = GM.MODES
KS.CONDITIONS.setdefault("drift + noise", dict(noise=True, R=None, drift=0.005))
CONDS = ("drift + noise", "drift 5 mm/s")
PRIMARY = "drift + noise"


def _sim_params():
    p = os.path.join(get_package_share_directory("ua_ibvs_sim"), "config", "sim_params.yaml")
    return yaml.safe_load(open(p))


def _unc_tune():
    """The uncertainty node's parameters as pick_place launches it: the node's
    declared defaults (UncertaintyNode.TUNE), then uncertainty.yaml, then the
    cultivar radius pick_place passes (the yaml's 0.020 is overridden there)."""
    from ua_ibvs_perception.uncertainty_node import UncertaintyNode
    from visual_servo_core import cultivar
    tune = {name: default for name, default, _cast in UncertaintyNode.TUNE}
    p = os.path.join(get_package_share_directory("ua_ibvs_perception"), "config",
                     "uncertainty.yaml")
    tune.update(yaml.safe_load(open(p))["/**"]["ros__parameters"])
    tune["fruit_radius_m"] = cultivar.fruit_radius_m()
    return tune


DURATIONS = tuple(float(e["duration_s"]) for e in _sim_params()["occlusion"]["events"])
TUNE = _unc_tune()


def burst_for(seed):
    """The trial's burst, from its own stream (does not disturb KS.Trial's)."""
    r = np.random.default_rng([seed, 0xE2])
    return dict(onset=float(r.uniform(0.5, 2.0)), duration=float(r.choice(DURATIONS)),
                kind=str(r.choice(["merged", "leaf"])), side=int(r.integers(4)))


def corrupt_detection(s, kind, side):
    """(u, v, r) the detector reports from the corrupted bounding box."""
    u, v, r = float(s[0]), float(s[1]), float(s[2])
    box = [u - r, v - r, u + r, v + r]        # u_min, v_min, u_max, v_max
    axis, sign = side % 2, (1 if side < 2 else -1)   # side: 0 +u, 1 +v, 2 -u, 3 -v
    lo, hi = axis, axis + 2
    if kind == "merged":
        if sign > 0:
            box[hi] += 2.0 * r
        else:
            box[lo] -= 2.0 * r
    else:                                     # leaf covers a cap of depth r
        if sign > 0:
            box[hi] -= r
        else:
            box[lo] += r
    w, h = box[2] - box[0], box[3] - box[1]
    return np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]), 0.25 * (w + h)]), box


def _box(s):
    u, v, r = s
    return [u - r, v - r, u + r, v + r]


class GainChain:
    """One trial: the burst, the uncertainty node's per-track gains, the servo's match."""

    def __init__(self, mode, seed, prm):
        self.mode, self.prm = mode, prm
        self.b = burst_for(seed)
        self.box = None
        self.tr = T.Tracker()
        self.tr.configure(TUNE["kf_meas_px"], TUNE["kf_meas_r_px"], TUNE["kf_accel_px_s2"],
                          TUNE["miss_tolerance"], c_min=TUNE["kf_conf_floor"],
                          assignment=TUNE["assignment"])
        self.n_burst = self.n_scaled = self.n_held = self.n_nogain = 0

    def corrupt(self, s, t):
        if self.b["onset"] <= t < self.b["onset"] + self.b["duration"]:
            self.n_burst += 1
            s2, self.box = corrupt_detection(s, self.b["kind"], self.b["side"])
            return s2
        self.box = _box(s)
        return s

    def _track_gain(self, t, det, c_det_det, Zd, fx):
        detected = t.misses == 0
        u, v = t.uv
        r_px = t.r
        z_st = sg_st = None
        if detected and Zd >= DF.stereo_depth_floor_m():
            n = max(int(math.pi * (TUNE["depth_disk_frac"] * r_px) ** 2), 1)
            if n >= TUNE["depth_min_px"]:
                z_st = Zd
                sg_st = max(1.2533 * KS.CHOICES["depth_k_quad"] * Zd * Zd / math.sqrt(n), 1e-4)
        sigma_r_px = float(np.sqrt(max(t.sigma_s()[2, 2], 0.0)))
        z_rad = DF.radius_range(r_px, fx, TUNE["fruit_radius_m"])
        sg_rad = DF.radius_range_sigma(r_px, fx, TUNE["fruit_radius_m"], sigma_r_px,
                                       TUNE["fruit_radius_sigma_m"])
        _z, sigma_z, _src, _note = DF.fuse(z_st, sg_st, z_rad, sg_rad)
        c_det = c_det_det if detected else float("nan")
        c_dep = U.c_depth_from_sigma(sigma_z, TUNE["sigma_z_ref_m"])
        c_tmp = U.c_temporal_from_chi2(t.last_chi2)
        c, _used, _n = U.aggregate([c_det, float("nan"), c_dep, c_tmp],
                                   [TUNE["w_detector"], TUNE["w_heatmap"], TUNE["w_depth"],
                                    TUNE["w_temporal"]])
        lam = U.schedule_lambda(c, TUNE["lambda_min"], TUNE["lambda_max"], mode=TUNE["gain_mode"],
                                kappa=TUNE["kappa"], trace_sigma=float(np.trace(t.sigma_s())))
        lam, _ = U.frame_gain(lam, c_det, detected, TUNE["lambda_min"],
                              TUNE["nonfinite_conf_min_gain"])
        return dict(stamp_ns=0, u=u, v=v, lambda_unc=lam, lambda_min=TUNE["lambda_min"],
                    lambda_max=TUNE["lambda_max"], chi2=t.frame_chi2)

    def gain(self, lam_eff, s, Zd, Km, dt_since_last, e_norm, dt):
        # the uncertainty node: its dt clamp, one detection, its confidence
        dtn = 0.0 if dt_since_last is None else dt_since_last
        dtn = min(max(dtn, 1.0 / 60.0), 0.5)
        c_det = U.c_detector_surrogate(*self.box, k=TUNE["surrogate_k"])
        det = (float(s[0]), float(s[1]), float(s[2]))
        self.tr.step([det], dtn, TUNE["d_max_px"], [c_det])
        if self.mode == "live":
            return lam_eff
        gains = [self._track_gain(t, det, c_det, Zd, Km[0, 0]) for t in self.tr.tracks]
        g = GM.match(gains, 0, (s[0], s[1]), s[2])
        lam, _note = GM.apply(self.mode, lam_eff, g)
        if g is None:
            self.n_nogain += 1
        if lam is None:
            self.n_held += 1
            return None
        if lam < lam_eff - 1e-12:
            self.n_scaled += 1
        if self.mode == "replaced" and dt > 1e-6 and e_norm > 1e-6:
            lam = min(lam, self.prm["step_frac"] * s[2] / (e_norm * dt))
        return lam


def _cell(job):
    cond, mode, n = job
    Km, _, _ = KS.intrinsics()
    prm = KS.live_params()
    out = []
    for i in range(n):
        seed = SEED0 + i
        tr = KS.Trial(seed)
        gc = GainChain(mode, seed, prm)
        r = KS.run_closed("hybrid", KS.CONDITIONS[cond], tr, Km, prm,
                          {"corrupt": gc.corrupt, "gain": gc.gain})
        out.append(dict(condition=cond, arm=mode, trial=i, seed=seed,
                        burst_kind=gc.b["kind"], burst_onset_s=gc.b["onset"],
                        burst_duration_s=gc.b["duration"], burst_side=gc.b["side"],
                        burst_frames=gc.n_burst, frames_scaled=gc.n_scaled,
                        frames_held=gc.n_held, frames_no_gain=gc.n_nogain,
                        converged=bool(r["converged"]), t_conv_s=r["t_conv"],
                        lateral_mm=1e3 * r["lateral"], axial_mm=1e3 * r["axial"],
                        ss_px=r["ss"], cmd_sd_rad_s=r["cmd_sd"],
                        rate_step_p95=(float(np.percentile(r["rate_steps"], 95))
                                       if r["rate_steps"] else None),
                        _steps=r["rate_steps"]))
    return out


FIELDS = ("condition", "arm", "trial", "seed", "burst_kind", "burst_onset_s", "burst_duration_s",
          "burst_side", "burst_frames", "frames_scaled", "frames_held", "frames_no_gain",
          "converged", "t_conv_s", "lateral_mm", "axial_mm", "ss_px", "cmd_sd_rad_s",
          "rate_step_p95")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    rev = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", ":/src",
                            ":/scripts/experiments"], capture_output=True,
                           text=True).stdout.strip() != ""
    os.makedirs(a.out, exist_ok=True)
    jobs = [(c, m, a.n) for c in CONDS for m in ARMS]
    with Pool(a.jobs) as pool:
        rows = [r for cell in pool.map(_cell, jobs, chunksize=1) for r in cell]
    with open(os.path.join(a.out, "episodes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    res = {}
    for c in CONDS:
        by = {m: sorted([r for r in rows if r["condition"] == c and r["arm"] == m],
                        key=lambda r: r["seed"]) for m in ARMS}
        cs = {}
        for m, rr in by.items():
            k = sum(r["converged"] for r in rr)
            rate, lo, hi = ST.wilson(k, len(rr))
            steps = np.concatenate([r["_steps"] for r in rr if r["_steps"]])
            lat = np.array([r["lateral_mm"] for r in rr])
            cs[m] = dict(n=len(rr), conv_rate=rate, conv_ci95=[lo, hi],
                         lateral_mm_median=float(np.median(lat)),
                         rate_step_p95_pooled=float(np.percentile(steps, 95)),
                         frames_scaled=int(sum(r["frames_scaled"] for r in rr)),
                         frames_held=int(sum(r["frames_held"] for r in rr)),
                         frames_burst=int(sum(r["burst_frames"] for r in rr)))
        tests = {}
        for m in ("replaced", "gated"):
            tests[m] = dict(
                converged=ST.mcnemar_exact([r["converged"] for r in by["live"]],
                                           [r["converged"] for r in by[m]]),
                lateral_mm=ST.paired_continuous([r["lateral_mm"] for r in by["live"]],
                                                [r["lateral_mm"] for r in by[m]]),
                rate_step_p95=ST.paired_continuous(
                    [r["rate_step_p95"] if r["rate_step_p95"] is not None else np.nan
                     for r in by["live"]],
                    [r["rate_step_p95"] if r["rate_step_p95"] is not None else np.nan
                     for r in by[m]]))
        crit = {}
        live = cs["live"]
        for m in ("replaced", "gated"):
            x = cs[m]
            red = 1.0 - x["rate_step_p95_pooled"] / live["rate_step_p95_pooled"]
            dlat = abs(x["lateral_mm_median"] - live["lateral_mm_median"]) / live["lateral_mm_median"]
            dconv = (abs(x["conv_rate"] - live["conv_rate"]) / live["conv_rate"]
                     if live["conv_rate"] else None)
            crit[m] = dict(p95_step_reduction=red, p95_pass=bool(red >= 0.30),
                           lateral_rel_change=dlat, lateral_pass=bool(dlat <= 0.10),
                           conv_rel_change=dconv,
                           conv_pass=None if dconv is None else bool(dconv <= 0.10))
            crit[m]["all_pass"] = bool(crit[m]["p95_pass"] and crit[m]["lateral_pass"]
                                       and crit[m]["conv_pass"])
        res[c] = dict(arms=cs, paired_vs_live=tests, criteria=crit)
    summary = dict(study="E2 gain ablation (P3, H3)", code_rev=rev, dirty=dirty,
                   seeds="%d..%d" % (SEED0, SEED0 + a.n - 1), n=a.n, primary=PRIMARY,
                   burst_model="geometric (user decision 2026-10-30)",
                   burst_durations_s=DURATIONS, uncertainty_tune=TUNE,
                   choices=KS.CHOICES, live=KS.live_params(), results=res,
                   expected="replaced fails the drift criteria (report IX-D)",
                   model_caveat="rebuilt C1 (E1/C1_reference.md); depth sigma modelled, "
                                "not sampled from pixels")
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    _figure(rows, a.out)
    print(json.dumps({c: res[c]["criteria"] for c in CONDS}, indent=1, default=float))


def _figure(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, f, lab in ((axs[0], "lateral_mm", "lateral landing error (mm)"),
                       (axs[1], "rate_step_p95", "per-trial P95 joint-rate step (rad/s)")):
        data, labels = [], []
        for c in CONDS:
            for m in ARMS:
                v = [r[f] for r in rows if r["condition"] == c and r["arm"] == m
                     and r[f] is not None]
                data.append(v)
                labels.append("%s\n%s" % (m, c))
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel(lab, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "E2_arms.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
