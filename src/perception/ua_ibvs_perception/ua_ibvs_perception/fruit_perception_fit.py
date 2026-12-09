#!/usr/bin/env python3
"""Select and fit the ripeness classifier on the TRAINING frames only.

    python3 -m ua_ibvs_perception.fruit_perception_fit <train_run_dir> \
        --leaf-rgb 0.19 0.36 0.13 [--wb none grey leaf] [--lit 1.0 0.5 0.3]

<train_run_dir> is a fruit_bench mode:=train output: trials.csv (truth) and
train_frames/<idx>.npz (the exact frames the estimator saw). Each frame is
segmented once; colour features are computed for every (white balance, lit
fraction) pair; each pair is scored by 5-fold cross-validated accuracy; the
best is refit on all training frames and written as ripeness_model.json with
ripeness_model_selection.json beside it. The test split is never read.
"""
import argparse
import csv
import json
import os

import numpy as np

from ua_ibvs_perception import fruit_perception as P


def make_model(kind, reg, decision, features=P.FEATURES):
    if kind == "ordinal":
        return P.RipenessOrdinal(reg=reg, features=features, decision=decision)
    m = P.RipenessLDA(reg=reg, kind=kind, features=features)
    m.decision = decision
    return m


def cv_predict(X, y, reg, kind, k=5, seed=0, decision="map"):
    folds = np.random.default_rng(seed).permutation(len(y)) % k
    pred = [None] * len(y)
    for i in range(k):
        tr = folds != i
        m = make_model(kind, reg, decision).fit(X[tr], [y[j] for j in np.nonzero(tr)[0]])
        for j in np.nonzero(~tr)[0]:
            pred[j] = m.predict(X[j])[0]
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--leaf-rgb", nargs=3, type=float, required=True)
    ap.add_argument("--wb", nargs="+", default=list(P.WB_MODES))
    ap.add_argument("--lit", nargs="+", type=float, default=[1.0])
    ap.add_argument("--kind", nargs="+", default=["lda", "qda"])
    ap.add_argument("--decision", nargs="+", default=["map"],
                    help="map and/or median (ordinal-aware, minimises E|stage error|)")
    ap.add_argument("--ordinal-reg", type=float, default=1e-2)
    ap.add_argument("--patch-albedo", nargs=3, type=float, default=None,
                    help="albedo of the reference card, for --wb patch")
    ap.add_argument("--gains", nargs="+", default=["no", "yes"])
    ap.add_argument("--reg", type=float, default=1e-3)
    ap.add_argument("--bg-margin", type=float, default=0.05)
    ap.add_argument("--max-step", type=float, default=0.015)
    a = ap.parse_args()

    rows = {int(r["trial"]): r for r in csv.DictReader(open(os.path.join(a.run, "trials.csv")))}
    feats = {(wb, lit): [] for wb in a.wb for lit in a.lit}
    gainf = {(wb, lit): [] for wb in a.wb for lit in a.lit}
    y, light = [], []
    fdir = os.path.join(a.run, "train_frames")
    for fn in sorted(os.listdir(fdir)):
        idx = int(fn.split(".")[0])
        z = np.load(os.path.join(fdir, fn))
        rgb, depth = z["rgb"] / 255.0, z["depth"].astype(float)
        mask = P.segment(depth, a.bg_margin, max_step_m=a.max_step)
        if mask.sum() < 50:
            continue
        box = z["patch_box"] if "patch_box" in z and len(z["patch_box"]) == 4 else None
        patch = (box, a.patch_albedo) if box is not None and a.patch_albedo else None
        row = []
        for wb in a.wb:
            try:
                img, g = P.balance(rgb, mask, depth, wb, a.leaf_rgb, return_gains=True,
                                   patch=patch)
            except LookupError:
                row.append(((wb, None), None))
                continue
            for lit in a.lit:
                f = P.with_gains(P.colour_features(img, mask, lit_fraction=lit), g)
                row.append(((wb, lit), f))
        if any(f is None for _, f in row):
            continue
        for key, f in row:
            feats[key].append(P.feature_vector(f))
            gainf[key].append(P.feature_vector(f, P.FEATURES + P.GAIN_FEATURES))
        y.append(rows[idx]["stage"])
        light.append(rows[idx]["lighting"])
    light = np.array(light)
    scores = {}
    S = list(P.STAGES)
    for (wb, lit) in feats:
        for kind in a.kind:
            for gn in a.gains:
                for dec in a.decision:
                    X = np.array(gainf[(wb, lit)] if gn == "yes" else feats[(wb, lit)])
                    reg = a.ordinal_reg if kind == "ordinal" else a.reg
                    pred = cv_predict(X, y, reg, kind, decision=dec)
                    ok = np.array([p == t for p, t in zip(pred, y)])
                    off = np.array([abs(S.index(p) - S.index(t)) for p, t in zip(pred, y)])
                    scores[(wb, lit, kind, gn, dec)] = dict(
                        cv_accuracy=float(ok.mean()), cv_within_one=float((off <= 1).mean()),
                        cv_mean_abs_stage_err=float(off.mean()),
                        by_lighting={L: float(ok[light == L].mean()) for L in sorted(set(light))})
    best = max(scores, key=lambda k: scores[k]["cv_accuracy"])
    wb, lit, kind, gn, dec = best
    names = P.FEATURES + P.GAIN_FEATURES if gn == "yes" else P.FEATURES
    X = np.array(gainf[(wb, lit)] if gn == "yes" else feats[(wb, lit)])
    model = make_model(kind, a.ordinal_reg if kind == "ordinal" else a.reg, dec,
                       names).fit(X, y)
    out = os.path.join(a.run, "ripeness_model.json")
    open(out, "w").write(model.to_json())
    sel_path = out.replace(".json", "_selection.json")
    sel = json.load(open(sel_path)) if os.path.exists(sel_path) else {}
    sel.update(white_balance=wb, lit_fraction=lit, classifier=kind, gain_features=gn,
               decision=dec, patch_albedo=a.patch_albedo,
               n_train=len(y), selected_by="5-fold CV accuracy on the training split",
               candidates={"%s/%.2f/%s/gains=%s/%s" % k: v for k, v in scores.items()})
    json.dump(sel, open(sel_path, "w"), indent=1)
    for k in sorted(scores, key=lambda k: -scores[k]["cv_accuracy"]):
        print("%-5s lit %.2f %-7s gains=%-3s %-6s CV acc %.3f within1 %.3f  %s"
              % (k[0], k[1], k[2], k[3], k[4], scores[k]["cv_accuracy"],
                 scores[k]["cv_within_one"],
                 {L: round(v, 3) for L, v in scores[k]["by_lighting"].items()}))
    print("selected", best, "->", out)


if __name__ == "__main__":
    main()
