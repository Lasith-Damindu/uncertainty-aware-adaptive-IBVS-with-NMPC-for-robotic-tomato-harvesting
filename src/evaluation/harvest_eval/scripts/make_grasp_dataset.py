#!/usr/bin/env python3
"""Turn pipeline_recorder run workbooks into a grasp-outcome training set.

    python3 scripts/make_grasp_dataset.py --runs ~/potato_arm_runs \
        --out results/grasp_dataset.csv

ONE ROW PER GRASP ATTEMPT, pooled across every run found.

WHAT THE LABEL IS, AND WHY IT IS GEOMETRY AND NOT FORCE
=======================================================
`label_enclosed` is 1 when the fruit could physically be between the pads at
the moment the jaws closed, and 0 when it could not:

    enclosed  <=>  offset_lateral_m - fruit_radius_m  <  GRIPPER_HALF_SPAN

GRIPPER_HALF_SPAN = GRIPPER_MAX_OPEN / 2 = 0.030 m
(potato_arm.urdf.xacro; grasp_sequencer.OPEN is the same 0.030 exactly).

It is deliberately NOT derived from the force or slip columns. Those are the
FEATURES -- what a model would have to predict from -- and labelling with them
would make the task circular. The geometry is ground truth from the
simulator's own pose stream, which the real rig does not have; that asymmetry
is the entire reason a model is worth training here.

MEASURED, and it is why this dataset exists: on a real run a fruit sat
0.0398 m off the tool axis with an 0.0113 m radius, so its near edge was
0.0285 m out against a 0.030 m open finger. The close swept the finger through
it and shoved it sideways -- two fruit detached and fell ~1 m -- and every
downstream signal (stage reached `close`, then `retreat`, `lift`, and the
detach-confirm test reported "confirmed") looked exactly like a success.

WHAT `TODO(measure)` MEANS HERE
===============================
pipeline_recorder writes TODO(measure), never 0.0, when tactile_node was not
publishing. Those rows are DROPPED by default rather than imputed: a zero
force and an unmeasured force are different claims, and silently coercing one
to the other is how a model learns to predict the logger's uptime. Pass
--keep-unmeasured to see them.
"""

import argparse
import glob
import math
import os
import sys

TODO = "TODO(measure)"
GRIPPER_HALF_SPAN = 0.030          # potato_arm.urdf.xacro GRIPPER_MAX_OPEN/2

FEATURES = ["peak_left_N", "mean_left_N", "peak_right_N", "mean_right_N",
            "slip_left_m", "slip_right_m", "contact_s",
            "wrist_fx_N", "wrist_fy_N", "wrist_fz_N",
            "wrist_tx_Nm", "wrist_ty_Nm", "wrist_tz_Nm"]
GROUND_TRUTH = ["nearest_fruit", "offset_d_m", "offset_along_m",
                "offset_lateral_m"]


def _num(v):
    if v is None or v == "" or v == TODO:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class _Unreadable(Exception):
    """A workbook that cannot be opened at all. Counted, never fatal."""


def _read_csv_sheet(d, sheet):
    """Rows of `<run_dir>/<sheet>.csv` as dicts. Absent sheet -> no rows."""
    import csv as _csv
    f = os.path.join(d, sheet + ".csv")
    if not os.path.exists(f):
        return []
    try:
        with open(f, newline="") as fh:
            return [r for r in _csv.DictReader(fh)]
    except OSError as exc:
        raise _Unreadable("%s: %s" % (os.path.basename(d), exc))


def read_sheet(path, sheet="grasp_contact"):
    """Rows of one sheet as dicts, from a .xlsx OR from a CSV run directory.

    BOTH FORMS ARE FIRST-CLASS. pipeline_recorder writes one workbook when
    openpyxl is importable and a directory of per-sheet .csv files when it is
    not, and it says so in a WARN. MEASURED: the container this simulator runs
    in has no openpyxl and no network to install it, so EVERY run recorded
    there is a CSV directory. An extractor that reads only .xlsx would report
    "0 rows" against a directory full of the data it was asked for.
    """
    if os.path.isdir(path):
        return _read_csv_sheet(path, sheet)
    try:
        import openpyxl
    except ImportError:
        sys.exit("openpyxl is required to read .xlsx workbooks:\n"
                 "    python3 -m pip install openpyxl\n"
                 "CSV run directories need no extra package -- point --runs "
                 "at the directory that holds them.")
    # A CORRUPT WORKBOOK MUST NOT KILL THE POOL. MEASURED: one file in
    # ~/potato_arm_runs is not a valid zip at all -- a run killed mid-write --
    # and it took the whole extraction down with a BadZipFile traceback.
    # Skipped and counted, so the tally still says how many were unreadable.
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:                             # noqa: BLE001
        raise _Unreadable("%s: %s" % (os.path.basename(path), exc))
    if sheet not in wb.sheetnames:
        return []
    ws = wb[sheet]
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return []
    head = [str(h) if h is not None else "" for h in rows[0]]
    out = []
    for r in rows[1:]:
        if r is None or all(c is None for c in r):
            continue
        out.append(dict(zip(head, r)))
    return out


def fruit_radius(name, anchors):
    """Radius of the named fruit, from the anchor table. None if unknown."""
    if not name:
        return None
    return anchors.get(name)


def load_anchors(path):
    """fruit_NN -> radius_m, from config/fruit_anchors.yaml.

    NO SILENT FALLBACK. Without the radii there is no near-edge margin and
    therefore no label, and an empty dict would produce a CSV of blank labels
    that looks like a dataset. Every failure below says the MEASURED path it
    tried and what it expected to find there.
    """
    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML is required to read the fruit radii:\n"
                 "    python3 -m pip install pyyaml")
    if not os.path.exists(path):
        sys.exit("fruit anchors not found\n"
                 "  TRIED     : %s\n"
                 "  EXPECTED  : ua_ibvs_sim/config/fruit_anchors.yaml, the "
                 "file make_single_plant.py writes\n"
                 "  WHY IT IS NEEDED: label_enclosed is "
                 "offset_lateral_m - fruit_radius_m < %.3f m, and the radius "
                 "comes only from here.\n"
                 "  Pass --anchors to point at it." % (path, GRIPPER_HALF_SPAN))
    d = yaml.safe_load(open(path)) or {}
    out = {}
    for a in d.get("fruit_anchors", []) or []:
        if "name" in a and "radius_m" in a:
            out[a["name"]] = float(a["radius_m"])
    if not out:
        sys.exit("fruit anchors carry no radii\n"
                 "  MEASURED : %s has %d entries under `fruit_anchors`, none "
                 "with both `name` and `radius_m`\n"
                 "  EXPECTED : at least one."
                 % (path, len(d.get("fruit_anchors", []) or [])))
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.expanduser("~/potato_arm_runs"))
    ap.add_argument("--out", default="grasp_dataset.csv")
    ap.add_argument("--anchors", default=os.path.normpath(os.path.join(
        here, "..", "..", "..", "sim", "ua_ibvs_sim", "config",
        "fruit_anchors.yaml")))
    ap.add_argument("--keep-unmeasured", action="store_true")
    args = ap.parse_args()

    anchors = load_anchors(args.anchors)
    books = sorted(glob.glob(os.path.join(args.runs, "*.xlsx"))
                   + [d for d in glob.glob(os.path.join(args.runs, "*"))
                      if os.path.isdir(d)
                      and os.path.exists(os.path.join(d, "run_info.csv"))])
    if not books:
        sys.exit("no runs under %s\n"
                 "  EXPECTED: *.xlsx workbooks, or run directories each "
                 "holding run_info.csv (the CSV fallback pipeline_recorder "
                 "writes when openpyxl is missing)." % args.runs)

    rows, dropped, no_sheet, unreadable = [], 0, 0, []
    for b in books:
        try:
            got = read_sheet(b)
        except _Unreadable as exc:
            unreadable.append(str(exc))
            continue
        if not got:
            no_sheet += 1
            continue
        for g in got:
            feats = {k: _num(g.get(k)) for k in FEATURES}
            if not args.keep_unmeasured and any(v is None for v in feats.values()):
                dropped += 1
                continue
            lat = _num(g.get("offset_lateral_m"))
            r = fruit_radius(g.get("nearest_fruit"), anchors)
            label, margin = None, None
            if lat is not None and r is not None:
                margin = lat - r                       # near edge, off-axis
                label = 1 if margin < GRIPPER_HALF_SPAN else 0
            rec = {"run": os.path.basename(b)}
            for k in GROUND_TRUTH:
                rec[k] = g.get(k)
            rec["fruit_radius_m"] = r
            rec["near_edge_offset_m"] = (round(margin, 6)
                                         if margin is not None else "")
            rec["label_enclosed"] = "" if label is None else label
            for k in FEATURES:
                rec[k] = "" if feats[k] is None else feats[k]
            rows.append(rec)

    import csv
    if not rows:
        print("no grasp_contact rows found.")
        print("  runs scanned      : %d" % len(books))
        print("  without the sheet : %d  (written before Phase 4)" % no_sheet)
        print("  dropped unmeasured: %d" % dropped)
        print("  unreadable        : %d" % len(unreadable))
        for u in unreadable[:5]:
            print("      %s" % u)
        print("\nRun the pipeline with record:=true and tactile_node up, and "
              "let it exit GRACEFULLY -- pipeline_recorder writes on atexit, "
              "which SIGKILL bypasses.")
        return 1
    cols = (["run"] + GROUND_TRUTH
            + ["fruit_radius_m", "near_edge_offset_m", "label_enclosed"]
            + FEATURES)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".",
                exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    pos = sum(1 for r in rows if r["label_enclosed"] == 1)
    neg = sum(1 for r in rows if r["label_enclosed"] == 0)
    unl = len(rows) - pos - neg
    print("==> %s" % args.out)
    print("    %d rows from %d runs (%d had no grasp_contact sheet)"
          % (len(rows), len(books), no_sheet))
    print("    label_enclosed: %d enclosed, %d knock, %d unlabelled"
          % (pos, neg, unl))
    print("    dropped for TODO(measure): %d" % dropped)
    if unreadable:
        print("    unreadable workbooks: %d" % len(unreadable))
        for u in unreadable[:5]:
            print("        %s" % u)
    if pos == 0 or neg == 0:
        print("    WARNING: one class is empty, so this cannot train a "
              "classifier yet. More runs, or more varied ones, are needed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
