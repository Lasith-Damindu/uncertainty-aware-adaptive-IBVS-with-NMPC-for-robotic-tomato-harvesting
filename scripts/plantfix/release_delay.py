"""Release time from a knuckle log: after the first sample at the limit, the
first sample from which the knuckle runs at >= W_REL rad/s for N_REL
samples in a row. A severed pedicel's knuckle unwinds at its 3.0 rad/s
joint velocity limit; the ramp itself stays far below (truss p99 < 0.4,
cherry swing spikes single samples to 4.4)."""
import json
import sys

import numpy as np

W_REL, N_REL = 2.5, 5


def release(path, m_lim):
    R = [json.loads(l) for l in open(path)]
    t = np.array([r["sim"] for r in R])
    q = np.array([[r["qx"], r["qy"]] for r in R])
    M = np.array([r["M"] for r in R])
    if not (M >= m_lim).any():
        return None, None
    i0 = int(np.argmax(M >= m_lim))
    w = np.linalg.norm(np.diff(q, axis=0), axis=1) / np.maximum(np.diff(t), 1e-4)
    for k in range(i0, len(w) - N_REL):
        if (w[k:k + N_REL] >= W_REL).all():
            return float(t[i0]), float(t[k])
    return float(t[i0]), None


if __name__ == "__main__":
    for d in sys.argv[1:]:
        j = json.load(open(d + "/settle.json"))
        for b in j.get("bend") or []:
            if b.get("untestable"):
                continue
            cross, rel = release("%s/knuckle_%s.jsonl" % (d, b["fruit"]), j["bend_limit_Nm"])
            print("%-16s %-9s cross=%s release=%s delay=%s" % (
                d, b["fruit"], cross, rel, None if rel is None or cross is None
                else round(rel - cross, 4)))
