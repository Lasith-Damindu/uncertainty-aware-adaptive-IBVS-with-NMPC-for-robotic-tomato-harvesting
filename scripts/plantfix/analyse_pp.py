"""pick_place runs before/after step 1: outcome per pick, abort causes,
tracker identity (LOCK / RETIRED / RE-ASSOCIATED, and whether a target the
sequencer chased was retired), the start gate (first approach vs breaking
enabled) and detach events. Usage: analyse_pp.py pp_before pp_after ..."""
import re
import sys


def scan(path):
    L = open(path, errors="replace").read().splitlines()
    picks, cur = [], None
    out = dict(lock=0, retired=0, reassoc=0, retired_ids=set(), reassoc_ids=set(),
               breaking_enabled=None, first_approach_line=None, static_line=None,
               detach_events=[], summary={})
    for i, l in enumerate(L):
        m = re.search(r"=== PICK (\d+): (\S+) ===", l)
        if m:
            cur = dict(pick=int(m.group(1)), target=m.group(2), outcome=None, why=None)
            picks.append(cur)
        if "Coarse PBVS approach" in l and out["first_approach_line"] is None:
            out["first_approach_line"] = i
        if cur and ("Advance failed" in l or "Coarse approach failed" in l
                    or "Grasp verification failed" in l or "Fine approach failed" in l
                    or "View approach failed" in l):
            cur["outcome"] = "FAIL"
            cur["why"] = re.sub(r".*?\]: ", "", l)[:150]
        if cur and re.search(r"picked|PICK SUCCESS|placed", l) and "sequencer:" not in l:
            cur["outcome"] = cur["outcome"] or "OK?"
        m = re.search(r"track (\d+) (LOCK|RETIRED|RE-ASSOCIATED)", l)
        if m:
            k = {"LOCK": "lock", "RETIRED": "retired", "RE-ASSOCIATED": "reassoc"}[m.group(2)]
            out[k] += 1
            if k != "lock":
                out[k + "_ids"].add(m.group(1))
        if "breaking enabled at sim t=" in l and out["breaking_enabled"] is None:
            out["breaking_enabled"] = (i, re.search(r"t=([\d.]+)s", l).group(1))
        if "plant static at sim t=" in l or "plant NOT static" in l:
            out["static_line"] = (i, l.split("]: ")[-1][:90])
        if "Abscission: detach|" in l:
            out["detach_events"].append(l.split("Abscission: ")[-1][:140])
        for key in ("picks_attempted", "picks_succeeded", "contact_aborts", "lost_target_aborts"):
            m = re.search(r'"%s": (\d+)' % key, l)
            if m:
                out["summary"][key] = int(m.group(1))
    out["picks"] = picks
    chased = {p["target"] for p in picks}
    out["chased_and_retired"] = sorted(chased & out["retired_ids"])
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        o = scan(d + "/run.log")
        print("==", d, o["summary"])
        for p in o["picks"]:
            print("   pick %d target %s: %s %s" % (p["pick"], p["target"], p["outcome"], p["why"] or ""))
        gate = ("approach BEFORE breaking enabled" if o["breaking_enabled"] and o["first_approach_line"]
                is not None and o["first_approach_line"] < o["breaking_enabled"][0] else
                "first approach after breaking enabled" if o["breaking_enabled"] else
                "no breaking_enabled line")
        print("   tracker: %d LOCK, %d RETIRED, %d RE-ASSOCIATED; chased targets later retired: %s"
              % (o["lock"], o["retired"], o["reassoc"], o["chased_and_retired"] or "none"))
        print("   gate: %s (static: %s; breaking enabled: %s)" % (gate, o["static_line"], o["breaking_enabled"]))
        print("   detach events: %d %s" % (len(o["detach_events"]), o["detach_events"][:2]))
