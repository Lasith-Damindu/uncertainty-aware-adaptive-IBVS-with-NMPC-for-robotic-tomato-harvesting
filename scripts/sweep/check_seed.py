#!/usr/bin/env python3
"""Is seed:=0 actually reproducible? Compare two runs of the SAME combination.

WHAT IS AND IS NOT EXPECTED TO MATCH. `seed` selects WHICH ANCHORS GET FRUIT
(fruit_field's own argument description), so what must be bit-identical is the
anchor SELECTION and the spawn POSE derived from it. Trajectories are NOT
compared and must not be: the physics is DART, the world runs far below real
time, and the per-frame dt is MEASURED at 0.017 .. 0.500 s (the development notes), so two
runs diverge dynamically while still having been set up identically. Claiming
"reproducible" on a trajectory comparison here would be claiming something this
machine cannot deliver.

    check_seed.py <runA>/launch.log <runB>/launch.log
"""
import re
import sys


def crop(path):
    """[(fruit, anchor, x, y, z, r)] exactly as fruit_field reported hanging it."""
    out = []
    for m in re.finditer(
            r"hung (\S+) on (\S+) at world \((-?[\d.]+), (-?[\d.]+), "
            r"(-?[\d.]+)\), r=([\d.]+)", open(path, errors="replace").read()):
        out.append((m.group(1), m.group(2)) + tuple(m.group(i) for i in (3, 4, 5, 6)))
    return out


def main():
    a, b = crop(sys.argv[1]), crop(sys.argv[2])
    print("run A: %d fruit hung" % len(a))
    print("run B: %d fruit hung" % len(b))
    if not a or not b:
        print("VERDICT: INCONCLUSIVE - one run hung no fruit")
        return 2
    if a == b:
        print("VERDICT: REPRODUCIBLE - all %d (fruit, anchor, x, y, z, r) "
              "tuples identical" % len(a))
        return 0
    print("VERDICT: NOT REPRODUCIBLE")
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            print("  [%d] A=%s\n      B=%s" % (i, x, y))
    if len(a) != len(b):
        print("  counts differ: %d vs %d" % (len(a), len(b)))
    return 1


if __name__ == "__main__":
    sys.exit(main())
