#!/usr/bin/env python3
"""Print a TF tree as indented text from view_frames' frames.gv.

`ros2 run tf2_tools view_frames` renders a PDF, which is not readable over a
terminal and needs graphviz installed. This walks the same graph as text.

Usage:  show_tf_chain.py frames.gv [root_frame]
"""
import re, sys
s = open(sys.argv[1]).read()
edges = {}
for m in re.finditer(r'"([^"]+)" -> "([^"]+)"', s):
    edges.setdefault(m.group(1), []).append(m.group(2))
def walk(n, d=0):
    print("  " * d + n)
    for c in sorted(edges.get(n, [])):
        walk(c, d + 1)
walk(sys.argv[2] if len(sys.argv) > 2 else "base_link")
