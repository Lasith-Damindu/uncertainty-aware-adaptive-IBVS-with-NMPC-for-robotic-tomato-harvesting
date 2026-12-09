"""Parse the abscission node's `detach|...` event strings. ONE parser.

abscission_node_enhanced publishes, on ~/events, for every pedicel break:

  detach|<fruit>|envelope=<F>/<F_lim>N + <M>/<M_lim>Nm + <T>/<T_lim>Nm = <ratio> >= 1.0|
         stretch=<mm>mm|theta=<rad>rad|peak_F=..N|peak_M=..Nm|peak_T=..Nm|t=<s>s[|k=v...]

(_detach and _sim_detached; the second appends the plugin's timing fields).
Every consumer -- the run recorder, grasp_scorer -- parses it HERE, so a format
change breaks one function and its test instead of silently emptying a sheet.
That is exactly what happened before: pipeline_recorder_node carried its own
regex for an older `F=..N >= thr=..N|...|k=..|damping=..` format and dropped
every event as "not a detachment" (readiness T1.3; it also listened on the
wrong topic, defect #7).
"""
import re

#: The node's name, used by the node itself. Its ~/events topic follows from it;
#: consumers subscribe to EVENTS_TOPIC instead of retyping the string (the
#: recorder listened on /abscission_node/events, which nothing published).
NODE_NAME = "abscission_node_enhanced"
EVENTS_TOPIC = "/%s/events" % NODE_NAME

_ENVELOPE = re.compile(
    r"envelope=(?P<F>[-0-9.naninf]+)/(?P<F_lim>[-0-9.naninf]+)N \+ "
    r"(?P<M>[-0-9.naninf]+)/(?P<M_lim>[-0-9.naninf]+)Nm \+ "
    r"(?P<T>[-0-9.naninf]+)/(?P<T_lim>[-0-9.naninf]+)Nm = (?P<ratio>[-0-9.naninf]+)")
_NUM = re.compile(r"^(?P<v>[-+0-9.eE]+|nan|inf|-inf)(?P<unit>[A-Za-z]*)$")

#: the numeric fields every detach event carries, in workbook column order
FIELDS = ("F_N", "F_lim_N", "M_Nm", "M_lim_Nm", "T_Nm", "T_lim_Nm", "ratio",
          "stretch_mm", "theta_rad", "peak_F_N", "peak_M_Nm", "peak_T_Nm", "t_s")


def parse_detach_event(text):
    """dict for a `detach|...` event, or None for any other event (spawn|...)."""
    parts = text.split("|")
    if len(parts) < 3 or parts[0] != "detach":
        return None
    out = {"fruit": parts[1]}
    m = _ENVELOPE.search(parts[2])
    if not m:
        raise ValueError("detach event without a parsable envelope: %r" % parts[2][:120])
    for k in ("F", "F_lim", "M", "M_lim", "T", "T_lim"):
        out[k + ("_N" if k.startswith("F") else "_Nm")] = float(m.group(k))
    out["ratio"] = float(m.group("ratio"))
    for p in parts[3:]:
        if "=" not in p:
            continue
        key, val = p.split("=", 1)
        n = _NUM.match(val)
        if not n:
            out[key] = val
            continue
        v = float(n.group("v"))
        unit = n.group("unit")
        out[{"stretch": "stretch_mm", "theta": "theta_rad", "peak_F": "peak_F_N",
             "peak_M": "peak_M_Nm", "peak_T": "peak_T_Nm", "t": "t_s"}.get(
                 key, key + ("_" + unit if unit else ""))] = v
    missing = [f for f in FIELDS if f not in out]
    if missing:
        raise ValueError("detach event missing %s: %r" % (missing, text[:160]))
    return out
