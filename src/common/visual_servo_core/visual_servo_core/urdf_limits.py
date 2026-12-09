"""Joint limits read from the arm's xacro: the one source for every hard limit.

The URDF limits are themselves generated from the firmware's servo tick ranges
(potato_arm_description/scripts/urdf_limits_from_ticks.py) and written into
potato_arm.urdf.xacro by hand. Before readiness T1.6 they were then copied a
second and third time, into vs_common.URDF_LIMITS and approach_pose.JOINT_LIMITS
(Report_results/T0/defects_confirmed.md #11d). Both now read them from here.

Only what the <limit> tags need is resolved: numeric `${...}` expressions over
the file's own <xacro:property> values and PI. Anything else raises, so a limit
written in a form this cannot read fails loudly instead of being guessed.
At runtime nodes may still read the EXPANDED robot_description through
joint_spec.parse_urdf_limits; test_urdf_limits checks the two agree.
"""
import math
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

XACRO = ("potato_arm_description", "urdf/potato_arm.urdf.xacro")
_EXPR = re.compile(r"\$\{([^}]*)\}")
_ARG = re.compile(r"\$\(arg ([A-Za-z0-9_]+)\)")
_NS = "{http://www.ros.org/wiki/xacro}"


def xacro_path():
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(get_package_share_directory(XACRO[0]), XACRO[1])
        if os.path.isfile(p):
            return p
    except Exception:                                   # noqa: BLE001
        pass
    p = Path(__file__).resolve().parents[3] / "sim" / XACRO[0] / XACRO[1]
    if p.is_file():
        return str(p)
    raise FileNotFoundError("cannot find %s/%s installed or in the source tree" % XACRO)


def _value(text, props, args=None):
    """Resolve $(arg x) from the file's <xacro:arg> defaults, then ${expr}."""
    def arg(m):
        if args is None or m.group(1) not in args:
            raise ValueError("$(arg %s) has no default in the xacro" % m.group(1))
        return args[m.group(1)]
    text = _ARG.sub(arg, text)

    def ev(m):
        try:
            return repr(float(eval(m.group(1), {"__builtins__": {}},
                                   dict(props, pi=math.pi, PI=math.pi))))
        except Exception as exc:                        # noqa: BLE001
            raise ValueError("cannot evaluate ${%s} in a joint limit: %s"
                             % (m.group(1), exc))
    return float(_EXPR.sub(ev, text))


def joint_limits(path=None):
    """{joint: {"lower", "upper", "velocity", "effort"}} for every joint with a <limit>."""
    root = ET.parse(path or xacro_path()).getroot()
    args = {a.get("name"): a.get("default") for a in root.iter(_NS + "arg")
            if a.get("default") is not None}
    props = {}
    for p in root.iter(_NS + "property"):
        v = p.get("value")
        if v is None:
            continue
        try:
            props[p.get("name")] = _value(v, props, args)
        except ValueError:
            pass                                        # non-numeric property
    out = {}
    for j in root.iter("joint"):
        lim = j.find("limit")
        if lim is None or j.get("name") is None:
            continue
        try:
            out[j.get("name")] = {k: _value(lim.get(k), props, args)
                                  for k in ("lower", "upper", "velocity", "effort")
                                  if lim.get(k) is not None}
        except ValueError as exc:
            # kept, and raised by bounds() only if that joint is asked for
            out[j.get("name")] = {"error": str(exc)}
    return out


def bounds(names, path=None):
    """[[lower, upper], ...] for `names`, in that order. Missing joints raise."""
    lim = joint_limits(path)
    bad = {n: lim[n]["error"] for n in names if n in lim and "error" in lim[n]}
    if bad:
        raise ValueError("unreadable joint limits: %s" % bad)
    missing = [n for n in names if n not in lim or "lower" not in lim[n]]
    if missing:
        raise KeyError("no <limit lower/upper> for %s in %s" % (missing, path or xacro_path()))
    return [[lim[n]["lower"], lim[n]["upper"]] for n in names]
