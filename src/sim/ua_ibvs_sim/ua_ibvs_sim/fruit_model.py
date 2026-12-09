"""Procedural tomato model, Hertz contact and damage thresholds.

ROS-FREE ON PURPOSE. The generator, the contact model and the damage rule are
pure functions of tomato_biophysics.yaml plus a seed, so the unit tests, the
bench sweep and the live damage_monitor all run the SAME code and cannot drift.

WHERE EVERY NUMBER COMES FROM. Nothing physical is written in this file. Each
quantity is read from tomato_biophysics.yaml (ripeness_stages, cultivars,
contact, fruit_handling) or derived from those keys here, with the formula in
the docstring that computes it. Provenance labels (source / DERIVED /
UNVERIFIED) are carried into every FruitSpec so a result can say which of its
inputs were measured.

COLLISION IS A SPHERE, VISUAL AND MASS ARE THE ELLIPSOID (decision FL-1,
docs/fruit_layer/CHANGELOG.md). MEASURED on gz-sim 6.18 / DART: an ellipsoid
collision (radii 32.5, 32.5, 29.0 mm) came to rest tilted 0.29 rad with its
centre at 27.76 mm, i.e. 1.5 mm inside the floor and without the righting
moment a true ellipsoid has. The jaws close on the equator, so a sphere of the
EQUATORIAL radius reproduces the pad contact exactly; the damage model below
uses the true ellipsoid curvatures at that point.
"""
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, asdict

import numpy as np
import yaml

STAGES = ("green", "breaker", "turning", "pink", "light_red", "red")

#: CIE D65 reference white, for CIELAB -> XYZ. A colour-science constant, not
#: a fruit parameter.
_D65 = (0.95047, 1.0, 1.08883)


# --------------------------------------------------------------------- table
def default_biophysics_path():
    """tomato_biophysics.yaml from the installed share, else the source tree."""
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(get_package_share_directory(
            "tomato_plantation_description"), "config", "tomato_biophysics.yaml")
        if os.path.isfile(p):
            return p
    except Exception:                                    # pragma: no cover
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(
        here, "..", "..", "tomato_plantation_description", "config",
        "tomato_biophysics.yaml"))


def load_table(path=None):
    """Load and check the parts of the biophysics table this module reads."""
    with open(path or default_biophysics_path()) as fh:
        t = yaml.safe_load(fh)
    for key in ("ripeness_stages", "cultivars", "contact", "fruit_handling"):
        if key not in t:
            raise KeyError("tomato_biophysics.yaml has no %r section" % key)
    missing = [s for s in STAGES if s not in t["ripeness_stages"]]
    if missing:
        raise KeyError("ripeness_stages lacks %s" % missing)
    return t


# -------------------------------------------------------------------- colour
def lab_to_srgb(L, a, b):
    """CIELAB (D65) -> sRGB in [0,1], gamma-encoded. CIE 15:2004 formulas."""
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    def finv(t):
        return t ** 3 if t ** 3 > 0.008856 else (t - 16.0 / 116.0) / 7.787
    X, Y, Z = (_D65[0] * finv(fx), _D65[1] * finv(fy), _D65[2] * finv(fz))
    lin = np.array([[3.2406, -1.5372, -0.4986],
                    [-0.9689, 1.8758, 0.0415],
                    [0.0557, -0.2040, 1.0570]]) @ np.array([X, Y, Z])
    lin = np.clip(lin, 0.0, 1.0)
    return tuple(float(12.92 * c if c <= 0.0031308
                       else 1.055 * c ** (1 / 2.4) - 0.055) for c in lin)


def srgb_to_lab(rgb):
    """sRGB [0,1] -> CIELAB (D65). Inverse of lab_to_srgb."""
    c = np.asarray(rgb, float)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    X, Y, Z = np.array([[0.4124, 0.3576, 0.1805],
                        [0.2126, 0.7152, 0.0722],
                        [0.0193, 0.1192, 0.9505]]) @ lin

    def f(t):
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16.0 / 116.0
    fx, fy, fz = f(X / _D65[0]), f(Y / _D65[1]), f(Z / _D65[2])
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def stage_lab(table, stage):
    """Mean CIELAB of a stage. DERIVED: a* = C cos h, b* = C sin h from
    lopez_camelo_2004; L* = midpoint of saad_2016's colorimeter range."""
    c = table["fruit_handling"]["colour_cielab"]
    h = math.radians(c["hue_deg_mean"][stage])
    C = c["chroma_mean"][stage]
    L = 0.5 * sum(c["L_range"][stage])
    return (L, C * math.cos(h), C * math.sin(h))


# ------------------------------------------------------------------- gripper
def jaw_clear_span_from_urdf(urdf_xml, joint="gripper", pad_link="left_finger_link"):
    """Clear span between the pad faces at full open. DERIVED from the URDF:
    span = 2 * (upper limit of the finger joint - pad half-thickness along the
    closing axis). The closing axis is the joint's own <axis>."""
    root = ET.fromstring(urdf_xml)
    j = root.find("./joint[@name='%s']" % joint)
    upper = float(j.find("limit").get("upper"))
    axis = [abs(float(v)) for v in j.find("axis").get("xyz").split()]
    k = int(np.argmax(axis))
    box = root.find("./link[@name='%s']/collision/geometry/box" % pad_link)
    size = [float(v) for v in box.get("size").split()]
    return 2.0 * (upper - size[k] / 2.0), size


def pad_width_from_urdf(urdf_xml, joint="gripper", pad_link="left_finger_link"):
    """Narrowest pad dimension in the contact plane. DERIVED: the pad box's
    smaller extent among the two axes perpendicular to the closing axis."""
    _, size = jaw_clear_span_from_urdf(urdf_xml, joint, pad_link)
    root = ET.fromstring(urdf_xml)
    axis = [abs(float(v)) for v in
            root.find("./joint[@name='%s']/axis" % joint).get("xyz").split()]
    k = int(np.argmax(axis))
    return min(s for i, s in enumerate(size) if i != k)


def fits(spec, clear_span_m):
    """Per-fruit scope: its equatorial diameter fits the open jaw."""
    return 2.0 * spec.r_equatorial_m <= clear_span_m


def jaw_span_from_xacro_text(text):
    """Fallback when no expanded URDF is to hand: read GRIPPER_MAX_OPEN and
    the finger box out of potato_arm.urdf.xacro. Same derivation as above,
    with the joint upper limit = GRIPPER_MAX_OPEN/2."""
    m = re.search(r'name="GRIPPER_MAX_OPEN"\s+value="([0-9.]+)"', text)
    b = re.search(r'name="left_finger_link">.*?<collision>.*?<box size="([0-9.]+) ([0-9.]+)',
                  text, re.S)
    return 2.0 * (float(m.group(1)) / 2.0 - float(b.group(2)) / 2.0)


def in_scope(table, cultivar, clear_span_m):
    """Option (c): a variety is in scope when d_eq + fit_sigma*sd fits."""
    cv = table["cultivars"][cultivar]
    k = float(table["fruit_handling"]["scope"]["fit_sigma"])
    if "d_eq_mm" not in cv:
        return False, "no d_eq_mm for %s" % cultivar
    need = (cv["d_eq_mm"] + k * cv.get("d_eq_sd_mm", 0.0)) * 1e-3
    return need <= clear_span_m, ("d_eq %.1f + %.0f*sd %.1f = %.1f mm vs clear span %.1f mm"
                                  % (cv["d_eq_mm"], k, cv.get("d_eq_sd_mm", 0.0),
                                     need * 1e3, clear_span_m * 1e3))


# ---------------------------------------------------------------- generator
@dataclass
class FruitSpec:
    name: str
    cultivar: str
    stage: str
    wet: bool
    pad_material: str
    r_equatorial_m: float
    r_polar_m: float
    mass_kg: float
    inertia_diag: tuple
    E_Pa: float
    nu: float
    mu: float
    rgb: tuple
    lab: tuple
    lobe_count: int = 0
    lobe_amplitude: float = 0.0
    F_crush_N: float = 0.0
    p_bruise_Pa: float = 0.0
    provenance: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


def friction(table, pad_material, wet, stage=None):
    """(mu, provenance). MEASURED values (fruit_handling.friction.measured,
    written by friction_load from the tilting-plane protocol) win when
    use_measured is true: the given stage's mean, or -- stage None, or that
    stage not measured -- the MINIMUM over the measured stages (the planner
    passes no stage, so a misread ripeness cannot raise its mu). Otherwise
    the literature value; wet falls back to dry * wet_factor_prior."""
    fr = table["fruit_handling"]["friction"]
    if pad_material not in fr:
        raise KeyError("no friction entry for pad material %r (have %s)"
                       % (pad_material, sorted(k for k in fr if isinstance(fr[k], dict)
                                               and k != "measured")))
    cond = "wet" if wet else "dry"
    meas = ((fr.get("measured") or {}).get(pad_material) or {}).get(cond) or {}
    if fr.get("use_measured", False) and meas:
        if stage in meas:
            m = meas[stage]
            return float(m["mu"]), "%s %s %s (measured, n=%d, sd %.3f)" % (
                cond, pad_material, stage, int(m["n"]), float(m["sd"]))
        lo = min(meas, key=lambda k: float(meas[k]["mu"]))
        return float(meas[lo]["mu"]), "%s %s (measured, min over stages %s = %s%s)" % (
            cond, pad_material, sorted(meas), lo,
            "" if stage is None else "; %s not measured" % stage)
    dry = fr[pad_material]["dry"]
    if dry is None:
        raise ValueError("friction.%s.dry is null: no verified value; choose "
                         "another pad_material" % pad_material)
    if not wet:
        return float(dry), "dry %s" % pad_material
    w = fr[pad_material]["wet"]
    if w is not None:
        return float(w), "wet %s (measured)" % pad_material
    f = float(fr["wet_factor_prior"])
    return float(dry) * f, "wet = dry %.2f * wet_factor_prior %.2f (UNVERIFIED)" % (dry, f)


#: Tilting-plane measurement CSV (docs/fruit_layer/friction_measurements_template.csv)
FRICTION_CSV_FIELDS = ("date", "operator", "material", "condition", "cultivar", "stage",
                       "fruit_id", "repeat", "slip_angle_deg", "sled_mass_g",
                       "temperature_C", "notes")
FRICTION_MIN_REPEATS = 5
MEASURED_BEGIN = "# BEGIN measured friction (written by fruit_friction_load; do not edit)"
MEASURED_END = "# END measured friction"


def friction_from_csv(rows):
    """{material: {dry|wet: {stage: {mu, sd, n, ci95_low, source}}}} from
    tilting-plane rows: mu = tan(slip angle) per repeat, then the mean per
    (material, condition, stage). Raises on a group with fewer than
    FRICTION_MIN_REPEATS repeats or an angle outside (0, 90) deg."""
    groups = {}
    for i, r in enumerate(rows):
        a = float(r["slip_angle_deg"])
        if not 0.0 < a < 90.0:
            raise ValueError("row %d: slip_angle_deg %.2f outside (0, 90)" % (i + 2, a))
        cond = r["condition"].strip().lower()
        if cond not in ("dry", "wet"):
            raise ValueError("row %d: condition %r is not dry or wet" % (i + 2, cond))
        if r["stage"].strip() not in STAGES:
            raise ValueError("row %d: stage %r not in %s" % (i + 2, r["stage"], STAGES))
        k = (r["material"].strip(), cond, r["stage"].strip())
        groups.setdefault(k, []).append(math.tan(math.radians(a)))
    out = {}
    for (mat, cond, st), mus in sorted(groups.items()):
        n = len(mus)
        if n < FRICTION_MIN_REPEATS:
            raise ValueError("%s %s %s: %d repeats < %d required"
                             % (mat, cond, st, n, FRICTION_MIN_REPEATS))
        mean = sum(mus) / n
        sd = math.sqrt(sum((m - mean) ** 2 for m in mus) / (n - 1))
        # one-sided t(0.975, n-1) lower bound of the mean, for the report
        t = {4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}.get(n - 1, 2.0)
        out.setdefault(mat, {}).setdefault(cond, {})[st] = dict(
            mu=round(mean, 4), sd=round(sd, 4), n=n,
            ci95_low=round(mean - t * sd / math.sqrt(n), 4), source="measured")
    return out


def friction_yaml_block(measured, indent="    "):
    """The text between MEASURED_BEGIN and MEASURED_END."""
    lines = [indent + "measured:" + ("" if measured else " {}")]
    for mat in sorted(measured):
        lines.append(indent + "  %s:" % mat)
        for cond in sorted(measured[mat]):
            lines.append(indent + "    %s:" % cond)
            for st, m in measured[mat][cond].items():
                lines.append(indent + "      %s: {mu: %s, sd: %s, n: %d, ci95_low: %s, "
                             "source: measured}" % (st, m["mu"], m["sd"], m["n"],
                                                    m["ci95_low"]))
    return "\n".join(lines)


def write_measured_friction(yaml_text, measured):
    """yaml_text with the measured block replaced (comments elsewhere kept)."""
    a, b = yaml_text.find(MEASURED_BEGIN), yaml_text.find(MEASURED_END)
    if a < 0 or b < a:
        raise ValueError("measured-friction markers not found in the biophysics YAML")
    line_start = yaml_text.rfind("\n", 0, a) + 1
    indent = yaml_text[line_start:a]
    head = yaml_text[:a + len(MEASURED_BEGIN)]
    return head + "\n" + friction_yaml_block(measured, indent) + "\n" + indent + yaml_text[b:]


def friction_load_main(argv=None):
    """fruit_friction_load <measurements.csv> [--yaml PATH] [--dry-run]:
    write measured mu into tomato_biophysics.yaml (source: measured)."""
    import argparse
    import csv
    ap = argparse.ArgumentParser(description=friction_load_main.__doc__)
    ap.add_argument("csv")
    ap.add_argument("--yaml", default="", help="default: the source-tree biophysics YAML")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    path = a.yaml or os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..",
                                  "tomato_plantation_description", "config",
                                  "tomato_biophysics.yaml")
    with open(a.csv, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("slip_angle_deg") or "").strip()]
    measured = friction_from_csv(rows)
    with open(path) as fh:
        text = write_measured_friction(fh.read(), measured)
    for mat, conds in measured.items():
        for cond, st in conds.items():
            for s, m in st.items():
                print("%-26s %-3s %-9s mu %.3f sd %.3f n %d (lower 95%% %.3f)"
                      % (mat, cond, s, m["mu"], m["sd"], m["n"], m["ci95_low"]))
    if a.dry_run:
        print(text[text.find(MEASURED_BEGIN):text.find(MEASURED_END) + len(MEASURED_END)])
        return 0
    with open(path, "w") as fh:
        fh.write(text)
    print("wrote %s" % os.path.realpath(path))
    return 0


def damage_thresholds(table, cultivar, stage):
    """(F_crush N, p_bruise Pa). DERIVED, see fruit_handling.damage:
    F_crush = bioyield_N(stage) * E_scale(cultivar)
    p_bruise = bruise_pressure_kPa * bioyield_N(stage) / bioyield_N(reference)."""
    rs = table["ripeness_stages"]
    ref = table["fruit_handling"]["damage"]["reference_stage"]
    es = float(table["cultivars"][cultivar].get("E_scale", 1.0))
    F = float(rs[stage]["bioyield_N"]) * es
    p = (float(table["contact"]["bruise_pressure_kPa"]) * 1e3
         * float(rs[stage]["bioyield_N"]) / float(rs[ref]["bioyield_N"]))
    return F, p


def sample_fruit(table, rng, name, cultivar, stage, wet=False, pad_material=None,
                 colour_jitter=True, d_step_mm=0.0):
    """One fruit drawn from the table. Seeded through `rng` (numpy Generator).

    Size: d_eq ~ N(d_eq_mm, d_eq_sd_mm), truncated at +/-3 sd. Shape: oblate
    ellipsoid of equal volume, c/a = polar_ratio, so a = r_eq * pr^(-1/3).
    Mass: DERIVED = rho(stage) * volume (cultivars.*.mass_g is a check, not an
    input). Inertia: solid ellipsoid, I_xx = m(a^2 + c^2)/5, I_zz = 2 m a^2/5.
    Colour: stage CIELAB mean, jittered uniformly inside saad_2016's L and hue
    ranges when colour_jitter.
    d_step_mm > 0 snaps d_eq to the grid mean + k * d_step_mm (the same draw,
    so the rng stream is unchanged): a fruit POOL can then reuse one model per
    grid point (fruit_bench fruit_pool). 0 = continuous, as before.
    """
    if stage not in STAGES:
        raise ValueError("stage %r not in %s" % (stage, STAGES))
    cv = table["cultivars"][cultivar]
    rs = table["ripeness_stages"][stage]
    fh = table["fruit_handling"]
    pad_material = pad_material or fh["friction"]["pad_material_sim"]

    sd = float(cv.get("d_eq_sd_mm", 0.0))
    d = float(cv["d_eq_mm"]) + sd * float(np.clip(rng.standard_normal(), -3, 3))
    if d_step_mm > 0.0:
        d = float(cv["d_eq_mm"]) + d_step_mm * round((d - float(cv["d_eq_mm"])) / d_step_mm)
    r_eq = 0.5e-3 * d
    pr = float(cv.get("polar_ratio", 1.0))
    a = r_eq * pr ** (-1.0 / 3.0)
    c = a * pr
    vol = 4.0 / 3.0 * math.pi * a * a * c
    m = float(rs["rho"]) * vol
    ixx = m * (a * a + c * c) / 5.0
    izz = 2.0 * m * a * a / 5.0

    L, A, B = stage_lab(table, stage)
    if colour_jitter:
        cc = fh["colour_cielab"]
        L = float(rng.uniform(*cc["L_range"][stage]))
        h = math.radians(float(rng.uniform(*cc["hue_deg_range"][stage])))
        C = float(cc["chroma_mean"][stage])
        A, B = C * math.cos(h), C * math.sin(h)

    mu, mu_src = friction(table, pad_material, wet, stage)
    F_crush, p_bruise = damage_thresholds(table, cultivar, stage)
    lob = fh["shape"]
    spec = FruitSpec(
        name=name, cultivar=cultivar, stage=stage, wet=bool(wet),
        pad_material=pad_material, r_equatorial_m=a, r_polar_m=c, mass_kg=m,
        inertia_diag=(ixx, ixx, izz),
        E_Pa=float(rs["E_MPa"]) * float(cv.get("E_scale", 1.0)) * 1e6,
        nu=float(rs["nu"]), mu=mu, rgb=lab_to_srgb(L, A, B), lab=(L, A, B),
        lobe_count=int(lob["lobe_count"].get(cultivar, 0)),
        lobe_amplitude=float(lob["lobe_amplitude"].get(cultivar, 0.0)),
        F_crush_N=F_crush, p_bruise_Pa=p_bruise,
        provenance=dict(
            colour="lopez_camelo_2004 + saad_2016",
            friction=mu_src,
            stiffness="ripeness_stages.E_MPa (UNVERIFIED) * cultivar E_scale",
            damage="DERIVED from bioyield_N and bruise_pressure_kPa (UNVERIFIED)",
            mass="DERIVED rho*volume; table mass_g %.1f g for comparison"
                 % float(cv.get("mass_g", float("nan")))))
    return spec


def spec_from_anchor(table, name, cultivar, radius_m, mass_kg, stage, wet=False,
                     pad_material=None, mu_override=None):
    """FruitSpec for a fruit whose geometry is FIXED by its anchor (full-stack
    scenes). Radius and mass are the anchor's own -- changing them would move
    the fruit off its pedicel tip (the D-44 failure) -- and the collision is
    the anchor's sphere, so r_polar = r_equatorial. Stiffness, friction and
    damage thresholds come from the table exactly as in sample_fruit."""
    rs = table["ripeness_stages"][stage]
    cv = table["cultivars"].get(cultivar, {})
    fh = table["fruit_handling"]
    pad_material = pad_material or fh["friction"]["pad_material_sim"]
    if mu_override is not None:
        mu, mu_src = float(mu_override), "anchor table mu (legacy)"
    else:
        mu, mu_src = friction(table, pad_material, wet, stage)
    F_crush, p_bruise = damage_thresholds(table, cultivar, stage)
    i = 0.4 * mass_kg * radius_m ** 2
    lab = stage_lab(table, stage)
    return FruitSpec(
        name=name, cultivar=cultivar, stage=stage, wet=bool(wet),
        pad_material=pad_material, r_equatorial_m=radius_m, r_polar_m=radius_m,
        mass_kg=mass_kg, inertia_diag=(i, i, i),
        E_Pa=float(rs["E_MPa"]) * float(cv.get("E_scale", 1.0)) * 1e6,
        nu=float(rs["nu"]), mu=mu, rgb=lab_to_srgb(*lab), lab=lab,
        F_crush_N=F_crush, p_bruise_Pa=p_bruise,
        provenance=dict(geometry="anchor table", friction=mu_src,
                        damage="DERIVED (UNVERIFIED inputs)"))


def sample_batch(table, seed, n, cultivars, stages, wet=False, pad_material=None):
    """n fruit per (cultivar, stage) cell, reproducible from one seed."""
    rng = np.random.default_rng(seed)
    out = []
    for cv in cultivars:
        for st in stages:
            for i in range(n):
                out.append(sample_fruit(table, rng, "%s_%s_%02d" % (cv, st, i),
                                        cv, st, wet, pad_material))
    return out


def fruit_sdf(spec, static=False, plugins="", collision=True):
    """Standalone SDF model for one sampled fruit (bench tier, no pedicel).

    Collision: sphere of the EQUATORIAL radius (FL-1). Visual: the true oblate
    ellipsoid. Inertia: the ellipsoid's. Friction: spec.mu on both directions.
    Lobes are NOT rendered: the lobed cultivars are out of scope (option c),
    and their lobe parameters stay in the spec for reporting only.
    `plugins`: model-level plugin XML (the bench's stamped odometry).
    collision=False: visual only, for a fruit that is only to be SEEN (the
    bench's perception copy), so a copy whose removal silently fails can
    never be touched by the pads (v4, Task 3).
    """
    a, c = spec.r_equatorial_m, spec.r_polar_m
    ix, iy, iz = spec.inertia_diag
    rgb = "%.4f %.4f %.4f 1" % spec.rgb
    return (
        '<?xml version="1.0"?><sdf version="1.8"><model name="%s">'
        '<static>%s</static><link name="fruit">'
        '<inertial><mass>%.9g</mass><inertia><ixx>%.9g</ixx><iyy>%.9g</iyy>'
        '<izz>%.9g</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>'
        '%s<visual name="visual"><geometry><ellipsoid><radii>%.9g %.9g %.9g</radii>'
        '</ellipsoid></geometry><material><ambient>%s</ambient><diffuse>%s</diffuse>'
        '</material></visual></link>%s</model></sdf>'
        % (spec.name, "true" if static else "false", spec.mass_kg, ix, iy, iz,
           ('<collision name="collision"><geometry><sphere><radius>%.9g</radius>'
            '</sphere></geometry><surface><friction><ode><mu>%.6g</mu><mu2>%.6g</mu2>'
            '</ode></friction></surface></collision>' % (a, spec.mu, spec.mu)
            if collision else ""),
           a, a, c, rgb, rgb, plugins))


# ------------------------------------------------------------------- contact
@dataclass
class ContactState:
    force_N: float
    a_m: float            # Hertz contact radius (equivalent circular), m
    area_m2: float        # area actually on the pad (truncated by pad width)
    p_mean_Pa: float
    p_peak_Pa: float
    truncated: bool


def hertz_pad_contact(F, spec, pad_width_m, pad_E_Pa=None, pad_nu=0.5):
    """Contact of a flat pad on the fruit's equator.

    Hertz (Johnson, Contact Mechanics, 1985, sec. 4.2): for a body of
    principal radii R1, R2 on a flat, the equivalent radius is
    Re = sqrt(R1 R2), and a = (3 F Re / (4 E*))^(1/3), p0 = 3F/(2 pi a^2).
    At the equator of an oblate ellipsoid R1 = a_eq (equatorial circle) and
    R2 = c^2 / a_eq (meridian). E* combines fruit and pad; a null pad modulus
    means a rigid pad, the CONSERVATIVE case (smaller area, higher pressure).

    A pad narrower than 2a cuts the contact patch: area becomes the circle
    clipped to |x| <= w/2 and p_mean = F / area. p_peak keeps the Hertz
    ratio p0 = 1.5 p_mean, which UNDERESTIMATES the stress concentration at
    the pad edge; `truncated` flags every sample where that applies.
    """
    if F <= 0.0:
        return ContactState(0.0, 0.0, 0.0, 0.0, 0.0, False)
    R1, R2 = spec.r_equatorial_m, spec.r_polar_m ** 2 / spec.r_equatorial_m
    Re = math.sqrt(R1 * R2)
    inv = (1.0 - spec.nu ** 2) / spec.E_Pa
    if pad_E_Pa:
        inv += (1.0 - pad_nu ** 2) / pad_E_Pa
    Es = 1.0 / inv
    a = (3.0 * F * Re / (4.0 * Es)) ** (1.0 / 3.0)
    h = 0.5 * pad_width_m
    if a <= h:
        area, trunc = math.pi * a * a, False
    else:
        area = 2.0 * (h * math.sqrt(a * a - h * h) + a * a * math.asin(h / a))
        trunc = True
    pm = F / area
    return ContactState(F, a, area, pm, 1.5 * pm, trunc)


# -------------------------------------------------------------------- damage
@dataclass
class DamageEvent:
    t: float
    fruit: str
    finger: str
    kind: str          # BRUISED | CRUSHED
    value: float       # Pa for BRUISED, N for CRUSHED
    threshold: float


class DamageModel:
    """Per-fruit, per-finger peak tracking and threshold events.

    BRUISED when the contact's peak pressure exceeds p_bruise; CRUSHED when
    the normal force exceeds F_crush. Each fires at most once per fruit per
    finger, at the first sample over its threshold, carrying that sample's
    time, finger, value and threshold.
    """

    def __init__(self, spec, pad_width_m, pad_E_Pa=None):
        self.spec = spec
        self.w = pad_width_m
        self.padE = pad_E_Pa
        self.peak = {}      # finger -> dict(force, p_peak, area)
        self.events = []
        self._fired = set()

    def update(self, t, finger, F):
        c = hertz_pad_contact(F, self.spec, self.w, self.padE)
        pk = self.peak.setdefault(finger, dict(force_N=0.0, p_peak_Pa=0.0,
                                               area_m2=0.0, truncated=False))
        if c.force_N > pk["force_N"]:
            pk["force_N"], pk["area_m2"] = c.force_N, c.area_m2
        if c.p_peak_Pa > pk["p_peak_Pa"]:
            pk["p_peak_Pa"] = c.p_peak_Pa
        pk["truncated"] = pk["truncated"] or c.truncated
        new = []
        for kind, val, thr in (("BRUISED", c.p_peak_Pa, self.spec.p_bruise_Pa),
                               ("CRUSHED", c.force_N, self.spec.F_crush_N)):
            if val > thr and (finger, kind) not in self._fired:
                self._fired.add((finger, kind))
                ev = DamageEvent(t, self.spec.name, finger, kind, val, thr)
                self.events.append(ev)
                new.append(ev)
        return c, new

    @property
    def bruised(self):
        return any(e.kind == "BRUISED" for e in self.events)

    @property
    def crushed(self):
        return any(e.kind == "CRUSHED" for e in self.events)


# ------------------------------------------------------------------ grasp force
def required_grip_force(mass_kg, mu, accel_mps2, safety_factor, n_pads=2, g=9.80665):
    """Smallest per-pad normal force that holds the fruit in friction.

    Two opposed pads hold by friction alone: n_pads * mu * F >= m (g + a_max)
    for the worst case where the load acts tangentially to both pads, so
        F_req = SF * m * (g + a_max) / (n_pads * mu).
    a_max is the largest acceleration magnitude of the jaw during the move.
    """
    return safety_factor * mass_kg * (g + accel_mps2) / (n_pads * mu)


def force_ceiling(spec, pad_width_m, margin, pad_E_Pa=None, iters=60):
    """Largest per-pad force that keeps BOTH p_peak < p_bruise and F < F_crush,
    times `margin`. Pressure rises monotonically with F, so bisection."""
    lo, hi = 0.0, spec.F_crush_N
    if hertz_pad_contact(hi, spec, pad_width_m, pad_E_Pa).p_peak_Pa <= spec.p_bruise_Pa:
        return margin * hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if hertz_pad_contact(mid, spec, pad_width_m, pad_E_Pa).p_peak_Pa > spec.p_bruise_Pa:
            hi = mid
        else:
            lo = mid
    return margin * lo
