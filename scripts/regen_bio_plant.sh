#!/usr/bin/env bash
# Rebuild the scene:=bio plant -- models/single_plant/model.sdf and
# config/fruit_anchors.yaml -- from the procedural generator.
#
#   scripts/regen_bio_plant.sh                      # the shipped density
#   scripts/regen_bio_plant.sh --internodes 16 --fruit-cap 6 --ramp 1.0
#                                                   # the pre-D-38 3-truss plant
#   scripts/regen_bio_plant.sh --dry-run            # build, compare, install nothing
#
# ROS 2 Humble / Gazebo Fortress. All generators live in the source
# packages below; no installed overlay is used to regenerate source assets.
#
# THE PLANT'S DENSITY IS AN ARGUMENT, NOT A CONSTANT, and D-38 is the record of
# why the shipped values are what they are. In short: reachable fruit SATURATES
# at 16 from the fourth truss, so density is bought with fruit-per-truss and
# the truss count is set by the cultivar's own `trusses_per_plant`, not by the
# reference model.
#
# Regenerate only when you actually want to change the scene. Every fruit moves.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$HERE/.." && pwd)"
PKG_PLANT="$WS/src/sim/tomato_plantation_description"
PKG_SIM="$WS/src/sim/ua_ibvs_sim"

# ---------------------------------------------------------------- arguments
# Defaults ARE the shipped scene. See D-38 for each one's justification.
CULTIVAR=cocktail
SEED=17                 # NOT a free choice: the stored baseline is this seed.
INTERNODES=30           # 8 + 3*7 = 29 -> 8 trusses, the cultivar's own
                        # trusses_per_plant. 16 gave 3 and truncated the
                        # ripeness gradient before it ever reached green.
FRUIT_CAP=10            # cocktail's own fruits_per_truss. Was 6.
RAMP=0.4                # topmost truss carries 0.4x the mean; linear down to
                        # the mean at truss 0 -> [10,9,8,7,7,6,5,4] = 56.
DRY_RUN=0
FRUIT_SHELL=drop        # v6 step 1 (2026-10-28): drop the leftover fruit shells;
                        # copied keeps them (make_single_plant.py --fruit-shell)
while [ $# -gt 0 ]; do
  case "$1" in
    --cultivar)   CULTIVAR="$2"; shift 2 ;;
    --seed)       SEED="$2"; shift 2 ;;
    --internodes) INTERNODES="$2"; shift 2 ;;
    --fruit-cap)  FRUIT_CAP="$2"; shift 2 ;;
    --ramp)       RAMP="$2"; shift 2 ;;
    --dry-run)    DRY_RUN=1; shift ;;
    --fruit-shell) FRUIT_SHELL="$2"; shift 2 ;;
    -h|--help)    sed -n '2,10p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $1"; exit 64 ;;
  esac
done

BUILD="$WS/.regen_bio"
mkdir -p "$BUILD"
URDF="$BUILD/bio_plant.urdf"
TMP_SDF="$BUILD/bio_plant.sdf"
OUT_SDF="$PKG_SIM/models/single_plant/model.sdf"
OUT_ANCHORS="$PKG_SIM/config/fruit_anchors.yaml"

command -v ign >/dev/null || { echo "REFUSING: no \`ign\` on PATH. ROS 2 and Fortress live only inside the container: docker exec ros2_humble bash -c '...'" >&2; exit 4; }

echo "==> 1/7 generating URDF  (cultivar=$CULTIVAR seed=$SEED internodes=$INTERNODES fruit-cap=$FRUIT_CAP ramp=$RAMP)"
python3 "$PKG_PLANT/scripts/generate_plantation.py" \
    --cultivar "$CULTIVAR" --rows 1 --plants-per-row 1 \
    --lod 1 --deformable-count 3 --deformable-lod 2 \
    --canopy-dof presented --meshes --seed "$SEED" --no-leaves \
    --max-internodes "$INTERNODES" --max-fruits-per-truss "$FRUIT_CAP" \
    --fruit-ramp "$RAMP" \
    --out "$URDF"

echo "==> 2/7 validating URDF"
python3 "$PKG_PLANT/scripts/validate_urdf.py" "$URDF"

# Convert to SDF. sdformat's DEFAULT output version (1.7).
#
# Do NOT try `ign sdf -v 1.6` to get rid of the relative_to pose frames: that
# conversion is BROKEN on this install. It prints "Unable to convert from SDF
# version 1.7 to 1.6" and still writes a file - one in which every link pose
# has been zeroed, so the whole plant is declared at the model origin. Physics
# still places the links through the joint chain, so the pose stream looks
# right, and the render is nonsense.
echo "==> 3/7 converting to SDF"
ign sdf -p "$URDF" > "$TMP_SDF"

# The check that matters. The URDF carries one springStiffness per shell and
# canopy joint; the SDF must carry essentially all of them through. If they are
# dropped, every fruit shell joint becomes a FREE SLIDER and the fruit collapses
# into a puddle on first contact - the simulation still runs and still looks
# plausible, which is what makes it dangerous.
URDF_SPRINGS=$(grep -c springStiffness "$URDF" || true)
SDF_SPRINGS=$(grep -c spring_stiffness "$TMP_SDF" || true)
echo "    springs: URDF $URDF_SPRINGS -> SDF $SDF_SPRINGS"
[ "$SDF_SPRINGS" -eq 0 ] && { echo "FATAL: the conversion dropped every spring_stiffness tag. Every fruit shell joint would be a free slider. Refusing to install." >&2; exit 1; }
[ "$SDF_SPRINGS" -lt $((URDF_SPRINGS - 5)) ] && { echo "FATAL: lost $((URDF_SPRINGS - SDF_SPRINGS)) spring tags in conversion." >&2; exit 1; }

# ===================== PLACE THE PLANT =====================
# The root joint's pose INSIDE the SDF is the ONLY placement that renders
# correctly. <include><pose> in the world file composes correctly for PHYSICS
# but not for RENDERING (measured ~0.36 m apart under Classic); a world_joint
# origin in the URDF is an anchor, not a placement. Offsetting the root joint
# moves the whole plant within the model's own frame, leaving NO model-level
# pose for Gazebo to compose - so physics and rendering cannot disagree.
#
# These three numbers ARE the scene placement and are UNCHANGED by D-38:
# config/single_plant.yaml scene.plant_root_pose and scene_geometry both
# depend on them, and moving the plant is an explicit stop condition.
PLANT_X=${PLANT_X:-0.403}
PLANT_Y=${PLANT_Y:--0.031}
PLANT_Z=${PLANT_Z:-0.038}
echo "==> 4/7 placing plant at ($PLANT_X, $PLANT_Y, $PLANT_Z) via the root joint"
python3 - "$TMP_SDF" "$PLANT_X" "$PLANT_Y" "$PLANT_Z" <<'EOF'
import re, sys
path, x, y, z = sys.argv[1:5]
s = open(path).read()
pat = r"(<joint name=['\"]world_joint['\"] type=['\"]fixed['\"]>\s*<pose relative_to=['\"]__model__['\"]>)([^<]*)(</pose>)"
s2, n = re.subn(pat, lambda m: "%s%s %s %s 0 -0 0%s" % (m.group(1), x, y, z, m.group(3)), s)
assert n == 1, ("expected exactly one world_joint __model__ pose, found %d - "
                "has the conversion output changed?" % n)
open(path, "w").write(s2)
print("    root joint pose set to %s %s %s" % (x, y, z))
EOF

# sdformat drops every inline URDF <color rgba> on conversion. Without this the
# ripe fruit render magenta and the HSV detector finds nothing. --mesh-to-sphere
# also replaces the fruit mesh references with spheres, which is what keeps the
# scaffold self-contained: it ends up referencing no mesh outside its own dir.
echo "==> 5/7 restoring visual materials"
python3 "$PKG_SIM/scripts/inject_sdf_materials.py" "$URDF" "$TMP_SDF" \
    -o "$TMP_SDF.mat" --media-dir "$PKG_SIM" --mesh-to-sphere
mv "$TMP_SDF.mat" "$TMP_SDF"

echo "==> 6/7 conditioning inertia"
python3 "$PKG_SIM/scripts/condition_sdf_inertia.py" "$TMP_SDF" -o "$TMP_SDF.cond"
mv "$TMP_SDF.cond" "$TMP_SDF"

# Split the monolith into scaffold + anchor table. This is the step that makes
# the fruit harvestable at all: every fruit BODY is stripped out and hung back
# at runtime by fruit_field as an INDEPENDENT model, so it can be carried away.
echo "==> 7/7 splitting into scaffold + anchors"
NEW_SDF="$BUILD/single_plant.sdf"
NEW_ANCHORS="$BUILD/fruit_anchors.yaml"
# --annotations is NOT optional and the script refuses without it: the anchor
# radius must be the DECLARED cultivar geometry, not the *_core_collision sphere
# left in the scaffold at the current --lod. See D-44.
python3 "$PKG_SIM/scripts/make_single_plant.py" \
    --src "$TMP_SDF" --out-sdf "$NEW_SDF" --out-anchors "$NEW_ANCHORS" \
    --annotations "${URDF%.urdf}_annotations.json" \
    --model-name single_plant --fruit-shell "$FRUIT_SHELL" --cultivar "$CULTIVAR"

# Fortress does NOT load Ogre .material scripts: a <script> block renders
# near-white with NO warning, which moves every saturation and value statistic
# the HSV detector was tuned against. Must run AFTER make_single_plant.py,
# which READS ripeness back out of those same script names.
# ONE SOURCE for the pedicel mechanics. Writes the derived stiffness, detach
# moment and fruit radius into the anchor table's `meta` from
# tomato_biophysics.yaml -- the same inputs the SDF joint springs come from.
# Without this the table has no meta and every consumer falls back to a stale
# literal. See D-43 step 1d(a).
echo "==> deriving pedicel mechanics into the anchor table"
python3 "$PKG_SIM/scripts/derive_pedicel_meta.py" \
    --anchors "$NEW_ANCHORS" --cultivar "$CULTIVAR"

echo "==> inlining materials for Fortress"
python3 "$PKG_SIM/scripts/inline_sdf_materials.py" "$NEW_SDF" \
    --material "$PKG_SIM/media/materials/scripts/tomato.material"
LEFT=$(grep -c '<script>' "$NEW_SDF" || true)
echo "    residual <script> materials: $LEFT $([ "$LEFT" -eq 0 ] && echo OK || echo '*** WOULD RENDER NEAR-WHITE ***')"
[ "$LEFT" -eq 0 ] || exit 1

echo
echo "==> RESULT"
python3 - "$NEW_ANCHORS" "$OUT_ANCHORS" <<'EOF'
import sys, yaml, collections
new = yaml.safe_load(open(sys.argv[1]))["fruit_anchors"]
try:    old = yaml.safe_load(open(sys.argv[2]))["fruit_anchors"]
except Exception: old = []
def summarise(a, label):
    if not a: print("    %-10s (none)" % label); return
    r = sorted(x["radius_m"]*1000 for x in a)
    med = r[len(r)//2] if len(r) % 2 else (r[len(r)//2-1]+r[len(r)//2])/2
    tr = collections.Counter(x["id"].split("_")[1] for x in a)
    rp = collections.Counter(x["ripeness"] for x in a)
    print("    %-10s %3d anchors | %2d trusses %s | radius %.1f..%.1f median %.1f mm"
          % (label, len(a), len(tr), [tr[k] for k in sorted(tr)], r[0], r[-1], med))
    print("    %-10s ripeness %s" % ("", dict(sorted(rp.items()))))
summarise(old, "installed")
summarise(new, "rebuilt")
EOF

if [ "$DRY_RUN" = "1" ]; then
  echo
  echo "==> --dry-run: nothing installed. Artifacts are in $BUILD"
  exit 0
fi
install -m 644 "$NEW_SDF" "$OUT_SDF"
install -m 644 "$NEW_ANCHORS" "$OUT_ANCHORS"
echo
echo "==> installed $OUT_SDF"
echo "==> installed $OUT_ANCHORS"
echo
echo "NEXT, and none of it is optional:"
echo "  1. python3 $PKG_SIM/scripts/make_leafy_plant.py --target bio --seed 0"
echo "     (the scaffold is written WITHOUT foliage; the generator grafts it in)"
echo "  2. re-derive scene_geometry.SCENE_CROP_Z['bio'] -- every fruit moved"
echo "  3. colcon build --packages-select ua_ibvs_sim"
