# tomato_plantation_description

A greenhouse tomato plantation for ROS/Gazebo: ten cultivars, six USDA ripeness
stages, procedurally-generated canopy architecture, and fruit whose deformation
stiffness is **derived from measured tissue moduli** rather than hand-tuned.

**ROS 2 Humble + Gazebo Fortress.** The package provides ament installation,
`view_plantation.launch.py` and `spawn_plantation.launch.py`.
For harvesting, use `ros2 launch potato_arm_bringup pick_place.launch.py`.
Historical Classic measurements below describe earlier experiments, not a
supported runtime or an alternative launch path.

---

## Read this first: what URDF can and cannot do

**URDF is a rigid multibody format. It has no continuum, FEM, or soft-body
element, and it never will.** Any file claiming to be a "deformable URDF" is
approximating deformation with rigid bodies. This package does that too — but
it says so, and it derives the approximation from real tissue properties
instead of guessing.

The approximation is a **lumped mass-spring shell**: a rigid core plus *N*
surface nodes, each connected to the core by three orthogonal prismatic joints
(one radial, two tangential) carrying linear spring-dampers.

Two further caveats that matter for publication:

1. **URDF has no spring element either.** Only `<dynamics damping friction>`.
   Stiffness is carried in `<gazebo><springStiffness>` tags which the
   URDF→SDF converter is *supposed* to propagate. When it silently doesn't,
   every shell joint becomes a free slider and the fruit collapses into a
   puddle. **Verify this before trusting any result** — see
   [Making the springs actually work](#making-the-springs-actually-work).

2. **URDF cannot express a breakable joint.** The abscission ("knuckle") joint
   carries the measured detachment moment as its effort limit, so a controller
   that saturates it has physically detached the fruit — but the link stays
   attached. Pair it with `gazebo_ros_link_attacher` or a detach service to
   actually separate the body.

If you need true continuum mechanics — stress fields inside the pericarp,
rupture propagation, validated bruise volumes — use **SOFA**, **MuJoCo
flexcomp**, or **Isaac Sim FEM deformables**, and use this package for the
canopy, the layout, and the ground-truth labels. The YAML here ports directly.

---

## The derivations

Everything is recomputed by `scripts/check_physics.py`, so you can audit it.

### Shell stiffness from Young's modulus

Treat each of the *N* surface nodes as a column of tissue of cross-section
*A<sub>i</sub>* = 4π*R*²/*N* and length *R*:

```
k_r = E·A_i / R = 4·π·E·R / N              radial          [N/m]
k_t = k_r / (2·(1+ν))                      tangential      [N/m]
```

The tangential term follows from the shear modulus *G* = *E*/(2(1+ν)) — this
is what gives the shell resistance to twisting under a gripper pad. A purely
radial "hedgehog" model has zero shear stiffness and will let a grasped fruit
squirt sideways.

### Damping from the loss tangent

Tomato pericarp is viscoelastic. From DMA, ζ ≈ tan δ / 2:

```
c = 2·ζ·√(k·m_node)
```

### Contact stiffness from Hertz

Sphere-on-plane contact stiffens as the patch grows, so a linear lattice alone
is far too stiff at small indentation. Each node therefore sits in **series**
with a Gazebo contact spring, linearised about a reference indentation *d₀*:

```
F   = (4/3)·E*·√R·δ^1.5          E* = E/(1−ν²)
kp  = dF/dδ|_d₀ = 2·E*·√(R·d₀)
kd  = 2·ζ·√(kp·m)
```

The series combination is what a gripper actually feels. `check_physics.py`
prints it against the analytic Hertz force — for the shipped parameters they
agree within ~1.8×, which is about as close as a piecewise-linear model gets
to an *F* ∝ δ^1.5 law.

### Stem bending from Euler–Bernoulli theory

Each internode reduces to two orthogonal torsional springs:

```
I    = π·d⁴ / 64
k_θ  = E·I / L
```

Tomato is a **vine, not a shrub** — it cannot support a loaded truss unaided,
which is why commercial crops are clipped to a support string every 2–3
internodes. Omitting the clips makes the plant fold flat: physically correct,
practically useless. `clip_stiffness_multiplier` in the YAML reproduces them.

---

## Level of detail: the DOF budget

A fully deformable fruit is 78 DOF. A plantation of them is not simulable.
Fruit LOD and canopy compliance are **independent knobs**.

| `--lod` | shell | links / fruit | DOF / fruit | use for |
|---|---|---|---|---|
| 0 | rigid, default contact | 1 | 0 | distant background plants |
| 1 | rigid, Hertz-calibrated contact | 1 | 0 | **default** — grasp-force studies |
| 2 | 6-node octahedral | 19 | 18 | fruit the arm will touch |
| 3 | 26-node | 79 | 78 | single-fruit contact validation |
| 4 | Fibonacci, `--shell-nodes N` | 3N+1 | 3N | convergence studies |

| `--canopy-dof` | compliant | use for |
|---|---|---|
| `full` | every internode, petiole, peduncle, rachis, pedicel | push-aside and occlusion studies |
| `truss` | trusses, pedicels, abscission joints only | **harvesting work** |
| `rigid` | nothing (fruit shells keep their DOF) | perception dataset generation |

Measured on the shipped scenes:

| scene | plants | fruit | links | DOF |
|---|---|---|---|---|
| `fruit_beefsteak_lod3` | — | 1 | 81 | 78 |
| `plant_round_full` | 1 | 42 | 662 | 616 |
| `plantation_harvest` | 12 | 504 | 5211 | 3300 |
| `plantation_perception` | 20 | 1270 | 11381 | **0** |

`plantation_all_cultivars` at `--canopy-dof full` is 6972 DOF — generated for
reference, but expect far-below-real-time stepping.

Of these, only `plantation_harvest` (and `arm_bench_plant`, used by the arm
scene) still ship pre-generated. `fruit_beefsteak_lod3`, `plant_round_full`,
`plantation_all_cultivars` and `plantation_perception` were removed as unused
build output in the `aoc_tomato_farm` migration — regenerate them with
`generate_plantation.py` if you need them. The measured figures above still
hold.

---

## Quick start

```bash
cd scripts
python3 generate_meshes.py --out ../meshes          # cultivar geometry, once

# harvesting scene: rigid vine, compliant trusses, 6 deformable ripe fruit
python3 generate_plantation.py \
    --cultivar truss_tov --rows 2 --plants-per-row 6 \
    --lod 1 --deformable-count 6 --deformable-lod 2 \
    --canopy-dof truss --meshes \
    --out ../urdf/generated/plantation_harvest.urdf

python3 validate_urdf.py ../urdf/generated/plantation_harvest.urdf
python3 check_physics.py --lod 2 --stage red
```

Preview it in RViz — costs nothing, no physics, works for any generated scene:

```bash
ros2 launch tomato_plantation_description view_plantation.launch.py model:=plantation_harvest
```

> Launch the harvesting scene with `potato_arm_bringup/pick_place.launch.py`.
> Source the workspace `setup_env.sh` to configure Fortress resource paths.

`--deformable-count` deliberately promotes **ripe, low-hanging** fruit — the
ones a harvesting controller will actually contact.

For a single fruit in an existing scene, skip the generator and use the xacro
macro (no loops in xacro, so it tops out at LOD2):

```xml
<xacro:include filename="$(find tomato_plantation_description)/urdf/macros/deformable_fruit.xacro"/>
<xacro:tomato_fruit name="t1" parent="gripper_bench"
                    cultivar="beefsteak" stage="red" lod="2" xyz="0 0 0.4"/>
```

---

## Making the springs actually work

**Do this before trusting any contact result.**

```bash
gz sdf -p urdf/generated/plantation_harvest.urdf | grep -c spring_stiffness
```

Non-zero → the tags propagated, you're fine. **Zero → they were dropped**, and
every shell joint is currently a free slider:

```bash
python3 scripts/inject_sdf_springs.py urdf/generated/plantation_harvest.urdf \
        -o urdf/generated/plantation_harvest.sdf
```

This writes the stiffness straight into each joint's
`<axis><dynamics><spring_stiffness>`, which every sdformat version honours.
Spawn the SDF instead of the URDF.

Sanity check either way: a fruit resting on the ground should flatten by a
fraction of a millimetre, not sag to half height.

---

## Leaves

`leaf.turgor_multiplier` (1.45) stiffens the petiole beyond the solid-cylinder
Euler-Bernoulli value. Unlike `peduncle.support_multiplier` — a lumped stand-in
for grower's hardware — this one is a **tissue mechanism**: a petiole is a
pressurised hydrostat, which is why a wilting leaf collapses within hours with
no change to its geometry or its cell-wall modulus.

**The old droop figure was a linearisation.** This package's notes recorded
"2.03 rad vs a 1.4 rad limit — rests on the stop". That is `theta = M/k` with a
horizontal moment arm. The arm shortens as the leaf droops:

```
k * theta = m*g*L_com * cos(theta + tilt)
```

At turgor 1.0 the real balance gives **1.159 rad — inside the limit, still
sprung**, not 2.020 rad on the stop. `check_physics.py`'s LEAF DROOP table
prints both columns and fails only on the real one. `--leaf-turgor 0.4`
reproduces a genuine stop-out (below ~0.52 the spring really cannot hold the
leaf up).

**What turgor does not control.** MEASURED in Gazebo, settled 8-leaf canopy,
world-frame angle below horizontal:

| turgor | mean | spread |
|---|---|---|
| 1.45 | 36.0° | 15.4–68.7 |
| 1.25 | 36.6° | 15.3–70.5 |
| 1.10 | 37.2° | 15.4–73.6 |

A 32% stiffness change moves the canopy mean by 1.2°. The stem tilts, phyllotaxis
points each leaf differently, and the second petiole joint turns 3–39° — after
which gravity no longer acts purely about the first. So the multiplier governs
**petiole deflection** (what the 1-D check verifies, 42–48° for an upright
parent), not the angle a camera would measure across a canopy.

**Collision now matches the visual.** Both are generated from one leaflet list —
7 leaflets plus the petiole, 8 geoms per leaf, replacing the single
0.405 × 0.208 × 0.010 m slab. Before, the camera saw a pinnate leaf with gaps a
gripper can reach through and the planner saw a solid paddle. The one deliberate
difference is thickness: collision boxes are inflated to
`leaf.collision_thickness_mm` (3 mm), because a 0.9 mm collision primitive is
easy to step through and gives ill-conditioned contact normals. Cost, on
`plantation_perception`: 528 → 4224 collision geoms, file 9.6 MB → 11 MB.

> **`--canopy-dof full` + `--sim-backend gz` diverges in DART** and the
> generator warns about it. Bisected to `<preserveFixedJoint>`; not the
> plugins, not any YAML value, not the timestep. Use `truss` or `presented`
> for detachable scenes. See D-31.

---

## What timestep does this scene need?

Every generated URDF carries the answer in its header, and
`check_physics.py --max-step-size` computes it for a scene you have not
generated yet:

```bash
python3 scripts/check_physics.py --max-step-size -- \
    --cultivar round --canopy-dof full --lod 1 --deformable-count 3
```

**Two frequencies per joint, and they answer different questions.** Every 2-DOF
gimbal here — `_fx`/`_fy`, `_pj1`/`_pj2`, `_abscission_x`/`_y` — is two 1-DOF
joints separated by a near-massless intermediate link, so:

* `w_subtree` — everything distal swinging as one locked body. The **slow**
  mode: how the truss sways.
* `w_local` — the intermediate link oscillating against its neighbours. The
  **fast** mode, and the one that bounds an explicit timestep.

**Read the `zeta` column before acting on `w_local`.** The generator sizes each
damper against the inertia its joint actually swings (the subtree). Measured
against the light intermediate link of the same gimbal, that identical damper
gives ζ in the thousands — those modes relax rather than ring, and their
springs are emitted with `<implicitSpringDamper>`, which is not bound by ω·dt
at all. MEASURED on `plant_round_full`:

| joint | ω_local | ω_subtree | ζ | binds dt? |
|---|---|---|---|---|
| `p00_t03_pj1` (peduncle gimbal) | 91012 | 15 | **1516** | no — overdamped |
| `p00_t04_f05_abscission_x` | 16987 | — | **0.831** | **yes** |

So the header quotes the underdamped figure: **17.7 µs**, not the 3.3 µs the
raw stiffest joint would imply.

**The abscission joint is the binding mode, and it only became so recently.**
Before the knuckle was stiffened 27× (D-29) it was ω = 3257 with ζ = 4.33 —
overdamped and slow. Stiffening it made it both faster and underdamped. That
was predicted in D-29 and is confirmed here.

### Mass ratio

The floor on link mass is `MIN_MASS = 1e-4` kg. It is a **numerical** floor,
not a physical mass, and where it binds a fruit's total is no longer exactly
`cul.mass_g`.

|  | all links | dynamic links only |
|---|---|---|
| floor 1e-5 | 2e7 | 5.42e4 |
| floor 1e-4 | 2e6 | **5.42e3** |

The "all links" figure counts the 200 kg greenhouse — welded to the world
through fixed joints only, so it never moves and conditions nothing the solver
inverts. After the model split it is not even in the same model. The dynamic
ratio is the one to act on, and the floor moves it from within a factor of two
of the 1e5 warning threshold to comfortably clear of it.

---

## Making the fruit actually come off

The knuckle joints BEND. Nothing in URDF or SDF makes them BREAK — a URDF
`effort` limit clamps *actuator* torque, and the knuckle has no actuator, so
`effort=Mb` is documentation, not a mechanism. Separation needs the simulator.

Two commands, because it takes two: a URDF is exactly one model and must be a
single connected tree, while Gazebo's `DetachableJoint` *creates* the joint it
later removes and its `<child_model>` must name a **different** model.

```bash
# 1. generate with the detachment wiring
python3 scripts/generate_plantation.py --cultivar cocktail --rows 1 \
    --plants-per-row 1 --seed 17 --lod 1 --deformable-count 3 \
    --deformable-lod 2 --canopy-dof presented --max-internodes 16 \
    --max-fruits-per-truss 6 --sim-backend gz \
    --out bench.urdf --annotations bench_annotations.json

# 2. promote each fruit to its own model and cut the joint holding it on
python3 scripts/make_detachable_sdf.py bench.urdf -o bench_detachable.sdf \
    --update-annotations
```

Then run the world and let the supervisor watch the knuckles:

```bash
ign gazebo -s -r bench_detachable.sdf &
python3 scripts/detach_supervisor.py --annotations bench_annotations.json \
    --world tomato_plantation
```

It detaches fruit `i` when `|M| = k·√(θx²+θy²)` exceeds that fruit's
`detach_bending_moment_Nm`, and latches — a detached fruit never reattaches.

`scripts/test_detach_acceptance.py` asserts the whole path: one fruit
separates, falls, and **the rest of the truss stays attached**. That last
clause is the one worth testing. `DetachableJoint` derives its default topic
names from the *child* model, so fruit sharing a topic all drop together; the
generator gives every fruit its own `<detach_topic>` to make that impossible.

### A straight pull cannot detach a fruit

MEASURED on the bench scene (cocktail, `Mb` = 0.0527 Nm):

| applied to the fruit | \|M\| at the knuckle |
|---|---|
| force 3 N | 0.0112 Nm |
| force 10 N | 0.0110 Nm |
| force 30 N | 0.0068 Nm |
| **torque 0.10 Nm** | **0.0641 Nm** |

The pedicel is a 2-DOF pendulum in series with the knuckle, so it swings until
it lines up with whatever force you apply, and the perpendicular lever that
makes a moment goes away. The knuckle moment saturates near 0.011 Nm and then
*decreases* as the chain aligns better. Detachment needs a **bending moment** —
which is what a gripper that holds a fruit and rotates it applies, and why the
YAML says commercial TOV harvest twists and cherry harvest snaps in bending.

### One model per plant, one per fruit

`make_detachable_sdf.py` splits by default, and the split is what makes
detachment possible at all — the plugin needs a separate `<child_model>`. It
also buys solver islands: the constraint solver sees many small skeletons
rather than one large one.

```
                            largest island
bench scene (1 plant, 18 fruit)   before          after
                                  146 links       73 links
                                  126 DOF          72 DOF
```

Each plant model is pinned with its own fixed joint to `world`, exactly as the
greenhouse structure is. Without that the plant would be a free body — the
`p<NN>_mount` joint that used to carry it has been cut — and would fall through
the floor on the first step.

| flag | effect |
|---|---|
| *(default)* | one model per plant, one per fruit |
| `--no-split-plants` | fruit only; the canopy stays in one model |
| `--monolithic` | no splitting at all; warns that detachment is then inert |
| `--split-fruit-lod N` | also promote fruit at LOD ≥ N even without detach wiring |

`--monolithic` exists for launch files that spawn a single `robot_description`
and index into it by link name. It emits SDF, not URDF — the URDF path is
unchanged and still the default output of the generator.

**`ign sdf -p` is the slow step, not the split.** Conversion of a 5.9 MB URDF
takes minutes; the split itself is linear. Pass `--sdf` to reuse an
already-converted file. And beware orphans: four abandoned `ign sdf` processes
from timed-out attempts sat at 97% CPU each and starved one another, which
looks exactly like a hang.

---

## Cultivars

Ten types spanning the commercial and heirloom range. Diameter, polar ratio,
locule count, fruit set, pedicel geometry and detachment force are per-cultivar
in `config/tomato_biophysics.yaml`.

| key | type | Ø mm | mass g | locules | fruit/truss | habit |
|---|---|---|---|---|---|---|
| `cherry` | Cherry | 28 | 12 | 2 | 16 | indeterminate |
| `grape` | Grape | 22 | 9 | 2 | 14 | indeterminate |
| `cocktail` | Cocktail | 40 | 35 | 3 | 10 | indeterminate |
| `campari` | Campari | 45 | 50 | 3 | 8 | indeterminate |
| `plum` | Plum / Roma | 42 | 70 | 2 | 7 | **determinate** |
| `round` | Round / Salad | 65 | 130 | 4 | 6 | indeterminate |
| `truss_tov` | Truss / Vine | 60 | 105 | 4 | 6 | indeterminate |
| `beefsteak` | Beefsteak | 98 | 380 | 7 | 4 | indeterminate |
| `pear` | Pear / Teardrop | 26 | 14 | 2 | 12 | indeterminate |
| `heirloom_ribbed` | Costoluto | 85 | 250 | 9 | 4 | indeterminate |

Meshes are procedural, not scanned, and encode the morphology that perception
actually keys on: **locule ribbing** (one groove per carpel, deepest at the
shoulder — beefsteak is visibly lobed, cherry is round), the **stem-end
depression** under the calyx, the **blossom scar**, and the polar ratio. Fruit
also carry a five-sepal calyx. Meshes are unit-diameter so the URDF scales them
by the per-fruit sampled size.

Ripeness follows the six-stage USDA visual standard, with *E*, density,
bioyield force and colour per stage. Ripening is **basipetal** — the generator
places ripe fruit on low trusses and green fruit high, and verifies it:
mean ripe height 1.2 m, mean green height 2.2 m.

---

## Ground-truth annotations

Every run writes `<model>_annotations.json` alongside the URDF:

```json
{ "id": "p00_t00_f03", "core_link": "p00_t00_f03_core",
  "cultivar": "truss_tov", "ripeness": "light_red", "ripeness_index": 4,
  "lod": 2, "diameter_m": 0.0589, "mass_kg": 0.0993,
  "E_Pa": 441000.0, "bioyield_N": 18.0, "detach_force_N": 16.0 }
```

Link the `core_link` to a TF lookup and you have per-fruit 3D position, size,
cultivar and ripeness labels for free — the whole point of a synthetic scene.
`bioyield_N` doubles as a damage threshold for grasp-force reward shaping.

---

## Calibrate before you publish

The YAML values are representative literature mid-ranges, **not measurements of
your fruit**. Re-fit at minimum:

| parameter | measurement |
|---|---|
| `E_MPa` | flat-plate compression, 10 mm/min, apparent modulus over 0–2 mm |
| `bioyield_N` | first inflection of the same curve |
| `tan_delta` | DMA sweep, or fit a Maxwell model to stress relaxation |
| `detach_force_N` | pull test at the pedicel abscission zone |

`check_physics.py` cross-checks `E_MPa` against `bioyield_N` by asking at what
indentation the Hertz model reaches the measured bioyield force. Literature puts
that at roughly 3–8 mm; the shipped values land at 2.1–3.0 mm, i.e. slightly at
the **firm end** of the reported band. That is fine for firm green fruit and a
little stiff for red — a good first thing to re-fit from your own curves.

Known modelling limitations, stated plainly:

- The lattice is **piecewise linear**; real tissue is nonlinear and
  rate-dependent. Valid for small strain, not for rupture.
- `--max-strain` bounds radial travel at 22 % of mean radius (roughly the
  rupture strain of ripe tissue), but **nothing breaks at the limit** — the
  joint just stops.
- Self-collision is off within a fruit; shell nodes overlap by design.
- Around 1 % of fruit pairs interpenetrate slightly in dense canopies. Real
  trusses genuinely have touching fruit — that cluster occlusion is the hard
  perception problem — but tune `--truss-splay-deg` if you need them cleaner.
- `trusses_per_plant` is the **simultaneous** standing crop, not the season
  total, which is 2–4× higher.

---

## Files

```
config/tomato_biophysics.yaml   parameter database — the single source of truth
scripts/
  generate_plantation.py        procedural URDF generator
  generate_meshes.py            per-cultivar OBJ geometry
  check_physics.py              audits derived values against Hertz + bioyield
  validate_urdf.py              structural checks, stdlib only, no ROS needed
  inject_sdf_springs.py         the spring fallback
  make_detachable_sdf.py        promotes each fruit to its own model so
                                DetachableJoint can drop it (needs ign/gz)
  detach_supervisor.py          watches knuckle moments, detaches, latches
  test_detach_acceptance.py     asserts one fruit comes off and only one
urdf/
  macros/deformable_fruit.xacro hand-authorable single fruit (LOD 0–2)
  tomato_bench.urdf.xacro       six-ripeness-stage gripper test bench
  generated/*.urdf              plantation_harvest + arm_bench_plant, with
                                annotation sidecars (the other four scenes were
                                removed as unused build output; regenerate)
launch/                         ROS 2 launch + RViz config
meshes/fruit_*.obj              generated, unit-diameter
```

`validate_urdf.py` runs on the standard library alone, so it works on a bare
Jetson before ROS is sourced and inside a minimal Docker build stage. It catches
the failures that actually bite in Gazebo: duplicate or dangling names, multiple
roots, kinematic cycles, zero mass, and inertia tensors that violate the triangle
inequality — that last one loads fine and then diverges the solver.

All shipped scenes pass with **0 errors, 0 warnings**.

---

## The scene used by potato_arm_sim

`urdf/generated/arm_bench_plant.urdf` is the one scene in this package sized
and placed for the potato arm's reach envelope. The shipped `plantation_*`
scenes are not — they are 3300+ DOF and their fruit sit above z = 1.06, which
this 0.392 m arm cannot reach.

Regenerate it with exactly this command (run from `scripts/`):

```bash
python3 generate_plantation.py \
    --cultivar cocktail --rows 1 --plants-per-row 1 \
    --lod 1 --deformable-count 3 --deformable-lod 2 \
    --canopy-dof presented --meshes --seed 17 \
    --max-internodes 16 --max-fruits-per-truss 6 \
    --out ../urdf/generated/arm_bench_plant.urdf \
    --annotations ../urdf/generated/arm_bench_plant_annotations.json
```

**250 links, 249 joints, 126 actuated DOF** (72 revolute + 54 prismatic),
18 fruit (3 deformable at LOD 2), and **14 compound leaves**. Verified against
the shipped file's own generated header.

> **CHANGED 2026-08-24.** `--no-leaves` was dropped and the scene now carries
> foliage; the counts above went 222/221 -> 250/249. Actuated DOF is unchanged
> at 126 because `--canopy-dof presented` welds leaf joints `fixed` (see
> `_jt()`), so the 28 new links (14 leaf bodies + 14 `_lf_ax` dummies) add
> geometry and no state. The `--annotations` flag is now given explicitly
> rather than relying on the default path.

Do not run this by hand — `ros2 run potato_arm_sim regen_plant_model.sh` runs
exactly this command and then does the eight post-processing steps Gazebo needs.
Two of the flags above are specific to this rig and are **not** optional:

- `--canopy-dof presented` — Gazebo Classic ignores revolute joint springs (§
  below), so a compliant truss hangs flat against the stem. `presented` gives a
  rigid vine and truss with a compliant pedicel and abscission joint.
- ~~`--no-leaves`~~ — **NO LONGER PASSED, 2026-08-24, and the concern behind it
  is not resolved.** This bullet used to read: *"the generator draws
  true-to-life 450 × 260 mm compound leaves, which bury a 0.392 m arm that
  cannot push a leaf aside."* That reasoning still stands on its own terms —
  nothing about the arm or the leaf size changed — but the scene is wanted
  foliated, so the flag is gone and the trade-off is now explicit instead of
  hidden behind a flag.

  What is actually true after the change: in `presented` mode the leaf joints
  are **`fixed`**, so the leaves cannot be pushed aside *at all* — they are
  rigid obstacles, not compliant ones. The blade collision is still a single
  0.405 × 0.208 × 0.010 m slab that does not match the seven thin visual
  leaflets, so the planner sees a solid paddle where the camera sees gaps.
  **Re-run the reach arithmetic below before trusting this scene for grasp
  work.** The 4-fruit reach count quoted there was measured leafless.

**Leaf droop no longer shares the plant's RNG stream (2026-08-24).** `_leaf`
draws one value (its droop angle); taking it from the plant's shared stream
made every fruit downstream depend on *whether leaves were emitted at all*.
MEASURED: re-enabling leaves with nothing else changed moved 14 of 18 fruit
diameters (`p00_t00_f03` 0.04093 -> 0.03009 m, −26%) and re-rolled 6 fruits'
ripeness — i.e. it silently resampled the ground-truth training labels. Leaf
droop now comes from `_leaf_rng()`, seeded from `(seed, leaf_name)`, so it
stays reproducible under `--seed` while the fruit depend only on the fruit.

The cost, stated plainly: **scenes that already had leaves produce different
fruit when regenerated.** MEASURED on `plant_round_full`, 58 of 84 fruit fields
change. The committed files are untouched until you regenerate them.

`--seed 17` is chosen, not arbitrary: truss splay is seeded, so the seed
decides which way the lowest truss points. Seeds 1–40 were swept for a *ripe*
fruit inside the arm's envelope at a bearing near 180° from the stem — hanging
on the arm's side of the plant rather than behind it, so the arm never has to
reach past the stem. Seed 17 puts a red 42 mm fruit at bearing 177.2°, radius
0.090 m, needing no yaw at all. That matters because yawing the plant also
yaws the greenhouse floor, gutter and heating pipes it carries: at the yaw the
runner-up seeds needed, the gutter swept to within 18 mm of the arm's pedestal.

`potato_arm_sim/launch/plantation_sim.launch` spawns it at
**(0.3699, −0.0044, 0)**, yaw 0 — derived so the target fruit `p00_t00_f01`
lands on (0.280, 0.000, 1.025), the centre of the validated reach envelope.
Four fruit land in reach, three of them ripe.

Springs were verified to survive URDF→SDF conversion on this machine — the URDF
carries 127 `springStiffness` tags and `gz sdf -p` reports 126, the off-by-one
being the root joint, which has no axis. So `inject_sdf_springs.py` is **not**
needed here.

---

## What Gazebo Classic does to these scenes

### Revolute springs are ignored — the canopy collapses

This is the single fact that decides which scenes are usable.

URDF has no spring element, so the generator carries stiffness in
`<gazebo><springStiffness>` tags. *Measured while bringing up `arm_bench_plant`:*
Gazebo Classic honours **prismatic** joint springs — fruit shell nodes settle
0.1 mm off centre, correctly — and **ignores revolute** ones. Raising truss
support stiffness tenfold, from 200× to 2000× the bare Euler–Bernoulli value,
changed the settled truss shape by nothing (sum |θ| 1.97 rad versus 2.07). The
canopy behaves as free damped hinges: the truss hangs flat against the stem.

`--canopy-dof presented` exists for exactly this, and is what `arm_bench_plant`
uses. A scene with revolute canopy DOF (`--canopy-dof truss` or `full`) will
load and look wrong.

### Everything is one model

Each scene is a single `<robot>` with a `world` root link, so every plant spawns
as one Gazebo model. You cannot delete a plant, move a row, or attach a
`gazebo_ros_link_attacher` joint to "the plant" — only to a link. Fruit are
links of that one model, which is why the arm's pick-and-place cannot run
against any scene in this package. `potato_arm_sim`'s `single_plant` scene
exists to solve that: it strips the fruit out into independent models held on by
a virtual pedicel. See `potato_arm_sim/SIMULATION.md` §5.

### Regenerate before publishing anything

*Measured.* `config/tomato_biophysics.yaml` and `generate_plantation.py` were
edited after `plantation_harvest.urdf` was generated, and the census is
unchanged but **every fruit moves**: mean 0.032 m, max 0.048 m, mean rise
+0.024 m across its 504 fruit. 32 mm is more than a grape tomato's radius.

What changed: truss droop `rpy` 0.7330 rad (42°) → 0.5236 rad (30°), peduncle
joint effort `1` placeholder → `13.33` derived, peduncle damping `1.17e-4` →
`0.277`. 42° with the old damping is the **unsupported** vine, whose truss
projects ~32 mm horizontally while dropping 258 mm, hanging in a near-vertical
column against the stem; 30° with the derived stiffness is the **supported**
crop, ~180 mm of horizontal projection, fruit presented clear of the stem.

`arm_bench_plant.urdf` was regenerated after those edits and is current
(most recently 2026-08-24, when leaves were restored).

### Reach arithmetic, if you want another scene

The arm's validated reach envelope (`fruit_ground_truth.REACH`, world frame,
base at z = 1.00) is the box **x 0.24…0.32, |y| ≤ 0.08, z 0.94…1.06** —
0.08 × 0.16 × 0.12 m. *Measured* by sliding that box over each scene's rest
pose, `arm_bench_plant` presents 4 fruit, all ripe; `plantation_harvest` also
tops out at 4. **That sweep predates the 2026-08-24 leaf restoration and has
not been repeated with foliage in the scene** — leaves do not move fruit, but
they can occlude and obstruct the approach to one, so treat 4 as an upper
bound until it is re-measured. So `arm_bench_plant` is not special in what it *can* offer, only
in having been placed and trimmed to offer it. What stops the others being arm
scenes is leaves, untrimmed 3.5 m plants, the greenhouse structure yawing with
the scene, and an unswept seed.
