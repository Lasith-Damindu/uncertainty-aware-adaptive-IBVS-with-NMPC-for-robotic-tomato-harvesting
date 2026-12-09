# ua_ibvs_rl

A learned, bounded correction on top of the model-based servo law:

```
u  =  u_base(o)  +  α · ū_res ⊙ π_θ(o) ,      π_θ(o) ∈ [−1, 1]^5
```

**The design document is [`docs/ua_ibvs/RESIDUAL_RL.md`](../../docs/ua_ibvs/RESIDUAL_RL.md).**
It has the formulation, the MDP, the phase plan, the hypotheses with their
refutation conditions, and the honest list of what is still unmeasured. This
file is the short version: what is here and how to run it.

> **Status: no trained policy exists and no number here is a result.** The
> package is implemented and its 37 unit tests are green. Phase R1 — the
> agreement between the fast environment and Gazebo — has not been measured,
> and until it has, the training environment is a hypothesis about the rig
> rather than a model of it.

---

## The two properties that matter

Both are asserted by tests, not by convention.

**`α = 0` is the base controller, bitwise.** `test_r2` checks the command and
a whole episode, step for step. That is what makes the residual an ablation
flag rather than a different system: the A0 row of the table is exact by
construction.

**Every constraint is re-checked on the SUM.** The policy emits five numbers
in `[−1,1]` and never sees the command that reaches the arm. Joint limits, the
rate ceiling, the pedestal keep-out, the singularity gate and the FSM
authority gate all run in `safety.project`, after the residual has been added.
`test_r1` sweeps the action box including its corners, poses on and past the
joint stops, and actions a trained policy would never emit — because a
corrupted checkpoint can emit anything.

So the safety envelope does not depend on what the network learned. That is
the whole argument for running this on the rig at all.

---

## Layout

| Path | What it is |
|---|---|
| `config/residual_rl.yaml` | every constant, each with a `source:` field |
| `msg/ResidualState.msg` | per-frame diagnostic: what the residual did, and which gate stopped it |
| `src/ua_ibvs_rl/base_policy.py` | the base controller behind one interface — `ibvs` now, `nmpc` after D-14 |
| `src/ua_ibvs_rl/safety.py` | the projection, and the clamp report |
| `src/ua_ibvs_rl/features.py` | `LAYOUT` — the 44-number observation, declared once |
| `src/ua_ibvs_rl/reward.py` | the NMPC stage cost, plus what it cannot express |
| `src/ua_ibvs_rl/envs/analytic_env.py` | the fast environment (**385 control steps/s measured on an x86_64 container; the Xavier number is `TODO(measure)`**) |
| `src/ua_ibvs_rl/sac.py` | self-contained SAC — torch + numpy, no new dependencies |
| `src/ua_ibvs_rl/policy_io.py` | checkpoints, the layout guard, TorchScript export |
| `scripts/` | trainer, ablation runner, live node |
| `test/` | R1 safety, R2 identity, R3 determinism, R4 optimiser, R5 layout |

`src/` imports **no ROS**. The environment, the projection and the base
controller all run on a laptop, which is what lets a reviewer re-run them.

---

## Running it

```bash
source setup_env.sh              # the workspace environment; already in
                                 # ~/.bashrc, idempotent. `ua-env` prints it.
colcon build && source install/setup.bash

# The gate: 37 tests, ~4 min. Imports no ROS and needs no simulator, so it
# runs on a laptop.
cd src/learning/ua_ibvs_rl && python3 -m pytest test/ -v
python3 src/ua_ibvs_rl/scripts/train_residual.py --bench       # env throughput here
python3 src/ua_ibvs_rl/scripts/train_residual.py --base-only 200   # the A0 numbers
python3 src/ua_ibvs_rl/scripts/train_residual.py --out results/r2_seed0 --seed 0
```

Ablations and statistics (paired on seed, Wilcoxon + bootstrap CI):

```bash
python3 src/ua_ibvs_rl/scripts/eval_residual.py \
    --ckpt results/r2_seed0/ckpt_final.pt --episodes 200 \
    --alpha-sweep 0,0.25,0.5,0.75,1.0 --depth-sweep 0.002,0.01,0.02,0.03
```

Live:

```bash
pkill -9 -x gzserver              # before EVERY run. A reparented gzserver
                                  # survives ros2 launch exit and serves an
                                  # empty world. -x, never -f.
ros2 launch ua_ibvs_rl residual_servo.launch.py \
    policy:=results/r2_seed0/policy_final.ts alpha:=1.0 enabled:=true
```

**Run this node OR `ibvs_node`, never both.** Two publishers on
`/arm_controller/command` is two controllers fighting, and the symptom looks
like an unstable gain rather than like what it is.

`alpha:=0.0` gives the baseline arm through this same node and this same code
path — which is the point.

---

## Things that will bite

**Never `pip install torch`.** This host runs `torch 2.0.0+nv23.05`, the
NVIDIA CUDA build. Any resolver allowed to satisfy a torch dependency replaces
it with a CPU wheel and nothing raises. SAC is written out in this package for
that reason. If a package needs torch, install `--no-deps`, then verify:

```bash
python3 -c "import torch; print(torch.cuda.is_available())"
```

**A timing number needs pinned clocks.** `sudo nvpmodel -m 0 && sudo
jetson_clocks --fan`, applied by a human — `sudo` needs a password here, and
`jetson_clocks` is not sticky across boots. Every result file this package
writes records the observed `scaling_governor`; one that says `schedutil` is
not admissible.

**A checkpoint carries its observation layout and its config hash.** A layout
mismatch is refused outright — it would feed the network the wrong field in
every slot and still produce a plausible command. A config mismatch is loaded
with a warning that names both hashes and publishes them on `~residual_state`.

**The residual is not a substitute for calibration.** The tick↔angle map is
still unmeasured and is the single biggest source of error in this system. A
residual trained on hardware would learn to compensate for it — making the arm
work and the model permanently wrong. Measure it first (README Calibration A).
