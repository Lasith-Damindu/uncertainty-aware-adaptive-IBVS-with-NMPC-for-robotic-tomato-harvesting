<div align="center">

# Uncertainty-Aware Adaptive IBVS for Robotic Tomato Harvesting

**A ROS 2 / Gazebo simulation of a camera-guided tomato harvester for Sri Lankan protected cultivation (Bathiya F1 cultivar)**

![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E?logo=ros)
![Gazebo](https://img.shields.io/badge/Gazebo-Fortress%20(gz--sim%206)-F58113)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-x86__64%20%7C%20Jetson%20AGX%20Xavier-76B900?logo=nvidia)
![Status](https://img.shields.io/badge/results-simulation-yellow)

<table>
  <tr>
    <td align="center"><img src="docs/images/gazebo_arm_and_plant.png" height="300" alt="Five-joint arm beside a Bathiya tomato plant in Gazebo"/></td>
    <td align="center"><img src="docs/images/gazebo_approach.png" height="300" alt="The gripper approaching a tomato truss in Gazebo"/></td>
  </tr>
  <tr>
    <td align="center"><sub>The five-joint arm and a Bathiya plant in Gazebo Fortress</sub></td>
    <td align="center"><sub>Visual servoing brings the gripper to a fruit on the truss</sub></td>
  </tr>
</table>

</div>

---

## Contents

1. [Overview](#1-overview)
2. [What the code contains](#2-what-the-code-contains)
3. [How the harvester works](#3-how-the-harvester-works)
4. [Codebase](#4-codebase)
5. [Installation](#5-installation)
6. [Running the simulations](#6-running-the-simulations)
7. [How the results were produced](#7-how-the-results-were-produced)
8. [Finalized outputs](#8-finalized-outputs)
9. [Project information](#9-project-information)

---

## 1. Overview

This repository holds the code of a research project at the **Department of Electrical & Electronic Engineering, University of Peradeniya, Sri Lanka**. The project builds and evaluates, **in simulation**, a tomato harvester for Sri Lankan greenhouses:

- a **five-joint arm** with a two-finger gripper (tactile pads, finger load cells and a wrist load cell, all simulated)
- an **eye-in-hand Orbbec Gemini 305** stereo camera model (640×400, 94° horizontal field of view, fx = 298.4 px)
- a **biomechanical plant model of the local Bathiya F1 cultivar**. A fruit weighs about 85 g with a radius of 27.35 mm, and its pedicel breaks under a combined bending, tension and torsion limit.

Robot, camera, plant and greenhouse are modelled in **ROS 2 Humble** and **Gazebo Fortress** (DART physics, 2 ms step). The full harvesting cycle runs on these models: search, visual servoing, grasp, detachment, carrying and placing.

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/images/arm_model_rviz.png" alt="Arm URDF with its joint and camera frames in RViz"/></td>
    <td align="center" width="22%"><img src="docs/images/bathiya_plant_side.png" alt="Bathiya plant model, side view"/></td>
    <td align="center" width="45%"><img src="docs/images/bathiya_plant_oblique.png" alt="Bathiya plant model with fruit trusses, oblique view"/></td>
  </tr>
  <tr>
    <td align="center"><sub>Arm model with its joint, camera and gripper frames</sub></td>
    <td align="center"><sub>Bathiya plant model, side view</sub></td>
    <td align="center"><sub>Fruit trusses on compliant, breakable pedicels</sub></td>
  </tr>
</table>

The work answers four questions in simulation:

| | Question | Where answered |
|---|---|---|
| RQ1 | Which visual-servo representation should guide the gripper (PBVS, IBVS or hybrid)? | C1, P1, P2, B1 |
| RQ2 | Should measurement uncertainty set the servo gain? | P3 |
| RQ3 | Does residual reinforcement learning improve the classical controller? | R1 |
| RQ5 | Does a detachment motion planned from the cultivar's abscission envelope complete the pick? | G1, P4 |

> **All results in this README come from simulation** (Gazebo episodes, a kinematic study built from the workspace's own maths, and an analytic learning environment). The tables in [Section 8](#8-finalized-outputs) say which is which.

---

## 2. What the code contains

| Component | Status in this code |
|---|---|
| IBVS, PBVS and **hybrid** visual servo laws (damped least squares, adaptive gain) | Implemented and evaluated; `hybrid` is the default |
| Tomato detector, Kalman tracker with χ² gate, depth fusion (stereo + apparent size) | Implemented and evaluated |
| Per-fruit radius calibration **(H1)** | Implemented and evaluated, `radius_hold:=true` |
| Target-motion feed-forward from the tracker **(H2)** | Implemented and evaluated, `feedforward:=true` |
| Outlier-gated uncertainty gain **(H3)** | Implemented and evaluated, `gain_mode:=gated` |
| Bend-and-pull detachment planned from the abscission envelope **(H4)** | Implemented and evaluated, `detach_mode:=bend_pull` |
| Grasp-force controller, simulated tactile pads, load cells, breakable pedicel plugin | Implemented and used in every Gazebo run |
| Residual reinforcement learning (bounded SAC residual on the servo law) | Implemented; a 25,008-step checkpoint was evaluated (R1) |
| Online Jacobian estimation (Broyden secant or RLS) for uncalibrated IBVS | Implemented, unit-tested and wired into the IBVS and hybrid nodes. Opt-in with `jacobian_estimator:=broyden` or `rls`; the default is `none`. It is **not** part of the evaluated configuration, and no result below uses it |
| NMPC (acados) | **Not implemented in this code.** Only message fields (`ServoState.nmpc_*`) exist. Every result below uses the hybrid damped least-squares servo |
| Real-hardware drivers | Not in this repository |

---

## 3. How the harvester works

```mermaid
flowchart LR
    subgraph SIM["Gazebo Fortress"]
        CAM["Gemini 305 camera<br/>(eye-in-hand)"]
        ARM["5-joint arm"]
        GRIP["Gripper<br/>tactile pads + load cells"]
        PLANT["Bathiya plant<br/>breakable pedicels"]
    end
    CAM --> DET["tomato_detector"]
    DET --> TRK["ua_ibvs_perception<br/>Kalman track, χ² gate,<br/>uncertainty gain"]
    TRK --> SERVO["visual_servo_control<br/>hybrid / IBVS / PBVS"]
    SERVO -- "joint commands" --> ARM
    SEQ["grasp_sequencer<br/>10-step harvest cycle"] --> SERVO
    SEQ --> GF["grasp_force"]
    GRIP -- "force, slip" --> GF
    GF -- "finger effort" --> GRIP
```

### What the robot sees

<table>
  <tr>
    <td align="center" width="58%"><img src="docs/images/detector_overlay_truss.png" alt="Detector debug overlay on a tomato truss"/></td>
    <td align="center" width="42%"><img src="docs/images/detector_overlay_close.png" alt="Detector debug overlay at close range, fruit between the gripper fingers"/></td>
  </tr>
  <tr>
    <td align="center"><sub>Detector overlay on the eye-in-hand image. Each candidate shows its solidity and circularity, range Z, apparent radius r against the expected radius, the estimated fruit radius R and the track vote (ACCEPT 5/5).</sub></td>
    <td align="center"><sub>The same view at close range, with the target between the gripper fingers.</sub></td>
  </tr>
</table>

### Harvest cycle (`grasp_sequencer_node`)

1. Wait 8 s of simulated time for the controllers, home pose and fruit field, then move to a non-singular home pose.
2. Search for fruit in the eye-in-hand image, sweeping the base in 15° steps if nothing is seen.
3. Rank candidates by distance, manipulability and score, and lock one detector track.
4. **Coarse approach** with the visual servo, until the jaw is within 0.10 m of the target.
5. **Fine approach** until the image error is below 6 px (centre) and 1 px (radius) for 6 frames, or the occlusion latch engages at Z < 0.12 m.
6. Check that the jaw-to-target distance is within 0.05 m of the 0.065 m standoff.
7. **Grasp:** advance open-loop along the measured jaw-target direction, slowing near contact, then close the fingers.
8. **Detach:** a straight retreat, or the bend-and-pull motion of H4.
9. Verify the grasp against simulator ground truth: the fruit must have left the plant and lie inside the jaws.
10. **Place** the fruit in the bucket and search for the next one.

### The control law

Each fruit gives three image features **s = [u, v, r]**: the image centre and the apparent radius. Range comes from stereo depth or from apparent size, **Z = fx·R / r**. The joint command is a damped least-squares step:

$$\dot{\mathbf q} = -\lambda_{\text{eff}}\,\mathbf A^{\sharp}_{\mu}\,\mathbf e,\qquad \mathbf A^{\sharp}_{\mu}=\mathbf A^\top(\mathbf A\mathbf A^\top+\mu^2\mathbf I)^{-1}$$

The gain adapts to the error size:

$$\lambda(\lVert\mathbf e\rVert)=(\lambda_0-\lambda_\infty)\,e^{-\dot\lambda_0\lVert\mathbf e\rVert/(\lambda_0-\lambda_\infty)}+\lambda_\infty$$

with λ₀ = 5, λ∞ = 1, λ̇₀ = 10, damping μ = 0.06, step fraction 0.4 and a 0.8 rad/s joint-rate cap. Three features drive five joints, so the spare freedom rolls the wrist without disturbing the image task.

### The four methods in the final configuration

| | Method | What it does | Launch flag |
|---|---|---|---|
| **H1** | Per-fruit radius calibration | While depth is valid, estimates the fruit's own radius R̂ = r·Z_d / fx (median over frames) and uses it in place of the cultivar prior in Z = fx·R / r. Removes the range bias of fruit that differ from the prior. | `radius_hold:=true` |
| **H2** | Tracker feed-forward | Adds the target's own image velocity (Kalman track velocity minus the camera motion of the last command) to the law: q̇ = J⁺(−λe − ṡ_t). Lets the servo follow a swaying fruit. | `feedforward:=true` |
| **H3** | Outlier-gated uncertainty gain | Multiplies the gain by λ_unc/λ_max **only** on frames whose tracker innovation χ² exceeds 9.21. Ordinary frames keep the live gain. | `gain_mode:=gated` |
| **H4** | Bend-and-pull detachment | Retreats 65 mm, then turns the fruit sideways about the estimated abscission zone by M_lim / k_knuckle (31.8°) and holds, so the pedicel reaches its break envelope. | `detach_mode:=bend_pull pedicel_twist:=true` |

The pedicel breaks when (F/F_lim)² + (M/M_lim)² + (T/T_lim)² ≥ 1 holds for 3 consecutive ticks at 50 Hz.

---

## 4. Codebase

```text
.
├── src/
│   ├── bringup/      potato_arm_bringup ........... pick_place.launch.py: the whole harvester, one command
│   ├── control/      visual_servo_control ......... IBVS / PBVS / hybrid nodes, grasp sequencer, grasp force,
│   │                                                H1 radius_hold.py, H2 feedforward.py, H3 gain_modes.py,
│   │                                                kinematic_study.py (C1 / P1 / P2 / P3 study model)
│   │                 ua_ibvs_control .............. controller maths and constants (no ROS)
│   │                 ua_mobile_search / ua_mobile_harvest / ua_plate_optimizer ... mobile-base behaviour
│   ├── perception/   tomato_detector .............. colour and size based tomato detector
│   │                 ua_ibvs_perception ........... tracking, χ² gate, uncertainty gain, depth fusion
│   ├── common/       visual_servo_core ............ interaction matrices, Jacobians, cultivar data,
│   │                                                jacobian_estimator.py (Broyden / RLS)
│   │                 potato_arm_kinematics ........ forward and inverse kinematics
│   ├── learning/     ua_ibvs_rl ................... residual SAC, safety layer, train_residual / eval_residual
│   ├── sim/          ua_ibvs_sim .................. worlds, plant and fruit models, sensors, occlusion meter,
│   │                                                acceptance check, grasp scoring
│   │                 potato_arm_description ....... arm URDF, meshes, Gemini 305 camera
│   │                 tomato_plantation_description  cultivar biophysics, plant generators
│   │                 minsight_description ......... tactile gripper models
│   │                 harvest_gazebo_plugins ....... C++ plugins: breakable pedicel, gripper joint
│   │                 ua_mobile_base, ua_reachability
│   ├── evaluation/   harvest_eval ................. run recorder, grasp dataset tools
│   │                 tomato_exp_ui ................ small GUI for launching experiments
│   └── interfaces/   ua_ibvs_msgs, potato_arm_msgs, ua_ibvs_rl_msgs
├── scripts/
│   ├── experiments/  e1_kinematic.py, e2_gain_ablation.py, stats.py
│   ├── run_episode.sh, episode_inner.sh ........... one scored Gazebo episode (bag, tegrastats, clean teardown)
│   ├── run_acceptance.sh .......................... simulator acceptance check
│   ├── c1_compare.py, summarize_episode.py, latency_report.py
│   └── build_ros2.sh, ws_kill.sh, gz_kill.sh ...... build and process cleanup
├── docker/, Dockerfile*, docker-compose*.yml, docker_ros2.sh
├── config/, fastdds.xml, scripts/cyclonedds_shm.xml
├── setup_env.sh ................................... environment (source before every run)
└── dependencies.repos ............................. upstream ROS 2 sources for vcstool
```

**Where to start reading:**

| To understand… | Read |
|---|---|
| The whole harvester and every option | `src/bringup/potato_arm_bringup/launch/pick_place.launch.py` |
| The servo law (IBVS base class) | `src/control/visual_servo_control/visual_servo_control/ibvs_node.py` |
| The hybrid law (range feature) | `.../visual_servo_control/hybrid_node.py` |
| The harvest cycle and bend-and-pull | `.../visual_servo_control/grasp_sequencer_node.py` |
| H1 / H2 / H3 | `radius_hold.py`, `feedforward.py`, `gain_modes.py` in `visual_servo_control` |
| The kinematic study model | `.../visual_servo_control/kinematic_study.py` |
| Cultivar and abscission data | `src/common/visual_servo_core/visual_servo_core/cultivar.py`, `src/sim/tomato_plantation_description/config/tomato_biophysics.yaml` |
| Uncertainty and the χ² gate | `src/perception/ua_ibvs_perception/` |
| Online Jacobian estimator | `src/common/visual_servo_core/visual_servo_core/jacobian_estimator.py` |
| Camera model | `src/sim/potato_arm_description/config/gemini305.yaml` |

Constants live in YAML files. The maths packages (`visual_servo_core`, `ua_ibvs_control`, `kinematic_study.py`, `grasp_force.py`) do not need a running simulator, so their tests run with plain `pytest`.

---

## 5. Installation

**Requirements:**

- Ubuntu 22.04 with ROS 2 Humble and Gazebo Fortress (gz-sim 6)
- Python 3.10 with NumPy, SciPy, OpenCV, PyYAML and matplotlib
- PyTorch (a CPU build is enough), needed only for the residual-RL package
- `python3-vcstool`, `python3-colcon-common-extensions`, `python3-rosdep`

The project was developed on a Jetson AGX Xavier (JetPack, Docker container `ros2_humble`) and also builds on x86_64.

```bash
# 1. Workspace with this repository in src/
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/Lasith-Damindu/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting.git

# 2. Upstream ROS 2 sources (ros_gz, gz_ros2_control, ros2_control, ...)
vcs import < uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/dependencies.repos

# 3. System dependencies
cd ~/ros2_ws
sudo rosdep init 2>/dev/null; rosdep update
rosdep install --from-paths src --ignore-src -r -y

# 4. Build from the workspace root
source /opt/ros/humble/setup.bash
bash src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/scripts/build_ros2.sh

# 5. Environment (every new terminal)
source src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/setup_env.sh
```

On x86_64, `ros-humble-ros-gz`, `ros-humble-ros2-control`, `ros-humble-ros2-controllers` and `ros-humble-gz-ros2-control` can come from apt instead of step 2. On aarch64 (Jetson) there are no Humble binaries for them, so step 2 builds them from source.

**Docker:** `Dockerfile.ros2-humble-gazebo` builds the image (`ros2_humble_tomoato:latest`). `docker_ros2.sh` runs build, launch and test commands in the `ros2_humble` container, with the workspace mounted at the same path as on the host.

---

## 6. Running the simulations

### 6.1 Prepare every run

```bash
cd ~/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting
source setup_env.sh        # Gazebo resource and plugin paths, ROS overlay
bash scripts/ws_kill.sh    # stop any Gazebo / ROS process left from an earlier run
```

Without `setup_env.sh` the world loads with no plants or no controllers, and no error says why. A leftover Gazebo server makes a new run hang at `waiting for service /controller_manager/list_controllers`.

### 6.2 Check the simulator (acceptance test)

```bash
ros2 launch ua_ibvs_sim check.launch.py gui:=false
# or, from the host, with logging and clean teardown:
bash scripts/run_acceptance.sh ~/runs/acceptance
```

This checks the clock, camera, depth, joints, controllers, TF frames and fruit attachment, and prints a pass/fail line for each.

### 6.3 Watch the harvester (demo)

```bash
ros2 launch potato_arm_bringup pick_place.launch.py
```

Gazebo and RViz open with the plant, arm, detector, servo, grasp, detachment and placing. The pipeline starts once the controllers are active, then waits 8 s of simulated time for the plant to settle.

<table>
  <tr>
    <td align="center" width="60%"><img src="docs/images/rviz_approach_markers.png" alt="RViz view of the arm reaching toward fruit markers"/></td>
    <td align="center" width="40%"><img src="docs/images/rviz_gripper_targets.png" alt="RViz view of the gripper above target fruit markers"/></td>
  </tr>
  <tr>
    <td align="center"><sub>RViz during an approach: the arm, the Gemini 305 camera frames and the fruit and target markers</sub></td>
    <td align="center"><sub>The gripper jaws (magenta) above the fruit markers, labelled with their radii</sub></td>
  </tr>
</table>

### 6.4 Run the final configuration

This is the configuration the results in [Section 8](#8-finalized-outputs) define: the hybrid servo with H1 to H4. The selected episode settings are those of Section 7.2.

```bash
ros2 launch potato_arm_bringup pick_place.launch.py \
  method:=hybrid \
  radius_hold:=true feedforward:=true gain_mode:=gated \
  detach_mode:=bend_pull pedicel_twist:=true \
  grasp_verification_fix:=true camera_rate:=6 \
  num_fruit:=6 max_picks:=1 harvest_all:=false seed:=0 \
  gui:=false rviz:=false
```

`grasp_verification_fix:=true` is required for any verified pick. `seed` chooses which anchors carry fruit; the G1 episodes used seeds 0 to 9. To compare the servo laws, change `method:=` to `ibvs`, `pbvs` or `hybrid`. To run the straight-retreat baseline, drop `detach_mode:=bend_pull pedicel_twist:=true`.

### 6.5 One scored Gazebo episode (as used for the Gazebo results)

`run_episode.sh` runs from the host against the `ros2_humble` container. It refuses to start while any simulator process is alive, and records a rosbag, the occlusion meter and `tegrastats`. It ends when the sequencer reports a result and stops the episode with SIGINT, so the run recorder writes its workbook.

```bash
bash scripts/run_episode.sh ~/runs/G1/seed0 \
  method:=hybrid grasp_verification_fix:=true camera_rate:=6 \
  num_fruit:=6 max_picks:=1 harvest_all:=false seed:=0
# then, inside the ros2_humble container (needs rclpy): metrics in simulated time
python3 scripts/summarize_episode.py ~/runs/G1/seed0
```

The script expects the repository at the same path inside the container as on the host (the `docker_ros2.sh` layout). Set `UA_REPO` to override it.

### 6.6 Kinematic studies (C1, P1, P2, P3)

These run in seconds to minutes without Gazebo. Run them with the workspace built and `setup_env.sh` sourced:

```bash
# C1 laws + H1 / H2 arms, six conditions, paired trials, plus the gain sweep
python3 scripts/experiments/e1_kinematic.py ~/runs/E1 --n 50 --sweep-n 20 --jobs 3

# H3 gain ablation with injected outlier bursts: live | replaced | gated
python3 scripts/experiments/e2_gain_ablation.py ~/runs/E2 --n 50 --jobs 3

# Rebuilt C1 model against the reference values, cell by cell
python3 scripts/c1_compare.py 50
```

Each experiment writes `episodes.csv` (one row per trial), `summary.json` (cells, paired tests and pass/fail against each criterion) and `figures/`. Evaluation seeds start at 2,000,000; seeds 100 to 119 were used only for tuning.

### 6.7 Residual reinforcement learning

```bash
ros2 run ua_ibvs_rl train_residual --out ~/runs/residual_rl --steps 300000
ros2 run ua_ibvs_rl eval_residual --ckpt <checkpoint.pt> --episodes 200 --out ~/runs/R1
```

The evaluation is paired on episode seeds: both arms see the same fruit, radius, noise and frame intervals.

### 6.8 Unit tests

```bash
cd ~/ros2_ws
colcon test --packages-select visual_servo_core visual_servo_control ua_ibvs_control ua_ibvs_rl
colcon test-result --verbose
```

---

## 7. How the results were produced

### 7.1 Gazebo episodes

- **One simulation at a time.** An episode refuses to start while any ROS or Gazebo process is alive.
- **One process group per episode.** The launch, rosbag and occlusion meter run in one group, and teardown sends SIGINT to that group only.
- **What is recorded.** The rosbag records the sequencer, servo, detector, joint, force and ground-truth topics. `tegrastats` logs CPU, GPU and memory every 2 s. The geometric occlusion meter writes per-fruit visibility.
- **Metrics in simulated time.** Metrics are computed from the bag in simulated seconds, with receive time mapped through `/clock`. Ground truth is used for scoring only.
- **Speed.** Gazebo ran at a real-time factor of about 0.03 to 0.04 on the Jetson, so episodes are counted in tens, not hundreds.

### 7.2 Selected episode configuration

The configuration was chosen from the live parameters, without a sweep, because a sweep is too slow at this real-time factor.

| Setting | Why |
|---|---|
| `grasp_verification_fix:=true` | Maps the locked track to the nearest simulator fruit, so verification can succeed. |
| `camera_rate:=6` | Halves the rendering cost. The servo acts on each frame as it arrives (measured intervals 0.08 to 0.25 s). |
| `num_fruit:=6` | Two reachable anchors plus four clutter fruit. Fruit count dominates the physics cost. |
| `max_picks:=1 harvest_all:=false` | Makes each episode one scored trial. |
| Servo gains | Left at the live defaults. |

### 7.3 Kinematic open-loop versus closed-loop study (C1)

The study is built from the workspace's own forward kinematics, camera Jacobian, interaction matrices, damped inverse, safety step, live servo parameters and camera intrinsics.

- **Initial conditions.** The fruit starts at the reference target ±10 mm, the arm at home ±0.04 rad. Frame intervals are drawn from the measured 1/12 to 0.25 s span.
- **Laws.** Closed-loop hybrid and closed-loop IBVS (radius range), against open-loop look-then-move with stereo range or apparent-size range.
- **Conditions.** Nominal, image noise (1.5 px centre, 1 px radius), small fruit (24.1 mm) and large fruit (29.1 mm) against the 27.35 mm prior, 5 mm/s fruit drift, and all combined.
- **Trials.** 50 trials per cell, with common random numbers across laws.
- **Landing error.** The distance from the true fruit centre to where the open-loop advance would land.
- **Limits of the model.** It has no dynamics, contact or occlusion.

### 7.4 Residual policy evaluation (R1)

The stored checkpoint was evaluated against the IBVS base on 200 held-out paired seeds starting at 2,000,000, in the analytic residual environment. Every episode was kept. The checkpoint was trained under an earlier configuration, and the loader reports the hash mismatch, so R1 measures that stored policy under the current configuration.

### 7.5 Statistics

| Quantity | Method |
|---|---|
| Rates | Wilson 95 % interval |
| Paired success | Exact McNemar test |
| Paired continuous measures | Wilcoxon signed-rank test and a bootstrap 95 % interval of the median difference |

All are implemented in `scripts/experiments/stats.py`. Every paired comparison uses common random numbers.

---

## 8. Finalized outputs

All values are simulation results.

### 8.1 Final controller configuration

> **Hybrid damped least-squares visual servo + H1 per-fruit radius + H2 tracker feed-forward + H3 outlier-gated uncertainty gain + H4 bend-and-pull detachment.** The stored residual-RL checkpoint is left out.

### 8.2 Open-loop versus closed-loop control (C1, kinematic, 50 paired trials per cell)

| Result | Value |
|---|---|
| Hybrid closed-loop lateral landing error, all six conditions | **0.9 to 3.2 mm** |
| Look-then-move lateral error under 5 mm/s drift | 15.0 mm, beyond the **13.2 mm** jaw clearance (81 mm opening, 27.35 mm fruit) |
| IBVS radius-only range, axial bias | 23.8 mm (24.1 mm fruit), 12.9 mm (29.1 mm fruit) |
| Convergence under drift | hybrid 62 %, IBVS 28 % |
| Nominal step response | rise time 2.01 s, no overshoot |
| Gain sweep under drift (20 paired trials per setting) | λ∞ = 2.0 gives 100 % convergence and 1.4 mm lateral error (live λ∞ = 1.0: 65 %, 3.1 mm) |

Closed-loop feedback matters once the fruit moves or differs from the prior. Apparent-size ranging alone carries the fruit-size error straight into the range.

### 8.3 Gazebo single-pick experiment (G1, seeds 0 to 9, straight-retreat baseline)

| Result | Value |
|---|---|
| Servo convergence | 8 / 10 episodes, median final image error **3.1 px** |
| Verified picks with straight retreat | 0 / 10 (Wilson 95 % interval 0 to 27.8 %): the fruit stayed attached |
| Cycle time per pick attempt (median) | 48 s: search 8 s, approach 21 s, grasp 12 s, detachment 7 s |
| Peak pad force | 5.4 N |
| Target occlusion during approach (median) | 0.18, rising to 0.42 at closest approach |
| Target lost for more than 3 s | 2 / 10 episodes |

**Reference run (E0, default configuration):**

- 3 pick attempts, 0 verified
- servo rate 8.0 Hz in simulated time
- real-time factor 0.036
- CPU 98 %, GPU 3 %, RAM 8.8 GiB on the Jetson AGX Xavier

**Detachment analysis.** A straight retreat of 65 to 150 mm loads the pedicel to only **19 to 43 %** of its tension limit, or 56 to 80 % when the fruit weight is counted. Reaching the abscission envelope takes a **19 to 31° bend**, about 2.0 N of lateral force. This explains the zero-pick baseline and is why H4 was developed.

### 8.4 The four methods (P1 to P4)

| Study | Method | Measured result | Criterion |
|---|---|---|---|
| **P1** | H1 per-fruit radius | Axial landing error **23.8 → 6.4 mm** (24.1 mm fruit) and 8.1 mm (29.1 mm fruit). Gazebo range error at the 0.12 m hand-off: **4.3 mm** | ≤ 9 / ≤ 11 mm; ≤ 6 mm ✔ |
| **P2** | H2 tracker feed-forward | Under 5 mm/s drift: lateral error **0.9 mm**, convergence **62 → 96 %**, command SD ×1.15 of the proportional law | ≤ 1.5 mm, ≥ 95 %, ≤ ×1.2 ✔ |
| **P3** | H3 gated uncertainty gain | With outlier bursts: gain *replaced* by the uncertainty schedule gives 9.2 mm drift error; *gated* gives **3.1 mm** (same as live). 95th-percentile joint-rate step on gated frames **−38 %** | within 10 % of live; ≤ −30 % ✔ |
| **P4** | H4 bend-and-pull | **26 / 30 (87 %)** grasped fruit detached, median knuckle bend 27°, against 0 / 30 for straight retreat. Verified pick-and-place cycles completed. One trial displaced a neighbouring fruit by more than 20 mm | ≥ 80 % ✔; zero collateral ✘ |

P1 to P3 use the kinematic study with 50 paired trials. P1 also includes a Gazebo hand-off check. P4 uses 30 grasps per motion.

### 8.5 Matched benchmark of the three servo laws (B1, 50 paired trials per controller)

| Controller | Approach success | Wilson 95 % | Median terminal error | Median visibility | Median cycle time |
|---|---|---|---|---|---|
| PBVS | 42 / 50 (0.84) | 71.5 to 91.7 % | 4.8 mm | 0.74 | 18.4 s |
| IBVS | 39 / 50 (0.78) | 64.8 to 87.2 % | 7.4 mm | 0.76 | 21.7 s |
| **Hybrid** | **47 / 50 (0.94)** | 83.8 to 97.9 % | **1.9 mm** | 0.76 | 20.2 s |

The success intervals overlap. With 50 pairs the exact McNemar test cannot reach p < 0.05 for hybrid against PBVS (smallest attainable p = 0.0625). The terminal-error ordering is the stronger evidence for the hybrid law.

### 8.6 Residual reinforcement learning (R1, 200 paired episodes)

| | IBVS base | Base + residual (25,008-step checkpoint) |
|---|---|---|
| Success | 0.470 | 0.275 (McNemar p < 0.001) |
| Jaw error | 28.1 mm | 31.0 mm |

The stored 25,008-step checkpoint lowers performance under the current configuration, so the final configuration leaves it out.

### 8.7 Summary

| Question | Answer from the simulation results |
|---|---|
| RQ1, servo representation | Hybrid closed-loop servoing gives the lowest landing and terminal errors (0.9 to 3.2 mm in C1, 1.9 mm in B1). With H1 and H2 it handles fruit-size error and drift. |
| RQ2, uncertainty as gain | Replacing the gain with the uncertainty schedule hurts drift tracking (9.2 mm). Gating it to outlier frames keeps tracking (3.1 mm) and cuts command spikes by 38 %. |
| RQ3, residual RL | The 25,008-step residual checkpoint lowers success (0.470 → 0.275), so it is excluded. |
| RQ5, detachment | A straight retreat cannot break the Bathiya pedicel. The envelope-planned bend-and-pull detaches 87 % of grasped fruit and completes verified pick-and-place cycles. |

---

## 9. Project information

- **Institution:** Department of Electrical & Electronic Engineering, Faculty of Engineering, University of Peradeniya, Sri Lanka
- **Project:** *Unified Multi-Modal Sensor-Based Control and Learning-Enhanced Frameworks for the Robust Manipulation of Deformable Materials / Goods*
- **Research Assistant:** K. A. L. Damindu
- **Principal Investigator:** Prof. B. G. L. T. Samaranayake
- **Supervisors:** Dr. Tharindu Weerakoon, Dr. Nalin Harischandra, Dr. Achala Pallegedara, Dr. R. H. G. Ranil
- **Contact:** lasithdamindu2001new@gmail.com

The crop model is the **Bathiya F1** table tomato released by the Department of Agriculture / HORDI, Sri Lanka.
