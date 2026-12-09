# minsight_description

ROS 2 description + Gazebo model + RViz config for **Minsight**, the fingertip-sized
vision-based tactile sensor from MPI-IS (Andrussow, Sun, Kuchenbecker, Martius, 2023 —
https://github.com/martius-lab/Minsight-sensor).

Targeted at **ROS 2 Jazzy** on Ubuntu 24.04 with **Gazebo Harmonic** (`gz-sim`) and
`ros_gz`. It also works on Humble + Fortress with the usual `ign`/`gz` plugin renames.

## 1. Mesh

The visual mesh is generated from the 3D model in this project:

1. Open `minsight-sensor.html`, click **Download GLB** (or **OBJ + MTL**).
2. Put the file in `minsight_description/meshes/minsight_sensor.glb`.

The mesh is authored in metres, y-up, origin at the mounting-flange bottom face — the
URDF applies `rpy="-1.5708 0 0"` on the visual to bring it into ROS z-up.
Collision uses primitives (cylinder + capsule), not the mesh, so contact stays stable.

## 2. Build

```bash
cd ~/ros2_ws/src && cp -r /path/to/minsight_description .
cd ~/ros2_ws && rosdep install --from-paths src -yi
colcon build --packages-select minsight_description
source install/setup.bash
```

## 3. RViz only

```bash
ros2 launch minsight_description view_minsight.launch.py
```

## 4. Gazebo + bridge + RViz

```bash
ros2 launch minsight_description gazebo_minsight.launch.py
ros2 topic echo /minsight/contacts
ros2 topic echo /minsight/wrench
ros2 run rqt_image_view rqt_image_view /minsight/image_raw
```

| Topic | Type | Rate | Notes |
|---|---|---|---|
| `/minsight/image_raw` | `sensor_msgs/Image` | 60 Hz | internal 384x384 fisheye — the network input |
| `/minsight/contacts` | `ros_gz_interfaces/Contacts` | 60 Hz | dome contact points |
| `/minsight/wrench` | `geometry_msgs/Wrench` | 200 Hz | ground-truth force at the mount |

## 5. Parallel sliding two-finger tactile gripper

`duino_slide_gripper.urdf.xacro` is a **parallel sliding** gripper for the Duino
6-DOF arm flange: a servo drives a pinion between two racks, moving two carriages on
twin linear rails, so the fingers translate instead of pivoting and the gel pads stay
parallel through the whole stroke. Each finger carries a **blade vision-tactile sensor
(DM-Tac X class: 41 x 24 x 18 mm, 20 x 15 mm gel pad, 640x480 camera, 120 Hz)** —
macro in `dm_tac_x.urdf.xacro` / `dm_tac_x.gazebo.xacro`.

The earlier pivoting version is still in `duino_claw.urdf.xacro` if you need it;
swap the fingertip Minsight in by calling `<xacro:minsight>` in place of
`<xacro:dm_tac_x>` — the mount origins are the only difference.

| | |
|---|---|
| Finger joints | `claw_left_finger_joint` (driven, prismatic), `claw_right_finger_joint` (mimic, x1 on the -x axis) |
| Range | 0 - 0.030 m travel = 0 mm to 60 mm pad gap |
| Approach axis | +z; fingers slide along x |
| TCP | `claw_grasp_frame` |

```bash
ros2 launch minsight_description view_claw.launch.py       # RViz + finger slider
ros2 launch minsight_description gazebo_claw.launch.py     # Gazebo + controllers
ros2 action send_goal /claw_controller/gripper_cmd \
  control_msgs/action/GripperCommand "{command: {position: 0.008, max_effort: 25.0}}"
```

Per-finger topics: `/dmtac/left/image_raw`, `/dmtac/left/contacts`,
`/dmtac/left/wrench` and the `right` equivalents. The gripper's own visual is
primitives (no mesh needed); sensors are primitives too, so nothing has to be exported
to run it.
Export a whole-claw mesh from `minsight-gripper.html` (the blade-claw viewer) if you
want a single visual mesh instead of primitives.

Mimic joints: RViz/robot_state_publisher honour `<mimic>` directly; in Gazebo the
rack-and-pinion coupling is enforced by the `gz_ros2_control` mimic parameters in
`claw_standalone.urdf.xacro`. On Fortress/Humble use the `ign_ros2_control`
plugin names instead.

## 6. Mounting on an arm

```xml
<xacro:include filename="$(find minsight_description)/urdf/minsight.urdf.xacro"/>
<xacro:minsight prefix="finger1_" parent="wrist_3_link">
  <origin xyz="0 0 0.01" rpy="0 0 0"/>
</xacro:minsight>
```

Frames provided: `<prefix>base` (mount face), `<prefix>tip` (dome apex, the TCP for
contact tasks), `<prefix>camera_optical`.

## 7. Force-map visualisation

The upstream repo publishes Minsight's inferred 3D force map from its ROS nodes.
Wrap that output as a `visualization_msgs/MarkerArray` of arrows on
`/minsight/force_map_markers`, parented to `<prefix>base` — the RViz config already
has that display enabled. In sim, drive the same display from `/minsight/contacts`
so the RViz view is identical whether you run the real sensor or Gazebo.

## 8. Notes / limits

- Gazebo cannot reproduce the photometric-stereo imaging of the real sensor; the sim
  camera gives you a plausible stand-in, not calibration-grade data. Train on real data
  from the upstream repo, use sim for integration and control loops.
- Elastomer softness is approximated by contact stiffness/damping (`kp`/`kd`), not a
  deformable body. For true shell deformation use a soft-body sim (SOFA, MuJoCo flex).
- Mass, inertia and shell stiffness are engineering estimates — refine against the
  published CAD in the upstream repo if you need dynamic fidelity.
