"""Floating-jaw grasp bench: an SDF world DERIVED from the arm's URDF.

The bench isolates the fruit layer from arm planning and perception so a
variety x ripeness x wet x acceleration sweep is affordable. Its only purpose
is to reproduce THE JAW: so every jaw quantity is read from the expanded URDF
(potato_arm.urdf.xacro through xacro), never restated --
  finger collision boxes, inertials, joint origins, axes, limits, effort
  limits, damping and friction, and the pads' <gazebo> mu1/mu2.
What the bench ADDS, and how it differs from the arm:
  * the jaw rides an X (transport) and Z (lift) prismatic carriage driven by
    JointController velocity commands, so an acceleration profile is imposed
    exactly instead of through the arm's dynamics;
  * fingers are FORCE commanded (ApplyJointForce), which the arm cannot do
    until its ros2_control gripper interface is changed (CHANGELOG FL-4);
  * the tool axis (jaw z) points along world +x and the fingers close along
    world y, so gravity loads the pads TANGENTIALLY, as in the arm's
    horizontal side grasp;
  * the fruit is spawned on a static pedestal instead of a pedicel.
"""
import math
import re
import xml.etree.ElementTree as ET

WORLD = "fruit_bench"
JAW = "jaw"
FINGER_JOINTS = ("gripper", "gripper_mimic")
PAD_LINKS = ("left_finger_link", "right_finger_link")
#: Jaw centre height above the ground plane, and the carriage's travel limits.
#: Bench layout choices, not jaw properties.
JAW_Z0 = 0.30
CARRIAGE_LIMIT_M = 1.0

# STAMPED KINEMATICS. The bridged dynamic_pose TFMessage carries ZERO stamps
# (Gazebo stamps only the Pose_V header, which TFMessage has no field for), so
# a pose history timed by arrival turns executor latency into motion: MEASURED
# under 4-shard load, peak "acceleration" 2.5x the command at the median and
# up to 18x, from a jaw that moved 3.6 mm per sample like clockwork. These two
# streams carry per-sample sim stamps (MEASURED, Fortress 6.18):
#   jaw:   PosePublisher, link poses relative to the jaw model
#   fruit: OdometryPublisher, model world pose (PosePublisher on a top-level
#          model publishes only its link relative to itself: constant)
JAW_POSE_TOPIC = "/model/%s/pose" % JAW
FRUIT_ODOM_TOPIC = "/bench/fruit_odom"
#: CHOICE: 2.5x the 100 Hz control rate, so a 0.05 s window holds ~12 samples.
POSE_HZ = 250


def fruit_odom_plugin(hz=POSE_HZ, topic=FRUIT_ODOM_TOPIC):
    """Plugin XML for fruit_model.fruit_sdf(plugins=...): stamped world pose.
    topic: FRUIT_ODOM_TOPIC, or a pooled variant's own topic."""
    return ('<plugin filename="ignition-gazebo-odometry-publisher-system" '
            'name="ignition::gazebo::systems::OdometryPublisher">'
            '<odom_publish_frequency>%g</odom_publish_frequency><dimensions>3</dimensions>'
            '<odom_topic>%s</odom_topic><odom_frame>world</odom_frame></plugin>'
            % (hz, topic))


def _f(s):
    return [float(v) for v in s.split()]


def jaw_from_urdf(urdf_xml):
    """Everything the bench needs about the jaw, read from the expanded URDF."""
    root = ET.fromstring(urdf_xml)
    out = {"fingers": []}
    gz = {}
    for g in root.findall("gazebo"):
        ref = g.get("reference")
        if ref in PAD_LINKS:
            # A link can carry several <gazebo> blocks (friction in one, the
            # contact sensor in another): merge, never overwrite.
            gz.setdefault(ref, {}).update(
                {k: float(g.find(k).text) for k in ("mu1", "mu2") if g.find(k) is not None})
    for jn, ln in zip(FINGER_JOINTS, PAD_LINKS):
        j = root.find("./joint[@name='%s']" % jn)
        lk = root.find("./link[@name='%s']" % ln)
        org = j.find("origin")
        lim = j.find("limit")
        dyn = j.find("dynamics")
        col = lk.find("collision")
        inert = lk.find("inertial")
        I = inert.find("inertia")
        out["fingers"].append(dict(
            joint=jn, link=ln,
            joint_xyz=_f(org.get("xyz", "0 0 0")), joint_rpy=_f(org.get("rpy", "0 0 0")),
            axis=_f(j.find("axis").get("xyz")),
            lower=float(lim.get("lower")), upper=float(lim.get("upper")),
            effort=float(lim.get("effort")), velocity=float(lim.get("velocity")),
            damping=float(dyn.get("damping", 0.0)) if dyn is not None else 0.0,
            friction=float(dyn.get("friction", 0.0)) if dyn is not None else 0.0,
            box=_f(col.find("geometry/box").get("size")),
            box_xyz=_f(col.find("origin").get("xyz", "0 0 0")),
            mass=float(inert.find("mass").get("value")),
            inertia=[float(I.get(k)) for k in ("ixx", "iyy", "izz")],
            mu=gz.get(ln, {}).get("mu1"), mu2=gz.get(ln, {}).get("mu2")))
    if any(f["mu"] is None for f in out["fingers"]):
        raise ValueError("pad friction <mu1> missing from the URDF's <gazebo> "
                         "blocks for %s" % [f["link"] for f in out["fingers"]])
    return out


def _link(name, pose, mass, inertia, body="", static_pose_rel=None):
    rel = ' relative_to="%s"' % static_pose_rel if static_pose_rel else ""
    return ('<link name="%s"><pose%s>%s</pose><inertial><mass>%.9g</mass><inertia>'
            '<ixx>%.9g</ixx><iyy>%.9g</iyy><izz>%.9g</izz></inertia></inertial>%s</link>'
            % (name, rel, pose, mass, inertia[0], inertia[1], inertia[2], body))


CAMERA_TOPIC = "/bench/camera"


def camera_sdf(cam, cam_x):
    """Static RGB-D camera on the approach axis, looking along world -x at the
    fruit, as the eye-in-hand camera does at standoff. `cam` is
    gemini305.yaml's dict: resolution and noise are its `sim` block, the FOV
    its colour hfov, the near clip its operating floor x near_clip_fraction."""
    sim, col, rng = cam["sim"], cam["color"], cam["range"]
    near = rng["operating_min_m"] * sim["near_clip_fraction_of_min_range"]
    return (
        '<model name="bench_camera"><static>true</static>'
        '<pose>%g 0 %g 0 0 %.9g</pose><link name="l">'
        '<sensor name="rgbd" type="rgbd_camera"><always_on>true</always_on>'
        '<update_rate>10</update_rate><camera><horizontal_fov>%.9g</horizontal_fov>'
        '<image><width>%d</width><height>%d</height><format>R8G8B8</format></image>'
        '<clip><near>%g</near><far>%g</far></clip></camera><topic>%s</topic></sensor>'
        '</link></model>'
        % (cam_x, JAW_Z0, math.pi, math.radians(col["hfov_deg"]), sim["width"],
           sim["height"], near, sim["far_clip_m"], CAMERA_TOPIC.lstrip("/")))


def lighting_sdf(light):
    """Scene ambient + lights for one lighting condition (fruit_perception.yaml)."""
    out = ['<scene><ambient>%s</ambient><background>%s</background></scene>'
           % (" ".join("%g" % v for v in light["ambient"] + [1.0]),
              " ".join("%g" % v for v in light["background"] + [1.0]))]
    for i, L in enumerate(light["lights"]):
        dif = " ".join("%g" % v for v in L["diffuse"] + [1.0])
        if L["type"] == "directional":
            out.append('<light type="directional" name="l%d"><cast_shadows>%s</cast_shadows>'
                       '<diffuse>%s</diffuse><specular>0.2 0.2 0.2 1</specular>'
                       '<direction>%s</direction></light>'
                       % (i, str(L.get("shadows", False)).lower(), dif,
                          " ".join("%g" % v for v in L["direction"])))
        else:
            out.append('<light type="point" name="l%d"><pose>%s 0 0 0</pose>'
                       '<cast_shadows>false</cast_shadows><diffuse>%s</diffuse>'
                       '<specular>0.1 0.1 0.1 1</specular><attenuation><range>3</range>'
                       '<constant>0.3</constant><linear>0.2</linear><quadratic>0.05'
                       '</quadratic></attenuation></light>'
                       % (i, " ".join("%g" % v for v in L["pose"]), dif))
    return "".join(out)


def backdrop_sdf(rgb, x):
    """Leaf-coloured wall behind the fruit, so a green fruit is seen against
    green, as in the canopy. Colour = tomato_biophysics.yaml leaf.rgb."""
    c = " ".join("%g" % v for v in list(rgb) + [1.0])
    return ('<model name="backdrop"><static>true</static><pose>%g 0 %g 0 0 0</pose>'
            '<link name="l"><visual name="v"><geometry><box><size>0.01 1.5 1.0</size>'
            '</box></geometry><material><ambient>%s</ambient><diffuse>%s</diffuse>'
            '</material></visual><collision name="c"><geometry><box><size>0.01 1.5 1.0'
            '</size></box></geometry></collision></link></model>' % (x, JAW_Z0, c, c))


ROLL_JOINT = "jaw_roll"


def roll_cmd_topic():
    # set explicitly: the plugin's default ".../0/cmd_pos" is not a legal ROS
    # topic name (a token may not start with a digit)
    return "/model/%s/joint/%s/cmd_pos" % (JAW, ROLL_JOINT)


#: hanging rig (v6 step H): the carriage turns about a vertical axis through
#: the jaw model's origin, so each fruit is approached radially
YAW_JOINT = "carriage_yaw"


def yaw_cmd_topic():
    return "/model/%s/joint/%s/cmd_pos" % (JAW, YAW_JOINT)


def ref_patch_sdf(patch):
    """Visual-only, static grey card beside the fruit, facing the camera: the
    known reference for fruit_perception's 'patch' white balance. `patch` is
    fruit_perception.yaml's ref_patch block (albedo, size, position)."""
    c = " ".join("%g" % v for v in list(patch["albedo_rgb"]) + [1.0])
    x, y, z = patch["position_m"]
    return ('<model name="ref_patch"><static>true</static><pose>%g %g %g 0 0 0</pose>'
            '<link name="l"><visual name="v"><geometry><box><size>0.002 %g %g</size></box>'
            '</geometry><material><ambient>%s</ambient><diffuse>%s</diffuse>'
            '<specular>0 0 0 1</specular></material></visual></link></model>'
            % (x, y, z + JAW_Z0, patch["size_m"], patch["size_m"], c, c))


def white_light_sdf(wl, cam_x):
    """Active white illumination at the camera (a ring light): a point light
    offset from the lens. Lighting changes only the image, so 'on during
    capture only' and 'always on' are the same experiment in this bench."""
    dx, dy, dz = wl["offset_m"]
    return ('<light type="point" name="white_light"><pose>%g %g %g 0 0 0</pose>'
            '<cast_shadows>false</cast_shadows><diffuse>%s 1</diffuse>'
            '<specular>0.05 0.05 0.05 1</specular><attenuation><range>3</range>'
            '<constant>0.3</constant><linear>0.2</linear><quadratic>0.05</quadratic>'
            '</attenuation></light>'
            % (cam_x + dx, dy, JAW_Z0 + dz, " ".join("%g" % v for v in wl["diffuse"])))


def with_pad_width(jaw, pad_width_m):
    """A copy of the jaw whose pads are pad_width_m wide (the collision box's
    x, the dimension fruit_model.pad_width_from_urdf reads). Simulation
    option for the pad A/B; the URDF is not changed."""
    out = dict(jaw, fingers=[dict(f, box=[pad_width_m] + list(f["box"][1:]))
                             for f in jaw["fingers"]])
    return out


def jaw_model_sdf(jaw, roll_joint=False, jaw_pose=None, carriage_y=False,
                  carriage_yaw=False, carriage_limit_m=CARRIAGE_LIMIT_M):
    """The floating jaw model alone: carriage x (optional y) and z, optional
    wrist roll, two force-controlled fingers with contact-sensed pads, its
    joint controllers, joint-state and pose publishers. Shared by the bench
    world and the hanging-fruit rig (v6 step H). carriage_yaw: a position-
    controlled revolute joint about the model's vertical axis below the x
    slide (the rig); carriage_limit_m: travel of each slide."""
    fingers = []
    plugins = []
    for i, f in enumerate(jaw["fingers"]):
        pad = "pad_%s" % ("l" if i == 0 else "r")
        bx, by, bz = f["box"]
        fingers.append(
            _link(f["link"], "%g %g %g %g %g %g" % tuple(f["joint_xyz"] + f["joint_rpy"]),
                  f["mass"], f["inertia"],
                  '<collision name="%s_collision"><pose>%g %g %g 0 0 0</pose><geometry>'
                  '<box><size>%g %g %g</size></box></geometry><surface><friction><ode>'
                  '<mu>%g</mu><mu2>%g</mu2></ode></friction></surface></collision>'
                  '<visual name="v"><pose>%g %g %g 0 0 0</pose><geometry><box><size>'
                  '%g %g %g</size></box></geometry><material><diffuse>0.6 0.1 0.6 1'
                  '</diffuse></material></visual>'
                  '<sensor name="%s_contact" type="contact"><always_on>true</always_on>'
                  '<update_rate>200</update_rate>'
                  '<contact><collision>%s_collision</collision></contact></sensor>'
                  % (pad, *f["box_xyz"], bx, by, bz, f["mu"], f["mu2"] or f["mu"],
                     *f["box_xyz"], bx, by, bz, pad, pad),
                  static_pose_rel="jaw_center_link")
            + '<joint name="%s" type="prismatic"><parent>jaw_center_link</parent>'
              '<child>%s</child><axis><xyz>%g %g %g</xyz><limit><lower>%g</lower>'
              '<upper>%g</upper><effort>%g</effort><velocity>%g</velocity></limit>'
              '<dynamics><damping>%g</damping><friction>%g</friction></dynamics></axis>'
              '</joint>'
            % (f["joint"], f["link"], *f["axis"], f["lower"], f["upper"], f["effort"],
               f["velocity"], f["damping"], f["friction"]))
        plugins.append(
            '<plugin filename="ignition-gazebo-apply-joint-force-system" '
            'name="ignition::gazebo::systems::ApplyJointForce"><joint_name>%s'
            '</joint_name></plugin>' % f["joint"])
    for j in ("carriage_x",) + (("carriage_y",) if carriage_y else ()) + ("carriage_z",):
        plugins.append(
            '<plugin filename="ignition-gazebo-joint-controller-system" '
            'name="ignition::gazebo::systems::JointController"><joint_name>%s'
            '</joint_name></plugin>' % j)
    plugins.append('<plugin filename="ignition-gazebo-joint-state-publisher-system" '
                   'name="ignition::gazebo::systems::JointStatePublisher"/>')
    plugins.append(
        '<plugin filename="ignition-gazebo-pose-publisher-system" '
        'name="ignition::gazebo::systems::PosePublisher"><publish_link_pose>true'
        '</publish_link_pose><publish_nested_model_pose>false</publish_nested_model_pose>'
        '<publish_collision_pose>false</publish_collision_pose><publish_visual_pose>false'
        '</publish_visual_pose><publish_sensor_pose>false</publish_sensor_pose>'
        '<use_pose_vector_msg>true</use_pose_vector_msg><update_frequency>%g'
        '</update_frequency></plugin>' % POSE_HZ)
    heavy = (1.0, (0.01, 0.01, 0.01))
    lim = ('<limit><lower>%g</lower><upper>%g</upper></limit>'
           % (-carriage_limit_m, carriage_limit_m))
    # Chain: world -fixed-> base -x-> slide_x -z-> slide_z -fixed->
    # jaw_center_link, whose z (tool axis) points along world +x (pitch +90).
    jx, jy, jz, jyaw = jaw_pose if jaw_pose is not None else (0.0, 0.0, JAW_Z0, 0.0)
    z_parent = "slide_y" if carriage_y else "slide_x"
    jaw_model = (
        '<model name="%s"><pose>%.9g %.9g %.9g 0 0 %.9g</pose>' % (JAW, jx, jy, jz, jyaw)
        + _link("base", "0 0 0 0 0 0", *heavy)
        + (_link("slide_r", "0 0 0 0 0 0", *heavy) if carriage_yaw else "")
        + _link("slide_x", "0 0 0 0 0 0", *heavy)
        + (_link("slide_y", "0 0 0 0 0 0", *heavy) if carriage_y else "")
        + _link("slide_z", "0 0 0 0 0 0", *heavy)
        + _link("jaw_center_link", "0 0 0 0 %.9g 0" % (math.pi / 2), *heavy)
        + "".join(fingers)
        + '<joint name="world_fix" type="fixed"><parent>world</parent>'
          '<child>base</child></joint>'
        + ('<joint name="%s" type="revolute"><parent>base</parent><child>slide_r</child>'
           '<axis><xyz>0 0 1</xyz><limit><lower>-3.2</lower><upper>3.2</upper></limit>'
           '</axis></joint>' % YAW_JOINT if carriage_yaw else "")
        + '<joint name="carriage_x" type="prismatic"><parent>%s</parent>'
          '<child>slide_x</child><axis><xyz>1 0 0</xyz>%s</axis></joint>'
        % ("slide_r" if carriage_yaw else "base", lim)
        + ('<joint name="carriage_y" type="prismatic"><parent>slide_x</parent>'
           '<child>slide_y</child><axis><xyz>0 1 0</xyz>%s</axis></joint>' % lim
           if carriage_y else "")
        + '<joint name="carriage_z" type="prismatic"><parent>%s</parent>'
          '<child>slide_z</child><axis><xyz>0 0 1</xyz>%s</axis></joint>' % (z_parent, lim)
        + ('<joint name="%s" type="revolute"><parent>slide_z</parent>'
           '<child>jaw_center_link</child><axis><xyz expressed_in="__model__">1 0 0'
           '</xyz><limit><lower>-3.2</lower><upper>3.2</upper></limit></axis></joint>'
           % ROLL_JOINT if roll_joint else
           '<joint name="jaw_fix" type="fixed"><parent>slide_z</parent>'
           '<child>jaw_center_link</child></joint>')
        + "".join(plugins)
        # velocity-servoed position control: stiff like the arm's joint_6 servo
        + ('<plugin filename="ignition-gazebo-joint-position-controller-system" '
           'name="ignition::gazebo::systems::JointPositionController"><joint_name>%s'
           '</joint_name><topic>%s</topic><use_velocity_commands>true</use_velocity_commands>'
           '<p_gain>10</p_gain><cmd_max>4</cmd_max><cmd_min>-4</cmd_min></plugin>'
           % (ROLL_JOINT, roll_cmd_topic()) if roll_joint else "")
        + ('<plugin filename="ignition-gazebo-joint-position-controller-system" '
           'name="ignition::gazebo::systems::JointPositionController"><joint_name>%s'
           '</joint_name><topic>%s</topic><use_velocity_commands>true</use_velocity_commands>'
           '<p_gain>10</p_gain><cmd_max>2</cmd_max><cmd_min>-2</cmd_min></plugin>'
           % (YAW_JOINT, yaw_cmd_topic()) if carriage_yaw else "")
        + "</model>")
    return jaw_model


def world_sdf(jaw, pedestal_top_z, pedestal_mu, floor_mu, step_size=0.002,
              camera=None, lighting=None, leaf_rgb=None, cam_x=0.20, backdrop_x=-0.30,
              roll_joint=False, ref_patch=None, white_light=None, dynamic_pose_hz=None,
              jaw_pose=None, carriage_y=False):
    """The bench world. `pedestal_top_z` is where the fruit's bottom rests.
    camera/lighting/leaf_rgb are optional: without them the world is the
    Phase 3 grasp bench, which renders nothing and runs faster.
    roll_joint: put a position-controlled revolute joint about the tool axis
    (world x) between the carriage and the jaw, for support grasps; without it
    the jaw is fixed to the carriage exactly as before. ref_patch /
    white_light: optional scene additions for the perception A/B.
    dynamic_pose_hz: SceneBroadcaster rate of /world/<w>/dynamic_pose/info
    (None = its default, 60 Hz).
    jaw_pose: (x, y, z, yaw) of the jaw model in the world (None = the bench's
    (0, 0, JAW_Z0, 0)); carriage_y: a third, lateral carriage axis between x
    and z (the hanging-fruit rig, v6 step H)."""
    jaw_model = jaw_model_sdf(jaw, roll_joint, jaw_pose, carriage_y)
    ped_h = pedestal_top_z
    extra = ""
    if camera is not None:
        extra += ('<plugin filename="ignition-gazebo-sensors-system" '
                  'name="ignition::gazebo::systems::Sensors">'
                  '<render_engine>ogre2</render_engine></plugin>')
        extra += camera_sdf(camera, cam_x)
    if lighting is not None:
        extra += lighting_sdf(lighting)
    if leaf_rgb is not None:
        extra += backdrop_sdf(leaf_rgb, backdrop_x)
    if ref_patch is not None:
        extra += ref_patch_sdf(ref_patch)
    if white_light is not None:
        extra += white_light_sdf(white_light, cam_x)
    jaw_model += extra
    sdf = (
        '<?xml version="1.0"?><sdf version="1.8"><world name="%s">'
        '<physics name="p" type="dart"><max_step_size>%g</max_step_size>'
        # RTF 1, NOT 0 (as fast as possible). MEASURED at RTF 0: the server
        # outran the 100 Hz controller, each velocity step was held for many
        # sim steps, and achieved jaw acceleration reached 3-9x the command.
        '<real_time_factor>1.0</real_time_factor></physics>'
        '<plugin filename="ignition-gazebo-physics-system" '
        'name="ignition::gazebo::systems::Physics"/>'
        '<plugin filename="ignition-gazebo-user-commands-system" '
        'name="ignition::gazebo::systems::UserCommands"/>'
        '<plugin filename="ignition-gazebo-scene-broadcaster-system" '
        'name="ignition::gazebo::systems::SceneBroadcaster"/>'
        '<plugin filename="ignition-gazebo-contact-system" '
        'name="ignition::gazebo::systems::Contact"/>'
        '<gravity>0 0 -9.80665</gravity>'
        '<model name="ground"><static>true</static><link name="l"><collision name="c">'
        '<geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry>'
        '<surface><friction><ode><mu>%g</mu><mu2>%g</mu2></ode></friction></surface>'
        '</collision></link></model>'
        '<model name="pedestal"><static>true</static><pose>0 0 %g 0 0 0</pose>'
        '<link name="l"><collision name="c"><geometry><box><size>0.02 0.02 %g</size>'
        '</box></geometry><surface><friction><ode><mu>%g</mu><mu2>%g</mu2></ode>'
        '</friction></surface></collision><visual name="v"><geometry><box>'
        '<size>0.02 0.02 %g</size></box></geometry></visual></link></model>'
        '%s</world></sdf>'
        % (WORLD, step_size, floor_mu, floor_mu, ped_h / 2.0, ped_h,
           pedestal_mu, pedestal_mu, ped_h, jaw_model))
    if dynamic_pose_hz is not None:
        tag = 'name="ignition::gazebo::systems::SceneBroadcaster"'
        sdf = sdf.replace(tag + "/>", tag + "><dynamic_pose_hertz>%g</dynamic_pose_hertz>"
                          "</plugin>" % dynamic_pose_hz, 1)
    return sdf


def hanging_world_sdf(world_xml, jaw, jaw_pose, roll_joint=True, carriage_y=True,
                      carriage_yaw=True, carriage_limit_m=CARRIAGE_LIMIT_M):
    """The hanging-fruit rig (v6 step H, user decision 2026-10-21): a scene
    world (greenhouse_harvest.world) unchanged except that it is renamed to
    WORLD, so every bench topic keeps its name, and the bench jaw is added at
    `jaw_pose` (x, y, z, yaw) with a lateral carriage and the wrist roll.
    The scene file itself is not modified; this returns a new document."""
    m = re.search(r'<world name="([^"]+)"', world_xml)
    if m is None:
        raise ValueError("no <world name=...> in the scene world")
    out = world_xml.replace(m.group(0), '<world name="%s"' % WORLD, 1)
    i = out.rindex("</world>")
    return out[:i] + jaw_model_sdf(jaw, roll_joint, jaw_pose, carriage_y, carriage_yaw,
                                   carriage_limit_m) + out[i:]


def bridge_args(roll_joint=False, carriage_y=False, carriage_yaw=False):
    """ros_gz_bridge parameter_bridge arguments for the bench topics."""
    m = "/model/%s/joint/%%s/%%s" % JAW
    a = ["/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock",
         "/world/%s/model/%s/joint_state@sensor_msgs/msg/JointState[ignition.msgs.Model"
         % (WORLD, JAW),
         "/world/%s/dynamic_pose/info@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V" % WORLD,
         JAW_POSE_TOPIC + "@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V",
         FRUIT_ODOM_TOPIC + "@nav_msgs/msg/Odometry[ignition.msgs.Odometry"]
    for j in FINGER_JOINTS:
        a.append((m % (j, "cmd_force")) + "@std_msgs/msg/Float64]ignition.msgs.Double")
    for j in ("carriage_x",) + (("carriage_y",) if carriage_y else ()) + ("carriage_z",):
        a.append((m % (j, "cmd_vel")) + "@std_msgs/msg/Float64]ignition.msgs.Double")
    for t in contact_topics().values():
        a.append(t + "@ros_gz_interfaces/msg/Contacts[ignition.msgs.Contacts")
    if roll_joint:
        a.append(roll_cmd_topic() + "@std_msgs/msg/Float64]ignition.msgs.Double")
    if carriage_yaw:
        a.append(yaw_cmd_topic() + "@std_msgs/msg/Float64]ignition.msgs.Double")
    return a


def contact_topics():
    """Pad contact topics. Gazebo IGNORES a <topic> on a contact sensor here
    (MEASURED: the sensors published only under their scoped default name), so
    the default name is the interface."""
    return {("pad_l" if i == 0 else "pad_r"):
            "/world/%s/model/%s/link/%s/sensor/%s_contact/contact"
            % (WORLD, JAW, link, "pad_l" if i == 0 else "pad_r")
            for i, link in enumerate(PAD_LINKS)}


def camera_bridge_args():
    t = CAMERA_TOPIC
    return [t + "/image@sensor_msgs/msg/Image[ignition.msgs.Image",
            t + "/depth_image@sensor_msgs/msg/Image[ignition.msgs.Image",
            t + "/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo"]
