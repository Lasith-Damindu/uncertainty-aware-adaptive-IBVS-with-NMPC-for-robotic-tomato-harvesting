import os
from glob import glob

from setuptools import find_packages, setup

package_name = "ua_ibvs_sim"


def model_files():
    """models/**/* installed under share/, preserving the directory names.

    `model://tomato_plant` is resolved by IGN_GAZEBO_RESOURCE_PATH, which is
    pointed at share/ua_ibvs_sim/models by the launch files. The directory
    layout IS the interface here, so it is preserved rather than flattened.

    THIS WALKS THE TREE. It used to glob `models/*/*`, which is exactly ONE
    level deep, so a model was only installable if every file sat directly in
    its model directory -- which is why models/single_plant keeps `leaflet.obj`
    beside its model.sdf rather than in a meshes/ subdirectory.

    models/tomato_plant_aoc does not have that shape: its mesh parts are in
    meshes/parts/ and its textures in materials/textures/, two and three levels
    down. Under the old glob those files were SILENTLY not installed, and the
    failure surfaces far away and misleadingly -- the model.sdf installs fine,
    Fortress loads it, and the plant renders as an untextured near-white blob
    or vanishes entirely, with the same "no warning at all" signature the development notes
    records for a <material><script><uri>. Walk, do not glob.
    """
    out = []
    for root, _dirs, files in os.walk("models"):
        paths = [os.path.join(root, f) for f in files]
        paths = [p for p in paths if os.path.isfile(p)]
        if paths:
            out.append((os.path.join("share", package_name, root), paths))
    return out


setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.world")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*.rviz")),
    ] + model_files(),
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mr. Sisaara RA project",
    maintainer_email="lasithdamindu2001new@gmail.com",
    description="Gazebo Fortress benchmark simulation for UA-DIBVS-NMPC.",
    license="BSD",
    # NO tests_require: setuptools 78 removed it, and setuptools 79 is
    # pinned here (colcon-core requires <80). Test dependencies belong
    # in package.xml as <test_depend>, which is where colcon reads
    # them. See docs/migration/ROS2_PORT.md M-28.
    entry_points={
        "console_scripts": [
            "camera_info_node = ua_ibvs_sim.camera_info_node:main",
            "tactile_node = ua_ibvs_sim.tactile_node:main",
            # fruit layer (FL-2): Hertz virtual damage sensor
            "damage_monitor = ua_ibvs_sim.damage_monitor_node:main",
            "depth_perturb = ua_ibvs_sim.depth_perturb:main",
            "target_randomizer = ua_ibvs_sim.target_randomizer:main",
            "disturbance_manager = ua_ibvs_sim.disturbance_manager:main",
            "check_sim = ua_ibvs_sim.check_sim:main",
            "check_anchor_attachment = ua_ibvs_sim.anchor_attachment:main",
            "step_cost = ua_ibvs_sim.step_cost:main",
            # Gemini 305 genuine stereo (D-55)
            "stereo_info_node = ua_ibvs_sim.stereo_info_node:main",
            "disparity_to_depth = ua_ibvs_sim.disparity_to_depth:main",
            "stereo_depth_audit = ua_ibvs_sim.stereo_depth_audit:main",
            "viewpoint_sweep = ua_ibvs_sim.viewpoint_sweep:main",
            "measure_convergence = ua_ibvs_sim.measure_convergence:main",
            "fruit_field = ua_ibvs_sim.fruit_field:main",
            "controller_startup = ua_ibvs_sim.controller_startup:main",
            "dense_scene_audit = ua_ibvs_sim.dense_scene_audit:main",
            "abscission_node = ua_ibvs_sim.abscission_node:main",
            "fruit_ground_truth = ua_ibvs_sim.fruit_ground_truth:main",
            "occlusion_meter = ua_ibvs_sim.occlusion_meter:main",
            "grasp_scorer = ua_ibvs_sim.grasp_scorer:main",
            "harvest_disturbances = ua_ibvs_sim.harvest_disturbances:main",
            "image_delay_relay = ua_ibvs_sim.image_delay_relay:main",
            "actuator_lag = ua_ibvs_sim.actuator_lag:main",
            "ground_truth_guard = ua_ibvs_sim.ground_truth_guard:main",
            "verify_tactile = ua_ibvs_sim.verify_tactile:main",
            "grasp_attach_node = ua_ibvs_sim.grasp_attach_node:main",
            "verify_grasp = ua_ibvs_sim.verify_grasp:main",
            "bucket_tf_publisher = ua_ibvs_sim.bucket_tf_publisher:main",
            "reachability_map = ua_ibvs_sim.reachability_map:main",
            "reachability_service = ua_ibvs_sim.reachability_service:main",
            "world_model = ua_ibvs_sim.world_model:main",
            "scan_behavior = ua_ibvs_sim.scan_behavior:main",
            "ibvs_tuner = ua_ibvs_sim.ibvs_tuner:main",
            "ibvs_compare = ua_ibvs_sim.ibvs_compare:main",
            "fruit_state_machine = ua_ibvs_sim.fruit_state_machine:main",
            "abscission_node_enhanced = ua_ibvs_sim.abscission_node_enhanced:main",
            "arm_torque_monitor = ua_ibvs_sim.arm_torque_monitor:main",
            "pick_truth_logger = ua_ibvs_sim.pick_truth_logger:main",
            "pick_frame_capture = ua_ibvs_sim.pick_frame_capture:main",
            # fruit layer v5 step 4: measured tilting-plane friction -> YAML
            "fruit_friction_load = ua_ibvs_sim.fruit_model:friction_load_main",
        ],
    },
)
