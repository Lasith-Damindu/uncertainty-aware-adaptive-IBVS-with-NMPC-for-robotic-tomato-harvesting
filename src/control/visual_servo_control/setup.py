import os
from glob import glob

from setuptools import find_packages, setup

package_name = "visual_servo_control"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mr. Sisaara RA project",
    maintainer_email="lasithdamindu2001new@gmail.com",
    description="IBVS and PBVS servo laws for the tomato harvesting rig.",
    license="BSD",
    # NO tests_require: setuptools 78 removed it, and setuptools 79 is
    # pinned here (colcon-core requires <80). Test dependencies belong
    # in package.xml as <test_depend>, which is where colcon reads
    # them. See docs/migration/ROS2_PORT.md M-28.
    entry_points={
        "console_scripts": [
            "ibvs_node = visual_servo_control.ibvs_node:main",
            "pbvs_node = visual_servo_control.pbvs_node:main",
            "hybrid_node = visual_servo_control.hybrid_node:main",
            "arm_cmd_arbiter = visual_servo_control.arm_cmd_arbiter:main",
            "grasp_sequencer_node = visual_servo_control.grasp_sequencer_node:main",
            "home_pose_node = visual_servo_control.home_pose_node:main",
            "fruit_bench = visual_servo_control.fruit_bench:main",
            "fruit_suite = visual_servo_control.fruit_suite:main",
            # v5 steps 3/4: friction sweep decision (optionally at measured mu)
            "fruit_friction_decide = visual_servo_control.fruit_report:friction_main",
        ],
    },
)
