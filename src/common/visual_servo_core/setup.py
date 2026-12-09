import os
from glob import glob

from setuptools import find_packages, setup

package_name = "visual_servo_core"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        # hand_eye.yaml is the ONE source of truth for 5_T_c, checked against
        # the URDF. It must be installed, not just present in the source tree.
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mr. Sisaara RA project",
    maintainer_email="lasithdamindu2001new@gmail.com",
    description="ROS-free visual-servo maths shared across the harvesting pipeline.",
    license="BSD",
    # NO tests_require: setuptools 78 removed it, and setuptools 79 is
    # pinned here (colcon-core requires <80). Test dependencies belong
    # in package.xml as <test_depend>, which is where colcon reads
    # them. See docs/migration/ROS2_PORT.md M-28.
    entry_points={"console_scripts": []},
)
