import os
from glob import glob

from setuptools import find_packages, setup

package_name = "harvest_eval"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mr. Sisaara RA project",
    maintainer_email="lasithdamindu2001new@gmail.com",
    description="Markers and run recording for the tomato harvesting rig.",
    license="BSD",
    # NO tests_require: setuptools 78 removed it, and setuptools 79 is pinned
    # here (colcon-core requires <80). See docs/migration/ROS2_PORT.md M-28.
    entry_points={
        "console_scripts": [
            "detection_markers_node = harvest_eval.detection_markers_node:main",
            "pipeline_recorder_node = harvest_eval.pipeline_recorder_node:main",
        ],
    },
)
