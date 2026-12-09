import os
from glob import glob

from setuptools import find_packages, setup

package_name = "tomato_detector"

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
    description="Shared HSV tomato detector with size-aware gating.",
    license="BSD",
    # NO tests_require: setuptools 78 removed it, and setuptools 79 is
    # pinned here (colcon-core requires <80). Test dependencies belong
    # in package.xml as <test_depend>, which is where colcon reads
    # them. See docs/migration/ROS2_PORT.md M-28.
    entry_points={
        "console_scripts": [
            "tomato_detector_node = tomato_detector.tomato_detector_node:main",
            # Per-stage latency of the per-pixel path. The detector's own
            # docstrings cite it by name; it must exist to be re-measurable.
            "bench_detector = tomato_detector.bench_detector:main",
        ],
    },
)
