import os
from glob import glob

from setuptools import find_packages, setup

package_name = "ua_ibvs_rl"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mr. Sisaara RA project",
    maintainer_email="lasithdamindu2001new@gmail.com",
    description="Residual RL on top of the analytic visual servo law.",
    license="BSD",
    # NO tests_require: setuptools 78 removed it, and setuptools 79 is
    # pinned here (colcon-core requires <80). Test dependencies belong
    # in package.xml as <test_depend>, which is where colcon reads
    # them. See docs/migration/ROS2_PORT.md M-28.
    entry_points={
        "console_scripts": [
            "residual_policy_node = ua_ibvs_rl.residual_policy_node:main",
            "train_residual = ua_ibvs_rl.train_residual:main",
            "eval_residual = ua_ibvs_rl.eval_residual:main",
        ],
    },
)
