from setuptools import find_packages, setup

package_name = "potato_arm_kinematics"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mr. Sisaara RA project",
    maintainer_email="lasithdamindu2001new@gmail.com",
    description="Closed-form kinematics, trajectory planning and tick calibration for potato_arm.",
    license="BSD",
    # NO tests_require: setuptools 78 removed it, and setuptools 79 is
    # pinned here (colcon-core requires <80). Test dependencies belong
    # in package.xml as <test_depend>, which is where colcon reads
    # them. See docs/migration/ROS2_PORT.md M-28.
    entry_points={
        "console_scripts": [
            "kinematics_server_node = potato_arm_kinematics.kinematics_server_node:main",
        ],
    },
)
