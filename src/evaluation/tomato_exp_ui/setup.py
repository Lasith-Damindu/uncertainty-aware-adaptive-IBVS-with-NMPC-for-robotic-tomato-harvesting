import os
from glob import glob

from setuptools import find_packages, setup

package_name = "tomato_exp_ui"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "desktop"), glob("desktop/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mr. Sisaara RA project",
    maintainer_email="lasithdamindu2001new@gmail.com",
    description="Local PyQt5 control panel for pick_place.launch.py sweeps "
                "and residual-training dataset collection (Part B).",
    license="BSD",
    entry_points={
        "console_scripts": [
            "tomato_exp_ui = tomato_exp_ui.main:main",
        ],
    },
)
