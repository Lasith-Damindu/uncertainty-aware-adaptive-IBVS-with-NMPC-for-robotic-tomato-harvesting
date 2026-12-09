from setuptools import find_packages, setup

package_name = 'ua_reachability'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/reachability.yaml']),
        ('share/' + package_name + '/scripts', ['scripts/build_reachability_map.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='UA-IBVS Team',
    maintainer_email='dev@example.com',
    description='Reachability map computation for tomato harvesting mobile manipulator',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'build_reachability_map = ua_reachability.scripts.build_reachability_map:main',
        ],
    },
)