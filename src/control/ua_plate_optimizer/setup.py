from setuptools import find_packages, setup

package_name = 'ua_plate_optimizer'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/plate_optimizer.yaml']),
        ('share/' + package_name + '/scripts', ['scripts/plate_optimizer_node.py']),
        ('share/' + package_name + '/launch', ['launch/plate_optimizer.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='UA-IBVS Team',
    maintainer_email='dev@example.com',
    description='Plate pose optimization for mobile manipulator',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'plate_optimizer_node = ua_plate_optimizer.scripts.plate_optimizer_node:main',
        ],
    },
)