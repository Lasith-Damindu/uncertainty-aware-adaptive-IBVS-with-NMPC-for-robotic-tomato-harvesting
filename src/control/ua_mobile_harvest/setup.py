from setuptools import find_packages, setup

package_name = 'ua_mobile_harvest'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/mobile_harvest.yaml']),
        ('share/' + package_name + '/scripts', ['scripts/mobile_harvest_node.py']),
        ('share/' + package_name + '/launch', ['launch/mobile_harvest.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='UA-IBVS Team',
    maintainer_email='dev@example.com',
    description='Complete mobile harvesting pipeline: search -> optimize -> pick -> deposit -> repeat',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mobile_harvest_node = ua_mobile_harvest.scripts.mobile_harvest_node:main',
        ],
    },
)