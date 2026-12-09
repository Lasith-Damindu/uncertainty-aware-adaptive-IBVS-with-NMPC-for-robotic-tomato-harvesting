from setuptools import find_packages, setup

package_name = 'ua_mobile_search'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/mobile_search.yaml']),
        ('share/' + package_name + '/scripts', ['scripts/mobile_search_node.py']),
        ('share/' + package_name + '/launch', ['launch/mobile_search.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='UA-IBVS Team',
    maintainer_email='dev@example.com',
    description='Mobile search behavior: move plate first, then search for fruit',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mobile_search_node = ua_mobile_search.scripts.mobile_search_node:main',
        ],
    },
)