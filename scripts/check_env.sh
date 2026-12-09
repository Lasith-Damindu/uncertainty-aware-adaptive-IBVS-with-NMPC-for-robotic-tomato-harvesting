#!/usr/bin/env bash
# Inspect the caller's environment; never source or change DDS settings here.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
workspace_dir="$(cd -- "$repo_dir/../.." && pwd)"
export UA_EXPECTED_INSTALL="${UA_EXPECTED_INSTALL:-$workspace_dir/install}"
python3 - "$@" <<'PY'
import os
from pathlib import Path
import sys

errors = []
underlay_only = sys.argv[1:] == ['--underlay-only']
if sys.argv[1:] and not underlay_only:
    sys.exit('Usage: check_env.sh [--underlay-only]')
for key, expected in [('ROS_VERSION', '2'), ('ROS_DISTRO', 'humble')]:
    if os.environ.get(key) != expected:
        errors.append(f'{key}={os.environ.get(key)!r}; expected {expected!r}')
if 'ROS_MASTER_URI' in os.environ:
    errors.append('ROS_MASTER_URI is set; start a clean Humble container shell')
for key in ['ROS_ROOT', 'ROS_PACKAGE_PATH']:
    if os.environ.get(key):
        errors.append(f'{key} contains a ROS 1 environment value')
for key in ['CMAKE_PREFIX_PATH', 'AMENT_PREFIX_PATH', 'COLCON_PREFIX_PATH',
            'PYTHONPATH', 'LD_LIBRARY_PATH']:
    for item in filter(None, os.environ.get(key, '').split(':')):
        if any(x in Path(item).parts for x in ['noetic', 'melodic', 'devel']):
            errors.append(f'{key}: ROS 1 path {item}')
        if key.endswith('PREFIX_PATH') and not Path(item).is_dir():
            errors.append(f'{key}: missing prefix {item}')
if not os.environ.get('AMENT_PREFIX_PATH'):
    errors.append('AMENT_PREFIX_PATH is empty; source the Humble underlay')
try:
    from ament_index_python.packages import get_package_prefix
    if not underlay_only:
        expected = Path(os.environ['UA_EXPECTED_INSTALL']).resolve()
        for name in ['ua_ibvs_sim', 'potato_arm_description', 'potato_arm_bringup',
                     'visual_servo_control', 'tomato_detector', 'ros_gz_sim',
                     'ros_gz_bridge', 'gz_ros2_control']:
            try:
                prefix = Path(get_package_prefix(name)).resolve()
                print(f'{name}: {prefix}')
                if name not in ['ros_gz_bridge', 'ros_gz_sim', 'gz_ros2_control']:
                    if prefix != expected and expected not in prefix.parents:
                        errors.append(f'{name}: wrong overlay; expected beneath {expected}')
            except LookupError as exc:
                errors.append(str(exc))
except ImportError as exc:
    errors.append(str(exc))
for name in ['RMW_IMPLEMENTATION', 'ROS_DOMAIN_ID', 'ROS_LOCALHOST_ONLY',
             'FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE']:
    value = os.environ.get(name)
    print(f'{name}={value if value is not None else "<unset>"}')
    if name.endswith('PROFILES_FILE') and value and not Path(value).is_file():
        errors.append(f'{name}: file does not exist: {value}')
for error in errors:
    print(f'ERROR: {error}', file=sys.stderr)
if errors:
    sys.exit(1)
print('PASS: Humble environment' + (' (underlay only)' if underlay_only else ' and overlay'))
PY
