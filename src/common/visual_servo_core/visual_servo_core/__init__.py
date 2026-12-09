"""Shared, ROS-free visual-servo maths for the tomato harvesting stack.

Under ROS 1 these modules lived in `potato_arm_sim`, a package that also held
Gazebo Classic worlds, launch files and nodes -- so importing the maths pulled
in a simulator. They import numpy and yaml and nothing else, so the ROS 2 port
lifted them into their own library package that perception, control, learning
and evaluation can all depend on without depending on a simulator.

    ROS 1:  from potato_arm_sim import vs_common as V
    ROS 2:  from visual_servo_core import vs_common as V

See docs/migration/ROS2_PORT.md M-05.
"""
