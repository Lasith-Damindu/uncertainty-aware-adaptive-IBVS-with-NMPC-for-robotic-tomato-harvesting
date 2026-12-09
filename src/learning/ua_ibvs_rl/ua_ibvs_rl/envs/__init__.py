"""Training environments.

Two of them, and the split is the whole reason this is trainable here.

`analytic_env` is a NumPy simulation built from the SAME interaction matrix
and camera Jacobian the controller uses. It has no renderer, no physics
engine and no ROS, so it runs thousands of control steps per second on one
CPU core, and SAC's sample appetite becomes affordable.

`gazebo_env` is the real thing: gzserver, the rendered Gemini 305, the perturbed
depth stream, the actual detector. It runs at the measured 6.07 Hz, which is
about three orders of magnitude slower, so it is used for FINE-TUNING and for
every number that appears in a result -- never for the bulk of the learning.

THE GATE BETWEEN THEM IS PHASE R1 AND IT IS NOT OPTIONAL. A policy pretrained
in a simulation that disagrees with Gazebo has learned the disagreement. R1
measures one-step feature prediction: drive both from the same (q, u, dt) and
compare ds. Until that number exists, `analytic_env` is a hypothesis about
the rig, not a model of it, and the design document says so.
"""

from .analytic_env import AnalyticServoEnv, VectorAnalyticEnv  # noqa: F401

__all__ = ["AnalyticServoEnv", "VectorAnalyticEnv"]
