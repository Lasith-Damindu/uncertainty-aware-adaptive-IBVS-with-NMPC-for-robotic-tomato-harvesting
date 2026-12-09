"""Residual reinforcement learning for UA-DIBVS-NMPC.

    u(o) = u_base(o)  +  alpha * u_res_max * pi_theta(o)

`u_base` is a model-based controller that already works. `pi_theta` is a small
bounded correction learned by SAC. The split is what makes this tractable on
this rig: the policy never has to discover visual servoing, only the part of
it the model gets wrong -- an unmeasured tick map, a nominal-fruit-size
assumption, depth that vanishes at grasp, and a frame interval that moves.

Two invariants hold by construction and are asserted by the tests, not left to
convention:

    alpha = 0  =>  u == u_base, bit for bit           (test_r2)
    every constraint is re-checked on the SUM         (test_r1)

The second is what lets the residual be enabled on hardware at all. The policy
emits a number in [-1,1]^5; everything that decides whether that number is
safe lives outside the policy, in `safety.project`, and runs after the
addition. There is no path by which a learned command reaches the arm without
passing the same joint-limit, rate, singularity and pedestal checks the base
controller passes.

Layout
------
config.py       the YAML loader, and the sha256 that ends up in every result
base_policy.py  the switchable base controller (IBVS now, NMPC after D-14)
safety.py       the projection, and the report that says which gate fired
features.py     the observation vector, with a named layout
reward.py       the NMPC stage cost plus the terms it cannot express
envs/           analytic_env (fast, for pretraining), gazebo_env (fine-tune)
sac.py          self-contained SAC. torch + numpy, no new dependencies.
replay.py       replay buffer
policy_io.py    checkpoints stamped with the git SHA and the config hash

Design and experimental plan: docs/ua_ibvs/RESIDUAL_RL.md
"""

__all__ = [
    "config",
    "base_policy",
    "safety",
    "features",
    "reward",
    "replay",
    "sac",
    "policy_io",
    "envs",
]
