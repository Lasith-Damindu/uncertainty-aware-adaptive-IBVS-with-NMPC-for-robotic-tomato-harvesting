"""UA-DIBVS-NMPC control.

Phase 1 of the MATH_SPEC Part 12 implementation order: geometry and
kinematics, gated on tests T1 and T2. Nothing beyond that is implemented —
MATH_SPEC Part 12 requires each step to end with its verification test green
and a report, then stop.

Implemented:
    geometry.py    Eq. (1), (2), (6), (7), (8), (9), (10), (11), (12), (13)
    kinematics.py  FK and the geometric Jacobian that Eq. (11)/(12) consume

Not implemented (Part 12 steps 2-8): the control law Eq. (14)-(16), the
adaptive L-hat of Part 4, the uncertainty estimator of Part 5, the NMPC of
Part 6, the predictor of Part 7 and the FSM of Part 8.
"""

from . import geometry, kinematics          # noqa: F401

__all__ = ["geometry", "kinematics"]
