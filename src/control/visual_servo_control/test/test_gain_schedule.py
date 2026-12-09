"""The gain schedule is exposed and its candidate is not the default (readiness T3.3)."""
import os

import pytest
import yaml

from visual_servo_control import params as P

HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = os.path.join(HERE, "..", "config", "gain_schedule_candidates.yaml")


def test_schedule_parameters_are_declared():
    for name in ("lambda_0", "lambda_inf", "lambda_dot_0", "step_frac"):
        assert name in P.SPEC


def test_lambda_inf_2_is_a_candidate_not_the_default():
    doc = yaml.safe_load(open(CANDIDATES))
    cand = doc["candidates"]["lambda_inf_2"]["lambda_inf"]
    assert cand == pytest.approx(2.0)
    lo, hi = P.SPEC["lambda_inf"][3:5]
    assert lo <= cand <= hi
    assert P.SPEC["lambda_inf"][1] != cand


def test_sweep_values_are_inside_the_declared_ranges():
    doc = yaml.safe_load(open(CANDIDATES))
    for name, values in doc["sweep"].items():
        lo, hi = P.SPEC[name][3:5]
        assert all(lo <= v <= hi for v in values), name
    # the live values are points of the sweep
    for name in ("lambda_inf", "step_frac", "damping"):
        assert P.SPEC[name][1] in doc["sweep"][name], name


def test_candidate_file_restates_no_live_value():
    doc = yaml.safe_load(open(CANDIDATES))
    assert set(doc) == {"candidates", "sweep"}
