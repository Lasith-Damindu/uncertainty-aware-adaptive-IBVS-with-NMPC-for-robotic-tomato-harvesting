"""The one parser for abscission `detach|...` events (readiness T1.3)."""
import pytest

from ua_ibvs_sim import abscission_events as AE

# Copied verbatim from Report_results/T0/E0prime_seed2 (plugin break, _sim_detached).
SIM = ("detach|fruit_00|envelope=0.12/2.33N + 0.095517/0.093800Nm + 0.000000/0.028000Nm = 1.040 >= 1.0|"
       "stretch=19.16mm|theta=0.565rad|peak_F=0.21N|peak_M=0.095517Nm|peak_T=0.000000Nm|t=103.4s|"
       "eval=sim|t_exact=103.4440s|t_first_over=103.4400s|steps_over=3|dt=0.0020s|"
       "M_raw=0.098748Nm|peak_M_raw=0.098748Nm|filter=20ms/10")
# The _detach (node-side) format: the E0' fruit_05 event cut to the fields
# _detach's f-string emits (no plugin timing). Built, not logged.
NODE = ("detach|fruit_05|envelope=0.03/2.41N + 0.094255/0.093800Nm + 0.000000/0.028000Nm = 1.010 >= 1.0|"
        "stretch=5.20mm|theta=0.557rad|peak_F=0.03N|peak_M=0.094255Nm|peak_T=0.000000Nm|t=123.0s")


def test_plugin_break_event():
    e = AE.parse_detach_event(SIM)
    assert e["fruit"] == "fruit_00"
    assert e["F_N"] == pytest.approx(0.12) and e["F_lim_N"] == pytest.approx(2.33)
    assert e["M_Nm"] == pytest.approx(0.095517) and e["M_lim_Nm"] == pytest.approx(0.0938)
    assert e["ratio"] == pytest.approx(1.040)
    assert e["stretch_mm"] == pytest.approx(19.16) and e["t_s"] == pytest.approx(103.4)
    assert e["t_exact_s"] == pytest.approx(103.444) and e["eval"] == "sim"
    assert e["M_raw_Nm"] == pytest.approx(0.098748)


def test_node_break_event():
    e = AE.parse_detach_event(NODE)
    assert e["fruit"] == "fruit_05" and e["t_s"] == pytest.approx(123.0)
    assert all(f in e for f in AE.FIELDS)


def test_other_events_are_not_detachments():
    assert AE.parse_detach_event("spawn|fruit_00|ok") is None
    assert AE.parse_detach_event("") is None


def test_a_detach_without_envelope_fails_loudly():
    with pytest.raises(ValueError, match="envelope"):
        AE.parse_detach_event("detach|fruit_00|F=1.0N >= thr=2.0N|stretch=0.001m")
