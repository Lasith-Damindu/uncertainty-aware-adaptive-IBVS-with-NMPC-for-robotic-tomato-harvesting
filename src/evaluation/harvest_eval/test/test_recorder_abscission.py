"""A detachment reaches the run workbook (readiness T1.3, defect #7).

Two faults kept the abscission sheet empty: the recorder listened on
/abscission_node/events (nothing publishes it) and parsed an older event
format, dropping every detachment. This feeds the recorder a real event from
the E0' run and reads the written workbook (or CSV fallback) back.
"""
import csv
import os
import threading
from types import SimpleNamespace as NS

import pytest

from harvest_eval import pipeline_recorder_node as R
from ua_ibvs_sim import abscission_events as AE

EVENT = ("detach|fruit_00|envelope=0.12/2.33N + 0.095517/0.093800Nm + 0.000000/0.028000Nm = 1.040 >= 1.0|"
         "stretch=19.16mm|theta=0.565rad|peak_F=0.21N|peak_M=0.095517Nm|peak_T=0.000000Nm|t=103.4s|"
         "eval=sim|t_exact=103.4440s|t_first_over=103.4400s|steps_over=3|dt=0.0020s|"
         "M_raw=0.098748Nm|peak_M_raw=0.098748Nm|filter=20ms/10")


class Log:
    def __getattr__(self, _):
        return lambda *a, **k: None


def recorder(out_dir):
    r = object.__new__(R.Recorder)
    r._lock = threading.Lock()
    r._written = False
    r.joints, r.dets, r.servo, r.grasps = [], [], [], []
    r.stages, r.fruit, r.absc = [], [], []
    r.tac_rows, r.u_rows = [], []
    r.arm, r.method, r.scene, r.result = "potato_arm", "hybrid", "bio", "test"
    r.converged_at, r.executed, r.planned = None, None, None
    r.joint_names, r.joint_rate, r.fruit_rate = [], 0.0, 0.0
    r.out_dir = str(out_dir)
    r.path = os.path.join(str(out_dir), "run_test.xlsx")
    r.get_logger = lambda: Log()
    r._t = lambda: 103.45
    return r


def abscission_rows(out_dir):
    """Rows of the abscission sheet, from the .xlsx or the CSV fallback."""
    xlsx = [f for f in os.listdir(out_dir) if f.endswith(".xlsx")]
    if xlsx:
        openpyxl = pytest.importorskip("openpyxl")
        ws = openpyxl.load_workbook(os.path.join(out_dir, xlsx[0]))["abscission"]
        return [list(r) for r in ws.iter_rows(values_only=True)]
    for root, _dirs, files in os.walk(out_dir):
        if "abscission.csv" in files:
            with open(os.path.join(root, "abscission.csv")) as fh:
                return list(csv.reader(fh))
    raise AssertionError("no workbook and no abscission.csv in %s" % out_dir)


def test_the_recorder_subscribes_where_the_node_publishes():
    assert AE.EVENTS_TOPIC == "/abscission_node_enhanced/events"
    src = open(R.__file__.replace(".pyc", ".py")).read()
    assert "parse_detach_event" in src and "ABSC_RE" not in src


def test_a_detachment_appears_in_the_workbook(tmp_path):
    r = recorder(tmp_path)
    r._on_absc(NS(data=EVENT))
    r._on_absc(NS(data="spawn|fruit_01|ok"))          # not a detachment
    assert len(r.absc) == 1
    r.write()
    rows = abscission_rows(str(tmp_path))
    header, body = rows[0], rows[1:]
    assert header[:2] == ["t_sim_s", "fruit"] and "M_Nm" in header and "ratio" in header
    assert len(body) == 1
    row = dict(zip(header, body[0]))
    assert row["fruit"] == "fruit_00"
    assert float(row["ratio"]) == pytest.approx(1.040)
    assert float(row["M_Nm"]) == pytest.approx(0.095517)
    assert float(row["t_s"]) == pytest.approx(103.4)


def test_an_unparsable_detach_is_kept_raw_not_dropped():
    r = recorder("/nonexistent")
    r._on_absc(NS(data="detach|fruit_03|F=9.42N >= thr=9.00N|stretch=0.0314m"))
    assert len(r.absc) == 1 and r.absc[0][1] == "fruit_03"
