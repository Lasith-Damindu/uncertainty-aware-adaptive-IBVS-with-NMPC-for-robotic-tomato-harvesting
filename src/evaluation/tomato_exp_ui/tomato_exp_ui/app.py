"""The MainWindow: a control panel over `pick_place.launch.py`.

Layout: left column is launch-arg + YAML-override controls and Start/Stop/
Reset; right column is a live counters strip, a per-attempt table, and the
raw log pane. Nothing here reimplements detection, servoing or grasping --
`runner.LaunchRunner` starts the SAME `ros2 launch potato_arm_bringup
pick_place.launch.py` command a human would type, and `parser.LogParser`
only reads what that pipeline already prints.
"""
import datetime
import os
import time

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFormLayout,
                             QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                             QMainWindow, QMessageBox, QPlainTextEdit,
                             QPushButton, QSplitter, QTableWidget,
                             QTableWidgetItem, QTabWidget, QVBoxLayout,
                             QWidget)

from tomato_exp_ui import yaml_editor
from tomato_exp_ui.dataset import RunRecorder
from tomato_exp_ui.parser import LogParser
from tomato_exp_ui.runner import LaunchRunner

RUNS_ROOT = os.path.join(os.path.expanduser("~"), "potato_arm_runs", "exp_ui")

#: (arg_name, label, kind, default, choices/description)
#: kind: "text" | "bool" | "combo"
#: This mirrors potato_arm_bringup/launch/pick_place.launch.py's own ARGS
#: table -- every key here is a real launch argument, not a UI invention.
LAUNCH_ARG_SPEC = [
    ("scene", "Scene", "combo", "bio", ["bio", "bench"]),
    ("world", "World (blank = scene default)", "text", "", None),
    ("arm", "Arm", "combo", "potato_arm", ["potato_arm"]),
    ("crop", "Crop", "combo", "harvest", ["harvest", "perception", "density"]),
    ("num_fruit", "num_fruit (blank = crop default)", "text", "", None),
    ("reach_bias", "reach_bias (blank = crop default)", "text", "", None),
    ("seed", "Seed", "text", "0", None),
    ("method", "Servo law", "combo", "hybrid", ["hybrid", "ibvs", "pbvs"]),
    ("harvest_all", "harvest_all (auto pick-and-place loop)", "bool", True, None),
    ("place", "place (carry + place after grasp)", "bool", True, None),
    ("rigid_carry", "rigid_carry", "bool", True, None),
    ("record", "record (pipeline_recorder workbook)", "bool", True, None),
    ("rviz", "rviz", "bool", True, None),
    ("gui", "Gazebo GUI visible", "bool", True, None),
    ("base_x_world", "base_x_world (blank = derived, D-53)", "text", "", None),
    ("base_y_world", "base_y_world (blank = derived, D-53)", "text", "", None),
    ("servo_timeout_s", "servo_timeout_s", "text", "90.0", None),
    ("pipeline_delay_s", "pipeline_delay_s (wall)", "text", "45.0", None),
    ("settle_s", "settle_s (sim)", "text", "8.0", None),
    ("camera_rate", "camera_rate (Hz)", "text", "12.0", None),
    ("ibvs_lambda", "IBVS/PBVS lambda (blank = default)", "text", "", None),
    ("ibvs_damping", "damped_pinv damping (blank = default)", "text", "", None),
    ("reach_min_m", "reach_min_m (blank = 0.24)", "text", "", None),
    ("reach_max_m", "reach_max_m (blank = 0.32)", "text", "", None),
    ("reach_z_abs_m", "reach_z_abs_m (blank = 0.06)", "text", "", None),
]


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tomato Harvest Experiment UI")
        self.resize(1300, 850)

        self.runner = LaunchRunner(self)
        self.runner.line_received.connect(self._on_line)
        self.runner.finished.connect(self._on_finished)
        self.runner.started.connect(self._on_started)

        self.parser = LogParser()
        self.recorder = None
        self._auto_retries_left = 1
        self._attempt_stage_timeline = []

        self.fields = {}
        self._build_ui()

    # --------------------------------------------------------------- build
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)

        splitter = QSplitter(Qt.Horizontal)
        outer.addWidget(splitter)

        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

    def _build_left_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)

        tabs = QTabWidget()
        layout.addWidget(tabs)

        # ---- launch args tab
        args_widget = QWidget()
        form = QFormLayout(args_widget)
        for key, label, kind, default, choices in LAUNCH_ARG_SPEC:
            if kind == "bool":
                w = QCheckBox()
                w.setChecked(bool(default))
            elif kind == "combo":
                w = QComboBox()
                w.addItems(choices)
                w.setCurrentText(default)
            else:
                w = QLineEdit(str(default))
            self.fields[key] = w
            form.addRow(label, w)
        tabs.addTab(args_widget, "Launch args")

        # ---- YAML overrides tab
        tabs.addTab(self._build_yaml_tab(
            "sim_params.yaml (detector / depth-perturbation tuning)",
            yaml_editor.DEFAULT_SIM_PARAMS, "sim_params"), "sim_params.yaml")
        tabs.addTab(self._build_yaml_tab(
            "tomato_biophysics.yaml (calyx geometry, per-cultivar)",
            yaml_editor.DEFAULT_BIOPHYSICS, "biophysics"), "tomato_biophysics.yaml")

        # ---- buttons
        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("Start run")
        self.btn_stop = QPushButton("Stop / kill")
        self.btn_reset = QPushButton("Reset")
        self.btn_stop.setEnabled(False)
        self.btn_start.clicked.connect(self._on_start_clicked)
        self.btn_stop.clicked.connect(self._on_stop_clicked)
        self.btn_reset.clicked.connect(self._on_reset_clicked)
        for b in (self.btn_start, self.btn_stop, self.btn_reset):
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        self.lbl_run_dir = QLabel("(no run started yet)")
        self.lbl_run_dir.setWordWrap(True)
        layout.addWidget(self.lbl_run_dir)

        return panel

    def _build_yaml_tab(self, title, default_path, override_name):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(QLabel(title))
        editor = QPlainTextEdit()
        editor.setPlainText(yaml_editor.load_default_text(default_path))
        v.addWidget(editor)
        row = QHBoxLayout()
        reset_btn = QPushButton("Reset to file default")
        reset_btn.clicked.connect(
            lambda: editor.setPlainText(yaml_editor.load_default_text(default_path)))
        row.addWidget(reset_btn)
        v.addLayout(row)
        setattr(self, "_yaml_editor_%s" % override_name, editor)
        setattr(self, "_yaml_default_%s" % override_name, default_path)
        return w

    def _build_right_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # live counters
        stats_box = QGroupBox("Live status")
        stats_layout = QHBoxLayout(stats_box)
        self.lbl_reachable = QLabel("reachable: -")
        self.lbl_picked = QLabel("picked: -")
        self.lbl_remaining = QLabel("remaining: -")
        self.lbl_stage = QLabel("stage: -")
        self.lbl_target = QLabel("target: -")
        for lbl in (self.lbl_reachable, self.lbl_picked, self.lbl_remaining,
                   self.lbl_stage, self.lbl_target):
            stats_layout.addWidget(lbl)
        layout.addWidget(stats_box)

        # per-attempt table
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["#", "target", "verdict", "reason", "t_end (wall)"])
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, stretch=1)

        # log pane
        layout.addWidget(QLabel("Log (raw pick_place.launch.py stdout/stderr)"))
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(20000)
        layout.addWidget(self.log_view, stretch=2)

        return panel

    # --------------------------------------------------------------- start
    def _collect_launch_args(self):
        out = {}
        for key, _label, kind, _default, _choices in LAUNCH_ARG_SPEC:
            w = self.fields[key]
            if kind == "bool":
                out[key] = "true" if w.isChecked() else "false"
            elif kind == "combo":
                out[key] = w.currentText()
            else:
                out[key] = w.text().strip()
        return out

    def _on_start_clicked(self):
        if self.runner.is_running():
            QMessageBox.warning(self, "Already running",
                               "Stop the current run before starting another.")
            return
        args = self._collect_launch_args()

        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.recorder = RunRecorder(RUNS_ROOT, run_id)
        self.lbl_run_dir.setText("run dir: %s" % self.recorder.dir)

        yaml_overrides = {}
        for name in ("sim_params", "biophysics"):
            editor = getattr(self, "_yaml_editor_%s" % name)
            default_path = getattr(self, "_yaml_default_%s" % name)
            text = editor.toPlainText()
            if text != yaml_editor.load_default_text(default_path):
                yaml_overrides[name] = yaml_editor.write_override(
                    self.recorder.dir, name, text)
            else:
                yaml_overrides[name] = None

        args["out_dir"] = self.recorder.recorder_dir
        if yaml_overrides["sim_params"]:
            args["sim_params_path"] = yaml_overrides["sim_params"]
        if yaml_overrides["biophysics"]:
            args["biophysics_path"] = yaml_overrides["biophysics"]

        self.recorder.write_manifest(
            params=args, yaml_overrides=yaml_overrides,
            base_pose={"x": args.get("base_x_world") or None,
                      "y": args.get("base_y_world") or None,
                      "z": None})

        self.parser = LogParser()
        self.table.setRowCount(0)
        self._reset_stat_labels()
        self.log_view.clear()
        self._auto_retries_left = 1

        self._pending_args = args
        self.runner.start(args)

    def _on_started(self):
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

    # ---------------------------------------------------------------- stop
    def _on_stop_clicked(self):
        self.runner.stop()

    def _on_finished(self, exit_code):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if self.recorder is not None:
            self.recorder.finish_manifest(
                final_counts={"reachable": self.parser.state.reachable,
                             "picked": self.parser.state.picked,
                             "failed": self.parser.state.failed,
                             "harvest_done": self.parser.state.harvest_done},
                aborted=(exit_code not in (-1, 0)) and not self.parser.state.harvest_done)
            self.recorder.close()

        # ONE bounded auto-retry: only for a run that died before the
        # harvest loop ever reported done, and only if the user did not
        # press Stop. Anything else (a clean finish, or a user-requested
        # stop) is left alone -- this is the "attempt the known fixes"
        # requirement, scoped to the one failure this UI can distinguish
        # from a normal end: the pipeline exiting on its own before it says
        # it is finished.
        if (exit_code not in (-1, 0) and not self.parser.state.harvest_done
                and self._auto_retries_left > 0):
            self._auto_retries_left -= 1
            self.log_view.appendPlainText(
                "[tomato_exp_ui] launch exited (%s) before the harvest loop "
                "reported done -- retrying once after ws_kill.sh cleanup"
                % exit_code)
            self.parser = LogParser()
            self.table.setRowCount(0)
            self._reset_stat_labels()
            self.runner.start(self._pending_args)

    def _on_reset_clicked(self):
        if self.runner.is_running():
            self.runner.stop()
        self.parser = LogParser()
        self.table.setRowCount(0)
        self._reset_stat_labels()
        self.log_view.clear()
        self.lbl_run_dir.setText("(no run started yet)")
        self.recorder = None

    def _reset_stat_labels(self):
        self.lbl_reachable.setText("reachable: -")
        self.lbl_picked.setText("picked: -")
        self.lbl_remaining.setText("remaining: -")
        self.lbl_stage.setText("stage: -")
        self.lbl_target.setText("target: -")

    # ------------------------------------------------------------- log feed
    def _on_line(self, line):
        self.log_view.appendPlainText(line)
        if self.recorder is not None:
            self.recorder.log_line(line)

        for event_type, payload in self.parser.feed(line):
            self._handle_event(event_type, payload)

    def _handle_event(self, event_type, payload):
        s = self.parser.state
        if event_type == "reachable":
            self.lbl_reachable.setText("reachable: %d" % payload["reachable"])
            self.lbl_picked.setText("picked: %d" % payload["picked"])
            self.lbl_remaining.setText(
                "remaining: %d" % max(0, payload["reachable"]))
        elif event_type == "stage":
            self.lbl_stage.setText("stage: %s %s" % (
                payload["stage"], ("(%s)" % payload["detail"])
                if payload["detail"] else ""))
        elif event_type == "attempt_result":
            self.lbl_target.setText("target: %s" % (payload["target"] or "-"))
            self._append_attempt_row(payload)
            if self.recorder is not None:
                self.recorder.append_attempt(payload)
        elif event_type == "harvest_done":
            self.lbl_remaining.setText(
                "remaining: %d" % payload["still_reachable"])
        elif event_type == "error":
            if self.recorder is not None:
                self.recorder.append_error({
                    "t_wall": time.time(),
                    "category": payload["category"],
                    "line": payload["line"],
                    # The pipeline's OWN retry mechanisms (D-52's spawner
                    # retry loop, the harvest loop's own failed-pick skip)
                    # handle almost everything this UI would otherwise have
                    # to react to; this UI only intervenes with a bounded
                    # relaunch when the whole process dies (_on_finished).
                    "resolution": "logged only; pipeline's own retry/skip "
                                 "logic is expected to handle this",
                })

    def _append_attempt_row(self, payload):
        row = self.table.rowCount()
        self.table.insertRow(row)
        values = [str(payload["index"]), payload["target"] or "",
                 payload["verdict"], payload["reason"],
                 time.strftime("%H:%M:%S", time.localtime(payload["t_end_wall"]))]
        for col, val in enumerate(values):
            self.table.setItem(row, col, QTableWidgetItem(val))
        self.table.scrollToBottom()

    def closeEvent(self, event):
        if self.runner.is_running():
            self.runner.stop()
        if self.recorder is not None:
            self.recorder.close()
        event.accept()
