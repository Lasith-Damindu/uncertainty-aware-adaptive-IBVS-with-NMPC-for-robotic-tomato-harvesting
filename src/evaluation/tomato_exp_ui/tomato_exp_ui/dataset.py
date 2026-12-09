"""The per-run dataset this UI writes, and its schema.

WHY THIS EXISTS. Part B's whole purpose is feeding a later residual-training
step, which needs every run traceable back to the exact condition (params +
seed) and outcome (per-fruit attempt + error) that produced it -- the same
"single source of truth for one experimental condition" property the development notes
already asks of `sim_params.yaml`. This module is that property for a run
launched from the UI.

ONE RUN = ONE DIRECTORY, under `~/potato_arm_runs/exp_ui/<run_id>/`:

    manifest.json     all launch args used, resolved YAML override paths (and
                       their sha256, so a manifest can be told apart from a
                       hand-edited copy), base pose, seed, start/end
                       timestamps (wall AND, when known, sim), final counts.
                       Written ONCE at Start and again (updated) at Stop/end.
    attempts.jsonl     one JSON object per pick attempt, appended as the
                       sequencer's own result lines are parsed -- never
                       reconstructed after the fact. Fields: index, target
                       fruit id (if named in the stage log), stage timeline
                       (list of (stage, detail, t_wall)), outcome
                       (SUCCESS/FAIL), reason (the sequencer's own verdict
                       text), displacements (fruit-id -> metres moved, when
                       the sequencer reported them), t_start/t_end (wall).
    errors.jsonl       one JSON object per detected run-time error: t_wall,
                       category (see parser.ERROR_PATTERNS), raw log line,
                       resolution ("retried" / "logged only" / "run aborted").
    log.txt            the raw merged stdout/stderr of the launch process,
                       unfiltered -- attempts.jsonl and errors.jsonl are
                       DERIVED from this, so a parsing bug is recoverable by
                       re-reading log.txt rather than re-running the trial.
    recorder/          `pipeline_recorder_node`'s own workbook (CSV sheets or
                       .xlsx -- the development notes' no-openpyxl fallback), because
                       `out_dir` is pointed HERE rather than the default
                       `~/potato_arm_runs`. That workbook is the authoritative
                       per-frame/per-stage record (detections, servo state,
                       planned/executed paths, tactile forces); this UI's own
                       attempts.jsonl is a COARSER, run-level summary of the
                       same sequence, built from the log stream so the UI has
                       something to show live without waiting on the
                       workbook. Do not treat attempts.jsonl as a replacement
                       for the workbook -- cross-reference by attempt index
                       and target fruit id.

Nothing here is invented: every field is either a launch argument the UI set
or a value parsed verbatim out of a log line the existing pipeline already
prints. This module does not compute residuals, forces or poses itself --
those live in the recorder's workbook and tactile_node's own topics.
"""
import hashlib
import json
import os
import time


def _sha256(path):
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


class RunRecorder:
    """Owns one run's directory and appends to it as the run progresses."""

    def __init__(self, runs_root, run_id):
        self.run_id = run_id
        self.dir = os.path.join(runs_root, run_id)
        self.recorder_dir = os.path.join(self.dir, "recorder")
        os.makedirs(self.recorder_dir, exist_ok=True)
        self.log_path = os.path.join(self.dir, "log.txt")
        self.manifest_path = os.path.join(self.dir, "manifest.json")
        self.attempts_path = os.path.join(self.dir, "attempts.jsonl")
        self.errors_path = os.path.join(self.dir, "errors.jsonl")
        self._log_fh = open(self.log_path, "a", buffering=1)
        self.manifest = {}

    # ------------------------------------------------------------- manifest
    def write_manifest(self, params, yaml_overrides, base_pose, extra=None):
        """`params`: every launch arg used, as a flat dict of strings.
        `yaml_overrides`: {"sim_params": path_or_None, "biophysics": ...}.
        `base_pose`: {"x":.., "y":.., "z":..} -- Part A's derived/overridden
        arm position, so a run's reachable-count context is self-contained.
        """
        self.manifest = {
            "run_id": self.run_id,
            "t_start_wall": time.time(),
            "params": dict(params),
            "yaml_overrides": {
                name: ({"path": path, "sha256": _sha256(path)} if path else None)
                for name, path in yaml_overrides.items()
            },
            "base_pose": base_pose,
            "recorder_out_dir": self.recorder_dir,
        }
        if extra:
            self.manifest.update(extra)
        self._flush_manifest()

    def finish_manifest(self, final_counts, aborted=False):
        self.manifest["t_end_wall"] = time.time()
        self.manifest["final_counts"] = final_counts
        self.manifest["aborted"] = aborted
        self._flush_manifest()

    def _flush_manifest(self):
        with open(self.manifest_path, "w") as fh:
            json.dump(self.manifest, fh, indent=2, sort_keys=True)

    # -------------------------------------------------------------- streams
    def log_line(self, line):
        # Guarded, not asserted: QProcess can deliver a final buffered
        # readyReadStandardOutput after `finished` has already closed this
        # recorder (observed under the offscreen Qt platform during
        # testing). A dropped trailing log line is not worth crashing the
        # whole UI over.
        if self._log_fh.closed:
            return
        self._log_fh.write(line.rstrip("\n") + "\n")

    def append_attempt(self, record):
        with open(self.attempts_path, "a") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    def append_error(self, record):
        with open(self.errors_path, "a") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    def close(self):
        try:
            self._log_fh.close()
        except OSError:
            pass
