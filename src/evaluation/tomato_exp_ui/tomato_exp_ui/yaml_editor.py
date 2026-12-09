"""Load a source YAML for display/editing and write a PER-RUN override copy.

The source file is NEVER written to -- every write goes to a fresh path
under the run's own directory, and the source is re-read from disk each time
`load_default_text` is called (so a source file that changes between runs,
e.g. after `git pull`, is picked up rather than cached stale).
"""
import os

from tomato_exp_ui.runner import WORKSPACE_ROOT

DEFAULT_SIM_PARAMS = os.path.join(
    WORKSPACE_ROOT, "src/sim/ua_ibvs_sim/config/sim_params.yaml")
DEFAULT_BIOPHYSICS = os.path.join(
    WORKSPACE_ROOT,
    "src/sim/tomato_plantation_description/config/tomato_biophysics.yaml")


def load_default_text(path):
    with open(path) as fh:
        return fh.read()


def write_override(run_dir, name, text):
    """Write `text` to `<run_dir>/overrides/<name>.yaml` and return its path."""
    out_dir = os.path.join(run_dir, "overrides")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "%s.yaml" % name)
    with open(path, "w") as fh:
        fh.write(text)
    return path
