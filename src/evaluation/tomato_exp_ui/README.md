# tomato_exp_ui

A local PyQt5 control panel over `potato_arm_bringup/pick_place.launch.py`:
set launch args and YAML overrides, start/stop a run with the Gazebo GUI
visible, watch a live reachable/picked/remaining view, and get a documented
per-run dataset for a later residual-training step. It orchestrates the
existing pipeline (detector, hybrid IBVS, grasp sequencer) -- it does not
reimplement any of it.

Framework: **PyQt5** (confirmed installed on this Jetson: 5.15.3). No web
server, no browser.

## Install

Build it like any other package in this workspace:

```bash
source /home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/setup_env.sh
cd /home/jetson/ros2_ws
colcon build --packages-select tomato_exp_ui --symlink-install
```

Make it launchable as a normal desktop app (one-time, after the build
above):

```bash
mkdir -p ~/.local/bin ~/.local/share/applications
ln -sf /home/jetson/ros2_ws/install/tomato_exp_ui/share/tomato_exp_ui/desktop/tomato-exp-ui \
       ~/.local/bin/tomato-exp-ui
ln -sf /home/jetson/ros2_ws/install/tomato_exp_ui/share/tomato_exp_ui/desktop/tomato-exp-ui.desktop \
       ~/.local/share/applications/tomato-exp-ui.desktop
```

`~/.local/bin` is not on `$PATH` by default in this container. Add it once
(e.g. in `~/.bashrc`): `export PATH="$HOME/.local/bin:$PATH"`. Until then,
use one of the run commands below directly.

## Run

Any of these are equivalent; pick whichever fits:

```bash
# 1. Desktop entry (after the PATH fix above, or from an app grid that reads
#    ~/.local/share/applications) -- double-click "Tomato Harvest Experiment UI"

# 2. The installed wrapper script directly (sources the workspace itself)
/home/jetson/ros2_ws/install/tomato_exp_ui/share/tomato_exp_ui/desktop/tomato-exp-ui

# 3. tomato-exp-ui, once ~/.local/bin is on PATH
tomato-exp-ui

# 4. Plain ros2 run, from an already-sourced shell
source /home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting/setup_env.sh
ros2 run tomato_exp_ui tomato_exp_ui
```

All four require an X display (`DISPLAY` set to a real X server -- this is
a GUI app, not a headless tool) and, per this workspace's own environment
notes, must run from inside the `ros2_humble` container.

## Using it

**Launch args tab** -- every field is a real `pick_place.launch.py`
argument (scene, world, crop, seed, method, `harvest_all`, `base_x_world`/
`base_y_world`, `ibvs_lambda`, reach-shell overrides, etc.), pre-filled
with that launch file's own defaults. A blank text field means "use the
launch file's own default" -- the same convention the launch file itself
uses throughout, so leaving something blank is never a mistake.

**sim_params.yaml / tomato_biophysics.yaml tabs** -- the full text of each
file, loaded fresh from the source tree every time the UI starts. Edit
freely; the SOURCE FILE IS NEVER WRITTEN TO. If the text differs from the
file on disk when you press Start, the edited text is written to a
per-run override file under that run's own directory and passed to the
pipeline (`sim_params_path`, `biophysics_path`); if unchanged, nothing
extra is passed and the pipeline uses its installed defaults, unmodified.
"Reset to file default" reloads the on-disk file into the editor,
discarding in-editor changes.

**Start / Stop / Reset** -- Start builds and runs the `ros2 launch`
command (through `setup_env.sh`, so it works even if the shell the UI
itself was launched from was not sourced) and streams its combined
stdout/stderr into the log pane. `harvest_all:=true` is the default, so a
run auto-picks every reachable fruit one by one using the existing grasp
sequencer's own loop -- this UI does not drive the arm itself. Stop sends
`SIGTERM` to the launch process and then always runs `scripts/ws_kill.sh`
(not optional -- see that script's own docs on why a `SIGTERM`/`SIGKILL`
alone leaves ROS nodes behind in this container). Reset clears the log
pane and live counters without touching a still-running process (stop it
first, or Reset will stop it for you).

**Live status strip + attempt table** -- parsed from the pipeline's own
log lines (`tomato_exp_ui/parser.py`): reachable/picked counts, current
sequencer stage, and one row per pick attempt with its target fruit id
(read from the sequencer's own "displacements" report, the fruit it
actually moved -- the pipeline visually servos to whatever the detector
tracks and does not pre-announce a target fruit id, so this is the closest
available reading), verdict and reason. This is a real-time VIEW, not the
authoritative record -- see the dataset section below for that.

## Where a run's data goes

`~/potato_arm_runs/exp_ui/<run_id>/` (one directory per run,
`run_id` = start timestamp `YYYYMMDD_HHMMSS`):

| file | contents |
|---|---|
| `manifest.json` | every launch arg used, resolved YAML-override paths + their sha256, the base pose, start/end timestamps, final counts |
| `attempts.jsonl` | one JSON object per pick attempt (index, target, verdict, reason, displacements, timestamps), appended live as the log is parsed |
| `errors.jsonl` | one JSON object per detected run-time error (category, raw log line, how the UI responded) |
| `log.txt` | the raw merged stdout/stderr, unfiltered -- `attempts.jsonl`/`errors.jsonl` are derived from this, so a parsing bug is recoverable by re-reading it |
| `recorder/` | `pipeline_recorder_node`'s own workbook (CSV sheets, or `.xlsx` if `openpyxl` is available) -- the AUTHORITATIVE per-frame/per-stage record (detections, servo state, planned/executed paths, tactile forces). `attempts.jsonl` is a coarser, log-derived summary of the same sequence; cross-reference the two by attempt index and target fruit id, don't treat one as a replacement for the other |

Full schema documentation, with the reasoning behind each field, lives in
`tomato_exp_ui/dataset.py`'s module docstring -- read that before writing
anything that consumes this dataset for residual training.

## Error handling

Every run-time error the log parser recognises (`FATAL`, a Python
traceback, "Could not contact service /controller_manager", a died
process, the known spawn-time gripper-weld-detach bug) is logged to
`errors.jsonl` with its category. Most of these are already handled by the
pipeline itself and need no UI intervention: the controller spawner
retries itself (D-52), and the harvest loop skips a failed pick and moves
on to the next reachable fruit rather than aborting the trial. The ONE
case this UI actively intervenes on is the whole `ros2 launch` process
dying before the harvest loop ever reports done (not a clean finish, not a
user-requested Stop) -- it retries once, after `ws_kill.sh` cleanup, and
logs that it did so.

## Known limitations

* **Static vs. live reachability.** The reach-shell/camera-FOV placement
  this workspace derives at launch time (`scene_geometry.base_xyz_world`,
  D-53/D-54) is computed from the plant's DECLARED (spawn) geometry, not
  its live, gravity-settled pose -- which the docs already note can shift a
  fruit centre 16-33 mm. On a tight reach shell (8 cm radius band, 12 cm
  height band) that is sometimes enough to change which specific anchors
  end up reachable once the scene has settled, independent of anything
  this UI does.
* **The attempt table's "target" is inferred, not announced.** See the
  "Live status strip" note above -- the pipeline visually servos to
  whatever the detector tracks; the fruit id shown is read back from the
  displacement report after the fact.
* **Stop is not instantaneous.** `ws_kill.sh` runs detached so the UI does
  not freeze, but the simulator and its ~15 nodes can take several wall
  seconds to actually exit.
