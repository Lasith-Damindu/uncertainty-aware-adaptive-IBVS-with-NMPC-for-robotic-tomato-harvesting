"""Start/stop `pick_place.launch.py` as a child process and stream its output.

Runs everything through `bash -lc "source setup_env.sh && ros2 launch ..."`
rather than invoking `ros2` directly, because the development notes is explicit that ROS 2
lives only inside the container and an unsourced shell fails late and
silently (`ros2: command not found` written to a log nobody reads). Sourcing
here, every time, removes that whole failure class rather than relying on the
UI having been launched from an already-sourced shell.
"""
import os
import shlex
import time

from PyQt5.QtCore import QObject, QProcess, pyqtSignal

WORKSPACE_ROOT = os.environ.get(
    "UA_REPO_ROOT",
    os.path.expanduser("~/ros2_ws/src/%s" % "uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting"))
SETUP_ENV = os.path.join(WORKSPACE_ROOT, "setup_env.sh")
WS_KILL = os.path.join(WORKSPACE_ROOT, "scripts", "ws_kill.sh")


class LaunchRunner(QObject):
    line_received = pyqtSignal(str)
    finished = pyqtSignal(int)          # exit code (or -1 if killed/never started)
    started = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc = None
        self._stopped_by_user = False

    def is_running(self):
        return self._proc is not None and self._proc.state() != QProcess.NotRunning

    def start(self, launch_args):
        """`launch_args`: dict of {arg_name: value_str}. An empty-string
        value is OMITTED from the command line rather than passed as
        `name:=` -- `ros2 launch` rejects `name:=<empty>` outright
        ("malformed launch argument"), and every arg in
        pick_place.launch.py already treats "not given" the same as "given
        empty" (its own default), so omitting is equivalent and actually
        works."""
        if self.is_running():
            raise RuntimeError("a run is already active; stop it first")
        self._stopped_by_user = False
        arg_str = " ".join(
            "%s:=%s" % (k, shlex.quote(str(v)))
            for k, v in launch_args.items() if str(v) != "")
        cmd = ("source %s && exec ros2 launch potato_arm_bringup "
              "pick_place.launch.py %s") % (shlex.quote(SETUP_ENV), arg_str)
        self._proc = QProcess(self)
        self._proc.setProcessChannelMode(QProcess.MergedChannels)
        self._proc.readyReadStandardOutput.connect(self._on_output)
        self._proc.finished.connect(self._on_finished)
        # New process group so Stop can signal the whole `ros2 launch` tree,
        # not just the `bash -lc` wrapper -- `ros2 launch` forwards SIGINT to
        # its children on its own, but only if IT receives one.
        self._proc.setProgram("bash")
        self._proc.setArguments(["-lc", cmd])
        self._proc.start()
        self.started.emit()

    def stop(self, wall_timeout_s=3.0):
        """`terminate()` (SIGTERM to the `bash -lc 'exec ros2 launch ...'`
        process, which `exec` made INTO `ros2 launch` itself, so this is a
        graceful request, not a kill) then, always, `ws_kill.sh` --
        REQUIRED, not optional, per the development notes: a killed/terminated launch
        leaves its ROS nodes behind because this container's `sleep
        infinity` init never reaps them, and `gz_kill.sh` alone does not
        know about them. Deliberately NOT `os.killpg`: QProcess does not put
        its child in a new process group by default, so signalling "the
        group" here would signal this UI's own group too.
        """
        self._stopped_by_user = True
        if self._proc is not None and self.is_running():
            self._proc.terminate()
            t0 = time.time()
            while self.is_running() and time.time() - t0 < wall_timeout_s:
                self._proc.waitForFinished(500)
            if self.is_running():
                self._proc.kill()
                self._proc.waitForFinished(3000)
        self._run_ws_kill()

    def _run_ws_kill(self):
        # Detached, not waited on: ws_kill.sh can take several seconds
        # (it TERMs, waits, then KILLs anything still up), and blocking the
        # Qt event loop here would freeze the whole UI on every Stop click.
        cleanup = QProcess(self)
        cleanup.start("bash", [WS_KILL])

    def _on_output(self):
        data = bytes(self._proc.readAllStandardOutput())
        text = data.decode("utf-8", errors="replace")
        for line in text.splitlines():
            self.line_received.emit(line)

    def _on_finished(self, exit_code, _exit_status):
        if self._stopped_by_user:
            exit_code = -1
        self.finished.emit(exit_code)
