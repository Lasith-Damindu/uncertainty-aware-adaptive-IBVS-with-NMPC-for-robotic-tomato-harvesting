#!/usr/bin/env python3
"""Run ONE launch-argument combination with the Gazebo GUI up, then classify it.

CONTRACT: this returns. Always. A combination that hangs is a RESULT, not an
abort -- so every wait here has a deadline, the launch runs in its own SESSION
(setsid) so the whole process group can be signalled at once, and the teardown
escalates SIGINT -> SIGTERM -> SIGKILL -> ws_kill.sh without ever blocking
indefinitely. the development notes' measured traps are the reason each of those is here:
this container's init is `sleep infinity` and never reaps, `pkill -f "ign
gazebo"` kills the shell that types it, and a surviving robot_state_publisher
from run N makes run N+1 fail as "the controllers never came up".

Usage:
    run_combo.py --combo '<json>' --outdir DIR [--window S] [--probe-at S,S,...]
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time

WS = "/home/jetson/ros2_ws/src/uncertainty-aware-adaptive-IBVS-with-NMPC-for-robotic-tomato-harvesting"
SETUP = os.path.join(WS, "setup_env.sh")
WS_KILL = os.path.join(WS, "scripts", "ws_kill.sh")
PROBE = os.path.join(WS, "scripts", "sweep", "probe.py")
LAUNCH_PKG_FILE = ("potato_arm_bringup", "pick_place.launch.py")

#: Arguments held fixed for every run in the campaign, each for a reason the
#: matrix table states. Not axes.
FIXED = {"gui": "true", "seed": "0"}

#: Keys of a combo record that are BOOKKEEPING, not launch arguments.
NOT_AN_ARG = {"combo_id", "tier2_axis", "resolved_world", "resolved_stereo",
              "status", "signature"}


def sh(cmd, timeout=120, env=None):
    """Run a shell command with a deadline. Never raises on failure."""
    try:
        p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True,
                           timeout=timeout, env=env)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "TIMEOUT after %ss: %s" % (timeout, cmd)
    except Exception as exc:                                  # noqa: BLE001
        return 125, "", repr(exc)


def sourced(cmd):
    """`cmd` with the workspace environment sourced, as one bash -c string."""
    return "set +u; source %s >/dev/null 2>&1; %s" % (SETUP, cmd)


def live_gz():
    """(pid, etime, cmd) for every NON-ZOMBIE Fortress process.

    The zombie exclusion is the whole difficulty -- see bringup.launch.py's own
    `_live_gz_servers`, which this mirrors deliberately: the guard that refuses
    to launch reads the same thing, so a disagreement between them would make
    this driver and the launch file tell different stories about one machine.
    """
    pat = re.compile(
        r"^((/bin/)?(ba)?sh -c )?(ruby )?(/\S*/)?(ign|gz) (gazebo|sim)(\s|$)")
    _, out, _ = sh("ps -eo pid=,stat=,etime=,args=", timeout=30)
    found = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        pid, stat, etime, cmd = parts
        if stat.startswith("Z"):
            continue
        if pat.match(cmd):
            found.append((pid, etime, cmd[:90]))
    return found


def live_ws_nodes():
    """Live (non-zombie) processes matching ws_kill.sh's OWN pattern list.

    The patterns are READ OUT OF ws_kill.sh rather than restated, so a node
    added to that list is automatically checked here -- and, more usefully, a
    node MISSING from that list shows up here as a survivor with a name, which
    is exactly the drift its own header warns about.
    """
    pats = []
    txt = open(WS_KILL).read()
    m = re.search(r"PATTERNS=\((.*?)\n\)", txt, re.S)
    if m:
        pats = re.findall(r'"([^"]+)"', m.group(1))
    out = []
    for p in pats:
        _, o, _ = sh("pgrep -f -- %s 2>/dev/null" % json.dumps(p), timeout=20)
        for pid in o.split():
            _, st, _ = sh("ps -o stat=,args= -p %s" % pid, timeout=10)
            st = st.strip()
            if not st or st.startswith("Z"):
                continue
            out.append((pid, st[:100]))
    return out


def teardown(pgid, log):
    """SIGINT -> SIGTERM -> SIGKILL -> ws_kill.sh, each with a deadline."""
    steps = []
    for sig, wait in ((signal.SIGINT, 25), (signal.SIGTERM, 15),
                      (signal.SIGKILL, 5)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            steps.append("%s: group already gone" % sig.name)
            break
        except Exception as exc:                              # noqa: BLE001
            steps.append("%s: %r" % (sig.name, exc))
            break
        steps.append("%s sent" % sig.name)
        t0 = time.time()
        gone = False
        while time.time() - t0 < wait:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                gone = True
                break
            time.sleep(0.5)
        if gone:
            steps.append("group exited after %s" % sig.name)
            break
    rc, o, e = sh("bash %s" % WS_KILL, timeout=180)
    steps.append("ws_kill rc=%d: %s" % (rc, (o + e).strip().splitlines()[-1]
                                        if (o + e).strip() else ""))
    log["teardown"] = steps


# ------------------------------------------------------------------ log scan
#: (signature, regex, what it means). MATCHED IN ORDER -- the first hit wins,
#: so the most specific and most upstream causes come first. Every one of these
#: is a signature this project has ALREADY paid for; the development notes and
#: DESIGN_DECISIONS carry the measurement behind each.
KNOWN = [
    ("second-gz-server-clock-namespacing",
     r"Found additional publishers on /clock|using namespaced clock topic only",
     "A second Fortress server on the shared world name 'ibvs_bench' pushed "
     "this run's /clock to /world/ibvs_bench/clock, which gz_bridge.yaml does "
     "not read. Unrecoverable once decided. the development notes, D-31."),
    ("stale-gz-refused",
     r"refusing to launch: \d+ Gazebo process",
     "bringup.launch.py's own guard fired: a Fortress process was already up."),
    ("cm-service-undiscoverable",
     r"Could not contact service /controller_manager/list_controllers",
     "The controller_manager service never became discoverable within "
     "ctrl_timeout_s. D-52 / the development notes known signature."),
    ("cm-switch-rpc-timeout",
     r"Could not successfully call service .*switch_controller after 3 attempts"
     r"|Switch controller timed out after",
     "The switch RPC itself timed out -- controller_manager 2.54.0 hardcodes "
     "3 attempts x 10 s and no CLI flag reaches it. D-52."),
    ("rsp-description-fetch-stall",
     r"robot_state_publisher service not available"
     r"|failed to send response to /robot_state_publisher/get_parameters",
     "gz_ros2_control's blocking robot_description fetch stalled against DDS "
     "image load. D-55 ordered the stereo bridge after the arm controller for "
     "exactly this."),
    ("duplicate-joint-renamed",
     r"is a duplicate.*renamed|\[fixed\] is a duplicate",
     "Two joints share a name; Gazebo renamed one silently."),
    ("model-uri-unresolved",
     r"Unable to find file with URI|Unable to find uri",
     "IGN_GAZEBO_RESOURCE_PATH does not cover a model:// this world needs; "
     "the world loads with the body missing and no loud error."),
    ("physics-crash",
     r"Segmentation fault|terminate called|core dumped|Assertion .* failed",
     "The simulator died."),
    ("xacro-failed", r"xacro failed for arm=", "Description generation failed."),
    ("launch-setup-raised",
     r"Caught exception in launch|RuntimeError:",
     "A launch-time guard refused this combination."),
    ("node-died",
     r"process has died \[pid \d+, exit code [1-9]",
     "A node exited non-zero UNDER ITS OWN POWER. A negative code is a signal "
     "-- this driver's own teardown -- and is deliberately not matched here."),
]


def scan_log(path, run_bytes=None):
    """Classify the log.

    `run_bytes` is the log's SIZE AT THE MOMENT TEARDOWN STARTED, and splitting
    on it is what makes a death mean something. Everything this driver kills
    exits by signal, so a clean run's tail is a wall of

        [ERROR] [tomato_detector_node-11]: process has died
                [pid 3572, exit code -2, ...]

    -- 14 of them on the calibration run, one per node. Counting those as
    failures would fail every combination in the matrix, including the ones
    that worked perfectly. Only what happened BEFORE teardown is the run.
    """
    full = open(path, errors="replace").read()
    txt = full[:run_bytes] if run_bytes else full
    after = full[run_bytes:] if run_bytes else ""
    hits = []
    for sig, pat, why in KNOWN:
        m = re.search(pat, txt)
        if m:
            hits.append({"signature": sig, "why": why,
                         "evidence": txt[max(0, m.start() - 120):m.end() + 200]
                                        .strip()})
    errors = re.findall(r"^.*\[ERROR\].*$", txt, re.M)
    warns = re.findall(r"^.*\[WARN\].*$", txt, re.M)
    deaths = re.findall(r"^.*process has died.*$", txt, re.M)
    # A NEGATIVE exit code is a SIGNAL, not a fault: -2 is SIGINT, -15 SIGTERM,
    # -9 SIGKILL. Before teardown, a node dying by signal is still a real event
    # (something else killed it), so both are kept -- but apart, because only
    # the non-signal ones are the node's own failure.
    def _split(ds):
        sig = [d for d in ds if re.search(r"exit code -\d+", d)]
        own = [d for d in ds if not re.search(r"exit code -\d+", d)]
        return own, sig
    own_deaths, sig_deaths = _split(deaths)
    after_deaths = re.findall(r"^.*process has died.*$", after, re.M)
    after_own, _after_sig = _split(after_deaths)
    return {
        "bytes": len(txt), "bytes_after_teardown": len(after),
        "known_hits": hits,
        "n_error": len(errors), "n_warn": len(warns),
        "errors": errors[:60],
        "deaths_own_exit": own_deaths[:40],
        "deaths_by_signal": sig_deaths[:40],
        "deaths_after_teardown_own_exit": after_own[:20],
        "deaths": deaths[:40],
        "warn_kinds": sorted(set(
            re.sub(r"\d+", "N", w.split("]")[-1].strip())[:120]
            for w in warns))[:40],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combo", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--window", type=float, default=300.0)
    ap.add_argument("--probe-at", default="")
    a = ap.parse_args()

    combo = json.loads(a.combo)
    cid = combo.get("combo_id", "C???")
    d = os.path.join(a.outdir, cid)
    os.makedirs(d, exist_ok=True)
    log = {"combo": combo, "window_s": a.window, "started": time.time()}

    args = dict(FIXED)
    args.update({k: v for k, v in combo.items()
                 if k not in NOT_AN_ARG and v != ""})
    argstr = " ".join("%s:=%s" % (k, v) for k, v in sorted(args.items()))
    cmd = "ros2 launch %s %s %s" % (LAUNCH_PKG_FILE[0], LAUNCH_PKG_FILE[1],
                                    argstr)
    log["command"] = cmd

    # ---- pre-clean, and PROVE it -----------------------------------------
    sh("bash %s --quiet" % WS_KILL, timeout=180)
    time.sleep(3)
    log["pre_live_gz"] = live_gz()
    log["pre_live_ws"] = live_ws_nodes()

    # ---- launch ----------------------------------------------------------
    logpath = os.path.join(d, "launch.log")
    lf = open(logpath, "wb")
    env = dict(os.environ)
    env["UA_SWEEP_COMBO"] = cid
    proc = subprocess.Popen(["bash", "-c", sourced("exec " + cmd)],
                            stdout=lf, stderr=subprocess.STDOUT,
                            start_new_session=True, env=env)
    pgid = os.getpgid(proc.pid)
    log["pid"], log["pgid"] = proc.pid, pgid
    t_launch = time.time()

    probe_at = [float(x) for x in a.probe_at.split(",") if x.strip()] or \
               [a.window - 30.0]
    probes = []
    died_early = None
    for when in sorted(probe_at):
        while time.time() - t_launch < when:
            if proc.poll() is not None and died_early is None:
                died_early = {"t": round(time.time() - t_launch, 1),
                              "rc": proc.returncode}
                break
            time.sleep(1.0)
        if died_early:
            break
        rc, out, err = sh(sourced("python3 %s 10" % PROBE), timeout=180)
        try:
            pj = json.loads(out)
        except Exception:                                      # noqa: BLE001
            pj = {"probe_error": err[-2000:] or out[-2000:], "rc": rc}
        pj["t_since_launch_s"] = round(time.time() - t_launch, 1)
        probes.append(pj)
        with open(os.path.join(d, "probe_%03d.json" % len(probes)), "w") as fh:
            json.dump(pj, fh, indent=1, sort_keys=True)
    log["died_early"] = died_early
    log["probes"] = probes

    # hold to the end of the window even if probing finished early
    while time.time() - t_launch < a.window and proc.poll() is None:
        time.sleep(1.0)
    log["launch_rc"] = proc.poll()
    log["wall_s"] = round(time.time() - t_launch, 1)

    # ---- teardown, and PROVE it ------------------------------------------
    lf.flush()
    log["bytes_at_teardown"] = os.path.getsize(logpath)
    teardown(pgid, log)
    lf.close()
    time.sleep(3)
    log["post_live_gz"] = live_gz()
    log["post_live_ws"] = live_ws_nodes()
    log["zombies"] = int(sh("ps -eo stat --no-headers | grep -c Z")[1] or 0)

    log["log_scan"] = scan_log(logpath, log.get("bytes_at_teardown"))
    with open(os.path.join(d, "run.json"), "w") as fh:
        json.dump(log, fh, indent=1, sort_keys=True, default=str)
    print(json.dumps({"combo_id": cid, "wall_s": log["wall_s"],
                      "died_early": died_early,
                      "known": [h["signature"]
                                for h in log["log_scan"]["known_hits"]],
                      "deaths_own": len(log["log_scan"]["deaths_own_exit"]),
                      "n_error": log["log_scan"]["n_error"]}))


if __name__ == "__main__":
    main()
