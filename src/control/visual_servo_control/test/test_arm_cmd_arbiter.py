"""Exactly one source reaches the controller (readiness T1.4, defect #5)."""
import pytest

from visual_servo_control.arm_cmd_arbiter import ArbiterCore

SOURCES = ["home_pose", "servo", "sequencer", "residual"]


def run(core, events):
    """events: ('cmd', source, data) | ('select', source). Returns what reached the controller."""
    out = []
    for ev in events:
        if ev[0] == "cmd":
            verdict, info = core.command(ev[1], ev[2])
            if verdict == "forward":
                out.append((ev[1], info))
        else:
            changed, zero, _ = core.select(ev[1])
            if changed and zero is not None:
                out.append(("arbiter-zero", zero))
    return out


def test_two_enabled_sources_only_the_owner_reaches_the_controller():
    core = ArbiterCore(SOURCES, "home_pose")
    core.select("servo")
    servo, seq = [0.1, -0.2, 0.0, 0.3, 0.0], [0.5, 0.5, 0.5, 0.5, 0.0]
    out = run(core, [("cmd", "servo", servo), ("cmd", "sequencer", seq)] * 5)
    assert out == [("servo", servo)] * 5
    assert core.dropped["sequencer"] == 5 and core.dropped["servo"] == 0


def test_handover_sends_one_zero_then_the_new_owner():
    core = ArbiterCore(SOURCES, "home_pose")
    out = run(core, [("cmd", "home_pose", [0.2] * 5),
                     ("select", "sequencer"),
                     ("cmd", "home_pose", [0.2] * 5),        # late home_pose: dropped
                     ("cmd", "sequencer", [0.1] * 5)])
    assert out == [("home_pose", [0.2] * 5), ("arbiter-zero", [0.0] * 5),
                   ("sequencer", [0.1] * 5)]


def test_unknown_owner_is_refused_and_the_owner_kept():
    core = ArbiterCore(SOURCES, "sequencer")
    changed, zero, detail = core.select("teleop")
    assert not changed and zero is None and core.owner == "sequencer"
    assert detail.startswith("refused")


def test_unknown_source_never_reaches_the_controller():
    core = ArbiterCore(SOURCES, "sequencer")
    assert core.command("teleop", [1.0] * 5)[0] == "drop"


def test_reselecting_the_owner_sends_nothing():
    core = ArbiterCore(SOURCES, "servo")
    core.command("servo", [0.0] * 5)
    assert core.select("servo") == (False, None, "servo already owns the arm")


def test_initial_owner_must_be_a_source():
    with pytest.raises(ValueError):
        ArbiterCore(SOURCES, "teleop")


# ---- watchdog (readiness T2.3): pause the camera, commands become zero ----

def watched(max_age=0.6):
    core = ArbiterCore(SOURCES, "sequencer")
    core.watch(("image", "joint_states"), max_age)
    return core


def test_watchdog_passes_commands_while_inputs_are_fresh():
    core = watched()
    core.seen("image", 10.0)
    core.seen("joint_states", 10.0)
    assert core.command("sequencer", [0.2] * 5, now=10.3)[0] == "forward"


def test_pausing_the_camera_zeroes_every_command():
    core = watched()
    for t in (10.0, 10.2, 10.4):                     # images at 5 Hz ...
        core.seen("image", t)
        core.seen("joint_states", t)
    core.seen("joint_states", 11.2)                  # ... then the camera pauses
    verdict, why = core.command("sequencer", [0.2] * 5, now=11.2)
    assert verdict == "stale" and "image" in why and "0.8" in why
    assert core.zero() == [0.0] * 5
    assert core.stale(11.2) == {"image": pytest.approx(0.8)}


def test_stale_joint_states_also_trip_it():
    core = watched()
    core.seen("image", 20.0)
    core.seen("joint_states", 19.0)
    assert core.command("servo", [0.1] * 5, now=20.0)[0] == "drop"   # not the owner
    assert core.command("sequencer", [0.1] * 5, now=20.0)[0] == "stale"


def test_commands_resume_when_the_camera_returns():
    core = watched()
    core.seen("image", 10.0); core.seen("joint_states", 11.0)
    assert core.command("sequencer", [0.2] * 5, now=11.0)[0] == "stale"
    core.seen("image", 11.1); core.seen("joint_states", 11.1)
    assert core.command("sequencer", [0.2] * 5, now=11.2)[0] == "forward"


def test_an_input_never_seen_is_stale():
    core = watched()
    core.seen("joint_states", 5.0)
    assert core.stale(5.0) == {"image": None}


def test_watchdog_off_never_holds():
    core = ArbiterCore(SOURCES, "sequencer")
    assert core.command("sequencer", [0.2] * 5, now=100.0)[0] == "forward"


def test_the_limit_is_the_servos_input_age():
    from visual_servo_control.active_perception import defaults
    assert defaults()["search_data_max_age_s"] == pytest.approx(0.6)


def test_a_stamp_slightly_ahead_of_the_clock_is_not_stale():
    """MEASURED in Gazebo: /joint_states 0.008 s ahead of the arbiter's clock
    tripped the first watchdog and zeroed every command."""
    core = watched()
    core.seen("image", 30.0)
    core.seen("joint_states", 30.008)
    assert core.stale(30.0) == {}
    assert core.command("sequencer", [0.2] * 5, now=30.0)[0] == "forward"
    core.seen("joint_states", 31.0)                  # a full second ahead: broken clock
    assert "joint_states" in core.stale(30.0)
