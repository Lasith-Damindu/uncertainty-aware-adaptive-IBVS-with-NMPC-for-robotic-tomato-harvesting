"""Checkpoints, and refusing to load the wrong one.

A checkpoint is not just weights. It is weights PLUS the observation layout
they were trained against, PLUS the config that defined the observation
scales, the residual bound and the joint limits. Load weights against a
different layout and nothing raises: the network reads confidence where it
expects depth, produces a plausible 5-vector, and the arm moves. That failure
is silent, and this rig has already lost a week to a silent frame error (the
transposed R_CAM_OPT).

So every checkpoint carries:

    obs_layout      the LAYOUT list, by name and width
    config_sha256   the exact config bytes it was trained under
    git_sha         the workspace revision
    base_kind       "ibvs" or "nmpc" -- a residual for one is not a residual
                    for the other, even though the shapes match

and `load_policy` compares all four, refusing on a layout mismatch and
WARNING LOUDLY, with both hashes printed, on a config mismatch. Config is a
warning rather than a refusal because retuning a reward weight legitimately
changes the hash without invalidating the weights; layout is a refusal
because it always does.
"""

import os

import numpy as np
import torch

from . import features


class CheckpointError(RuntimeError):
    pass


def layout_signature():
    return [[name, int(dim)] for name, dim, _c in features.LAYOUT]


def save(path, agent, cfg, config_sha, git_sha, step, extra=None):
    """Write a checkpoint. Creates the directory if needed."""
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.isdir(d):
        os.makedirs(d)
    payload = dict(
        agent=agent.state_dict(),
        obs_layout=layout_signature(),
        obs_dim=features.observation_dim(),
        act_dim=agent.act_dim,
        config=cfg,
        config_sha256=config_sha,
        git_sha=git_sha,
        base_kind=cfg["base"]["kind"],
        step=int(step),
        extra=extra or {},
    )
    torch.save(payload, path)
    return path


def load(path, map_location="cpu"):
    """Raw payload, with the layout check applied. Does not build an agent."""
    # weights_only defaults to True from torch 2.6 and this payload is a dict
    # of our own tensors and plain Python, not arbitrary pickled classes. The
    # try/except covers torch 2.0.0+nv on the Xavier, where the kwarg does not
    # exist -- NOT a fallback to something less safe by choice.
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=map_location)

    want = layout_signature()
    got = [[n, int(d)] for n, d in payload.get("obs_layout", [])]
    if got != want:
        raise CheckpointError(
            "observation layout mismatch: this checkpoint was trained on\n"
            "  %s\nand this code builds\n  %s\n"
            "Loading it anyway would feed the network the wrong field in "
            "every slot and produce a plausible command from a scrambled "
            "observation. Retrain, or check out the revision in git_sha=%r."
            % (got, want, payload.get("git_sha")))
    return payload


def build_agent(payload, cfg=None, device="cpu"):
    """An SAC agent with the checkpoint's weights loaded.

    Imported lazily so that a node that only needs to READ a checkpoint's
    metadata does not pay for constructing optimisers.
    """
    from . import sac
    cfg = cfg if cfg is not None else payload["config"]
    agent = sac.SAC(int(payload["obs_dim"]), int(payload["act_dim"]), cfg,
                    device=device)
    agent.load_state_dict(payload["agent"])
    return agent


def check_config_match(payload, config_sha, log=None):
    """True if the live config is the one the checkpoint was trained under.

    Returns the answer AND says so, with both hashes, rather than failing
    quietly. The caller decides what to do; the node logs it and publishes it
    on ResidualState so a run can be audited after the fact.
    """
    same = (payload.get("config_sha256") == config_sha)
    if not same and log is not None:
        log("residual policy: config MISMATCH. checkpoint was trained under "
            "sha256=%s, the live config is sha256=%s. The residual bound, the "
            "observation scales or the joint limits may differ from training. "
            "Running anyway; the mismatch is published on ~residual_state."
            % (payload.get("config_sha256"), config_sha))
    return same


def export_torchscript(agent, path):
    """TorchScript the ACTOR only, deterministic, for the live node.

    The critic is training machinery and has no business on the robot. The
    exported module takes an observation and returns the deterministic action
    -- the mode of the squashed Gaussian -- because a stochastic policy would
    make two identical frames produce two different commands.

    Exported on CPU: this is a 2x256 MLP, and on the Xavier the GPU is
    contended with Gazebo's camera rendering (the development notes). Whether that is the
    right call is a measurement, and `residual_policy_node` publishes the
    per-frame inference time so it can be made.
    """
    actor = agent.actor.eval()

    class DeterministicActor(torch.nn.Module):
        def __init__(self, inner):
            super(DeterministicActor, self).__init__()
            self.net = inner.net
            self.mu = inner.mu

        def forward(self, obs):
            return torch.tanh(self.mu(self.net(obs)))

    m = DeterministicActor(actor)
    example = torch.zeros(1, agent.obs_dim)
    traced = torch.jit.trace(m, example)

    # A trace is only valid if it agrees with the module it traced. Checking
    # is three lines and catches the whole class of "the export silently
    # dropped a branch" bug.
    with torch.no_grad():
        probe = torch.randn(8, agent.obs_dim)
        ref, _ = actor(probe, deterministic=True, with_logprob=False)
        out = traced(probe)
    err = float(torch.max(torch.abs(ref - out)).item())
    if err > 1e-5:
        raise CheckpointError(
            "TorchScript export disagrees with the eager actor by %.3g > "
            "1e-5 on a random probe. Do not deploy it." % err)

    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.isdir(d):
        os.makedirs(d)
    traced.save(path)
    return path, err


def write_result_header(fh, cfg, config_sha, git_sha, extra_lines=()):
    """The provenance block every result file in this project starts with."""
    fh.write("# ua_ibvs_rl result\n")
    fh.write("# git_sha: %s\n" % git_sha)
    fh.write("# config_sha256: %s\n" % config_sha)
    fh.write("# base_kind: %s\n" % cfg["base"]["kind"])
    fh.write("# u_res_frac: %s\n" % cfg["residual"]["u_res_frac"])
    fh.write("# observation_dim: %d\n" % features.observation_dim())
    for line in extra_lines:
        fh.write("# %s\n" % line)
    fh.write("#\n")


def hardware_state():
    """What the CPU governor and nvpmodel actually are, right now.

    Every timing number in this project has to record these, because
    `jetson_clocks` is NOT sticky across boots and a timing recorded under
    `schedutil` is not admissible. Returns 'unavailable' off-Jetson rather
    than guessing.
    """
    out = {}
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as fh:
            out["scaling_governor"] = fh.read().strip()
    except IOError:
        out["scaling_governor"] = "unavailable"
    try:
        with open("/var/lib/nvpmodel/status") as fh:
            out["nvpmodel"] = fh.read().strip()
    except IOError:
        out["nvpmodel"] = "unavailable"
    out["numpy"] = np.__version__
    out["torch"] = torch.__version__
    out["cuda_available"] = bool(torch.cuda.is_available())
    return out
