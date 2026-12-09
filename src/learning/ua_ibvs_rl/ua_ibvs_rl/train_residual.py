#!/usr/bin/env python3
"""Train the residual policy in the analytic environment (Phase R2).

    ros2 run ua_ibvs_rl train_residual --out results/r2_seed0
    python3 scripts/train_residual.py --bench          # throughput only
    python3 scripts/train_residual.py --base-only 200  # the A0 arm, no policy

WHAT THIS SCRIPT IS CAREFUL ABOUT, and why each one is not incidental.

PAIRED EVALUATION. Every evaluation runs the residual arm and the base-only
arm over the SAME episode seeds, so the comparison is paired and the
Wilcoxon signed-rank test of EXPERIMENTS.md applies. An unpaired comparison
between two runs of a randomised environment mostly measures the environment.

TIMEOUT IS NOT TERMINAL. The bootstrap mask passed to the buffer is True only
for a genuine terminal -- converged, latched, FOV exit, HALT. Running out of
episode clock is not evidence that the state was worthless, and marking it
terminal teaches the critic that slow is as bad as lost.

THE ALPHA RAMP. The residual scale goes 0 -> 1 linearly over
residual.alpha_ramp_steps. At step 0 the behaviour policy IS the base
controller, so the buffer starts with on-distribution data from a controller
that works, and the critic has something to fit before the actor is allowed
to move anything.

NOTHING IS REPORTED THAT WAS NOT MEASURED. The CSV carries every reward term
separately so a run can be re-scored offline, and the header carries the git
SHA, the config hash and the observed CPU governor. A timing line from a
machine whose governor was `schedutil` says so.
"""

import argparse
import csv
import os
import sys
import time

import numpy as np

# Allow running from a source checkout without a colcon build.
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ua_ibvs_rl import config as cfgmod          # noqa: E402

cfgmod.bootstrap_source_path()   # sibling workspace packages, source checkout
from ua_ibvs_rl import policy_io, replay, sac    # noqa: E402
from ua_ibvs_rl.envs import AnalyticServoEnv, VectorAnalyticEnv  # noqa: E402


def alpha_at(step, cfg):
    """Linear 0 -> alpha_deploy over alpha_ramp_steps, then flat."""
    ramp = float(cfg["residual"]["alpha_ramp_steps"])
    top = float(cfg["residual"]["alpha_deploy"])
    if ramp <= 0.0:
        return top
    return float(min(1.0, step / ramp) * top)


def run_episode(env, agent, alpha, deterministic=True):
    """One episode. `agent=None` means the base-only arm (residual == 0)."""
    obs = env.reset()
    total = 0.0
    info = None
    while True:
        if agent is None:
            a = np.zeros(env.action_dim)
            step_alpha = 0.0
        else:
            a = agent.act(obs, deterministic=deterministic)
            step_alpha = alpha
        obs, r, done, info = env.step(a, alpha=step_alpha)
        total += r
        if done:
            break
    return total, info


def evaluate(cfg, agent, seeds, alpha):
    """Paired evaluation: both arms, same seeds, same episodes.

    Returns a dict of aggregate metrics for each arm plus the paired deltas.
    Medians, not means: EXPERIMENTS.md reports medians with bootstrap CIs
    because success time is bounded below and heavily right-skewed, and a
    mean over a distribution with a timeout ceiling is not a location.
    """
    out = {}
    for name, ag in (("base", None), ("residual", agent)):
        rows = []
        for sd in seeds:
            env = AnalyticServoEnv(cfg, seed=int(sd))
            ret, info = run_episode(env, ag, alpha)
            rows.append(dict(
                ret=ret,
                success=1.0 if info["succeeded"] else 0.0,
                steps=float(info["steps"]),
                gt_jaw_error_m=float(info["gt_jaw_error_m"]),
                lost=1.0 if info["lost_frame"] else 0.0,
                halted=1.0 if info["halted"] else 0.0,
                fov_px=float(info["fov_px"]),
                a_norm=float(info["a_norm"]),
            ))
        out[name] = rows

    agg = {}
    for name in ("base", "residual"):
        rows = out[name]
        agg[name + "_success"] = float(np.mean([r["success"] for r in rows]))
        agg[name + "_return"] = float(np.median([r["ret"] for r in rows]))
        agg[name + "_steps"] = float(np.median([r["steps"] for r in rows]))
        agg[name + "_gt_err"] = float(np.median(
            [r["gt_jaw_error_m"] for r in rows]))
        agg[name + "_lost"] = float(np.mean([r["lost"] for r in rows]))
        agg[name + "_halted"] = float(np.mean([r["halted"] for r in rows]))
    pairs = list(zip(out["base"], out["residual"]))
    # THREE paired deltas, not one. The median paired RETURN delta is
    # dominated by the episodes both arms handle the same way, and can sit
    # near zero while the success rate moves a long way -- which is exactly
    # what a residual that only helps in the hard episodes looks like.
    # Reporting only the return would hide the effect H11 predicts.
    agg["paired_return_delta"] = float(np.median([b["ret"] - a["ret"]
                                                  for a, b in pairs]))
    agg["paired_success_delta"] = float(np.mean([b["success"] - a["success"]
                                                 for a, b in pairs]))
    agg["paired_steps_delta"] = float(np.median([b["steps"] - a["steps"]
                                                 for a, b in pairs]))
    agg["mean_a_norm"] = float(np.mean([r["a_norm"] for r in out["residual"]]))
    return agg


def bench(cfg, n_steps=4000):
    """Measured control-step throughput of the analytic environment.

    Reported, never claimed. The number depends entirely on the machine it
    was run on, and the machine is printed with it.
    """
    env = AnalyticServoEnv(cfg, seed=0)
    env.reset()
    zero = np.zeros(env.action_dim)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        _o, _r, d, _i = env.step(zero, alpha=0.0)
        if d:
            env.reset()
    dt = time.perf_counter() - t0
    hw = policy_io.hardware_state()
    print("analytic env: %d steps in %.2f s = %.0f control steps/s"
          % (n_steps, dt, n_steps / dt))
    print("Gazebo closed-loop rate on this rig is 6.07 Hz MEASURED, so the "
          "ratio is %.0fx -- but this number was measured HERE:"
          % ((n_steps / dt) / 6.07))
    for k, v in sorted(hw.items()):
        print("  %-18s %s" % (k, v))
    if hw["scaling_governor"] not in ("performance",):
        print("  NOTE: governor is %r, not 'performance'. On the Xavier a "
              "timing recorded this way is not admissible -- a human must "
              "run `sudo nvpmodel -m 0 && sudo jetson_clocks --fan` first."
              % hw["scaling_governor"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="results/residual_rl")
    ap.add_argument("--steps", type=int, default=None,
                    help="override train.total_steps")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--eval-episodes", type=int, default=None)
    ap.add_argument("--bench", action="store_true",
                    help="measure environment throughput and exit")
    ap.add_argument("--base-only", type=int, default=0, metavar="N",
                    help="run N base-only episodes and print the A0 numbers")
    args = ap.parse_args()

    cfg, config_sha = cfgmod.load(args.config)
    git_sha = cfgmod.git_sha()

    if args.bench:
        bench(cfg)
        return 0

    if args.base_only:
        seeds = list(range(10000, 10000 + args.base_only))
        rows = []
        for sd in seeds:
            env = AnalyticServoEnv(cfg, seed=sd)
            ret, info = run_episode(env, None, 0.0)
            rows.append((ret, info))
        succ = np.mean([1.0 if i["succeeded"] else 0.0 for _r, i in rows])
        print("base-only over %d episodes (config %s, git %s)"
              % (len(rows), config_sha[:12], git_sha))
        print("  success        %.3f" % succ)
        print("  median return  %.2f" % np.median([r for r, _i in rows]))
        print("  median steps   %.1f" % np.median([i["steps"] for _r, i in rows]))
        print("  median gt jaw error %.4f m"
              % np.median([i["gt_jaw_error_m"] for _r, i in rows]))
        print("  lost frame     %.3f"
              % np.mean([1.0 if i["lost_frame"] else 0.0 for _r, i in rows]))
        print("  halted         %.3f"
              % np.mean([1.0 if i["halted"] else 0.0 for _r, i in rows]))
        return 0

    tr = cfg["train"]
    total_steps = int(args.steps or tr["total_steps"])
    seed = int(args.seed if args.seed is not None else tr["seed"])
    n_envs = int(args.n_envs or tr["n_envs"])
    eval_every = int(args.eval_every or tr["eval_every"])
    eval_episodes = int(args.eval_episodes or tr["eval_episodes"])
    start_steps = int(cfg["sac"]["start_steps"])
    updates_per_step = int(cfg["sac"]["updates_per_step"])

    outdir = os.path.abspath(args.out)
    if not os.path.isdir(outdir):
        os.makedirs(outdir)

    np.random.seed(seed)
    venv = VectorAnalyticEnv(cfg, n_envs, seed=seed)
    agent = sac.SAC(venv.observation_dim, venv.action_dim, cfg, seed=seed)
    buf = replay.ReplayBuffer(int(cfg["sac"]["replay_capacity"]),
                              venv.observation_dim, venv.action_dim, seed=seed)

    # Evaluation seeds are disjoint from training seeds by construction:
    # training uses seed..seed+n_envs, evaluation uses 10^6 + k. A held-out
    # set that overlaps the training set is not held out.
    eval_seeds = [1000000 + k for k in range(eval_episodes)]

    log_path = os.path.join(outdir, "train_log.csv")
    fh = open(log_path, "w")
    policy_io.write_result_header(
        fh, cfg, config_sha, git_sha,
        extra_lines=["seed: %d" % seed,
                     "n_envs: %d" % n_envs,
                     "total_steps: %d" % total_steps,
                     "hardware: %r" % policy_io.hardware_state()])
    writer = csv.writer(fh)
    writer.writerow(["step", "alpha", "ep_return_mean", "success_rate",
                     "loss_q", "loss_pi", "sac_alpha", "logp", "q_mean",
                     "steps_per_s"])

    eval_path = os.path.join(outdir, "eval_log.csv")
    efh = open(eval_path, "w")
    policy_io.write_result_header(efh, cfg, config_sha, git_sha,
                                  extra_lines=["PAIRED: both arms run the "
                                               "same episode seeds"])
    ewriter = None

    obs = venv.reset()
    ep_returns = np.zeros(n_envs)
    recent_returns = []
    recent_success = []
    stats = dict(loss_q=float("nan"), loss_pi=float("nan"),
                 alpha=float("nan"), logp=float("nan"), q_mean=float("nan"))

    t0 = time.perf_counter()
    step = 0
    print("training: %d steps, %d envs, obs_dim=%d, config %s, git %s"
          % (total_steps, n_envs, venv.observation_dim, config_sha[:12], git_sha))

    while step < total_steps:
        alpha = alpha_at(step, cfg)

        if step < start_steps:
            # Uniform-random RESIDUALS on top of a working base controller --
            # never a random arm. This is the whole reason exploration is safe
            # to do at full scale here: the worst random action is a 25%
            # perturbation of a command that was already projected.
            actions = np.random.uniform(-1.0, 1.0,
                                        size=(n_envs, venv.action_dim))
        else:
            actions = agent.act(obs, deterministic=False)

        next_obs, rews, dones, infos = venv.step(actions, alpha=alpha)

        for i in range(n_envs):
            # Bootstrap mask: a timeout is NOT terminal.
            terminal = bool(infos[i]["succeeded"] or infos[i]["failed"])
            buf.add(obs[i], actions[i], rews[i], next_obs[i], terminal)
            ep_returns[i] += rews[i]
            if dones[i]:
                recent_returns.append(float(ep_returns[i]))
                recent_success.append(1.0 if infos[i]["succeeded"] else 0.0)
                ep_returns[i] = 0.0

        obs = next_obs
        step += n_envs

        if len(buf) >= cfg["sac"]["batch_size"] and step >= start_steps:
            for _ in range(updates_per_step * n_envs):
                stats = agent.update(buf)

        if step % int(tr["log_every"]) < n_envs:
            sps = step / max(time.perf_counter() - t0, 1e-9)
            writer.writerow([
                step, "%.4f" % alpha,
                "%.3f" % (np.mean(recent_returns[-50:])
                          if recent_returns else float("nan")),
                "%.3f" % (np.mean(recent_success[-50:])
                          if recent_success else float("nan")),
                "%.5f" % stats["loss_q"], "%.5f" % stats["loss_pi"],
                "%.5f" % stats["alpha"], "%.3f" % stats["logp"],
                "%.3f" % stats["q_mean"], "%.1f" % sps])
            fh.flush()
            print("step %7d  alpha %.2f  ret %8.2f  succ %.3f  "
                  "loss_q %9.3f  a %.3f  %.0f steps/s"
                  % (step, alpha,
                     np.mean(recent_returns[-50:]) if recent_returns else float("nan"),
                     np.mean(recent_success[-50:]) if recent_success else float("nan"),
                     stats["loss_q"], stats["alpha"], sps))

        if eval_every > 0 and step % eval_every < n_envs and step >= start_steps:
            agg = evaluate(cfg, agent, eval_seeds, alpha)
            if ewriter is None:
                ewriter = csv.writer(efh)
                ewriter.writerow(["step", "alpha"] + sorted(agg.keys()))
            ewriter.writerow([step, "%.4f" % alpha]
                             + ["%.5f" % agg[k] for k in sorted(agg.keys())])
            efh.flush()
            print("  EVAL step %d: succ %.3f -> %.3f (paired %+.3f) | "
                  "median steps %+.0f | median return delta %+.3f | "
                  "mean |a| %.3f of %.3f max"
                  % (step, agg["base_success"], agg["residual_success"],
                     agg["paired_success_delta"], agg["paired_steps_delta"],
                     agg["paired_return_delta"], agg["mean_a_norm"],
                     np.sqrt(5.0)))

        if step % int(tr["checkpoint_every"]) < n_envs:
            policy_io.save(os.path.join(outdir, "ckpt_%08d.pt" % step),
                           agent, cfg, config_sha, git_sha, step)

    ckpt = policy_io.save(os.path.join(outdir, "ckpt_final.pt"), agent, cfg,
                          config_sha, git_sha, step)
    ts, err = policy_io.export_torchscript(
        agent, os.path.join(outdir, "policy_final.ts"))
    print("checkpoint  %s" % ckpt)
    print("torchscript %s  (max |eager - traced| = %.3g)" % (ts, err))

    agg = evaluate(cfg, agent, eval_seeds, float(cfg["residual"]["alpha_deploy"]))
    print("FINAL paired evaluation over %d held-out seeds:" % len(eval_seeds))
    for k in sorted(agg.keys()):
        print("  %-24s %+.4f" % (k, agg[k]))

    fh.close()
    efh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
