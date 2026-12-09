"""Soft Actor-Critic, self-contained.

WHY NOT STABLE-BASELINES3. This host runs `torch 2.0.0+nv23.05`, the NVIDIA
wheel with CUDA 11.4 for aarch64. the development notes' first hard rule is that nothing
may be installed that resolves torch, because pip will happily "satisfy" it
with a CPU build and the failure is silent -- everything imports, everything
runs, and `torch.cuda.is_available()` quietly becomes False. SB3 declares
torch, gymnasium, pandas and matplotlib; installing it `--no-deps` and then
hand-patching until it imports is a larger, less reviewable change than the
400 lines below.

WHY SAC AND NOT PPO. Rollouts are the scarce resource. The analytic
environment is fast but the Gazebo fine-tune runs at the measured 6.07 Hz, so
the fine-tune phase has a sample budget in the tens of thousands, not the
millions. Off-policy learning reuses every transition many times; on-policy
learning throws each one away after one gradient step.

WHY SAC AND NOT TD3. The residual has to explore a 5-dimensional continuous
correction around a controller that is already nearly right, which is a
regime where exploration noise has to be small and state-dependent. SAC tunes
that itself through the entropy temperature; TD3 needs it hand-set, and a
hand-set exploration scale on top of a base controller whose own gain is
already scheduled is one interacting knob too many.

The implementation is the standard one (Haarnoja et al. 2018, with the
automatic entropy adjustment of the second paper): twin critics with a
clipped-minimum target, a tanh-squashed Gaussian actor with the change-of-
variables correction in the log-probability, Polyak-averaged targets, and a
learned temperature against a fixed target entropy. Nothing here is novel and
nothing here is meant to be -- the contribution is the residual formulation
and the safety projection, not the optimiser.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0
EPS = 1.0e-6


def mlp(sizes, activation=nn.ReLU, output_activation=None):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
        elif output_activation is not None:
            layers.append(output_activation())
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    """pi(a|o) = tanh(N(mu(o), sigma(o))), so a is in (-1, 1)^5 by construction.

    The tanh is not a safety mechanism -- `safety.project` is -- but it does
    mean the actor cannot even represent an action outside the box, so the
    box constraint costs the optimiser nothing and there is no boundary the
    gradient has to be clipped at.
    """

    def __init__(self, obs_dim, act_dim, hidden):
        super(SquashedGaussianActor, self).__init__()
        self.net = mlp([obs_dim] + list(hidden), nn.ReLU, nn.ReLU)
        self.mu = nn.Linear(hidden[-1], act_dim)
        self.log_std = nn.Linear(hidden[-1], act_dim)

    def forward(self, obs, deterministic=False, with_logprob=True):
        h = self.net(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)

        if deterministic:
            # The mode of the squashed distribution, used at evaluation and
            # at deployment. A stochastic policy on the arm would make two
            # identical frames produce two different commands, which is not
            # something a reviewer -- or an operator -- should have to accept.
            pre = mu
        else:
            pre = mu + std * torch.randn_like(mu)

        a = torch.tanh(pre)

        if not with_logprob:
            return a, None

        # log pi(a) = log N(pre) - sum log(1 - tanh(pre)^2)
        # written in the numerically stable form of the SAC reference
        # implementation; the naive log(1 - a^2) loses all precision as
        # |a| -> 1, which is exactly where a saturating residual lives.
        logp = (-0.5 * (((pre - mu) / (std + EPS)) ** 2)
                - log_std - 0.5 * np.log(2.0 * np.pi)).sum(dim=-1)
        logp = logp - (2.0 * (np.log(2.0) - pre - F.softplus(-2.0 * pre))
                       ).sum(dim=-1)
        return a, logp


class TwinCritic(nn.Module):
    """Two independent Q networks; the target uses their minimum.

    The minimum is the standard fix for the overestimation bias of a single
    bootstrapped critic. It matters more than usual here: an overestimating
    critic on a residual task pushes the policy AWAY from the base controller
    (there is always an imagined better correction), and the whole premise is
    that the base controller is nearly right.
    """

    def __init__(self, obs_dim, act_dim, hidden):
        super(TwinCritic, self).__init__()
        self.q1 = mlp([obs_dim + act_dim] + list(hidden) + [1])
        self.q2 = mlp([obs_dim + act_dim] + list(hidden) + [1])

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class SAC(object):

    def __init__(self, obs_dim, act_dim, cfg, seed=0, device=None):
        s = cfg["sac"]
        torch.manual_seed(seed)
        self.device = torch.device(device or s["device"])
        hidden = [int(h) for h in s["hidden"]]

        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gamma = float(s["gamma"])
        self.tau = float(s["tau"])
        self.batch_size = int(s["batch_size"])
        self.grad_clip = float(s["grad_clip_norm"])
        self.target_entropy = -float(s["target_entropy_scale"]) * act_dim

        self.actor = SquashedGaussianActor(obs_dim, act_dim, hidden).to(self.device)
        self.critic = TwinCritic(obs_dim, act_dim, hidden).to(self.device)
        self.critic_target = TwinCritic(obs_dim, act_dim, hidden).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.log_alpha = torch.tensor(float(s["init_log_alpha"]),
                                      requires_grad=True, device=self.device)

        self.opt_actor = torch.optim.Adam(self.actor.parameters(),
                                          lr=float(s["lr_actor"]))
        self.opt_critic = torch.optim.Adam(self.critic.parameters(),
                                           lr=float(s["lr_critic"]))
        self.opt_alpha = torch.optim.Adam([self.log_alpha],
                                          lr=float(s["lr_alpha"]))
        self.updates = 0

    # ------------------------------------------------------------------ act
    @property
    def alpha(self):
        return self.log_alpha.exp().detach()

    def act(self, obs, deterministic=False):
        """obs: (obs_dim,) or (N, obs_dim). Returns the same leading shape."""
        single = (np.asarray(obs).ndim == 1)
        x = torch.as_tensor(np.atleast_2d(np.asarray(obs, dtype=np.float32)),
                            device=self.device)
        with torch.no_grad():
            a, _ = self.actor(x, deterministic=deterministic, with_logprob=False)
        a = a.cpu().numpy()
        return a[0] if single else a

    # --------------------------------------------------------------- update
    def update(self, buffer):
        obs, act, rew, next_obs, done = buffer.sample(self.batch_size)
        t = lambda x: torch.as_tensor(x, device=self.device)          # noqa: E731
        obs, act = t(obs), t(act)
        rew = t(rew).squeeze(-1)
        next_obs = t(next_obs)
        done = t(done).squeeze(-1)

        # ---- critics
        with torch.no_grad():
            a2, logp2 = self.actor(next_obs)
            q1_t, q2_t = self.critic_target(next_obs, a2)
            q_t = torch.min(q1_t, q2_t) - self.alpha * logp2
            backup = rew + self.gamma * (1.0 - done) * q_t

        q1, q2 = self.critic(obs, act)
        loss_q = F.mse_loss(q1, backup) + F.mse_loss(q2, backup)

        self.opt_critic.zero_grad(set_to_none=True)
        loss_q.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.opt_critic.step()

        # ---- actor. Critic params are frozen for this step rather than
        # relying on the optimiser not to touch them: a stray gradient into
        # the critic from the actor loss is a silent, slow divergence.
        for p in self.critic.parameters():
            p.requires_grad_(False)
        a_pi, logp_pi = self.actor(obs)
        q1_pi, q2_pi = self.critic(obs, a_pi)
        loss_pi = (self.alpha * logp_pi - torch.min(q1_pi, q2_pi)).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss_pi.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.opt_actor.step()
        for p in self.critic.parameters():
            p.requires_grad_(True)

        # ---- temperature
        loss_alpha = -(self.log_alpha
                       * (logp_pi.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        loss_alpha.backward()
        self.opt_alpha.step()

        # ---- Polyak
        with torch.no_grad():
            for p, p_t in zip(self.critic.parameters(),
                              self.critic_target.parameters()):
                p_t.mul_(1.0 - self.tau).add_(self.tau * p)

        self.updates += 1
        return dict(loss_q=float(loss_q.item()),
                    loss_pi=float(loss_pi.item()),
                    alpha=float(self.alpha.item()),
                    logp=float(logp_pi.mean().item()),
                    q_mean=float(q1.mean().item()))

    # ----------------------------------------------------------- state dict
    def state_dict(self):
        return dict(actor=self.actor.state_dict(),
                    critic=self.critic.state_dict(),
                    critic_target=self.critic_target.state_dict(),
                    log_alpha=self.log_alpha.detach().cpu(),
                    updates=self.updates)

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.critic_target.load_state_dict(sd["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(sd["log_alpha"].to(self.device))
        self.updates = int(sd.get("updates", 0))
