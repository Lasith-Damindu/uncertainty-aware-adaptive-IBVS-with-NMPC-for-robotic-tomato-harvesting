"""Replay buffer. NumPy, preallocated, no torch and no growth.

Preallocated because the alternative -- a list of transitions -- reallocates
during the run and this workspace has filled its own disk once already
(78 G of a 234 G root fs, the development notes). A buffer whose memory footprint is
known at construction is one fewer thing that can end a 20-minute training
run at minute 19.

Sampling returns NumPy arrays. Converting to torch is the learner's job, so
that the buffer can be unit-tested and inspected without importing torch.
"""

import numpy as np


class ReplayBuffer(object):

    def __init__(self, capacity, obs_dim, act_dim, seed=0):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        # `done` here is the BOOTSTRAP mask, not "the episode ended".
        # A timeout is not a terminal state -- the value of the state the
        # agent was in when the clock ran out is not zero -- so the trainer
        # passes done=False on a timeout and done=True only on a genuine
        # terminal (converged, latched, FOV exit, HALT). Getting this wrong
        # teaches the critic that running out of time is as bad as losing
        # the fruit.
        self.done = np.zeros((self.capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.RandomState(seed)

    def add(self, obs, act, rew, next_obs, done):
        i = self.ptr
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i] = rew
        self.next_obs[i] = next_obs
        self.done[i] = 1.0 if done else 0.0
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(self, obs, act, rew, next_obs, done):
        for i in range(len(rew)):
            self.add(obs[i], act[i], rew[i], next_obs[i], done[i])

    def sample(self, batch_size):
        if self.size < batch_size:
            raise ValueError(
                "asked for a batch of %d from a buffer holding %d. The "
                "trainer must not start updating before start_steps."
                % (batch_size, self.size))
        idx = self.rng.randint(0, self.size, size=batch_size)
        return (self.obs[idx], self.act[idx], self.rew[idx],
                self.next_obs[idx], self.done[idx])

    def __len__(self):
        return self.size
