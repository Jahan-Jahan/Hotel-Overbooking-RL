"""Deep Q-Network written from scratch in NumPy (no deep-learning framework).

The state is a 13-number vector and there are two actions, so a small MLP trains in minutes on a CPU.
Backpropagation is hand-written and checked against numerical gradients in tests/test_dqn.py.
Includes: ReLU MLP, Adam, Huber loss, experience replay, a target network and optional Double-DQN.
"""
from __future__ import annotations

import numpy as np

from overbooking.env import Raw
from overbooking.policies import Policy


class MLP:
    """Fully connected network: ReLU hidden layers, linear output."""

    def __init__(self, sizes: list[int], rng: np.random.Generator):
        self.W = [rng.normal(0, np.sqrt(2.0 / n_in), size=(n_in, n_out)) for n_in, n_out in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(n_out) for n_out in sizes[1:]]

    @property
    def params(self) -> list[np.ndarray]:
        return [p for pair in zip(self.W, self.b) for p in pair]

    def forward(self, x: np.ndarray, cache: list | None = None) -> np.ndarray:
        a = x
        last = len(self.W) - 1
        for layer, (W, b) in enumerate(zip(self.W, self.b)):
            if cache is not None:
                cache.append(a)
            z = a @ W + b
            a = z if layer == last else np.maximum(z, 0.0)
        return a

    def backward(self, cache: list, d_out: np.ndarray) -> list[np.ndarray]:
        """Gradients [dW0, db0, dW1, db1, ...] for dLoss/dOutput = d_out."""
        grads: list[np.ndarray] = []
        d = d_out
        for layer in range(len(self.W) - 1, -1, -1):
            a_in = cache[layer]
            grads = [a_in.T @ d, d.sum(axis=0)] + grads
            if layer > 0:
                d = (d @ self.W[layer].T) * (cache[layer] > 0)   # cache[layer] = ReLU output of layer-1
        return grads

    def copy_from(self, other: "MLP") -> None:
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            m_hat, v_hat = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def huber_grad(error: np.ndarray, delta: float = 1.0) -> np.ndarray:
    return np.clip(error, -delta, delta)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.capacity, self.size, self.pos = capacity, 0, 0

    def add(self, obs, action, reward, next_obs, done) -> None:
        i = self.pos
        self.obs[i], self.action[i], self.reward[i], self.next_obs[i], self.done[i] = obs, action, reward, next_obs, done
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch)
        return self.obs[idx], self.action[idx], self.reward[idx], self.next_obs[idx], self.done[idx]


class DQN:
    def __init__(self, obs_dim: int, n_actions: int = 2, hidden: tuple[int, ...] = (64, 64), lr: float = 1e-3,
                 gamma: float = 1.0, buffer_size: int = 200_000, batch_size: int = 128, double: bool = True,
                 grad_clip: float = 10.0, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        sizes = [obs_dim, *hidden, n_actions]
        self.online, self.target = MLP(sizes, self.rng), MLP(sizes, self.rng)
        self.target.copy_from(self.online)
        self.opt = Adam(self.online.params, lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim)
        self.gamma, self.batch_size, self.double, self.grad_clip, self.n_actions = gamma, batch_size, double, grad_clip, n_actions

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.online.forward(np.atleast_2d(obs))

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_values(obs)[0]))

    def update(self) -> float:
        s, a, r, s2, done = self.buffer.sample(self.batch_size, self.rng)
        q_next_target = self.target.forward(s2)
        if self.double:                                  # Double DQN: online net picks, target net evaluates
            best = np.argmax(self.online.forward(s2), axis=1)
            next_value = q_next_target[np.arange(len(a)), best]
        else:
            next_value = q_next_target.max(axis=1)
        target = r + self.gamma * (1.0 - done) * next_value

        cache: list = []
        q = self.online.forward(s, cache)
        rows = np.arange(len(a))
        error = q[rows, a] - target
        d_out = np.zeros_like(q)
        d_out[rows, a] = huber_grad(error) / len(a)
        grads = self.online.backward(cache, d_out)
        norm = float(np.sqrt(sum((g * g).sum() for g in grads)))
        if norm > self.grad_clip:
            grads = [g * (self.grad_clip / norm) for g in grads]
        self.opt.step(grads)
        return float(np.mean(np.minimum(np.abs(error), 1.0) ** 2))

    def sync_target(self) -> None:
        self.target.copy_from(self.online)

    # --------------------------------------------------------------- persistence
    def state(self) -> dict[str, np.ndarray]:
        out = {}
        for i, (W, b) in enumerate(zip(self.online.W, self.online.b)):
            out[f"W{i}"], out[f"b{i}"] = W.copy(), b.copy()
        return out

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        n = len(self.online.W)
        self.online.W = [np.array(state[f"W{i}"]) for i in range(n)]
        self.online.b = [np.array(state[f"b{i}"]) for i in range(n)]
        self.opt.params = self.online.params
        self.target.copy_from(self.online)


class DQNPolicy(Policy):
    """Greedy policy from a trained network."""

    def __init__(self, net_state: dict[str, np.ndarray], name: str = "DQN agent"):
        self.name = name
        n = len(net_state) // 2
        self.W = [np.array(net_state[f"W{i}"]) for i in range(n)]
        self.b = [np.array(net_state[f"b{i}"]) for i in range(n)]

    @classmethod
    def load(cls, path, name: str = "DQN agent") -> "DQNPolicy":
        with np.load(path) as data:
            return cls({k: data[k] for k in data.files}, name)

    def q(self, obs: np.ndarray) -> np.ndarray:
        a = np.asarray(obs, dtype=np.float64)
        for layer, (W, b) in enumerate(zip(self.W, self.b)):
            a = a @ W + b
            if layer < len(self.W) - 1:
                a = np.maximum(a, 0.0)
        return a

    def act(self, obs, raw: Raw) -> int:
        return int(np.argmax(self.q(obs)))
