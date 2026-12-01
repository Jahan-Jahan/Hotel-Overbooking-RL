import numpy as np

from overbooking.dqn import DQN, MLP, Adam, DQNPolicy, ReplayBuffer, huber_grad


def test_backprop_matches_numerical_gradients():
    """The hand-written backward pass must agree with finite differences on every parameter."""
    rng = np.random.default_rng(0)
    net = MLP([5, 7, 6, 2], rng)
    x, w_out = rng.normal(size=(4, 5)), rng.normal(size=(4, 2))

    def loss():
        return float((net.forward(x) * w_out).sum())          # dLoss/dOutput = w_out

    cache: list = []
    net.forward(x, cache)
    analytic = net.backward(cache, w_out)
    for param, grad in zip(net.params, analytic):
        numeric = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        for _ in it:
            idx, old = it.multi_index, param[it.multi_index]
            param[idx] = old + 1e-6; plus = loss()
            param[idx] = old - 1e-6; minus = loss()
            param[idx] = old
            numeric[idx] = (plus - minus) / 2e-6
        assert np.allclose(grad, numeric, atol=1e-5), "backprop disagrees with numerical gradient"


def test_adam_minimises_a_quadratic():
    p = [np.array([5.0, -3.0])]
    opt = Adam(p, lr=0.1)
    for _ in range(500):
        opt.step([2 * p[0]])                                    # gradient of sum(p^2)
    assert np.abs(p[0]).max() < 0.05


def test_huber_gradient_is_clipped():
    assert np.allclose(huber_grad(np.array([-3.0, 0.4, 2.0])), [-1.0, 0.4, 1.0])


def test_replay_buffer_overwrites_oldest():
    buf = ReplayBuffer(3, 2)
    for i in range(5):
        buf.add(np.full(2, i), i % 2, float(i), np.full(2, i + 1), float(i == 4))
    assert buf.size == 3 and sorted(buf.reward.tolist()) == [2.0, 3.0, 4.0]


def test_dqn_learns_a_toy_problem_and_policy_roundtrips(tmp_path):
    """Contextual bandit: reward 1 for action 1 when x>0, for action 0 otherwise (terminal steps)."""
    agent = DQN(obs_dim=2, hidden=(16,), lr=5e-3, batch_size=64, seed=1)
    rng = np.random.default_rng(1)
    for _ in range(2000):
        x = rng.normal(size=2).astype(np.float32)
        a = int(rng.integers(2))
        agent.buffer.add(x, a, float(a == (x[0] > 0)), x, 1.0)
    for _ in range(1500):
        agent.update()
    test_x = rng.normal(size=(200, 2)).astype(np.float32)
    chosen = np.argmax(agent.q_values(test_x), axis=1)
    assert (chosen == (test_x[:, 0] > 0)).mean() > 0.95

    np.savez(tmp_path / "net.npz", **agent.state())
    policy = DQNPolicy.load(tmp_path / "net.npz")
    assert all(policy.act(x, None) == c for x, c in zip(test_x, chosen))


def test_target_network_is_a_separate_copy():
    agent = DQN(obs_dim=3, hidden=(4,), seed=0)
    agent.online.W[0] += 1.0
    assert not np.allclose(agent.online.W[0], agent.target.W[0])
    agent.sync_target()
    assert np.allclose(agent.online.W[0], agent.target.W[0])
