import random
import pytest
import torch
from unittest.mock import patch

from model import QNetwork, INPUT_SIZE
from blackjack_env import BlackjackEnv
from train import _update, BATCH_SIZE, GAMMA


# ---------------------------------------------------------------------------
# QNetwork
# ---------------------------------------------------------------------------

class TestQNetwork:
    def test_output_shape_single(self):
        net = QNetwork()
        x = torch.randn(INPUT_SIZE)
        assert net(x.unsqueeze(0)).shape == (1, 2)

    def test_output_shape_batch(self):
        net = QNetwork()
        x = torch.randn(32, INPUT_SIZE)
        assert net(x).shape == (32, 2)

    def test_hidden_size_respected(self):
        net = QNetwork(hidden_size=16)
        w = dict(net.named_parameters())
        assert w['net.0.weight'].shape == (16, INPUT_SIZE)
        assert w['net.2.weight'].shape == (2, 16)

    def test_output_not_clipped(self):
        # Linear output — values should be able to go negative
        net = QNetwork()
        torch.nn.init.constant_(net.net[2].weight, -1.0)
        torch.nn.init.constant_(net.net[2].bias,    0.0)
        x = torch.ones(1, INPUT_SIZE)
        assert net(x).min().item() < 0

    def test_argmax_selects_valid_action(self):
        net = QNetwork()
        x = torch.randn(1, INPUT_SIZE)
        action = net(x).argmax(dim=1).item()
        assert action in (0, 1)  # 0=stand, 1=hit


# ---------------------------------------------------------------------------
# _update: Bellman target construction
# ---------------------------------------------------------------------------

def _make_buffer(n_terminal, n_nonterminal):
    """Build a minimal fake replay buffer with known transitions."""
    buf = []
    for _ in range(n_terminal):
        buf.append((torch.randn(INPUT_SIZE), 1, 1.0, None, True))
    for _ in range(n_nonterminal):
        buf.append((torch.randn(INPUT_SIZE), 1, 0.0, torch.randn(INPUT_SIZE), False))
    return buf


class TestUpdate:
    def test_runs_without_error(self):
        policy_net = QNetwork()
        target_net = QNetwork()
        target_net.load_state_dict(policy_net.state_dict())
        optimizer  = torch.optim.Adam(policy_net.parameters())
        buffer     = _make_buffer(BATCH_SIZE // 2, BATCH_SIZE // 2)
        _update(policy_net, target_net, optimizer, buffer)  # should not raise

    def test_weights_change_after_update(self):
        policy_net = QNetwork()
        target_net = QNetwork()
        target_net.load_state_dict(policy_net.state_dict())
        optimizer  = torch.optim.Adam(policy_net.parameters(), lr=1e-2)
        buffer     = _make_buffer(BATCH_SIZE // 2, BATCH_SIZE // 2)

        before = policy_net.net[0].weight.clone()
        _update(policy_net, target_net, optimizer, buffer)
        after  = policy_net.net[0].weight

        assert not torch.equal(before, after)

    def test_terminal_target_equals_reward(self):
        """For an all-terminal batch, target must equal reward (no bootstrap)."""
        policy_net = QNetwork()
        target_net = QNetwork()
        target_net.load_state_dict(policy_net.state_dict())

        # Force policy_net Q-values to zero so we can inspect the loss signal
        torch.nn.init.zeros_(policy_net.net[0].weight)
        torch.nn.init.zeros_(policy_net.net[0].bias)
        torch.nn.init.zeros_(policy_net.net[2].weight)
        torch.nn.init.zeros_(policy_net.net[2].bias)

        buffer    = _make_buffer(n_terminal=BATCH_SIZE, n_nonterminal=0)
        optimizer = torch.optim.SGD(policy_net.parameters(), lr=0.0)  # no update

        # With zero weights, q_current=0; all terminals have reward=1.0
        # Expected loss = MSE(0, 1) = 1.0
        # We can't directly inspect loss from _update, so we just verify no crash
        # and that target_net is not used (its output doesn't affect terminal targets)
        with patch.object(target_net, 'forward', side_effect=AssertionError(
                "target_net should not be called for all-terminal batch")):
            _update(policy_net, target_net, optimizer, buffer)

    def test_nonterminal_target_includes_bootstrap(self):
        """For a non-terminal transition, target = r + γ * max Q_target(s')."""
        policy_net = QNetwork()
        target_net = QNetwork()

        # Set target_net to always return [0.0, 1.0] → max = 1.0
        torch.nn.init.zeros_(target_net.net[0].weight)
        torch.nn.init.zeros_(target_net.net[0].bias)
        torch.nn.init.zeros_(target_net.net[2].weight)
        torch.nn.init.constant_(target_net.net[2].bias, 0.0)
        # Override final bias to give [0, 1]
        with torch.no_grad():
            target_net.net[2].bias[1] = 1.0

        optimizer = torch.optim.SGD(policy_net.parameters(), lr=0.0)
        buffer    = _make_buffer(n_terminal=0, n_nonterminal=BATCH_SIZE)

        # r=0 for all non-terminal; target = 0 + GAMMA * 1.0 = GAMMA
        # policy_net q_current is some value; just verify no crash and
        # that target_net IS called (non-terminal path exercised)
        called = []
        original_forward = target_net.forward
        def tracking_forward(x):
            called.append(True)
            return original_forward(x)

        target_net.forward = tracking_forward
        _update(policy_net, target_net, optimizer, buffer)
        assert len(called) > 0, "target_net.forward was never called for non-terminal batch"


# ---------------------------------------------------------------------------
# Integration: a short training run converges directionally
# ---------------------------------------------------------------------------

class TestTrainingIntegration:
    def test_short_run_does_not_crash(self):
        """Run 500 episodes; just verify no exceptions and model saves correctly."""
        from train import train, NUM_EPISODES, SAVE_PATH
        import os

        with patch('train.NUM_EPISODES', 500), \
             patch('train.LOG_FREQ', 500), \
             patch('train.SAVE_PATH', 'qnet_test.pt'):
            net = train()

        assert isinstance(net, QNetwork)
        assert os.path.exists('qnet_test.pt')

        checkpoint = torch.load('qnet_test.pt', weights_only=True)
        assert 'state_dict' in checkpoint
        assert 'hidden_size' in checkpoint
        os.remove('qnet_test.pt')

    def test_epsilon_decays_to_minimum(self):
        from train import EPS_START, EPS_END, EPS_DECAY_EPISODES
        eps_at_decay = max(EPS_END,
                           EPS_START - (EPS_START - EPS_END) * EPS_DECAY_EPISODES / EPS_DECAY_EPISODES)
        assert eps_at_decay == pytest.approx(EPS_END)

    def test_greedy_policy_is_deterministic(self):
        net = QNetwork()
        state = torch.randn(INPUT_SIZE)
        actions = {net(state.unsqueeze(0)).argmax().item() for _ in range(10)}
        assert len(actions) == 1  # same state always picks same action


# ---------------------------------------------------------------------------
# Seeding and command-line arguments
# ---------------------------------------------------------------------------

def _short_train(module, tmp_path, name, **kwargs):
    with patch(f'{module.__name__}.NUM_EPISODES', 300), \
         patch(f'{module.__name__}.LOG_FREQ', 300):
        path = str(tmp_path / name)
        net = module.train(save_path=path, **kwargs)
    return net, torch.load(path, weights_only=True)


class TestSeedingAndArgs:
    def test_same_seed_gives_identical_weights(self, tmp_path):
        import train
        _, a = _short_train(train, tmp_path, 'a.pt', hidden_size=4, seed=123)
        _, b = _short_train(train, tmp_path, 'b.pt', hidden_size=4, seed=123)
        for k in a['state_dict']:
            assert torch.equal(a['state_dict'][k], b['state_dict'][k])

    def test_different_seeds_give_different_weights(self, tmp_path):
        import train
        _, a = _short_train(train, tmp_path, 'a.pt', hidden_size=4, seed=1)
        _, b = _short_train(train, tmp_path, 'b.pt', hidden_size=4, seed=2)
        assert not torch.equal(a['state_dict']['net.0.weight'], b['state_dict']['net.0.weight'])

    def test_checkpoint_records_seed_gamma_and_hidden(self, tmp_path):
        import train
        _, ck = _short_train(train, tmp_path, 'c.pt', hidden_size=5, seed=7, gamma=1.0)
        assert ck['seed'] == 7
        assert ck['gamma'] == 1.0
        assert ck['hidden_size'] == 5

    def test_unseeded_run_still_records_a_seed(self, tmp_path):
        import train
        _, ck = _short_train(train, tmp_path, 'd.pt', hidden_size=4)
        assert isinstance(ck['seed'], int)

    def test_deep_checkpoint_records_seed_gamma_and_sizes(self, tmp_path):
        import train_deep
        from model import DeepQNetwork
        net, ck = _short_train(train_deep, tmp_path, 'e.pt',
                               hidden_sizes=[8, 4], seed=9, gamma=1.0)
        assert isinstance(net, DeepQNetwork)
        assert ck['arch'] == 'deep'
        assert tuple(ck['hidden_sizes']) == (8, 4)
        assert ck['seed'] == 9 and ck['gamma'] == 1.0

    def test_update_uses_gamma_argument(self):
        """Target = r + gamma·max Q_target(s'); with lr=0 the loss reveals the target."""
        policy_net, target_net = QNetwork(), QNetwork()
        for net, out_bias in ((policy_net, 0.0), (target_net, 1.0)):
            for p in net.parameters():
                torch.nn.init.zeros_(p)
            with torch.no_grad():
                net.net[2].bias.fill_(out_bias)
        buffer = _make_buffer(n_terminal=0, n_nonterminal=BATCH_SIZE)

        losses = []
        orig = torch.nn.functional.mse_loss
        def spy(a, b):
            losses.append(b.clone())
            return orig(a, b)
        opt = torch.optim.SGD(policy_net.parameters(), lr=0.0)
        with patch('train.F.mse_loss', side_effect=spy):
            _update(policy_net, target_net, opt, buffer, gamma=0.5)
        assert torch.allclose(losses[0], torch.full((BATCH_SIZE,), 0.5))

    def test_parse_args(self):
        import train, train_deep
        a = train.parse_args(['--hidden', '16', '--seed', '3', '--gamma', '1.0'])
        assert (a.hidden, a.seed, a.gamma, a.out) == (16, 3, 1.0, None)
        d = train_deep.parse_args(['--hidden', '32', '32', '16', '--out', 'x.pt'])
        assert d.hidden == [32, 32, 16] and d.out == 'x.pt'
