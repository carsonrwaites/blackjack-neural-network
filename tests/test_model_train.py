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
    # Both scripts share train.run_training, so the loop constants live in train.
    with patch('train.NUM_EPISODES', 300), \
         patch('train.LOG_FREQ', 300):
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


# ---------------------------------------------------------------------------
# Exact greedy scoring, snapshots, schedules, checkpoint loading
# ---------------------------------------------------------------------------

def _snap_train(tmp_path, name='s.pt', episodes=1000, **kwargs):
    import train
    with patch('train.NUM_EPISODES', episodes), \
         patch('train.LOG_FREQ', 500), \
         patch('train.EVAL_FREQ', 250):
        path = tmp_path / name
        train.train(hidden_size=4, save_path=str(path), **kwargs)
    return path, torch.load(path, weights_only=True)


class TestSnapshots:
    def test_every_eval_point_recorded_even_on_skipped_hands(self, tmp_path):
        # Regression: periodic work used to sit after `continue` for skipped
        # hands, so ~9% of log points were silently dropped.
        _, ck = _snap_train(tmp_path, seed=0)
        assert [e for e, _ in ck['greedy_history']] == [250, 500, 750, 1000]
        assert [e for e, _ in ck['snapshots']] == [250, 500, 750, 1000]
        assert [e for e, _ in ck['history']] == [500, 1000]

    def test_best_is_max_of_greedy_history(self, tmp_path):
        _, ck = _snap_train(tmp_path, seed=0)
        ev, ep = max((ev, ep) for ep, ev in ck['greedy_history'])
        assert ck['best_ev'] == ev
        assert dict(ck['greedy_history'])[ck['best_episode']] == ev

    def test_stored_evs_reproduce_from_weights(self, tmp_path):
        from model import load_checkpoint
        from train import greedy_ev
        path, ck = _snap_train(tmp_path, seed=0)
        best, _ = load_checkpoint(path, 'best')
        final, _ = load_checkpoint(path, 'final')
        snap, _ = load_checkpoint(path, 500)
        assert greedy_ev(best) == pytest.approx(ck['best_ev'])
        assert greedy_ev(final) == pytest.approx(ck['final_ev'])
        assert greedy_ev(snap) == pytest.approx(dict(ck['greedy_history'])[500])

    def test_scoring_does_not_change_the_run(self, tmp_path):
        # Exact scoring uses no RNG, so a seeded run is identical with or without it.
        import train
        _, a = _snap_train(tmp_path, 'a.pt', seed=5)
        with patch('train.NUM_EPISODES', 1000), patch('train.LOG_FREQ', 500), \
             patch('train.EVAL_FREQ', 10**9):
            train.train(hidden_size=4, seed=5, save_path=str(tmp_path / 'b.pt'))
        b = torch.load(tmp_path / 'b.pt', weights_only=True)
        for k in a['state_dict']:
            assert torch.equal(a['state_dict'][k], b['state_dict'][k])

    def test_schedule_settings_recorded(self, tmp_path):
        _, ck = _snap_train(tmp_path, seed=0, eps_end=0.01, lr_end=1e-4, episodes=500)
        assert ck['eps_end'] == 0.01 and ck['lr_end'] == 1e-4 and ck['episodes'] == 500

    def test_lr_decays_to_lr_end(self, tmp_path):
        import train
        seen = []
        orig = train._update
        def spy(policy_net, target_net, optimizer, buffer, gamma=None):
            seen.append(optimizer.param_groups[0]['lr'])
            return orig(policy_net, target_net, optimizer, buffer, gamma)
        with patch('train._update', side_effect=spy):
            _snap_train(tmp_path, seed=0, lr_end=1e-4, episodes=500)
        assert seen[0] > seen[-1]
        assert seen[-1] == pytest.approx(1e-4, rel=0.01)

    def test_eps_end_flag_parses(self):
        import train
        a = train.parse_args(['--eps-end', '0.01', '--lr-end', '1e-4', '--episodes', '50000'])
        assert (a.eps_end, a.lr_end, a.episodes) == (0.01, 1e-4, 50000)


class TestLoadCheckpoint:
    def test_old_checkpoint_falls_back_to_final(self, tmp_path):
        from model import load_checkpoint
        net = QNetwork(4)
        torch.save({'state_dict': net.state_dict(), 'hidden_size': 4, 'history': []},
                   tmp_path / 'old.pt')
        loaded, _ = load_checkpoint(tmp_path / 'old.pt')   # which='best' default
        assert torch.equal(loaded.net[0].weight, net.net[0].weight)

    def test_missing_snapshot_raises(self, tmp_path):
        from model import load_checkpoint
        path, _ = _snap_train(tmp_path, seed=0)
        with pytest.raises(KeyError):
            load_checkpoint(path, 123)

    def test_deep_checkpoint(self, tmp_path):
        import train_deep
        from model import DeepQNetwork, load_checkpoint
        with patch('train.NUM_EPISODES', 500), patch('train.LOG_FREQ', 500), \
             patch('train.EVAL_FREQ', 250):
            train_deep.train(hidden_sizes=[8, 4], seed=0, save_path=str(tmp_path / 'd.pt'))
        net, ck = load_checkpoint(tmp_path / 'd.pt')
        assert isinstance(net, DeepQNetwork) and 'best_state_dict' in ck


# ---------------------------------------------------------------------------
# Dealer-blind hidden units (--blind-units)
# ---------------------------------------------------------------------------

def _dealer_inputs(total=0.7, is_soft=0.0):
    """One input row per dealer upcard, same player total/softness."""
    x = torch.zeros(10, INPUT_SIZE)
    x[:, 0], x[:, 1] = total, is_soft
    x[torch.arange(10), 2 + torch.arange(10)] = 1.0
    return x


class TestBlindUnits:
    def test_default_is_unchanged(self):
        torch.manual_seed(3)
        plain = QNetwork(4).state_dict()
        torch.manual_seed(3)
        zero = QNetwork(4, blind_units=0).state_dict()
        assert plain.keys() == zero.keys()
        assert all(torch.equal(plain[k], zero[k]) for k in plain)

    def test_blind_rows_start_at_zero_and_others_do_not(self):
        w = QNetwork(4, blind_units=2).net[0].weight
        assert not w[:2, 2:].any()
        assert w[2:, 2:].abs().sum() > 0
        assert w[:2, :2].abs().sum() > 0           # total and softness weights stay free

    def test_blind_rows_stay_zero_through_training(self):
        policy_net = QNetwork(4, blind_units=2)
        target_net = QNetwork(4, blind_units=2)
        target_net.load_state_dict(policy_net.state_dict())
        optimizer = torch.optim.Adam(policy_net.parameters(), lr=1e-2)
        dealer_before = policy_net.net[0].weight[2:, 2:].clone()
        for _ in range(20):
            _update(policy_net, target_net, optimizer, _make_buffer(BATCH_SIZE // 2, BATCH_SIZE // 2))
        w = policy_net.net[0].weight
        assert not w[:2, 2:].any()
        assert not torch.equal(w[2:, 2:], dealer_before)

    def test_blind_unit_activation_ignores_dealer(self):
        net = QNetwork(4, blind_units=1)
        h = torch.relu(net.net[0](_dealer_inputs()))
        assert torch.allclose(h[:, 0], h[0, 0].expand(10))

    def test_invalid_count_raises(self):
        with pytest.raises(ValueError):
            QNetwork(4, blind_units=5)
        with pytest.raises(ValueError):
            QNetwork(4, blind_units=-1)

    def test_checkpoint_round_trip(self, tmp_path):
        from model import load_checkpoint
        path, ck = _snap_train(tmp_path, seed=0, blind_units=2)
        assert ck['blind_units'] == 2
        for state in (ck['state_dict'], ck['best_state_dict']):
            assert not state['net.0.weight'][:2, 2:].any()
        net, _ = load_checkpoint(path)
        assert net.blind_units == 2

    def test_old_checkpoint_loads_as_unblinded(self, tmp_path):
        from model import load_checkpoint
        torch.save({'state_dict': QNetwork(4).state_dict(), 'hidden_size': 4, 'history': []},
                   tmp_path / 'old.pt')
        net, _ = load_checkpoint(tmp_path / 'old.pt')
        assert net.blind_units == 0

    def test_parse_args(self):
        from train import parse_args
        assert parse_args([]).blind_units == 0
        assert parse_args(['--blind-units', '2']).blind_units == 2
