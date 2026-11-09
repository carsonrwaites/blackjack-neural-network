"""Dead-unit revival (--revive) and constant bias init (--bias-init)."""
from unittest.mock import patch

import pytest
import torch

import sweep
from model import QNetwork
from train import dead_units, revive_dead_units, _update, BATCH_SIZE
from scripts.exact_eval import state_tensors
from test_model_train import _make_buffer, _snap_train


def _kill(net, unit):
    with torch.no_grad():
        net.net[0].bias[unit] = -100.0


def _trained_optimizer(net):
    """An Adam optimizer with populated moment estimates for `net`."""
    target = QNetwork(net.net[0].out_features)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    _update(net, target, opt, _make_buffer(BATCH_SIZE // 2, BATCH_SIZE // 2))
    return opt


def test_dead_units_finds_only_dead_ones():
    net = QNetwork(4)
    _kill(net, 2)
    assert 2 in dead_units(net)
    with torch.no_grad():
        net.net[0].bias.fill_(100.0)
    assert dead_units(net) == []


def test_revival_brings_unit_back_without_changing_q():
    torch.manual_seed(0)
    net = QNetwork(4)
    _kill(net, 1)
    opt = _trained_optimizer(net)
    _kill(net, 1)                                  # the update may have nudged it
    before = net(state_tensors()).detach().clone()
    others = net.net[0].weight[[0, 2, 3]].detach().clone()

    assert revive_dead_units(net, opt, bias_init=0.1) == [1]
    assert dead_units(net) == []
    assert net.net[0].bias[1].item() == pytest.approx(0.1)
    assert not net.net[2].weight[:, 1].any()       # outgoing weights zeroed ...
    assert torch.allclose(net(state_tensors()), before)   # ... so Q is unchanged
    assert torch.equal(net.net[0].weight[[0, 2, 3]], others)
    for p in (net.net[0].weight, net.net[0].bias):
        assert not opt.state[p]['exp_avg'][1].any()
        assert not opt.state[p]['exp_avg_sq'][1].any()
    assert not opt.state[net.net[2].weight]['exp_avg'][:, 1].any()


def test_revived_blind_unit_stays_dealer_blind():
    torch.manual_seed(0)
    net = QNetwork(4, blind_units=2)
    _kill(net, 0)
    revive_dead_units(net, torch.optim.Adam(net.parameters()))
    assert dead_units(net) == []
    assert not net.net[0].weight[0, 2:].any()


def test_bias_init_sets_constant_bias():
    import train
    captured = {}
    with patch('train.run_training', side_effect=lambda make_net, *a, **k: captured.update(k, make_net=make_net)):
        train.train(hidden_size=4, blind_units=1, bias_init=0.25, save_path='unused.pt')
    net = captured['make_net']()
    assert torch.equal(net.net[0].bias, torch.full((4,), 0.25))
    assert not net.net[0].weight[0, 2:].any()      # blinding still applied
    assert captured['bias_init'] == 0.25


def test_checkpoint_records_revivals(tmp_path):
    def kill_everything(net, optimizer, bias_init=None):
        _kill(net, 3)
        return real(net, optimizer, bias_init)

    import train
    real = train.revive_dead_units
    with patch('train.revive_dead_units', side_effect=kill_everything):
        _, ck = _snap_train(tmp_path, seed=0, revive=True, episodes=500)
    assert ck['revive'] is True
    assert [u for _, u in ck['revivals']] == [[3], [3]]
    assert not ck['state_dict']['net.2.weight'][:, 3].any()


def test_defaults_are_off(tmp_path):
    _, ck = _snap_train(tmp_path, seed=0, episodes=250)
    assert ck['revive'] is False and ck['bias_init'] is None and ck['revivals'] == []


def test_parse_args():
    from train import parse_args
    a = parse_args([])
    assert a.revive is False and a.bias_init is None
    a = parse_args(['--revive', '--bias-init', '0.1'])
    assert a.revive is True and a.bias_init == 0.1


def test_sweep_names_and_commands(tmp_path):
    assert sweep.config_name((6,), 1.0, 0.01, None, 2, True, 0.1) == 'h6_b2_g1_eps0.01_lrconst_rv_bi0.1'
    assert sweep.config_name((6,), 1.0, 0.01, None, 2) == 'h6_b2_g1_eps0.01_lrconst'
    (out, cmd), = sweep.build_runs([6], [1], [1.0], [0.01], [None], 1000, tmp_path, [2], True, 0.1)
    assert out.name == 'h6_b2_g1_eps0.01_lrconst_rv_bi0.1_s1.pt'
    assert '--revive' in cmd and cmd[cmd.index('--bias-init') + 1] == '0.1'
    with pytest.raises(ValueError):
        sweep.build_runs([8, 4], [1], [1.0], [0.01], [None], 1000, tmp_path, [0], True)


def test_revive_freq_sets_check_cadence(tmp_path):
    import train
    calls = []
    real = train.revive_dead_units

    def spy(net, optimizer, bias_init=None):
        calls.append(1)
        return real(net, optimizer, bias_init)

    with patch('train.revive_dead_units', side_effect=spy):
        _, ck = _snap_train(tmp_path, seed=0, revive=True, revive_freq=100, episodes=500)
    assert len(calls) == 5                       # every 100 episodes, not every EVAL_FREQ (250)
    assert ck['revive_freq'] == 100
    assert len(ck['snapshots']) == 2             # scoring cadence unchanged


def test_revive_freq_defaults_to_eval_freq(tmp_path):
    _, ck = _snap_train(tmp_path, seed=0, revive=True, episodes=250)
    assert ck['revive_freq'] == 250              # _snap_train patches EVAL_FREQ to 250


def test_sweep_revive_freq_naming(tmp_path):
    assert sweep.config_name((6,), 1.0, 0.01, None, 1, True, None, 1000) == 'h6_b1_g1_eps0.01_lrconst_rv1000'
    assert sweep.config_name((6,), 1.0, 0.01, None, 1, True, None, 5000) == 'h6_b1_g1_eps0.01_lrconst_rv'
    (_, cmd), = sweep.build_runs([6], [1], [1.0], [0.01], [None], 1000, tmp_path, [1], True, None, 1000)
    assert cmd[cmd.index('--revive-freq') + 1] == '1000'
