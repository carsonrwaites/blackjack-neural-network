from pathlib import Path

import pytest
import torch

import sweep
from model import QNetwork


def test_config_names():
    assert sweep.config_name((8,), 1.0, 0.05, None) == 'h8_g1_eps0.05_lrconst'
    assert sweep.config_name((16, 16, 8), 0.99, 0.01, 1e-4) == 'h16-16-8_g0.99_eps0.01_lr0.0001'


def test_build_runs_grid_and_script(tmp_path):
    runs = sweep.build_runs([8], [1, 2], [1.0], [0.05, 0.01], [None, 1e-4], 1000, tmp_path)
    assert len(runs) == 8
    assert len({o for o, _ in runs}) == 8
    assert all(c[2].endswith('train.py') and c[1] == '-u' for _, c in runs)
    with_decay = [c for _, c in runs if '--lr-end' in c]
    assert len(with_decay) == 4
    deep = sweep.build_runs([16, 8], [1], [1.0], [0.05], [None], 1000, tmp_path)
    assert deep[0][1][2].endswith('train_deep.py')
    assert deep[0][1][4:6] == ['16', '8']


def test_lr_arg():
    assert sweep._lr_arg('none') is None
    assert sweep._lr_arg('1e-4') == 1e-4


def _fake_ck(path, seed, final_ev, best_ev, eps_end=0.05):
    torch.save({'state_dict': QNetwork(4).state_dict(), 'hidden_size': 4, 'history': [],
                'seed': seed, 'gamma': 1.0, 'eps_end': eps_end, 'lr_end': None,
                'episodes': 1000, 'final_ev': final_ev, 'best_ev': best_ev,
                'best_episode': 500}, path)


def test_summarize_groups_by_config_and_skips_old(tmp_path):
    _fake_ck(tmp_path / 'a.pt', 1, -0.060, -0.055)
    _fake_ck(tmp_path / 'b.pt', 2, -0.062, -0.057)
    _fake_ck(tmp_path / 'c.pt', 1, -0.070, -0.065, eps_end=0.01)
    torch.save({'state_dict': QNetwork(4).state_dict(), 'hidden_size': 4, 'history': []},
               tmp_path / 'old.pt')
    opt, rows = sweep.summarize(sorted(tmp_path.glob('*.pt')))
    assert [r['seeds'] for r in rows] == [2, 1]           # sorted by best gap
    assert rows[0]['config'] == 'h4_g1_eps0.05_lrconst'
    assert rows[0]['best_gap'] == pytest.approx(opt + 0.056)
    assert rows[0]['final_gap'] == pytest.approx(opt + 0.061)


def test_blind_units_names_and_commands(tmp_path):
    assert sweep.config_name((4,), 1.0, 0.01, None, 0) == 'h4_g1_eps0.01_lrconst'
    assert sweep.config_name((4,), 1.0, 0.01, None, 2) == 'h4_b2_g1_eps0.01_lrconst'
    runs = sweep.build_runs([4], [1, 2], [1.0], [0.01], [None], 1000, tmp_path, [0, 1, 2])
    assert len(runs) == 6 and len({o for o, _ in runs}) == 6
    blind = {o.name: c[c.index('--blind-units') + 1] for o, c in runs if '--blind-units' in c}
    assert blind == {'h4_b1_g1_eps0.01_lrconst_s1.pt': '1', 'h4_b1_g1_eps0.01_lrconst_s2.pt': '1',
                     'h4_b2_g1_eps0.01_lrconst_s1.pt': '2', 'h4_b2_g1_eps0.01_lrconst_s2.pt': '2'}


def test_blind_units_rejected_for_deep_or_too_many(tmp_path):
    with pytest.raises(ValueError):
        sweep.build_runs([16, 8], [1], [1.0], [0.05], [None], 1000, tmp_path, [1])
    with pytest.raises(ValueError):
        sweep.build_runs([4], [1], [1.0], [0.05], [None], 1000, tmp_path, [5])


def test_summarize_separates_blind_configs(tmp_path):
    _fake_ck(tmp_path / 'a.pt', 1, -0.060, -0.055)
    ck = torch.load(tmp_path / 'a.pt', weights_only=True)
    torch.save({**ck, 'blind_units': 2}, tmp_path / 'b.pt')
    _, rows = sweep.summarize(sorted(tmp_path.glob('*.pt')))
    assert sorted(r['config'] for r in rows) == ['h4_b2_g1_eps0.05_lrconst', 'h4_g1_eps0.05_lrconst']
