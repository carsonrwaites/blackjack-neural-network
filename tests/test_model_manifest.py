import csv
import shutil

import torch

from model import QNetwork
import model_manifest as mm


def _save(path, init_seed, **extra):
    torch.manual_seed(init_seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': QNetwork(4).state_dict(), 'hidden_size': 4, 'history': [], **extra},
               path)


def _models(tmp_path):
    models = tmp_path / 'models'
    _save(models / 'sweep' / 'h4_s1.pt', 1, seed=1, gamma=1.0, eps_end=0.01, lr_end=None)
    _save(models / 'sweep' / 'h4_s2.pt', 2, seed=2, gamma=1.0, eps_end=0.01, lr_end=None)
    _save(models / 'legacy' / 'qnet_h8.pt', 3)
    shutil.copy(models / 'sweep' / 'h4_s2.pt', models / 'qnet_h4.pt')
    return models


def test_roles_order_and_copy_of(tmp_path):
    rows = mm.manifest_rows(_models(tmp_path))
    assert [(r['path'], r['role']) for r in rows] == [
        ('models/qnet_h4.pt', 'featured'),
        ('models/sweep/h4_s1.pt', 'sweep'),
        ('models/sweep/h4_s2.pt', 'sweep'),
        ('models/legacy/qnet_h8.pt', 'legacy')]
    assert rows[0]['copy_of'] == 'models/sweep/h4_s2.pt'
    assert all(r['copy_of'] == '' for r in rows[1:])


def test_settings_and_scores(tmp_path):
    rows = {r['path']: r for r in mm.manifest_rows(_models(tmp_path))}
    sweep, legacy = rows['models/sweep/h4_s1.pt'], rows['models/legacy/qnet_h8.pt']
    assert (sweep['seed'], sweep['gamma'], sweep['lr_end']) == (1, 1.0, '')
    assert legacy['seed'] == '' and legacy['scored_episode'] == 'final'
    # A featured copy scores the same as the run it copies.
    assert rows['models/qnet_h4.pt']['ev'] == rows['models/sweep/h4_s2.pt']['ev']
    assert all(r['gap'] >= 0 and r['ev'] < 0 for r in rows.values())


def test_main_writes_csv(tmp_path, capsys):
    models = _models(tmp_path)
    mm.main(['--models', str(models)])
    with open(models / 'manifest.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and list(rows[0]) == mm.FIELDS
    out = capsys.readouterr().out
    assert '1 featured, 2 sweep, 1 legacy' in out
    out.encode('ascii')                  # console may be cp1252; keep output ASCII
