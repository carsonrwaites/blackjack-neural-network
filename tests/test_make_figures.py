from pathlib import Path

import torch

from model import QNetwork
import make_figures as mf


def test_writes_every_figure(tmp_path):
    torch.manual_seed(0)
    paths = []
    for name, blind in [('qnet_h4', 0), ('qnet_h6_b2', 2)]:
        p = tmp_path / f'{name}.pt'
        torch.save({'state_dict': QNetwork(4 + blind, blind_units=blind).state_dict(),
                    'hidden_size': 4 + blind, 'blind_units': blind, 'history': []}, p)
        paths.append(str(p))
    out = tmp_path / 'figures'
    # Training curves need the simulated baselines, so they're skipped here.
    written = mf.make_figures(paths, out, curves=False)
    expected = {'strategy_heatmaps.png'} | {f'units_{n}_{s}.png' for n in ('qnet_h4', 'qnet_h6_b2')
                                            for s in mf.UNIT_FIGS}
    assert {p.name for p in written} == expected
    assert all((out / name).stat().st_size > 0 for name in expected)


def test_writes_readme_figures_when_asked(tmp_path):
    torch.manual_seed(0)
    p = tmp_path / 'qnet_h3.pt'
    torch.save({'state_dict': QNetwork(3).state_dict(), 'hidden_size': 3, 'history': []}, p)
    out = tmp_path / 'figures'
    written = mf.make_figures([str(p)], out, curves=False, readme_model=str(p))
    names = {q.name for q in written}
    readme = {'hero.png', 'explain_waterfall.png', 'explain_dealer_danger.png'}
    assert readme | {'strategy_heatmaps.png'} <= names
    assert all((out / n).stat().st_size > 0 for n in readme)


def test_featured_are_top_level_only(tmp_path):
    (tmp_path / 'sweep').mkdir()
    for p in ['a.pt', 'b.pt', 'sweep/c.pt', 'notes.txt']:
        (tmp_path / p).write_bytes(b'')
    assert [Path(p).name for p in mf.featured_checkpoints(tmp_path)] == ['a.pt', 'b.pt']
