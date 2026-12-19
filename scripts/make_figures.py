"""Regenerate the write-up figures in figures/ from the featured checkpoints.

The featured checkpoints are the ones directly in models/ (see
models/manifest.csv). Writes:
  hero.png                         README header: qnet_h3's strategy and unit thresholds
  explain_waterfall.png            README body: per-unit pushes for hard 14 vs 6 and vs T
  explain_dealer_danger.png        README body: dealer-danger unit's weights vs. bust rate
  training_curves.png              exact greedy EV during training, vs. baselines
  strategy_heatmaps.png            each model's hit advantage vs. basic strategy
  units_<model>_1_activations.png  unit_analysis.py's three figures, per model
  units_<model>_2_thresholds.png
  units_<model>_3_reconstruction.png

Usage:
    python scripts/make_figures.py                          # featured models -> figures/
    python scripts/make_figures.py models/qnet_h4.pt --out somewhere/
    python scripts/make_figures.py --readme-model models/qnet_h4.pt  # README figures from another model

The three README figures (hero, explain_*) are drawn only in the default
(featured) mode or when --readme-model is given.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse

import matplotlib
matplotlib.use('Agg')                    # files only; never open windows
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
README_MODEL = ROOT / 'models' / 'qnet_h3.pt'
UNIT_FIGS = ['1_activations', '2_thresholds', '3_reconstruction']


def featured_checkpoints(models_dir=ROOT / 'models'):
    return sorted(str(p) for p in Path(models_dir).glob('*.pt'))


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  {path}")


def make_figures(checkpoints, out_dir, curves=True, readme_model=None):
    """Write the figures for `checkpoints`, plus the README figures from `readme_model` if given."""
    from explain_figures import FIGURES as EXPLAIN_FIGURES
    from make_hero import make_hero
    from plot import plot_runs
    from strategy_heatmap import plot_heatmaps
    from unit_analysis import make_figures as unit_figures

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Writing figures for {len(checkpoints)} checkpoints to {out}:")
    written = []
    if readme_model:
        written.append(out / 'hero.png')
        _save(make_hero(readme_model), written[-1])
        for name, fn in EXPLAIN_FIGURES.items():
            written.append(out / name)
            _save(fn(readme_model), written[-1])
    if curves:                           # needs the simulated baselines (cached after the first run)
        written.append(out / 'training_curves.png')
        _save(plot_runs(checkpoints), written[-1])
    written.append(out / 'strategy_heatmaps.png')
    _save(plot_heatmaps(checkpoints), written[-1])
    for path in checkpoints:
        for fig, suffix in zip(unit_figures(path), UNIT_FIGS):
            written.append(out / f'units_{Path(path).stem}_{suffix}.png')
            _save(fig, written[-1])
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description='Regenerate the write-up figures.')
    ap.add_argument('checkpoints', nargs='*', help='checkpoints (default: models/*.pt, the featured ones)')
    ap.add_argument('--out', default=str(ROOT / 'figures'), help='output directory (default: figures/)')
    ap.add_argument('--readme-model', help='checkpoint for the README figures (default: '
                                           'models/qnet_h3.pt, only when no checkpoints are given)')
    a = ap.parse_args(argv)
    readme = a.readme_model or (None if a.checkpoints else str(README_MODEL))
    make_figures(a.checkpoints or featured_checkpoints(), a.out, readme_model=readme)


if __name__ == '__main__':
    main()
