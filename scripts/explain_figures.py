"""Two README body figures that explain how qnet_h3 decides:

  explain_waterfall.png      one hand (hard 14) against dealer 6 and T, as a
                             waterfall of each hidden unit's push on Q(hit) - Q(stand)
  explain_dealer_danger.png  the dealer-danger unit's weight for each upcard vs.
                             the exact dealer bust rate for that upcard

The numbers and unit labels are computed from the checkpoint, but the subtitle
and annotation sentences describe qnet_h3. Read them before using another model.

Usage:
    python scripts/explain_figures.py                     # models/qnet_h3.pt -> figures/
    python scripts/explain_figures.py models/qnet_h4.pt --out somewhere/
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from strategy_heatmap import load_checkpoint, DEALER_RANKS
from unit_analysis import get_weights, unit_preactivation, unit_threshold
from dealer_outcomes import outcome_table

ROOT = Path(__file__).resolve().parent.parent

INK, INK2, GRID = '#191919', '#666666', '#d9d9d9'
HIT, STAND, BIAS = '#e07b5f', '#5b93cc', '#b3b3b3'   # stronger tints of the hero's red/blue
STIFF = range(12, 17)                                  # hard totals where hit vs stand is a real choice


def _minus(s):
    return s.replace('-', '\u2212')


def _style(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)


def danger_unit(W1):
    """The hidden unit whose dealer weights vary the most across upcards."""
    return int(np.argmax(np.ptp(W1[:, 2:12], axis=1)))


def active_ranks(W1, b1, unit):
    """Bool per dealer rank: is `unit` on for some stiff hard total (12-16)?"""
    return np.array([any(unit_preactivation(W1, b1, unit, t, False, r) > 0 for t in STIFF)
                     for r in DEALER_RANKS])


def unit_contributions(W1, b1, W2, total, rank, is_soft=False):
    """Each hidden unit's push on Q(hit) - Q(stand) for one state."""
    pol = W2[1] - W2[0]
    return [pol[u] * max(unit_preactivation(W1, b1, u, total, is_soft, rank), 0.0)
            for u in range(W1.shape[0])]


def _unit_label(W1, b1, W2, u, danger):
    if u == danger:
        return f'Unit {u}\ndealer danger'
    ts = [unit_threshold(W1, b1, u, False, r) for r in DEALER_RANKS]
    if any(t is None for t in ts):
        return f'Unit {u}'
    pushes_stand = (W2[1, u] - W2[0, u]) * np.sign(W1[u, 0]) < 0
    side = '>' if W1[u, 0] > 0 else '<'
    return f'Unit {u}\n{"stand" if pushes_stand else "hit"} {side} ~{np.mean(ts):.1f}'


def plot_waterfall(path, total=14, ranks=('6', 'T')):
    net, _ = load_checkpoint(path)
    W1, b1, W2, b2 = get_weights(net)
    hidden = W1.shape[0]
    base = b2[1] - b2[0]
    danger = danger_unit(W1)
    labels = (['Output\nbias'] + [_unit_label(W1, b1, W2, u, danger) for u in range(hidden)]
              + ['Total'])

    fig, axes = plt.subplots(1, len(ranks), figsize=(6.4 * len(ranks), 4.6), sharey=True,
                             squeeze=False)
    lo_y, hi_y = 0.0, 0.0
    for ax, rank in zip(axes[0], ranks):
        steps = [base] + unit_contributions(W1, b1, W2, total, rank)
        run = np.cumsum(steps)
        final = run[-1]
        starts = np.concatenate([[0], run[:-1]])
        lo_y, hi_y = min(lo_y, run.min()), max(hi_y, run.max())
        for k, (s0, d) in enumerate(zip(starts, steps)):
            if abs(d) < 1e-9:
                ax.text(k, s0 + 0.03, 'off', ha='center', va='bottom', fontsize=9, color=INK2)
                ax.plot([k - 0.3, k + 0.3], [s0, s0], color=INK2, lw=1.5)
            else:
                ax.bar(k, d, bottom=s0, width=0.6, zorder=3,
                       color=BIAS if k == 0 else (HIT if d > 0 else STAND))
                ax.text(k, s0 + d + (0.03 if d > 0 else -0.03), _minus(f'{d:+.2f}'),
                        ha='center', va='bottom' if d > 0 else 'top', fontsize=9, color=INK)
            if k < len(steps) - 1:                  # connector to the next bar
                ax.plot([k + 0.3, k + 0.7], [s0 + d, s0 + d], color=INK2, lw=0.8, ls=':')
        k = len(steps)
        ax.bar(k, final, width=0.6, color=INK, zorder=3)
        value = _minus(f'{final:+.2f}')
        ax.text(k, final + (0.03 if final > 0 else -0.03),
                f'{value}\nHIT' if final > 0 else f'STAND\n{value}',
                ha='center', va='bottom' if final > 0 else 'top',
                fontsize=10, fontweight='bold', color=INK)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=9, color=INK)
        ax.set_title(f'Hard {total} vs dealer {rank}', fontsize=12, color=INK, loc='left')
        _style(ax)
    axes[0][0].set_ylabel('Q(hit) \u2212 Q(stand)\n(above 0 = hit, below 0 = stand)',
                          fontsize=10, color=INK)
    axes[0][0].set_ylim(lo_y - 0.3, hi_y + 0.2)
    fig.suptitle(f'Same hand, two dealer cards: the {hidden} units add up to opposite decisions',
                 x=0.01, y=0.985, ha='left', fontsize=14, fontweight='bold', color=INK)
    fig.text(0.01, 0.80, 'Each bar is one unit\u2019s push on the network\u2019s output. Against a 6, '
             'unit 1 pulls it below zero. Against a T, unit 0 switches on\nand cancels that push. '
             'Unit 2 stays off below ~16.4, so it plays no part in either hand.',
             fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.78))
    return fig


def plot_dealer_danger(path):
    net, _ = load_checkpoint(path)
    W1, b1, W2, b2 = get_weights(net)
    u = danger_unit(W1)
    bust = np.array([r['bust'] for r in outcome_table()]) * 100   # UPCARDS order: 2..9, T, A
    w = W1[u, 2:12]
    on = active_ranks(W1, b1, u)
    r_all = np.corrcoef(w, bust)[0, 1]
    r_on = np.corrcoef(w[on], bust[on])[0, 1] if on.sum() > 2 else float('nan')

    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.scatter(bust[on], w[on], s=110, c=HIT, edgecolors='white', linewidths=1.5, zorder=3)
    ax.scatter(bust[~on], w[~on], s=110, facecolors='white', edgecolors=INK2, linewidths=1.5,
               zorder=3)
    if on.sum() > 2:
        m, c = np.polyfit(bust[on], w[on], 1)
        xs = np.array([bust[on].min() - 1.2, bust[on].max() + 1.2])
        ax.plot(xs, m * xs + c, color=HIT, lw=1.5, ls='--', zorder=2)
    offs = {'9': (-12, 4), 'T': (12, -16)}                        # 9 and T nearly coincide
    for k, rk in enumerate(DEALER_RANKS):
        dx, dy = offs.get(rk, (0, 10))
        ax.annotate(rk, (bust[k], w[k]), xytext=(dx, dy), textcoords='offset points',
                    ha='center', va='bottom', fontsize=11, fontweight='bold', color=INK)
    idx = np.flatnonzero(on)
    contiguous = len(idx) > 1 and np.all(np.diff(idx) == 1)
    on_names = (f'{DEALER_RANKS[idx[0]]}\u2013{DEALER_RANKS[idx[-1]]}' if contiguous
                else ', '.join(DEALER_RANKS[i] for i in idx))
    if on.any():
        ax.text(bust[on].mean(), w.max() + 0.09,
                _minus(f'dealer shows {on_names}: unit {u} is ON\n'
                       f'weight tracks bust rate (r = {r_on:.2f})'),
                ha='center', va='bottom', fontsize=9.5, color=INK)
    if (~on).any():
        ax.text(bust[~on].mean(), w[~on].max() + 0.14,
                f'dealer shows 2\u20136: unit {u} is OFF\n(or on only below 11, where you\n'
                'always hit), so these weights never\nchange a decision, and training\nnever sorted them',
                ha='center', va='bottom', fontsize=9.5, color=INK2)
    ax.set_xlabel('How often the dealer busts with this upcard (exact, %)', fontsize=10.5, color=INK)
    ax.set_ylabel(f'Unit {u}\u2019s learned weight for this upcard\n(higher = pushes harder toward HIT)',
                  fontsize=10.5, color=INK)
    ax.set_xlim(bust.min() - 2.5, bust.max() + 2.5)
    ax.set_ylim(w.min() - 0.12, w.max() + 0.24)
    ax.grid(color=GRID, lw=0.6, alpha=0.6)
    _style(ax)
    fig.suptitle(f'Unit {u} learned how dangerous each dealer card is', x=0.02, ha='left',
                 fontsize=14, fontweight='bold', color=INK)
    fig.text(0.02, 0.885, _minus('It was never told bust rates; it only saw wins and losses. '
             f'Across all ten upcards r = {r_all:.2f}.'), fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


FIGURES = {'explain_waterfall.png': plot_waterfall,
           'explain_dealer_danger.png': plot_dealer_danger}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('checkpoint', nargs='?', default=str(ROOT / 'models' / 'qnet_h3.pt'))
    p.add_argument('--out', default=str(ROOT / 'figures'), help='output directory')
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGURES.items():
        fig = fn(a.checkpoint)
        fig.savefig(out / name, dpi=150, bbox_inches='tight', facecolor='white')   # as make_figures
        plt.close(fig)
        print(f"wrote {out / name}")


if __name__ == '__main__':
    main()
