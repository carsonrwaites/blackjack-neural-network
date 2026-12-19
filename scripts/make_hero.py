"""README hero figure: the h3 network's learned hard-total strategy, with each
hidden unit's firing threshold drawn on top, so the strategy can be read off
the three units directly.

Usage:
    python scripts/make_hero.py                       # models/qnet_h3.pt -> figures/hero.png
    python scripts/make_hero.py models/qnet_h4.pt --out somewhere/hero.png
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
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from strategy_heatmap import (load_checkpoint, model_hit_advantage, build_grid,
                              DEALER_RANKS, HARD_TOTALS)
from benchmark import basic_strategy_policy
from unit_analysis import get_weights, unit_threshold
from model import load_checkpoint as load_raw

ROOT = Path(__file__).resolve().parent.parent

INK, INK2, GRID = '#191919', '#666666', '#d9d9d9'
HIT_FILL, STAND_FILL = '#f4b6a6', '#a9c8e8'      # light tints of the RdBu poles
OPTIMAL_EV, RANDOM_EV = -0.0515, -0.4020          # exact, from exact_eval.py


def draw_network(ax, hidden):
    """Schematic: 12 inputs -> `hidden` ReLU units -> Q(hit), Q(stand)."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    xs = [0.12, 0.52, 0.88]
    ins = np.linspace(0.92, 0.10, 12)
    hid = np.linspace(0.75, 0.27, hidden)
    outs = [0.62, 0.40]
    for y0 in ins:
        for y1 in hid:
            ax.plot([xs[0], xs[1]], [y0, y1], color=GRID, lw=0.6, zorder=1)
    for y0 in hid:
        for y1 in outs:
            ax.plot([xs[1], xs[2]], [y0, y1], color=GRID, lw=0.9, zorder=1)
    ax.scatter([xs[0]] * len(ins), ins, s=60, c='white', edgecolors=INK2, linewidths=0.8, zorder=2)
    for i, y in enumerate(hid):
        ax.scatter([xs[1]], [y], s=900, c=INK, edgecolors='white', linewidths=1.5, zorder=3)
        ax.text(xs[1], y, str(i), color='white', ha='center', va='center',
                fontsize=11, fontweight='bold', zorder=4)
    for y, lab, c in zip(outs, ['Hit', 'Stand'], [HIT_FILL, STAND_FILL]):
        ax.scatter([xs[2]], [y], s=650, c=c, edgecolors=INK2, linewidths=0.8, zorder=3)
        ax.text(xs[2], y - 0.07, lab, ha='center', va='top', fontsize=9, color=INK)

    # input group labels (left of the input column)
    def brace(y_top, y_bot, text):
        x = xs[0] - 0.04
        ax.plot([x, x], [y_top, y_bot], color=INK2, lw=0.8)
        ax.text(x - 0.015, (y_top + y_bot) / 2, text, ha='right', va='center',
                fontsize=8, color=INK2)
    brace(ins[0] + 0.01, ins[9] - 0.01, 'dealer\nupcard\n(2..A)')
    brace(ins[10] + 0.01, ins[10] - 0.01, 'your total')
    brace(ins[11] + 0.01, ins[11] - 0.01, 'soft?')
    ax.text(xs[1], 0.0, f'{hidden} hidden units\n(the whole model)', ha='center',
            va='bottom', fontsize=9, color=INK)


def make_hero(path):
    net, _ = load_checkpoint(path)
    _, ck = load_raw(path, 'best')
    W1, b1, W2, b2 = get_weights(net)
    hidden = W1.shape[0]

    hit_adv = build_grid(model_hit_advantage(net), HARD_TOTALS, False)
    model_hit = hit_adv > 0
    basic_hit = build_grid(basic_strategy_policy, HARD_TOTALS, False) == 1
    best_ev = ck.get('best_ev')

    fig = plt.figure(figsize=(13, 5.4))
    ax_net = fig.add_axes([0.02, 0.06, 0.22, 0.66])
    ax = fig.add_axes([0.30, 0.13, 0.46, 0.56])
    draw_network(ax_net, hidden)

    ax.imshow(model_hit.astype(float), cmap=ListedColormap([STAND_FILL, HIT_FILL]),
              vmin=0, vmax=1, aspect='auto', origin='lower')
    # thin white cell gaps
    for j in range(len(HARD_TOTALS) + 1):
        ax.axvline(j - 0.5, color='white', lw=1.2)
    for i in range(len(DEALER_RANKS) + 1):
        ax.axhline(i - 0.5, color='white', lw=1.2)

    # cells where the learned decision differs from optimal play
    wrong = np.argwhere(model_hit != basic_hit)
    for i, j in wrong:
        ax.text(j, i, '\u00d7', ha='center', va='center', fontsize=13,
                color=INK, fontweight='bold')

    # hidden-unit thresholds, closed form (see unit_analysis.unit_threshold)
    hit_polarity = W2[1] - W2[0]
    lo, hi = HARD_TOTALS[0], HARD_TOTALS[-1]
    stand_units = [u for u in range(hidden)
                   if hit_polarity[u] * np.sign(W1[u, 0]) < 0]   # pushes toward stand as total rises
    stand_units = [u for u in stand_units
                   if all(lo <= (unit_threshold(W1, b1, u, False, r) or -1) <= hi
                          for r in DEALER_RANKS)]
    stand_units.sort(key=lambda u: np.mean([unit_threshold(W1, b1, u, False, r)
                                            for r in DEALER_RANKS]))
    for u in stand_units:
        ts = [unit_threshold(W1, b1, u, False, r) for r in DEALER_RANKS]
        mean_t = np.mean(ts)                     # pointer sits at the mean over upcards
        ax.annotate(f'Unit {u}: pushes STAND\nabove ~{mean_t:.1f}',
                    xy=(mean_t - lo, len(DEALER_RANKS) - 0.5),
                    xytext=(mean_t - lo, len(DEALER_RANKS) + 0.25),
                    ha='center', va='bottom', fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.0, mutation_scale=12),
                    annotation_clip=False)

    # the remaining unit: dealer-danger hit push (always on vs 7..A)
    others = [u for u in range(hidden) if u not in stand_units]
    if others:
        u = others[0]
        r0, r1 = DEALER_RANKS.index('7'), DEALER_RANKS.index('A')
        xb = len(HARD_TOTALS) - 0.5 + 0.35
        ax.plot([xb, xb + 0.25, xb + 0.25, xb], [r0 - 0.4, r0 - 0.4, r1 + 0.4, r1 + 0.4],
                color=INK, lw=1.4, clip_on=False)
        ax.text(xb + 0.6, (r0 + r1) / 2,
                f'Unit {u}: on only when\nthe dealer shows 7\u2013A,\npushing HIT.\n\n'
                'It outweighs unit 1,\nso 12\u201316 hits here\nbut stands vs 2\u20136.',
                ha='left', va='center', fontsize=9, color=INK)

    ax.set_xticks(range(len(HARD_TOTALS)))
    ax.set_xticklabels(HARD_TOTALS, fontsize=9, color=INK2)
    ax.set_yticks(range(len(DEALER_RANKS)))
    ax.set_yticklabels(DEALER_RANKS, fontsize=9, color=INK2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel('Your hand total (hard)', fontsize=10, color=INK)
    ax.set_ylabel('Dealer upcard', fontsize=10, color=INK)

    legend = [Patch(fc=HIT_FILL, label='network hits'),
              Patch(fc=STAND_FILL, label='network stands'),
              Line2D([], [], ls='none', marker='$\u00d7$', color=INK, markersize=9,
                     label=f'differs from optimal play ({len(wrong)} of {model_hit.size} cells)')]
    ax.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.5, -0.13),
              ncol=3, frameon=False, fontsize=9, handlelength=1.2)

    fig.text(0.02, 0.97, f'{hidden} neurons learn blackjack, and the strategy '
             'can be read straight off them',
             fontsize=16, fontweight='bold', color=INK, va='top')
    m = lambda v, f: format(v, f).replace('-', '\u2212')
    ev = (f'Trained only on wins and losses: {m(best_ev, "+.4f")} per hand, vs. '
          f'{m(OPTIMAL_EV, "+.4f")} for perfect play and {m(RANDOM_EV, "+.2f")} for random play.\n'
          if best_ev is not None else '')
    fig.text(0.02, 0.905, f'{ev}Pointers mark where each hidden unit '
             'starts firing, solved in closed form from its weights.',
             fontsize=10.5, color=INK2, va='top')
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('checkpoint', nargs='?', default=str(ROOT / 'models' / 'qnet_h3.pt'))
    p.add_argument('--out', default=str(ROOT / 'figures' / 'hero.png'))
    a = p.parse_args(argv)
    fig = make_hero(a.checkpoint)
    fig.savefig(a.out, dpi=150, bbox_inches='tight', facecolor='white')   # as make_figures
    print(f"wrote {a.out}")


if __name__ == '__main__':
    main()
