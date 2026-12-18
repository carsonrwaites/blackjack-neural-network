"""Strategy heatmaps for trained checkpoints, with a basic-strategy overlay.

Player total on x, dealer upcard on y, color = model's hit advantage
(Q[hit] - Q[stand]). Hard and soft totals get separate grids since basic
strategy treats them differently. The black outline marks the basic-strategy
hit/stand boundary, drawn along cell edges, so you can see at a glance where
a model agrees or diverges.

Usage:
    python scripts/strategy_heatmap.py models/qnet_h3.pt models/qnet_h4.pt
    python scripts/strategy_heatmap.py          # defaults to models/qnet_h4.pt
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm

from cardTools import Hand
from blackjack_env import state_to_tensor
from benchmark import basic_strategy_policy
from model import load_checkpoint as _load

DEALER_RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'A']
HARD_TOTALS  = list(range(4, 21))   # 2 cards, no ace counted high
SOFT_TOTALS  = list(range(12, 21))  # A,A .. A,9


def _rank_str(v):
    return 'T' if v == 10 else str(v)


def _synthetic_hand(total, is_soft):
    """Build a two-card Hand with the given total/softness for grid sweeps."""
    if is_soft:
        if total == 12:
            cards = ['ASB', 'ADR']
        else:
            second = total - 11  # 2..9
            cards = ['ASB', _rank_str(second) + 'DR']
    else:
        c1 = max(2, total - 10)
        c2 = total - c1
        cards = [_rank_str(c1) + 'SB', _rank_str(c2) + 'DR']
    return Hand(cards)


def _dealer_upcard(rank):
    return rank + 'SB'


def build_grid(policy_fn, totals, is_soft):
    """Return a (len(DEALER_RANKS), len(totals)) matrix of policy_fn(hand, dealer_upcard)."""
    grid = np.zeros((len(DEALER_RANKS), len(totals)))
    for i, rank in enumerate(DEALER_RANKS):
        dealer_upcard = _dealer_upcard(rank)
        for j, total in enumerate(totals):
            hand = _synthetic_hand(total, is_soft)
            grid[i, j] = policy_fn(hand, dealer_upcard)
    return grid


def cell_boundary_segments(grid):
    """Line segments along the cell edges that separate cells with different values.

    Cells are centered on integer coordinates (as imshow draws them), so the edge
    between columns j and j+1 sits at x = j + 0.5 and the edge between rows i and
    i+1 at y = i + 0.5. Returns a list of ((x0, y0), (x1, y1)) in data coordinates.
    """
    grid = np.asarray(grid)
    segs = []
    rows, cols = np.nonzero(grid[:, 1:] != grid[:, :-1])       # neighbors left/right
    segs += [((j + 0.5, i - 0.5), (j + 0.5, i + 0.5)) for i, j in zip(rows, cols)]
    rows, cols = np.nonzero(grid[1:, :] != grid[:-1, :])       # neighbors above/below
    segs += [((j - 0.5, i + 0.5), (j + 0.5, i + 0.5)) for i, j in zip(rows, cols)]
    return segs


def model_hit_advantage(net):
    """Wrap a trained QNetwork as policy(hand, dealer_upcard) -> Q[hit] - Q[stand]."""
    net.eval()
    def fn(hand, dealer_upcard):
        state = state_to_tensor(hand, dealer_upcard)
        with torch.no_grad():
            out = net(state.unsqueeze(0)).squeeze(0)
        return (out[1] - out[0]).item()
    return fn


def load_checkpoint(path, which='best'):
    """(net, label); `which` as in model.load_checkpoint."""
    net, ck = _load(path, which)
    if ck.get('arch') == 'deep':
        label = f"deep{list(ck['hidden_sizes'])}"
    else:
        label = f"hidden={ck['hidden_size']}"
        if ck.get('blind_units'):
            label += f", {ck['blind_units']} dealer-blind"
    if which == 'best' and 'best_episode' in ck:
        label += f" @best ep {ck['best_episode']:,}"
    return net, label


def plot_heatmaps(checkpoint_paths):
    n = len(checkpoint_paths)
    fig, axes = plt.subplots(n, 2, figsize=(8.5, 2.6 * n), squeeze=False)

    for row, path in enumerate(checkpoint_paths):
        net, label = load_checkpoint(path)
        hit_adv_fn = model_hit_advantage(net)

        for col, (totals, is_soft, col_label) in enumerate(
                [(HARD_TOTALS, False, 'Hard'), (SOFT_TOTALS, True, 'Soft')]):
            ax      = axes[row][col]
            hit_adv = build_grid(hit_adv_fn, totals, is_soft)
            basic   = build_grid(basic_strategy_policy, totals, is_soft)

            m    = max(abs(hit_adv.min()), abs(hit_adv.max()), 1e-6)
            norm = TwoSlopeNorm(vmin=-m, vcenter=0, vmax=m)
            im   = ax.imshow(hit_adv, cmap='RdBu_r', norm=norm, aspect='auto', origin='lower')
            ax.add_collection(LineCollection(cell_boundary_segments(basic), colors='black',
                                             linewidths=1.6, capstyle='projecting'))

            ax.set_xticks(range(len(totals)))
            ax.set_xticklabels(totals, fontsize=6)
            ax.set_yticks(range(len(DEALER_RANKS)))
            ax.set_yticklabels(DEALER_RANKS, fontsize=6)
            ax.set_xlabel('Player total', fontsize=7)
            ax.set_ylabel('Dealer upcard', fontsize=7)
            ax.set_title(f'{label} — {col_label} totals', fontsize=8)
            cb = fig.colorbar(im, ax=ax, label='Hit advantage', shrink=0.85)
            cb.ax.tick_params(labelsize=6)
            cb.set_label('Hit advantage', fontsize=7)

    fig.suptitle('Model strategy vs. basic strategy\n'
                  '(color = model hit advantage, black outline = basic-strategy hit/stand boundary)',
                  fontsize=9)
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    paths = sys.argv[1:] or ['models/qnet_h4.pt']
    plot_heatmaps(paths)
    plt.show()
