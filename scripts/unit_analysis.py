"""Interpret a small QNetwork's hidden units directly from its trained weights.

`state_to_tensor`'s only continuous input is player total; dealer upcard is
one-hot and softness is binary. That means each hidden unit's pre-activation
is *exactly affine* in total for a fixed dealer rank:

    z_i(total) = (W1[i,0]/21)*total + W1[i,1]*is_soft + W1[i, 2+rank] + b1[i]

So each unit reduces to a slope plus 10 dealer-rank intercepts (x2 for
hard/soft), and its ReLU threshold (the total where it switches on) has a
closed form — no need to sweep the network to find it. This script makes
both the mechanism (per-unit pre-activation lines) and the resulting
thresholds directly visible, then cross-checks the closed form against a
real forward pass.

Usage:
    python scripts/unit_analysis.py models/qnet_h4.pt
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from strategy_heatmap import (load_checkpoint, model_hit_advantage, build_grid,
                               HARD_TOTALS, SOFT_TOTALS, DEALER_RANKS)

TOTAL_RANGE = {'Hard': (3, 21), 'Soft': (11, 21)}


def get_weights(net):
    layer1, layer2 = net.net[0], net.net[2]
    W1 = layer1.weight.detach().numpy()   # (hidden, 12)
    b1 = layer1.bias.detach().numpy()     # (hidden,)
    W2 = layer2.weight.detach().numpy()   # (2, hidden)
    b2 = layer2.bias.detach().numpy()     # (2,)
    return W1, b1, W2, b2


def unit_preactivation(W1, b1, unit, total, is_soft, rank):
    slot = DEALER_RANKS.index(rank)
    return (W1[unit, 0] / 21.0) * total + W1[unit, 1] * float(is_soft) + W1[unit, 2 + slot] + b1[unit]


def unit_threshold(W1, b1, unit, is_soft, rank):
    """Total where the unit's pre-activation crosses zero (None if the slope is ~0)."""
    slot = DEALER_RANKS.index(rank)
    slope = W1[unit, 0] / 21.0
    if abs(slope) < 1e-9:
        return None
    intercept = W1[unit, 1] * float(is_soft) + W1[unit, 2 + slot] + b1[unit]
    return -intercept / slope


def plot_unit_activations(W1, b1, W2, b2, hidden_size):
    """Fig 1: pre-activation of every hidden unit vs. total, one line per dealer rank."""
    hit_polarity = W2[1] - W2[0]  # >0 pushes the net toward HIT when this unit fires
    cmap = plt.get_cmap('plasma', len(DEALER_RANKS))

    fig, axes = plt.subplots(2, hidden_size, figsize=(2.6 * hidden_size, 5.4), squeeze=False)

    for col in range(hidden_size):
        for row, kind in enumerate(['Hard', 'Soft']):
            ax = axes[row][col]
            lo, hi = TOTAL_RANGE[kind]
            totals = np.linspace(lo, hi, 100)
            zs = [unit_preactivation(W1, b1, col, totals, kind == 'Soft', rank) for rank in DEALER_RANKS]

            for k, z in enumerate(zs):
                ax.plot(totals, z, color=cmap(k), linewidth=1.3)

            ymin, ymax = min(z.min() for z in zs), max(z.max() for z in zs)
            pad = 0.08 * (ymax - ymin + 1e-9)
            ax.set_ylim(ymin - pad, ymax + pad)
            ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
            if ymin - pad < 0:
                ax.fill_between(totals, ymin - pad, 0, color='lightgray', alpha=0.4, zorder=0)

            if row == 0:
                arrow = '→hit' if hit_polarity[col] > 0 else '→stand'
                ax.set_title(f'Unit {col}  ({arrow}, {hit_polarity[col]:+.2f})', fontsize=8)
            if col == 0:
                ax.set_ylabel(f'{kind}\npre-activation', fontsize=7)
            ax.set_xlabel('Player total', fontsize=7)
            ax.tick_params(labelsize=6)

    sm = cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=-0.5, vmax=len(DEALER_RANKS) - 0.5))
    cbar = fig.colorbar(sm, ax=axes, orientation='horizontal', fraction=0.035, pad=0.14, aspect=45)
    cbar.set_ticks(range(len(DEALER_RANKS)))
    cbar.set_ticklabels(DEALER_RANKS)
    cbar.set_label('Dealer upcard', fontsize=8)

    fig.suptitle('Hidden unit pre-activations vs. player total\n'
                  '(gray = clipped to 0 by ReLU; title = this unit\'s pull on Q[hit] − Q[stand] when firing)',
                  fontsize=9)
    return fig


def plot_threshold_effect(W1, b1, W2, hidden_size):
    """Fig 2: per-unit, per-dealer-rank ReLU threshold total (closed form),
    colored by what the unit does once it fires.

    Past its threshold a unit adds polarity * slope * (total - t) to
    Q[hit] - Q[stand]. Both factors are independent of dealer rank and
    softness, so the gain per point of total deeper past t,
    g = polarity * |slope|, is one number per unit (row label); its sign
    matches the HIT/STAND effect whichever side the unit fires on. Cell color is the push the unit delivers at the far end
    of the range: polarity * max(relu(z(lo)), relu(z(hi))). That also covers
    ON cells (always-on tilt); off cells deliver nothing and stay blank.
    """
    hit_polarity = W2[1] - W2[0]
    slopes = W1[:, 0] / 21.0
    gains  = hit_polarity * np.abs(slopes)

    pushes, annots = {}, {}
    for kind in ['Hard', 'Soft']:
        is_soft = kind == 'Soft'
        lo, hi = TOTAL_RANGE[kind]
        push = np.full((hidden_size, len(DEALER_RANKS)), np.nan)
        text = [[None] * len(DEALER_RANKS) for _ in range(hidden_size)]
        for i in range(hidden_size):
            for k, rank in enumerate(DEALER_RANKS):
                t = unit_threshold(W1, b1, i, is_soft, rank)
                z_lo = unit_preactivation(W1, b1, i, lo, is_soft, rank)
                z_hi = unit_preactivation(W1, b1, i, hi, is_soft, rank)
                z_edge = max(z_lo, z_hi, 0.0)
                if t is not None and lo <= t <= hi:
                    text[i][k] = f'{t:.1f}'
                else:
                    text[i][k] = 'ON' if z_edge > 0 else 'off'
                if z_edge > 0:
                    push[i, k] = hit_polarity[i] * z_edge
        pushes[kind], annots[kind] = push, text

    vmax = max(np.nanmax(np.abs(p)) if np.any(~np.isnan(p)) else 0.0 for p in pushes.values())
    vmax = max(vmax, 1e-9)

    def row_label(i):
        # A dealer-blind unit (train.py --blind-units) has all-zero dealer weights.
        name = f'Unit {i} (dealer-blind)' if not np.any(W1[i, 2:]) else f'Unit {i}'
        if abs(slopes[i]) < 1e-9:
            return f'{name}: flat'
        side   = '≥t' if slopes[i] > 0 else '≤t'
        effect = 'HIT' if hit_polarity[i] > 0 else 'STAND'
        return f'{name}: fires {side} → {effect}, {gains[i]:+.2f}/pt past t'

    fig, axes = plt.subplots(1, 2, figsize=(12, 1.9 + 0.55 * hidden_size), layout='constrained')
    cmap = plt.get_cmap('RdBu_r')  # red = toward hit, blue = toward stand

    for col, (ax, kind) in enumerate(zip(axes, ['Hard', 'Soft'])):
        push = pushes[kind]
        im = ax.imshow(push, cmap=cmap, aspect='auto', vmin=-vmax, vmax=vmax)
        for i in range(hidden_size):
            for k in range(len(DEALER_RANKS)):
                label = annots[kind][i][k]
                if label == 'off':
                    color = '#999999'
                else:
                    color = 'white' if abs(push[i, k]) > 0.55 * vmax else 'black'
                ax.text(k, i, label, ha='center', va='center', fontsize=7, color=color)

        ax.set_xticks(range(len(DEALER_RANKS)))
        ax.set_xticklabels(DEALER_RANKS, fontsize=7)
        ax.set_yticks(range(hidden_size))
        if col == 0:
            ax.set_yticklabels([row_label(i) for i in range(hidden_size)], fontsize=7)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel('Dealer upcard', fontsize=8)
        ax.set_title(f'{kind}: threshold total, colored by push at range edge\n'
                     f'(ON = active across whole range, off = never fires)', fontsize=8)

    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cbar.set_label('Push on Q[hit] − Q[stand] at range edge\n(red = toward hit, blue = toward stand)',
                   fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    fig.suptitle('Row label: which side of t the unit fires on, what it pushes toward, '
                 'and its gain per point of total past t', fontsize=8)
    return fig


def plot_reconstruction(net, W1, b1, W2, b2, hidden_size):
    """Fig 3: sanity check — sum of hidden ReLUs (closed form) vs. an actual forward pass."""
    hit_adv_fn   = model_hit_advantage(net)
    hit_polarity = W2[1] - W2[0]
    bias_diff    = b2[1] - b2[0]
    cmap = plt.get_cmap('plasma', len(DEALER_RANKS))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))

    for ax, (kind, totals_grid) in zip(axes, [('Hard', HARD_TOTALS), ('Soft', SOFT_TOTALS)]):
        is_soft = kind == 'Soft'
        lo, hi  = TOTAL_RANGE[kind]
        totals  = np.linspace(lo, hi, 200)

        for k, rank in enumerate(DEALER_RANKS):
            z        = np.stack([unit_preactivation(W1, b1, i, totals, is_soft, rank) for i in range(hidden_size)])
            relu_z   = np.clip(z, 0, None)
            analytic = hit_polarity @ relu_z + bias_diff
            ax.plot(totals, analytic, color=cmap(k), linewidth=1.2)

            grid     = build_grid(hit_adv_fn, totals_grid, is_soft)
            rank_row = grid[DEALER_RANKS.index(rank)]
            ax.scatter(totals_grid, rank_row, color=cmap(k), s=10, zorder=5)

        ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
        ax.set_title(f'{kind}: closed form (lines) vs. forward pass (dots)', fontsize=8)
        ax.set_xlabel('Player total', fontsize=8)
        ax.set_ylabel('Hit advantage', fontsize=8)
        ax.tick_params(labelsize=7)

    fig.tight_layout()
    return fig


def make_figures(path):
    """(activations, threshold effect, reconstruction) figures for a single-hidden-layer checkpoint."""
    ck = torch.load(path, weights_only=True)
    if ck.get('arch') == 'deep':
        raise ValueError(
            f"{path} is a multi-layer DeepQNetwork checkpoint — this script's "
            "closed-form per-unit analysis only applies to QNetwork's single "
            "hidden layer. Use scripts/strategy_heatmap.py instead.")

    net, _ = load_checkpoint(path)
    W1, b1, W2, b2 = get_weights(net)
    hidden_size = W1.shape[0]

    return (plot_unit_activations(W1, b1, W2, b2, hidden_size),
            plot_threshold_effect(W1, b1, W2, hidden_size),
            plot_reconstruction(net, W1, b1, W2, b2, hidden_size))


def main(path):
    make_figures(path)
    plt.show()


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'models/qnet_h4.pt'
    main(path)
