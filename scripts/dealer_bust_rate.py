"""Empirical dealer bust probability per upcard, as an independent check on
what a single "attack" hidden unit (see unit_analysis.py) learned to encode.

Unit 2 of the 3-hidden-unit model is a single ReLU: one shared total-slope,
ten dealer-rank intercepts. That means it can only express "how much should
I lean toward hitting against this dealer" as a threshold shift — a strong
dealer gets a higher/broader hit-encouragement threshold, a weak dealer gets
a lower one. This script computes real dealer bust rates by Monte Carlo
(reusing the live Shoe / dealer-play rules from blackjack_env.py) and checks
whether Unit 2's threshold ordering actually tracks real dealer danger.

Usage:
    python scripts/dealer_bust_rate.py [models/qnet_h3.pt] [trials]
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import matplotlib.pyplot as plt

from blackjack_env import Shoe, _best_total_and_soft
from cardTools import Hand
from unit_analysis import load_checkpoint, get_weights, unit_threshold, DEALER_RANKS

TRIALS = 100_000


def dealer_bust_rate(rank, trials, shoe):
    """Monte Carlo bust rate for a dealer showing `rank`, playing to the env's rules."""
    busts = 0
    for _ in range(trials):
        hole = shoe.deal(1)
        hand = Hand([rank + 'SB'] + hole)
        while True:
            total, _ = _best_total_and_soft(hand)
            if total >= 17:  # stands on soft 17, matching BlackjackEnv._dealer_play
                break
            hand.add_cards(shoe.deal(1))
        total, _ = _best_total_and_soft(hand)
        if total > 21:
            busts += 1
    return busts / trials


def rank_correlation(a, b):
    """Spearman rank correlation, computed without scipy."""
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(checkpoint_path, trials):
    print(f"Simulating {trials:,} dealer hands per upcard...")
    shoe = Shoe()
    bust_rates = {rank: dealer_bust_rate(rank, trials, shoe) for rank in DEALER_RANKS}

    net, _ = load_checkpoint(checkpoint_path)
    W1, b1, W2, b2 = get_weights(net)
    hidden_size = W1.shape[0]
    # The "attack" unit is the one with positive hit_polarity; if several
    # qualify, pick the one whose dealer-threshold spread is widest (most
    # dealer-sensitive), since that's the one actually carrying dealer info.
    hit_pol = W2[1] - W2[0]
    candidates = [i for i in range(hidden_size) if hit_pol[i] > 0]
    if len(candidates) != 1:
        print(f"Note: {len(candidates)} units have positive hit polarity {candidates}; "
              f"picking the one with the widest dealer-threshold spread.")
        spreads = []
        for i in candidates or range(hidden_size):
            ts = [unit_threshold(W1, b1, i, False, r) for r in DEALER_RANKS]
            spreads.append(max(ts) - min(ts))
        attack_unit = (candidates or list(range(hidden_size)))[int(np.argmax(spreads))]
    else:
        attack_unit = candidates[0]

    thresholds = {r: unit_threshold(W1, b1, attack_unit, False, r) for r in DEALER_RANKS}

    print(f"\nAttack unit: {attack_unit}  (hit_polarity={hit_pol[attack_unit]:+.3f})\n")
    print(f"{'Rank':<5}{'Bust rate':<12}{'Unit threshold':<16}")
    for r in DEALER_RANKS:
        print(f"{r:<5}{bust_rates[r]:<12.3f}{thresholds[r]:<16.2f}")

    bust_vals = np.array([bust_rates[r] for r in DEALER_RANKS])
    thresh_vals = np.array([thresholds[r] for r in DEALER_RANKS])
    pearson = float(np.corrcoef(bust_vals, thresh_vals)[0, 1])
    spearman = rank_correlation(bust_vals, thresh_vals)
    print(f"\nPearson correlation (bust rate vs. threshold):  {pearson:+.3f}")
    print(f"Spearman correlation (bust rate vs. threshold): {spearman:+.3f}")
    print("(negative = weaker/bustier dealers get a lower hit-encouragement threshold, as expected)")

    order = sorted(DEALER_RANKS, key=lambda r: bust_rates[r], reverse=True)
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(order))
    ax1.bar(x - 0.2, [bust_rates[r] for r in order], width=0.4, color='#4e79a7', label='Bust rate')
    ax1.set_ylabel('Dealer bust rate', color='#4e79a7')
    ax1.set_xticks(x)
    ax1.set_xticklabels(order)
    ax1.set_xlabel('Dealer upcard (sorted by bust rate, weakest first)')

    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, [thresholds[r] for r in order], width=0.4, color='#e15759', label=f'Unit {attack_unit} threshold')
    ax2.set_ylabel(f'Unit {attack_unit} hit-threshold (total)', color='#e15759')

    fig.suptitle(f'Dealer bust rate vs. attack-unit threshold  (Spearman r={spearman:+.2f})')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    path   = sys.argv[1] if len(sys.argv) > 1 else 'models/qnet_h3.pt'
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else TRIALS
    main(path, trials)
