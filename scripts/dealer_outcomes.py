"""Exact dealer outcomes per upcard: bust rate, average final total when the
dealer doesn't bust, and the full 17-21 distribution.

Uses exact_eval's infinite-deck recursion, so the rules match the env: the
dealer stands on soft 17. By default, hands where the dealer has blackjack are
excluded (the hole card is conditioned on it), exactly as the env drops them
from training. --include-naturals counts a dealer blackjack as a final 21
instead, which matches published dealer-outcome tables.

Usage:
    python scripts/dealer_outcomes.py                     # env convention (no dealer blackjacks)
    python scripts/dealer_outcomes.py --include-naturals  # blackjacks counted as 21
    python scripts/dealer_outcomes.py --csv out/          # also write out/dealer_outcomes.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import csv

from exact_eval import CARD_P, UPCARDS, _dealer_from, add_card, dealer_final_dist, up_label

FINALS = [17, 18, 19, 20, 21]
BUST = 22                     # exact_eval's key for a bust


def dealer_final_dist_with_naturals(u):
    """{final total (22 = bust): prob} for upcard u, a dealer blackjack counting as 21."""
    start = add_card(0, False, u)
    out = {}
    for c, p in CARD_P.items():
        t = add_card(*start, c)
        dist = {21: 1.0} if t[0] == 21 else _dealer_from(*t)
        for k, v in dist.items():
            out[k] = out.get(k, 0.0) + p * v
    return out


def outcome_row(u, include_naturals=False):
    """Summary dict for upcard u: bust, avg_if_made, and p17..p21 (all probabilities)."""
    d = dealer_final_dist_with_naturals(u) if include_naturals else dealer_final_dist(u)
    made = sum(d.get(t, 0.0) for t in FINALS)
    row = {'upcard': up_label(u),
           'bust': d.get(BUST, 0.0),
           'avg_if_made': sum(t * d.get(t, 0.0) for t in FINALS) / made}
    row.update({f'p{t}': d.get(t, 0.0) for t in FINALS})
    return row


def outcome_table(include_naturals=False):
    return [outcome_row(u, include_naturals) for u in UPCARDS]


def _print_table(rows, include_naturals):
    note = 'dealer blackjacks counted as 21' if include_naturals else 'dealer blackjacks excluded (env convention)'
    print(f"Dealer outcomes by upcard: stands on soft 17, infinite deck, {note}")
    print(f"{'up':>3} {'bust%':>7} {'avg':>7} " + ' '.join(f"{'P' + str(t):>6}" for t in FINALS))
    for r in rows:
        print(f"{r['upcard']:>3} {r['bust'] * 100:7.2f} {r['avg_if_made']:7.3f} "
              + ' '.join(f"{r[f'p{t}'] * 100:6.2f}" for t in FINALS))
    print("avg = mean final total when the dealer doesn't bust; P columns are % of all hands")
    best = max(rows, key=lambda r: r['bust'])
    worst = min(rows, key=lambda r: r['bust'])
    print(f"Highest bust rate: {best['upcard']} ({best['bust'] * 100:.2f}%); "
          f"lowest: {worst['upcard']} ({worst['bust'] * 100:.2f}%)")


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--include-naturals', action='store_true',
                    help='count a dealer blackjack as a final 21 instead of excluding it')
    ap.add_argument('--csv', metavar='DIR', help='also write DIR/dealer_outcomes.csv')
    args = ap.parse_args(argv)

    rows = outcome_table(args.include_naturals)
    _print_table(rows, args.include_naturals)
    if args.csv:
        _write_csv(Path(args.csv) / 'dealer_outcomes.csv', rows)


if __name__ == '__main__':
    main()
