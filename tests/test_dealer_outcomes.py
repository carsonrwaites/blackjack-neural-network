import random

import pytest

from blackjack_env import _best_total_and_soft
from cardTools import Hand
import dealer_outcomes as do


# Standard published S17 infinite-deck dealer bust rates (blackjacks counted as 21).
PUBLISHED_BUST = {'2': 0.3536, '3': 0.3739, '4': 0.3945, '5': 0.4164, '6': 0.4232,
                  '7': 0.2623, '8': 0.2447, '9': 0.2284, 'T': 0.2121, 'A': 0.1153}


@pytest.mark.parametrize('include_naturals', [False, True])
def test_rows_are_distributions(include_naturals):
    for r in do.outcome_table(include_naturals):
        total = r['bust'] + sum(r[f'p{t}'] for t in do.FINALS)
        assert total == pytest.approx(1.0, abs=1e-12)
        assert 17 <= r['avg_if_made'] <= 21


def test_matches_published_bust_rates():
    for r in do.outcome_table(include_naturals=True):
        assert r['bust'] == pytest.approx(PUBLISHED_BUST[r['upcard']], abs=1e-4)


def test_naturals_only_change_ace_and_ten():
    excl = {r['upcard']: r for r in do.outcome_table(False)}
    incl = {r['upcard']: r for r in do.outcome_table(True)}
    for up in excl:
        same = excl[up]['bust'] == pytest.approx(incl[up]['bust'], abs=1e-12)
        assert same == (up not in ('A', 'T'))


def test_matches_simulation_with_env_dealer_rules():
    """Monte Carlo with an infinite deck and the env's stand-on-soft-17 loop, excluding dealer blackjacks."""
    rng = random.Random(1)
    ranks = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K']
    n = 40_000
    for r in do.outcome_table(False):
        up = r['upcard']
        busts = kept = 0
        while kept < n:
            hand = Hand([up + 'SB', rng.choice(ranks) + 'SB'])
            if _best_total_and_soft(hand)[0] == 21:      # dealer blackjack: env drops the hand
                continue
            kept += 1
            while _best_total_and_soft(hand)[0] < 17:
                hand.add_cards([rng.choice(ranks) + 'SB'])
            busts += _best_total_and_soft(hand)[0] > 21
        se = (r['bust'] * (1 - r['bust']) / n) ** 0.5
        assert abs(busts / n - r['bust']) < 4 * se
