import random

import pytest
import torch

from blackjack_env import _best_total_and_soft
from cardTools import Hand
from benchmark import basic_strategy_policy, model_policy, evaluate, net_rate_ci, STAND
from model import QNetwork
import exact_eval as ee


RANKS = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K']
VALUE = {'A': 1, 'T': 10, 'J': 10, 'Q': 10, 'K': 10, **{str(v): v for v in range(2, 10)}}


# ---------------------------------------------------------------------------
# Building blocks agree with the env
# ---------------------------------------------------------------------------

class TestPrimitives:
    def test_add_card_matches_env_ace_logic(self):
        rng = random.Random(0)
        for _ in range(5000):
            cards = [rng.choice(RANKS) + 'SB' for _ in range(rng.randint(1, 6))]
            t, s = 0, False
            for c in cards:
                t, s = ee.add_card(t, s, VALUE[c[0]])
            assert (t, s) == _best_total_and_soft(Hand(cards))

    def test_synthetic_hands_have_requested_state(self):
        for t, s, _ in ee.STATES:
            assert _best_total_and_soft(ee.synthetic_hand(t, s)) == (t, s)

    def test_state_space(self):
        assert len(ee.STATES) == 280
        assert len(set(ee.STATES)) == 280


class TestDistributions:
    @pytest.mark.parametrize('u', ee.UPCARDS)
    def test_dealer_dist_sums_to_one(self, u):
        d = ee.dealer_final_dist(u)
        assert sum(d.values()) == pytest.approx(1.0)
        assert set(d) <= {17, 18, 19, 20, 21, 22}

    def test_dealer_six_bust_rate(self):
        # Standard infinite-deck S17 figure; 6 needs no blackjack conditioning.
        assert ee.dealer_final_dist(6)[22] == pytest.approx(0.4232, abs=5e-4)

    def test_no_blackjack_conditioning(self):
        # Without conditioning, a ten under an ace would make 21 very likely.
        assert ee.dealer_final_dist(1)[21] < 0.10
        assert ee.dealer_final_dist(10)[21] < 0.05

    def test_start_distribution(self):
        d = ee.start_distribution()
        assert sum(d.values()) == pytest.approx(1.0)
        assert all(k in ee.STATES for k in d)
        assert not any(t == 21 and s for t, s, _ in d)        # naturals excluded


# ---------------------------------------------------------------------------
# Values and regret
# ---------------------------------------------------------------------------

def _random_table(seed):
    rng = random.Random(seed)
    return {k: float(rng.random() < 0.5) for k in ee.STATES}


class TestValues:
    def test_basic_strategy_ev_inside_simulated_ci(self):
        # Simulated 200k-hand 6-deck CI recorded in STATUS.md.
        ev = ee.expected_value(ee.from_policy(basic_strategy_policy))
        assert -0.054 <= ev <= -0.045

    def test_optimal_has_zero_regret(self):
        rows = ee.state_report(ee.optimal_table())
        assert max(r['regret'] for r in rows) == pytest.approx(0.0, abs=1e-12)

    def test_optimal_beats_every_policy(self):
        best = ee.expected_value(ee.optimal_table())
        for seed in range(5):
            assert ee.expected_value(_random_table(seed)) <= best + 1e-12

    def test_hand_coded_basic_strategy_is_optimal(self):
        # benchmark.py's table equals the exact optimum for these rules.
        assert ee.from_policy(basic_strategy_policy) == ee.optimal_table()

    @pytest.mark.parametrize('table', [ee.RANDOM_TABLE, _random_table(1), _random_table(2)],
                             ids=['random', 'det1', 'det2'])
    def test_weighted_regret_sums_to_gap(self, table):
        gap = ee.expected_value(ee.optimal_table()) - ee.expected_value(table)
        rows = ee.state_report(table)
        assert sum(r['weighted_regret'] for r in rows) == pytest.approx(gap, abs=1e-10)

    def test_reach_of_always_stand_is_start_distribution(self):
        stand = {k: 0.0 for k in ee.STATES}
        reach = ee.reach_probs(stand)
        start = ee.start_distribution()
        for k in ee.STATES:
            assert reach[k] == pytest.approx(start.get(k, 0.0))

    def test_reach_bounded(self):
        reach = ee.reach_probs({k: 1.0 for k in ee.STATES})   # always hit
        assert all(0.0 <= v <= 1.0 + 1e-12 for v in reach.values())
        # A hand passes through several states, so total reach exceeds 1.
        assert sum(reach.values()) > 1.0

    def test_always_stand_matches_simulation(self):
        """End-to-end check against the live env (6-deck shoe, real exclusions)."""
        random.seed(0)
        n = 100_000
        sim = evaluate(lambda hand, up: STAND, n_hands=n)
        ci = net_rate_ci(sim, n)
        exact = ee.expected_value({k: 0.0 for k in ee.STATES})
        assert abs(exact - sim['net']) < 4 * ci['se'] + 0.003   # + small finite-shoe allowance


# ---------------------------------------------------------------------------
# Networks and CLI
# ---------------------------------------------------------------------------

class TestNetworks:
    def test_greedy_table_matches_model_policy(self):
        torch.manual_seed(0)
        net = QNetwork(8)
        assert ee.from_net(net) == ee.from_policy(model_policy(net))

    def test_epsilon_greedy_mix(self):
        torch.manual_seed(0)
        net = QNetwork(8)
        vals = {round(v, 12) for v in ee.from_net(net, epsilon=0.1).values()}
        assert vals <= {0.05, 0.95}

    def test_epsilon_greedy_costs_ev(self):
        torch.manual_seed(0)
        net = QNetwork(8)
        assert ee.expected_value(ee.from_net(net, 0.05)) != ee.expected_value(ee.from_net(net))


class TestCLI:
    def test_main_scores_and_writes_csv(self, tmp_path, capsys):
        torch.manual_seed(0)
        ck = tmp_path / 'qnet_h4.pt'
        torch.save({'state_dict': QNetwork(4).state_dict(), 'hidden_size': 4, 'history': []}, ck)
        ee.main([str(ck), '--detail', str(ck), '--top', '5', '--csv', str(tmp_path / 'out')])
        out = capsys.readouterr().out
        assert 'optimal (exact)' in out and 'qnet_h4' in out
        assert (tmp_path / 'out' / 'scores.csv').exists()
        assert (tmp_path / 'out' / 'qnet_h4_states.csv').exists()
        out.encode('ascii')                  # console may be cp1252; keep output ASCII
