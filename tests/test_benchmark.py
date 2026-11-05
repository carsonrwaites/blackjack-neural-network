import pytest
import torch
from cardTools import Hand
from benchmark import STAND, HIT, random_policy, basic_strategy_policy, model_policy, evaluate
from model import QNetwork

# Card fixtures (rank + suit_char + color_char)
ACE   = 'ASB'
TWO   = '2HR'
THREE = '3CB'
FOUR  = '4DR'
FIVE  = '5SB'
SIX   = '6HR'
SEVEN = '7CB'
EIGHT = '8DR'
NINE  = '9CB'
TEN   = 'TDR'
JACK  = 'JCB'
QUEEN = 'QSB'
KING  = 'KHR'


class TestRandomPolicy:
    def test_returns_valid_action(self):
        hand = Hand([TEN, EIGHT])
        for _ in range(20):
            assert random_policy(hand, SIX) in (STAND, HIT)

    def test_both_actions_occur(self):
        hand = Hand([TEN, EIGHT])
        actions = {random_policy(hand, SIX) for _ in range(200)}
        assert actions == {STAND, HIT}


class TestBasicStrategy:
    # Hard totals -------------------------------------------------------

    def test_hard_17_plus_always_stand(self):
        for upcard in (TWO, SEVEN, ACE):
            assert basic_strategy_policy(Hand([TEN, SEVEN]),  upcard) == STAND  # hard 17
            assert basic_strategy_policy(Hand([TEN, TEN]),    upcard) == STAND  # hard 20

    def test_hard_16_stand_vs_weak_dealer(self):
        for upcard in (TWO, THREE, FOUR, FIVE, SIX):
            assert basic_strategy_policy(Hand([TEN, SIX]), upcard) == STAND

    def test_hard_16_hit_vs_strong_dealer(self):
        for upcard in (SEVEN, EIGHT, NINE, TEN, ACE):
            assert basic_strategy_policy(Hand([TEN, SIX]), upcard) == HIT

    def test_hard_13_to_16_stand_vs_weak(self):
        assert basic_strategy_policy(Hand([TEN, THREE]), SIX)  == STAND  # hard 13
        assert basic_strategy_policy(Hand([TEN, FIVE]),  FOUR) == STAND  # hard 15

    def test_hard_12_stand_vs_4_to_6(self):
        for upcard in (FOUR, FIVE, SIX):
            assert basic_strategy_policy(Hand([TEN, TWO]), upcard) == STAND

    def test_hard_12_hit_vs_2_and_3(self):
        assert basic_strategy_policy(Hand([TEN, TWO]), TWO)   == HIT
        assert basic_strategy_policy(Hand([TEN, TWO]), THREE) == HIT

    def test_hard_12_hit_vs_strong_dealer(self):
        for upcard in (SEVEN, EIGHT, NINE, TEN, ACE):
            assert basic_strategy_policy(Hand([TEN, TWO]), upcard) == HIT

    def test_hard_11_and_below_always_hit(self):
        assert basic_strategy_policy(Hand([SIX, FIVE]),   TEN) == HIT   # hard 11
        assert basic_strategy_policy(Hand([FOUR, THREE]), TWO) == HIT   # hard 7

    # Soft totals -------------------------------------------------------

    def test_soft_19_plus_always_stand(self):
        for upcard in (TWO, NINE, TEN, ACE):
            assert basic_strategy_policy(Hand([ACE, EIGHT]), upcard) == STAND  # soft 19
            assert basic_strategy_policy(Hand([ACE, NINE]),  upcard) == STAND  # soft 20

    def test_soft_18_stand_vs_2_through_8(self):
        for upcard in (TWO, THREE, FOUR, FIVE, SIX, SEVEN, EIGHT):
            assert basic_strategy_policy(Hand([ACE, SEVEN]), upcard) == STAND  # soft 18

    def test_soft_18_hit_vs_9_10_ace(self):
        for upcard in (NINE, TEN, ACE):
            assert basic_strategy_policy(Hand([ACE, SEVEN]), upcard) == HIT

    def test_soft_17_and_below_always_hit(self):
        for upcard in (TWO, SIX, TEN, ACE):
            assert basic_strategy_policy(Hand([ACE, SIX]),  upcard) == HIT   # soft 17
            assert basic_strategy_policy(Hand([ACE, FOUR]), upcard) == HIT   # soft 15

    # Face cards treated as ten -----------------------------------------

    def test_jack_queen_king_treated_as_ten(self):
        hand = Hand([TEN, SIX])  # hard 16
        assert basic_strategy_policy(hand, JACK)  == HIT
        assert basic_strategy_policy(hand, QUEEN) == HIT
        assert basic_strategy_policy(hand, KING)  == HIT


class TestModelPolicy:
    def test_returns_valid_action(self):
        net    = QNetwork()
        policy = model_policy(net)
        hand   = Hand([TEN, EIGHT])
        assert policy(hand, SIX) in (STAND, HIT)

    def test_is_deterministic(self):
        net    = QNetwork()
        policy = model_policy(net)
        hand   = Hand([TEN, EIGHT])
        actions = {policy(hand, SIX) for _ in range(10)}
        assert len(actions) == 1


class TestEvaluate:
    def test_rates_sum_to_one(self):
        result = evaluate(random_policy, n_hands=1_000)
        assert result['wins'] + result['pushes'] + result['losses'] == pytest.approx(1.0)

    def test_net_equals_wins_minus_losses(self):
        result = evaluate(random_policy, n_hands=1_000)
        assert result['net'] == pytest.approx(result['wins'] - result['losses'])

    def test_basic_strategy_beats_random(self):
        random_net = evaluate(random_policy,         n_hands=5_000)['net']
        bs_net     = evaluate(basic_strategy_policy, n_hands=5_000)['net']
        assert bs_net > random_net
