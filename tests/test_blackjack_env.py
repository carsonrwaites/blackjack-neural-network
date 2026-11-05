import pytest
import torch
from unittest.mock import MagicMock
from cardTools import Hand
from blackjack_env import (
    CUT_CARD, Shoe, _best_total_and_soft, state_to_tensor, _is_natural, BlackjackEnv,
)

# Card format: rank + suit_char + color_char  (e.g. 'ASB' = Ace of Spades, Black)
ACE   = 'ASB'
ACE2  = 'AHR'
TWO   = '2HR'
FIVE  = '5SB'
SIX   = '6HR'
SEVEN = '7CB'
EIGHT = '8DR'
NINE  = '9CB'
TEN   = 'TDR'
JACK  = 'JCB'
QUEEN = 'QSB'
KING  = 'KHR'


# ---------------------------------------------------------------------------
# _best_total_and_soft
# ---------------------------------------------------------------------------

class TestBestTotalAndSoft:
    def test_hard_hand(self):
        assert _best_total_and_soft(Hand([NINE, EIGHT])) == (17, False)

    def test_soft_hand(self):
        assert _best_total_and_soft(Hand([ACE, SIX])) == (17, True)

    def test_multi_ace_pair(self):
        # ace_hi=True would give 22 (wrong); correct answer is 12
        assert _best_total_and_soft(Hand([ACE, ACE2])) == (12, True)

    def test_multi_ace_with_nine(self):
        assert _best_total_and_soft(Hand([ACE, ACE2, NINE])) == (21, True)

    def test_soft_becomes_hard(self):
        # A,6,9: lo=16, 16+10=26 > 21 → hard 16
        assert _best_total_and_soft(Hand([ACE, SIX, NINE])) == (16, False)

    def test_soft_21(self):
        # A,5,5: lo=11, 11+10=21
        assert _best_total_and_soft(Hand([ACE, FIVE, FIVE])) == (21, True)

    def test_bust(self):
        total, is_soft = _best_total_and_soft(Hand([NINE, EIGHT, SEVEN]))
        assert total == 24
        assert is_soft is False


# ---------------------------------------------------------------------------
# _is_natural
# ---------------------------------------------------------------------------

class TestIsNatural:
    def test_ace_ten(self):
        assert _is_natural(Hand([ACE, TEN])) is True

    def test_ace_king(self):
        assert _is_natural(Hand([ACE, KING])) is True

    def test_ace_nine(self):
        assert _is_natural(Hand([ACE, NINE])) is False

    def test_three_card_hand(self):
        assert _is_natural(Hand([ACE, TEN, ACE2])) is False

    def test_no_ace(self):
        assert _is_natural(Hand([TEN, KING])) is False


# ---------------------------------------------------------------------------
# state_to_tensor
# ---------------------------------------------------------------------------

class TestStateToTensor:
    def test_shape_and_dtype(self):
        t = state_to_tensor(Hand([NINE, EIGHT]), TEN)
        assert t.shape == (12,)
        assert t.dtype == torch.float32

    def test_dealer_one_hot_sums_to_one(self):
        t = state_to_tensor(Hand([NINE, EIGHT]), SIX)
        assert t[2:].sum().item() == pytest.approx(1.0)

    def test_ace_upcard_is_last_slot(self):
        t = state_to_tensor(Hand([NINE, EIGHT]), ACE)
        assert t[11].item() == 1.0
        assert t[2:11].sum().item() == pytest.approx(0.0)

    def test_face_cards_map_to_ten_slot(self):
        base = state_to_tensor(Hand([NINE, EIGHT]), TEN)
        for upcard in (JACK, QUEEN, KING):
            assert torch.equal(state_to_tensor(Hand([NINE, EIGHT]), upcard), base)

    def test_player_total_normalized(self):
        t = state_to_tensor(Hand([TEN, TEN]), SIX)  # total 20
        assert t[0].item() == pytest.approx(20 / 21.0)

    def test_soft_flag_set(self):
        t = state_to_tensor(Hand([ACE, SIX]), TEN)  # soft 17
        assert t[1].item() == 1.0

    def test_soft_flag_unset(self):
        t = state_to_tensor(Hand([NINE, EIGHT]), TEN)  # hard 17
        assert t[1].item() == 0.0


# ---------------------------------------------------------------------------
# Shoe
# ---------------------------------------------------------------------------

class TestShoe:
    def test_initial_size(self):
        assert len(Shoe()._deck.cards) == 312  # 6 * 52

    def test_deal_reduces_count(self):
        shoe = Shoe()
        shoe.deal(4)
        assert len(shoe._deck.cards) == 308

    def test_reshuffle_at_cut_card(self):
        shoe = Shoe()
        shoe.deal(312 - CUT_CARD + 1)  # drain to just below threshold
        shoe.deal(1)                    # triggers reshuffle before dealing
        assert len(shoe._deck.cards) == 311  # fresh 312, then 1 dealt


# ---------------------------------------------------------------------------
# BlackjackEnv
# ---------------------------------------------------------------------------

class TestBlackjackEnv:
    def _setup(self, player_cards, dealer_cards, next_deal=None):
        """Build an env with preset hands, bypassing reset()."""
        env = BlackjackEnv()
        env.player_hand = Hand(player_cards)
        env.dealer_hand = Hand(dealer_cards)
        env.dealer_upcard = dealer_cards[0]
        if next_deal is not None:
            env.shoe.deal = lambda num=1: next_deal[:num]
        return env

    # reset() ------------------------------------------------------------------

    def test_reset_returns_valid_state(self):
        env = BlackjackEnv()
        for _ in range(200):
            state, skip = env.reset()
            if not skip:
                assert state.shape == (12,)
                return
        pytest.fail("200 consecutive skipped hands — likely a reset() bug")

    def test_reset_skips_dealer_blackjack(self):
        env = BlackjackEnv()
        env.shoe.deal = MagicMock(side_effect=[
            [TWO, FIVE],   # player hand (not a natural)
            [ACE, KING],   # dealer hand — natural, upcard=ACE triggers peek
        ])
        state, skip = env.reset()
        assert skip is True
        assert state is None

    def test_reset_skips_player_natural(self):
        env = BlackjackEnv()
        env.shoe.deal = MagicMock(side_effect=[
            [ACE, TEN],    # player natural
            [SIX, NINE],   # dealer — upcard=SIX, no peek needed
        ])
        state, skip = env.reset()
        assert skip is True
        assert state is None

    # step: HIT ----------------------------------------------------------------

    def test_hit_no_bust_returns_new_state(self):
        env = self._setup([TWO, TWO], [SIX, NINE], next_deal=[TWO])
        state, reward, done = env.step(BlackjackEnv.HIT)
        assert done is False
        assert reward == 0.0
        assert state is not None and state.shape == (12,)

    def test_hit_bust_ends_episode(self):
        env = self._setup([NINE, EIGHT], [SIX, TWO], next_deal=[NINE])
        state, reward, done = env.step(BlackjackEnv.HIT)
        assert done is True
        assert reward == -1.0
        assert state is None

    # step: STAND / dealer play-out --------------------------------------------

    def test_player_wins(self):
        env = self._setup([TEN, NINE], [TEN, EIGHT])
        _, reward, done = env.step(BlackjackEnv.STAND)
        assert done is True
        assert reward == 1.0

    def test_player_loses(self):
        env = self._setup([TEN, EIGHT], [TEN, NINE])
        _, reward, done = env.step(BlackjackEnv.STAND)
        assert done is True
        assert reward == -1.0

    def test_push(self):
        env = self._setup([TEN, NINE], [TEN, NINE])
        _, reward, done = env.step(BlackjackEnv.STAND)
        assert done is True
        assert reward == 0.0

    def test_dealer_busts(self):
        # Dealer 6+8=14, hits, draws 9 → 23
        env = self._setup([TEN, EIGHT], [SIX, EIGHT], next_deal=[NINE])
        _, reward, _ = env.step(BlackjackEnv.STAND)
        assert reward == 1.0

    def test_dealer_stands_on_soft_17(self):
        # Dealer A,6 = soft 17 — must NOT hit
        env = self._setup([TEN, EIGHT], [ACE, SIX])  # player 18 > dealer 17
        env.shoe.deal = MagicMock()
        _, reward, _ = env.step(BlackjackEnv.STAND)
        env.shoe.deal.assert_not_called()
        assert reward == 1.0

    def test_dealer_hits_on_hard_16(self):
        # Dealer 8+8=16, must hit; draws 2 → 18; player 19 wins
        env = self._setup([TEN, NINE], [EIGHT, EIGHT], next_deal=[TWO])
        _, reward, _ = env.step(BlackjackEnv.STAND)
        assert reward == 1.0
