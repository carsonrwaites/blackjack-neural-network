import torch
from cardTools import Deck, Hand, card_value


CUT_CARD = 52  # reshuffle shoe when fewer cards remain


class Shoe:
    def __init__(self):
        self._new_shoe()

    def _new_shoe(self):
        self._deck = Deck(num=6)
        self._deck.shuffle()

    def deal(self, num=1):
        if len(self._deck.cards) < CUT_CARD:
            self._new_shoe()
        return self._deck.deal_cards(num)


def _best_total_and_soft(hand):
    """Returns (best_legal_total, is_soft) for a blackjack hand.

    Promotes exactly one ace from 1→11 if it doesn't bust the hand.
    Handles multi-ace hands correctly (ace_hi=True would count all aces as 11).
    """
    lo = hand.hand_total(ace_hi=False)
    has_ace = any(c[0] == 'A' for c in hand.cards)
    if has_ace and lo + 10 <= 21:
        return lo + 10, True
    return lo, False


def state_to_tensor(hand, dealer_upcard):
    """Encodes game state as a 12-dim float tensor: [total_norm, is_soft, *dealer_one_hot].

    Shared between training (live hands) and analysis (strategy heatmap sweep).
    """
    total, is_soft = _best_total_and_soft(hand)

    rank = dealer_upcard[0]
    if rank in ('J', 'Q', 'K'):
        rank = 'T'
    slots = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'A']
    one_hot = [1.0 if rank == s else 0.0 for s in slots]

    return torch.tensor([total / 21.0, float(is_soft)] + one_hot, dtype=torch.float32)


def _is_natural(hand):
    if len(hand.cards) != 2:
        return False
    ranks = {c[0] for c in hand.cards}
    return 'A' in ranks and bool(ranks & {'T', 'J', 'Q', 'K'})


class BlackjackEnv:
    """Single-player blackjack environment (hit/stand only, 6-deck shoe).

    Usage:
        state, skip = env.reset()
        if skip: continue          # dealer BJ or player natural — no training example
        next_state, reward, done = env.step(action)  # action: 0=stand, 1=hit
        # next_state is None when done=True
    """

    STAND = 0
    HIT = 1

    def __init__(self):
        self.shoe = Shoe()
        self.player_hand = None
        self.dealer_hand = None
        self.dealer_upcard = None

    def reset(self):
        """Deal a new hand. Returns (state_tensor, skip).

        skip=True when no decision is needed (dealer blackjack or player natural).
        """
        self.player_hand = Hand(self.shoe.deal(2))
        dealer_cards = self.shoe.deal(2)
        self.dealer_upcard = dealer_cards[0]
        self.dealer_hand = Hand(dealer_cards)

        upcard_rank = self.dealer_upcard[0]
        if upcard_rank == 'A' or upcard_rank in ('T', 'J', 'Q', 'K'):
            if _is_natural(self.dealer_hand):
                return None, True

        if _is_natural(self.player_hand):
            return None, True

        return state_to_tensor(self.player_hand, self.dealer_upcard), False

    def step(self, action):
        """Apply action. Returns (next_state, reward, done)."""
        if action == self.HIT:
            self.player_hand.add_cards(self.shoe.deal(1))
            total, _ = _best_total_and_soft(self.player_hand)
            if total > 21:
                return None, -1.0, True
            return state_to_tensor(self.player_hand, self.dealer_upcard), 0.0, False

        return None, float(self._dealer_play()), True

    def _dealer_play(self):
        while True:
            total, _ = _best_total_and_soft(self.dealer_hand)
            if total >= 17:  # stands on soft 17
                break
            self.dealer_hand.add_cards(self.shoe.deal(1))

        dealer_total, _ = _best_total_and_soft(self.dealer_hand)
        player_total, _ = _best_total_and_soft(self.player_hand)

        if dealer_total > 21 or player_total > dealer_total:
            return 1
        if player_total == dealer_total:
            return 0
        return -1
