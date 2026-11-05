"""Baseline policies and evaluation harness.

Run directly to print empirical baselines:
    python scripts/benchmark.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import math
import random
import torch
from blackjack_env import BlackjackEnv, _best_total_and_soft

STAND = 0
HIT   = 1


# ---------------------------------------------------------------------------
# Policies — all share the interface: policy(hand, dealer_upcard) -> action
# ---------------------------------------------------------------------------

def random_policy(hand, dealer_upcard):
    return random.randint(0, 1)


def basic_strategy_policy(hand, dealer_upcard):
    """Hit/stand-only basic strategy for a 6-deck shoe, dealer stands on soft 17."""
    total, is_soft = _best_total_and_soft(hand)

    rank = dealer_upcard[0]
    if rank in ('J', 'Q', 'K'):
        rank = 'T'
    d = {'2':2,'3':3,'4':4,'5':5,'6':6,'7':7,'8':8,'9':9,'T':10,'A':11}[rank]

    if is_soft:
        if total >= 19:          return STAND
        if total == 18:          return STAND if d <= 8 else HIT
        return HIT               # soft 17 and below: always hit

    # Hard totals
    if total >= 17:              return STAND
    if total >= 13:              return STAND if d <= 6 else HIT
    if total == 12:              return STAND if 4 <= d <= 6 else HIT
    return HIT                   # 11 and below: always hit


def model_policy(net):
    """Wrap a trained QNetwork as a policy function."""
    from blackjack_env import state_to_tensor
    net.eval()
    def policy(hand, dealer_upcard):
        state = state_to_tensor(hand, dealer_upcard)
        with torch.no_grad():
            return net(state.unsqueeze(0)).argmax().item()
    return policy


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(policy_fn, n_hands=100_000):
    """Run policy_fn for n_hands and return win/push/loss rates and net.

    Skipped hands (dealer BJ, player natural) are not counted toward n_hands,
    matching the training loop's accounting.
    """
    env     = BlackjackEnv()
    results = []
    played  = 0

    while played < n_hands:
        _, skip = env.reset()
        if skip:
            continue

        done   = False
        reward = 0.0
        while not done:
            action = policy_fn(env.player_hand, env.dealer_upcard)
            _, reward, done = env.step(action)

        results.append(reward)
        played += 1

    wins   = results.count( 1.0) / n_hands
    pushes = results.count( 0.0) / n_hands
    losses = results.count(-1.0) / n_hands
    return {'wins': wins, 'pushes': pushes, 'losses': losses, 'net': wins - losses}


def net_rate_ci(stats, n_hands, z=1.96):
    """Std/SE/CI on `stats['net']` from an `evaluate()` result.

    Reward per hand is in {-1, 0, +1}, so Var(X) = P(win) + P(loss) - net**2.
    The net rate over n_hands is a sample mean, so its standard error is
    std / sqrt(n_hands); z=1.96 gives a 95% CI.
    """
    variance = stats['wins'] + stats['losses'] - stats['net'] ** 2
    std      = math.sqrt(variance)
    se       = std / math.sqrt(n_hands)
    return {'std': std, 'se': se,
             'ci_low': stats['net'] - z * se, 'ci_high': stats['net'] + z * se}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    N = 200_000
    print(f"Evaluating over {N:,} hands each...\n")

    for label, policy in [('Random (50/50)', random_policy),
                           ('Basic strategy', basic_strategy_policy)]:
        r  = evaluate(policy, n_hands=N)
        ci = net_rate_ci(r, N)
        print(f"{label}")
        print(f"  W {r['wins']:.3f}  P {r['pushes']:.3f}  L {r['losses']:.3f}  "
              f"net={r['net']:+.4f}  95% CI [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]\n")
