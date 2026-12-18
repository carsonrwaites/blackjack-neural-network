"""Exact expected-value evaluation of hit/stand policies (no simulation noise).

Outcomes depend only on (player total, is_soft, dealer upcard), the same
inputs the network sees, so a policy can be scored exactly by recursing over
card draws instead of sampling hands. Matches the env's rules: dealer stands
on soft 17, and hands with a player natural or dealer blackjack are excluded
(the dealer's hole card is conditioned accordingly). Assumes an infinite deck
(each rank 1/13, ten-value 4/13).

Terms used below:
  p_hit(total, soft, up)  a policy's probability of hitting in a state
                          (0/1 for greedy policies, 0.5 for random)
  Q*(s, a)                EV of action a in s, then optimal play afterwards
  regret(s)               max_a Q*(s, a) - EV of the policy's action mix at s
  reach(s)                probability a hand passes through s under the policy
Sum over states of reach * regret equals the policy's exact gap to optimal
(performance-difference identity), so weighted regret ranks mistakes by what
they actually cost per hand.

Usage:
    python scripts/exact_eval.py                       # every featured checkpoint (models/*.pt)
    python scripts/exact_eval.py models/qnet_h4.pt     # specific checkpoints
    python scripts/exact_eval.py --detail models/qnet_h4.pt [--top 15]
    python scripts/exact_eval.py --which final         # final weights instead of best snapshot
    python scripts/exact_eval.py --csv out/            # also write CSVs
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import csv
from functools import lru_cache

import torch

from cardTools import Hand
from blackjack_env import state_to_tensor

# ---------------------------------------------------------------------------
# Cards and states
# ---------------------------------------------------------------------------

CARD_P   = {c: (4 / 13 if c == 10 else 1 / 13) for c in range(1, 11)}   # 1 = ace
UPCARDS  = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]          # same order as state_to_tensor's slots
EPSILON  = 0.05                                     # training's ε floor, for the ε-greedy column

STATES = ([(t, False, u) for u in UPCARDS for t in range(4, 22)] +
          [(t, True,  u) for u in UPCARDS for t in range(12, 22)])


def add_card(total, soft, card):
    """(best total, is_soft) after adding a card; same ace logic as _best_total_and_soft."""
    # A hard hand can still hold an ace counted as 1, but then its low count is
    # already >= 12 (else it would be soft), so that ace can never be promoted
    # again. Tracking (total, soft) is therefore enough.
    lo = (total - 10 if soft else total) + card
    if (soft or card == 1) and lo + 10 <= 21:
        return lo + 10, True
    return lo, False


def up_label(u):
    return 'A' if u == 1 else 'T' if u == 10 else str(u)


def state_label(total, soft, u):
    return f"{'soft' if soft else 'hard'} {total:2d} vs {up_label(u)}"


def synthetic_hand(total, soft):
    """A Hand with the given best total and softness (only its total/softness matter)."""
    r = lambda v: 'T' if v == 10 else 'A' if v == 1 else str(v)
    if soft:
        cards = ['A', 'A'] if total == 12 else ['A', '4', '6'] if total == 21 else ['A', r(total - 11)]
    elif total == 21:
        cards = ['T', '5', '6']
    else:
        c1 = max(2, total - 10)
        cards = [r(c1), r(total - c1)]
    return Hand([c + 'SB' for c in cards])


def upcard_str(u):
    return up_label(u) + 'SB'


def start_distribution():
    """{state: weight} over two-card starts the env keeps (no player natural, no dealer BJ)."""
    dist = {}
    for u in UPCARDS:
        p_bj = CARD_P[10] if u == 1 else CARD_P[1] if u == 10 else 0.0
        pu = CARD_P[u] * (1 - p_bj)
        for a in CARD_P:
            for b in CARD_P:
                if {a, b} == {1, 10}:
                    continue
                t, s = add_card(*add_card(0, False, a), b)
                dist[(t, s, u)] = dist.get((t, s, u), 0.0) + pu * CARD_P[a] * CARD_P[b]
    z = sum(dist.values())
    return {k: v / z for k, v in dist.items()}


# ---------------------------------------------------------------------------
# Dealer
# ---------------------------------------------------------------------------

@lru_cache(None)
def _dealer_from(total, soft):
    if total >= 17:
        return {min(total, 22): 1.0}                # 22 = bust
    out = {}
    for c, p in CARD_P.items():
        for k, v in _dealer_from(*add_card(total, soft, c)).items():
            out[k] = out.get(k, 0.0) + p * v
    return out


@lru_cache(None)
def dealer_final_dist(u):
    """{final total (22 = bust): prob} for upcard u, conditioned on no dealer blackjack."""
    start = add_card(0, False, u)
    out, z = {}, 0.0
    for c, p in CARD_P.items():
        if (u == 1 and c == 10) or (u == 10 and c == 1):
            continue
        z += p
        for k, v in _dealer_from(*add_card(*start, c)).items():
            out[k] = out.get(k, 0.0) + p * v
    return {k: v / z for k, v in out.items()}


@lru_cache(None)
def stand_ev(total, u):
    return sum(p * (1 if (k == 22 or total > k) else 0 if total == k else -1)
               for k, p in dealer_final_dist(u).items())


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

def _hit_ev(total, soft, u, value):
    ev = 0.0
    for c, p in CARD_P.items():
        t, s = add_card(total, soft, c)
        ev += p * (-1.0 if t > 21 else value(t, s, u))
    return ev


@lru_cache(None)
def optimal_value(total, soft, u):
    return max(stand_ev(total, u), _hit_ev(total, soft, u, optimal_value))


def optimal_q(total, soft, u):
    """(Q*(stand), Q*(hit)) for a state."""
    return stand_ev(total, u), _hit_ev(total, soft, u, optimal_value)


def policy_values(p_hit):
    """{state: EV under the policy} for every state."""
    memo = {}
    def V(t, s, u):
        k = (t, s, u)
        if k not in memo:
            h = p_hit[k]
            memo[k] = (1 - h) * stand_ev(t, u) + (h * _hit_ev(t, s, u, V) if h else 0.0)
        return memo[k]
    for k in STATES:
        V(*k)
    return memo


def reach_probs(p_hit):
    """{state: probability a kept hand passes through it} under the policy."""
    reach = {k: 0.0 for k in STATES}
    for k, w in start_distribution().items():
        reach[k] += w
    # Every hit raises the hand's low count (aces as 1), so that order is topological.
    for t, s, u in sorted(STATES, key=lambda k: k[0] - 10 * k[1]):
        flow = reach[(t, s, u)] * p_hit[(t, s, u)]
        if flow:
            for c, p in CARD_P.items():
                t2, s2 = add_card(t, s, c)
                if t2 <= 21:
                    reach[(t2, s2, u)] += flow * p
    return reach


def expected_value(p_hit):
    V = policy_values(p_hit)
    return sum(w * V[k] for k, w in start_distribution().items())


# ---------------------------------------------------------------------------
# Policies → p_hit tables
# ---------------------------------------------------------------------------

def from_policy(policy_fn):
    """Table from any benchmark-style policy(hand, dealer_upcard) -> 0/1."""
    return {(t, s, u): float(policy_fn(synthetic_hand(t, s), upcard_str(u)))
            for t, s, u in STATES}


_STATE_TENSORS = None


def state_tensors():
    """(len(STATES), INPUT_SIZE) network inputs for STATES, in order (built once)."""
    global _STATE_TENSORS
    if _STATE_TENSORS is None:
        _STATE_TENSORS = torch.stack([state_to_tensor(synthetic_hand(t, s), upcard_str(u))
                                      for t, s, u in STATES])
    return _STATE_TENSORS


def net_q_values(net):
    """{state: (Q_net(stand), Q_net(hit))} from the network's own estimates."""
    net.eval()
    x = state_tensors()
    with torch.no_grad():
        out = net(x)
    return {k: (out[i, 0].item(), out[i, 1].item()) for i, k in enumerate(STATES)}


def from_net(net, epsilon=0.0):
    """Greedy (epsilon=0) or ε-greedy table for a Q-network."""
    q = net_q_values(net)
    return {k: (1 - epsilon) * float(hit > stand) + epsilon / 2 for k, (stand, hit) in q.items()}


def optimal_table():
    return {k: float(optimal_q(*k)[1] > optimal_q(*k)[0]) for k in STATES}


RANDOM_TABLE = {k: 0.5 for k in STATES}


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def state_report(p_hit, net=None, basic=None):
    """Per-state rows: action, optimal action, true Q*, regret, reach, weighted regret."""
    reach = reach_probs(p_hit)
    opt   = optimal_table()
    netq  = net_q_values(net) if net is not None else None
    rows = []
    for k in STATES:
        qs, qh = optimal_q(*k)
        h = p_hit[k]
        regret = max(qs, qh) - ((1 - h) * qs + h * qh)
        row = {'state': state_label(*k), 'total': k[0], 'soft': k[1], 'upcard': up_label(k[2]),
               'p_hit': h, 'optimal': 'HIT' if opt[k] else 'STAND',
               'q_stand': qs, 'q_hit': qh, 'true_hit_adv': qh - qs,
               'regret': regret, 'reach': reach[k], 'weighted_regret': reach[k] * regret}
        if basic is not None:
            row['basic'] = 'HIT' if basic[k] else 'STAND'
        if netq is not None:
            row['net_hit_adv'] = netq[k][1] - netq[k][0]
        rows.append(row)
    return rows


def score(p_hit):
    """Summary for one policy table."""
    rows = state_report(p_hit)
    opt_ev = expected_value(optimal_table())
    ev = expected_value(p_hit)
    mistakes = [r for r in rows if r['reach'] > 0 and r['regret'] > 1e-12]
    worst = max(mistakes, key=lambda r: r['weighted_regret'], default=None)
    return {'ev': ev, 'gap': opt_ev - ev, 'mistakes': len(mistakes),
            'worst': worst['state'] if worst else '-',
            'worst_cost': worst['weighted_regret'] if worst else 0.0}


def _load(path, which='best'):
    """(net, row name). The name notes which snapshot was scored when it isn't the final one."""
    from model import load_checkpoint
    net, ck = load_checkpoint(path, which)
    name = Path(path).stem
    if isinstance(which, int):
        name += f" @{which // 1000}k"
    elif which == 'best' and 'best_episode' in ck:
        name += f" @{ck['best_episode'] // 1000}k"
    return net, name


def scoring_table(checkpoints, epsilon=EPSILON, which='best'):
    from benchmark import basic_strategy_policy
    rows = [('optimal (exact)', score(optimal_table()), None),
            ('basic strategy', score(from_policy(basic_strategy_policy)), None),
            ('random', score(RANDOM_TABLE), None)]
    for path in checkpoints:
        net, name = _load(path, which)
        rows.append((name, score(from_net(net)), expected_value(from_net(net, epsilon))))
    return rows


def _print_scoring(rows, epsilon):
    print(f"{'policy':<22}{'EV':>9}{'gap':>9}{f'eps={epsilon} EV':>13}{'mistakes':>10}   "
          f"biggest mistake (cost/hand)")
    for name, s, eps_ev in rows:
        eps = f"{eps_ev:+.4f}" if eps_ev is not None else ''
        worst = f"{s['worst']} ({s['worst_cost']:.5f})" if s['mistakes'] else '-'
        print(f"{name:<22}{s['ev']:+9.4f}{s['gap']:9.5f}{eps:>13}{s['mistakes']:>10}   {worst}")


def _print_detail(path, top, which='best'):
    from benchmark import basic_strategy_policy
    net, name = _load(path, which)
    rows = state_report(from_net(net), net=net, basic=from_policy(basic_strategy_policy))
    rows.sort(key=lambda r: -r['weighted_regret'])
    print(f"\n{Path(path).stem}: top {top} states by cost (weighted regret)")
    print(f"{'state':<16}{'model':>7}{'basic':>7}{'optimal':>9}{'true adv':>10}{'net adv':>9}"
          f"{'regret':>9}{'reach':>9}{'cost':>10}")
    for r in rows[:top]:
        model = 'HIT' if r['p_hit'] > 0.5 else 'STAND'
        print(f"{r['state']:<16}{model:>7}{r['basic']:>7}{r['optimal']:>9}{r['true_hit_adv']:+10.4f}"
              f"{r['net_hit_adv']:+9.4f}{r['regret']:9.4f}{r['reach']:9.4f}{r['weighted_regret']:10.5f}")
    return rows


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Exact EV scoring of hit/stand policies.')
    ap.add_argument('checkpoints', nargs='*', help='checkpoints to score (default: models/*.pt)')
    ap.add_argument('--detail', metavar='CKPT', action='append', default=[],
                    help='print the per-state table for a checkpoint (repeatable)')
    ap.add_argument('--top', type=int, default=15, help='rows in each --detail table')
    ap.add_argument('--epsilon', type=float, default=EPSILON, help='epsilon for the epsilon-greedy EV column')
    ap.add_argument('--which', default='best', choices=['best', 'final'],
                    help="weights to score: 'best' snapshot (default; old checkpoints "
                         "without snapshots use their final weights) or 'final'")
    ap.add_argument('--csv', metavar='DIR', help='also write scores.csv and per-state CSVs here')
    a = ap.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    ckpts = a.checkpoints or sorted(str(p) for p in (root / 'models').glob('*.pt'))
    rows = scoring_table(ckpts, a.epsilon, a.which)
    _print_scoring(rows, a.epsilon)

    details = {path: _print_detail(path, a.top, a.which) for path in a.detail}

    if a.csv:
        out = Path(a.csv)
        _write_csv(out / 'scores.csv',
                   [{'policy': n, **s, 'eps_greedy_ev': e} for n, s, e in rows])
        for path, d in details.items():
            _write_csv(out / f'{Path(path).stem}_states.csv', d)
        print(f"\nCSVs written to {out}")


if __name__ == '__main__':
    main()
