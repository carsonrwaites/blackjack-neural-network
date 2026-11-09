import argparse
import random
from collections import deque

import torch
import torch.nn.functional as F

from blackjack_env import BlackjackEnv
from model import QNetwork

# --- Hyperparameters (defaults; the main ones are command-line flags) --------
HIDDEN_SIZE        = 8         # --hidden
BLIND_UNITS        = 0         # --blind-units: first K hidden units ignore the dealer upcard
REVIVE             = False     # --revive: re-initialize dead hidden units during training
REVIVE_FREQ        = None      # --revive-freq: episodes between dead-unit checks; None = EVAL_FREQ
BIAS_INIT          = None      # --bias-init: constant first-layer bias at init; None = torch default
LR                 = 1e-3
LR_END             = None      # --lr-end: decay linearly LR -> LR_END over the run; None = constant
GAMMA              = 0.99      # --gamma
EPS_START          = 1.0
EPS_END            = 0.05      # --eps-end
EPS_DECAY_EPISODES = 100_000   # linear decay to EPS_END, which then holds for the rest of training
BUFFER_SIZE        = 10_000
BATCH_SIZE         = 64
TARGET_UPDATE_FREQ = 1_000     # steps between target-net syncs
NUM_EPISODES       = 200_000   # --episodes
LOG_FREQ           = 10_000    # episodes between progress prints
EVAL_FREQ          = 5_000     # episodes between exact greedy scoring + weight snapshots
SAVE_PATH          = None      # None → models/qnet_h{hidden}.pt; override with --out
# -----------------------------------------------------------------------------


def _update(policy_net, target_net, optimizer, buffer, gamma=None):
    if gamma is None:
        gamma = GAMMA
    batch = random.sample(buffer, BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)

    states  = torch.stack(states)
    actions = torch.tensor(actions, dtype=torch.long)
    rewards = torch.tensor(rewards, dtype=torch.float32)
    dones   = torch.tensor(dones,   dtype=torch.bool)

    # Q(s, a) for the action that was taken
    q_current = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    # Bellman targets: r for terminal, r + γ·max_a' Q_target(s', a') otherwise
    targets = rewards.clone()
    non_terminal = ~dones
    if non_terminal.any():
        nt_next = torch.stack([s for s, d in zip(next_states, dones) if not d])
        with torch.no_grad():
            targets[non_terminal] += gamma * target_net(nt_next).max(dim=1).values

    loss = F.mse_loss(q_current, targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def seed_everything(seed=None):
    """Seed Python's and torch's RNGs (the shoe shuffles with `random`).

    With seed=None a fresh seed is drawn, so every run is still reproducible
    from the seed stored in its checkpoint. Returns the seed used.
    """
    if seed is None:
        seed = random.SystemRandom().randrange(2**31)
    random.seed(seed)
    torch.manual_seed(seed)
    return seed


def greedy_ev(net):
    """Exact (infinite-deck) EV of the net's greedy policy; ~6 ms."""
    from scripts.exact_eval import expected_value, from_net
    return expected_value(from_net(net))


def _clone_state(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def dead_units(net):
    """Indices of first-layer units inactive (ReLU input <= 0) on every reachable state."""
    from scripts.exact_eval import state_tensors
    with torch.no_grad():
        active = (net.net[0](state_tensors()) > 0).any(dim=0)
    return [i for i, a in enumerate(active.tolist()) if not a]


def revive_dead_units(net, optimizer, bias_init=None, tries=20):
    """Re-initialize each dead unit of a single-layer QNetwork in place.

    The unit gets fresh incoming weights (nn.Linear's default range; dealer
    weights stay zero for a dealer-blind unit) and a bias of `bias_init`, or a
    random one if None. Draws are retried until the unit is active on some
    reachable state. Its outgoing weights are zeroed, so the net's Q-values are
    unchanged at the moment of revival (the unit was outputting 0 anyway), and
    Adam's moment estimates for all touched entries are reset. Returns the
    revived unit indices.
    """
    from scripts.exact_eval import state_tensors
    layer1, layer2 = net.net[0], net.net[2]
    bound = 1.0 / layer1.in_features ** 0.5
    x = state_tensors()
    revived = []
    for i in dead_units(net):
        with torch.no_grad():
            for _ in range(tries):
                layer1.weight[i].uniform_(-bound, bound)
                if net.dealer_mask is not None:
                    layer1.weight[i] *= net.dealer_mask[i]
                if bias_init is None:
                    layer1.bias[i].uniform_(-bound, bound)
                else:
                    layer1.bias[i] = bias_init
                if (x @ layer1.weight[i] + layer1.bias[i] > 0).any():
                    break
            layer2.weight[:, i] = 0.0
            for p, idx in ((layer1.weight, i), (layer1.bias, i), (layer2.weight, (slice(None), i))):
                for buf in ('exp_avg', 'exp_avg_sq'):
                    if buf in optimizer.state.get(p, {}):
                        optimizer.state[p][buf][idx] = 0.0
        revived.append(i)
    return revived


def run_training(make_net, desc, save_path, extra, seed=None, gamma=None,
                 eps_end=None, lr_end=None, episodes=None, revive=False, bias_init=None,
                 revive_freq=None):
    """Shared DQN loop for train.py and train_deep.py.

    make_net() builds a fresh network; `extra` holds the architecture keys
    for the checkpoint. Every EVAL_FREQ episodes the greedy policy is scored
    exactly and its weights are snapshotted; the best snapshot is kept.
    With revive=True (single-layer nets only), dead hidden units are
    re-initialized every `revive_freq` episodes (default EVAL_FREQ); when that
    coincides with a scoring check, revival comes first.
    """
    # Read module globals at call time so tests can patch them.
    gamma    = GAMMA if gamma is None else gamma
    eps_end  = EPS_END if eps_end is None else eps_end
    lr_end   = LR_END if lr_end is None else lr_end
    episodes = NUM_EPISODES if episodes is None else episodes
    seed     = seed_everything(seed)
    revive_freq = (REVIVE_FREQ or EVAL_FREQ) if revive_freq is None else revive_freq

    env        = BlackjackEnv()
    policy_net = make_net()
    target_net = make_net()
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=LR)
    buffer    = deque(maxlen=BUFFER_SIZE)

    steps          = 0
    log_rewards    = []
    history        = []   # [(episode, net)] per log window, exploration included
    greedy_history = []   # [(episode, exact greedy EV)] every EVAL_FREQ
    snapshots      = []   # [(episode, state_dict)] every EVAL_FREQ
    best           = None # (ev, episode, state_dict)
    skipped        = 0
    revivals       = []   # [(episode, [unit indices])]

    lr_desc = f"{LR}" if lr_end is None else f"{LR}->{lr_end}"
    print(f"Training for {episodes:,} episodes  "
          f"({desc}, lr={lr_desc}, gamma={gamma}, eps_end={eps_end}, seed={seed})")

    for episode in range(1, episodes + 1):
        eps = max(eps_end,
                  EPS_START - (EPS_START - eps_end) * episode / EPS_DECAY_EPISODES)
        if lr_end is not None:
            for g in optimizer.param_groups:
                g['lr'] = LR + (lr_end - LR) * episode / episodes

        state, skip = env.reset()
        if skip:
            skipped += 1
        else:
            done = False
            while not done:
                if random.random() < eps:
                    action = random.randint(0, 1)
                else:
                    with torch.no_grad():
                        action = policy_net(state.unsqueeze(0)).argmax().item()

                next_state, reward, done = env.step(action)
                buffer.append((state, action, reward, next_state, done))

                if next_state is not None:
                    state = next_state

                steps += 1

                if steps % TARGET_UPDATE_FREQ == 0:
                    target_net.load_state_dict(policy_net.state_dict())

                if len(buffer) >= BATCH_SIZE:
                    _update(policy_net, target_net, optimizer, buffer, gamma)

            log_rewards.append(reward)

        # Periodic work runs on skipped episodes too, so no checkpoint is missed.
        if revive and episode % revive_freq == 0:
            units = revive_dead_units(policy_net, optimizer, bias_init)
            if units:
                revivals.append((episode, units))
        if episode % EVAL_FREQ == 0:
            ev = greedy_ev(policy_net)
            policy_net.train()
            greedy_history.append((episode, ev))
            snapshots.append((episode, _clone_state(policy_net)))
            if best is None or ev > best[0]:
                best = (ev, episode, snapshots[-1][1])

        if episode % LOG_FREQ == 0 and log_rewards:
            total  = len(log_rewards)
            wins   = log_rewards.count( 1.0) / total
            pushes = log_rewards.count( 0.0) / total
            losses = log_rewards.count(-1.0) / total
            net_val = wins - losses
            history.append((episode, net_val))
            greedy = f" | greedy EV {greedy_history[-1][1]:+.4f}" if greedy_history else ""
            print(f"ep {episode:>7,} | eps={eps:.3f} | "
                  f"W {wins:.3f}  P {pushes:.3f}  L {losses:.3f}  "
                  f"(net={net_val:+.3f}){greedy}")
            log_rewards.clear()

    ck = {'state_dict': _clone_state(policy_net),
          'final_ev': greedy_ev(policy_net),
          'seed': seed, 'gamma': gamma, 'eps_end': eps_end,
          'lr': LR, 'lr_end': lr_end, 'episodes': episodes,
          'history': history, 'greedy_history': greedy_history,
          'snapshots': snapshots, 'revive': revive, 'bias_init': bias_init,
          'revive_freq': revive_freq if revive else None,
          'revivals': revivals, **extra}
    if best is not None:
        ck.update(best_ev=best[0], best_episode=best[1], best_state_dict=best[2])
    torch.save(ck, save_path)

    best_desc = (f"best greedy EV {best[0]:+.4f} at ep {best[1]:,}; " if best else "")
    if revive:
        best_desc += f"{sum(len(u) for _, u in revivals)} unit revival(s); "
    print(f"\nDone. {skipped:,} hands skipped (dealer BJ / player natural). "
          f"Final greedy EV {ck['final_ev']:+.4f}; {best_desc}saved -> {save_path}")
    return policy_net


def train(hidden_size=None, seed=None, gamma=None, save_path=None,
          eps_end=None, lr_end=None, episodes=None, blind_units=None,
          revive=None, bias_init=None, revive_freq=None):
    hidden_size = HIDDEN_SIZE if hidden_size is None else hidden_size
    blind_units = BLIND_UNITS if blind_units is None else blind_units
    revive      = REVIVE if revive is None else revive
    bias_init   = BIAS_INIT if bias_init is None else bias_init
    QNetwork(hidden_size, blind_units)   # validate before training starts
    save_path   = save_path or SAVE_PATH or f'models/qnet_h{hidden_size}.pt'
    desc = f"hidden={hidden_size}" + (f", blind_units={blind_units}" if blind_units else "")
    desc += (", revive" + (f" every {revive_freq:,}" if revive_freq else "")) if revive else ""
    desc += f", bias_init={bias_init}" if bias_init is not None else ""

    def make_net():
        net = QNetwork(hidden_size, blind_units)
        if bias_init is not None:
            torch.nn.init.constant_(net.net[0].bias, bias_init)
        return net

    return run_training(make_net, desc, save_path,
                        {'hidden_size': hidden_size, 'blind_units': blind_units}, seed=seed,
                        gamma=gamma, eps_end=eps_end, lr_end=lr_end, episodes=episodes,
                        revive=revive, bias_init=bias_init, revive_freq=revive_freq)


def add_common_args(ap):
    ap.add_argument('--seed', type=int, default=None, help='RNG seed (default: random, stored in checkpoint)')
    ap.add_argument('--gamma', type=float, default=GAMMA, help=f'discount factor (default {GAMMA})')
    ap.add_argument('--eps-end', type=float, default=EPS_END,
                    help=f'exploration floor reached at episode {EPS_DECAY_EPISODES:,} (default {EPS_END})')
    ap.add_argument('--lr-end', type=float, default=LR_END,
                    help=f'decay the learning rate linearly from {LR} to this over the run (default: constant)')
    ap.add_argument('--episodes', type=int, default=NUM_EPISODES, help=f'training episodes (default {NUM_EPISODES:,})')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Train a single-hidden-layer blackjack DQN.')
    ap.add_argument('--hidden', type=int, default=HIDDEN_SIZE, help=f'hidden units (default {HIDDEN_SIZE})')
    ap.add_argument('--blind-units', type=int, default=BLIND_UNITS,
                    help='make the first K hidden units dealer-blind (no dealer-upcard weights), '
                         f'so they read as rules about your own total (default {BLIND_UNITS} = off)')
    ap.add_argument('--revive', action='store_true',
                    help='re-initialize hidden units that are dead on every reachable state, '
                         f'checked every {EVAL_FREQ:,} episodes (default off)')
    ap.add_argument('--revive-freq', type=int, default=REVIVE_FREQ,
                    help=f'episodes between dead-unit checks with --revive (default {EVAL_FREQ:,}); '
                         'units tend to die early, so a smaller value revives them sooner')
    ap.add_argument('--bias-init', type=float, default=BIAS_INIT,
                    help='constant first-layer bias at init, e.g. 0.1 so units start active; '
                         'also the bias given to revived units (default: random, as torch does)')
    add_common_args(ap)
    ap.add_argument('--out', default=None, help='checkpoint path (default models/qnet_h{hidden}.pt)')
    return ap.parse_args(argv)


if __name__ == '__main__':
    a = parse_args()
    train(hidden_size=a.hidden, seed=a.seed, gamma=a.gamma, save_path=a.out,
          eps_end=a.eps_end, lr_end=a.lr_end, episodes=a.episodes, blind_units=a.blind_units,
          revive=a.revive, bias_init=a.bias_init, revive_freq=a.revive_freq)
