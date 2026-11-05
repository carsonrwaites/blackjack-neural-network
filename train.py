import argparse
import random
from collections import deque

import torch
import torch.nn.functional as F

from blackjack_env import BlackjackEnv
from model import QNetwork

# --- Hyperparameters (defaults; the main ones are command-line flags) --------
HIDDEN_SIZE        = 8         # --hidden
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


def run_training(make_net, desc, save_path, extra, seed=None, gamma=None,
                 eps_end=None, lr_end=None, episodes=None):
    """Shared DQN loop for train.py and train_deep.py.

    make_net() builds a fresh network; `extra` holds the architecture keys
    for the checkpoint. Every EVAL_FREQ episodes the greedy policy is scored
    exactly and its weights are snapshotted; the best snapshot is kept.
    """
    # Read module globals at call time so tests can patch them.
    gamma    = GAMMA if gamma is None else gamma
    eps_end  = EPS_END if eps_end is None else eps_end
    lr_end   = LR_END if lr_end is None else lr_end
    episodes = NUM_EPISODES if episodes is None else episodes
    seed     = seed_everything(seed)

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
          'snapshots': snapshots, **extra}
    if best is not None:
        ck.update(best_ev=best[0], best_episode=best[1], best_state_dict=best[2])
    torch.save(ck, save_path)

    best_desc = (f"best greedy EV {best[0]:+.4f} at ep {best[1]:,}; " if best else "")
    print(f"\nDone. {skipped:,} hands skipped (dealer BJ / player natural). "
          f"Final greedy EV {ck['final_ev']:+.4f}; {best_desc}saved -> {save_path}")
    return policy_net


def train(hidden_size=None, seed=None, gamma=None, save_path=None,
          eps_end=None, lr_end=None, episodes=None):
    hidden_size = HIDDEN_SIZE if hidden_size is None else hidden_size
    save_path   = save_path or SAVE_PATH or f'models/qnet_h{hidden_size}.pt'
    return run_training(lambda: QNetwork(hidden_size), f"hidden={hidden_size}",
                        save_path, {'hidden_size': hidden_size}, seed=seed,
                        gamma=gamma, eps_end=eps_end, lr_end=lr_end, episodes=episodes)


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
    add_common_args(ap)
    ap.add_argument('--out', default=None, help='checkpoint path (default models/qnet_h{hidden}.pt)')
    return ap.parse_args(argv)


if __name__ == '__main__':
    a = parse_args()
    train(hidden_size=a.hidden, seed=a.seed, gamma=a.gamma, save_path=a.out,
          eps_end=a.eps_end, lr_end=a.lr_end, episodes=a.episodes)
