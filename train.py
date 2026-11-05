import argparse
import random
from collections import deque

import torch
import torch.nn.functional as F

from blackjack_env import BlackjackEnv
from model import QNetwork

# --- Hyperparameters ---------------------------------------------------------
HIDDEN_SIZE        = 8         # default; override with --hidden
LR                 = 1e-3
GAMMA              = 0.99
EPS_START          = 1.0
EPS_END            = 0.05
EPS_DECAY_EPISODES = 100_000   # linear decay to EPS_END, which then holds for the rest of training
BUFFER_SIZE        = 10_000
BATCH_SIZE         = 64
TARGET_UPDATE_FREQ = 1_000     # steps between target-net syncs
NUM_EPISODES       = 200_000
LOG_FREQ           = 10_000    # episodes between progress prints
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


def train(hidden_size=None, seed=None, gamma=None, save_path=None):
    hidden_size = HIDDEN_SIZE if hidden_size is None else hidden_size
    gamma       = GAMMA if gamma is None else gamma
    save_path   = save_path or SAVE_PATH or f'models/qnet_h{hidden_size}.pt'
    seed        = seed_everything(seed)

    env        = BlackjackEnv()
    policy_net = QNetwork(hidden_size)
    target_net = QNetwork(hidden_size)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=LR)
    buffer    = deque(maxlen=BUFFER_SIZE)

    steps          = 0
    log_rewards    = []
    history        = []   # [(episode, net), ...] — one entry per log window
    skipped        = 0

    print(f"Training for {NUM_EPISODES:,} episodes  "
          f"(hidden={hidden_size}, lr={LR}, γ={gamma}, seed={seed})")

    for episode in range(1, NUM_EPISODES + 1):
        eps = max(EPS_END,
                  EPS_START - (EPS_START - EPS_END) * episode / EPS_DECAY_EPISODES)

        state, skip = env.reset()
        if skip:
            skipped += 1
            continue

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

        if episode % LOG_FREQ == 0:
            total  = len(log_rewards)
            wins   = log_rewards.count( 1.0) / total
            pushes = log_rewards.count( 0.0) / total
            losses = log_rewards.count(-1.0) / total
            net_val = wins - losses
            history.append((episode, net_val))
            print(f"ep {episode:>7,} | ε={eps:.3f} | "
                  f"W {wins:.3f}  P {pushes:.3f}  L {losses:.3f}  "
                  f"(net={net_val:+.3f})")
            log_rewards.clear()

    torch.save({'state_dict': policy_net.state_dict(),
                'hidden_size': hidden_size,
                'seed': seed,
                'gamma': gamma,
                'history': history},
               save_path)
    print(f"\nDone. {skipped:,} hands skipped (dealer BJ / player natural). "
          f"Model saved → {save_path}")
    return policy_net


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Train a single-hidden-layer blackjack DQN.')
    ap.add_argument('--hidden', type=int, default=HIDDEN_SIZE, help=f'hidden units (default {HIDDEN_SIZE})')
    ap.add_argument('--seed', type=int, default=None, help='RNG seed (default: random, stored in checkpoint)')
    ap.add_argument('--gamma', type=float, default=GAMMA, help=f'discount factor (default {GAMMA})')
    ap.add_argument('--out', default=None, help='checkpoint path (default models/qnet_h{hidden}.pt)')
    return ap.parse_args(argv)


if __name__ == '__main__':
    a = parse_args()
    train(hidden_size=a.hidden, seed=a.seed, gamma=a.gamma, save_path=a.out)
