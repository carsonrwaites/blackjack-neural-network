import argparse
import random
from collections import deque

import torch
import torch.nn.functional as F

from blackjack_env import BlackjackEnv
from model import DeepQNetwork
from train import _update, seed_everything

# --- Hyperparameters ---------------------------------------------------------
HIDDEN_SIZES       = (16, 16, 8)  # default; override with --hidden 16 16 8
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
SAVE_PATH          = None      # None → models/qnet_deep_{a-b-c}.pt; override with --out
# -----------------------------------------------------------------------------


def train(hidden_sizes=None, seed=None, gamma=None, save_path=None):
    hidden_sizes = tuple(HIDDEN_SIZES if hidden_sizes is None else hidden_sizes)
    gamma        = GAMMA if gamma is None else gamma
    save_path    = (save_path or SAVE_PATH
                    or f"models/qnet_deep_{'-'.join(map(str, hidden_sizes))}.pt")
    seed         = seed_everything(seed)

    env        = BlackjackEnv()
    policy_net = DeepQNetwork(hidden_sizes)
    target_net = DeepQNetwork(hidden_sizes)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=LR)
    buffer    = deque(maxlen=BUFFER_SIZE)

    steps          = 0
    log_rewards    = []
    history        = []   # [(episode, net), ...] — one entry per log window
    skipped        = 0

    print(f"Training for {NUM_EPISODES:,} episodes  "
          f"(hidden={hidden_sizes}, lr={LR}, γ={gamma}, seed={seed})")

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
                'arch': 'deep',
                'hidden_sizes': hidden_sizes,
                'seed': seed,
                'gamma': gamma,
                'history': history},
               save_path)
    print(f"\nDone. {skipped:,} hands skipped (dealer BJ / player natural). "
          f"Model saved → {save_path}")
    return policy_net


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Train a multi-layer blackjack DQN.')
    ap.add_argument('--hidden', type=int, nargs='+', default=list(HIDDEN_SIZES),
                    help=f"hidden layer sizes (default {' '.join(map(str, HIDDEN_SIZES))})")
    ap.add_argument('--seed', type=int, default=None, help='RNG seed (default: random, stored in checkpoint)')
    ap.add_argument('--gamma', type=float, default=GAMMA, help=f'discount factor (default {GAMMA})')
    ap.add_argument('--out', default=None, help='checkpoint path (default models/qnet_deep_{a-b-c}.pt)')
    return ap.parse_args(argv)


if __name__ == '__main__':
    a = parse_args()
    train(hidden_sizes=a.hidden, seed=a.seed, gamma=a.gamma, save_path=a.out)
