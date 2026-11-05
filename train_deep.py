import random
from collections import deque

import torch
import torch.nn.functional as F

from blackjack_env import BlackjackEnv
from model import DeepQNetwork
from train import _update

# --- Hyperparameters ---------------------------------------------------------
HIDDEN_SIZES       = (16, 16, 8)
LR                 = 1e-3
GAMMA              = 0.99
EPS_START          = 1.0
EPS_END            = 0.05
EPS_DECAY_EPISODES = 100_000   # linear decay; pure exploitation from here on
BUFFER_SIZE        = 10_000
BATCH_SIZE         = 64
TARGET_UPDATE_FREQ = 1_000     # steps between target-net syncs
NUM_EPISODES       = 200_000
LOG_FREQ           = 10_000    # episodes between progress prints
SAVE_PATH          = f"models/qnet_deep_{'-'.join(map(str, HIDDEN_SIZES))}.pt"
# -----------------------------------------------------------------------------


def train():
    env        = BlackjackEnv()
    policy_net = DeepQNetwork(HIDDEN_SIZES)
    target_net = DeepQNetwork(HIDDEN_SIZES)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=LR)
    buffer    = deque(maxlen=BUFFER_SIZE)

    steps          = 0
    log_rewards    = []
    history        = []   # [(episode, net), ...] — one entry per log window
    skipped        = 0

    print(f"Training for {NUM_EPISODES:,} episodes  "
          f"(hidden={HIDDEN_SIZES}, lr={LR}, γ={GAMMA})")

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
                _update(policy_net, target_net, optimizer, buffer)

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
                'hidden_sizes': HIDDEN_SIZES,
                'history': history},
               SAVE_PATH)
    print(f"\nDone. {skipped:,} hands skipped (dealer BJ / player natural). "
          f"Model saved → {SAVE_PATH}")
    return policy_net


if __name__ == '__main__':
    train()
