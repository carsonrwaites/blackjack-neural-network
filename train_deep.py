import argparse

from model import DeepQNetwork
from train import run_training, add_common_args

# Everything except the architecture is shared with train.py (see its
# hyperparameter block); this file only builds a multi-layer network.
HIDDEN_SIZES = (16, 16, 8)  # default; override with --hidden 16 16 8
SAVE_PATH    = None         # None → models/qnet_deep_{a-b-c}.pt; override with --out


def train(hidden_sizes=None, seed=None, gamma=None, save_path=None,
          eps_end=None, lr_end=None, episodes=None):
    hidden_sizes = tuple(HIDDEN_SIZES if hidden_sizes is None else hidden_sizes)
    save_path    = (save_path or SAVE_PATH
                    or f"models/qnet_deep_{'-'.join(map(str, hidden_sizes))}.pt")
    return run_training(lambda: DeepQNetwork(hidden_sizes), f"hidden={hidden_sizes}",
                        save_path, {'arch': 'deep', 'hidden_sizes': hidden_sizes},
                        seed=seed, gamma=gamma, eps_end=eps_end, lr_end=lr_end,
                        episodes=episodes)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Train a multi-layer blackjack DQN.')
    ap.add_argument('--hidden', type=int, nargs='+', default=list(HIDDEN_SIZES),
                    help=f"hidden layer sizes (default {' '.join(map(str, HIDDEN_SIZES))})")
    add_common_args(ap)
    ap.add_argument('--out', default=None, help='checkpoint path (default models/qnet_deep_{a-b-c}.pt)')
    return ap.parse_args(argv)


if __name__ == '__main__':
    a = parse_args()
    train(hidden_sizes=a.hidden, seed=a.seed, gamma=a.gamma, save_path=a.out,
          eps_end=a.eps_end, lr_end=a.lr_end, episodes=a.episodes)
