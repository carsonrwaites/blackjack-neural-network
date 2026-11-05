import torch.nn as nn

INPUT_SIZE = 12  # player_total_norm + is_soft + 10-dim dealer one-hot


class QNetwork(nn.Module):
    """Two-output Q-network: output[0]=Q(stand), output[1]=Q(hit).

    Action indices match BlackjackEnv.STAND=0 and BlackjackEnv.HIT=1,
    so argmax() over the output directly selects the greedy action.

    For the strategy heatmap, use output[1] - output[0] (hit advantage).
    For weight interpretation, the per-unit hit preference in the output
    layer is w_hit_i - w_stand_i.
    """

    def __init__(self, hidden_size=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_SIZE, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 2),
        )

    def forward(self, x):
        return self.net(x)


class DeepQNetwork(nn.Module):
    """Multi-hidden-layer Q-network for probing the achievable performance ceiling.

    Same I/O contract as QNetwork (12 -> ... -> 2, same output-index convention,
    same hit-advantage formula for the strategy heatmap). Unlike QNetwork, its
    hidden units are NOT amenable to the closed-form per-unit weight inspection
    in scripts/unit_analysis.py — that analysis relies on a single hidden layer
    where each unit's pre-activation is affine in the input. With multiple
    layers a unit's pre-activation depends on the (ReLU'd, nonlinear) output of
    the previous layer, so the closed form no longer applies. Use
    scripts/strategy_heatmap.py and scripts/plot.py for this model instead.
    """

    def __init__(self, hidden_sizes=(64, 64, 32)):
        super().__init__()
        self.hidden_sizes = tuple(hidden_sizes)
        layers = []
        in_size = INPUT_SIZE
        for h in self.hidden_sizes:
            layers += [nn.Linear(in_size, h), nn.ReLU()]
            in_size = h
        layers.append(nn.Linear(in_size, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def load_checkpoint(path, which='best'):
    """Load a checkpoint from train.py / train_deep.py. Returns (net, ck).

    which: 'best' (highest exact greedy EV snapshot; falls back to the final
    weights for checkpoints saved before snapshots existed), 'final', or an
    int episode to load that snapshot.
    """
    import torch
    ck = torch.load(path, weights_only=True)
    if ck.get('arch') == 'deep':
        net = DeepQNetwork(hidden_sizes=ck['hidden_sizes'])
    else:
        net = QNetwork(hidden_size=ck['hidden_size'])
    if isinstance(which, int):
        snaps = dict(ck.get('snapshots', []))
        if which not in snaps:
            raise KeyError(f"{path} has no snapshot at episode {which}; "
                           f"available: {sorted(snaps)}")
        state = snaps[which]
    elif which == 'best' and 'best_state_dict' in ck:
        state = ck['best_state_dict']
    elif which in ('best', 'final'):
        state = ck['state_dict']
    else:
        raise ValueError(f"which must be 'best', 'final' or an episode int, not {which!r}")
    net.load_state_dict(state)
    net.eval()
    return net, ck
