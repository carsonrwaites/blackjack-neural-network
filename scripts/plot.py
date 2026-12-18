"""Plot training curves for one or more saved checkpoints against baselines.

Usage:
    python scripts/plot.py models/qnet_h3.pt models/qnet_h4.pt
    python scripts/plot.py          # defaults to models/qnet_h4.pt
"""

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import matplotlib.pyplot as plt
from benchmark import evaluate, net_rate_ci, random_policy, basic_strategy_policy

BASELINE_HANDS = 200_000
BASELINE_CACHE = Path(__file__).resolve().parent / 'baseline_cache.json'


def _arch_label(ck):
    if ck.get('arch') == 'deep':
        return f"deep{list(ck['hidden_sizes'])}"
    label = f"hidden={ck['hidden_size']}"
    if ck.get('blind_units'):
        label += f", {ck['blind_units']} dealer-blind"
    return label


def load_checkpoint(path):
    """(episodes, nets, label, greedy) where greedy is [(episode, exact EV)] or [] for old checkpoints."""
    ck = torch.load(path, weights_only=True)
    episodes, nets = zip(*ck['history'])
    return list(episodes), list(nets), _arch_label(ck), list(ck.get('greedy_history', []))


def get_baselines(baseline_hands=BASELINE_HANDS, cache_path=BASELINE_CACHE):
    """Return {name: {net, ci_low, ci_high}} for the fixed baselines.

    Cached on disk keyed by n_hands so repeated plot.py runs don't re-run
    a 200k-hand evaluation just to redraw a chart.
    """
    key = str(baseline_hands)
    cache = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())

    if key not in cache:
        print(f"Computing baselines over {baseline_hands:,} hands (uncached)...")
        baselines = {}
        for name, policy in [('random', random_policy),
                              ('basic_strategy', basic_strategy_policy)]:
            stats = evaluate(policy, n_hands=baseline_hands)
            ci = net_rate_ci(stats, baseline_hands)
            baselines[name] = {'net': stats['net'],
                                'ci_low': ci['ci_low'], 'ci_high': ci['ci_high']}
        cache[key] = baselines
        cache_path.write_text(json.dumps(cache, indent=2))
    else:
        print(f"Using cached baselines for {baseline_hands:,} hands.")

    return cache[key]


def plot_runs(checkpoint_paths, baseline_hands=BASELINE_HANDS):
    baselines = get_baselines(baseline_hands)
    rand, bs = baselines['random'], baselines['basic_strategy']
    print(f"  Random:         net={rand['net']:+.4f}  "
          f"95% CI [{rand['ci_low']:+.4f}, {rand['ci_high']:+.4f}]")
    print(f"  Basic strategy: net={bs['net']:+.4f}  "
          f"95% CI [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}]\n")

    fig, ax = plt.subplots(figsize=(10, 6))

    for (baseline, label, color) in [(rand, 'Random',         '#e15759'),
                                      (bs,   'Basic strategy', '#59a14f')]:
        ax.axhline(baseline['net'], color=color, linestyle='--', linewidth=1.5,
                   label=f"{label} ({baseline['net']:+.3f})")
        ax.axhspan(baseline['ci_low'], baseline['ci_high'], color=color, alpha=0.15,
                   linewidth=0)

    from exact_eval import expected_value, optimal_table
    opt = expected_value(optimal_table())
    ax.axhline(opt, color='black', linestyle=':', linewidth=1.2,
               label=f"Optimal, exact ({opt:+.4f})")

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for i, path in enumerate(checkpoint_paths):
        episodes, nets, label, greedy = load_checkpoint(path)
        color = colors[i % len(colors)]
        if greedy:
            # Exact greedy EV is the real learning curve; the exploration-inclusive
            # log is drawn faintly for comparison with older runs.
            ax.plot(episodes, nets, color=color, alpha=0.35, linewidth=1, linestyle='--')
            g_ep, g_ev = zip(*greedy)
            ax.plot(g_ep, g_ev, color=color, marker='o', markersize=3, linewidth=1.5,
                    label=f"{label} (exact greedy EV)")
        else:
            ax.plot(episodes, nets, color=color, marker='o', markersize=4, linewidth=1.5,
                    label=f"{label} (logged net, with exploration)")

    ax.set_xlabel('Episode')
    ax.set_ylabel('EV per hand  (win rate − loss rate)')
    ax.set_title('Training curves vs. baselines')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    paths = sys.argv[1:] or ['models/qnet_h4.pt']
    plot_runs(paths)
    plt.show()
