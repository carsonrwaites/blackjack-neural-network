"""Run a grid of training configs across seeds in parallel, then summarize by exact greedy EV.

Each run is a separate train.py / train_deep.py process (one torch thread each),
writing <out-dir>/<config>_s<seed>.pt and a matching .log. Runs whose checkpoint
already exists are skipped, so an interrupted sweep can be resumed.

Usage:
    python scripts/sweep.py --hidden 8 --seeds 1 2 3 --eps-end 0.05 0.01 --lr-end none 1e-4
    python scripts/sweep.py --hidden 16 16 8 --seeds 1 2 3          # multi-layer (train_deep.py)
    python scripts/sweep.py --summarize models/sweep                # summary only
"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import itertools
import os
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor

import torch


def _lr_arg(v):
    return None if v.lower() in ('none', 'const') else float(v)


def config_name(hidden, gamma, eps_end, lr_end):
    h = 'h' + '-'.join(map(str, hidden)) if len(hidden) > 1 else f'h{hidden[0]}'
    lr = 'lrconst' if lr_end is None else f'lr{lr_end:g}'
    return f"{h}_g{gamma:g}_eps{eps_end:g}_{lr}"


def build_runs(hidden, seeds, gammas, eps_ends, lr_ends, episodes, out_dir):
    script = 'train_deep.py' if len(hidden) > 1 else 'train.py'
    runs = []
    for gamma, eps_end, lr_end, seed in itertools.product(gammas, eps_ends, lr_ends, seeds):
        out = Path(out_dir) / f"{config_name(hidden, gamma, eps_end, lr_end)}_s{seed}.pt"
        cmd = [sys.executable, '-u', str(ROOT / script), '--hidden', *map(str, hidden),
               '--seed', str(seed), '--gamma', str(gamma), '--eps-end', str(eps_end),
               '--episodes', str(episodes), '--out', str(out)]
        if lr_end is not None:
            cmd += ['--lr-end', str(lr_end)]
        runs.append((out, cmd))
    return runs


def _run(out, cmd):
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONUTF8': '1'}
    with open(out.with_suffix('.log'), 'w', encoding='utf-8') as log:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    # On Windows a killed process also exits 1, so a FAILED run with a short log
    # may have been stopped externally rather than crashed.
    status = 'ok' if rc == 0 and out.exists() else f'FAILED (exit {rc}, see {out.with_suffix(".log")})'
    print(f"  {out.name}: {status}", flush=True)
    return rc


def run_sweep(runs, jobs):
    todo = [(o, c) for o, c in runs if not o.exists()]
    print(f"{len(runs)} runs, {len(runs) - len(todo)} already done, {len(todo)} to run "
          f"with {jobs} parallel jobs", flush=True)
    if todo:
        todo[0][0].parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(jobs) as ex:
            rcs = list(ex.map(lambda r: _run(*r), todo))
        if any(rcs):
            print(f"{sum(1 for r in rcs if r)} run(s) failed")


def _mean_sd(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def summarize(paths):
    """Rows grouped by config (everything but seed), sorted by mean best EV."""
    from exact_eval import expected_value, optimal_table
    opt = expected_value(optimal_table())
    groups = {}
    for p in paths:
        ck = torch.load(p, weights_only=True)
        if 'final_ev' not in ck:
            continue            # pre-snapshot checkpoint; nothing exact stored
        hidden = tuple(ck['hidden_sizes']) if ck.get('arch') == 'deep' else (ck['hidden_size'],)
        key = config_name(hidden, ck['gamma'], ck['eps_end'], ck['lr_end'])
        groups.setdefault(key, []).append(ck)
    rows = []
    for key, cks in groups.items():
        fm, fs = _mean_sd([opt - c['final_ev'] for c in cks])
        bm, bs = _mean_sd([opt - c.get('best_ev', c['final_ev']) for c in cks])
        rows.append({'config': key, 'seeds': len(cks),
                     'final_gap': fm, 'final_gap_sd': fs, 'best_gap': bm, 'best_gap_sd': bs,
                     'best_episode_median': statistics.median(c.get('best_episode', c['episodes']) for c in cks)})
    rows.sort(key=lambda r: r['best_gap'])
    return opt, rows


def print_summary(opt, rows):
    print(f"\nGap to optimal (exact EV {opt:+.4f}); lower is better. mean +/- sd over seeds.")
    print(f"{'config':<34}{'seeds':>6}{'final gap':>20}{'best gap':>20}{'best ep (median)':>18}")
    for r in rows:
        print(f"{r['config']:<34}{r['seeds']:>6}"
              f"{r['final_gap']:>12.4f} +/- {r['final_gap_sd']:.4f}"
              f"{r['best_gap']:>12.4f} +/- {r['best_gap_sd']:.4f}"
              f"{int(r['best_episode_median']):>18,}")


def main(argv=None):
    ap = argparse.ArgumentParser(description='Parallel training sweep scored by exact greedy EV.')
    ap.add_argument('--hidden', type=int, nargs='+', default=[8],
                    help='hidden size; several values = one multi-layer net (train_deep.py)')
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--gamma', type=float, nargs='+', default=[1.0])
    ap.add_argument('--eps-end', type=float, nargs='+', default=[0.05])
    ap.add_argument('--lr-end', type=_lr_arg, nargs='+', default=[None],
                    help="final learning rates; 'none' = constant")
    ap.add_argument('--episodes', type=int, default=200_000)
    # Each job is a full Python + torch process, so memory, not cores, is the
    # limit: 16 parallel jobs exhausted RAM on the dev machine (2026-11-05).
    ap.add_argument('--jobs', type=int, default=4,
                    help='parallel training processes (default 4; each loads torch)')
    ap.add_argument('--out-dir', default=str(ROOT / 'models' / 'sweep'))
    ap.add_argument('--summarize', metavar='DIR', help='skip training; summarize every .pt in DIR')
    a = ap.parse_args(argv)

    if a.summarize:
        paths = sorted(Path(a.summarize).glob('*.pt'))
    else:
        runs = build_runs(a.hidden, a.seeds, a.gamma, a.eps_end, a.lr_end, a.episodes, a.out_dir)
        run_sweep(runs, a.jobs)
        paths = [o for o, _ in runs if o.exists()]
    print_summary(*summarize(paths))


if __name__ == '__main__':
    main()
