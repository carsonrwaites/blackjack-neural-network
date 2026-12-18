"""Write models/manifest.csv: one row per checkpoint under models/.

Each row gives the checkpoint's role, its training settings (as recorded in the
checkpoint) and its exact score (best snapshot, via exact_eval). Rerun this
whenever checkpoints are added, moved or removed, so the manifest stays in step
with the files.

Roles, by location:
  featured  models/*.pt          the models used in the write-up
  sweep     models/sweep/*.pt    every sweep run
  legacy    models/legacy/*.pt   early unseeded runs; settings weren't recorded

A featured file that is a byte-identical copy of a sweep run names it in `copy_of`.

Usage:
    python scripts/model_manifest.py                 # writes models/manifest.csv
    python scripts/model_manifest.py --out other.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import csv
import hashlib

import torch

ROOT   = Path(__file__).resolve().parent.parent
MODELS = ROOT / 'models'

# Training settings copied straight from the checkpoint dict, in column order.
SETTINGS = ['seed', 'gamma', 'eps_end', 'lr', 'lr_end', 'episodes',
            'revive', 'revive_freq', 'bias_init']

FIELDS = (['path', 'role', 'copy_of', 'arch', 'hidden', 'blind_units'] + SETTINGS +
          ['scored_episode', 'ev', 'gap', 'mistakes', 'worst_mistake', 'worst_cost'])


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def role_of(path, models_dir=MODELS):
    rel = Path(path).relative_to(models_dir)
    if len(rel.parts) == 1:
        return 'featured'
    return rel.parts[0]          # 'sweep' or 'legacy'


def find_checkpoints(models_dir=MODELS):
    """Featured first, then sweep, then legacy; alphabetical within each."""
    order = {'featured': 0, 'sweep': 1, 'legacy': 2}
    paths = sorted(Path(models_dir).rglob('*.pt'))
    return sorted(paths, key=lambda p: (order.get(role_of(p, models_dir), 3), str(p)))


def manifest_rows(models_dir=MODELS):
    from exact_eval import from_net, score
    from model import load_checkpoint

    paths = find_checkpoints(models_dir)
    sweep_hashes = {_md5(p): p for p in paths if role_of(p, models_dir) == 'sweep'}
    rows = []
    for p in paths:
        net, ck = load_checkpoint(p, 'best')
        role = role_of(p, models_dir)
        copy = sweep_hashes.get(_md5(p)) if role == 'featured' else None
        deep = ck.get('arch') == 'deep'
        s = score(from_net(net))
        row = {
            'path':        Path(p).relative_to(models_dir.parent).as_posix(),
            'role':        role,
            'copy_of':     copy.relative_to(models_dir.parent).as_posix() if copy else '',
            'arch':        'deep' if deep else 'single',
            'hidden':      '-'.join(map(str, ck['hidden_sizes'])) if deep else ck['hidden_size'],
            'blind_units': ck.get('blind_units', 0),
            **{k: ck.get(k, '') for k in SETTINGS},
            # Old checkpoints have no snapshots, so their final weights are scored.
            'scored_episode': ck.get('best_episode', 'final'),
            'ev':          round(s['ev'], 5),
            'gap':         round(s['gap'], 5),
            'mistakes':    s['mistakes'],
            'worst_mistake': s['worst'],
            'worst_cost':  round(s['worst_cost'], 5),
        }
        rows.append({k: ('' if v is None else v) for k, v in row.items()})
    return rows


def write_manifest(rows, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Write a CSV inventory of every checkpoint in models/.')
    ap.add_argument('--models', default=str(MODELS), help='models directory (default: models/)')
    ap.add_argument('--out', default=None, help='output CSV (default: <models>/manifest.csv)')
    a = ap.parse_args(argv)
    models_dir = Path(a.models).resolve()
    out = Path(a.out) if a.out else models_dir / 'manifest.csv'
    rows = manifest_rows(models_dir)
    write_manifest(rows, out)
    counts = {}
    for r in rows:
        counts[r['role']] = counts.get(r['role'], 0) + 1
    print(f"{len(rows)} checkpoints ({', '.join(f'{n} {r}' for r, n in counts.items())}) -> {out}")
    for r in rows:
        if r['role'] == 'featured':
            src = f"  (copy of {r['copy_of']})" if r['copy_of'] else ''
            print(f"  {r['path']:<24} gap {r['gap']:.5f}, {r['mistakes']} mistakes{src}")


if __name__ == '__main__':
    main()
