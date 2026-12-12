"""Build the OAI DESS iso-SR dataset (oai/PLAN.md).

Raw uint16 (160, 384, 384) sagittal DESS stacks (voxel z:x:y = 2:1:1) ->
float32 [-1, 1] volumes decimated z[::4] to (40, 384, 384) at 8:1:1 — the
THX10 geometry, so train.py consumes the products unchanged.

Two passes over the corpus:
  1. header scan + per-volume percentiles -> global window
     W = max over volumes of per-volume p99.5, the smallest global window
     that caps every volume's clipping at 0.5% (the median-p99.9 rule of
     the draft plan clipped up to 2.1% on the brightest volumes: the
     corpus p99.9 spread is 165-407)
  2. normalize clip(v, 0, W)/W*2-1, write products, aggregate clip stats

Products (under <DATASET>/oai/):
  train/a/<name>.tif   (40, 384, 384) float32, z[::4]
  val/a/<name>.tif     same, val subjects only
  gt/val/<name>.tif    (160, 384, 384) float32 full stack, val subjects only
  manifest.json

Usage: python -m oai.build [--env brcb] [--workers 12] [--val_subjects 24] [--seed 0]
"""
import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

SRC_DEFAULT = '/home/gary/workspace/Data/dess0/train/a'
SHAPE = (160, 384, 384)          # (Z, Y, X), required; others are excluded
ZDEC = 4                         # decimation factor
ZOFF = 0                         # decimation offset: planes ZOFF, ZOFF+4, ...
WINDOW_PCTL = 99.5               # W = max over volumes of this per-volume percentile
CLIP_BUDGET = 1 - WINDOW_PCTL / 100  # per-volume clip fraction cap, by construction
NAME_RE = re.compile(r'^(\d+)_(\d+)_(LEFT|RIGHT)\.tif$')


def dataset_root(env):
    cfg = json.load(open(Path(__file__).resolve().parent.parent / 'cfg' / 'env.json'))
    return Path(cfg[env]['DATASET'])


def scan_one(path):
    """Header + window statistic for one source file (pass 1)."""
    with tifffile.TiffFile(path) as t:
        shape = t.series[0].shape
    if shape != SHAPE:
        return {'name': os.path.basename(path), 'shape': list(shape), 'excluded': True}
    v = tifffile.imread(path)
    p995, p999 = np.percentile(v, [WINDOW_PCTL, 99.9])
    return {'name': os.path.basename(path), 'shape': list(shape), 'excluded': False,
            'p995': float(p995), 'p999': float(p999), 'max': int(v.max()),
            'median': float(np.median(v))}


def build_one(task):
    """Normalize + write products for one source file (pass 2)."""
    src, out, name, split, window = (task[k] for k in ('src', 'out', 'name', 'split', 'window'))
    zagg = task.get('zagg', 'dec')
    v = tifffile.imread(os.path.join(src, name)).astype(np.float32)
    clip_frac = float((v > window).mean())
    v = np.clip(v, 0.0, window) / window * 2.0 - 1.0
    if zagg == 'mean':
        # anti-aliased: boxcar mean over each ZDEC window, then stride — window k
        # covers slices ZDEC*k .. ZDEC*k+3, center at original-slice 1.5 + ZDEC*k
        dec = v.reshape(SHAPE[0] // ZDEC, ZDEC, SHAPE[1], SHAPE[2]).mean(axis=1)
    else:
        dec = v[ZOFF::ZDEC]
    assert dec.shape == (SHAPE[0] // ZDEC, SHAPE[1], SHAPE[2])
    out = Path(out)
    tifffile.imwrite(out / split / 'a' / name, dec)
    if split == 'val':
        tifffile.imwrite(out / 'gt' / 'val' / name, v)
    return {'name': name, 'split': split, 'clip_frac': clip_frac}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=SRC_DEFAULT)
    ap.add_argument('--env', default='brcb')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--val_subjects', type=int, default=24)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--zagg', choices=['dec', 'mean'], default='dec',
                    help="z aggregation: 'dec' = z[ZOFF::ZDEC] decimation (default); "
                         "'mean' = anti-aliased boxcar mean over ZDEC windows + stride")
    ap.add_argument('--name', default=None,
                    help="output dataset dir name under DATASET (default: oai for dec, oai_aa for mean)")
    ap.add_argument('--reuse_manifest', default=None,
                    help="path to an existing manifest.json: reuse its window, split and "
                         "exclusions (skips pass 1) so the datasets stay strictly comparable")
    args = ap.parse_args()

    ds_name = args.name or ('oai' if args.zagg == 'dec' else 'oai_aa')
    out = dataset_root(args.env) / ds_name
    for d in ('train/a', 'val/a', 'gt/val'):
        (out / d).mkdir(parents=True, exist_ok=True)

    names = sorted(f for f in os.listdir(args.src) if NAME_RE.match(f))
    print(f'{len(names)} source files in {args.src} -> {out} (zagg={args.zagg})')

    subject = lambda n: NAME_RE.match(n).group(1)
    if args.reuse_manifest:
        ref = json.load(open(args.reuse_manifest))
        window = float(ref['window'])
        val_subjects = ref['val_subjects']
        excluded = ref['excluded']
        kept = [{'name': n, 'p995': ref['files'][n]['p995'], 'p999': ref['files'][n]['p999'],
                 'median': ref['files'][n]['median'], 'max': ref['files'][n]['max']}
                for n in names if n in ref['files']]
        pinned = set(ref['pinned_to_train_subjects'])
        print(f'reusing manifest {args.reuse_manifest}: window {window}, '
              f'{len(val_subjects)} val subjects, excluded {excluded}')
    else:
        # ---- pass 1: scan + window --------------------------------------
        t0 = time.time()
        with ProcessPoolExecutor(args.workers) as ex:
            scans = list(ex.map(scan_one, (os.path.join(args.src, n) for n in names), chunksize=4))
        excluded = [s['name'] for s in scans if s['excluded']]
        kept = [s for s in scans if not s['excluded']]
        window = float(max(s['p995'] for s in kept))
        print(f'pass 1: {time.time()-t0:.0f}s  kept {len(kept)}  excluded {excluded}')
        print(f'window W = max per-volume p{WINDOW_PCTL} = {window:.1f} '
              f'(p{WINDOW_PCTL} range {min(s["p995"] for s in kept):.0f}-{window:.0f}, '
              f'per-volume clip capped at {CLIP_BUDGET*100:.1f}%)')
        # ---- split by subject; excluded files' subjects pinned to train -
        pinned = {subject(n) for n in excluded}
        subjects = sorted({subject(s['name']) for s in kept})
        candidates = [s for s in subjects if s not in pinned]
        rng = np.random.RandomState(args.seed)
        val_subjects = sorted(rng.permutation(candidates)[:args.val_subjects].tolist())

    split_of = {s['name']: ('val' if subject(s['name']) in val_subjects else 'train')
                for s in kept}
    n_val = sum(1 for v in split_of.values() if v == 'val')
    print(f'split: {len(val_subjects)} val subjects ({n_val} volumes), '
          f'{len(kept)-n_val} train volumes; pinned to train: {sorted(pinned)}')

    # ---- pass 2: write products -----------------------------------------
    t0 = time.time()
    tasks = [{'src': args.src, 'out': str(out), 'name': s['name'],
              'split': split_of[s['name']], 'window': window, 'zagg': args.zagg} for s in kept]
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(build_one, tasks, chunksize=4))
    clip = np.array([r['clip_frac'] for r in results])
    print(f'pass 2: {time.time()-t0:.0f}s  clipped fraction mean {clip.mean()*100:.3f}% '
          f'max {clip.max()*100:.3f}%')

    # ---- manifest --------------------------------------------------------
    per_file = {s['name']: {'subject': subject(s['name']), 'split': split_of[s['name']],
                            'p995': s['p995'], 'p999': s['p999'],
                            'median': s['median'], 'max': s['max'],
                            'clip_frac': next(r['clip_frac'] for r in results
                                              if r['name'] == s['name'])}
                for s in kept}
    manifest = {
        'plan': 'oai/PLAN.md', 'built': time.strftime('%Y-%m-%d %H:%M:%S'),
        'src': args.src, 'required_shape': list(SHAPE),
        'zdec': ZDEC, 'zoff': ZOFF, 'zagg': args.zagg,
        'reused_manifest': args.reuse_manifest,
        'window': window,
        'window_rule': f'max over volumes of per-volume p{WINDOW_PCTL} '
                       f'(caps per-volume clip at {CLIP_BUDGET*100:.1f}%)',
        'normalize': 'clip(v, 0, window)/window*2-1',
        'seed': args.seed, 'val_subjects': val_subjects,
        'excluded': excluded, 'pinned_to_train_subjects': sorted(pinned),
        'counts': {'train': len(kept) - n_val, 'val': n_val, 'excluded': len(excluded)},
        'files': per_file,
    }
    with open(out / 'manifest.json', 'w') as f:
        json.dump(manifest, f, indent=1)
    print(f'manifest -> {out / "manifest.json"}')


if __name__ == '__main__':
    main()
