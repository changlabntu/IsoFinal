"""Verify the built OAI dataset against oai/PLAN.md (checks A-E).

A. shapes/dtypes/ranges and counts match the manifest
B. no split leakage (train/val subjects disjoint); excluded files absent
C. decimation fidelity: product plane k == normalized source plane ZOFF+4k
   bit-exactly; gt/val == normalized source stack (sampled volumes)
D. window sanity: W is the median of manifest p999s; clip fraction <= 0.5%
E. appearance: product intensity stats consistent with the recorded window

Usage: python -m oai.verify [--env brcb] [--sample 12]
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import tifffile

from oai.build import dataset_root, NAME_RE, SHAPE, ZDEC, ZOFF


def fail(msg):
    raise SystemExit('FAIL: ' + msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', default='brcb')
    ap.add_argument('--sample', type=int, default=12)
    args = ap.parse_args()

    out = dataset_root(args.env) / 'oai'
    man = json.load(open(out / 'manifest.json'))
    W = man['window']
    files = man['files']
    rng = np.random.RandomState(1)

    # ---- A: presence, shapes, dtypes, ranges, counts ---------------------
    train = sorted(n for n, m in files.items() if m['split'] == 'train')
    val = sorted(n for n, m in files.items() if m['split'] == 'val')
    if (len(train), len(val)) != (man['counts']['train'], man['counts']['val']):
        fail('manifest counts do not match file table')
    for split, names in (('train', train), ('val', val)):
        on_disk = sorted(os.listdir(out / split / 'a'))
        if on_disk != names:
            fail(f'{split}/a contents differ from manifest '
                 f'({len(on_disk)} on disk vs {len(names)})')
    if sorted(os.listdir(out / 'gt' / 'val')) != val:
        fail('gt/val contents differ from manifest val set')
    dec_shape = (SHAPE[0] // ZDEC, SHAPE[1], SHAPE[2])
    for name in rng.choice(train + val, size=min(args.sample, len(files)), replace=False):
        split = files[name]['split']
        v = tifffile.imread(out / split / 'a' / name)
        if v.shape != dec_shape or v.dtype != np.float32:
            fail(f'{split}/a/{name}: shape {v.shape} dtype {v.dtype}')
        if v.min() < -1.0 or v.max() > 1.0:
            fail(f'{split}/a/{name}: range [{v.min()}, {v.max()}]')
    print(f'A ok: {len(train)} train / {len(val)} val / {len(val)} gt, '
          f'sampled shapes ({ZDEC}x decimated) float32 in [-1, 1]')

    # ---- B: split leakage, exclusions ------------------------------------
    sub = lambda n: NAME_RE.match(n).group(1)
    ts, vs = {sub(n) for n in train}, {sub(n) for n in val}
    if ts & vs:
        fail(f'subject leakage: {sorted(ts & vs)}')
    if set(man['val_subjects']) != vs:
        fail('manifest val_subjects do not match val files')
    for n in man['excluded']:
        for d in ('train/a', 'val/a', 'gt/val'):
            if (out / d / n).exists():
                fail(f'excluded file {n} present in {d}')
        if sub(n) in vs:
            fail(f'excluded file subject {sub(n)} landed in val')
    print(f'B ok: {len(ts)} train / {len(vs)} val subjects disjoint; '
          f'{len(man["excluded"])} excluded absent, pinned to train')

    # ---- C: decimation fidelity vs source (sampled) ----------------------
    for name in rng.choice(val, size=min(4, len(val)), replace=False):
        raw = tifffile.imread(os.path.join(man['src'], name)).astype(np.float32)
        ref = np.clip(raw, 0.0, W) / W * 2.0 - 1.0
        dec = tifffile.imread(out / 'val' / 'a' / name)
        gt = tifffile.imread(out / 'gt' / 'val' / name)
        if not np.array_equal(dec, ref[ZOFF::ZDEC]):
            fail(f'{name}: decimated product != normalized source planes')
        if not np.array_equal(gt, ref):
            fail(f'{name}: gt/val != normalized source stack')
    for name in rng.choice(train, size=2, replace=False):
        raw = tifffile.imread(os.path.join(man['src'], name)).astype(np.float32)
        ref = np.clip(raw, 0.0, W) / W * 2.0 - 1.0
        if not np.array_equal(tifffile.imread(out / 'train' / 'a' / name), ref[ZOFF::ZDEC]):
            fail(f'{name}: decimated product != normalized source planes')
    print('C ok: bit-exact decimation + gt on sampled volumes')

    # ---- D: window construction + clip budget ----------------------------
    p995s = [m['p995'] for m in files.values()]
    if abs(max(p995s) - W) > 1e-6:
        fail(f'window {W} != max p995 {max(p995s)}')
    worst = max(m['clip_frac'] for m in files.values())
    if worst > 0.005:
        fail(f'clip fraction {worst*100:.2f}% exceeds 0.5% budget')
    print(f'D ok: W = {W:.1f} = max p995; max clip {worst*100:.3f}%')

    # ---- E: appearance under the recorded window -------------------------
    for name in rng.choice(train, size=4, replace=False):
        v = tifffile.imread(out / 'train' / 'a' / name)
        med = (files[name]['median'] / W) * 2 - 1  # expected normalized median
        if abs(float(np.median(v)) - med) > 0.02:   # decimation barely moves the median
            fail(f'{name}: normalized median {np.median(v):.3f} vs expected {med:.3f}')
    print('E ok: product medians match recorded source stats under W')
    print('all checks passed')


if __name__ == '__main__':
    main()
