"""Lateral pseudo-pair dataset view (Track L): train/lat + train/latgt.

IsoNet-style self-supervision ported to the 3D pipeline: the measured
degraded volume's own sharp lateral axis is turned into a pseudo axial
axis and degraded with the measured forward model, giving pixel-aligned
(degraded, sharp) pairs that use NO truth — only train/deg and the
fitted degradation. Trains via the existing --lamb_sup path with
--direction lat_latgt.

Per block (stored deg volume d: (Z 48, Y, X), window units):
  1. cubic-upsample Z 8x (slice i at plane 8i, as evaluate.cubic) -> (384, Y, X)
  2. rotate so a former lateral axis becomes the new axial axis:
       axis 'x': (Zup, Y, X) -> (X, Y, Zup);  axis 'y': -> (Y, Zup, X)
     the rotated volume IS the pseudo-target latgt (float16, window units)
  3. degrade the new axial axis exactly as degrade.py degrades truth:
     window-inverse to counts above offset -> apply_transfer (measured PSF)
     -> every-8th-plane point sampling at plane 8i (dataset convention,
     NOT the model's 8i+3.5) -> slice artefacts + camera noise via
     degrade.acquire -> to_window = pseudo-input lat (48 slices, float16)

Deliberate departures from the real acquisition, for pixel alignment:
  - no in-plane resampling shift (w = (0, 0); the spare pixel is edge-
    padded), so lat and latgt stay on the same lateral grid — the real
    deg/gt pair needs the (wx, wy) replay instead
  - the pseudo-target carries the source volume's own measurement noise
    (Noise2Noise situation: independent of the freshly drawn input
    noise) and one interpolated lateral axis (the former Z)
  - window-inverse is exact except where the source was clipped at the
    window edges (verify check A reports the clipped fraction)

    python -m synthetic.phantom.lat_train --verify   # checks A-E below
    python -m synthetic.phantom.lat_train --run      # 400 blocks x 2 axes
"""
import argparse
import glob
import json
import os

import numpy as np
import tifffile

from synthetic.common import ZSTEP, load_json
from synthetic.phantom import degrade as dg

ROOT = '/home/gary/workspace/Data/synthF'
CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config')
SEED_SALT = 22801763          # fresh noise stream, distinct from degrade_block's 15485863


def degradation():
    return load_json(os.path.join(CONFIG, 'degradation.json'))


def window_inverse(x, deg):
    """[-1, 1] window units -> counts above offset (exact away from clipping)."""
    w, off = deg['window'], deg['noise']['offset']
    return (x.astype(np.float32) + 1) / 2 * (w['hi'] - w['lo']) + w['lo'] - off


def upsample_z(d):
    """Cubic along Z, slice i at plane 8i — identical to evaluate.cubic."""
    from scipy.interpolate import CubicSpline
    z = np.arange(d.shape[0])
    return np.clip(CubicSpline(z, d.astype(np.float32), axis=0)(
        np.arange(d.shape[0] * ZSTEP) / ZSTEP), -1, 1).astype(np.float32)


def pseudo_pair(d, deg, seed, axis='x', artefacts=True):
    """deg volume (window units) -> (lat float16 (48, ., .), latgt float16 (384, ., .))."""
    up = upsample_z(d)
    P = up.transpose(2, 1, 0) if axis == 'x' else up.transpose(1, 0, 2)
    counts = window_inverse(P, deg)
    low = np.clip(dg.apply_transfer(counts, deg['transfer'])[::ZSTEP], 0, None)
    rng = np.random.default_rng([int(seed), SEED_SALT, 0 if axis == 'x' else 1])
    raw = dg.acquire(np.pad(low, ((0, 0), (0, 1), (0, 1)), mode='edge'),
                     deg['noise'], rng, w=(0.0, 0.0), artefacts=artefacts)
    lat = dg.to_window(raw, deg['window']['lo'], deg['window']['hi'])
    return lat.astype(np.float16), P.astype(np.float16)


def _job(task):
    name, out_name, axis = task
    deg = degradation()
    seeds = {b['name']: b['seed'] for b in load_json(os.path.join(ROOT, 'manifest.json'))['blocks']}
    d = tifffile.imread(os.path.join(ROOT, 'train', 'deg', name + '.tif'))
    lat, latgt = pseudo_pair(d, deg, seeds[name], axis)
    tifffile.imwrite(os.path.join(ROOT, 'train', 'lat', out_name + '.tif'), lat)
    tifffile.imwrite(os.path.join(ROOT, 'train', 'latgt', out_name + '.tif'), latgt)
    return out_name


def run(workers=12):
    import multiprocessing as mp
    os.environ['SYNTH_FFT_WORKERS'] = '1'
    names = sorted(os.path.splitext(os.path.basename(f))[0]
                   for f in glob.glob(os.path.join(ROOT, 'train', 'deg', '*.tif')))
    for sub in ('lat', 'latgt'):
        os.makedirs(os.path.join(ROOT, 'train', sub), exist_ok=True)
    tasks = [(n, n, 'x') for n in names] + [(n, 't' + n[1:], 'y') for n in names]
    with open(os.path.join(ROOT, 'train', 'lat_manifest.json'), 'w') as f:
        json.dump(dict(source='train/deg', seed_salt=SEED_SALT, w=(0.0, 0.0), artefacts=True,
                       sampling='plane 8i', axes={'sXXXXX': 'x', 'tXXXXX': 'y'},
                       n_pairs=len(tasks)), f, indent=1)
    import time
    t0 = time.time()
    with mp.get_context('spawn').Pool(workers) as pool:
        for i, name in enumerate(pool.imap_unordered(_job, tasks, chunksize=1)):
            if (i + 1) % 50 == 0:
                print('%d/%d  %.0f s' % (i + 1, len(tasks), time.time() - t0), flush=True)
    print('done: %d pairs, %.0f s' % (len(tasks), time.time() - t0), flush=True)


def verify():
    deg = degradation()
    seeds = {b['name']: b['seed'] for b in load_json(os.path.join(ROOT, 'manifest.json'))['blocks']}
    d = tifffile.imread(os.path.join(ROOT, 'train', 'deg', 's00000.tif'))

    # A. window round trip: exact away from the clip bounds
    inner = np.abs(d) < 0.999
    rt = dg.to_window(window_inverse(d, deg) + deg['noise']['offset'],
                      deg['window']['lo'], deg['window']['hi'])
    print('A round-trip max|diff| (unclipped): %.2e   clipped fraction: %.4f'
          % (np.abs(rt - d)[inner].max(), 1 - inner.mean()))

    # B. axial convention: an impulse at plane 8k lands on slice k, symmetric
    imp = np.zeros((384, 64, 64), np.float32)
    imp[40, 32, 32] = 1000.0
    low = dg.apply_transfer(imp, deg['transfer'])[::ZSTEP]
    prof = low[:, 32, 32]
    print('B impulse at plane 40 -> argmax slice %d (want 5), neighbour asymmetry %.2e'
          % (int(prof.argmax()), abs(prof[4] - prof[6]) / prof[5]))

    # C. pair alignment: lat slice i correlates with latgt plane 8i, not rolled
    lat, latgt = pseudo_pair(d, deg, seeds['s00000'], 'x')
    sl = slice(4, 44)
    a = lat[sl].astype(np.float32).ravel()
    b8 = latgt[::ZSTEP].astype(np.float32)
    b = b8[sl].ravel()
    br = np.roll(b8, 4, axis=0)[sl].ravel()
    cc = np.corrcoef(a, b)[0, 1]
    cr = np.corrcoef(a, br)[0, 1]
    print('C corr(lat_i, latgt_8i) = %.3f   rolled = %.3f' % (cc, cr))

    # D. realism: pseudo-input vs real input statistics
    for lab, v in (('real deg', d.astype(np.float32)), ('pseudo lat', lat.astype(np.float32))):
        ac = np.corrcoef(v[:-1].ravel(), v[1:].ravel())[0, 1]
        print('D %-10s mean %.3f  std %.3f  adj-slice corr %.3f  P99 %.3f'
              % (lab, v.mean(), v.std(), ac, np.percentile(v, 99)))

    # E. determinism
    lat2, latgt2 = pseudo_pair(d, deg, seeds['s00000'], 'x')
    print('E regenerate identical: lat %s  latgt %s'
          % (np.array_equal(lat, lat2), np.array_equal(latgt, latgt2)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    if a.verify:
        verify()
    if a.run:
        run(a.workers)
