"""Write train-side truth for supervised (Track S / oracle) training.

build_dataset.py renders the truth of every train block, degrades it, and
keeps only the degraded stack; the truth is stored for val only. Rendering
is deterministic from the manifest (seed, variant), so this script re-renders
the train truth and saves it loader-ready next to the degraded stacks:

    train/gt/sXXXXX.tif    (384, 384, 384) float16, **window units [-1, 1]**,
                           clipped at the window, laterally shifted onto the
                           degraded stack's resampled grid (the per-block
                           (wx, wy) of evaluate.resample_shift, applied like
                           evaluate.truth_aligned with s = 0)

NOTE the convention difference from gt/val/*.tif (raw counts above offset,
unshifted): train/gt is pre-windowed and pre-aligned so that the paired
loader direction `deg_gt` feeds both views through the identical `11g`
mapping and lateral crops — plane 8 i + k of train/gt sits over slice i of
train/deg (k in 0..7), voxel-aligned.

    python -m synthetic.phantom.gt_train --verify     # provenance checks only
    python -m synthetic.phantom.gt_train --run        # verify, then write all
    python -m synthetic.phantom.gt_train --run --workers 16
"""
import argparse
import os
import time

import numpy as np

from synthetic import common
from synthetic.common import CONFIG, load_json
from synthetic.phantom.build_dataset import render, crop, degrade_block, _init


def dataset_root():
    return os.path.join(os.environ.get('DATASET', '/home/gary/workspace/Data/'), 'synthF')


def block_index(root):
    return {b['name']: b for b in load_json(os.path.join(root, 'manifest.json'))['blocks']}


def make_target(truth_full, seed, deg):
    """Rendered truth (with margins) -> loader-ready supervised target.

    Window -> shift -> clip, in exactly evaluate.py's order: the eval windows
    WITHOUT clipping (_truth_block), spline-shifts onto the degraded grid
    (truth_aligned), and clips last — order-3 interpolation and clipping do
    not commute near saturated voxels, so clipping first would build a target
    that differs from the scored truth by up to ~0.17."""
    from scipy import ndimage as ndi
    from synthetic.evaluate import resample_shift
    w, off = deg['window'], deg['noise']['offset']
    t = (crop(truth_full) + (off - w['lo'])) / (w['hi'] - w['lo']) * 2 - 1
    wx, wy = resample_shift(seed, deg)
    if wx or wy:
        t = ndi.shift(t, (0, -wy, -wx), order=3, mode='nearest')
    return np.clip(t, -1, 1).astype(np.float16)


def verify(root, deg):
    """Provenance: the renderer still reproduces the stored dataset bit-for-bit
    (catches library drift since the build), and the target construction sits
    on the degraded grid."""
    import tifffile
    idx = block_index(root)

    # A. re-rendered val truth == stored gt/val (counts, float16)
    b = idx['v00000']
    t0 = time.time()
    truth_full, _ = render(b['seed'], b['variant'])
    stored = tifffile.imread(os.path.join(root, 'gt', 'val', 'v00000.tif'))
    mine = crop(truth_full).astype(np.float16)
    dA = float(np.abs(mine.astype(np.float32) - stored.astype(np.float32)).max())
    print('A. re-render v00000 vs stored gt/val:   max|diff| = %.3e  (%.0f s)'
          % (dA, time.time() - t0))

    # B. degradation replay == stored val/deg (full pipeline incl. noise draws)
    d = degrade_block(truth_full, deg, deg['width']['nominal'], b['seed'])
    stored_deg = tifffile.imread(os.path.join(root, 'val', 'deg', 'v00000.tif'))
    dB = float(np.abs(d - stored_deg).max())
    print('B. degrade replay v00000 vs val/deg:    max|diff| = %.3e' % dB)

    # C. same for a train block at its manifest width
    b = idx['s00000']
    truth_full, _ = render(b['seed'], b['variant'])
    d = degrade_block(truth_full, deg, b['widths'][0], b['seed'])
    stored_deg = tifffile.imread(os.path.join(root, 'train', 'deg', 's00000.tif'))
    dC = float(np.abs(d - stored_deg).max())
    print('C. degrade replay s00000 vs train/deg:  max|diff| = %.3e' % dC)

    # D. target construction == the eval's truth convention: make_target must
    #    reproduce evaluate.truth_aligned (s=0) away from block borders. This
    #    pins the (wx, wy) sign and the window/clipping to the same convention
    #    every z_res score already rests on.
    from synthetic import evaluate as ev
    b = idx['v00000']
    truth_full, _ = render(b['seed'], b['variant'])
    tgt = make_target(truth_full, b['seed'], deg).astype(np.float32)
    wx, wy = ev.resample_shift(b['seed'], deg)
    ref = np.clip(ev.truth_aligned(os.path.join(root, 'gt', 'val', 'v00000.tif'),
                                   (0, 0, 0), deg, 0, wx, wy), -1, 1)
    m = 16  # interior: away from ndi edge handling and the clip-pad of truth_region
    dD = float(np.abs(tgt[m:ref.shape[0] - m, m:ref.shape[1] - m, m:ref.shape[2] - m]
                      - ref[m:-m, m:-m, m:-m]).max())
    print('D. make_target vs evaluate.truth_aligned (interior): max|diff| = %.3e '
          '(float16 quantization ~5e-4)' % dD)

    ok = dA == 0.0 and dB == 0.0 and dC == 0.0 and dD < 2e-3
    print('VERIFY ' + ('PASS' if ok else 'FAIL'))
    return ok


def _one(args):
    name, seed, variant, root = args
    import tifffile
    deg = load_json(os.path.join(CONFIG, 'degradation.json'))
    out = os.path.join(root, 'train', 'gt', name + '.tif')
    if os.path.exists(out):
        return name, 0.0
    t0 = time.time()
    truth_full, _ = render(seed, variant)
    tifffile.imwrite(out, make_target(truth_full, seed, deg))
    return name, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true', help='provenance checks only')
    ap.add_argument('--run', action='store_true', help='verify, then write train/gt')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    root = dataset_root()
    deg = load_json(os.path.join(CONFIG, 'degradation.json'))
    if not (a.verify or a.run):
        ap.error('pass --verify or --run')
    if not verify(root, deg):
        raise SystemExit('provenance checks failed — do not generate')
    if not a.run:
        return
    os.makedirs(os.path.join(root, 'train', 'gt'), exist_ok=True)
    idx = block_index(root)
    jobs = [(n, b['seed'], b['variant'], root)
            for n, b in sorted(idx.items()) if n.startswith('s')]
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers, _init, (max(1, 64 // a.workers),)) as pool:
        for i, (name, secs) in enumerate(pool.imap_unordered(_one, jobs)):
            if (i + 1) % 50 == 0 or i == len(jobs) - 1:
                print('%d/%d (%s %.0f s, total %.0f s)'
                      % (i + 1, len(jobs), name, secs, time.time() - t0), flush=True)
    print('done: %d blocks in %.0f s' % (len(jobs), time.time() - t0))


if __name__ == '__main__':
    main()
