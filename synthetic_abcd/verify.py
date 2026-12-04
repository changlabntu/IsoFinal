"""Verification for synthetic_abcd datasets (PLAN.md checks A-F).

    python -m synthetic_abcd.verify --physics      # parent replay, no family needed
    python -m synthetic_abcd.verify --family A     # B-F on a built dataset

Reference for physics replay and appearance = the parent synthF dataset
(sets.json reference_root), which the degradation config was calibrated on.
"""
import argparse
import json
import os

import numpy as np

from synthetic_abcd.build import HERE  # sets SYNTH_FAMILIES_JSON on import
from synthetic_multi.build import deg_config, families_config
from synthetic_multi.verify import _window_to_counts, check_B


def reference_root():
    return families_config()['reference_root']


def check_A(deg):
    """Physics identity: replay parent block s00000 bit-for-bit."""
    import tifffile
    from synthetic.phantom.build_dataset import degrade_block, render
    with open(os.path.join(reference_root(), 'manifest.json')) as f:
        b = {x['name']: x for x in json.load(f)['blocks']}['s00000']
    truth_full, _ = render(b['seed'], b['variant'])
    d = degrade_block(truth_full, deg, b['widths'][0], b['seed'])
    stored = tifffile.imread(os.path.join(reference_root(), 'train', 'deg', 's00000.tif'))
    diff = float(np.abs(d - stored).max())
    print('A physics identity (replay s00000): max|diff| = %.3e  %s'
          % (diff, 'PASS' if diff == 0.0 else 'FAIL'))
    return diff == 0.0


# signature param-mean ratios (dataset / mixed parent synthF) with (lo, hi)
# bounds; parent train means: wall_gain 0.30, cell_size 59, fibre_density
# 6.1e-6, blob_density 1.5e-6, n_fibres 759, n_blobs 184
EXPECT = {
    'A': {'blob_density': (1.3, None), 'wall_gain': (1.2, None)},
    'B': {'fibre_density': (1.5, None), 'n_fibres': (1.5, None)},
    'C': {'wall_gain': (1.5, None), 'cell_size': (None, 0.92)},
    'D': {'blob_density': (2.0, None), 'fibre_density': (None, 1.0)},
    'F': {'n_blobs': (None, 0.6)},   # F is the parent's dominant look; its
                                     # signature vs the mix is the blob deficit
}


def check_C(fam, manifest):
    """Variant purity + signature morphology ratios vs the mixed parent."""
    cfg = families_config()
    want_var = set(cfg['families'][fam].get('variants', cfg['defaults']['variants']))
    with open(os.path.join(reference_root(), 'manifest.json')) as f:
        pb = [x for x in json.load(f)['blocks'] if x['name'].startswith('s')]
    fb = [x for x in manifest['blocks'] if x['split'] == 'train']

    got_var = set(b['variant'] for b in fb)
    pure = got_var == want_var
    print('C variant composition (dataset %s): got %s, want %s  %s'
          % (fam, sorted(got_var), sorted(want_var), 'ok' if pure else 'WRONG'))

    def mean(blocks, key, par=True):
        vals = [(b['params'].get(key) if par else b.get(key)) for b in blocks]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else float('nan')
    ok = pure
    for key in ('n_fibres', 'n_blobs', 'fibre_density', 'cell_size',
                'blob_density', 'wall_gain'):
        par = key not in ('n_fibres', 'n_blobs')
        f_m, p_m = mean(fb, key, par), mean(pb, key, par)
        ratio = f_m / p_m if p_m else float('nan')
        line = '  %-14s dataset %10.4g  parent %10.4g  ratio %5.2f' % (key, f_m, p_m, ratio)
        if key in EXPECT.get(fam, {}):
            lo, hi = EXPECT[fam][key]
            good = (lo is None or ratio > lo) and (hi is None or ratio < hi)
            ok &= good
            line += '  expect %s %s' % (
                '>%.2g' % lo if lo is not None else '<%.2g' % hi,
                'ok' if good else 'OUT OF BAND')
        print(line)
    print('C %s' % ('PASS' if ok else 'FAIL'))
    return ok


def check_D(fam, root, deg, n_train=12):
    """Appearance held: raw-count stats vs ALL parent val blocks."""
    import tifffile

    def stats(paths):
        v = np.stack([_window_to_counts(tifffile.imread(p), deg) for p in paths])
        return dict(mean=float(v.mean()), std=float(v.std()),
                    p99=float(np.percentile(v, 99)),
                    clip_hi=float((v >= _window_to_counts(np.float32(1.0), deg) - 1e-3).mean()))
    fdir, tdir = os.path.join(root, 'val', 'deg'), os.path.join(root, 'train', 'deg')
    pdir = os.path.join(reference_root(), 'val', 'deg')
    fs = stats([os.path.join(fdir, x) for x in sorted(os.listdir(fdir))]
               + [os.path.join(tdir, x) for x in sorted(os.listdir(tdir))[:n_train]])
    ps = stats([os.path.join(pdir, x) for x in sorted(os.listdir(pdir))])
    ok = True
    print('D appearance (dataset %s vs parent val, raw counts):' % fam)
    for k in fs:
        rel = abs(fs[k] - ps[k]) / (abs(ps[k]) + 1e-6)
        good = rel < 0.5 if k == 'mean' else True   # only the mean is gated
        ok &= good
        print('  %-8s dataset %9.3f  parent %9.3f  rel-diff %5.1f%%%s'
              % (k, fs[k], ps[k], 100 * rel, '' if good else '  OUT OF BAND'))
    print('D %s' % ('PASS' if ok else 'FAIL'))
    return ok


def check_E(fam, root, manifest, deg):
    """Alignment: deg slice i tracks truth plane 8i, not a rolled control.
    A-D: train deg vs train/gt (window units). F (no train gt): val deg in
    counts vs gt/val counts."""
    import tifffile
    has_gt = os.path.isdir(os.path.join(root, 'train', 'gt'))
    split = 'train' if has_gt else 'val'
    tb = next(b for b in manifest['blocks']
              if b['split'] == split and not b['params'].get('empty'))
    if has_gt:
        d = tifffile.imread(os.path.join(root, 'train', 'deg', tb['name'] + '.tif'))
        g = tifffile.imread(os.path.join(root, 'train', 'gt', tb['name'] + '.tif')).astype(np.float32)
    else:
        d = _window_to_counts(
            tifffile.imread(os.path.join(root, 'val', 'deg', tb['name'] + '.tif')), deg)
        g = tifffile.imread(os.path.join(root, 'gt', 'val', tb['name'] + '.tif')).astype(np.float32)
    cs, rs = [], []
    for i in (5, 10, 20, 30, 40):
        a = d[i].ravel()
        cs.append(np.corrcoef(a, g[8 * i].ravel())[0, 1])
        rs.append(np.corrcoef(a, np.roll(g[8 * i], 32, axis=0).ravel())[0, 1])
    c, r = float(np.mean(cs)), float(np.mean(rs))
    ok = c > 0.5 and c > r + 0.3
    print('E alignment (%s, %s): corr(deg_i, truth_8i) = %.3f  rolled = %.3f  %s'
          % (tb['name'], split, c, r, 'PASS' if ok else 'FAIL'))
    return ok


def check_F(fam, root, manifest, sha):
    names = [b['name'] for b in manifest['blocks']]
    uniq = len(names) == len(set(names))
    missing = 0
    for b in manifest['blocks']:
        paths = [os.path.join(root, 'train' if b['split'] == 'train' else 'val',
                              'deg', b['name'] + '.tif')]
        if b['split'] == 'val':
            paths.append(os.path.join(root, 'gt', 'val', b['name'] + '.tif'))
        elif os.path.isdir(os.path.join(root, 'train', 'gt')):
            paths.append(os.path.join(root, 'train', 'gt', b['name'] + '.tif'))
        missing += sum(0 if os.path.exists(p) else 1 for p in paths)
    sha_ok = manifest['degradation_sha256'] == sha
    ok = uniq and missing == 0 and sha_ok
    print('F hygiene: config hash %s, %d unique names, %d missing files  %s'
          % ('match' if sha_ok else 'MISMATCH', len(set(names)), missing,
             'PASS' if ok else 'FAIL'))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', type=str)
    ap.add_argument('--physics', action='store_true')
    a = ap.parse_args()
    cfg = families_config()
    deg, sha = deg_config(cfg)
    oks = []
    if a.physics:
        oks.append(check_A(deg))
    if a.family:
        fam = a.family
        root = os.path.join(cfg['data_root'], fam)
        with open(os.path.join(root, 'manifest.json')) as f:
            manifest = json.load(f)
        oks.append(check_B(fam, manifest, deg))
        oks.append(check_C(fam, manifest))
        oks.append(check_D(fam, root, deg))
        oks.append(check_E(fam, root, manifest, deg))
        oks.append(check_F(fam, root, manifest, sha))
    if not oks:
        ap.error('pass --physics and/or --family X')
    print('VERIFY ' + ('PASS' if all(oks) else 'FAIL'))
    raise SystemExit(0 if all(oks) else 1)


if __name__ == '__main__':
    main()
