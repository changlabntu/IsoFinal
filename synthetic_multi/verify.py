"""Verification for synthetic_multi datasets (PLAN.md checks A-F).

    python -m synthetic_multi.verify --physics      # A (parent replay), no family needed
    python -m synthetic_multi.verify --family a     # B-F on a built family
"""
import argparse
import json
import os

import numpy as np

from synthetic_multi.build import REPO, deg_config, families_config


def parent_root():
    return families_config()['families']['d']['external_root']


def _window_to_counts(v, deg):
    w, off = deg['window'], deg['noise']['offset']
    return (v.astype(np.float32) + 1) / 2 * (w['hi'] - w['lo']) + w['lo'] - off


def check_A(deg):
    """Physics identity: this module's import path reproduces the parent
    dataset bit-for-bit (render + degrade of parent block s00000)."""
    import tifffile
    from synthetic.phantom.build_dataset import degrade_block, render
    with open(os.path.join(parent_root(), 'manifest.json')) as f:
        b = {x['name']: x for x in json.load(f)['blocks']}['s00000']
    truth_full, _ = render(b['seed'], b['variant'])
    d = degrade_block(truth_full, deg, b['widths'][0], b['seed'])
    stored = tifffile.imread(os.path.join(parent_root(), 'train', 'deg', 's00000.tif'))
    diff = float(np.abs(d - stored).max())
    print('A physics identity (replay s00000): max|diff| = %.3e  %s'
          % (diff, 'PASS' if diff == 0.0 else 'FAIL'))
    return diff == 0.0


def check_B(fam, manifest, deg):
    """Determinism: re-run the first train block's job, compare bit-for-bit."""
    import tifffile
    from synthetic_multi.build import family_jobs
    cfg = families_config()
    _, jobs, _ = family_jobs(fam, cfg['families'][fam], cfg['defaults'], deg,
                             smoke=1 if manifest['smoke'] else 0)
    job = dict(jobs[0])
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        stored = tifffile.imread(job['deg_path'])
        job['deg_path'] = os.path.join(td, 'deg.tif')
        if job.get('train_gt_path'):
            stored_gt = tifffile.imread(job['train_gt_path'])
            job['train_gt_path'] = os.path.join(td, 'gt.tif')
        from synthetic_multi.build import _job
        _job(job)
        same = np.array_equal(tifffile.imread(job['deg_path']), stored)
        same_gt = (np.array_equal(tifffile.imread(job['train_gt_path']), stored_gt)
                   if job.get('train_gt_path') else True)
    print('B determinism (%s): deg %s  gt %s  %s'
          % (jobs[0]['name'], same, same_gt, 'PASS' if same and same_gt else 'FAIL'))
    return same and same_gt


def check_C(fam, manifest):
    """Morphology moved in the intended direction vs the parent manifest."""
    with open(os.path.join(parent_root(), 'manifest.json')) as f:
        pb = [x for x in json.load(f)['blocks'] if x['name'].startswith('s')]
    fb = [x for x in manifest['blocks'] if x['split'] == 'train']

    def mean(blocks, key, par=False):
        vals = [(b['params'].get(key) if par else b.get(key)) for b in blocks]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else float('nan')
    mult = manifest['morph_mult'] or {}
    ok = True
    print('C morphology (family %s vs parent train):' % fam)
    for key, par in (('n_fibres', False), ('n_blobs', False),
                     ('fibre_density', True), ('cell_size', True), ('blob_density', True)):
        f_m, p_m = mean(fb, key, par), mean(pb, key, par)
        ratio = f_m / p_m if p_m else float('nan')
        want = None
        if key in mult:
            want = mult[key]
        elif key == 'n_fibres' and 'fibre_density' in mult:
            want = mult['fibre_density']
        elif key == 'n_blobs' and 'blob_density' in mult:
            want = mult['blob_density']
        line = '  %-14s family %10.4g  parent %10.4g  ratio %5.2f' % (key, f_m, p_m, ratio)
        if want is not None:
            good = (ratio > 1.1) if want > 1 else (ratio < 0.9) if want < 1 else True
            ok &= good
            line += '  intended x%.2g %s' % (want, 'ok' if good else 'WRONG DIRECTION')
        print(line)
    print('C %s' % ('PASS' if ok else 'FAIL'))
    return ok


def check_D(fam, root, deg, n_train=12):
    """Appearance held: raw-count stats of family blocks (all val + up to
    n_train train) vs ALL parent val blocks. Per-block means vary a lot
    (parent val: 48 +- 26 counts), so small samples mislead — use full sets."""
    import tifffile

    def stats(paths):
        vs = [_window_to_counts(tifffile.imread(p), deg) for p in paths]
        v = np.stack(vs)
        return dict(mean=float(v.mean()), std=float(v.std()),
                    p99=float(np.percentile(v, 99)),
                    clip_hi=float((v >= _window_to_counts(np.float32(1.0), deg) - 1e-3).mean()))
    fdir, tdir = os.path.join(root, 'val', 'deg'), os.path.join(root, 'train', 'deg')
    pdir = os.path.join(parent_root(), 'val', 'deg')
    fs = stats([os.path.join(fdir, x) for x in sorted(os.listdir(fdir))]
               + [os.path.join(tdir, x) for x in sorted(os.listdir(tdir))[:n_train]])
    ps = stats([os.path.join(pdir, x) for x in sorted(os.listdir(pdir))])
    ok = True
    print('D appearance (family %s val vs parent val, raw counts):' % fam)
    for k in fs:
        rel = abs(fs[k] - ps[k]) / (abs(ps[k]) + 1e-6)
        gate = k in ('mean',)          # only the mean is gated; the rest is descriptive
        good = rel < 0.5 if gate else True
        ok &= good
        print('  %-8s family %9.3f  parent %9.3f  rel-diff %5.1f%%%s'
              % (k, fs[k], ps[k], 100 * rel, '' if good else '  OUT OF BAND'))
    print('D %s' % ('PASS' if ok else 'FAIL'))
    return ok


def check_E(fam, root, manifest):
    """Sup-target alignment: deg slice i tracks train/gt plane 8i, not rolled."""
    import tifffile
    tb = next(b for b in manifest['blocks']
              if b['split'] == 'train' and not b['params'].get('empty'))
    d = tifffile.imread(os.path.join(root, 'train', 'deg', tb['name'] + '.tif'))
    g = tifffile.imread(os.path.join(root, 'train', 'gt', tb['name'] + '.tif')).astype(np.float32)
    cs, rs = [], []
    for i in (5, 10, 20, 30, 40):
        a = d[i].ravel()
        cs.append(np.corrcoef(a, g[8 * i].ravel())[0, 1])
        rs.append(np.corrcoef(a, np.roll(g[8 * i], 32, axis=0).ravel())[0, 1])
    c, r = float(np.mean(cs)), float(np.mean(rs))
    ok = c > 0.5 and c > r + 0.3
    print('E sup-target alignment (%s): corr(deg_i, gt_8i) = %.3f  rolled = %.3f  %s'
          % (tb['name'], c, r, 'PASS' if ok else 'FAIL'))
    return ok


def check_F(fam, root, manifest):
    """Hygiene: config hash matches, names unique, products exist."""
    _, sha = deg_config(families_config())
    names = [b['name'] for b in manifest['blocks']]
    ok = manifest['degradation_sha256'] == sha and len(names) == len(set(names))
    missing = 0
    for b in manifest['blocks']:
        sub = ('train', 'deg') if b['split'] == 'train' else ('val', 'deg')
        if not os.path.exists(os.path.join(root, *sub, b['name'] + '.tif')):
            missing += 1
    ok &= missing == 0
    print('F hygiene: config hash %s, %d unique names, %d missing files  %s'
          % ('match' if manifest['degradation_sha256'] == sha else 'MISMATCH',
             len(set(names)), missing, 'PASS' if ok else 'FAIL'))
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', type=str)
    ap.add_argument('--physics', action='store_true', help='check A only')
    a = ap.parse_args()
    cfg = families_config()
    deg, _ = deg_config(cfg)
    results = []
    if a.physics or not a.family:
        results.append(check_A(deg))
    if a.family:
        root = os.path.join(cfg['data_root'], a.family)
        with open(os.path.join(root, 'manifest.json')) as f:
            manifest = json.load(f)
        results += [check_B(a.family, manifest, deg), check_C(a.family, manifest),
                    check_D(a.family, root, deg), check_E(a.family, root, manifest),
                    check_F(a.family, root, manifest)]
    print('VERIFY ' + ('PASS' if all(results) else 'FAIL'))
    raise SystemExit(0 if all(results) else 1)
