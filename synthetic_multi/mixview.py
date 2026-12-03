"""Build the mixed-family training view and the val_abc selection set.

Zero-copy: everything is symlinks into the family datasets plus ONE real
file, the sentinel target. Layout produced:

  <data>/synthF_mix/
    sentinel.tif         (384, 384, 384) float16, constant -1.0
    train/deg/           a/b/c train/deg + d (parent) train/deg   [symlinks]
    train/gt/            a/b/c train/gt; every d name -> sentinel [symlinks]
  <data_root>/val_abc/
    manifest.json        parent-schema blocks (name, seed, variant, widths)
    val/deg/, gt/val/    the a/b/c val blocks                     [symlinks]

Training: the existing --direction deg_gt path with --dataset synthF_mix.
The model (MScleanQDPSFX) masks the supervised L1 for samples whose target
is the constant -1 sentinel, so d contributes observations only.
Selection scoring: python -m synthetic.evaluate run --root <val_abc> ...
Checkpoint discovery for the standard scorer CLI needs one symlink per run:
  ln -s $LOGS/synthF_mix/synthF_mix/MScleanQDPSFX/<run> \
        $LOGS/synthF/synthF/MScleanQDPSFX/<run>

    python -m synthetic_multi.mixview --build
    python -m synthetic_multi.mixview --check
"""
import argparse
import json
import os

import numpy as np

from synthetic_multi.build import families_config

SENTINEL_LEVEL = -1.0          # masked when target max <= -0.999 (MScleanQDPSFX);
                               # an empty block's target windows to ~ -0.986, above it


def roots():
    cfg = families_config()
    parent = cfg['families']['d']['external_root']
    mix = os.path.join(os.path.dirname(parent), 'synthF_mix')
    val_abc = os.path.join(cfg['data_root'], 'val_abc')
    fams = sorted(k for k, v in cfg['families'].items() if 'external_root' not in v)
    return cfg, parent, mix, val_abc, fams


def _fresh(d):
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        p = os.path.join(d, f)
        if os.path.islink(p):
            os.unlink(p)
        else:
            raise RuntimeError('non-symlink in view dir, not touching it: %s' % p)


def _link_all(src_dir, dst_dir):
    n = 0
    for f in sorted(os.listdir(src_dir)):
        os.symlink(os.path.join(src_dir, f), os.path.join(dst_dir, f))
        n += 1
    return n


def build():
    import tifffile
    cfg, parent, mix, val_abc, fams = roots()

    sent = os.path.join(mix, 'sentinel.tif')
    os.makedirs(mix, exist_ok=True)
    if not os.path.exists(sent):
        tifffile.imwrite(sent, np.full((384, 384, 384), SENTINEL_LEVEL, np.float16))

    deg_d, gt_d = os.path.join(mix, 'train', 'deg'), os.path.join(mix, 'train', 'gt')
    _fresh(deg_d)
    _fresh(gt_d)
    n_sup = n_obs = 0
    for fam in fams:
        froot = os.path.join(cfg['data_root'], fam)
        n_sup += _link_all(os.path.join(froot, 'train', 'deg'), deg_d)
        _link_all(os.path.join(froot, 'train', 'gt'), gt_d)
    for f in sorted(os.listdir(os.path.join(parent, 'train', 'deg'))):
        os.symlink(os.path.join(parent, 'train', 'deg', f), os.path.join(deg_d, f))
        os.symlink(sent, os.path.join(gt_d, os.path.splitext(f)[0] + '.tif'))
        n_obs += 1
    print('train view: %d supervised (a/b/c) + %d observation-only (d, sentinel gt)'
          % (n_sup, n_obs))

    vd, gv = os.path.join(val_abc, 'val', 'deg'), os.path.join(val_abc, 'gt', 'val')
    _fresh(vd)
    _fresh(gv)
    rows = []
    for fam in fams:
        froot = os.path.join(cfg['data_root'], fam)
        with open(os.path.join(froot, 'manifest.json')) as f:
            man = json.load(f)
        _link_all(os.path.join(froot, 'val', 'deg'), vd)
        _link_all(os.path.join(froot, 'gt', 'val'), gv)
        rows += [dict(name=b['name'], seed=b['seed'], variant=b['variant'],
                      widths=[b['width']])
                 for b in man['blocks'] if b['split'] == 'val']
    with open(os.path.join(val_abc, 'manifest.json'), 'w') as f:
        json.dump(dict(source='synthetic_multi families %s' % '/'.join(fams),
                       blocks=sorted(rows, key=lambda r: r['name'])), f, indent=1)
    print('val_abc: %d blocks -> %s' % (len(rows), val_abc))


def check():
    import tifffile
    cfg, parent, mix, val_abc, fams = roots()
    deg_d, gt_d = os.path.join(mix, 'train', 'deg'), os.path.join(mix, 'train', 'gt')
    degs, gts = sorted(os.listdir(deg_d)), sorted(os.listdir(gt_d))
    ok = degs == gts
    print('pairing: %d deg, %d gt, names %s' % (len(degs), len(gts), 'MATCH' if ok else 'MISMATCH'))

    s = tifffile.imread(os.path.join(gt_d, 's00000.tif'))
    sent_ok = s.shape == (384, 384, 384) and float(s.max()) <= -0.999
    print('d target s00000 is sentinel: max=%.4f shape=%s %s'
          % (float(s.max()), s.shape, 'PASS' if sent_ok else 'FAIL'))

    a = tifffile.imread(os.path.join(gt_d, 'a00000.tif')).astype(np.float32)
    d = tifffile.imread(os.path.join(deg_d, 'a00000.tif'))
    cs = [np.corrcoef(d[i].ravel(), a[8 * i].ravel())[0, 1] for i in (10, 24, 40)]
    sup_ok = float(np.mean(cs)) > 0.4 and float(a.max()) > -0.999
    print('a00000 sup pair: corr(deg_i, gt_8i)=%.3f max=%.3f %s'
          % (float(np.mean(cs)), float(a.max()), 'PASS' if sup_ok else 'FAIL'))

    # the sentinel threshold must not swallow a real (even empty) target
    worst = 1.0
    for fam in fams:
        with open(os.path.join(cfg['data_root'], fam, 'manifest.json')) as f:
            man = json.load(f)
        for b in man['blocks']:
            if b['split'] == 'train' and b['params'].get('empty'):
                g = tifffile.imread(os.path.join(cfg['data_root'], fam, 'train', 'gt',
                                                 b['name'] + '.tif'))
                worst = min(worst, float(g.max()))
    emp_ok = worst > -0.999
    print('emptiest real target max: %.4f (> -0.999) %s' % (worst, 'PASS' if emp_ok else 'FAIL'))

    nb = len(json.load(open(os.path.join(val_abc, 'manifest.json')))['blocks'])
    v_ok = nb == len(os.listdir(os.path.join(val_abc, 'val', 'deg'))) \
        == len(os.listdir(os.path.join(val_abc, 'gt', 'val')))
    print('val_abc: %d blocks consistent %s' % (nb, 'PASS' if v_ok else 'FAIL'))
    print('CHECK ' + ('PASS' if all([ok, sent_ok, sup_ok, emp_ok, v_ok]) else 'FAIL'))
    return all([ok, sent_ok, sup_ok, emp_ok, v_ok])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.build:
        build()
    if a.check or not a.build:
        raise SystemExit(0 if check() else 1)
