"""Build the synthABCD training view and the val_ABCD selection set.

Zero-copy symlinks plus ONE real file (the sentinel target):

  <data>/synthABCD_mix/
    sentinel.tif         (384, 384, 384) float16, constant -1.0
    train/deg/           A/B/C/D train/deg + F train/deg          [symlinks]
    train/gt/            A/B/C/D train/gt; every F name -> sentinel [symlinks]
  <data_root>/val_ABCD/
    manifest.json        parent-schema blocks (name, seed, variant, widths)
    val/deg/, gt/val/    the A/B/C/D val blocks                   [symlinks]

Training: --dataset synthABCD_mix --direction deg_gt --lamb_sup <w>; the
sentinel mask in MScleanQDPSFX drops F samples from the supervised L1.
Selection: python -m synthetic.evaluate run --root <val_ABCD> ...
Final eval: --root <data_root>/F (24 F val blocks, truth withheld).
Checkpoint discovery for the scorer CLI needs one symlink per run:
  ln -s $LOGS/synthABCD_mix/synthABCD_mix/MScleanQDPSFX/<run> \
        $LOGS/synthF/synthF/MScleanQDPSFX/<run>

    python -m synthetic_abcd.mixview --build
    python -m synthetic_abcd.mixview --check
"""
import argparse
import json
import os

import numpy as np

from synthetic_abcd.build import HERE  # sets SYNTH_FAMILIES_JSON on import
from synthetic_multi.build import families_config

SENTINEL_LEVEL = -1.0          # masked when target max <= -0.999 (MScleanQDPSFX)
SUP = ('A', 'B', 'C', 'D')
OBS = 'F'


def roots():
    cfg = families_config()
    mix = os.path.join(os.path.dirname(cfg['data_root'].rstrip('/')), 'synthABCD_mix')
    val_abcd = os.path.join(cfg['data_root'], 'val_ABCD')
    return cfg, mix, val_abcd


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
    cfg, mix, val_abcd = roots()

    sent = os.path.join(mix, 'sentinel.tif')
    os.makedirs(mix, exist_ok=True)
    if not os.path.exists(sent):
        tifffile.imwrite(sent, np.full((384, 384, 384), SENTINEL_LEVEL, np.float16))

    deg_d, gt_d = os.path.join(mix, 'train', 'deg'), os.path.join(mix, 'train', 'gt')
    _fresh(deg_d)
    _fresh(gt_d)
    n_sup = n_obs = 0
    for fam in SUP:
        froot = os.path.join(cfg['data_root'], fam)
        n_sup += _link_all(os.path.join(froot, 'train', 'deg'), deg_d)
        _link_all(os.path.join(froot, 'train', 'gt'), gt_d)
    fobs = os.path.join(cfg['data_root'], OBS, 'train', 'deg')
    for f in sorted(os.listdir(fobs)):
        os.symlink(os.path.join(fobs, f), os.path.join(deg_d, f))
        os.symlink(sent, os.path.join(gt_d, os.path.splitext(f)[0] + '.tif'))
        n_obs += 1
    print('train view: %d supervised (A-D) + %d observation-only (F, sentinel gt)'
          % (n_sup, n_obs))

    vd, gv = os.path.join(val_abcd, 'val', 'deg'), os.path.join(val_abcd, 'gt', 'val')
    _fresh(vd)
    _fresh(gv)
    rows = []
    for fam in SUP:
        froot = os.path.join(cfg['data_root'], fam)
        with open(os.path.join(froot, 'manifest.json')) as f:
            man = json.load(f)
        _link_all(os.path.join(froot, 'val', 'deg'), vd)
        _link_all(os.path.join(froot, 'gt', 'val'), gv)
        rows += [dict(name=b['name'], seed=b['seed'], variant=b['variant'],
                      widths=[b['width']])
                 for b in man['blocks'] if b['split'] == 'val']
    with open(os.path.join(val_abcd, 'manifest.json'), 'w') as f:
        json.dump(dict(source='synthetic_abcd datasets %s' % '/'.join(SUP),
                       blocks=sorted(rows, key=lambda r: r['name'])), f, indent=1)
    print('val_ABCD: %d blocks -> %s' % (len(rows), val_abcd))
    # F eval needs nothing extra: evaluate --root <data_root>/F works off the
    # build manifest (name+seed) and gt/val/ directly


def check():
    import tifffile
    cfg, mix, val_abcd = roots()
    deg_d, gt_d = os.path.join(mix, 'train', 'deg'), os.path.join(mix, 'train', 'gt')
    degs, gts = sorted(os.listdir(deg_d)), sorted(os.listdir(gt_d))
    ok = degs == gts
    print('pairing: %d deg, %d gt, names %s' % (len(degs), len(gts), 'MATCH' if ok else 'MISMATCH'))

    s = tifffile.imread(os.path.join(gt_d, 'F00000.tif'))
    sent_ok = s.shape == (384, 384, 384) and float(s.max()) <= -0.999
    print('F target F00000 is sentinel: max=%.4f shape=%s %s'
          % (float(s.max()), s.shape, 'PASS' if sent_ok else 'FAIL'))

    a = tifffile.imread(os.path.join(gt_d, 'A00000.tif')).astype(np.float32)
    d = tifffile.imread(os.path.join(deg_d, 'A00000.tif'))
    cs = [np.corrcoef(d[i].ravel(), a[8 * i].ravel())[0, 1] for i in (10, 24, 40)]
    sup_ok = float(np.mean(cs)) > 0.4 and float(a.max()) > -0.999
    print('A00000 sup pair: corr(deg_i, gt_8i)=%.3f max=%.3f %s'
          % (float(np.mean(cs)), float(a.max()), 'PASS' if sup_ok else 'FAIL'))

    # the sentinel threshold must not swallow a real (even empty) target
    worst = 1.0
    for fam in SUP:
        with open(os.path.join(cfg['data_root'], fam, 'manifest.json')) as f:
            man = json.load(f)
        for b in man['blocks']:
            if b['split'] == 'train' and b['params'].get('empty'):
                g = tifffile.imread(os.path.join(cfg['data_root'], fam, 'train', 'gt',
                                                 b['name'] + '.tif'))
                worst = min(worst, float(g.max()))
    emp_ok = worst > -0.999
    print('emptiest real target max: %.4f (> -0.999) %s'
          % (worst, 'PASS' if emp_ok else 'FAIL'))

    nb = len(json.load(open(os.path.join(val_abcd, 'manifest.json')))['blocks'])
    v_ok = nb == len(os.listdir(os.path.join(val_abcd, 'val', 'deg'))) \
        == len(os.listdir(os.path.join(val_abcd, 'gt', 'val')))
    print('val_ABCD: %d blocks consistent %s' % (nb, 'PASS' if v_ok else 'FAIL'))

    fman = json.load(open(os.path.join(cfg['data_root'], OBS, 'manifest.json')))
    nf = sum(1 for b in fman['blocks'] if b['split'] == 'val')
    f_ok = nf == len(os.listdir(os.path.join(cfg['data_root'], OBS, 'val', 'deg'))) \
        == len(os.listdir(os.path.join(cfg['data_root'], OBS, 'gt', 'val')))
    print('F eval set: %d blocks consistent %s' % (nf, 'PASS' if f_ok else 'FAIL'))
    allok = all([ok, sent_ok, sup_ok, emp_ok, v_ok, f_ok])
    print('CHECK ' + ('PASS' if allok else 'FAIL'))
    return allok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.build:
        build()
    if a.check or not a.build:
        raise SystemExit(0 if check() else 1)
