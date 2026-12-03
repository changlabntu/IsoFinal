"""Audit round 5, item 1: paired re-analysis of the saved per-block eval
sums. For each key run, pool the plateau epochs (e220-290) per block and
report: pooled (power-weighted) z_res, equal-weight mean, median and p25
of per-block z_res, stored bootstrap spread (mean over plateau evals),
and the spectral amplitude ratio sqrt(po/pt) at fz = 1/16. Then paired
block-bootstrap CIs for the campaign's key contrasts.

    python synthetic/record/audit5_reanalysis.py
"""
import glob
import json
import os

import numpy as np

EVAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'out', 'eval')
PLATEAU = (220, 240, 260, 280, 290)
RUNS = ['r1ttur_r3', 'lat_r1', 'latonly_r1', 'latw30_r1',
        'sup_r1', 'suponly_r1', 'supnopsf_r1']


def fz50_zres(num, po, pt):
    fc = num / np.maximum(np.sqrt(po * pt), 1e-30)
    fz = np.arange(len(fc)) / (2.0 * (len(fc) - 1))
    below = np.where(fc < 0.5)[0]
    if len(below) == 0:
        return 0.5 / fz[-1]
    i = int(below[0])
    if i == 0:
        return 0.5 / max(fz[1], 1e-9)
    f = fz[i - 1] + (fc[i - 1] - 0.5) * (fz[i] - fz[i - 1]) / (fc[i - 1] - fc[i])
    return 0.5 / f


def load_blocks(run):
    """Pool per-block sums across plateau epochs -> (nblk, L) arrays + spreads."""
    acc = None
    spreads = []
    for e in PLATEAU:
        p = os.path.join(EVAL, 'MScleanQDPSFX_%s_e%03d__val.json' % (run, e))
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        spreads.append(d['spread']['z_res'])
        pb = d['per_block']
        arr = [np.stack([np.asarray(b[k], np.float64) for b in pb])
               for k in ('fc_num', 'fc_po', 'fc_pt')]
        acc = arr if acc is None else [a + x for a, x in zip(acc, arr)]
    return acc, float(np.nanmean(spreads)), len(spreads)


def stats(num, po, pt):
    pooled = fz50_zres(num.sum(0), po.sum(0), pt.sum(0))
    per = np.array([fz50_zres(num[i], po[i], pt[i]) for i in range(len(num))])
    L = num.shape[1]
    i16 = round(0.0625 * 2 * (L - 1))
    amp = float(np.sqrt(po.sum(0)[i16] / pt.sum(0)[i16]))
    return pooled, per, amp


data = {}
for run in RUNS:
    acc, spread, nev = load_blocks(run)
    data[run] = (acc, spread, nev)
d = json.load(open(os.path.join(EVAL, 'cubic__val.json')))
pb = d['per_block']
data['cubic'] = ([np.stack([np.asarray(b[k], np.float64) for b in pb])
                  for k in ('fc_num', 'fc_po', 'fc_pt')], d['spread']['z_res'], 1)

print('run            evals  pooled  eqwt  median   p25  amp@fz1/16  spread')
res = {}
for run, (acc, spread, nev) in data.items():
    pooled, per, amp = stats(*acc)
    res[run] = (acc, per)
    print('%-14s %5d  %6.2f %5.2f  %6.2f %5.2f  %9.2f  %6.2f'
          % (run, nev, pooled, per.mean(), np.median(per),
             np.percentile(per, 25), amp, spread))

frac8 = {run: float((per < 8).mean()) for run, (_, per) in res.items()}
print('\nfraction of blocks with z_res < 8:',
      {k: round(v, 2) for k, v in frac8.items()})

# paired block bootstrap on pooled z_res
rng = np.random.default_rng(0)
nblk = res['lat_r1'][0][0].shape[0]
idxs = rng.integers(0, nblk, (2000, nblk))


def boot(run):
    num, po, pt = res[run][0]
    return np.array([fz50_zres(num[ix].sum(0), po[ix].sum(0), pt[ix].sum(0))
                     for ix in idxs])


B = {run: boot(run) for run in res}
print('\npaired contrasts (pooled z_res, 2000 block resamples): diff [95% CI]')
for a, b, label in [
        ('lat_r1', 'r1ttur_r3', 'Track L - Track A'),
        ('latonly_r1', 'lat_r1', 'no-adv effect under pseudo-pairs'),
        ('sup_r1', 'suponly_r1', 'adv effect under supervision (confounded)'),
        ('supnopsf_r1', 'sup_r1', 'PSF-replay removal under supervision'),
        ('latw30_r1', 'lat_r1', 'lamb_sup 30 vs 10'),
        ('lat_r1', 'supnopsf_r1', 'Track L - oracle')]:
    dd = B[a] - B[b]
    print('  %-42s %+5.2f  [%+.2f, %+.2f]'
          % (label, np.mean(dd), np.percentile(dd, 2.5), np.percentile(dd, 97.5)))

# trajectory check: was lat_r1 still improving at the end?
zs = {}
for f in glob.glob(os.path.join(EVAL, 'MScleanQDPSFX_lat_r1_e*__val.json')):
    e = int(f.split('_e')[-1].split('__')[0])
    zs[e] = json.load(open(f))['z_res']
es = sorted(zs)
early = [zs[e] for e in es if 80 <= e <= 220]
late = [zs[e] for e in es if e >= 240]
print('\nlat_r1 z_res by epoch:', {e: round(zs[e], 2) for e in es})
print('mean e80-e220: %.2f (n=%d, std %.2f)   mean e240-290: %.2f (n=%d, std %.2f)'
      % (np.mean(early), len(early), np.std(early),
         np.mean(late), len(late), np.std(late)))
