"""Build multi-family synthetic datasets (see PLAN.md).

Families share the parent physics exactly — the generation, degradation and
alignment code is IMPORTED from synthetic.phantom / synthetic.evaluate and
the parent config/degradation.json is pinned by content hash in every
manifest. A family differs only in morphology: `morph_mult` multiplies the
prior medians/ranges of chosen phantom.yaml parameters, resolved per
variant so the parent's variant mix structure is preserved.

Products per family, under <data_root>/<fam>/:
    train/deg/<fam>NNNNN.tif   (48, 384, 384) float32, per-block width draw
    train/gt/<fam>NNNNN.tif    (384, 384, 384) gt_dtype, window units [-1, 1],
                               laterally shifted onto the degraded grid —
                               the gt_train.make_target convention, loader
                               direction `deg_gt` (plane 8 i + k over slice i)
    val/deg/<fam>9NNNN.tif     nominal width
    gt/val/<fam>9NNNN.tif      (384, 384, 384) float16, counts above offset
    manifest.json

    python -m synthetic_multi.build --family a            # one family
    python -m synthetic_multi.build --all                 # every non-external family
    python -m synthetic_multi.build --family a --smoke 1  # 1 train + 1 val block
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))

# keys whose 2-element list is [median, sigma_of_log]: scale the median only
MEDSIG_KEYS = {'fibre_radius', 'fibre_thick_radius', 'fibre_brightness',
               'blob_radius', 'blob_brightness'}
# keys whose 2-element list is a [lo, hi] range: scale both ends
RANGE_KEYS = {'fibre_length', 'fibre_persistence', 'bead_spacing',
              'bead_gain', 'blob_aspect'}
# probabilities: clamp after scaling
PROB_KEYS = {'blob_cluster', 'fibre_branch', 'bead_fraction',
             'fibre_thick_fraction', 'empty_prob'}


def families_config():
    # SYNTH_FAMILIES_JSON lets another module (synthetic_abcd) reuse this
    # build machinery on its own config; spawn workers inherit the env var
    path = os.environ.get('SYNTH_FAMILIES_JSON', os.path.join(HERE, 'families.json'))
    with open(path) as f:
        return json.load(f)


def deg_config(cfg):
    path = os.path.join(REPO, cfg['degradation_config'])
    with open(path, 'rb') as f:
        raw = f.read()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def scale_value(key, value, factor):
    """Multiply the location of one phantom.yaml prior by `factor`."""
    if isinstance(value, dict):
        if 'lognormal' in value:
            m, s = value['lognormal']
            return {'lognormal': [m * factor, s]}
        if 'uniform' in value:
            lo, hi = value['uniform']
            return {'uniform': [lo * factor, hi * factor]}
        raise ValueError('unknown prior for %s: %r' % (key, value))
    if isinstance(value, (list, tuple)):
        if key in MEDSIG_KEYS:
            return [value[0] * factor, value[1]]
        if key in RANGE_KEYS:
            return [value[0] * factor, value[1] * factor]
        raise ValueError('list key %s not classified' % key)
    out = value * factor
    if key in PROB_KEYS:
        out = min(out, 0.9)
    return out


def resolve_overrides(morph_mult, variant, extra=None):
    """morph_mult applied to (base U variant) of phantom.yaml -> absolute
    overrides for sample_scene, preserving the variant's own priors."""
    from synthetic.phantom.generate import config as phantom_config
    cfg = phantom_config()
    spec = dict(cfg['base'])
    spec.update(cfg['variants'].get(variant) or {})
    out = {k: scale_value(k, spec[k], f) for k, f in (morph_mult or {}).items()}
    out.update(extra or {})
    return out


def make_target(truth_full, seed, deg, dtype):
    """Rendered truth (with margins) -> loader-ready supervised target.
    Same convention as synthetic/phantom/gt_train.py (syth_supervised):
    window WITHOUT clipping -> spline shift onto the degraded grid -> clip,
    i.e. evaluate.truth_aligned's order with s = 0."""
    from scipy import ndimage as ndi
    from synthetic.evaluate import resample_shift
    from synthetic.phantom.build_dataset import crop
    w, off = deg['window'], deg['noise']['offset']
    t = (crop(truth_full) + (off - w['lo'])) / (w['hi'] - w['lo']) * 2 - 1
    wx, wy = resample_shift(seed, deg)
    if wx or wy:
        t = ndi.shift(t, (0, -wy, -wx), order=3, mode='nearest')
    return np.clip(t, -1, 1).astype(dtype)


# ---------------------------------------------------------------- universe sampler
# A 'universe' family draws composition, scale and intensity INDEPENDENTLY per
# block (no intensity<->type coupling for the model to shortcut on), under two
# physical constraints (plan: record/2026-12-07-universe-redesign-plan.md):
#  * exposure control: fibre brightness capped by structural load,
#    fb <= UNI_EXPO / (fd * s^2) — the fixed acquisition window is real physics;
#    if the cap falls below the detectability floor, density is reduced instead
#    (dilution), never the floor;
#  * a render-time saturation gate in _job (dim-retry) as backstop.

UNI_EXPO = 2.0          # exposure-control constant (calibrated 2026-12-07, round 3)
UNI_FLOOR = 0.22        # fibre-brightness floor ~ 5 sigma of noise at background


def _lu(r, lo, hi):
    return float(np.exp(r.uniform(np.log(lo), np.log(hi))))


def universe_draw(seed, stratum):
    """Per-block morph_mult for a universe family. Returns (morph_mult, draws)."""
    r = np.random.default_rng([int(seed), 777001])
    fd = 0.03 if r.random() < 0.08 else _lu(r, 0.4, 3.0)
    bd = 0.03 if r.random() < 0.15 else _lu(r, 0.3, 4.0)
    wg = 0.05 if r.random() < 0.20 else _lu(r, 0.4, 4.0)
    s = _lu(r, 0.7, 2.0)
    fb = _lu(r, 0.45, 2.2)
    bb = _lu(r, 0.45, 2.0)
    if stratum == 'fib':
        fd = _lu(r, 1.2, 3.0)
    elif stratum == 'foam':
        wg = _lu(r, 1.5, 4.0)
    elif stratum == 'blob':
        bd = _lu(r, 1.5, 4.0)
    elif stratum == 'thick':
        s = _lu(r, 1.6, 2.0)
        fd = max(fd, _lu(r, 0.8, 2.0))
    cap = UNI_EXPO / (fd * s * s)
    if cap < UNI_FLOOR:
        fb, fd = UNI_FLOOR, UNI_EXPO / (UNI_FLOOR * s * s)
    else:
        fb = min(fb, cap)
    bb = min(bb, 2.5 / max(bd, 0.5))
    # internal texture: a fine-detail axis drawn INDEPENDENTLY of scale s, so
    # large morphology still carries high-frequency content for z_res to probe
    # (base: tex_contrast u[0.26,0.46] log-std, tex_corr 2.5 px, tex_slope 3.0)
    tc = _lu(r, 0.7, 2.2)     # contrast  -> log-std ~0.18-1.0 (up to strong mottle)
    tx = _lu(r, 0.6, 2.4)     # corr len  -> ~1.5-6 px, never scaled by s
    ts = _lu(r, 0.7, 1.15)    # slope     -> ~2.1-3.45 (lower = more high-f power)
    mm = dict(fibre_density=fd, blob_density=bd, wall_gain=wg,
              fibre_radius=s, fibre_thick_radius=s, fibre_radius_max=max(s, 1.0),
              blob_radius=_lu(r, 0.7, 2.0), cell_size=_lu(r, 0.7, 1.5),
              fibre_thick_fraction=_lu(r, 0.5, 3.0),
              fibre_brightness=fb, blob_brightness=bb,
              tex_contrast=tc, tex_corr=tx, tex_slope=ts)
    return mm, dict(stratum=stratum, **{k: round(v, 3) for k, v in mm.items()})


def universe_strata(n, weights, seed):
    """Quota assignment: floor(weight*n) blocks per stratum, rest 'free',
    deterministically shuffled so strata spread over the seed range."""
    order = []
    for k in sorted(weights):
        order += [k] * int(weights[k] * n)
    order += ['free'] * (n - len(order))
    np.random.default_rng([seed, 777002]).shuffle(order)
    return order


def _job(job):
    """Render once; write every product of one block. A job with 'gate' is
    re-rendered with structure brightness dimmed x0.6 while it saturates."""
    import tifffile
    from synthetic.phantom.build_dataset import crop, degrade_block, render
    cfg = families_config()
    deg, _ = deg_config(cfg)
    t0 = time.time()
    gate, attempts, ov, gstats = job.get('gate'), 0, job['overrides'], None
    while True:
        truth_full, meta = render(job['seed'], job['variant'], ov)
        degraded = degrade_block(truth_full, deg, job['width'], job['seed'],
                                 with_noise=job['with_noise'])
        if not gate:
            break
        thr = deg['window']['hi'] - deg['noise']['offset']
        tc = float((crop(truth_full) > thr).mean())
        osat = float((degraded >= 0.999).mean())
        gstats = dict(truth_ceil=round(tc, 5), obs_sat=round(osat, 5), attempts=attempts)
        if (tc <= gate['truth_ceil'] and osat <= gate['obs_sat']) or attempts >= gate.get('retries', 2):
            break
        attempts += 1
        ov = dict(ov)
        for k in ('fibre_brightness', 'blob_brightness', 'wall_gain'):
            if k not in ov:
                continue
            if isinstance(ov[k], dict) and 'lognormal' in ov[k]:
                m, sg = ov[k]['lognormal']
                ov[k] = {'lognormal': [m * 0.6, sg]}
            else:
                ov[k] = [ov[k][0] * 0.6, ov[k][1]]
    tifffile.imwrite(job['deg_path'], degraded)
    if job.get('train_gt_path'):
        tifffile.imwrite(job['train_gt_path'],
                         make_target(truth_full, job['seed'], deg, np.dtype(job['gt_dtype'])))
    if job.get('val_gt_path'):
        # clip at the float16 ceiling: a count above 65504 casts to inf and
        # one inf voxel poisons every evaluation sum of the block
        v = np.minimum(np.ascontiguousarray(crop(truth_full)),
                       np.finfo(np.float16).max)
        tifffile.imwrite(job['val_gt_path'], v.astype(np.float16))
    P = {k: v for k, v in meta['params'].items() if not isinstance(v, (list, dict))}
    out = dict(name=job['name'], seed=job['seed'], variant=job['variant'],
               width=job['width'], split=job['split'],
               n_fibres=len(meta['centrelines']), n_blobs=len(meta['blobs']),
               params=P, seconds=round(time.time() - t0, 1))
    if job.get('universe'):
        out['universe'] = job['universe']
    if gstats is not None:
        out['gate'] = gstats
    return out


def family_jobs(fam, spec, defaults, deg, smoke=0):
    d = {**defaults, **{k: v for k, v in spec.items() if k in defaults}}
    root = os.path.join(families_config()['data_root'], fam)
    for sub in ('train/deg', 'val/deg', 'gt/val') + (('train/gt',) if d['emit_train_gt'] else ()):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    w = deg['width']
    variants = d['variants']
    ov = {v: resolve_overrides(spec.get('morph_mult'), v) for v in set(variants)}
    ov_val = {v: resolve_overrides(spec.get('morph_mult'), v,
                                   extra={'empty_prob': d['val_empty_prob']}) for v in set(variants)}
    wrng = np.random.default_rng([spec['seed_train'], 777])
    n_train = smoke or d['n_train']
    n_val = smoke or d['n_val']
    uni = spec.get('universe')
    strata_t = universe_strata(n_train, uni.get('strata', {}), spec['seed_train']) if uni else None
    strata_v = universe_strata(n_val, uni.get('strata', {}), spec['seed_val']) if uni else None
    jobs = []
    for i in range(n_train):
        v = variants[i % len(variants)]
        name = '%s%05d' % (fam, i)
        width = (float(wrng.uniform(w['lo'], w['hi'])) if d['train_width'] == 'parent_draw'
                 else float(d['train_width']))
        if uni:
            mm, draws = universe_draw(spec['seed_train'] + i, strata_t[i])
            ovr = resolve_overrides({**(spec.get('morph_mult') or {}), **mm}, v)
        else:
            ovr, draws = ov[v], None
        jobs.append(dict(name=name, seed=spec['seed_train'] + i, variant=v, overrides=ovr,
                         universe=draws, gate=(uni.get('gate') if uni else None),
                         width=width, with_noise=d['with_noise'], split='train',
                         deg_path=os.path.join(root, 'train', 'deg', name + '.tif'),
                         train_gt_path=(os.path.join(root, 'train', 'gt', name + '.tif')
                                        if d['emit_train_gt'] else None),
                         gt_dtype=d['gt_dtype']))
    for i in range(n_val):
        v = variants[i % len(variants)]
        name = '%s9%04d' % (fam, i)
        width = w['nominal'] if d['val_width'] == 'nominal' else float(d['val_width'])
        if uni:
            mm, draws = universe_draw(spec['seed_val'] + i, strata_v[i])
            ovr = resolve_overrides({**(spec.get('morph_mult') or {}), **mm}, v,
                                    extra={'empty_prob': d['val_empty_prob']})
        else:
            ovr, draws = ov_val[v], None
        jobs.append(dict(name=name, seed=spec['seed_val'] + i, variant=v, overrides=ovr,
                         universe=draws, gate=(uni.get('gate') if uni else None),
                         width=float(width), with_noise=d['with_noise'], split='val',
                         deg_path=os.path.join(root, 'val', 'deg', name + '.tif'),
                         val_gt_path=os.path.join(root, 'gt', 'val', name + '.tif')))
    return root, jobs, {'resolved_overrides': ov, 'settings': d}


def build_family(fam, workers=16, threads=4, smoke=0):
    cfg = families_config()
    spec = cfg['families'][fam]
    if 'external_root' in spec:
        print('%s is external (%s) — nothing to generate' % (fam, spec['external_root']))
        return
    deg, sha = deg_config(cfg)
    root, jobs, info = family_jobs(fam, spec, cfg['defaults'], deg, smoke)
    print('family %s: %d blocks -> %s' % (fam, len(jobs), root), flush=True)
    import multiprocessing as mp
    from synthetic.phantom.build_dataset import _init
    t0 = time.time()
    out = []
    with mp.get_context('spawn').Pool(workers, initializer=_init, initargs=(threads,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs)):
            out.append(r)
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                print('  %d / %d (last %s %.0f s, total %.0f s)'
                      % (i + 1, len(jobs), r['name'], r['seconds'], time.time() - t0), flush=True)
    manifest = dict(family=fam, desc=spec['desc'], morph_mult=spec.get('morph_mult'),
                    degradation_sha256=sha, smoke=bool(smoke), **info,
                    blocks=sorted(out, key=lambda r: r['name']))
    with open(os.path.join(root, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)
    print('family %s done: %d blocks, %.0f s' % (fam, len(out), time.time() - t0), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', type=str)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--smoke', type=int, default=0,
                    help='build only this many train + val blocks (timing/verify)')
    a = ap.parse_args()
    fams = (sorted(k for k, v in families_config()['families'].items()
                   if 'external_root' not in v) if a.all else [a.family])
    if not fams or fams == [None]:
        ap.error('pass --family X or --all')
    for fam in fams:
        build_family(fam, a.workers, a.threads, a.smoke)
