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


def _job(job):
    """Render once; write every product of one block."""
    import tifffile
    from synthetic.phantom.build_dataset import crop, degrade_block, render
    cfg = families_config()
    deg, _ = deg_config(cfg)
    t0 = time.time()
    truth_full, meta = render(job['seed'], job['variant'], job['overrides'])
    tifffile.imwrite(job['deg_path'], degrade_block(truth_full, deg, job['width'], job['seed'],
                                                    with_noise=job['with_noise']))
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
    return dict(name=job['name'], seed=job['seed'], variant=job['variant'],
                width=job['width'], split=job['split'],
                n_fibres=len(meta['centrelines']), n_blobs=len(meta['blobs']),
                params=P, seconds=round(time.time() - t0, 1))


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
    jobs = []
    for i in range(n_train):
        v = variants[i % len(variants)]
        name = '%s%05d' % (fam, i)
        width = (float(wrng.uniform(w['lo'], w['hi'])) if d['train_width'] == 'parent_draw'
                 else float(d['train_width']))
        jobs.append(dict(name=name, seed=spec['seed_train'] + i, variant=v, overrides=ov[v],
                         width=width, with_noise=d['with_noise'], split='train',
                         deg_path=os.path.join(root, 'train', 'deg', name + '.tif'),
                         train_gt_path=(os.path.join(root, 'train', 'gt', name + '.tif')
                                        if d['emit_train_gt'] else None),
                         gt_dtype=d['gt_dtype']))
    for i in range(n_val):
        v = variants[i % len(variants)]
        name = '%s9%04d' % (fam, i)
        width = w['nominal'] if d['val_width'] == 'nominal' else float(d['val_width'])
        jobs.append(dict(name=name, seed=spec['seed_val'] + i, variant=v, overrides=ov_val[v],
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
