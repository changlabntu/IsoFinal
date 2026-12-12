"""Score isotropic reconstructions of the OAI val volumes against the real
withheld truth (oai/PLAN.md).

    python -m oai.evaluate run --method cubic                   # interpolation floor
    python -m oai.evaluate run --method truth                   # sanity: must be perfect
    python -m oai.evaluate run --method MScleanQD/oai4_r1 --epoch 50
    python -m oai.evaluate table

Geometry. Input (40, 384, 384) at 8:1:1; a method places input slice i at
output plane 8i -> 320 planes at half the ORIGINAL slice spacing. Original
slice m sits exactly at output plane 2m, so output[::2] lives on the truth
grid (160 planes, spacing 2 in-plane px). Planes with m % 4 == 0 were the
model's input; the other 120 per volume are real withheld truth.

Each val volume is scored on its four 192x192 XY quadrants (full Z).
Margins (16 truth slices each Z end, 16 px each XY edge) are excluded.

Numbers per method (same panel as synthetic/evaluate.py):
    psnr, corr       fidelity to truth on the full interior truth grid
                     (PSNR range 2.0: no floor, no gamma — nm '00')
    psnr_w, corr_w   the same restricted to withheld planes only (m % 4 != 0)
    fz50, z_res      axial spectral coherence vs truth; z_res in in-plane px
                     (truth grid spacing = 2 px; input slice spacing = 8 px,
                     so input-limited methods sit at z_res >= ~16)
    false, recall    bright structure (> BRIGHT) with/without truth support
    z_off            the method's measured global Z offset in output planes
                     (estimated on a sample, removed before scoring)

Results land in $LOGS/oai/eval/<method>[_e<epoch>].json.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO) if REPO not in sys.path else None
import synthetic.evaluate as sev  # set-agnostic pieces: corr-from-sums, fz50 logic

ZSTEP = 8                    # output planes per input slice
TSTEP = 2                    # output planes per truth slice
CROPS_XY = ((0, 0), (0, 192), (192, 0), (192, 192))
CROP_XY = 192
MARGIN_T, MARGIN_XY = 16, 16            # truth slices / px excluded at the faces
BRIGHT, SUPPORT, REACH = 0.30, 0.15, 3  # ~top-5% MRI intensities, in [-1, 1]
FLOOR = -1.0                            # set by run(--floor): both output and truth are
                                        # clipped to [FLOOR, 1] before scoring (for arms
                                        # trained with a gamma_lo floor); PSNR range 1-FLOOR
FR_MAX = 0.25                           # in-plane frequency cap for the Z-coherence
LAGS = np.arange(-24, 25)               # output-plane lags searched for z_off
NT = 160
INNER_T = slice(MARGIN_T, NT - MARGIN_T)                      # truth-grid interior
INNER_XY = slice(MARGIN_XY, CROP_XY - MARGIN_XY)


def env_path(key):
    cfg = json.load(open(os.path.join(REPO, 'cfg', 'env.json')))
    return os.environ.get(key) or cfg[os.environ.get('ENV_NAME', 'brcb')][key]


def val_files(root):
    return sorted(glob.glob(os.path.join(root, 'val', 'a', '*.tif')))


def cubic(v):
    """Cubic interpolation along Z: plane j of the output is slice j / 8."""
    from scipy.interpolate import CubicSpline
    z = np.arange(v.shape[0])
    return np.clip(CubicSpline(z, v, axis=0)(np.arange(v.shape[0] * ZSTEP) / ZSTEP),
                   -1, 1).astype(np.float32)


class Model:
    """A training run under $LOGS/oai/, called on one (Z, Y, X) crop in [-1, 1]."""

    def __init__(self, name, epoch, dataset='oai'):
        cwd = os.getcwd()
        os.chdir(REPO)
        try:
            from inference import Engine, registry
            if name in registry.available():
                self.eng = Engine.from_registry(name, epoch=epoch)
            else:
                runs = sorted(glob.glob(os.path.join(env_path('LOGS'), dataset, name,
                                                     'checkpoints', '*')))
                for d in reversed(runs):
                    if glob.glob(os.path.join(d, f'*_model_epoch_{epoch}.pth')):
                        self.eng = Engine.from_checkpoint(d, epoch=epoch)
                        break
                else:
                    raise FileNotFoundError(f'no epoch {epoch} under {name}: {runs}')
        finally:
            os.chdir(cwd)

    def __call__(self, v):
        import torch
        x = torch.from_numpy(np.ascontiguousarray(v.transpose(1, 2, 0)))[None, None].float()
        with torch.no_grad():
            out = self.eng.denormalize(self.eng.full(self.eng.normalize(x).to(self.eng.device)))
        return np.ascontiguousarray(out[0, 0].float().cpu().numpy().transpose(2, 0, 1))


# ------------------------------------------------------------------ scoring

def _grids(out, t, z_off):
    """Interior m-grid views: output at plane 2m - z_off vs truth slice m.

    A non-integer z_off (a method's measured sub-plane placement) is removed
    by cubic resampling of the OUTPUT along Z — the truth is never touched.
    """
    m = np.arange(MARGIN_T, NT - MARGIN_T)
    j = TSTEP * m - z_off
    ok = (j >= 0) & (j <= out.shape[0] - 1)
    m = m[ok]
    jv = TSTEP * m - z_off
    if float(z_off) == int(z_off):
        o = out[jv.astype(int)][:, INNER_XY, INNER_XY].astype(np.float64)
    else:
        from scipy.interpolate import CubicSpline
        sub = out[:, INNER_XY, INNER_XY].astype(np.float64)
        o = CubicSpline(np.arange(out.shape[0]), sub, axis=0)(jv)
    tt = t[m][:, INNER_XY, INNER_XY].astype(np.float64)
    o, tt = np.clip(o, FLOOR, 1.0), np.clip(tt, FLOOR, 1.0)
    withheld = (m % (ZSTEP // TSTEP)) != 0          # m % 4 != 0: never seen
    return o, tt, withheld


def lag_curve(out, t):
    """Correlation of output vs truth at each lag in LAGS (output planes)."""
    c = []
    for lag in LAGS:
        o, tt, _ = _grids(out, t, int(lag))
        o, tt = o[:, ::2, ::2] - o[:, ::2, ::2].mean(), tt[:, ::2, ::2] - tt[:, ::2, ::2].mean()
        c.append(float((o * tt).sum() / max(np.sqrt((o * o).sum() * (tt * tt).sum()), 1e-12)))
    return np.array(c)


def refine(c):
    i = int(np.argmax(c))
    if 0 < i < len(c) - 1:
        d = c[i - 1] - 2 * c[i] + c[i + 1]
        return float(LAGS[i] + (0.5 * (c[i - 1] - c[i + 1]) / d if d < 0 else 0.0))
    return float(LAGS[i])


def score_crop(out, t, z_off):
    """Sums from which every number is formed (pooled/bootstrapped over crops)."""
    from scipy import ndimage as ndi
    import scipy.fft as sfft
    o, tt, w = _grids(out, t, z_off)
    r = dict(n=o.size, so=o.sum(), st=tt.sum(), soo=(o * o).sum(), stt=(tt * tt).sum(),
             sot=(o * tt).sum(), se=((o - tt) ** 2).sum(),
             su=tt.sum(), suu=(tt * tt).sum(), sou=(o * tt).sum())   # no ceiling clip: *_u == clipped
    ow, tw = o[w], tt[w]
    r.update(n_w=ow.size, so_w=ow.sum(), st_w=tw.sum(), soo_w=(ow * ow).sum(),
             stt_w=(tw * tw).sum(), sot_w=(ow * tw).sum(), se_w=((ow - tw) ** 2).sum())
    size = 2 * REACH + 1
    ob, tb = o > BRIGHT, tt > BRIGHT
    t_near = ndi.maximum_filter(tt, size=size) > SUPPORT
    o_near = ndi.maximum_filter(o, size=size) > SUPPORT
    r.update(n_obright=int(ob.sum()), n_false=int((ob & ~t_near).sum()),
             n_tbright=int(tb.sum()), n_found=int((tb & o_near).sum()))
    win = (np.hanning(o.shape[0])[:, None, None] * np.hanning(o.shape[1])[None, :, None]
           * np.hanning(o.shape[2])[None, None, :])
    fo = sfft.rfftn((o - o.mean()) * win, workers=1)
    ft = sfft.rfftn((tt - tt.mean()) * win, workers=1)
    keep = np.hypot(np.fft.fftfreq(o.shape[1])[:, None],
                    np.fft.rfftfreq(o.shape[2])[None, :]) <= FR_MAX
    kz = np.minimum(np.arange(o.shape[0]), o.shape[0] - np.arange(o.shape[0]))
    nb = o.shape[0] // 2 + 1
    for key, v in (('fc_num', (fo * np.conj(ft)).real), ('fc_po', np.abs(fo) ** 2),
                   ('fc_pt', np.abs(ft) ** 2)):
        r[key] = np.bincount(kz, weights=(v * keep[None]).sum((1, 2)), minlength=nb)
    return r


def add(rows):
    out = {}
    for k in rows[0]:
        out[k] = (np.sum([np.asarray(r[k]) for r in rows], 0) if k.startswith('fc_')
                  else sum(r[k] for r in rows))
    return out


def numbers(s):
    base = sev.numbers({**{k: s[k] for k in sev.SUMS}, **{k: s[k] for k in
                        ('fc_num', 'fc_po', 'fc_pt')}})
    rng2 = (1.0 - FLOOR) ** 2
    out = dict(psnr=float(10 * np.log10(rng2 / max(s['se'] / s['n'], 1e-12))),
               corr=base['corr'], fz50=base['fz50'],
               z_res=float(TSTEP * 0.5 / base['fz50']),   # truth-grid period -> in-plane px
               false=base['false'], recall=base['recall'],
               bright_out=base['bright_out'], bright_truth=base['bright_truth'])
    n, mse = s['n_w'], s['se_w'] / s['n_w']
    cw = ((s['sot_w'] - s['so_w'] * s['st_w'] / n)
          / max(np.sqrt((s['soo_w'] - s['so_w'] ** 2 / n) * (s['stt_w'] - s['st_w'] ** 2 / n)), 1e-12))
    out.update(psnr_w=float(10 * np.log10(rng2 / max(mse, 1e-12))), corr_w=float(cw))
    return out


def spread(per_crop, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    draws = [numbers(add([per_crop[i] for i in rng.integers(len(per_crop), size=len(per_crop))]))
             for _ in range(n_boot)]
    return {k: float(np.nanstd([d[k] for d in draws])) for k in draws[0]}


# ------------------------------------------------------------------ driver

def run(method, epoch=None, limit=None, lag_sample=6, floor=-1.0, dataset='oai'):
    import tifffile
    global FLOOR
    FLOOR = floor
    root = os.path.join(env_path('DATASET'), dataset)
    files = val_files(root)[:limit]
    fn = (cubic if method == 'cubic' else None if method == 'truth'
          else Model(method, epoch, dataset=dataset))

    def outputs(path):
        t = tifffile.imread(os.path.join(root, 'gt', 'val', os.path.basename(path)))
        v = tifffile.imread(path)
        for y0, x0 in CROPS_XY:
            tc = t[:, y0:y0 + CROP_XY, x0:x0 + CROP_XY]
            if method == 'truth':   # truth on the output grid: plane 2m = slice m
                o = np.zeros((NT * TSTEP, CROP_XY, CROP_XY), np.float32)
                o[::TSTEP] = tc
                yield o, tc
            else:
                yield fn(v[:, y0:y0 + CROP_XY, x0:x0 + CROP_XY]), tc

    # pass 1: global Z offset on a sample (integer peak, then parabola refine;
    # the full fractional offset is removed at scoring time by output resampling)
    curves = [lag_curve(o, t) for p in files[:lag_sample] for o, t in [next(outputs(p))]]
    z_off_f = refine(np.mean(curves, 0))
    z_off = 0.0 if abs(z_off_f) < 0.05 else round(z_off_f, 2)
    if abs(z_off_f) >= LAGS[-1] - 1:
        print(f'WARNING: z_off {z_off_f:+.2f} near the search edge ({LAGS[-1]}) — widen LAGS')
    print(f'{method}: z_off {z_off_f:+.2f} output planes (applying {z_off:+.2f})')

    rows = []
    for i, p in enumerate(files):
        rows += [score_crop(o, t, z_off) for o, t in outputs(p)]
        if (i + 1) % 8 == 0:
            print(f'  {i + 1}/{len(files)} volumes')
    res = dict(method=method, epoch=epoch, n_volumes=len(files), n_crops=len(rows),
               z_off=z_off_f, floor=FLOOR,
               thresholds=dict(bright=BRIGHT, support=SUPPORT, reach=REACH),
               **numbers(add(rows)))
    res['se'] = spread(rows)
    out_dir = os.path.join(env_path('LOGS'), 'oai', 'eval')
    os.makedirs(out_dir, exist_ok=True)
    tag = (method.replace('/', '_') + (f'_e{epoch}' if epoch is not None else '')
           + (f'_f{abs(FLOOR):.1f}'.replace('.', '') if FLOOR > -1.0 else '')
           + ('' if dataset == 'oai' else '_' + dataset.replace('oai_', '')))
    with open(os.path.join(out_dir, tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(row(res))
    return res


def row(r):
    return (f"{r['method']:>24}{str(r['epoch'] or ''):>5} | z_res {r['z_res']:5.1f} px | "
            f"corr {r['corr']:.3f} (w {r['corr_w']:.3f}) | psnr {r['psnr']:5.1f} "
            f"(w {r['psnr_w']:5.1f}) | false {r['false']:.3f} recall {r['recall']:.3f} | "
            f"z_off {r['z_off']:+.2f}")


def table():
    files = sorted(glob.glob(os.path.join(env_path('LOGS'), 'oai', 'eval', '*.json')))
    print(f"{'method':>24}{'ep':>5} |")
    for f in files:
        print(row(json.load(open(f))))


def fig(method, epoch=None, floor=-1.0, vol=0, dataset='oai'):
    """Gate visualization: truth / cubic / method, XZ + one withheld XY plane."""
    import tifffile
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    global FLOOR
    FLOOR = floor
    root = os.path.join(env_path('DATASET'), dataset)
    p = val_files(root)[vol]
    name = os.path.basename(p)
    v = tifffile.imread(p)[:, 96:288, 96:288]
    t = tifffile.imread(os.path.join(root, 'gt', 'val', name))[:, 96:288, 96:288]
    model = Model(method, epoch, dataset=dataset)
    out_m = model(v)
    zc = refine(np.mean([lag_curve(out_m, t)], 0))
    om, tt, w = _grids(out_m, t, round(zc, 2))
    oc, _, _ = _grids(cubic(v), t, 0.0)
    y, vmax = 96, 0.4
    figp, axes = plt.subplots(2, 3, figsize=(16, 9))
    rows_ = [(tt[:, y, :], oc[:, y, :], om[:, y, :]),
             (tt[np.where(w)[0][len(np.where(w)[0]) // 2]],) * 1 + (oc[np.where(w)[0][len(np.where(w)[0]) // 2]], om[np.where(w)[0][len(np.where(w)[0]) // 2]])]
    titles = [('TRUTH (XZ)', 'CUBIC (XZ)', f'{method} e{epoch} (XZ, z_off {zc:+.1f})'),
              ('TRUTH withheld plane', 'CUBIC same plane', 'MODEL same plane')]
    for r in range(2):
        for ax, img, ti in zip(axes[r], rows_[r], titles[r]):
            ax.imshow(img, cmap='gray', vmin=FLOOR, vmax=vmax,
                      aspect=2.0 if r == 0 else 1.0, origin='lower' if r == 0 else 'upper')
            ax.set_title(ti, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
    plt.suptitle(f'{name} — central crop', y=0.99)
    plt.tight_layout()
    out_dir = os.path.join(env_path('LOGS'), 'oai', 'eval', 'fig')
    os.makedirs(out_dir, exist_ok=True)
    tag = (method.replace('/', '_') + (f'_e{epoch}' if epoch is not None else '')
           + ('' if dataset == 'oai' else '_' + dataset.replace('oai_', '')))
    path = os.path.join(out_dir, tag + '.png')
    plt.savefig(path, dpi=110)
    print('fig ->', path)
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'table', 'fig'])
    ap.add_argument('--method')
    ap.add_argument('--epoch', type=int, default=None)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--floor', type=float, default=-1.0)
    ap.add_argument('--dataset', default='oai')
    args = ap.parse_args()
    if args.cmd == 'run':
        run(args.method, epoch=args.epoch, limit=args.limit, floor=args.floor,
            dataset=args.dataset)
    elif args.cmd == 'fig':
        fig(args.method, epoch=args.epoch, floor=args.floor, dataset=args.dataset)
    else:
        table()
