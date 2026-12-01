"""Overlay comparison: best supervised (supnopsf_r1 e280, oracle) vs best
unsupervised (r1ttur_r3 e260 = synth_r1ttur_r3) vs cubic interpolation.

Top: axial coherence transfer curves rebuilt from the saved eval sums
(identical to the scored fz50/z_res). Bottom: XZ slice panels from one
val crop, same model calls as evaluate.Model.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/home/gary/workspace/IsoFinal')
from synthetic import evaluate as ev

EVAL = '/home/gary/workspace/IsoFinal/synthetic/out/eval'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'overlay_sup_vs_unsup.png')

# ---- coherence curves from the saved per-block sums (exactly numbers()) ----
def curve(tag):
    d = json.load(open(os.path.join(EVAL, tag + '__val.json')))
    num = np.sum([np.asarray(b['fc_num']) for b in d['per_block']], 0)
    po = np.sum([np.asarray(b['fc_po']) for b in d['per_block']], 0)
    pt = np.sum([np.asarray(b['fc_pt']) for b in d['per_block']], 0)
    fc = num / np.maximum(np.sqrt(po * pt), 1e-30)
    fz = np.arange(len(fc)) / (2.0 * (len(fc) - 1))
    return fz, fc, d['z_res']

methods = [
    ('MScleanQDPSFX_supnopsf_r1_e280', 'Supervised oracle (supnopsf_r1 e280)', '#2a78d6'),
    ('MScleanQDPSFX_r1ttur_r3_e260', 'Unsupervised best (synth_r1ttur_r3 e260)', '#eb6834'),
    ('cubic', 'Cubic interpolation', '#8a8a85'),
]
curves = {t: curve(t) for t, _, _ in methods}

# ---- XZ panels: run both models on one val crop ----
deg = ev.degradation()
bl = ev.blocks('/home/gary/workspace/Data/synthF', 'val')
b = bl[0]                                   # v00000
import tifffile
v = tifffile.imread(b['deg'])
crop = ev.CROPS[0]
cin = v[crop[0]:crop[0] + ev.CROP_Z, crop[1]:crop[1] + ev.CROP_XY, crop[2]:crop[2] + ev.CROP_XY]
wx, wy = ev.resample_shift(b['seed'], deg)
truth = np.clip(ev.truth_aligned(b['truth'], crop, deg, 0.0, wx, wy), -1, 1)

import torch
outs = {}
for name, ep in (('MScleanQDPSFX/supnopsf_r1', 280), ('MScleanQDPSFX/r1ttur_r3', 260)):
    torch.manual_seed(0)
    m = ev.Model(name, ep)
    outs[name] = m(cin)
    del m
    torch.cuda.empty_cache()
cub = ev.cubic(cin)

# pick the XZ plane with the most truth structure in the scored interior,
# then zoom to the densest WIN x WIN (z, x) window of that plane
from scipy import ndimage as ndi
WIN = 96
inner_y = slice(ev.MARGIN_XY, ev.CROP_XY - ev.MARGIN_XY)
y_best = int(np.argmax((truth[:, inner_y, :] > ev.BRIGHT).sum(axis=(0, 2)))) + ev.MARGIN_XY
plane = truth[:, y_best, :] > ev.BRIGHT
dens = ndi.uniform_filter(plane.astype(np.float32), size=WIN, mode='constant')
lo_z, hi_z = ev.MARGIN_Z + WIN // 2, ev.NZ - ev.MARGIN_Z - WIN // 2
lo_x, hi_x = ev.MARGIN_XY + WIN // 2, ev.CROP_XY - ev.MARGIN_XY - WIN // 2
sub = dens[lo_z:hi_z, lo_x:hi_x]
zc, xc = np.unravel_index(np.argmax(sub), sub.shape)
zs = slice(lo_z + zc - WIN // 2, lo_z + zc + WIN // 2)
xs = slice(lo_x + xc - WIN // 2, lo_x + xc + WIN // 2)
panels = [
    (np.clip(cub, ev.FLOOR, 1)[zs, y_best, xs], 'Input, cubic along Z\n(z_res 17.2 px)'),
    (np.clip(outs['MScleanQDPSFX/r1ttur_r3'], ev.FLOOR, 1)[zs, y_best, xs],
     'Unsupervised best\n(z_res 11.1 px)'),
    (np.clip(outs['MScleanQDPSFX/supnopsf_r1'], ev.FLOOR, 1)[zs, y_best, xs],
     'Supervised oracle\n(z_res 6.7 px)'),
    (np.clip(truth, ev.FLOOR, 1)[zs, y_best, xs], 'Truth'),
]

# ---- figure ----
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.edgecolor': '#c8c7c0', 'axes.labelcolor': '#333',
                     'xtick.color': '#555', 'ytick.color': '#555'})
fig = plt.figure(figsize=(11, 8.6), facecolor='white')
gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1], hspace=0.34, wspace=0.08,
                      left=0.07, right=0.97, top=0.90, bottom=0.07)

ax = fig.add_subplot(gs[0, :])
for tag, label, color in methods:
    fz, fc, zr = curves[tag]
    ax.plot(fz, fc, color=color, lw=2,
            label=f'{label} — z_res {zr:.1f} px')
    f50 = 0.5 / zr
    ax.plot([f50], [0.5], 'o', color=color, ms=7, mec='white', mew=1.5, zorder=5)
ax.axhline(0.5, color='#b9b8b1', lw=1, ls=(0, (4, 3)))
ax.text(0.251, 0.5, '50% transfer', va='center', fontsize=8.5, color='#777')
ax.axvline(0.0625, color='#b9b8b1', lw=1, ls=(0, (1, 2)))
ax.text(0.0635, 0.97, 'z_res 8 = sampling Nyquist', fontsize=8.5, color='#777', va='top')
ax.set_xlim(0, 0.25)
ax.set_ylim(-0.05, 1.02)
ax.set_xlabel('axial frequency (cycles/px)')
ax.set_ylabel('coherence with truth')
ax.set_title('Axial spectral transfer on val (24 blocks) — dots mark the 50% crossing that defines z_res',
             fontsize=11, color='#222', pad=10)
ax.legend(frameon=False, loc='upper right', fontsize=9.5)
ax.grid(axis='y', color='#eeede8', lw=0.8)
ax.spines[['top', 'right']].set_visible(False)

for i, (img, title) in enumerate(panels):
    axi = fig.add_subplot(gs[1, i])
    axi.imshow(img, cmap='gray', vmin=ev.FLOOR, vmax=1.0, aspect='equal',
               interpolation='nearest')
    axi.set_title(title, fontsize=9, color='#333')
    axi.set_xticks([]); axi.set_yticks([])
    for s in axi.spines.values():
        s.set_color('#c8c7c0')
    if i == 0:
        axi.set_ylabel(f'XZ slice, {b["name"]} y={y_best}\n({WIN}×{WIN} px, Z vertical)',
                       fontsize=8.5, color='#555')

fig.suptitle('Isotropic 8× axial super-resolution: supervised ceiling vs unsupervised best',
             fontsize=13, color='#111', y=0.965)
fig.savefig(OUT, dpi=170)
print('saved', OUT)
