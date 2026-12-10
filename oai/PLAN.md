# oai/ — OAI DESS knee MRI as a self-supervised iso-SR problem (PLAN, for review)

Status: DRAFT 2026-12-10. Generation/prep only; no training, no model
changes, no edits to any parent module.

Deviation from draft (2026-12-10, at build): the window rule is
W = MAX over volumes of per-volume p99.5, not median of p99.9. The full
corpus's p99.9 spread (165–407) is far wider than the 30-volume sample
suggested, and the median rule clipped up to 2.1% of the brightest
volumes' voxels — over the 0.5% budget check D enforces. The max-p99.5
rule is the smallest global window that caps every volume's clipping at
0.5% by construction. Still one global window for all products.

## Purpose

Turn the OAI DESS baseline corpus (`/home/gary/workspace/Data/dess0/train/a/`:
1,191 uint16 TIFFs, (160, 384, 384) = (Z, Y, X), 597 subjects × LEFT/RIGHT,
voxel z:x:y = 2:1:1) into a THX10-shaped training set by decimating Z by 4:
(40, 384, 384) at 8:1:1, the exact geometry and uprate of the canonical
`skipU_qd` recipe. Unlike THX10, the dropped planes are *real* ground truth:
the self-supervised model can be scored against actual withheld data on the
target domain, not only synthetic proxies.

## Design rule: write what the dataloader already eats, touch nothing else

THX10 training data is float32 TIFFs pre-normalized to [-1, 1] in
`train/<dir>/` + `val/<dir>/`; `--nm 11g` applies floor+gamma on top.
`oai/build.py` writes exactly that, so `train.py`, `dataloader/`, `models/`,
`networks/`, `cfg/` are consumed unchanged — the run is CLI args only.
Footprint outside `oai/`: one `inference/registry.py` entry later, only
if a checkpoint is promoted (the `synth_r1ttur_r3` precedent).

## Module layout

```
oai/
  PLAN.md / README.md
  build.py      # raw → window → decimate → split → $DATASET/oai/ + manifest
  verify.py     # checks A–E below
  evaluate.py   # scores predictions against withheld true planes
```

## Data layout (under $DATASET/oai/ = /home/gary/workspace/Data/oai/)

```
train/a/<pid>_00_<SIDE>.tif   # (40, 384, 384) float32 [-1, 1], z[::4]   (~27 GB)
val/a/<pid>_00_<SIDE>.tif     # same                                      (~1 GB)
gt/val/<pid>_00_<SIDE>.tif    # (160, 384, 384) float32 [-1, 1], val only (~5 GB)
manifest.json                 # window W, clip fraction, split seed, per-file
                              # source path, excluded files, z offset
```

Train-side truth is NOT stored (would be ~107 GB); it is regenerable from
the raw corpus with the manifest's window, if a supervised rotation ever
wants it.

## Normalization: one global window (user decision, 2026-12-10)

- W = max over all volumes of per-volume p99.5 (see Deviation note: the
  smallest global window that caps every volume's clipping at 0.5%).
  Computed once over the full corpus at build time, recorded in the
  manifest, used for every volume, train and val alike:
  `clip(v, 0, W) / W * 2 - 1`.
- Rationale: per-volume medians vary only ~2× (30–65) so a global window
  keeps intensities comparable across volumes AND puts the noise band at
  one consistent normalized level — `--gamma_lo`'s flat-clip then behaves
  uniformly. Inference on a new volume is well-defined without stats.
- Hot voxels (per-volume max up to ~3,100) are clipped; build prints the
  clipped fraction (expected ~0.1%, R1-style check: report, don't hide).

## Decimation and alignment arithmetic

- `z[::4]` from offset 0 (recorded in manifest). Decimation, not slab
  averaging: retained planes are bit-identical to original planes (after
  the shared normalization), matching the plane-sampling convention of
  `synthetic/` and making truth alignment exact.
- Alignment: input slice k = original slice 4k; at uprate 8, output plane
  j sits at original-slice coordinate j/2. So original slice m ↔ output
  plane 2m exactly, for all m in 0..159; the 320-plane output covers the
  full stack. Evaluation compares planes 2m vs original slice m for
  m ≢ 0 (mod 4) — the 120 withheld planes per volume; m ≡ 0 (mod 4)
  planes are input-consistency checks, not scores.
- The truth itself is band-limited at the original 2:1 axial resolution,
  so scores measure recovery *up to the native resolution* — which is the
  task. (The output z grid at j/2 original-slice spacing is exactly
  in-plane-isotropic, since original z was 2:1.)

## Split: by subject, seeded

- Unit is the subject id (first token of the filename), never the file:
  LEFT/RIGHT of one subject stay on the same side of the split.
- 24 val subjects (≈48 volumes, THX10 had 73), drawn by seeded shuffle of
  the sorted subject list; the rest (≈573 subjects, ≈1,142 volumes) train.
- Exclusion: `9860568_00_LEFT.tif` (155 slices, sole shape outlier) is
  dropped; its subject is pinned to train so the odd file can never
  contaminate val.

## Verification (oai/verify.py)

- A. Shapes/dtypes/ranges: every product (40|160, 384, 384) float32 in
  [-1, 1]; counts match manifest.
- B. No split leakage: train ∩ val subject ids = ∅; excluded file absent.
- C. Decimation fidelity: for sampled volumes, product plane k equals
  normalized original plane 4k bit-exactly; gt/val equals normalized
  original stack.
- D. Window sanity: recompute per-volume p99.9 on a sample, confirm W is
  the corpus median within tolerance; clipped fraction ≤ 0.5%.
- E. Appearance: per-volume median/p99 distribution of products matches
  the raw corpus stats under the recorded window (no volume silently
  rescaled).

## Training protocol (NOT part of this module)

The canonical THX10 command with `--dataset oai/ --direction a/`:
uprate stays 192/24 = 8, cropz 24 ≤ 40. The only knobs expected to need
retuning are data-side: `--gamma`/`--gamma_lo` were tuned for
dark-background microscopy; MRI's intensity histogram differs. Selection
on val self-supervised metrics only (R7); withheld-truth scores are
reporting until a pre-registered readout.

## Evaluation (oai/evaluate.py)

Runs the model on val/a volumes, compares output plane 2m against
gt/val slice m over the 120 withheld m per volume: the campaign panel
(z_res spectral coherence, corr, psnr, cubic baseline for gain
normalization), importing metric code from `synthetic/evaluate.py` where
it is set-agnostic rather than forking it. Alignment is exact (above),
so no resample-shift machinery is needed.

## Open items

- Exact val subject count (24 proposed) and split seed — fixed at build.
- `--gamma`/`--gamma_lo` for MRI: first training run will say.
- Later option: store train-side truth for a supervised arm (the
  syth_supervised protocol with OAI as target domain d).
