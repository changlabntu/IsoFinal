# synthetic_multi/ — multi-family synthetic dataset generation (PLAN, for review)

Status: IMPLEMENTED 2026-12-03 (branch synthetic_multi) — families a/b/c
built (142 blocks each: 134 train + 8 val, ~19 GB each) and verified A-F;
d = parent synthF, external. Generation only; no training, no eval
changes, no edits to synthetic/. Deviations from the draft: the
supervised-target product is named train/gt (parent gt_train/loader
`deg_gt` convention) rather than gt8x; val blocks are named <fam>9NNNN;
val gt .npz scene metadata is not emitted (manifest params/n_fibres
cover check C). Verified morphology ratios vs parent: a fibre density
0.51 / cell 1.45; b fibre 1.97 / cell 0.78; c blob 3.75 / fibre 0.60.
Appearance within 10-24%% of parent val on all gated stats.

## Purpose

Generate N morphology families that share the parent physics exactly (one
`synthetic/config/degradation.json`: PSF transfer, noise model, window, 8x
plane sampling at 8i) and differ only in specimen morphology. The module
produces data *products* per family — degraded stacks, optional truth
targets, val splits with truth — and assigns no roles: which family plays
supervised source vs held-out test (d) is decided at training time by which
products a run consumes. Any family can be d in a later rotation.

Motivating protocol (training side, NOT part of this module): train one
model across families — supervised loss on paired (deg, truth) from a/b/c,
self-supervised loss on deg from a/b/c/d — and evaluate on d against
withheld truth, never using d's truth for training, checkpoint selection,
or hyperparameter tuning. d stands in for real THX10 ("no truth from the
target domain"), and the d-val readout lands on the same axis as every
campaign number (Track A 11.14, Track L 11.6, oracle 6.7).

## Design rule: import physics, own everything else

- Imports, never forks: `synthetic.phantom.generate` (scene rendering),
  `synthetic.phantom.degrade` + `synthetic.phantom.build_dataset.
  degrade_block` (blur/sampling/noise/window), and the parent
  `config/degradation.json` — pinned by path AND content hash recorded in
  every manifest. Same code path = same physics by construction.
- Owns: family configs, seed scheme, manifests, CLI, verification, data
  root. Zero edits to `synthetic/`; nothing here is imported back by the
  parent pipeline.

## Module layout

```
synthetic_multi/
  families.json      # the control surface (all knobs below)
  build.py           # python -m synthetic_multi.build --family a | --all [--workers K]
  verify.py          # checks A-F per family
  README.md
```

## Data layout (per family, under Data/synthF_multi/<fam>/)

```
train/deg/<fam>NNNNN.tif     # (48, 384, 384) degraded, per-block width draw
train/gt8x/<fam>NNNNN.tif    # optional: isotropic truth targets at plane 8i
val/deg/<fam>NNNNN.tif       # degraded, fixed nominal width (parent-val convention)
gt/val/<fam>NNNNN.tif        # truth, always kept for val (scoring)
manifest.json                # per-block seed, params, width, products, config hash
```

Block names carry the family prefix — no collisions; loaders can mix
families in one folder view by symlink/copy without renaming.

## Defaults instantiated for the current protocol

| family | morphology (pure-variant split, 2026-12-03 revision) | train | gt8x | val |
|---|---|---|---|---|
| a | cell foam, pure variant C: strong walls (wall_gain 3.5x parent mix), small cells, few fibres | 134 | yes | 8 |
| b | dense fibre mesh, pure variant B: fibre_density 2.7x parent mix, weak walls | 134 | yes | 8 |
| c | blob-dominant, pure variant A + mults (blob_density x4 -> 10x parent mix, fibre x0.5) | 134 | yes | 8 |
| d | parent synthF, unchanged, external root — F-dominant mix; the F look (long smooth wrapped fibres) appears in NO training family | — | — | — |

Revision note: the first instantiation kept the parent's 60%-F variant mix in
every family and only multiplied priors, which left a/b/c/d visually near-
identical (multipliers smaller than the priors' own per-block lognormal
spread, sigma 0.5-0.7). Families are now split by variant composition — a
knob that needed no code change (`variants` is per-family in families.json).

- a/b/c val pooled = `val_abc` (24 blocks) for training-side selection.
- Appearance (brightness level, window regime) held at parent values for
  all families; exact multipliers editable in families.json before build.
- Cost: ~50 GB (float16 gt8x dominates), no GPU; parallel over CPU cores.
  Build measures one block first and reports the real estimate before the
  full run.

## Verification (verify.py, per family, before anything consumes it)

- A physics identity — one block degraded via this module vs parent
  `degrade_block` directly: bit-identical.
- B determinism — rebuild any block: bit-identical.
- C morphology moved — structural descriptors (fibre count/radius from
  scene metadata, XY spectrum slope, truth bright-fraction) shifted in the
  intended direction vs parent; a same-params control rebuild matches
  parent within sampling noise.
- D appearance held — raw-count intensity stats (percentiles, clip
  fractions, noise band) within tolerance of parent val; spectral /
  z-correlation drift reported as descriptors, not gated (they
  legitimately encode morphology).
- E sup-target alignment — deg slice i <-> gt8x plane 8i correlation test
  (the slate-9 loader check, rerun per family).
- F hygiene — no writes outside Data/synthF_multi/, no name collisions,
  degradation-config hash matches the parent's.

## Control knobs (families.json unless noted)

| # | knob | default | controls |
|---|---|---|---|
| 1 | family list | a, b, c (+ d external) | number of datasets — add/remove/duplicate entries; each independent |
| 2 | `morph` dict per family | the three presets | any `generate.py` scene parameter (densities, radii, cell scale, blob weights, contrasts, ...) |
| 3 | `n_train` per family | 134 | data per set (train) |
| 4 | `n_val` per family | 8 | data per set (val, with truth) |
| 5 | `emit_gt8x` per family | true for a/b/c | whether train truth targets are written |
| 6 | `gt_dtype` | float16 | truth-target precision vs disk |
| 7 | `train_width` | parent draw [0.96, 1.19] | per-block kernel-width policy for train (range or fixed) |
| 8 | `val_width` | 1.07 fixed | width policy for val |
| 9 | `seed_base` + `family_salt` | auto, disjoint | reproducibility; independence across families and from parent |
| 10 | `appearance` overrides | held to parent | deliberate brightness/level/window-regime shifts per family |
| 11 | `noise` / `artefacts` toggles | on (parent behavior) | clean-acquisition diagnostic variants |
| 12 | `degradation_config` | parent JSON | swap physics wholesale (e.g., refitted PSF); recorded via hash |
| 13 | `--workers` (CLI) | 12 | build parallelism |
| 14 | block geometry | fixed 384^3 / 48 slices | NOT a knob — matching the parent loader/eval is a constraint |

## Out of scope (separate steps after this module is built and verified)

1. Training mechanics for the mixed supervised + self-supervised run
   (per-sample sup masking; proposed separately as a slate).
2. Cross-scoring existing models on family val sets (small `--root`
   adapter around evaluate.py).
3. Leave-one-out rotations and train-sized expansions of any family
   (same config format, bigger n_train).
