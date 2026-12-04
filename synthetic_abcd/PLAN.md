# synthetic_abcd — clean one-morphology-per-dataset pipeline

Status: IMPLEMENTED 2026-12-04 (all datasets built + verified, mix view
checked; old synthF_multi data deleted for disk, module+config remain
reproducible). Deviation from plan: none.

Replaces the synthetic_multi family scheme (parent-mix d, subset
reporting) with a flat design: five datasets, each ONE morphology,
named by it. Separate folder, separate data root; synthetic/ and
synthetic_multi/ untouched.

## Datasets

| dataset | morphology (phantom variant) | train | val | truth | training role |
|---|---|---|---|---|---|
| A | balanced (variant A) | 134 | 8 | yes | supervised + self-supervised |
| B | dense fibre mesh (variant B) | 134 | 8 | yes | supervised + self-supervised |
| C | cell foam (variant C) | 134 | 8 | yes | supervised + self-supervised |
| D | blob-dominant (NEW variant D in this module's config: variant A base, blob_density median x4, fibre_density x0.5, blob_cluster 0.78) | 134 | 8 | yes | supervised + self-supervised |
| F | long smooth fibres (variant F, the THX10-like look) | 134 (deg only) | 24 | WITHHELD | self-supervised observations only |

- Block names carry the dataset letter: A00000..., F90000... No collisions.
- F val = 24 blocks to match the statistical weight of the old parent val
  (bootstrap spreads comparable in size, though NOT the same axis).
- F train blocks emit deg only (no gt files on disk for train split);
  F val emits deg + gt, and the gt directory is the firewalled truth.

## Physics and appearance

Identical to parent: render via synthetic.phantom imports, degrade with
the sha256-pinned synthetic/config/degradation.json, train widths drawn
from the parent width prior, val widths nominal (1.07). Same noise,
window, sampling (8i + 3.5). Verification reuses the synthetic_multi
check suite: A physics replay bit-identical, B determinism, C variant
purity + signature ratios, D appearance band vs real-calibrated stats,
E deg<->gt alignment, F hygiene.

## Training view and selection

- `Data/synthABCD_mix/`: symlink view. A-D train pairs (deg + gt),
  F train deg + shared constant -1 sentinel.tif as gt (the existing
  6-line mask in MScleanQDPSFX drops sentinel samples from the
  supervised L1 — mechanism already built, tested, committed).
- `val_ABCD/` (32 blocks pooled): ALL selection decisions — kills,
  cadence, epoch choice. Scored with the unmodified evaluate CLI
  via --root.
- Eval: F val (24 blocks) vs withheld truth. Pre-registered final
  number = plateau mean over e220-290. F truth never used for
  training, selection, or tuning.

## New axis + re-anchoring

F-val is a NEW measurement axis; 11.14 / 11.6 / 6.7 do not carry over.
Re-anchor once by scoring existing checkpoints on F-val: cubic,
r1ttur_r3 e260 (Track A), lat_r1 e240 (Track L), supnopsf (oracle).
These trained on F-dominant parent data, so they are advantaged
references: matching or beating them from A-D training is a strong
transfer result.

## Control knobs (one json: synthetic_abcd/sets.json)

| knob | default |
|---|---|
| dataset list + variant per dataset | A/B/C/D/F as above |
| per-dataset morph overrides | D's blob boost; editable |
| n_train / n_val per dataset | 134 / 8 (F: 134 / 24) |
| emit_gt per dataset | A-D yes, F train no / val yes |
| seeds (train/val per dataset) | 3000000+ block, disjoint from all prior |
| train_width / val_width | parent_draw / nominal |
| gt dtype | float16 |
| degradation config | synthetic/config/degradation.json (sha-pinned) |
| workers | 16 |

## Cost and disk

~45 min build (16 workers). ~80 GB (float16 gt dominates; F adds
little: no train gt). Free space is ~70 GB after the synthetic_multi
rebuild, so Data/synthF_multi (~57 GB) is deleted BEFORE the build —
it is reproducible from committed config (synthetic_multi stays in the
repo, data regenerable at ~30 min).
