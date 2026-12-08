# Phantom universe redesign — plan (discussion draft)

Date: 2026-12-07 · branch `syth_supervised` · follows the slate-11 /
E / E2 analyses (`2026-12-05-slate11-summary.md`, running log
"E holdout", "E2 holdout" and oracle-on-E2 sections).

## Why redesign

Four defects of the current universe, each now backed by a measurement:

1. **Intensity encodes structure type.** Fibres ~120 counts, blobs
   ~130, walls ~10–30, background ~20; thick processes explicitly
   dimmed (`fibre_thick_dim` 0.7); bead gain tied to fibre brightness.
   A model can select its structural prior from brightness alone and
   never be caught by our current eval sets, because every set obeys
   the same coupling. Untested shortcut risk for stage 5 (real data
   with dim fibres / bright walls).
2. **Scale is effectively constant.** All of A–D and F share the same
   fibre-radius prior (median 1.5–1.6 px). The per-instance lognormal
   tail (σ 0.65 → p99 ≈ 7 px) means thick fibres exist in training but
   are rare and never block-dominant — and transfer to ×2 radius broke
   anyway (E2: every model, including the F oracle, plateaus at
   ~12.5 px vs ~6.2 in-span). Span without coverage density is not
   coverage.
3. **No window hygiene.** Nothing constrains rendered intensities to
   the acquisition window (lo 99 / hi 673 counts, fitted on real
   stacks). E put 10.9% of truth above the ceiling and saturated 9.5%
   of the observation before anyone noticed; even F has ~1% truth
   above ceiling. At the other end, cell walls peak at 8–32 counts
   over a ~20-count background — SNR ~1–4 against shot+read noise
   (σ ≈ 7 counts), i.e. decorative, arguably unlearnable content.
4. **Named families carry no information the model uses.** Slate 11:
   morphology tax ≈ 0 (A–D-trained ≈ F oracle on F). Oracle-on-E2:
   the F oracle equals the A–D arms out-of-primitive too (12.6 vs
   12.4–13.3). The model only ever responded to the primitive
   distribution; the A/B/C/D mixture labels were organizational.

## Design

### Training set: one continuous sampler ("universe"), no named families

Each training cube independently draws, from broad priors, with all
draws logged in the manifest:

- **Composition**: density per structure type (fibres, cells/foam,
  blobs), each from a wide prior *including zero* — pure-fibre,
  pure-foam, empty-ish and mixed cubes all occur.
- **Scale**: a per-type, per-block multiplier, log-uniform ~×0.7–×2.5
  (fibre radius; blob radius; wall width; cell size), on top of the
  existing per-instance spread. Whole blocks of thick tubes / big
  bodies / wide walls occur routinely, not only as tail accidents.
- **Intensity**: per-type brightness drawn from overlapping supports —
  dim fibres, bright walls, faint blobs are all legal. Remove
  structural couplings (`fibre_thick_dim`; bead gain proportional to
  fibre brightness → draw independently). Realistic correlations are
  *evaluation* content, not training content: the training set's job
  is to deny the shortcut.
- Texture/background params as today (already per-block priors).

### Window gate (build-time, every block)

After rendering + degrading, assert and record:

- **Saturation**: truth p99.9 and observation p99.9 below the window
  ceiling with margin (target: truth>ceiling ≤ ~1%, observation
  saturated ≤ ~0.3% — the F regime); otherwise rescale brightness
  draws or resample the block.
- **Detectability**: each present structure type's peak ≥ ~5σ of local
  noise (shot+read at that level). No decorative content.
- Manifest records per-block %>ceiling, %<floor-SNR, and all draws.

### Evaluation: frozen named probe sets, one axis each

Eval-only, 24 blocks each, built once, truth withheld as for F:

| probe | axis | expectation if model is honest |
|---|---|---|
| P-in | in-distribution draw | matches selection-set score |
| P-s15 / P-s2 / P-s3 | scale ×1.5 / ×2 / ×3 (window-gated, replaces E/E2 role) | graceful within trained span (≤×2.5), degrades beyond |
| P-dimfib / P-briwall | correlation-breaking: fibres at wall brightness / walls at fibre brightness | no collapse — else the model was reading intensity, not shape |
| F (unchanged) | realistic application anchor | ≥ current 6.2–6.5 |

The probes replace what the family comparisons used to diagnose; they
make shortcut reliance *measurable* instead of hoped-absent.

### What stays

Physics (degradation.json, hash-pinned), the pair-building machinery,
the evaluation protocol (pre-registered windows, selection never on
probe sets), the oracle anchors on F.

## Runs (need approval)

| name | description | epochs | expected time |
|---|---|---|---|
| build xuniverse | sampler + gate in build machinery; ~500 train cubes + probe sets | — | ~2 h build |
| xrand | xsuponly recipe (winner, no adv/replay) on the randomized universe; probe cadence at e50/100/150/200+ | 300 | ~18 h, 2 GPUs |

**Launch note (2026-12-07 evening).** xrand_r1 launched on 2 GPUs,
then stopped at e54 and relaunched as **xrand4_r1** on 4 GPUs
(user call, after a scaling test showed ~86% DDP efficiency).
4-way DDP doubles the effective batch (b=1 per rank, 2→4 ranks), so
the lr is scaled linearly: `--lr 0.001` (was 0.0005; lr_g_factor 0.5
unchanged → generator lr 5e-4). 125 steps/epoch at ~1:38/epoch →
~8.2 h to e300. The abandoned 2-GPU run's e10–e50 checkpoints stay
at `logs/synthU/.../xrand_r1` as a reference. Everything else —
selection on U-val only, E2/F/probes withheld to the e220–290
window — is unchanged, but note the recipe now differs from the
slate-11 arms in effective batch and lr, so cross-slate comparisons
carry that caveat.

**xrand2_r1 (2026-12-07, later the same evening).** User-requested
companion run on GPUs 6,7: the exact original 2-GPU recipe
(lr 0.0005, 250 steps/epoch, ~2:56/epoch → ~14.7 h to e300), fresh
cold start under its own prj. Six cards now in use. This makes the
pair a direct 2-GPU vs 4-GPU recipe comparison on identical data:
xrand2_r1 is the slate-11-comparable arm; xrand4_r1 is the scaled
arm. Cadence gates (e50/100/150/200, U-val only) run for both on a
free card (4 or 5).
| probes on old arms | P-s*, P-dimfib/P-briwall scored on existing e220 arms + F oracle (baseline for "what the old universe taught") | — | ~20 min each |

Success criterion: xrand ≈ oracle on F (≤0.5 px gap) **and** no
cliff on P-s2 (≥ the old arms' 12.4) **and** no collapse on the
correlation-breaking probes. That combination — not any single number
— is what "learned the physics, not the dataset" means, and is the
stage-5 (real THX10) prerequisite.

## Cadence results (selection on U-val; E2 reported, never used for selection)

| epoch | x4 U-val | x4 E2 | x2 U-val | x2 E2 |
|---|---|---|---|---|
| 50 | 9.7 | 12.7 | 9.1 | 12.1 |
| 100 | 8.9 | 12.0 | 8.7 | 11.7 |
| 150 | 8.7 | 11.7 | 8.5 | 11.6 |
| 200 | 8.6 | 11.6 | 8.4 | 11.6 |
| 290 (final) | 8.4 | 11.6 | 8.3 | 11.4 |

E2 scored retroactively from saved checkpoints after the user asked
for runtime E2 visibility; it tracks U-val monotonically and crosses
the old 12.4 wall between e50 and e100 in both arms.

## Final scoring — xrand4_r1 (pre-registered window, selection on U-val only)

U-val across e220–290 was flat (z_res 8.4–8.6, psnr 25.02–25.06);
best epoch **e290** (z_res 8.4). Withheld sets scored once, at e290:

| set | z_res (px) | psnr | corr | reference |
|---|---|---|---|---|
| F (×1, in old primitive) | **7.4** | 25.52 | 0.905 | oracle 6.0, F-trained xsuponly 6.25, cubic 17.3 |
| Ps15 (×1.5) | 9.4 | 22.00 | 0.936 | — |
| E2 (×2) | **11.6** | 24.84 | 0.945 | old arms 12.4–13.3, F-oracle 12.6, cubic 18.5 |
| Ps3 (×3, outside ×0.7–2.5 span) | 16.2 | 22.33 | 0.942 | extrapolation probe |
| Pdimfib (dim fibres) | 9.1 | 30.85 | 0.859 | correlation breaker — no collapse |
| Pbriwall (bright walls) | 9.7 | 18.47 | 0.869 | correlation breaker — no collapse |

Reading: the binary in/out-of-primitive wall is gone. The scale
ladder degrades smoothly (7.4 → 9.4 → 11.6 → 16.2) instead of
cliffing to ~12.5 for everything non-F; E2 11.6 beats every
F/A–D-trained model including the F oracle (12.6). Cost: F itself
is 7.4 vs the specialist's 6.25 — a 1.15 px generalist tax, short
of the ≤0.5 px criterion. Both correlation breakers hold up, so the
intensity–type decoupling did its job. Ps3 at 16.2 confirms the
trained scale span (×0.7–2.5) bounds generalization — if ×3 matters,
widen the span. **xrand2_r1 (2-GPU control) finals, e290** (U-val window flat
8.3–8.5, best e290 at 8.3): F **7.4**, Ps15 9.5, E2 **11.4**,
Ps3 16.2, Pdimfib 9.3, Pbriwall 9.5. The two arms agree within
0.2 px on every set. Conclusions: (1) the 4-GPU + doubled-lr recipe
is a faithful replacement for the 2-GPU recipe — same finals at
~2× wall-clock speed; (2) the F→E2 gap (7.4 → 11.4/11.6) is
recipe-independent, i.e. a property of the data/physics, not the
optimizer; (3) treated as two seeds, the universe result replicates.

## Open questions (to settle before building)

1. How far to push intensity–type independence: full independence vs
   partial (keep mild realistic correlation, rely on probes to verify
   no reliance). Full is cleaner; partial is closer to real data.
2. Scale-multiplier range: ×0.7–×2.5 covers E2 (×2) with margin but
   not E3 (×3) — do we want ×3 inside or outside the trained span?
   (Outside keeps one extrapolation probe meaningful.)
3. Gate thresholds: proposed truth>ceiling ≤1%, obs-sat ≤0.3%,
   detectability ≥5σ — tune to F's measured regime or stricter?
4. Keep the 134 F observations in the training mix (xsup-style adv
   term bought nothing; propose dropping → pure xsuponly recipe)?
5. Dataset size: 500 cubes (~3.7× current 536-pair mix) vs more;
   render cost ~80 s/block, so 500 ≈ 2 h on 24 workers.
