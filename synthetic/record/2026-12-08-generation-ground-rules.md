# What the universe experiments taught us, and ground rules for phantom generation

2026-12-08. Distilled from: slate-11 (A–F families), the E/E2 saturation
analysis, the universe redesign (U-500), xrand2_r1/xrand4_r1 finals, and
the z_res spectral analysis. Numbers cited are z_res (px) unless noted.

## What we learned

1. **The acquisition window is part of the task.** E "failed" partly
   because 10.9% of its truth sat above the window ceiling — the model
   was graded against detail no observation could carry. E2 (same
   morphology, exposure fixed) recovered the comparison.
2. **Models learn the primitive span, not the dataset.** A–D were the
   same primitives reweighted; every arm, including the F-oracle,
   hit the same ~12.5 wall out-of-primitive (F-oracle on E2: 12.6).
   Adding more discrete families does not widen the span.
3. **A continuous randomized universe widens the span.** 500 cubes
   with per-block independent draws: E2 12.4 → 11.4/11.6 (both seeds),
   the wall replaced by a smooth scale ladder 7.4 / 9.4 / 11.4 / 16.2
   at ×1/×1.5/×2/×3. Outside the trained span (×3) decays — the
   trained span bounds generalization.
4. **Intensity–type decoupling prevents shortcuts.** Partial decoupling
   (per-type multipliers randomized, base levels distinct for realism +
   exposure budget) was enough: correlation-breaker probes held
   (Pdimfib 9.1–9.3, Pbriwall 9.5–9.7 at ×8 wall gain, beyond the
   trained ×4).
5. **z_res is content-dependent.** It is a coherence threshold against
   the truth's own axial spectrum: smooth ×2 morphology has ~2–3× less
   high-frequency power (periods ≤16 px: F 6.8% vs E2 2.9%), so z_res
   worsens even when reconstruction improves (E2 corr 0.945 > F 0.905;
   cubic also degrades 17.3 → 18.5). Compare z_res across models within
   one set; across sets use the panel (corr, recall, psnr) and
   content-normalized views (gain over cubic: F 9.9 vs E2 7.1; or a
   same-set oracle).
6. **Scale and spectral content were confounded.** Scaling Gaussian
   primitives smooths everything at once. Real data has fine detail
   inside large structures; the generator now draws an internal-texture
   axis (contrast, correlation length, slope) independent of scale.
7. **Selection protocol worked.** Selecting on U-val only, with E2/F/
   probes withheld to a pre-registered window, cost nothing: U-val
   tracked E2 monotonically, and the window was flat (8.3–8.6 over
   e220–290), so checkpoint choice was robust. Reporting (not
   selecting on) E2 during training is fine.
8. **Infra:** 4-GPU DDP + linearly scaled lr (0.001) reproduces the
   2-GPU recipe within 0.2 px on every set at ~2× speed — validated
   head-to-head; two seeds replicate the universe result.

## Ground rules for the generation process

- **R1 — Respect the window.** Truth above ceiling ≤1.5% of voxels,
  observed saturation ≤0.6%, every structure detectable (≥ ~5σ over
  noise). Enforced twice: exposure budget at draw time
  (`fb ≤ 2/(fd·s²)`, dilution floor), render-time gate with dim-retry.
- **R2 — Draw every attribute independently per block.** Composition,
  scale, per-type intensity, texture. No attribute may be predictable
  from another, except deliberate, documented realism priors (distinct
  per-type base brightness), each policed by a probe (R8).
- **R3 — Continuous universes, not discrete families.** Strata quotas
  only to guarantee tail coverage, never as identities.
- **R4 — Cover the test span.** Any attribute value a holdout tests
  must lie inside the trained span; outside-span probes are allowed
  but labeled extrapolation. (Scale span now ×0.7–2.0, matching the
  ×2 holdouts.)
- **R5 — Content must carry the metric.** A holdout scored by z_res
  must contain high-frequency axial content (internal texture);
  pair each textured holdout with a smooth control to separate
  "can't resolve" from "nothing to resolve".
- **R6 — Physics stays fixed and pinned.** degradation.json is
  hash-pinned; generation is never tuned against a withheld set.
- **R7 — Selection on in-distribution val only.** Withheld sets scored
  at a pre-registered window, once; cross-set claims use the metric
  panel + cubic/oracle normalization, never raw z_res alone.
- **R8 — Every design compromise gets a probe.** One-axis holdouts
  (scale ladder, dim-fibre, bright-wall) verify the model did not
  learn the shortcut the compromise allows.

## Current sampler state (synthetic_multi/build.py)

Scale s ×0.7–2.0 (thick stratum ×1.6–2.0); internal texture drawn per
block: contrast ×0.7–2.2 of base u[0.26,0.46] log-std, correlation
length ×0.6–2.4 of 2.5 px (≈1.5–6 px, independent of s), slope
×0.7–1.15 of 3.0. Intensity decoupling kept partial (user decision,
2026-12-08). Validated on 4 renders at s≈1.8–1.9: high-frequency
power (periods ≤16 px) now 4.0–10.6% vs 2.9% for smooth E2 (F: 6.8%)
— R5 satisfied at large scale. One strong-texture draw hit 10% raw
saturation pre-gate; the render-time dim-retry (which scales texture
peaks down with brightness) is now load-bearing, expect more retries
in the next build.
