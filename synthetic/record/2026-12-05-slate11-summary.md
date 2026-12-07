# Slate 11 summary — A–D supervised transfer to F, and the E holdout drop

Date: 2026-12-05 · branch `syth_supervised` · machine brcb (8× A6000)
Full running log: `2026-11-26-stage4-next-models.md`. Dataset protocol:
`synthetic_abcd/` (spec `sets.json`, builder reused from
`synthetic_multi/build.py`).

## Question

Does supervised axial super-resolution (8×) learned on paired phantoms
of one morphology transfer to a *different* morphology with the same
imaging physics — or does it just memorize morphology priors?

## Setup

- **Training data**: families A (balanced), B (dense fibre mesh),
  C (cell foam), D (blob-dominant) — 134 supervised pairs each, mixed
  view `synthABCD_mix` (536 pairs) plus 134 F degraded observations
  with sentinel gt (no truth). Selection only on val_ABCD (32 blocks).
- **Evaluation axis**: F (long smooth wrapped fibres, THX10-like),
  24 val blocks, truth withheld from all training/selection/tuning.
  Final = mean z_res over checkpoints e220–290, pre-registered before
  any F scoring.
- **Arms** (winner recipe, MScleanQDPSFX, lamb_sup 10, 300 epochs):
  - `xsuponly`: `--adv 0 --lamb 0` — pure supervised regression on
    A–D; F samples contribute **zero gradient**.
  - `xsup`: `--lamb 0` — adds the adversarial term on F observations.
  - `xpsf`: lamb 5 — adds PSF replay.
- z_res = half-period (px) at 50% axial spectral coherence vs aligned
  truth; lower is better; campaign milestone < 8.

## Final results on F (pre-registered window, official)

| method | z_res | psnr | note |
|---|---|---|---|
| oracle (F-supervised, slate 9) | 6.0 | 25.0 | upper anchor |
| **xsuponly** | **6.25** (6.2–6.4) | 24.95 | 0.25 px from oracle, zero F gradient |
| **xsup** | **6.47** (6.3–6.5) | 24.64 | F-adv term buys nothing (small cost) |
| **xpsf** | **7.20** (7.2–7.2) | 24.20 | replay = flat 1 px tax |
| Track A (adversarial, F-dominant) | 11.4 | — | prior best non-oracle |
| Track L (lateral self-sup) | 12.2 | — | |
| cubic | 17.3 | — | floor |

**Milestone met**: first non-oracle z_res < 8 on never-paired F, all
three arms, plateau-stable (≤ 0.2 px spread), false 0.000–0.002,
z_off ≤ 0.05 (no-replay arms). Morphology tax ≈ 0: each arm scores on
F what it scores on its own seen-morphology selection set.

## The similarity challenge and the E holdout

User challenge: is this transfer, or are A–D (especially B's fibre
mesh) simply too similar to F? Visual check confirmed the concern has
teeth: at the network's 128 px crop scale, B and F fibre *segments*
share identical radius/brightness priors; F is distinctive mainly at
mesoscale (length 300–3000 px, persistence, wrapping, low clutter).

**E holdout** (eval-only, built 2026-12-05): variant F morphology with
every fibre radius ×2 (`fibre_radius` 1.5→3.0 px median,
`fibre_thick_radius` 4→8, `fibre_radius_max` 8→16) via `morph_mult`;
identical degradation (hash-pinned); 24 val blocks, fresh seeds; no
training family contains fibres anywhere near this thick. Scored on
the existing e220 checkpoints — no retraining.

| method | z_res on E | z_res on F | psnr on E |
|---|---|---|---|
| xsup | 12.1 | 6.3 | 18.3 |
| xsuponly | 12.9 | 6.2 | 16.8 |
| xpsf | 13.9 | 7.2 | 17.6 |
| cubic | 20.3 | 17.3 | 15.7 |

### The performance drop, quantified

- **In-primitive (F)**: models close **~64%** of the cubic gap
  (17.3 → 6.2–6.5), landing 0.25 px from the oracle.
- **Out-of-primitive (E)**: models close **~40%** of the cubic gap
  (20.3 → 12.1–13.9). Absolute z_res roughly doubles (6.2 → 12.9 for
  xsuponly); psnr drops ~8 dB; brightness error grows ~5× (0.09 →
  0.41–0.45).

So the F result is **not** pure generic physics inversion: a
meaningful share rides on the training set containing F's local fibre
primitive (B's radius prior = F's). When the primitive leaves the
training span, transfer degrades substantially — but does not
collapse: an 8-px improvement over cubic survives on tubes the models
never saw, with false-positive rate still 0.000.

### Caveats on reading the E drop

1. **E is intrinsically harder**: cubic itself degrades 17.3 → 20.3.
   Doubling radius at unchanged density quadruples fibre volume —
   heavy overlap, higher fill, window saturation (bright 0.41–0.55 on
   E vs 0.09 on F is a global intensity shift every method faces,
   including at acquisition).
2. **No E oracle exists**, so the attainable floor on E is unknown.
   The 40%-vs-64% comparison is anchored only by cubic; part of the
   gap could be irreducible on E. Separating "primitive gap" from
   "E is harder" needs an E-supervised oracle (training run — not
   launched, needs approval).
3. Single checkpoint (e220) per arm on E, vs the 8-checkpoint plateau
   mean on F; F-window flatness (≤ 0.2 px) suggests this matters
   little.
4. **Window-ceiling saturation, quantified (2026-12-07, 6 val blocks
   each)**: truth sits above the window ceiling (572 counts → +1 in
   window units) on **10.9%** of E voxels vs **1.0%** of F (~11×);
   the degraded observation itself is saturated at +1 on **9.5%** of
   E voxels vs **0.2%** of F (~45×). Truth p99/p99.9/max: E
   1568/3250/23414 counts vs F 540/1367/10300. Cause: 4× fibre volume
   → overlap sums, and sharp truth peaks exceed what blur spreads.
   Scoring is internally consistent (psnr/corr/z_res all compare
   ceiling-clipped truth `tc` to ceiling-clipped output, evaluate.py
   `_score_task`), so this is not a metric artifact — but ~9.5% of
   the E observation carries no interior information (destroyed at
   acquisition, unrecoverable by any method), and the intensity
   regime is far outside the training families' (~F-like, ~0.2%
   saturation). So the E drop conflates three things: primitive gap,
   saturation-regime shift (an input-distribution OOD independent of
   morphology), and genuinely destroyed information. The E oracle
   follow-up would absorb (2)+(3) into the attainable floor. Note
   also: the `bright` column (0.41–0.45 on E vs 0.09 on F) is
   `bright_out` = fraction of output voxels above the BRIGHT
   threshold — an occupancy fraction consistent with 4× fibre volume,
   not a brightness *error* as an earlier draft of this summary
   implied. **Resolved by the E2 holdout (2026-12-07)**: E2 = E's
   morphology with `fibre_brightness` ×0.5, matching F's saturation
   stats (truth>ceiling 1.06% vs F 1.03%; obs saturated 0.38% vs
   0.21%). Cubic recovers to 18.5 (F 17.3) but model z_res barely
   moves (12.4/12.6/13.3 vs 12.1/12.9/13.9 on E): the ~12.5 px
   out-of-primitive plateau is the primitive gap itself, not
   saturation. Head-to-head gap closure: 64% in-primitive (F) vs
   28–33% out-of-primitive (E2) — the saturation-confounded E figure
   (40%) was flattered by cubic's inflated baseline. Details in the
   running log, "E2 holdout" section.

## Takeaways

1. Supervised pairs of *different-looking* phantoms with the same
   physics are nearly as good as pairs of the target morphology itself
   (0.25 px from oracle) — within the shared-primitive regime.
2. The adversarial term on target-domain observations adds nothing
   once supervision is present (xsup ≥ xsuponly); replay is a pure tax.
3. Transfer is primitive-local, not global: ×2 radius halves the
   relative gain. Practical implication for real THX10: match the
   phantom priors (radius, brightness) to the real structures — which
   we control — and the favorable in-primitive regime applies; claims
   outside the simulated primitive span must stay bounded by the
   E-holdout numbers.

## Open follow-ups (none launched; need approval)

- `xnofib_r1`: train C+D only (no fibre family), eval F — the cleanest
  test of how much B's fibre resemblance carries (~18 h, 2 GPUs).
- Radius ×1.5 holdout (eval-only, ~20 min): where transfer bends
  between F (×1) and E (×2).
- E oracle (~21 h): establishes E's attainable floor, decomposes the
  E drop into primitive gap vs intrinsic difficulty.
