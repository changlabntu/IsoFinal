# Stage 4 — proposed next models (toward a drastic z_res move)

> **Framing note (added 2026-11-28, applies to this whole log):** the
> project keeps the compression / latent-only claim — the published
> model decodes from the quantized multi-scale latent alone; the
> measured volume may shape training losses but not the decode path.
> Runs in this log therefore split into two tracks:
> **claim-intact** (codes-only decode: base, advms0gn, r1ttur_r1/r2,
> r1g2_r1, clean_r1 — best 11.1, r1ttur_r1 e260) and
> **conditioned ablations** (any run with `--inject_x`: injx_r1, the
> combo family, and ALL of slates 3–4 — best 10.5, mpd_r1 e140). The
> conditioned track is not the claimed model; it prices the bottleneck
> (~0.3–0.7 px at matched epochs). "Campaign best" below, where it
> refers to the inject_x lineage, predates this decision. D-side
> changes (adv_ms 0, R1, TTUR, hinge, mp_d) are claim-compatible but
> mp_d/hinge are so far only measured on the conditioned track; the
> port `R1+TTUR+mp_d 5 − inject_x` is the top-priority claim-intact
> run. Current status doc: 2026-11-28-stage4-status.md.

2026-11-26. Current best: advms0gn_e300 e140, z_res 12.4 (val). Goal: push
toward single digits (≤10; ~8 = unambiguously past the 8-px sampling
half-period, pure-prior territory). Everything below ~13 is carried by the
adversarial prior, so the candidates either feed the generator more
evidence or sustain/sharpen the adversarial pressure. Base recipe for all:
the current winner `P* = --l1how psf --skipl1 1 --psf_bg -0.85 --save_d
--adv_ms 0 --n_epochs 300 --yaml aisr_gn` (GroupNorm, no dropout,
annealed). One change per run.

## Proposal 1 — decoder-stage input injection (`--inject_x`) [highest leverage]

**Mechanism.** The generator's only input today is the per-slice VQ
16×16×4 latent; quantization destroys the small intensity gradations
(partial-volume/PSF ratios across neighboring slices) that carry
sub-slice axial position, and fine lateral detail is re-hallucinated
from 16×16 codes. Hence the +3-plane z-offset and lateral retreat. Fix:
concatenate a trilinearly resized copy of the measured volume (oriX) into
the decoder at each up-stage, each followed by a 1–3³ merge conv, keeping
the VQ path untouched as the structural prior. U-Net-style skip from the
*input* only — no encoder surgery, slots in next to the existing
inject_convs pattern in ed023eMSfpn.

**Why not skip_r1 again.** skip_r1 anchored the *output* (after all convs,
tanh removed): the data term was satisfied instantly by the anchor and the
adversarial gradient bought hallucinated texture (false 0.063→0.140).
Feature-level injection arrives *before* several conv stages and the final
tanh, so all losses still shape how the evidence is used.

**Implementation.** New flag `--inject_x` in MSclean.py; in
`_netg_decode`/ed023eMSfpn decode trunk, at each up-stage s: `h = conv_s(
cat(h, interpolate(oriX, size=h.shape[2:])))`. New conv weights only; the
rest of the checkpoint structure unchanged. ~~Final activation stays
tanh.~~ *(Erratum 2026-11-28, independent re-audit (two-agent
validation): there is NO tanh — these configs set final='none' →
Identity, so out0 is a bare unbounded conv. Eval clips, scores
unaffected, but the D sees unbounded fakes vs [-1,1] reals — an
undiscussed free discriminator cue. Applies to every tanh mention in
this doc, including "tanh removed" above — the parent head never had
one.)*

**Read-out.** Expect z_off → ~0 and lateral spectrum tracking
interpolation out to high f (both scored/visible in fplane); z_res should
drop if the freed capacity goes axial. Failure mode: interpolation
collapse (z_res →17, like skip_r1) or false-rate climb — both visible by
e50, so a bad run can be killed early.

## Proposal 2 — sustained adversarial pressure: R1 + TTUR (`--r1 γ`, `--lr_g_factor 0.5`)

**Mechanism.** Improvement stalls at ~e140 even annealed; diagnosis is D
saturation/overfit (vanilla BCE, no regularization, ~24:1 fake:real slice
imbalance). *[Erratum 2026-11-28, external audit: the G loss is the
non-saturating BCE form; the 24:1 is a sample-diversity asymmetry, not a
loss weighting; and measured trajectories show no D saturation in the
pre-R1 game (axx flat ~0.89 for 300 epochs) — see "External audit round
2". The R1+TTUR gain is real; this mechanism story was overstated.]*
R1 gradient penalty on real XY slices (~15 lines in
backward_d, applied to net_d only) is the standard fix for D overfit on
small real sets; TTUR via the existing `--lr_g_factor` (G at lr/2, D at
lr) keeps D ahead without saturating. Target: keep the e100–e140 slope
going to e250+ instead of plateauing.

**Implementation.** `--r1` flag (every-16-step lazy R1, γ≈1) in
backward_d. TTUR: verified in code (MSclean.py:720-723) that lr_d = lr and
lr_g = lr_g_factor × lr, so `--lr_g_factor 0.5` gives G 2.5e-4 / D 5e-4
with no other change (note lr_g also covers the encoder/decoder/VQ stack —
the whole generator side, which is what we want slower). Flips/instance
noise on D inputs held in reserve.

## Proposal 3 — loss cleanup bundle (`--p_prefix 0 --lamb_coarse 0.25`)

**Mechanism.** Remaining dead/harmful weight: z-blind prefix terms
(~19 % of the generator objective on half the steps), coarse PSF term l1c
outweighing full-res l1 at equal weights, qloss double-count, 1/3 of
adversarial weight on near-real XY planes. Cheapest run of the three; also
fixes the DDP log scrambling (p_prefix off). qloss and six-way re-weight
are code edits — hold for a second bundle so this run stays flag-only.

## Proposal 4 — more synthetic data (800+ blocks) [enabler, not a model]

Nearly free to generate; delays D memorization in long runs. Do before any
500+-epoch training; not expected to move 100–300-epoch results.

## Proposal 5 (reserve) — stronger full-res D / hinge loss

Wider patch D or an extra D at native resolution with hinge loss instead
of vanilla BCE. Only if 1–3 stall: more D capacity without regularization
historically accelerates the decay.

## Proposed slate (2 GPU per run, pairs from 2+3/4+5/6+7; 0+1 NCCL-unsafe as a pair)

| run | change vs P* | epochs | expected time |
|---|---|---|---|
| injx_r1 | `--inject_x` (proposal 1) | 300 | ~10.5 h |
| r1ttur_r1 | R1 + TTUR (proposal 2) | 300 | ~10.5 h |
| clean_r1 | `--p_prefix 0 --lamb_coarse 0.25` (proposal 3) | 300 | ~10.5 h |

All three are independent single-change runs off P*, so winners compose;
any ≥0.5 px gain (vs 12.4, spread caveats as before) graduates to a
combined run + replication seed. Kill criteria at e50: z_res > 15 or
false > 0.05 (injx interpolation-collapse / hallucination check).

## e50 gate (scored 2026-11-26, val) — all pass, no kills

| run | e10 z_res/false | e30 | e50 | note |
|---|---|---|---|---|
| injx_r1 | 31.9 / 0.062 | 14.8 / 0.031 | **12.9 / 0.025** | best e50 ever seen (advms0gn hit 12.4 only at e140); z_off 3.60 — NOT reduced vs peers (~3.4–3.5), so injection helps z_res without fixing plane offset yet |
| r1ttur_r1 | 19.1 / 0.055 | 15.1 / 0.016 | **13.1 / 0.013** | lowest false rate in the PSF family |
| clean_r1 | 19.4 / 0.040 | 15.0 / 0.025 | **14.4 / 0.025** | slowest; on the baseline trajectory |

## e60–e100 (scored 2026-11-26, val, z_res by epoch)

| run | e60 | e70 | e80 | e90 | e100 | read |
|---|---|---|---|---|---|---|
| r1ttur_r1 | 12.7 | 12.3 | 12.0 | 11.8 | **11.8** | first sub-12 of the campaign (crossing at e80); corr 0.835 best-ever, false 0.010 near-best (MScleanQD base_r4 0.0088 remains lower); already ≥0.5 px past 12.4 → graduates on completion |
| injx_r1 | 13.1 | 12.8 | 12.7 | 12.6 | **12.4** | ties old best at e100 (advms0gn needed e140); z_off ~3.9 unchanged — helps z_res, not plane offset |
| clean_r1 | 14.5 | 14.9 | 15.1 | 15.4 | **15.2** | decays after e50; proposal 3 negative. Left running on idle GPUs for the annealing tail only |

R1+TTUR is doing exactly what proposal 2 predicted: false rate at the
pre-PSF base level (0.010–0.012) while z_res still falls — the first run
where hallucination and axial resolution improve together. Obvious
combination candidate: r1ttur + injx (independent changes, both ≥ old
best at e100).

## e120–e200 (scored 2026-11-27, val, z_res by epoch)

| run | e120 | e140 | e160 | e180 | e200 | read |
|---|---|---|---|---|---|---|
| r1ttur_r1 | 11.6 | **11.3** | 11.4 | 11.5 | **11.3** | new campaign best; flat e140–e200 (corr 0.840, false 0.011–0.012) — late decay eliminated, not just softened. Graduates (−1.1 px vs 12.4) |
| injx_r1 | 12.4 | 13.1 | 13.4 | 14.1 | 14.3 | peaked e100–120 at 12.4, then the familiar decay — injection adds evidence but doesn't protect D |
| clean_r1 | 15.7 | 15.5 | 16.0 | 15.5 | 16.4 | confirmed negative |

Interpretation: the two mechanisms are complementary — injx improves the
early evidence path (ties old best at e100) but still suffers D
saturation; r1ttur keeps D healthy and gets both the gain and the
stability.

## Slate 2 (launched 2026-11-27, after slate-1 completion; all MScleanQDPSFX, base P*)

| run | change vs P* | GPUs | epochs | expected time |
|---|---|---|---|---|
| combo_r1 | `--inject_x --r1 1 --lr_g_factor 0.5` (injx + r1ttur) | 2,3 | 300 | ~10.5 h |
| r1ttur_r2 | `--r1 1 --lr_g_factor 0.5` (replication seed) | 4,5 | 300 | ~10.5 h |
| r1g2_r1 | `--r1 2 --lr_g_factor 0.5` (stronger R1) | 6,7 | 300 | ~10.5 h |

Same e50 kill gate (z_res > 15 or false > 0.05). Reference to beat:
r1ttur_r1 11.3 (e140/e200).

## Slate 1 final (e220–e290 scored 2026-11-27, val)

| run | e220 | e240 | e260 | e280 | e290 | best overall |
|---|---|---|---|---|---|---|
| r1ttur_r1 | 11.5 | 11.2 | **11.1** | 11.3 | 11.4 | **11.1 at e260** (corr 0.841, false 0.012) — new campaign best; flat 11.1–11.5 from e140 to e290, no collapse in 300 epochs |
| injx_r1 | 14.7 | 14.7 | 14.9 | 14.8 | 15.1 | 12.4 at e100–120, then decay; mechanism retested with R1 in combo_r1 |
| clean_r1 | 16.6 | 17.1 | 17.3 | 16.8 | 16.8 | 14.4 at e50; confirmed negative, proposal 3 closed |

**Checkpoint to carry forward: MScleanQDPSFX/r1ttur_r1 e260** — z_res
11.1 / corr 0.841 / false 0.012. Progress ladder: interpolation 17.2 →
PSF 13.4 → advms0+gn 12.4 → **R1+TTUR 11.1** (~40 % of floor→ceiling).
Annealing tail still improving at e240–260 suggests a longer run
(600 ep, with the 800-block dataset per proposal 4) once slate 2 reads
out.

## Slate 2 — e50 gate (scored 2026-11-27, val) — all pass

| run | e10 z_res/false | e30 | e50 | note |
|---|---|---|---|---|
| combo_r1 | 14.7 / 0.020 | 11.9 / 0.011 | **11.8 / 0.010** | injx+R1 synergy confirmed early: slate-1 winner needed ~e100 for 11.8; injx's early gain survives under R1 |
| r1g2_r1 | 17.7 / 0.046 | 14.3 / 0.020 | **12.7 / 0.015** | γ=2 converges faster than γ=1 did (13.1 at e50) |
| r1ttur_r2 | 17.5 / 0.041 | 14.1 / 0.016 | **13.3 / 0.013** | replicates r1ttur_r1's trajectory (13.1 at e50) |

## Slate 2 — e60–e100 (scored 2026-11-27, val, z_res by epoch)

| run | e60 | e70 | e80 | e90 | e100 | read |
|---|---|---|---|---|---|---|
| combo_r1 | 11.6 | 11.5 | 11.3 | 11.3 | **11.2** | within 0.1 of the all-time best (11.1 @ e260) at e100, monotone falling; corr 0.844 best-ever (recall 0.988 is high but below bg095_r1's 0.992–0.993, which came with far higher false rates) |
| r1g2_r1 | 12.3 | 12.1 | 12.3 | 12.0 | **12.1** | early γ=2 advantage fades; slightly behind γ=1 at e100 (11.8) |
| r1ttur_r2 | 13.0 | 12.8 | 12.6 | 12.5 | **12.2** | ~0.4 px behind seed r1 at e100, same shape — recipe replicates |

## Slate 2 — e120–e200 (scored 2026-11-27, val, z_res by epoch)

| run | e120 | e140 | e160 | e180 | e200 | read |
|---|---|---|---|---|---|---|
| combo_r1 | 11.1 | 11.0 | 10.9 | 11.0 | **10.8** | **first sub-11 run (crossing at e140–160); new campaign best** (corr 0.848 best-ever; false 0.010–0.011 and recall 0.991 near-best); r1ttur-stability + injection gain compose |
| r1ttur_r2 | 12.0 | 11.9 | 11.8 | 11.7 | 11.8 | plateau 11.7–12.0 — replicates sibling shape ~0.5 px higher; R1+TTUR seed spread ≈0.5 px |
| r1g2_r1 | 12.1 | 12.1 | 12.3 | 12.0 | 12.0 | flat 12.0–12.3 — γ=2 slightly worse than γ=1; keep γ=1 |

Ladder: 17.2 → 13.4 → 12.4 → 11.1 → **10.8** (combo_r1 e200).

## Slate 3 (launched 2026-11-27 after slate-2 completion; all MScleanQDPSFX)

Base = combo recipe C* = P* + `--inject_x --r1 1 --lr_g_factor 0.5`.
Per user: 1 confirmation + 2 innovations, 300 epochs each (no long run yet).

| run | change vs C* | GPUs | epochs | expected time |
|---|---|---|---|---|
| combo_r2 | none (replication seed of combo_r1) | 2,3 | 300 | ~10.5 h |
| mpd_r1 | `--mp_d 5`: extra multi-plane (2.5D) patch D on 5-adjacent-plane stacks (fake: Y/X/Z unfolds of XupX; real: 1-px-shifted XY-slice stacks, SliceGAN-style); R1 covers it | 4,5 | 300 | ~10.5 h |
| hinge_r1 | `--d_hinge`: hinge margins for D, non-saturating −logits for G, all add_loss_adv discriminators | 6,7 | 300 | ~10.5 h |

New flags implemented in models/MScleanQDPSFX.py (off by default; smoke-
tested 1 epoch with all features on: net_d_mp checkpoints and evaluator
loads 13 components; hinge signatures correct at init; ~10 % step cost).
Pitfall found: LitEma.forward crashes on any requires_grad param missing
from its map — every D is EMA-tracked, so net_d_mp requires LitEma
re-registration (the net_d_prefix "created after LitEma = untracked"
comment in MScleanQD is wrong; it would crash if adv_prefix were used
with EMA). Reference to beat: combo_r1 10.8 (e200, tail pending).

## Slate 2 final (e220–e290 scored 2026-11-27, val)

| run | e220 | e240 | e260 | e280 | e290 | verdict |
|---|---|---|---|---|---|---|
| combo_r1 | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 | **winner — flat at 10.8 for 90+ epochs, zero decay; psnr/corr still rising (23.58/0.854 at e290, best ever).** Carry e200 (10.8 / corr 0.848 / false 0.011 — same z_res, lowest false) |
| r1ttur_r2 | 11.7 | 11.6 | 11.7 | 11.5 | 11.5 | replication ✓: R1+TTUR spans 11.1–11.5 across seeds |
| r1g2_r1 | 11.8 | 11.8 | 11.9 | 11.7 | 11.7 | γ=2 consistently behind γ=1 — closed |

inject_x on top of R1+TTUR is worth ~0.3–1.0 px at matched epochs
(0.33–0.71 vs the better R1 seed, 0.67–0.98 vs the worse one); one combo
seed so far — combo_r2 (slate 3) is the reproducibility test.
**Checkpoint to carry forward: MScleanQDPSFX/combo_r1 e200** (z_res 10.8 /
corr 0.848 / false 0.011). Ladder: 17.2 → 13.4 → 12.4 → 11.1 → **10.8**.

## Audit note (2026-11-27)

Independently audited against primary sources (eval JSONs in
synthetic/out/eval/, run config.json files, checkpoint inventories, the
diagnostic script+output, and the cited code): all z_res table cells,
configs, the ladder, graduation decisions, the z-offset numbers/method,
the LitEma analysis and the MScleanQDPSFX code claims verified; slate-3
GPU pairs verified live from /proc. Corrections applied: recall/false
"best-ever" superlatives removed (bg095_r1 recall 0.992–0.993 and
MScleanQD base_r4 false 0.0088 predate them; corr claims stand), "ties
all-time best at e100" softened to "within 0.1" (11.16 vs 11.09), r1ttur
e200 false prints 0.012, sub-12/sub-11 crossings noted at e80/e140–160,
and the inject_x gain restated as ~0.3–1.0 px pending the combo_r2
replication. Not verifiable from durable records: slate-1/2 GPU pairs
(session logs only), smoke-run step-cost and loss-signature observations.

## z-offset scatter diagnostic (2026-11-27) — shift is rigid, not a z_res tax

Per-crop and per-tile (2×2 lateral) lag-curve peaks over val
(scratchpad zoff_scatter.py, same estimator as evaluate.z_offset):
r1ttur_r1 e260 global +3.35 px, crop std 0.31 (range +2.5..+4.3),
within-crop tile std 0.59; combo_r1 e200 global +3.38, crop std 0.28,
tile std 0.52 (slightly tighter — injection stabilizes placement a bit).
Gaussian-jitter attenuation at fz50 ≈ 0.046 cyc/px: exp(−2π²f²σ²) ≈
1–2 % — negligible, likewise at the 8-px target band. The +3.4 px bias
is compensated by the evaluator's global alignment and is a one-line
constant correction at deployment. Conclusion: no z-consistency loss
needed; the offset is a symptom of lost sub-slice metrology, not an
active limiter. (cubic is not a valid estimator-noise floor: its blurred
output makes the lag peak itself noisy — crop std 2.87.)

## Slate 3 e50 gate (scored 2026-11-27, val) — all pass

Kill criteria at e50: z_res > 15 or false > 0.05. z_res (false):

| run | e10 | e30 | e50 | gate |
|---|---|---|---|---|
| combo_r2 | 15.5 (0.030) | 11.9 (0.010) | 11.4 (0.008) | pass |
| mpd_r1 | 19.9 (0.058) | 13.5 (0.071) | 11.9 (0.011) | pass |
| hinge_r1 | 14.9 (0.027) | 11.7 (0.013) | 11.2 (0.011) | pass |

For scale, combo_r1 (the 10.8 winner) scored 14.7 / 11.9 / 11.8 at the
same epochs. combo_r2 tracks it through e30 and is 0.4 ahead at e50;
hinge_r1 at 11.2 is the fastest e50 in the campaign (0.6 ahead of
combo_r1's pace) with false already at 0.011. mpd_r1 starts rough (the
extra D destabilizes early training: false 0.071 at e30) but converges
hard, 13.5 → 11.9 over e30–e50 with false collapsing to 0.011. Early
pace has not always predicted the e200 ordering (combo_r1's lead opened
late), so no conclusions yet; next read at e100.

## Slate 3 e60–e100 (scored 2026-11-27, val) — both innovations ahead of the winner's pace

z_res (combo_r1 same-epoch reference: 11.6 / 11.5 / 11.3 / 11.3 / 11.2):

| run | e60 | e70 | e80 | e90 | e100 | false @e100 |
|---|---|---|---|---|---|---|
| combo_r2 | 11.2 | 11.2 | 11.1 | 11.1 | 11.1 | 0.008 |
| mpd_r1 | 11.6 | 11.3 | 11.1 | 11.0 | 10.9 | 0.012 |
| hinge_r1 | 11.2 | 11.0 | 10.9 | **10.7** | 10.8 | 0.010 |

hinge_r1 reaches 10.7 at e90 — at printed precision a tick below the
all-time best (combo_r1's 10.8, which took e200), at under half the
epochs; one checkpoint, within eval noise of 10.8, so read it as
"matches the best so far, ~2× faster", not a new record yet. mpd_r1 is
also ahead of combo_r1's pace (10.9 at e100) and still descending
steeply; its early instability is fully resolved. combo_r2 tracks
combo_r1 almost exactly (11.1 vs 11.16 at e100) with the lowest false
of the slate (0.008) — the replication is so far confirming both the
recipe and the seed band. Next read e120–e200.

## Slate 3 e120–e200 (scored 2026-11-28, val) — mpd_r1 10.5, new campaign best

z_res (combo_r1 same-epoch reference: 11.1 / 11.0 / 10.9 / 11.0 / 10.9):

| run | e120 | e140 | e160 | e180 | e200 | false @e200 |
|---|---|---|---|---|---|---|
| combo_r2 | 10.9 | 10.9 | 11.1 | 10.9 | 10.8 | 0.011 |
| mpd_r1 | 10.8 | **10.5** | 10.5 | 10.5 | 10.5 | 0.014 |
| hinge_r1 | 11.0 | 11.1 | 10.9 | 10.7 | 10.6 | 0.016 |

- **mpd_r1: 10.5 from e140, flat for 60 epochs** — 0.3 px below the
  previous best (combo_r1 10.8/10.9 in this window). The multi-plane
  2.5D D is the first architecture change to beat the combo recipe.
  Not yet at the ≥0.5 graduation bar (needs ≤10.3); tail pending.
- **hinge_r1: 10.6 at e200 and still descending** (11.0 → 10.6 over
  e120–e200), but false is creeping monotonically (0.010 → 0.016, the
  highest of the slate) — watch the tail for a quality/hallucination
  trade.
- **combo_r2: 10.8 at e200 = combo_r1's e200 exactly** — the combo
  recipe and its 10.8 level are reproduced across seeds. inject_x gain
  confirmed on a second seed.

Ladder (pending tails): 17.2 → 13.4 → 12.4 → 11.1 → 10.8 → **10.5**.
Next read e220–e290 (last checkpoints; graduation decision there).

## Slate 3 final (e220–e290 scored 2026-11-28, val)

| run | e220 | e240 | e260 | e280 | e290 | verdict |
|---|---|---|---|---|---|---|
| combo_r2 | 10.7 | 10.7 | 10.6 | 10.7 | 10.7 | replication ✓ — tail edges below combo_r1's 10.8; combo seed band 10.6–10.8. false 0.012→0.015 over the tail |
| mpd_r1 | 10.5 | 10.5 | 10.5 | 10.6 | 10.6 | **campaign best — 10.5 from e140, held ~150 epochs, no decay.** Carry e140 (10.5 / corr 0.852 / false 0.013). false creeps to 0.017 by e290 |
| hinge_r1 | 10.6 | 10.6 | 10.5 | 10.5 | 10.6 | touches 10.5 late, but false climbs monotonically 0.010→0.020 (highest of the slate, ~1.5× the others) — resolution partly bought with hallucination |

All three finished cleanly at e290 (training ~16:06 → ~03:30, ~11.5 h
with eval contention). Outcomes:

- **mpd_r1: best run, below the ≥0.5 px graduation bar.**
  Gain vs combo 10.8 = 0.3 px (10.5), so no automatic graduation; the
  standing next step is a replication seed + a combination trial.
- **hinge**: works (faster early convergence, matches 10.5 eventually)
  but its false-rate trend is the wrong direction; keep it only as a
  candidate *in combination* with mp_d, where the e50–e100 acceleration
  may compound, and watch false closely.
- **combo_r2** closes the reproducibility question: combo recipe =
  10.6–10.8 across two seeds.

Ladder: 17.2 → 13.4 → 12.4 → 11.1 → 10.8 → **10.5** (mpd_r1 e140).
**Checkpoint to carry forward: MScleanQDPSFX/mpd_r1 e140** (z_res 10.5 /
corr 0.852 / false 0.013).

## Slate 4 (launched 2026-11-28) — probe the multi-plane D

Base = combo recipe C*; mpd_r1's `--mp_d 5` proved the multi-plane D is
the active mechanism, so this slate replicates it, combines it with
hinge, and probes its strength. No new code (all flags existed).
Reference to beat: mpd_r1 10.5 (e140). e50 kill gate armed on GPU 0
(z_res > 15 or false > 0.05); extra watch: kill mpdhinge_r1 if false
exceeds ~0.025 at any scored epoch (hinge's false creep).

| run | change vs C* | GPUs | epochs | expected time |
|---|---|---|---|---|
| mpd_r2 | `--mp_d 5` (replication seed of mpd_r1) | 2,3 | 300 | ~10.5 h |
| mpdhinge_r1 | `--mp_d 5 --d_hinge` (hinge's early acceleration on the mpd winner) | 4,5 | 300 | ~10.5 h |
| mpd9_r1 | `--mp_d 9` (9-plane stacks — more axial context in the D) | 6,7 | 300 | ~10.5 h |

## Generator-architecture research (2026-11-28, three independent agents)

Agents: (1) literature survey of isotropic-recon generators, (2) code
audit of our generator path, (3) SR-mechanism assessment for the
regime beyond the PSF data support. Full reports in session; convergent
findings:

**Code-audit facts (checked against files):**
- The 8× axial upsample is implicit: 2D encoder folds Z into batch
  (MSclean.py:271-281), per-slice VQ latents form a 16³ grid, and net_g
  decodes with three ~~ConvTranspose3d(k4,s2)~~ stages. *[CORRECTED
  2026-11-28, external audit: netG=ed023emsfpnu instantiates the
  use_upsample branch — each stage is nearest-upsample + Conv3d(k3),
  and the full-res tail is TWO convs (up1's k3 conv + conv7_k), not
  one. See "External audit round 2" below.]* The tail is still thin —
  the band beyond the data support is synthesized by two 3×3×3 convs.
- Everything the decoder sees is **quantized per-slice 2D** latents
  (~2.7 kbit/slice): inter-slice partial-volume gradations — the main
  sub-slice axial cue — are destroyed before any Z mixing happens.
  Only bypass is inject_x, at (Y/4,X/4) and (Y/2,X/2) — never at full
  lateral resolution. inject_x helping confirms the bottleneck binds.
- U-Net skips: encoder returns hs but MSclean.py:303 discards them.
- Literature: no published isotropic-recon method uses a VQ bottleneck;
  tokenizer papers (SeQ-GAN'24, HiTokSR'26) show VQ is a HF ceiling;
  skip-rich U-Nets (CARE/Deep-Z/IsoNet) and learned sub-pixel Z-
  upsampling (Heinrich'17, ESRGAN, FGA'25) are the recurring winners.
- Mechanisms: the target band is conditional generation (data term is
  blind there) → fix spectral bias (axial 1D FFC / frequency losses),
  give the generator stochasticity (per-layer noise), and keep adv/data
  gradients band-separated (PSF loss on axial low band, adversarial on
  high band — repairs the failed --residual, which anchored on the
  interpolated volume instead of band-splitting the generator's own
  output).

**Proposed generator slate (slate 5) — CANCELLED by user 2026-11-28
(before launch; slate 4 was still running). The implemented, smoke-
tested flags (--band_split, --g_noise, --refine_hr, --zshuffle,
--zctx) remain in MScleanQDPSFX.py, validated and unlaunched.**
Original proposal, REVISED 2026-11-28 for the
latent-only framing (user: bottleneck + compression claim must hold in
every run): All three runs are claim-intact: decode path = quantized
codes only; no run carries inject_x or any measurement/un-quantized
conditioning. Base = Track-A recipe (P* + `--r1 1 --lr_g_factor 0.5`,
NO inject_x). All opt-in flags in MScleanQDPSFX.py, zero-init.

| run | change | mechanism | claim check |
|---|---|---|---|
| ~~latent_mpd_r1~~ | ~~`--mp_d 5`~~ **WITHDRAWN 2026-11-28** | the mp_d real construction was invalidated by the external audit (see "mp_d construction audit" below) | — |
| zctx_r1 (replacement, user-approved) | `--zctx 3` | Z-aware quantization: zero-init slice-group Z-context block (Conv3d (1,1,3) + LeakyReLU + zero-init 1x1x1, residual) on the encoder features BEFORE the residual multi-scale VQ — codes can then carry the inter-slice partial-volume gradations that per-slice quantization destroys | encoder-side only; decode stays codes-only, rate unchanged ✓ |
| genhr_r1 | `--refine_hr 2 --zshuffle` (NO inject_x_hr) | decode-tail capacity: 2 residual 3×3×3 blocks after the last upsample (today: ONE conv) + learned axial sub-pixel head; inputs are code-derived features only | decode capacity, same inputs ✓ |
| genband_r1 | `--band_split --g_noise` | PSF loss on axial low band / adversarial on high band (loss-side filter only); StyleGAN-style decoder noise, **zero at eval** (training-only stochasticity; noise carries no sample information — codes remain the sole information source; inference stays deterministic) | losses + information-free noise ✓ |

Dropped from the original proposal under the framing: `--inject_x_hr`,
`--inject_h` (conditioned decode — Track-B ablations only, not run for
now). Reserve (claim-intact): axial 1D FFC, Z-aware encoder/quantizer
context (codes carry inter-slice gradations), per-scale code-masking
ablation, ngf increase (breaks checkpoint compat). Reserve (Track B):
`--skip_hs`, Z-attention. Each new module requires the LitEma
re-register + configure_optimizers rebuild pattern
(MScleanQDPSFX.py:79-83).

## Slate 4 e50 gate (scored 2026-11-28, val) — all pass; mpdhinge 10.8 at e50

z_res (false):

| run | e10 | e30 | e50 | gate |
|---|---|---|---|---|
| mpd_r2 | 21.0 (0.084) | 13.5 (0.080) | 11.8 (0.008) | pass |
| mpdhinge_r1 | 17.0 (0.035) | 12.0 (0.010) | **10.8** (0.011) | pass |
| mpd9_r1 | 20.1 (0.071) | 15.1 (0.023) | 12.3 (0.016) | pass |

mpdhinge_r1 at e50 already matches the pre-slate-3 all-time best (10.8,
which took combo_r1 200 epochs) — fastest e50 of the campaign by 0.4 px
(prev: hinge_r1 11.2); its false watch (kill >0.025) reads 0.011, clean.
mpd_r2 tracks mpd_r1's gate almost exactly (19.9/13.5/11.9) incl. the
characteristic unstable start — good replication signal. mpd9_r1 is
0.4–0.5 behind the 5-plane runs at e50 with a rougher start: wider
stacks look worse so far, pending the recovery pattern. Next read e100.

## Slate 4 e60–e100 (scored 2026-11-28, val)

z_res (mpd_r1 same-epoch reference: 11.6 / 11.3 / 11.1 / 11.0 / 10.9):

| run | e60 | e70 | e80 | e90 | e100 | false @e100 |
|---|---|---|---|---|---|---|
| mpd_r2 | 11.4 | 11.3 | 10.9 | 10.8 | **10.6** | 0.011 |
| mpdhinge_r1 | 10.7 | 10.9 | 10.9 | 10.8 | 11.1 | 0.013 |
| mpd9_r1 | 11.8 | 11.5 | 11.1 | 10.9 | 10.8 | 0.012 |

mpdhinge's e50 head start (10.8) stalled: flat-to-worse through e100,
now behind both plain-mpd runs — same signature as solo hinge in slate
3 (acceleration, not a better endpoint); false stable 0.013–0.015, no
kill. mpd_r2 is ahead of mpd_r1's pace (10.6 at e100 vs 10.9) — strong
replication. mpd9 recovered its slow start and tracks the 5-plane pace
(wash so far). Next read e120–e200 (mpd_r1 bottomed at 10.5 from e140).

## mp_d construction audit (2026-11-28, external audit point 2) — CONFIRMED invalid

Claim audited: "Reals: N copies of a real XY slice shifted 1 px along Y
(and X), whose joint statistics match true 1-px-spaced planes by
in-plane isotropy." The auditor objected that shifted copies of one
image are not genuine neighboring 3D planes. Verified three ways:

1. **Formal (from the code, `_mp_real`)**: real channel k is exactly
   channel 0 translated k px — ch_k(y,x) ≡ ch_0(y+k,x) holds to machine
   precision. No genuine adjacent-plane stack satisfies that identity,
   so the real class carries a watermark any conv D with >1 px
   receptive field along the shift axis can detect, and which the
   generator can never replicate. (The construction does match all
   single-line statistics — n consecutive 1-px samples — but not the
   3D joint law it was meant to stand in for.)

2. **Training dynamics (mpd_r1 log)**: the mp game collapsed almost
   immediately — dmp < 1e-3 by ~e12, axmp > 10 by ~e16, ending at
   axmp = 24.2 / dmp = 4e-8, i.e. the live D separated reals from fakes
   perfectly at a ~40-logit margin for 95% of training. Control in the
   same run: the main six-way slice game — same data, same noise-domain
   gap, same R1, no watermark — ended at textbook equilibrium
   (axx 0.71 ≈ −log 0.5, dxx_x 1.37). The watermark is the structural
   difference.

3. **Checkpoint probe (net_d_mp e0→e290, saved EMA weights)**: output
   is near input-independent at every epoch and drifts monotonically to
   "everything fake" (−24): the weight-average of a fully-won
   oscillation-free D. (Checkpoints hold EMA weights —
   MSclean.training_epoch_end swaps them in — so the live D is not
   recoverable; the log magnitudes above are the live-D evidence.)

**Consequences.**
- mpd_r1's 10.5 is a real *score* (eval vs truth) but the *attribution*
  "multi-plane D helps" is unsupported: for ~95% of training the mp
  term contributed a saturated, near-constant-direction gradient (a
  weak continuity prior at best), and the 10.6 → 10.5 step is within
  the combo seed band (10.6–10.8). Slate 4's mpd_r2 directly tests the
  seed-noise hypothesis — its final read matters more now, not less.
- No repair keeps the idea: genuine 1-px-spaced multi-plane reals do
  not exist in anisotropic measured data, and restricting the D so the
  watermark is invisible (receptive field 1 px along the shift axis)
  reduces every real stack to a re-laid-out 2D patch of a single slice
  — i.e. collapses mp_d into the slice D we already run. The only
  sound remnant is a 1×1-conv (per-pixel, channels-only) line-stack D
  matching 5-sample axial marginals to in-plane line marginals — a
  much weaker prior than intended.
- **Slate-5 change: latent_mpd_r1 (port mp_d to Track A) is withdrawn
  as designed** — adopting mp_d into the claimed model on this evidence
  is exactly what the audit warned against. genhr_r1 and genband_r1
  are unaffected. User decision (2026-11-28): the third slot goes to
  the Z-aware quantizer direction — `--zctx 3` implemented in
  MScleanQDPSFX.py, unit-tested (b-major layout / round-trip /
  zero-init identity / ±1-slice locality / no cross-volume leakage all
  exact) and smoke-trained (smoke_zctx, 1 epoch GPU 0, 1.7 it/s, sane
  losses; zctx_block saved+loaded; e0 eval 30.1; zero-init last conv
  moved to ~9e-3 after one epoch, so it is optimized). Note
  z_channels = 4: the context block operates in a 4-channel space —
  tiny capacity, right location; widen only if the direction works.

## External audit round 2 (2026-11-28) — three corrections, all verified

**1. "PSF information cutoff" was mis-justified; now measured (auditor
right on reasoning, original number survives). [REFUTED in part,
2026-11-28 — see the erratum appended below this item.]** The degradation blur is
non-separable (degrade.py:39): amplitude = exp(−0.5·(fz/(a+b·fr))^p)
with a=0.00604, b=0.0429, p=1.385 — the axial cutoff WIDENS with
lateral frequency. At fz=0.0373 (the 13.4 crossing) the transfer is
2e-3 at fr=0 but 5% at fr=0.1 and 10% at fr=0.15: the old "axial PSF
transfer ~1e-3" was the fr=0 worst case only. The right criterion is
SNR, now measured (val block 1, Hann-tapered 3D spectra; clean =
apply_transfer(truth)[::8] in window units; noise floor from the empty
spectral corner fr>0.42, fz>0.05 = 44 /bin — conservative; white
camera model alone predicts 8.7):

| fz band (z_res) | peak SNR over fr | reading |
|---|---|---|
| 0.030–0.037 (13.5–16.7) | 8.5 | supported |
| 0.037–0.045 (11.1–13.5) | 0.34 (0.25–0.34, FLAT in fr) | transition: partial information (≈1.3–1.7 under the white-only floor) |
| 0.045–0.0525 (9.5–11.1) | 0.05 | effectively prior-driven |
| 0.0525–0.0625 (8–9.5) | 0.016 | prior-driven |

Striking: the SNR contour is nearly flat in fr — the rising transfer
and the falling object spectrum almost exactly cancel — so a
single-number support edge IS justified, at fz ≈ 0.037 (conservative
floor) to ≈ 0.045 (white-only floor), i.e. z_res ≈ 11–13.5.
Consequences: the 17.2→13.4 PSF-replay gain ran inside measured
support; the 13.4→11.1 climb used a transition band with partial data
support (Wiener gain up to ~0.25, not zero — "purely prior-driven" was
too strong there); below z_res ≈ 11 the reconstruction is genuinely
prior-driven (SNR ≤ 0.05 conservative, ≤ 0.26 generous). Milestone
unchanged.

> **Erratum (2026-11-28, independent re-audit — two-agent validation).**
> The measurement above is refuted on three method errors, and both key
> sub-claims fall. (a) **Colored-noise corner floor**: the noise is
> colored by the per-block in-plane resample (3–5× power drop toward
> the spectral corner), so the fr>0.42/fz>0.05 corner floor is the
> spectrum MINIMUM, not conservative (v00001 corner 47 vs in-band
> 56–86 counts²; v00000 corner 10 vs in-band 33–50). (b) **Wrong white
> prediction**: the white-camera "8.7/bin" is ~10× wrong. (c)
> **Unscaled transfer width**: the analysis used the unscaled transfer
> although val blocks use width 1.07, overestimating signal 2–3.5×
> near the edge; ceiling-clip harmonics (~0.04–0.07% clipped voxels)
> further inflate apparent high-fz "signal" (85% of the naive residual
> variance there). Corrected, by bit-exact degradation replay
> (reproduces the stored degraded TIFFs with max|sim−deg| = 0.0): the
> SNR=1 contour is NOT flat in fr — it falls ~2× across fr (fz ≈
> 0.033–0.036 at fr<0.05; 0.025–0.030 at fr 0.10–0.15; 0.016–0.024 at
> 0.15–0.25; fr>0.25 never reaches 1) — and the per-bin SNR=1 edge is
> z_res ≈ **14.0–18.5** (best bin 14.0), not 11–13.5. The empirical
> Wiener (best linear reweighting) bound is z_res ≈ **14.7–15.8**, and
> pooled raw-data coherence with truth crosses 0.5 at z_res ≈
> **17.0–17.2** — exactly the cubic score. So the 13.4→11.1 climb did
> NOT run through a partial-information band: everything below z_res ≈
> 15–16, including 12.4 and 11.1, is prior-driven reconstruction.
> Milestone still unchanged. Full record:
> 2026-11-28-trackA-validation.md.

**2. Decoder description was wrong (auditor right).** netG =
ed023emsfpnu ∈ UPSAMPLE_GENERATORS (registry.py:22,50) →
deconv3d_bn_block instantiates the use_upsample branch: NEAREST-
UPSAMPLE + Conv3d(k3), not ConvTranspose3d(k4,s2) (ed023eMSfpn.py:
173-181). The research-synthesis bullet described the un-instantiated
branch. Corrected implications: the full-res tail after the last
upsample op is TWO convs (up1's k3 conv + conv7_k), not one — still
thin, so --refine_hr's motivation stands with corrected arithmetic.
--zshuffle's motivation restated for the real baseline: nearest
upsampling is a zero-order hold along Z (sinc attenuation + aliasing
replicas; both z-phases copy the same slice and differ only through
the following shared conv); a learned per-phase sub-pixel head remains
the right counter. No slate-5 change needed.

**3. D-collapse diagnosis overstated (auditor right); now measured.**
(a) The G adversarial loss is BCE(logits, 1) = softplus(−logits) — the
standard NON-saturating heuristic; "vanilla saturating BCE" in the
2026-11-25 plan was wrong. (b) All adversarial terms are mean-reduced
with fixed weights (backward_d: dxx averaged over orientations + dx;
equilibrium 1.386, matching logs), so the ~24:1 fake:real SLICE COUNT
is a sample-diversity asymmetry (D sees ~24× more distinct fake
patches than real per step; small recurring real pool → overfit RISK),
not a loss-weighting imbalance. (c) Measured live-game trajectories
(epoch-end log values): pre-R1 advms0gn_e300 shows NO collapse over
300 epochs — axx flat ~0.89, dxx_x 0.89→0.82 (mild persistent D
advantage, nothing like the mp game's 24/4e-8); r1ttur_r1 sits at
equilibrium (axx 0.70, dxx_x 0.95). So R1+TTUR demonstrably moved the
game to equilibrium and gained 12.4→11.1, but the mechanism story "D
saturation killed the gradient" is refuted as stated; the honest
version is "mild D advantage + stall, cause unproven." (d) R1 (γ=1)
and TTUR (lr_g×0.5, which also slows the whole AE/VQ stack) were never
separated — r1only_r1 / tturonly_r1 added to the reserve ablation list
(candidate slate-6 slots alongside wider zctx).

## Slate 4 terminated early (2026-11-28, user decision)

All three Track-B runs stopped by the user at ~e190 (mpd_r2 last
checkpoint e190; mpdhinge_r1 and mpd9_r1 e180), after the mp_d
construction invalidation made their D-recipe question moot. Their
e120–e180 checkpoints are saved (every 20) and can be scored later if
the mpd_r2 seed-noise question (was mpd_r1's 10.5 within the 10.6–10.8
combo seed band?) becomes paper-relevant. Launcher and e120–200 scorer
tasks stopped; all 8 GPUs verified idle (2 MiB, 0 %). Slate 5 was
cancelled before launch — nothing is running or queued.

## VQ codebook DDP desync (2026-11-28, external audit) — confirmed, measured, fixed

Audit point: `_restart_dead` replaced dead code vectors independently on
each GPU; DDP syncs gradients, not parameter writes. CONFIRMED: every
campaign run has `--vq_restart` (proxy.sh base) on 2-GPU DDP, so the
bug was live everywhere. Checkpoints save on rank 0 only, so all scored
results used one coherent codebook — the damage is to training
dynamics: rank 1 computed gradients against a drifted codebook for
~299/300 epochs, and those gradients averaged into every update.

MEASURED (real 2-GPU smoke, old behaviour + probe): codebooks diverge
at the FIRST restart by max|diff| 1.0–1.9 across the four quantizers —
enormous on unit-normalized codes (2.0 = antipodal) — and stay
diverged (smoke_vqrbug log). Historical magnitude over 300 epochs is
not recoverable from saved artifacts; slate 6's r1ttur_r3 (fixed code,
same recipe) is the direct A/B against the old 11.09/11.45 band.

FIX (models/quantize.py + MScleanQDPSFX.on_train_batch_end): under DDP
the in-forward restart is disabled (it only caches the rank's encoder
samples); every `vq_restart_every` optimizer steps the hook — which
fires once per step on EVERY rank, lockstep by construction —
all-reduces the usage counters (identical dead mask + resync), restarts,
and broadcasts rank 0's codebook + counters. First attempt put the
collectives inside forward gated on per-quantizer counters and
DEADLOCKED (NCCL watchdog): those counters are not in lockstep across
ranks — hence the hook design. Fallback semantics: a model without the
hook gets NO restarts under DDP (synced codebooks, dead codes stay
dead) — strictly safer than desynced restarts. Debug: VQR_VERIFY=1
prints cross-rank deviation per restart; VQR_UNSYNCED=1 restores the
old behaviour for measurement.

VERIFIED (smoke_vqrfix, 2-GPU, VQR_VERIFY=1): max|diff| = 0.000e+00 on
all four quantizers at every restart.

## Slate 6 (launched 2026-11-28 ~21:4x, first slate on fixed code)

Track-A base (`--l1how psf --skipl1 1 --psf_bg -0.85 --save_d
--adv_ms 0 --n_epochs 300 --yaml aisr_gn`), all claim-intact:

| run | GPUs | flags added | question |
|---|---|---|---|
| r1ttur_r3 | 2,3 | `--r1 1 --lr_g_factor 0.5` | fix A/B vs old 11.09/11.45 band + fixed-code both-on cell + n=3 |
| r1only_r1 | 4,5 | `--r1 1` | is the 12.4→11.1 gain the gradient penalty? |
| tturonly_r1 | 6,7 | `--lr_g_factor 0.5` | ...or the halved generator/AE lr? |

e50 gate armed (kill z_res > 15 or false > 0.05). Slate-7 queue:
inject_recon_r1 (inject the codec's own 2D reconstruction, detached —
decomposes the bottleneck price into information-vs-form, claim-intact),
refinehr_r1 (`--refine_hr 2` alone), zshuffle_r1 (`--zshuffle` alone;
zero-init adapter rules out init-time periodic artifacts; axial
power-spectrum watch at scoring).

### --inject_recon implemented (2026-11-28, while slate 6 trains)

`--inject_recon` in models/MScleanQDPSFX.py: the codec's own slice-wise
2D reconstruction decode(sum(scale_latents)) — recomputed from the
latents INSIDE _netg_decode, so training, full inference, and
stored-code decoding see the identical signal — enters the same
pre_up2/pre_up1 inject points through zero-init ControlNet-style
adapters (rinj_convs, mirror of xinj_convs). The reconstruction is
DETACHED: the 3D losses train only the adapters; the 2D codec keeps
training only through its own VQ loss. Codes-only, claim-intact.
Mutually exclusive with --inject_x (same inject points). Training
reuses self.reconstructions (computed by generation() from the same
latents) instead of a second decoder pass.

Unit tests (GPU 1, random input, 2026-11-28): (1) zero-init identity
flag-on vs flag-off max|diff| = 0.000e+00; (2) full vs encode→decode
max|diff| = 0.000e+00 (the claim-critical stored-code path); (3) grads
reach the adapter output convs (8.96) and the 2D decoder gets exactly 0
through the injection (conv_in excluded — the trunk uses it
legitimately); (4) nudged adapters change the output (wiring live).

### Slate 6 — e50 gate (all pass; kill criteria z_res>15 / false>0.05)

| run | e10 | e30 | e50 | false@e50 | corr@e50 |
|---|---|---|---|---|---|
| r1ttur_r3 | 17.2 | 14.9 | **13.5** | 0.014 | 0.823 |
| r1only_r1 | 21.3 | 16.3 | **14.4** | 0.015 | 0.810 |
| tturonly_r1 | 15.8 | 14.4 | **13.7** | 0.022 | 0.798 |

Early read (e50 is far from the plateau — r1ttur_r1 hit 11.09 at e260):
both single-lever runs are close to the both-on cell; tturonly starts
fastest (as expected: halved G lr slows G but the D pressure shapes
early), r1only starts slowest but catches up by e50. No separation yet
that survives noise; decision reads come at e100+.

### Slate 6 — e60–e100 (z_res / false)

| run | e60 | e70 | e80 | e90 | e100 | false@e100 | corr@e100 |
|---|---|---|---|---|---|---|---|
| r1ttur_r3 | 12.9 | 12.3 | 12.1 | 11.7 | 12.0 | 0.010 | 0.837 |
| r1only_r1 | 14.0 | 13.9 | 13.5 | 13.5 | 13.0 | 0.012 | 0.823 |
| tturonly_r1 | 13.6 | 13.3 | 13.4 | 13.4 | 13.3 | 0.025 | 0.802 |

Mid-run read: the both-on cell is ~1.0–1.5 px ahead of either single
lever, which both sit at ~13.0–13.5. If this holds to the plateau, the
12.4→11.1 step was SYNERGISTIC (R1 regularizes the D; the halved G/AE
lr keeps the regularized D ahead), not attributable to either lever
alone — r1only is still drifting down (13.5→13.0 over e90→e100) and
gets the benefit of the doubt until its plateau. tturonly looks
plateaued at ~13.3 with the worst false rate (0.025). r1ttur_r3 is
tracking the old r1ttur band on fixed-codebook code (fix A/B still
open until matched plateau epochs, e220+).

### Slate 6 — e120–e200 (z_res; false/corr at e200)

| run | e120 | e140 | e160 | e180 | e200 | false | corr |
|---|---|---|---|---|---|---|---|
| r1ttur_r3 | 11.6 | 11.4 | 11.4 | 11.1 | **11.1** | 0.010 | 0.845 |
| r1only_r1 | 12.5 | 12.4 | 11.9 | 12.1 | 11.7 | 0.010 | 0.838 |
| tturonly_r1 | 13.3 | 13.6 | 13.5 | 13.9 | 14.1 | 0.028 | 0.785 |

Reads: (1) r1ttur_r3 reaches the old band floor (11.09) already at
e180–200 — 60–80 epochs earlier than r1ttur_r1 (e260) — with better
corr (0.845 vs 0.841); whether it lands BELOW the band (= codebook fix
mattered) is still open through e290. (2) tturonly is in late z_res
DECAY (13.3→14.1 since e120, false and corr worsening) — the halved-lr
lever alone does not prevent the D-overfit degradation R1 was brought
in to fix; TTUR-alone is effectively eliminated. (3) r1only is still
improving (12.5→11.7) and no longer clearly synergy-limited — it may
converge toward the both-on cell, only slower; plateau verdict open.

### Slate 6 — final (e220–e290) and VERDICTS

| run | e220 | e240 | e260 | e280 | e290 | plateau | false | corr |
|---|---|---|---|---|---|---|---|---|
| r1ttur_r3 | 11.2 | 11.2 | 11.1 | 11.1 | 11.2 | **≈11.14 (e180–290)** | 0.012 | 0.844 |
| r1only_r1 | 12.0 | 11.9 | 11.7 | 11.8 | 11.7 | ≈11.8 (e260–290) | 0.012 | 0.841 |
| tturonly_r1 | 14.2 | 14.4 | 14.6 | 14.8 | 15.2 | decaying, no plateau | 0.028 | 0.775 |

**Verdict 1 — codebook-fix A/B: effect ≈ 0.** r1ttur_r3 (fixed,
synced codebooks) plateaus at ≈11.14, inside the old unseeded band
11.09–11.45 (favorable end, ~0.2 px — within seed noise). The desync
bug did not measurably distort the headline scores; all pre-fix
comparisons remain valid. No advms0gn rerun needed. Convergence was
faster (band floor reached by e180 vs e260), which is consistent with
healthier codebook dynamics but also within run-to-run variation —
not claimed.

**Verdict 2 — the 12.4→11.1 mechanism is now ATTRIBUTED.** R1 is the
primary driver: alone it reaches ≈11.8 (most of the step) and holds a
stable plateau with false 0.012. TTUR alone is eliminated — it decays
monotonically from e120 (13.3→15.2 at e290, false 0.028): halved G/AE
lr does not prevent the late D-overfit degradation. On top of R1,
TTUR adds a real ≈0.6 px at plateau plus much faster convergence —
synergy in the sense that TTUR's value exists only under R1.

**Track A best (certified recipe): R1 γ=1 + TTUR (lr_g_factor 0.5) =
z_res ≈ 11.1 px, corr 0.84, false ≈ 0.01, reproduced on fixed code
(n=3 counting the pre-fix band).** Slate 7 builds on this recipe.

## Slate 7 (launched 2026-11-29 ~02:4x, on the certified recipe)

Base = Track-A base + the slate-6-certified D recipe
(`--l1how psf --skipl1 1 --psf_bg -0.85 --save_d --adv_ms 0
--n_epochs 300 --yaml aisr_gn --r1 1 --lr_g_factor 0.5`), one new
claim-intact flag per run (never combined — attribution):

| run | GPUs | flag | question |
|---|---|---|---|
| inject_recon_r1 | 2,3 | `--inject_recon` | does the codec's own 2D recon (detached, zero-init adapters) make retained code info easier to use? decomposes the Track-B bottleneck price into information-vs-form |
| refinehr_r1 | 4,5 | `--refine_hr 2` | more full-res decode-tail capacity where the beyond-support band is synthesized |
| zshuffle_r1 | 6,7 | `--zshuffle` | learned per-phase axial sub-pixel head vs the nearest-upsample zero-order hold (axial power-spectrum watch at scoring reads) |

Reference: both-on recipe alone = plateau ≈11.14 (r1ttur_r3). e50 gate
armed (kill z_res > 15 or false > 0.05); zshuffle additionally watched
for sub-pixel periodic artifacts in the axial spectrum.

### Slate 7 — e50 gate (z_res / false)

| run | e10 | e30 | e50 | false@e50 | corr@e50 | gate |
|---|---|---|---|---|---|---|
| inject_recon_r1 | 18.8 | 15.8 | 14.7 | 0.015 | 0.802 | pass |
| refinehr_r1 | 23.5 | 15.8 | 15.2 | 0.015 | 0.793 | **conditional stay** |
| zshuffle_r1 | 17.3 | 14.0 | **12.8** | 0.014 | 0.823 | pass |

refinehr_r1 technically trips the z_res>15 kill line (15.2) but is
descending, with a clean false rate — the extra full-res blocks slow
early convergence (worst e10 of the slate), which is not the stuck-at-
interpolation failure the gate targets, and no run is queued for its
GPUs. Stay condition recorded BEFORE the read: kill at e70 unless
z_res ≤ 14.5. Early shape: zshuffle_r1 is the fastest slate-7 start
and already ahead of the recipe-only run at e50 (12.8 vs r1ttur_r3's
13.5); slate-6 showed e50 ordering is weakly predictive of plateaus —
no calls yet.

### Slate 7 — e60–e100 (z_res; reference r1ttur_r3 = 12.0 @ e100, plateau 11.14)

| run | e60 | e70 | e80 | e90 | e100 | false@e100 | corr@e100 |
|---|---|---|---|---|---|---|---|
| inject_recon_r1 | 14.4 | 14.0 | 13.9 | 13.6 | 13.5 | 0.011 | 0.822 |
| refinehr_r1 | 14.2 | 13.7 | 13.6 | 12.8 | 13.0 | 0.012 | 0.820 |
| zshuffle_r1 | 12.3 | 12.4 | 12.4 | 12.1 | 12.0 | 0.011 | 0.831 |

refinehr_r1 stay condition met (13.7 ≤ 14.5 at e70) — run continues.
All three are at or behind the recipe-only trajectory at e100; zshuffle
on par (12.0 = r1ttur_r3's e100), the other two ~1–1.5 px behind.

**zshuffle ARTIFACT FLAGGED (axial power-spectrum watch, e100 vs
r1ttur_r3 e290, 2 val blocks, 256² crops):** a period-2 axial
alternation — power at fz = 0.50 cyc/px is 4.2e4× the recipe's and
~1000× its own neighboring band (local shoulder 3.97 vs recipe 0.48);
the spike is confined to fz ≥ 0.492 (broadband 0.44–0.48 is ~10–30×,
the fz = 0.25 band is clean, ratio 1.0 locally). This is exactly the
predicted sub-pixel phase artifact of the per-phase Z head: the two
z-phases of the final x2 stage develop different mean responses.
z_res/corr/false do not see it (they live far below Nyquist). Caveat:
e100-vs-e290 comparison — re-measure at e200; if the spike persists,
zshuffle is disqualified as a claim-carrying model regardless of its
z_res (hallucinated periodic texture), though a phase-coupling penalty
or shared-phase-mean constraint could be a future repair. Script:
scratchpad/zspec_check.py.

### Slate 7 — e120–e200 (z_res; recipe-only reference 11.6→11.1 over the same range)

| run | e120 | e140 | e160 | e180 | e200 | false@e200 | corr@e200 |
|---|---|---|---|---|---|---|---|
| inject_recon_r1 | 13.0 | 12.9 | 12.9 | 12.8 | 12.4 | 0.012 | 0.830 |
| refinehr_r1 | 12.8 | 12.4 | 12.5 | 12.6 | 12.1 | 0.014 | 0.831 |
| zshuffle_r1 | 11.7 | 11.6 | 11.6 | 11.4 | 11.3 | 0.011 | 0.838 |

zshuffle tracks ~0.2 px behind the recipe-only trajectory; the other
two are ~1 px behind and still drifting down slowly.

**zshuffle artifact re-measure @e200:** the fz=0.50 spike DECAYS with
training but persists — band ratio vs recipe 66× (was 8791× at e100),
peak-bin ratio 316× (was 42408×), local shoulder 3.57 (recipe 0.48);
fz=0.25 and the 0.44–0.48 broadband are now clean (0.9–3×). Trajectory
~130×/100 epochs shrinkage; final verdict at e290 — parity is unlikely,
so expect disqualification as a claim-carrier unless the e290 spike is
within ~2× of the recipe's band.

### Slate 7 — STOPPED by the user 2026-11-29 (~e290/e250/e290)

All three runs stopped on the e200 read: none improved on the plain
R1+TTUR recipe (≈11.1) — inject_recon and refine_hr ~1 px behind
(information-vs-form null; decode-tail capacity not binding), zshuffle
at parity but carrying the decaying-yet-present fz=0.5 period-2
artifact (66× at e200). Last saved checkpoints: inject_recon_r1 e290,
refinehr_r1 e250, zshuffle_r1 e290 — scoreable later if needed; the
planned e220–290 reads and the e290 spectrum verdict were cancelled
with the stop. GPUs verified clear.

## Slate 8 (launched 2026-11-29 ~16:0x — zctx: the bottleneck itself)

Hypothesis (from slates 6–7): the decoder is not the constraint; the
per-slice-independent quantization destroying inter-slice
partial-volume gradations is. All runs = certified recipe
(`... --r1 1 --lr_g_factor 0.5`) + a zctx variant; claim-intact
(encoder-side, decode codes-only, rate unchanged). Reference: recipe
alone plateau ≈11.14.

| run | GPUs | flags | axis |
|---|---|---|---|
| zctx3_r1 | 2,3 | `--zctx 3` | minimal: ±1 measured slice (±8 HR px) |
| zctx5_r1 | 4,5 | `--zctx 5` | span: ±2 slices (±16 HR px) |
| zctx3w_r1 | 6,7 | `--zctx 3 --zctx_width 32` | capacity: 4→32→4 hidden mixing at fixed span |

`--zctx_width` added to MScleanQDPSFX.py (width=0 default keeps the
committed block bit-identical). Unit tests: structure (4,4,1,1,3) at
width 0 vs (32,4,1,1,3)/(4,32,1,1,1) at 32; zero-init identity 0.000e+00;
full vs encode→decode 0.000e+00; grads flow; nudge changes output.
Smoke (zctxwsmoke, GPU 1): 1.72 it/s, 0 errors, zctx_block
checkpointed, config records zctx_width 32. e50 gate armed
(kill z_res > 15 or false > 0.05). Readout: all ≈11.1 ⇒ inter-slice
context is not the binding constraint (hypothesis falsified); any arm
clearly below ⇒ push the winning axis (K=7 / wider / coarser scales).

### Slate 8 — e50 gate (all pass)

| run | e10 | e30 | e50 | false@e50 | corr@e50 |
|---|---|---|---|---|---|
| zctx3_r1 | 16.8 | 14.5 | **12.3** | 0.011 | 0.827 |
| zctx5_r1 | 24.2 | 15.7 | 13.3 | 0.015 | 0.816 |
| zctx3w_r1 | 19.1 | 15.3 | 13.9 | 0.015 | 0.812 |

zctx3's 12.3 is the best e50 in the campaign (recipe-only 13.5,
zshuffle 12.8). Wider span (zctx5) and wider capacity (zctx3w) both
start slower — consistent with the extra parameters needing longer,
or with minimal ±1-slice context being the right inductive bias.
e50 ordering is weakly predictive (slate-6 lesson); plateau decides.

### Slate 8 — e60–e100 (z_res; recipe-only reference 12.9→12.0 over this range)

| run | e60 | e70 | e80 | e90 | e100 | false@e100 | corr@e100 |
|---|---|---|---|---|---|---|---|
| zctx3_r1 | 12.1 | 12.3 | 11.9 | 11.9 | 11.7 | 0.010 | 0.836 |
| zctx5_r1 | 12.8 | 12.2 | 12.1 | 12.1 | 11.6 | 0.012 | 0.834 |
| zctx3w_r1 | 13.4 | 13.2 | 13.1 | 12.8 | 13.0 | 0.012 | 0.822 |

zctx3 and zctx5 both AHEAD of the recipe-only trajectory at e100
(11.7/11.6 vs 12.0) — the first claim-intact arms to lead at matched
epochs without an artifact caveat; zctx5 has caught zctx3. zctx3w ~1 px
behind. Plateau (e180+) decides whether the lead survives against the
11.14 reference.

### Slate 8 — e120–e200 (z_res; recipe-only reference 11.6→11.1)

| run | e120 | e140 | e160 | e180 | e200 | false@e200 | corr@e200 |
|---|---|---|---|---|---|---|---|
| zctx3_r1 | 11.6 | 11.4 | 11.3 | **10.9** | 11.5 | 0.012 | 0.842 |
| zctx5_r1 | 11.5 | 11.6 | 11.5 | 11.5 | 11.4 | 0.012 | 0.839 |
| zctx3w_r1 | 12.7 | 12.9 | 12.6 | 12.3 | 12.0 | 0.011 | 0.833 |

zctx3's e180 = 10.9 is the first sub-11 Track A read of the campaign,
but e200 bounced to 11.5 — epoch noise, not a plateau shift. Entering
the plateau zone zctx3 oscillates in 10.9–11.5 (mean ≈ 11.3) vs the
recipe's 11.1–11.2: ON PAR, not yet separated. zctx5 flat at ~11.5,
zctx3w still ~1 px behind and converging slowly. Final verdict at
e220–290 plateau means.

### Slate 8 — e220–e290 final plateau (z_res; recipe-only reference 11.09–11.45, plateau mean 11.14)

| run | e220 | e240 | e260 | e280 | e290 | plateau mean | false e220→e290 | corr@e290 |
|---|---|---|---|---|---|---|---|---|
| zctx3_r1 | 11.6 | 11.5 | 11.5 | 11.7 | 11.8 | 11.62 | 0.012→0.016 | 0.842 |
| zctx5_r1 | 11.2 | 11.1 | 11.1 | 11.2 | 11.1 | **11.14** | 0.012→0.014 | 0.841 |
| zctx3w_r1 | 12.0 | 12.1 | 12.0 | 12.0 | 11.9 | 12.00 | 0.012→0.013 | 0.832 |

### Slate 8 VERDICT (2026-11-30): inter-slice-context hypothesis FALSIFIED

No arm improves on the certified recipe (r1ttur_r3 plateau 11.14).
- **zctx5** lands at exact statistical parity: plateau mean 11.14,
  rock-steady 11.1–11.2 across all five reads. The ±2-slice context
  block converges to "do nothing useful beyond the recipe."
- **zctx3** DRIFTS WORSE late: after the 10.9 flash at e180 it climbs
  monotonically 11.5→11.8 over e220–290 with false rate creeping
  0.010 (e120) → 0.016 (e290) — mild late-training degradation, the
  early-convergence lead (best e50/e100 in campaign) does not survive.
  Best stopping point for this arm would be ~e180, but even cherry-
  picking that single read (10.9) is within the recipe's own band
  floor (11.09) + epoch noise.
- **zctx3w** converges slowly to ~12.0, ~0.9 px behind: extra capacity
  in the context block hurts, confirming (with slate-7 refine_hr) that
  capacity is not the binding constraint anywhere we have added it.

Interpretation: giving the encoder pre-VQ access to neighbouring
measured slices does not recover inter-slice partial-volume
information at the plateau — either the recipe's decoder already
extracts what the per-slice codes retain, or the information destroyed
by slice-wise quantization cannot be re-encoded into the same
rate-fixed codebook. The inter-slice-context door closes alongside
latent-format (inject_recon), decode-tail capacity (refine_hr), and
axial-shuffle augmentation (zshuffle).

Campaign standing after slates 6–8: certified Track A best remains
**R1 γ=1 + TTUR = 11.14** (z_res). Every claim-intact variant tried on
top of it lands at parity or worse. Remaining unexplored axes (stock):
coarser/extra latent scales (rate axis), zshuffle + phase-coupling
penalty (repair), genband/genhr variants, loss-side axial-spectrum
shaping.

### Slate 8 — summary paragraph

Slate 8 tested whether per-slice-independent quantization is the
binding constraint by giving the encoder pre-VQ access to neighbouring
measured slices (`--zctx K`: a zero-init residual Conv3d context block;
decode stays codes-only, rate unchanged). Three arms on the certified
R1+TTUR recipe: zctx3 (±1 slice), zctx5 (±2 slices), zctx3w (±1 slice,
32 hidden channels). The hypothesis is falsified. zctx3 produced the
campaign's best early trajectory (best e50 and e100, and the lone
sub-11 read, 10.9 at e180) but drifted worse over the plateau
(11.5→11.8 at e220–290, false rate creeping 0.010→0.016); zctx5
converged to exact statistical parity with the recipe (plateau mean
11.14, steady 11.1–11.2); zctx3w settled ~0.9 px behind, confirming
again that added capacity hurts rather than helps. Either the decoder
already extracts everything the per-slice codes retain, or the
inter-slice partial-volume information destroyed by slice-wise
quantization cannot be re-encoded into the same rate-fixed codebook.
With this, four claim-intact doors are closed on top of R1+TTUR
(latent format, decode-tail capacity, axial shuffle, inter-slice
context); the certified Track A best remains z_res ≈ 11.14.

## Audit round 3 (2026-11-30, post-merge) — two High findings, both fixed

**1. VQ fix disabled restarts for the canonical command.** Confirmed: the
quantizer (shared by every VQ model) defers in-forward restarts under
synced DDP, but the ddp_sync_restart hook lived only in MScleanQDPSFX —
so `--vq_restart` silently stopped firing on multi-GPU for MScleanQD,
the model of the canonical README/run.sh command. Fix: the hook moved
into MSclean.on_train_batch_end (the class that instantiates
VectorQuantizerVQR), subclass override removed — one copy, inherited by
every VQ model. Verified by (a) a dispatch probe: MScleanQD / QDPSF /
QDPSFX all resolve on_train_batch_end to MSclean's; fake-DDP (world 2)
fires ddp_sync_restart on all 4 quantizers at step vq_restart_every;
single-GPU is a no-op (in-forward path unchanged); (b) a real 2-GPU
smoke of the canonical MScleanQD proxy command with VQR_VERIFY=1
--vq_restart_every 20: restarts fire with cross-rank codebook
max|diff| = 0.000e+00 at every interval through step 280.

**2. Winner merged but not documented/ready-to-load.** Fixed by pinning
one exact checkpoint, named **`synth_r1ttur_r3`**:
- `checkpoints/synth_r1ttur_r3/` — the 7 generator-side EMA module
  weights of MScleanQDPSFX/r1ttur_r3 **epoch 260** (rank-0 dir
  20261128_210837), plus config.json (effective hyperparameters + exact
  launch command), aisr_gn.yaml, the training-time model source
  snapshot, SHA256SUMS over every file, and PROVENANCE.md.
- `inference/registry.py` — entry `synth_r1ttur_r3` (epoch 260, nm 11g
  γ 0.7 / γ_lo −0.8; model_file omitted so the committed training-time
  snapshot is loaded). Validated: Engine.from_registry loads all 7
  modules; codes-only decode == full path bit-exact (0.000e+00);
  codes (1,16,2,2)/(1,16,4,4)/(1,16,8,8)/(1,16,16,16) → 128³ from
  128×128×16.
- `synthetic/sweep/winner.sh` — the named training recipe (exact proxy
  command of the winner).
- Status doc carry-forward re-designated: `synth_r1ttur_r3` (fixed
  codebook, plateau mean ≈11.14) supersedes pre-fix r1ttur_r1 e260,
  which is kept as historical reference only.
- Scope stated everywhere: this is the SYNTHETIC winner; `skipU_qd`
  remains the canonical THX10 real-data model; transfer of
  synth_r1ttur_r3 to real data is UNVERIFIED.

## Track S (supervised oracle) — infrastructure, 2026-11-30

Purpose: measure the ceiling of DIRECT supervision on this architecture
(slate 9), separating "the criterion is the binding constraint" from
"the architecture/information is". NOT claim-intact for real data (no
truth exists there); all results go under this Track S heading.

**Split audit (prerequisite): clean.** 400 train blocks (s00000–s00399,
seeds 100000–100399) vs 24 val blocks (v00000–v00023, seeds
900000–900023): disjoint seed ranges, every block an independently
rendered phantom; training reads only train/deg; gt/val never enters
training. Caveat recorded: train and val share the scene-parameter
distributions (by design — in-distribution reconstruction).

**gt/train** (`synthetic/phantom/gt_train.py`): re-renders the train
truth from the manifest (deterministic) and stores it loader-ready at
train/gt/sXXXXX.tif — window units [-1, 1], window→shift→clip in
exactly evaluate.py's order (clipping before the order-3 resample shift
differs by up to 0.17 near saturated voxels — caught by check D below),
laterally on the deg grid (evaluate.resample_shift, s = 0), float16,
~45 GB. Provenance checks (all must pass before generation):
- A. re-render v00000 == stored gt/val: 0.000e+00 (no library drift)
- B. degradation replay v00000 == stored val/deg: 0.000e+00
- C. degradation replay s00000 (manifest width) == train/deg: 0.000e+00
- D. make_target == evaluate.truth_aligned (interior): 1.255e-03
  (float16 quantization) — the target IS the scored truth convention.

**--lamb_sup** (MScleanQDPSFX): with `--direction deg_gt`, generation()
pops the truth view and crops it at the matching 8× z-window (the base
pipeline's shared z_init is wrong for a view at a different Z rate);
backward_g adds lamb_sup · L1(out0, truth crop). No new modules. Unit
tests (all PASS): strict state_dict load flag-on↔off + eval bit-identity
0.000e+00; planted z_init=7 → sup_target == gt[56:184] exactly, input
crop exact, shapes match, cropz restored; 'sup' in loss_dict with
gradient reaching net_g and correct weighting; real loader direction
deg_gt pairs subjects with shared lateral crop (corr(deg_i, gt_8i) =
0.724 vs −0.092 laterally rolled).

**gt/train generated**: 400/400 blocks, 43 GB, 1415 s (16 workers).

**Smokes (2-GPU, canonical recipe + `--direction deg_gt --lamb_sup 10`)**:
- supsmoke (num_workers 1): trains cleanly, loss descends, 0 errors,
  e0 checkpoint has the 7 generator modules, config records lamb_sup/
  direction, e0 loads and scores through synthetic.evaluate — but
  0.46 it/s: the single-worker loader stalls the GPU reading +
  11g-mapping a 113 MB truth block per sample (~36 h/300 epochs).
- `--num_workers` added (get_args/train.py, default 1 = old behavior):
  supsmoke2 with `--num_workers 6` recovers 1.49–1.56 it/s
  (~2.1 min/epoch — the recipe baseline), 0 errors.

Slate 9 is ready to launch (3 × 2 GPUs, ~11–12 h): sup_r1 (recipe +
lamb_sup 10), suponly_r1 (lamb_sup 10, --adv 0), supnopsf_r1 (recipe +
lamb_sup 10, --lamb 0). Awaiting user go.

## Slate 9 — Track S supervised oracle (launched 2026-11-30 ~19:1x, branch syth_supervised)

Base P = winner recipe + "--direction deg_gt --lamb_sup 10
--num_workers 6" (+ --save_d). ~2.1 min/epoch, ends ~11 h.

| run | GPUs | delta | question |
|---|---|---|---|
| sup_r1 | 2,3 | — | ceiling of supervision ADDED to the winner |
| suponly_r1 | 4,5 | `--adv 0` | pure-regression ceiling (adv is a pure weight — checked: no code path disables G training at adv 0; D trains on nothing, harmless) |
| supnopsf_r1 | 6,7 | `--lamb 0` | is the PSF replay term redundant under truth supervision? |

Readout logic against the 11.14 reference: sup_r1 plateau ≈ 11 ⇒ the
criterion was NOT binding — architecture/information is, and z_res 8
is out of reach for this model class; sup_r1 well below 11 ⇒ the
criterion was binding, and the gap sup_r1 − 11.14 prices what an
unsupervised surrogate (spectrum shaping / phase coupling / spectral D)
could at best recover. suponly vs sup_r1 separates the adversarial
term's role under supervision. ORACLE track: not claim-intact for real
data (truth does not exist there).

Standard cadence: e10/30/50 gate armed on GPU 0 (kill z_res > 15 or
false > 0.05; suponly judged leniently on false — a posterior-mean
model is expected to be dim/blurry, not false-positive-prone).

### e10/30/50 gate (scored 2026-11-30, GPU 0) — ALL PASS, no kills

`tag set psnr corr corr_u z_res false recall bright z_off`

```
sup_r1_e010      val  21.92 0.781 0.607 14.5 0.009 0.937 0.0762  0.24
suponly_r1_e010  val  23.15 0.831 0.718 11.8 0.005 0.937 0.0756  0.52
supnopsf_r1_e010 val  21.81 0.799 0.624 12.6 0.003 0.919 0.0629  0.01
sup_r1_e030      val  23.07 0.833 0.652 11.3 0.004 0.962 0.0761  0.14
suponly_r1_e030  val  23.87 0.862 0.736  9.7 0.003 0.953 0.0724  0.18
supnopsf_r1_e030 val  23.81 0.870 0.714  8.9 0.001 0.949 0.0669  0.04
sup_r1_e050      val  24.53 0.882 0.750  8.7 0.002 0.968 0.0735  0.16
suponly_r1_e050  val  24.06 0.870 0.740  9.3 0.002 0.957 0.0727  0.24
supnopsf_r1_e050 val  24.98 0.892 0.762  7.7 0.001 0.959 0.0685 -0.05
```

Early read (e50, plateau still ahead): the criterion WAS binding, by a
wide margin. All three arms are already below the certified Track A
best (11.14) by e30–50, and **supnopsf_r1 crosses the z_res 8
milestone at e50 (7.7, corr 0.892, false 0.001)** — the first run of
the campaign under 8. Supervision recovers axial structure the
unsupervised criterion never asked for, at a fraction of the epochs.
Secondary reads: (1) suponly (no adversarial) reaches 9.3 — direct
L1-to-truth alone does most of the work; adversarial still helps
(sup_r1 8.7 vs suponly 9.3 at e50). (2) supnopsf > sup_r1 at every
gate epoch — under truth supervision the PSF replay term is not just
redundant but a drag (its blur-consistency target competes with the
sharp truth target). ORACLE numbers — not claim-intact for real data.

e60–100 scorer armed on GPU 1 per standard cadence.

### e60–100 (scored 2026-12-01, GPU 1)

```
sup_r1_e060      val  24.71 0.888 0.753  8.1 0.002 0.969 0.0732  0.16
suponly_r1_e060  val  24.23 0.875 0.743  9.1 0.002 0.959 0.0726  0.26
supnopsf_r1_e060 val  25.20 0.898 0.765  7.5 0.001 0.962 0.0692 -0.04
sup_r1_e070      val  24.89 0.892 0.756  8.1 0.002 0.971 0.0737  0.18
suponly_r1_e070  val  24.43 0.881 0.747  9.0 0.002 0.963 0.0726  0.22
supnopsf_r1_e070 val  25.39 0.902 0.768  7.3 0.001 0.965 0.0694 -0.05
sup_r1_e080      val  24.95 0.894 0.757  8.0 0.002 0.972 0.0738  0.19
suponly_r1_e080  val  24.58 0.886 0.749  8.7 0.002 0.966 0.0731  0.19
supnopsf_r1_e080 val  25.49 0.905 0.770  7.1 0.000 0.966 0.0691 -0.05
sup_r1_e090      val  25.03 0.896 0.759  7.8 0.001 0.973 0.0738  0.21
suponly_r1_e090  val  24.73 0.890 0.751  8.5 0.002 0.967 0.0729  0.20
supnopsf_r1_e090 val  25.58 0.907 0.772  7.1 0.000 0.967 0.0690 -0.04
sup_r1_e100      val  25.12 0.898 0.760  7.7 0.001 0.974 0.0740  0.19
suponly_r1_e100  val  24.78 0.892 0.752  8.4 0.001 0.968 0.0727  0.21
supnopsf_r1_e100 val  25.66 0.909 0.774  7.0 0.000 0.968 0.0690 -0.05
```

At e100: supnopsf_r1 7.0 / sup_r1 7.7 / suponly_r1 8.4 — ordering
stable at every epoch (supnopsf < sup < suponly), all three still
descending ~0.1–0.2 per 10 epochs, no plateau yet, false ≈ 0. Two arms
under the z_res 8 milestone; suponly (pure regression) approaching it.

e120–200 scorer armed on GPU 0 per standard cadence.

### e120–200 (scored 2026-12-01, GPU 0)

```
sup_r1_e120      val  25.26 0.901 0.762  7.4 0.001 0.975 0.0740  0.18
suponly_r1_e120  val  24.97 0.896 0.756  8.1 0.001 0.970 0.0727  0.23
supnopsf_r1_e120 val  25.75 0.910 0.775  6.9 0.000 0.968 0.0688 -0.05
sup_r1_e140      val  25.39 0.904 0.764  7.5 0.001 0.976 0.0741  0.20
suponly_r1_e140  val  25.07 0.898 0.758  7.9 0.001 0.971 0.0720  0.22
supnopsf_r1_e140 val  25.83 0.912 0.776  6.9 0.000 0.969 0.0688 -0.03
sup_r1_e160      val  25.48 0.906 0.766  7.4 0.001 0.977 0.0745  0.17
suponly_r1_e160  val  25.12 0.899 0.759  7.8 0.001 0.972 0.0721  0.23
supnopsf_r1_e160 val  25.90 0.914 0.777  6.8 0.000 0.970 0.0688 -0.03
sup_r1_e180      val  25.55 0.907 0.767  7.4 0.001 0.978 0.0749  0.16
suponly_r1_e180  val  25.15 0.899 0.759  7.8 0.001 0.973 0.0719  0.23
supnopsf_r1_e180 val  25.97 0.915 0.779  6.7 0.000 0.970 0.0687 -0.02
sup_r1_e200      val  25.57 0.908 0.767  7.4 0.001 0.978 0.0752  0.16
suponly_r1_e200  val  25.17 0.900 0.760  7.9 0.001 0.973 0.0719  0.24
supnopsf_r1_e200 val  26.00 0.916 0.780  6.7 0.000 0.971 0.0686 -0.02
```

Plateaus forming: sup_r1 flat at 7.4 since e120; suponly_r1 flat at
7.8–7.9; supnopsf_r1 still creeping down, 6.9 → 6.7. All three under
the z_res 8 milestone, false ≈ 0, psnr/corr still rising slightly.

e220–290 scorer armed on GPU 1 per standard cadence.

### e220–290 (scored 2026-12-01, GPU 1)

```
sup_r1_e220      val  25.59 0.908 0.768  7.2 0.001 0.979 0.0754  0.15
suponly_r1_e220  val  25.19 0.901 0.760  7.8 0.001 0.974 0.0720  0.23
supnopsf_r1_e220 val  26.01 0.916 0.781  6.7 0.000 0.971 0.0685 -0.01
sup_r1_e240      val  25.61 0.908 0.769  7.4 0.001 0.979 0.0757  0.16
suponly_r1_e240  val  25.22 0.901 0.761  7.8 0.001 0.974 0.0724  0.25
supnopsf_r1_e240 val  26.01 0.916 0.782  6.7 0.000 0.972 0.0686 -0.00
sup_r1_e260      val  25.63 0.909 0.769  7.4 0.001 0.979 0.0759  0.17
suponly_r1_e260  val  25.24 0.901 0.761  7.7 0.001 0.974 0.0726  0.25
supnopsf_r1_e260 val  26.02 0.916 0.783  6.7 0.000 0.972 0.0686  0.01
sup_r1_e280      val  25.64 0.909 0.770  7.3 0.001 0.980 0.0762  0.17
suponly_r1_e280  val  25.22 0.901 0.761  7.7 0.001 0.974 0.0726  0.26
supnopsf_r1_e280 val  26.04 0.917 0.784  6.7 0.000 0.972 0.0685  0.01
sup_r1_e290      val  25.66 0.909 0.770  7.2 0.001 0.980 0.0762  0.17
suponly_r1_e290  val  25.23 0.901 0.761  7.7 0.001 0.975 0.0727  0.25
supnopsf_r1_e290 val  26.02 0.916 0.784  6.7 0.000 0.973 0.0685  0.02
```

### VERDICT — slate 9 (Track S supervised oracle)

Plateaus (stable e180–290): **supnopsf_r1 6.7** · sup_r1 7.2–7.4 ·
suponly_r1 7.7. Representative best: supnopsf_r1 e280 (psnr 26.04,
corr 0.917, z_res 6.7, false 0.000, recall 0.972).

1. **The criterion was binding — confirmed, by a wide margin.** The
   recorded readout logic asked whether sup_r1 plateaus near 11 (not
   binding) or well below (binding): it plateaus at 7.2–7.4, ~3.8 px
   below the certified Track A best (11.14). That 11.14 → ~7 gap is
   the headroom an unsupervised surrogate (spectrum shaping, phase
   coupling, spectral D) could at best recover; architecture and
   information were NOT the blockers at 11.
2. **z_res 8 (sampling-limit milestone) is achievable for this model
   class** — all three arms cross it, the best reaching 6.7, beyond
   the original 8× sampling Nyquist. ORACLE result: truth supervision
   does not exist for real data; this bounds, not demonstrates, the
   claim-intact pipeline.
3. **PSF replay term is a drag under supervision**: supnopsf_r1 beats
   sup_r1 by ~0.5–0.6 px at every epoch from e30 on — the
   blur-consistency target competes with the sharp truth target.
   (Claim-intact relevance: none directly — without truth, the PSF
   term is the data term and cannot be dropped.)
4. **Adversarial term's role shrinks under supervision**: worth
   ~0.4–0.5 px (sup_r1 7.3 vs suponly_r1 7.7), vs Track A where it
   carried everything past 13.4. Pure L1-to-truth regression alone
   reaches 7.7 with false 0.001 and no period-2 artifacts.
5. Dim-output caveat held but mild: suponly bright 0.0727 vs sup_r1
   0.0762 — the posterior-mean dimming is small at lamb_sup 10 with
   the l1/pyr/ae terms still on.

Campaign milestone "z_res drastically improves": achieved on the
oracle track (11.14 → 6.7). The claim-intact gap is now precisely
priced at ~4.4 px; closing it needs unsupervised surrogates for what
L1-to-truth supplies — high-band axial phase/amplitude targets.

Figure: `2026-12-01-slate9-overlay-sup-vs-unsup.png` (script
`plot_slate9_overlay.py`) — axial coherence curves rebuilt from the
saved eval sums (identical 50% crossings) for supnopsf_r1 e280 vs
synth_r1ttur_r3 e260 vs cubic, plus XZ panels on v00000.

## Audit round 4 + loss-design study (2026-12-01)

**Audit finding (High, CONFIRMED): supervised truth and PSF replay use
different axial conventions.** `psf_slices` (models/MScleanQDPSF.py:82)
places slice i at plane 8i+3.5 (mean of the two central planes, the
generator's trilinear convention, documented in that file's header);
the dataset/eval/gt_train convention is plane 8i (degradation
point-samples the blurred volume). Proof from fitted eval z-offsets:
r1ttur_r3 (PSF-only) sits at +3.26 — harmless in Track A, where the
whole output shifts coherently and eval fits/removes a global s — but
in Track S the two data terms disagree by 3.5 planes and fight
(sup_r1/suponly z_off +0.17/+0.25 vs supnopsf +0.02). Consequences:
(1) VERDICT claim 3 is WRONG as an explanation — a correctly aligned
forward model would not compete with the sharp truth target; the
supnopsf advantage over sup_r1 is confounded by the misalignment, and
"is PSF replay redundant under supervision" is unanswered; (2) Track A
z_res is unaffected (all second-order residues — two-tap box cos(pi
fz) = 0.99 at the crossing, spline softening, sub-plane misfit — live
far above the measured band); (3) consumers of synth_r1ttur_r3 should
know outputs sit ~3.5 planes deep vs input slices. Proposed fix (not
yet built): opt-in --psf_phase 0 sampling plane 8i; default stays 3.5.

**Loss-design study: the Track A gap is phase, not energy.** From the
saved spectral sums, modeling output = a*truth + incoherent residue
per axial frequency (a = coh*amp, hallucinated amp = sqrt(amp^2-a^2)),
at fz = 0.0625 (the z_res-8 frequency):

```
                 amp    coh    true a   halluc
sup (oracle)     0.71   0.59    0.42     0.57
unsup (11.14)    0.55   0.28    0.15     0.53
cubic            0.05   0.02    ~0       ~0
```

The unsupervised model already carries nearly the right ENERGY in the
gap band (GAN spectrum-matching works); it is misplaced — hallucinated
amplitude equals the oracle's while the truth-locked part is 3x
smaller. Amplitude-only losses (power-spectrum matching, spectral D on
magnitudes) cannot close this; only pixel-aligned (paired) targets
carry phase. Field survey agrees: IsoNet (Weigert 2017) / Self-Net
(Light Sci Appl 2023) lateral pseudo-pair self-supervision is the
workhorse; OT-CycleGAN (Nat Commun 2022) = our Track A with the same
statistics-without-phase failure; DiffuseIR/VTCD diffusion priors are
still distributional.

## Track L — lateral pseudo-pair self-supervision (dataset built 2026-12-01)

**synthetic/phantom/lat_train.py**: IsoNet-style, ported to 3D. From
train/deg ONLY (no truth — claim-intact): cubic-upsample Z 8x (slice i
at plane 8i), rotate a sharp lateral axis into the axial position
(axis x -> sXXXXX files, axis y -> tXXXXX), save the rotated volume as
latgt (float16, window units, 384^3); degrade its new axial axis with
the measured forward model (window-inverse -> apply_transfer ->
every-8th-plane at 8i -> slice artefacts + camera noise, fresh rng
[seed, 22801763], w=(0,0) so the pair stays pixel-aligned) -> lat (48
slices). Trains through the EXISTING --lamb_sup path with --direction
lat_latgt — zero model-code change. 800 pairs (400 blocks x 2 axes),
~90 GB, manifest train/lat_manifest.json.

Provenance checks (--verify, all pass): A window round-trip exact,
clipped fraction 5e-4; B impulse at plane 40 -> slice 5 symmetric
(convention 8i — no 3.5 conflict, PSF replay must stay OFF); C pair
alignment corr(lat_i, latgt_8i) 0.781 vs 0.415 rolled; E regeneration
bit-identical. D (the honest caveat): pseudo-input is DOUBLY degraded
(source already lost peaks to the real acquisition): std 0.099 vs real
0.153, P99 -0.44 vs -0.20 — the known IsoNet-family domain gap; eval
on real val deg prices it.

### Slate 10 proposal (NOT launched)

Base P10 = winner recipe with "--direction lat_latgt --lamb_sup 10
--lamb 0 --num_workers 6" (PSF replay off: 8i vs 8i+3.5 conflict +
supnopsf lesson). ~2.1 min/epoch, 300 epochs, ~11 h.

| run | GPUs | delta | question |
|---|---|---|---|
| lat_r1 | 2,3 | — | pseudo-pair analog of supnopsf_r1 (oracle 6.7): the headline claim-intact number |
| latonly_r1 | 4,5 | `--adv 0` | analog of suponly (7.7): pure pseudo-pair regression, no GAN, no hallucination channel |
| latw30_r1 | 6,7 | `--lamb_sup 30` | weight sensitivity under NOISY pseudo-targets: does harder enforcement help or overfit target noise? |

Readout: val z_res vs 11.14 (must beat it for the approach to matter)
and vs the oracle 6.7/7.7 ceiling — the shortfall from 7.7 prices the
pseudo-pair imperfections (double degradation, interpolated lateral
axis, noisy targets). Expected z_off ~0 (8i convention). Standard
cadence and kill rules.

Generated 2026-12-01: 800 pairs in 403 s (lat 11 GB + latgt 85 GB,
193 GB disk left). Loader pairing check (PairedImageDataset, direction
lat_latgt, shared 128-crop, '11g', mean over 5 slices): x-rot corr
0.776 vs -0.101 rolled, y-rot 0.689 vs 0.041 — PASS both rotations,
shapes (1,128,128,48)/(1,128,128,384). Ready to launch on user go.

### Slate 10 LAUNCHED (2026-12-01 ~17:2x, branch syth_supervised)

All three arms up: 0 errors, 7 processes each, env brcb, lamb_sup 30
override confirmed on latw30_r1. NOTE: 800 subjects -> 400 it/epoch
(2x slate 9), ~4.6 min/epoch at 1.3-1.45 it/s => ~23 h to e300.
e10/30/50 gate armed on GPU 0, standard kill rules (z_res > 15 or
false > 0.05; latonly judged leniently on dimness like suponly).

### Slate 10 gate e10/30/50 (val) — ALL PASS, no kills

| run | e10 | e30 | e50 | e50 psnr | e50 false | e50 z_off |
|---|---|---|---|---|---|---|
| lat_r1 | 14.3 | 12.5 | 13.0 | 22.78 | 0.013 | 0.01 |
| latonly_r1 | 16.6 | 15.9 | 13.9 | 22.67 | 0.013 | -0.01 |
| latw30_r1 | 17.3 | 15.1 | 14.4 | 22.34 | 0.018 | 0.01 |

Notes: (1) z_off ~0 on all arms at every epoch — the Track L plane-8i
alignment holds in training (contrast r1ttur_r3's fitted +3.26 from
the PSF-replay 8i+3.5 convention). (2) lat_r1 crossed below the Wiener
band (14.7-15.8) by e30 — faster than any Track A run — and sits at
12.5-13.0, already within ~1.5 px of the certified Track A best 11.14
at 1/6 of the training. (3) latonly (no GAN) nearly caught up by e50
(13.9): the pseudo-pair signal, not the adversary, is doing the work
so far. (4) latw30 trails slightly with higher false/bright — early
hint that 3x weight on noisy targets costs precision, watch at e100.
e60-100 scorer armed on GPU 1.

### Slate 10 e60-100 (val z_res; e100 psnr/false/z_off in parens)

| run | e60 | e70 | e80 | e90 | e100 |
|---|---|---|---|---|---|
| lat_r1 | 13.1 | 12.8 | 11.9 | 12.2 | 12.0 (23.01 / 0.011 / 0.03) |
| latonly_r1 | 13.2 | 12.5 | 12.8 | 12.5 | 12.1 (22.88 / 0.011 / 0.03) |
| latw30_r1 | 14.4 | 13.8 | 13.6 | 13.2 | 13.5 (22.64 / 0.016 / -0.10) |

Notes: (1) lat_r1 touched 11.9 at e80, 12.0 at e100 — within ~0.9 px
of the Track A best 11.14 at 1/3 of the training; supervised runs made
most gains e100-e200, so beating 11.14 is live. (2) latonly is
statistically tied with lat_r1 (12.1 vs 12.0): the pseudo-pair target
carries the progress, the adversary adds ~nothing so far — mirrors the
oracle slate. (3) latw30 persistently worse (z_res +1.4, bright 0.087
vs 0.074, false 0.016): 3x weight on noisy pseudo-targets is mildly
harmful. (4) z_off ~0 everywhere, plane-8i alignment stable.
e120-200 scorer armed on GPU 0.

### Slate 10 e120-200 (val z_res; e200 psnr/false in parens)

| run | e120 | e140 | e160 | e180 | e200 |
|---|---|---|---|---|---|
| lat_r1 | 12.1 | 12.1 | 12.2 | 12.0 | 11.9 (23.13 / 0.010) |
| latonly_r1 | 12.0 | 12.1 | 12.2 | 12.1 | 11.9 (22.91 / 0.010) |
| latw30_r1 | 13.3 | 13.5 | 13.3 | 13.3 | 13.2 (22.77 / 0.017) |

Notes: (1) flat plateau since ~e80: lat_r1 and latonly both oscillate
11.9-12.2 — the e100-200 gains the supervised slate showed did NOT
materialize for Track L; the pseudo-pair imperfections (double
degradation, interpolated axis, target noise) look like the binding
ceiling, not optimization. (2) lat_r1 e200 11.9 vs Track A best 11.14:
Track L has NOT yet beaten the certified best, sitting ~0.8 px above.
(3) latonly = lat_r1 exactly: adversary worth ~0 under pseudo-pairs.
(4) latw30 stable ~1.3 px worse, bright inflated (0.089 vs 0.075) —
hard enforcement of noisy targets confirmed mildly harmful.
e220-290 scorer armed on GPU 1; verdict at plateau.

### Slate 10 e220-290 (val z_res; best-epoch psnr/false in parens)

| run | e220 | e240 | e260 | e280 | e290 | plateau |
|---|---|---|---|---|---|---|
| lat_r1 | 12.1 | 11.6 | 11.6 | 11.7 | 11.9 | **11.6** (e240: 23.15 / 0.010) |
| latonly_r1 | 11.9 | 12.1 | 12.0 | 12.2 | 12.3 | 11.9 (e220: 22.88 / 0.011) |
| latw30_r1 | 13.2 | 13.4 | 13.4 | 13.5 | 13.3 | 13.2 (e220: 22.75 / 0.017) |

### Slate 10 VERDICT (Track L, lateral pseudo-pairs, claim-intact)

1. Track L best = lat_r1 e240/e260 z_res 11.6 — does NOT beat the
   certified Track A best 11.14 (0.5 px short). The plateau was flat
   from e80 onward; more epochs will not close it. The pseudo-pair
   imperfections (double degradation: pseudo-input std 0.099 vs real
   0.153; one interpolated lateral axis; Noise2Noise target noise) are
   the binding ceiling.
2. What Track L buys anyway: cleanest claim-intact outputs to date —
   psnr 23.15 (vs ~22.5 Track A), false 0.010, z_off ~0 (no 3.5-plane
   depth shift to document for consumers), and 3x faster convergence
   (Wiener band by e30).
3. Adversary worth ~0 under pseudo-pairs: latonly (no GAN) plateaus
   11.9, within noise of lat_r1's 11.6. A claim-intact z_res ~12 is
   achievable with pure regression — no GAN, no hallucination channel.
   Mirrors the oracle finding (adv worth 0.4-0.5 px under truth).
4. latw30 (3x weight) stable ~1.6 px worse with inflated bright
   (0.090 vs 0.075): hard enforcement of noisy pseudo-targets is
   harmful; lamb_sup 10 is on the right side.
5. Milestone status: claim-intact best remains 11.14 (Track A), with
   Track L at 11.6 by an orthogonal mechanism. Oracle 6.7 proves the
   information is in the measurement; the ~4.5 px gap is the price of
   no truth. Untested obvious combination: Track A losses + Track L
   pseudo-pairs in one run (slate 10 ran --lamb 0), and inference-time
   alternatives (measurement-guided flow/diffusion prior on lateral
   slices) that avoid the double-degradation gap entirely.
   [CORRECTED by audit round 5 below: point 5's "proves the
   information is in the measurement" is wrong, and point 1's "more
   epochs will not close it" is contradicted by this slate's own
   trajectory. See the corrections section.]

## Audit round 5 (2026-12-03): three independent audits — metric,
## direction, methodology

Three adversarial audit agents, each briefed with facts but not our
conclusions, each verifying in code / recomputing from the saved
per_block sums. All stored z_res values reproduced exactly before
critique. Scratchpad scripts: reanalysis.py (consolidated, run below),
plus the agents' audit.py/audit2.py, noise.py/paired.py/traj2.py,
coh_analysis.py/transfer_calc.py.

### Corrections to earlier verdicts

C1. Slate 10 VERDICT point 5: "Oracle 6.7 proves the information is
in the measurement" is WRONG and contradicted by our own round-2
erratum (linear data support ends at z_res ~15-17; at the Track A/L
crossings the measured transfer is 1e-4..0.12). Correct reading:
oracle 6.7 prices measurement + in-distribution truth prior through
pixel-aligned regression. Everything below ~15 is prior-driven
placement. Consequence: a truth-free method is NOT guaranteed to reach
6.7; credible range sub-11 (see C4), sub-8 not guaranteed.

C2. Slate 10 VERDICT point 1: "plateau flat from e80; more epochs will
not close it" is contradicted by the table itself: lat_r1 mean(e80-
e220) = 12.04 (std 0.11, n=9) vs mean(e240-290) = 11.68 (n=4) — a
0.36 px late improvement ~3 sigma of epoch noise, still falling when
training ended at e300. Also asymmetric quoting: "11.6" is the plateau
MIN (e240) while Track A's 11.14 is a plateau MEAN; lat_r1 plateau
mean is 11.77.

C3. Sub-0.5-px conclusions at n=1 are noise-level. Measured seed noise
from the only true replicates (r1ttur r1/r2/r3: 11.32/11.64/11.14,
sigma ~0.25, paired same-config diff 0.42 px). evaluate.py stores a
per-eval block-bootstrap spread (~1 px for truth-free runs) never
before quoted in this record. The "adv worth 0.4-0.5 px supervised vs
~0 under pseudo-pairs" CONTRAST is underdetermined (CIs below), and
both supervised arms carry the 8i/8i+3.5 PSF confound — the clean 2x2
cell (supnopsf + --adv 0) was never run.

C4. The absolute plateau number is power-weighting inflated ~20%:
3 dense blocks (v00017/v00007/v00022) carry 42% of mid-band truth
power and are hardest for every method. Per-block view below: median
~9.2-10.0 for truth-free plateau methods; ~21-25% of val blocks are
already under the z_res-8 milestone. Family ordering (truth-free vs
oracle) survives every reweighting; milestone framing is weighting-
dependent.

### Plateau-pooled re-analysis (e220-290 pooled per block, val)

| run | pooled | eq-wt mean | median | p25 | amp@fz=1/16 | boot spread | blocks<8 |
|---|---|---|---|---|---|---|---|
| r1ttur_r3 | 11.16 | 9.78 | 9.16 | 8.44 | 0.55 | 0.97 | 21% |
| lat_r1 | 11.77 | 10.70 | 9.98 | 8.71 | 0.33 | 0.96 | 25% |
| latonly_r1 | 12.10 | 10.76 | 9.80 | 8.65 | 0.42 | 1.48 | 17% |
| latw30_r1 | 13.37 | 12.05 | 11.31 | 10.22 | 0.36 | 1.03 | 0% |
| sup_r1 | 7.30 | 6.76 | 6.08 | 5.39 | 0.70 | 0.65 | 75% |
| suponly_r1 | 7.75 | 7.11 | 6.65 | 5.50 | 0.72 | 0.61 | 71% |
| supnopsf_r1 | 6.69 | 6.36 | 6.02 | 5.20 | 0.71 | 0.47 | 83% |
| cubic | 17.20 | 16.16 | 15.44 | 14.94 | 0.05 | 0.58 | 0% |

amp@fz=1/16 = sqrt(output power / truth power) at the band edge:
z_res is amplitude-blind (invariant to axial linear filters), so this
column is the missing contrast metric — lat_r1 restores only 0.33x
truth amplitude vs oracle 0.71x while tying Track A (0.55x) on z_res.
Report it alongside z_res from now on.

### Paired block-bootstrap contrasts (plateau-pooled, 2000 resamples)

| contrast | diff | 95% CI | status |
|---|---|---|---|
| Track L − Track A | +0.61 | [+0.18, +1.10] | blocks-only; add ~0.35 seed noise → ~1.3σ, probable not established |
| no-adv under pseudo-pairs (latonly−lat) | +0.40 | [−0.35, +1.78] | inconclusive |
| adv under supervision (sup−suponly) | −0.42 | [−0.70, −0.12] | real on blocks, PSF-confounded, n=1 seed |
| PSF-replay removal (supnopsf−sup) | −0.62 | [−1.07, −0.26] | real, cause = 8i/8i+3.5 conflict |
| lamb_sup 30 vs 10 | +1.61 | [+1.25, +1.99] | SURVIVES, ~4x seed noise |
| Track L − oracle | +5.06 | [+3.94, +6.31] | SURVIVES, ~10x all noise |

### Structural findings (direction audit, computed)

S1. Aliasing is a dead end: axial blur FWHM 25-50 px >> 8 px pitch
acts as near-ideal anti-alias filter; first-fold alias/direct ratio
<=0.8-7% in the relevant band, below noise. 8x subsampling costs ~
nothing; the blur is the entire information loss. Strike alias-mining
losses from the idea list.

S2. The 11-12 plateau is NOT a shared wall: Track A and Track L sit on
near-identical coherence curves by OPPOSITE failures (A: energy
without phase, halluc amp 0.53 vs truth-locked 0.155; L: phase-
supervised but amplitude-suppressed 0.33, truth-locked 0.099). Both
run at roughly half the oracle's coherence at EVERY fz including fully
supported low bands (0.79 vs 0.94 at fz=0.0234 where SNR>>1) — a
training-distribution tax, not an unlearnable prior. Closing just the
supported-band tax projects the crossing to z_res ~8-10.

S3. Track L's "interpolated axis = folded cubic ceiling" hypothesis is
REFUTED: deep-band coherence 0.55/0.30 vs cubic 0.19/0.02. The
supervision axis is the genuinely sharp former-lateral axis; the
imperfections act as a uniform coherence tax, matching the input-std
ratio 0.099/0.153 = 0.65 almost exactly.

S4. Phantom isotropy verified in generate.py (isotropic fibre walks,
QR-random blob orientations, |f|^2 fields, isotropic PSF) — the
lateral-statistics assumption is sound for this benchmark; XY planes
are full-resolution truth views up to camera noise. Caveat: 2D
marginals + isotropy do not mathematically identify fine-scale 3D
phase coupling, so the truth-free ceiling sits strictly between ~11.6
and 6.7.

S5. Measurement-guided diffusion/flow at inference BREAKS the claim
(measurement enters the decode path = Track B by definition). Claim-
intact form: prior as pseudo-target factory distilled into the codec =
an upgraded Track L. Any diffusion arm must use posterior-MEAN readout
(z_res rewards the mean; diverse phase draws score worse than they
are).

S6. Never tried, highest-value idea surfaced: ITERATED Track L self-
distillation (the IsoNet lineage iterates; we ran single-shot). Round
2 rebuilds pseudo-pairs from the round-1 model's restored train
volumes: interpolated-axis quality 17.2 -> 11.6, input-std gap
shrinks. Attacks exactly the defects named as binding.

### Methodology hygiene going forward

Quote plateau means +/- stored bootstrap spread (never best-epoch
mins) for claims; use paired per-block CIs for contrasts; val_narrow/
val_wide exist scored-only-for-baselines — use one as a selection-free
check for final claims; any 2-run contrast at <0.5 px needs a
replicate before it enters a verdict. What survives unchanged: oracle
gap 4.4-4.7 +/- ~0.4 (now +5.06 [+3.94,+6.31] paired vs lat_r1),
lamb_sup-30 harm, dataset hygiene (no truth leakage — verified
independently), table arithmetic.

### Pending decisions (proposed, NOT launched)

Slate 11 candidate A (~23 h): lat_r2 (first Track L replicate) +
latself_r1 (self-distillation round 2 from lat_r1 e240 outputs) +
latclean_r1 (artefacts=False noise-free pseudo-targets — decomposes
target noise vs double degradation). Candidate B (~11 h):
supnopsf_noadv (clean 2x2 adversarial cell) + --psf_phase 0 fix.

## Track X: cross-family supervised transfer (synthetic_multi,
## 2026-12-03) — infrastructure BUILT, no slate launched

Protocol (user-specified): train ONE model across morphology families —
supervised loss on paired (deg, truth) from families a/b/c, self-
supervised losses on deg from a/b/c/d — evaluate on d (= parent synthF)
against withheld truth; d's truth never used for training, checkpoint
selection, or tuning. d stands in for real THX10 ("no truth from the
target domain"); d-val lands on the same axis as all campaign numbers.
This also implements the audit-M2 train/val/test firewall.

Datasets (branch synthetic_multi, merged here; REBUILT 2026-12-03 as
pure-variant families after user flagged a/b/c/d as too similar — the
first build kept the parent's 60%-F variant mix everywhere and only
multiplied priors, shifts smaller than the priors' own per-block
lognormal spread): a = cell foam (pure variant C; wall_gain 3.5x
parent, cell_size 0.82x), b = dense fibre mesh (pure B; fibre_density
2.66x, n_fibres 2.69x), c = blob-dominant (pure A + blob_density x4;
blobs 10.5x parent, n_blobs 10.8x). d = parent synthF unchanged —
its dominant F morphology (long smooth wrapped fibres) now appears in
NO training family, so d-eval is a genuine morphology-shift test.
134 train (deg + train/gt targets) + 8 val each, same physics
(sha256-pinned degradation.json), re-verified A-F: physics replay
bit-identical, deterministic, variant purity + signature ratios PASS,
appearance within 10-33% of parent val (D gate <50%), sup-target
alignment corr 0.68-0.70. ~19 GB/family. All knobs in
synthetic_multi/families.json (families now override `variants`).

Training plumbing (minimal-impact, verified against code):
- Data/synthF_mix: symlink view, 402 supervised (a/b/c deg+gt) + 400
  observation-only (d deg + shared constant -1 sentinel.tif as gt).
  Built/checked by synthetic_multi/mixview.py (pairing, sentinel,
  alignment, empty-block margin: emptiest real target max -0.9785 vs
  -0.999 threshold — all PASS).
- models/MScleanQDPSFX.py: 6-line per-sample mask in backward_g — sup
  L1 skips samples whose target max <= -0.999. Only model change.
- val_abc (24 a/b/c val blocks + manifest) scoreable by the EXISTING
  evaluate CLI via --root (cubic on val_abc: z_res 16.6, path
  validated). d-val scoring unchanged. zero edits to synthetic/,
  loader, train.py.
- Checkpoint discovery for the scorer: runs train with --dataset
  synthF_mix; one ln -s from $LOGS/synthF/synthF/MScleanQDPSFX/<run>
  to the synthF_mix location per run.
- Smoke train (mixsmoke, GPUs 2,3, 1 epoch): 401 it/epoch, 1.5 it/s,
  sup=0.0435 live, no NaN; killed + checkpoints removed.

Selection rule (pre-registered): kills/cadence/epoch choice on val_abc
only; d-val scored on cadence but the final number is the plateau mean
over e220-290 — no best-epoch, no d-based tuning.

Reporting rule (pre-registered 2026-12-04): d-val (24 parent blocks =
14 F + 5 A + 3 B + 2 C variants) is reported three ways from the same
eval pass: (1) pooled 24-block z_res — headline, comparable to
11.14/11.6/6.7; (2) F-subset — morphology never paired with truth in
training (the shift result; note the power-dominant blocks v00017/
v00007/v00022 are all F); (3) A/B/C-subset — seen-morphology control
(recipe overlap only: different seeds, no evaluated volume was ever
seen with truth). F-vs-ABC gap distinguishes learned physics from
morphology priors. Slate proposal (arms + the PSF-replay 8i/8i+3.5
question under mixed losses) pending user.

## Track X REVISED to synthetic_abcd (2026-12-04): the synthetic_multi
## family scheme superseded

User judged the family scheme over-convoluted (mixed parent d, subset
reporting). Replaced by synthetic_abcd/ — one morphology per dataset:
A balanced, B dense fibre mesh, C cell foam, D blob-dominant (134 train
pairs + 8 val each; supervised + self-supervised), F long smooth fibres
= the THX10-like look (134 train observations WITHOUT truth via the
sentinel view + 24 val blocks with withheld truth = the evaluation
axis). Protocol unchanged in shape: A-D sup+self, F self only, eval on
F; selection only on val_ABCD (32 blocks); final = F-val plateau mean
e220-290, pre-registered. All built and verified (physics replay
bit-identical, determinism, variant purity, appearance band, alignment
0.66-0.74, hygiene) and synthABCD_mix checked (536 supervised + 134
sentinel; emptiest real target -0.9780 > -0.999). Data/synthF_multi
deleted for disk (regenerable from committed config). NEW AXIS: F-val
is not parent val — 11.14/11.6/6.7 do not carry over; re-anchoring by
scoring references on F-val (they saw F morphology in training =
advantaged). F-axis anchor table (all advantaged refs, trained on F-dominant parent
data; parent-axis number in brackets):
  supnopsf_r1 e260 (oracle)  z_res  6.0 [6.7]  psnr 25.0  false 0.000
  r1ttur_r3 e260  (Track A)  z_res 11.4 [11.14] psnr 21.9  z_off 3.34
                              (the known ~3.5-plane provenance offset)
  lat_r1 e240     (Track L)  z_res 12.2 [11.6]  psnr 21.7  false 0.013
  cubic                      z_res 17.3 [17.2]  psnr 19.6
  cubic on val_ABCD (selection scale): z_res 16.4, psnr 20.9
The axis translates ~1:1; milestone z_res < 8 keeps its meaning. Bug found+fixed en
route: val-gt float16 cast overflowed on one F90012 voxel (counts >
65504 -> inf, poisoning every pooled sum; nan psnr, z_res 1.0). Fix:
clip at float16 max in build.py val-gt write; scanned all 56 val gt
blocks, only F90012 affected, regenerated (deg bit-identical).
Launch recipe: --dataset synthABCD_mix --direction deg_gt --lamb_sup
<w> + one ln -s per run (see synthetic_abcd/README.md).

### Sentinel mask bug found by the pre-launch loader test (2026-12-04)

The loader's rotation augment (albumentations 2.0.8 Rotate, p=1) pads
corners with BORDER_CONSTANT 0.0 in normalized space and linearly
blends the seam — so a padded sentinel crop holds values in (-1, 0],
and the value-based mask (`tgt.amax > -0.999`) misread it as a real
target: F samples whose crop touched pad would have been SUPERVISED
toward sentinel garbage (output pulled to black). The pad is campaign-
wide and geometry-shared between deg and gt (benign for L1/GAN/PSF
terms, baked into every anchor); only the sentinel test broke. No
value rule survives the blending, so the mask is now provenance-based:
generation() records `sup_real` from the batch filenames (an F gt entry
is a symlink to the shared sentinel.tif); backward_g masks on that.
Unit tests (all PASS, GPU): sup_real False/True by provenance; sentinel
batch sup loss == 0 with live graph; real batch sup > 0 with gradient
reaching net_g (34 tensors); simulated blended-seam sentinel still
masked. Loader test on synthABCD_mix (all PASS): 670 pairs, 134/family,
sentinel raw all -1, real-target mask margin, deg/gt 8x z-alignment in
the shared crop 0.60-0.74 vs rolled ~0.

### Slate 11 — Track X on synthetic_abcd (approved 2026-12-04)

Base P = winner recipe + "--dataset synthABCD_mix/ --prj
synthABCD_mix/MScleanQDPSFX/<run> --direction deg_gt --lamb_sup 10
--num_workers 6" (+ --save_d). 670 blocks (~1.7x slate 9) -> ~3.5
min/epoch, 300 epochs ~ 18 h/arm.

| run | GPUs | delta | question |
|---|---|---|---|
| xsup_r1 | 2,3 | `--lamb 0` | headline: does A-D supervision + adversary transfer to never-paired F? clean conventions (no replay), the best oracle setting |
| xpsf_r1 | 4,5 | — (lamb 5) | does PSF replay — the only truth-free physics term reaching the F observations — help F despite the 8i/8i+3.5 clash with supervised targets? z_off will expose the clash |
| xsuponly_r1 | 6,7 | `--adv 0 --lamb 0` | pure cross-morphology regression: adv+replay off => F samples contribute zero gradient = A-D-supervised-only transfer |

Launched 2026-12-04 ~18:2x (commit 2f49d4a), staggered 30 s. Pre-launch
all PASS: loader test (670 pairs, alignment 0.60-0.74), provenance-mask
unit tests, 2-epoch smoke (sup 0.134->0.058; e1 scores val_ABCD 16.4 /
F 17.4 through the unmodified evaluate CLI). 5-min health check: 6 GPUs
63-100%, 0 errors, ~1.3 it/s each (3 DDP pairs sharing I/O), sup logged.

Selection on val_ABCD only; final = F-val plateau mean e220-290,
pre-registered. Readout vs F-axis anchors (oracle 6.0 / Track A 11.4 /
Track L 12.2 / cubic 17.3, all F-advantaged): xsup_r1 near 6-8 =>
supervision teaches transferable physics; near 11+ with strong val_ABCD
=> morphology priors, the gap is the morphology tax; xpsf_r1 > xsup_r1
on F => replay worth the convention clash when the target morphology is
unpaired; xsuponly vs xsup isolates the adversary as the only term
seeing F. Standard e10/30/50 gate on GPU 0 (kill z_res > 15 or false >
0.05 on val_ABCD; xsuponly judged leniently on false). No F scoring
before the e220-290 window — selection and monitoring on val_ABCD only.

### Slate 11 e10 gate (val_ABCD) — ALL PASS, no kills

```
xsup_r1_e010      24.00 0.874 0.800  9.0 0.001 0.935 0.0697 -0.13
xsuponly_r1_e010  24.06 0.876 0.801  9.0 0.001 0.939 0.0712  0.22
xpsf_r1_e010      21.58 0.774 0.649 15.0 0.011 0.949 0.0878  0.62
```

The no-replay arms hit z_res 9.0 at e10 (slate-9 e10s: 11.8-12.6 on
the parent axis) — supervised fit on seen morphologies, NOT F transfer.
xpsf_r1 trails by 6 px with z_off +0.62: the 8i/8i+3.5 replay clash is
visible from the first gate.

### Slate 11 e30 gate (val_ABCD) — ALL PASS

```
xsup_r1_e030      24.61 0.891 0.814  7.8 0.000 0.950 0.0707  0.02
xsuponly_r1_e030  25.06 0.903 0.818  7.4 0.001 0.961 0.0742  0.07
xpsf_r1_e030      23.06 0.843 0.712 11.0 0.003 0.970 0.0863  0.32
```

First non-oracle sub-8 z_res of the campaign (seen-morphology
supervised fit — transfer still unknown until the pre-registered F
window). xpsf_r1 recovering from the replay clash (z_off 0.62->0.32).

### Slate 11 e50 gate (val_ABCD) — ALL PASS, cadence complete

```
xsup_r1_e050      25.30 0.908 0.827  7.0 0.000 0.962 0.0713 -0.01
xsuponly_r1_e050  25.39 0.911 0.822  6.9 0.000 0.966 0.0750  0.08
xpsf_r1_e050      23.95 0.871 0.743  9.5 0.002 0.975 0.0860  0.26
```

Trajectories (z_res e10->e30->e50): xsup 9.0->7.8->7.0, xsuponly
9.0->7.4->6.9, xpsf 15.0->11.0->9.5. The replay term reads as a pure
early-training tax under supervision so far. Next: val_ABCD trajectory
at e100/e150/e200; F only in the pre-registered e220-290 window.

### Slate 11 val_ABCD trajectory past the gates (z_res / psnr)

```
          e100        e150        e200
xsup      6.5 25.81   6.4 25.86   6.4 25.87
xsuponly  6.5 25.75   6.3 25.96   6.3 26.05
xpsf      7.5 25.13   7.2 25.26   7.0 25.46
```
e100: all three sub-8 on the selection set; xpsf 2 px behind at
matched epoch but closing (replay tax amortizing), false 0.000-0.002.
e150: no-replay arms flattening at 6.3-6.4; xpsf converging to ~1 px
behind. e200: selection-set plateau established (6.3/6.4 flat since
e150); final numbers come from the pre-registered F window e220-290
(8 checkpoints per arm), scored in batch after the runs end.

### Slate 11 e220 PEEK on F (user-requested monitoring; NOT the final —
### that remains the pre-registered e220-290 plateau mean)

```
xsup_r1_e220_F      24.70 0.920 0.799  6.3 0.000 0.976 0.0878  0.02
xsuponly_r1_e220_F  24.94 0.923 0.793  6.2 0.000 0.975 0.0870  0.04
xpsf_r1_e220_F      24.12 0.908 0.771  7.2 0.002 0.984 0.1019  0.22
```

MILESTONE z_res < 8 on the never-paired F morphology, all three arms.
Morphology tax ~0: each arm scores on F what it scores on its own
seen-morphology selection set (6.2/6.3/7.2 vs 6.3/6.4/7.0). The
strongest evidence is xsuponly (adv 0, lamb 0): F samples contributed
ZERO gradient — the model never saw F in any form — yet 6.2 vs the
F-supervised oracle's 6.0. A-D supervised regression learned
transferable axial physics, not morphology priors. (Single checkpoint;
arm ordering within ~0.25 px seed noise.)

### E holdout — 2x fibre radius, out-of-primitive (built + scored 2026-12-05)

User challenge: "B and F still look somewhat similar — build an E with
2x radius to create more different morphology and test it." E = variant
F morphology with every fibre radius doubled via morph_mult
(fibre_radius 1.5->3.0 median, fibre_thick_radius 4->8,
fibre_radius_max 8->16), identical physics (same degradation.json,
pinned by hash). Eval-only: 0 train blocks, 24 val blocks with truth,
fresh seeds (3950000+); spec in synthetic_abcd/sets.json. Nothing in
any training family has fibres this thick — a pure out-of-primitive
test of the slate-11 checkpoints (e220, single checkpoint each).

```
tag                  psnr   corr  corr_u z_res false recall bright z_off
xsup_r1_e220_E      18.26  0.924  0.697  12.1  0.000  0.995 0.4160  0.22
xsuponly_r1_e220_E  16.76  0.892  0.673  12.9  0.000  0.993 0.4099 -0.10
xpsf_r1_e220_E      17.57  0.911  0.683  13.9  0.001  0.996 0.4487  0.48
cubic_E             15.70  0.858  0.686  20.3  0.037  0.998 0.5486  0.02
```

Read: transfer is PARTIAL outside the primitive span. The arms still
cut z_res 20.3 -> 12.1-13.9 over cubic on E (~40% reduction), but the
relative gain is clearly below the in-primitive case (F: 17.3 -> 6.2,
~64%). So the F result is not pure generic physics inversion — part of
it rides on the training families containing matching local fibre
primitives (B's radius prior = F's), exactly the worry the user raised.
Caveats: (1) E is harder overall — cubic itself degrades 17.3 -> 20.3
(4x fibre volume at unchanged density: overlap, fill, window
saturation; bright 0.41-0.55 vs 0.09 on F shows the global intensity
shift all methods face); (2) no E-trained oracle exists, so the
attainable floor on E is unknown — the 12.1-13.9 vs 20.3 comparison is
anchored only by cubic. An oracle or an A-D+thick-fibre training mix
would separate "primitive gap" from "E is intrinsically harder"
(training run — needs approval).

### E2 holdout — E without the saturation confound (built + scored 2026-12-07)

E's intensity regime is far outside F's: truth above the window
ceiling (572 counts) on 10.9% of voxels vs F's 1.0%, and the degraded
observation itself saturated at +1 on 9.5% vs 0.2% — measured after a
user challenge; see the slate-11 summary caveat 4. E2 removes that
confound: identical ×2-radius morph_mult plus `fibre_brightness` ×0.5
(probe over 6 seeds picked 0.5 from {0.5, 0.4, 0.3}: it matches F's
saturation stats almost exactly and keeps fibre median brightness at
60 counts, within the A–D training lognormal span (~16th pct), so
bright-OOD is not traded for dim-OOD). Eval-only, 24 val blocks,
seeds 3960000+, same pinned degradation. Verified on all 24 blocks:
truth>ceiling 1.06% (F 1.03%), obs saturated 0.38% (F 0.21%).

```
tag                  psnr   corr  corr_u z_res false recall bright z_off
xsup_r1_e220_E2     24.39  0.940  0.855  12.4  0.000  0.994 0.1924  0.01
xsuponly_r1_e220_E2 24.19  0.937  0.855  12.6  0.000  0.994 0.1929 -0.02
xpsf_r1_e220_E2     23.58  0.932  0.835  13.3  0.001  0.997 0.2225  0.49
cubic_E2            20.23  0.832  0.787  18.5  0.025  0.990 0.2228  0.11
```

Read, vs E and F:
- **Cubic recovers most of its E deficit**: 20.3 → 18.5 (F 17.3). ~60%
  of cubic's extra difficulty on E was the saturation regime; the
  residual ~1.2 px is the thick-fibre morphology itself. Baselines are
  now near-matched — the head-to-head the user asked for.
- **Model z_res barely moves**: 12.1/12.9/13.9 (E) → 12.4/12.6/13.3
  (E2). The models' ~12.5 px plateau on ×2-radius fibres is NOT a
  saturation artifact — it is the primitive gap itself, now measured
  clean. psnr/corr jump hugely (e.g. xsuponly 16.8 → 24.2 psnr),
  confirming saturation was crushing the fidelity metrics, not the
  resolution metric.
- **Head-to-head gap closure**: F (in-primitive) 17.3 → 6.2–6.5 ≈ 64%
  reduction; E2 (out-of-primitive, matched intensity) 18.5 → 12.4–13.3
  ≈ 28–33% reduction. The out-of-primitive penalty is confirmed and,
  if anything, slightly larger than the confounded E numbers implied
  (E's 40% was flattered by cubic's saturation-inflated baseline).
- Arm ordering on E2: xsup 12.4 ≤ xsuponly 12.6 < xpsf 13.3 — the
  F-observation adversarial term may help slightly out-of-primitive
  (as on E), though within ~seed noise; replay stays a tax.

Addendum (2026-12-07): the F-supervised oracle (supnopsf_r1 e260,
6.04 on its own F) scored on E2:

```
tag                  psnr   corr  corr_u z_res false recall bright z_off
supnopsf_e260_E2    24.11  0.935  0.848  12.6  0.000  0.993 0.1911  0.08
```

**The oracle hits the same ~12.5 px wall as the A–D arms** (12.6 vs
12.4/12.6/13.3). So the out-of-primitive plateau is shared by every
model trained inside the thin-fibre primitive span, F-supervised or
not: F truth pairs buy nothing on ×2-radius tubes, and the A–D arms
pay no transfer penalty relative to the oracle even out-of-primitive.
The ~12.5 px is a property of the primitive span itself, not of which
morphology inside it was trained on. Corollary: the morphology-tax ≈ 0
result extends out-of-primitive — but the attainable floor on E2
remains unknown without an E2-trained oracle (would need approval).

### Slate 11 FINAL — pre-registered F window e220-290 (2026-12-05)

All three arms completed 300/300 epochs, clean exits. Official final =
mean z_res over the 8 checkpoints e220,230,...,290 on F val (24
blocks), exactly as pre-registered before any F scoring.

```
arm        z_res mean (min-max)   psnr mean   notes
xsuponly   6.25  (6.2-6.4)        24.95       adv 0, lamb 0: F contributed zero gradient
xsup       6.47  (6.3-6.5)        24.64       adv on F obs, no replay
xpsf       7.20  (7.2-7.2)        24.20       replay lamb 5: flat 1 px tax, z_off +0.22
```

F-axis anchor ladder, final placement:
  oracle supnopsf_r1 (F-supervised)  6.0
  xsuponly_r1 (A-D pairs only)       6.25   <- 0.25 px from oracle
  xsup_r1                            6.47
  xpsf_r1                            7.20
  Track A r1ttur_r3 (adv, F-dom)    11.4
  Track L lat_r1                    12.2
  cubic                             17.3

CAMPAIGN MILESTONE MET (official): z_res < 8 on never-paired F, all
three arms, plateau-stable (spread <= 0.2 px across the window), false
0.000-0.002, z_off <= 0.05 for the no-replay arms. A-D supervised
regression transfers to F at 0.25 px from the F-supervised oracle while
F samples contribute no gradient whatsoever (xsuponly). Within-slate
ordering: replay is a pure tax (xpsf 1 px behind, carried from early
training, never recovered); the F-observation adversarial term in xsup
does not help on F vs xsuponly (6.47 vs 6.25 — if anything a small
cost, within ~2x seed noise). Scope: transfer demonstrated within the
phantom universe (shared physics by design); the E holdout above bounds
out-of-primitive generalization (~40% of cubic gap closed vs ~64%
in-primitive).

### Physics-model caveat VERIFIED: the combined emitter response is signed (2026-12-05)

External critique: the combined truth blur + degradation applied to a
point emitter has negative lobes (clipped later by acquisition), while
a physical fluorescence intensity PSF is nonnegative. Tested and
CONFIRMED: spike -> gaussian(0.75) -> apply_transfer(nominal width)
has a negative lateral ring at r~2 px, min -3.8% of peak in the focal
plane (-1.6% at dz=8), negative mass ~19% of positive. Cause: the
transfer exp(-0.5(fz/(a+b*fr))^p) was fitted to THX10 spectral ratios
only for fr in [0.006, 0.15]; the ring comes from unconstrained
extrapolation at high fr. degradation.json's own cross_check already
flags imperfect physics (measured axial FWHM 49.3 vs predicted 39.6).

Practical nuance, also measured: on a full rendered F block the clip
at build_dataset.py:65 fires on 0 / 7.1M sampled voxels (pre-clip min
+1.4 counts) — the ~20-count background floor keeps the signed lobes
positive, so published data is a purely LINEAR signed filter of the
truth, no clipping nonlinearity. Consequences: all within-universe
comparisons (slate-11 finals, E holdout, oracle anchors) are internally
consistent — every method inverts the same operator vs the same truth;
but the simulator must NOT be described as verified microscope physics,
and real-THX10 transfer (stage 5) carries the model-vs-reality gap.
Possible later fix (build+eval only): refit as the OTF of an explicitly
nonnegative parametric PSF matched to the measured band, rebuild one
holdout, check metric sensitivity.
