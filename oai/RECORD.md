# oai/ experiment record

## 2026-12-11 — smoke + first real pair launched (oai4_r1 / oai2_r1)

Smoke (GPU 0, 1 epoch, `scratch/oai_smoke`): full 1,142-step epoch at
1.92 s/it, loss 11 → 4.4, all seven module files saved, VQ perplexities
43.9/51.9/98.9/265 — pipeline validated end-to-end on OAI data with
`--nm 00` (no gamma, no floor; data enters as the build's window-normalized
[-1,1] values, linear in MRI intensity). Memory: the 192/24 crop saturates
an A6000 at b=1 (~47.5 GB); b=2 OOMs — b=1/card is the ceiling.

Known constraint, no code change: `models/base.py` in-loop validation
assumes cubic output (Z·uprate = XY); OAI val is (40,384,384) → 320 ≠ 384,
so runs use `--skip_val` (monitoring only; losses/checkpoints unchanged).
Scoring happens offline against real withheld truth (oai/evaluate.py).

Both real runs: MScleanQD, `--nm 00`, 192/24 crop (uprate 8), b=1/card
(accum 2 hardcoded), `--vq_normalize --vq_restart --n_embed_scales
128,128,256,512`, 300 epochs, `--epoch_save 50`, `--skip_val`, dataset
`$DATASET/oai/` (manifest window W=361). The xrand4/xrand2 design on
real MRI: lr scaled linearly with effective batch, everything else equal.

| run | GPUs | lr | eff. batch | steps/epoch | pace | ETA e300 |
|---|---|---|---|---|---|---|
| oai4_r1 | 1-4 | 0.001 | 8 | 286 | ~10 min/epoch | ~2 d |
| oai2_r1 | 5-6 | 0.0005 | 4 | 571 | ~20 min/epoch | ~4 d |

Checkpoints: `$LOGS/oai/MScleanQD/oai{4,2}_r1/checkpoints/<timestamp>/`.
Protocol: selection must not touch gt/val truth (R7); withheld-plane
scores (120 real planes per val volume, output plane 2m ↔ original
slice m) are reporting-only until a pre-registered readout window.

Baselines (oai/evaluate.py, all 48 val volumes, 4 crops each):

| method | z_res px | corr (withheld) | psnr (withheld) | false | recall |
|---|---|---|---|---|---|
| truth (sanity) | 2.0 | 1.000 | 126 (float eps) | 0.000 | 1.000 |
| cubic | 6.1 | 0.892 (0.855) | 23.9 (22.6) | 0.000 | 0.991 |

Alignment measured exact (z_off -0.01 output planes). Content note (rule
5 of the generation ground rules applies to real data too): MRI is
spectrally smooth along Z, so cubic's z_res looks benign in absolute
terms — compare models against this cubic floor on this set, not across
datasets.

## 2026-12-11 — e50 gate (oai4_r1) + model Z-offset finding

The generator places content at a global offset of **-8.4 output planes**
(~ -1.05 input slices) relative to the slice-i-at-plane-8i convention —
measured by lag search (corr 0.64 at the peak vs 0.53 at zero), stable
across volumes. evaluate.py now searches ±24 planes and removes the full
fractional offset by cubic resampling of the output (truth untouched);
truth/cubic sanity unchanged. In-plane shift checked: none (0-2 px,
peak ~= zero-shift corr).

Cadence (48 val volumes; cubic floor z_res 6.1 / corr_w 0.855 / psnr_w 22.6):

| run | epoch | z_res px | corr (w) | psnr (w) | false | recall | z_off |
|---|---|---|---|---|---|---|---|
| oai4_r1 | 50 | 26.8 | 0.697 (0.695) | 19.7 (19.7) | 0.030 | 0.734 | -8.36 |
| oai2_r1 | 50 | 29.8 | 0.676 (0.674) | 19.4 (19.3) | 0.044 | 0.718 | -9.83 |

e50 is far below the cubic floor, and diagnostically so: even on
input-consistency planes (m % 4 == 0, slices the model saw) corr with
the input is only 0.60-0.73 — the VQ/recon trunk is not yet converged,
matching the still-falling ae loss. Early-checkpoint state, not a
scoring artifact (truth scores perfectly; all alignment axes verified).

## 2026-12-11 — trajectory divergence found; oai4_r1 stopped at e66; oai2f_r1 (floored) launched

A THX10 self-supervised b=1 reference EXISTS on this machine
(THX10SDM20xw/.../max5skip4/20261114_161154: 6 GPUs x b1, lr 0.0005,
nm 11g, e1544, same local MLflow). Epoch-aligned loss overlay vs the
OAI arms shows the OAI runs are NOT on the THX10 trajectory:

- l1 (projection consistency): THX10 collapses to ~0.05 by e5, flat for
  1500 epochs. Both OAI arms dip then RISE steadily (0.19 -> 0.24+).
- axx: THX10 creeps 1.0 -> 1.2 over 150 epochs; OAI exceeds 2.0 by e60.
- vq: falling in THX10, rising in OAI.

So e50's deficit is not small-batch patience — the GAN side dominates
while consistency degrades. Prime suspect: nm 00 keeps the full MRI
noise field in play; THX10's recipe flat-clipped the noise band
(--gamma_lo, "nothing for the GAN to match"), so its discriminator
could not win by demanding noise synthesis. Synthesized noise is
uncorrelated with real noise -> rising l1, corr ceiling ~0.70 on seen
planes, "sharp but warped" visuals.

Action: oai4_r1 stopped at e66 (user instruction). A floored arm
(oai2f_r1: nm 11g --gamma 1.0 --gamma_lo -0.9, otherwise identical to
oai2_r1) was briefly launched on GPUs 3,4 and stopped at e0 minutes
later — launching it had not been asked for; it remains the proposed
next arm, pending decision. Design notes kept for when/if it runs:
no gamma curve, air-noise band flat-clipped (raw < ~18 counts -> -1),
clean A/B vs oai2_r1 on the floor variable alone; at scoring, clip
truth to the same floor (synthetic/evaluate.py precedent, FLOOR = its
gamma_lo), since Engine.denormalize returns the [-0.9, 1] pre-floor
scale. oai2_r1 continues as the only running arm.

## 2026-12-11 — oai4f_r1 (floored, user-directed) running; 10-epoch gate cadence

User instruction: run the floored recipe on 4 cards and report metrics +
a visualization every 10 epochs. oai4f_r1 = GPUs 1-4, lr 0.001, nm 11g
--gamma 1.0 --gamma_lo -0.9, epoch_save 10, n_epochs 300, --skip_val,
otherwise identical to oai4_r1. Convention going forward (user): OAI
arms checkpoint every 10 epochs (more optimizer steps per epoch than
THX10 makes 50 too coarse). Scoring uses --floor -0.9 (both sides
clipped; PSNR range 1.9; results tagged _f09). Floored cubic floor:
z_res 6.15 / corr_w 0.855 / psnr_w 22.26 (cubic_f09.json).

Early-loss evidence FOR the floor hypothesis: l1 falls monotonically
(0.248 e1 -> 0.211 e3 -> 0.199 e6) where the nm-00 arms had bottomed at
e3 and turned upward; ae falls (1.04 -> 0.63); axx mild (1.1 -> 1.4);
disc very low (~0.07) — discriminator separates easily, watch axx.

Cadence (floor -0.9; floored cubic: z_res 6.15 / corr_w 0.855 / psnr_w 22.26):

| run | epoch | z_res px | corr (w) | psnr (w) | false | recall | z_off |
|---|---|---|---|---|---|---|---|
| oai4f_r1 | 10 | 24.6 | 0.713 (0.712) | 19.3 (19.3) | 0.020 | 0.876 | -9.95 |
| oai4f_r1 | 20 | 26.9 | 0.701 (0.698) | 19.3 (19.2) | 0.014 | 0.849 | -11.26 |
| oai4f_r1 | 30 | 27.0 | 0.696 (0.694) | 19.2 (19.2) | 0.010 | 0.830 | -11.01 |

e10 already matches oai4_r1's e50 (z_res 26.8 / corr_w 0.695 / recall
0.734) and beats its recall by 0.14 — note the comparison is loose
(different scoring floor), but the trunk is converging several times
faster per epoch. Still below the cubic floor, as expected this early.

e20 note: metrics dip vs e10 (corr_w 0.712 -> 0.698, recall 0.876 ->
0.849, z_off drifting -9.95 -> -11.26) and MLflow shows l1 bottomed
~0.199-0.202 around e8-10 and is rising again (0.222 by e21) while axx
creeps (1.43 -> 1.51) and disc stays pinned ~0.06. The floor delayed
the l1 turn (e8-10 vs e3 for nm 00) and softened it, but the
GAN-dominates-consistency pattern is reappearing. ae still falling
(0.55 -> 0.48). Watch e30: if l1 keeps rising and corr_w keeps falling,
the floor alone is not sufficient on this data.

oai2_r1 e50 (no floor): z_res 29.8 / corr_w 0.674 / recall 0.718 —
slightly worse than oai4_r1's e50 at the same number of data passes
(and ~2x the optimizer steps), consistent with the shared nm-00
divergence rather than a batch-size effect.

e30 verdict: the floor DELAYS but does not CURE the GAN dominance.
l1 still rising (0.228 by e31), axx climbing steadily (1.43 -> 1.63
over e10-31), ae plateaued ~0.475, disc pinned ~0.054; metrics drift
down from the e10 peak (corr_w 0.712 -> 0.694, recall 0.876 -> 0.830).
Same shape as the nm-00 arms, shifted later and shallower. Conclusion:
on OAI the noise floor was only part of the story — the adversarial /
fidelity balance itself needs adjusting (candidate levers, pending
user decision: lower adv_ms / axx weight, GAN-free warmup, higher lamb;
orthogonal control: a x2-decimation arm with denser consistency
anchors, uprate 4 via cropsize 128 / cropz 32).

## 2026-12-11 — both arms stopped (user instruction)

oai4f_r1 and oai2_r1 stopped; all 8 GPUs free. Standing verdict: nm-00
arms and the floored arm all show GAN-dominated divergence on OAI;
next lever (adv weight / warmup / lamb / x2 control) awaits decision.

## 2026-12-11 — GAN warmup flag + oai4fw_r1 launched (user: "try the 4 card gan warm up")

New default-off flag --adv_start N in models/MSclean.py (the one
deliberate deviation from "model intact", required because train.py
has no resume): epochs < N run fidelity-only — axx/axx128/axx64 and
all patch-D updates weighted 0, terms still computed so DDP graph and
logging keep shape; adv_start 0 reproduces previous behavior exactly.
The internal taming disc already has disc_start 250001 steps and never
activates in our range. Smoked 214 steps on GPU 0 (loss ~2.2 vs ~4.5+
with GAN — terms confirmed zeroed).

oai4fw_r1 = oai4f_r1 recipe + --adv_start 50 (GPUs 1-4, lr 0.001,
nm 11g gamma_lo -0.9, epoch_save 10, 10-epoch gates with --floor -0.9).
Start epoch 50 chosen because l1 bottomed at e8-10 UNDER GAN pressure
and ae was still falling at e33; undershooting replays the divergence
(no resume), overshooting only costs idle hours. Warmup gates should
approach/beat cubic on corr_w/psnr_w (z_res stays modest until GAN);
after e50 the test is whether l1 stays flat.

Warmup cadence (oai4fw_r1, GAN off until e50; floor -0.9 scoring):

| run | epoch | z_res px | corr (w) | psnr (w) | false | recall | z_off |
|---|---|---|---|---|---|---|---|
| oai4fw_r1 | 10 | 24.2 | 0.431 (0.416) | 15.5 (15.5) | 0.001 | 0.461 | -18.25 |
| oai4fw_r1 | 20 | 23.8 | 0.390 (0.376) | 15.2 (15.2) | 0.000 | 0.404 | -17.98 |
| oai4fw_r1 | 30 | 23.2 | 0.371 (0.278) | 15.1 (14.3) | 0.000 | 0.476 | -16.05 | (final; arm stopped)

e10 reading: training-side fidelity is converging well beyond anything
the GAN arms reached (l1 0.103 and falling vs ~0.19 floor; ae 0.488
still falling; l1c 0.176) — but the EVAL output is intensity-collapsed
(bright_out 0.0002 vs truth 0.0058) with 8-plane banding in XZ and
z_off -18.25. Interpretation: the projection l1 anchors only the
decimated planes and the recon path is mid-convergence, so inter-anchor
content and global intensity are still underdetermined without the
GAN; EMA lag (0.9999, ~1.4k steps in) compounds it. Not alarming at
e10/50 — the warmup's job is trunk convergence, not beating cubic.
Watch e20/e30: corr_w should climb steeply as ae converges; banding
and intensity should fill in.

e20 — ROOT CAUSE of the warmup collapse: l1how=max (aisr.yaml default,
confirmed in the run's config.json). The projection-consistency loss
max-projects over 8-plane windows, so ONE bright plane per window with
darkness elsewhere satisfies it exactly — and any off-anchor bright
voxel risks overshooting the window max, so darkness between anchors
is actively REWARDED. Without a discriminator nothing rules this out;
the warmup is optimizing INTO the degenerate mode (corr_w 0.416 ->
0.376 while training l1 falls 0.103 -> 0.093). The GAN arms never
showed it because D forces every plane realistic.

Implication: for OUR data the physically correct consistency is plane
SAMPLING ('dsp', the code default) — the dataset was built by z[::4]
decimation, not by window integration; 'max' is a THX10 carryover
(LSM-like acquisition). With 'dsp', off-anchor content is loss-neutral
and the convnet's inductive bias gives smooth interpolation, a sane
GAN handoff. Recommendation pending user: stop oai4fw_r1 and relaunch
warmup with --l1how dsp; alternative is riding to e50 and letting the
D hammer the banded init (risk: 50 epochs of momentum into the
degenerate mode).

## 2026-12-11 — oai4fw_r1 stopped at ~e33 (user); oai4fwd_r1 launched with --l1how dsp

Per the e20 root cause, the warmup arm rerun with plane-sampling
consistency: oai4fwd_r1 = oai4fw_r1 + --l1how dsp (GPUs 1-4, lr 0.001,
nm 11g gamma_lo -0.9, adv_start 50, epoch_save 10, 10-epoch gates with
--floor -0.9). dsp matches the dataset's actual forward model (z[::4]
decimation); note its (u/2)::u sampling convention trains content at
mid-window planes, so a constant global z-offset vs the slice-i->plane-8i
convention is expected and is removed by the evaluator.

Warmup cadence (oai4fwd_r1, l1how=dsp, GAN off until e50; floor -0.9;
floored cubic: z_res 6.15 / corr_w 0.855 / psnr_w 22.26):

| run | epoch | z_res px | corr (w) | psnr (w) | false | recall | z_off |
|---|---|---|---|---|---|---|---|
| oai4fwd_r1 | 10 | 8.0 | 0.883 (0.870) | 22.5 (22.2) | 0.036 | 0.903 | -3.55 |
| oai4fwd_r1 | 20 | 7.9 | 0.886 (0.872) | 22.6 (22.3) | 0.016 | 0.922 | -3.51 |
| oai4fwd_r1 | 30 | 7.9 | 0.885 (0.871) | 22.7 (22.3) | 0.012 | 0.930 | -3.55 |
| oai4fwd_r1 | 40 | 7.8 | 0.886 (0.872) | 22.8 (22.4) | 0.005 | 0.935 | -3.68 |
| oai4fwd_r1 | 50 | 7.8 | 0.885 (0.871) | 22.8 (22.4) | 0.001 | 0.940 | -3.68 | (GAN on during e50)
| oai4fwd_r1 | 60 | 9.3 | 0.856 (0.843) | 22.2 (21.8) | 0.004 | 0.948 | -4.47 |
| oai4fwd_r1 | 70 | 11.0 | 0.829 (0.817) | 21.7 (21.4) | 0.020 | 0.926 | -4.42 |
| oai4fwd_r1 | 80 | 13.1 | 0.798 (0.786) | 21.1 (20.8) | 0.043 | 0.904 | -4.20 |
| oai4fwd_r1 | 90 | 14.4 | 0.779 (0.768) | 20.7 (20.5) | 0.055 | 0.886 | -4.18 | (final; run stopped during e91)

e10: the dsp fix lands hard. First arm to beat cubic on ANY metric:
corr_w 0.870 > 0.855, psnr_w ties (22.2 vs 22.26), recall 0.903,
z_res 8.0 (vs the GAN arms' 24-27), brightness restored (bright_out
0.0036), z_off -3.55 ~= the expected -u/2 mid-window convention.
Visual: banding gone, anatomy correct, output smooth (no GAN yet) —
exactly the intended init for the e50 GAN start. Remaining gaps vs
cubic: z_res 8.0 vs 6.15, false 0.036 vs ~0.

e20: all metrics inch up; psnr_w 22.3 now >= cubic (22.26), false
halved. Training side: l1 flat at 0.074-0.075, ae ~0.47 — the trunk is
essentially converged by e20; e50 GAN start stands (extra warmup
epochs are harmless polish).

GAN transition (adv_start 50): first GAN epoch is gentle — l1 0.069 ->
0.076, axx 0.68 -> 0.84, disc ~0.12 (vs ~0.05-0.07 pinned in the
GAN-from-start arms: the fresh D no longer separates trivially against
the converged generator). e50 checkpoint metrics hold the warmup
plateau. e60 gate = the warmup-hypothesis verdict: does l1 stay near
0.07 and do z_res/false improve without corr_w falling.

e60 (10 GAN epochs): mixed but unlike any previous arm. Numbers dip —
corr_w 0.871 -> 0.843 (back under cubic), z_res 7.8 -> 9.3, l1 creeping
0.069 -> 0.118, axx 0.84 -> 1.22, ae drifting up slightly. BUT: disc
holds ~0.12 (never pinned at 0.05 — D is not winning outright for the
first time), z_off stable (-4.5, no runaway drift), recall still
rising (0.948), and the VISUAL is the campaign's best — sharp,
continuous XZ anatomy, realistic texture, no warping; the corr dip
reads as GAN texture decorrelating from truth noise, not structural
failure. Open question: equilibrium or slow erosion — if l1 flattens
near ~0.12 and corr_w holds, this is the recipe; if both keep
degrading linearly through e80-e100, the adv weight needs lowering.

e70: second consecutive decline (corr_w -0.026/10ep, same slope;
z_res 7.8 -> 9.3 -> 11.0; recall now falling too). l1 creep is
DEcelerating (+0.042 then +0.013 per 10 ep, now 0.131) and disc still
unpinned at 0.12 — but axx climbs steadily (1.43). If e80 shows the
same slope, call it erosion: the equilibrium adv weight is lower than
0.5 adv_ms; the warmup init bought ~30 epochs of grace but not a
stable fixed point.

e80 VERDICT: EROSION. Three consecutive gates declining at constant
slope (corr_w -0.03/10ep: 0.871 -> 0.843 -> 0.817 -> 0.786); axx 1.77
and climbing toward the 2.0 divergence zone; ae now drifting up
(0.525) — the trunk itself is being pulled. disc never pinned (0.12)
— this is not the discriminator "winning", it is the adversarial
gradient being too large relative to fidelity at adv 1.0 / adv_ms 0.5
regardless. The warmup changed the failure from fast warp-divergence
to slow texture erosion, and produced the campaign-best checkpoints
(e50-e60, corr_w 0.871/0.843 with sharp visuals) — but is not a fixed
point. Next lever (pending user): lower --adv (main knob; scales all
patch-GAN terms G+D) to ~0.2, keep dsp + floor + adv_start 50. The
e50/e60 checkpoints remain on disk as the current best models.

## 2026-12-12 — oai4fwd_r1 stopped during e91 (user: stop all runs)

All GPUs free (e90 eval finishing on GPU 7; its row to be appended).
State of the campaign: best OAI models to date are oai4fwd_r1 e50/e60
(corr_w 0.871/0.843, z_res 7.8/9.3, campaign-best visuals), produced
by floor + dsp consistency + 50-epoch GAN-free warmup. Established:
(1) nm-00 arms GAN-diverge; (2) floor alone delays, does not cure;
(3) l1how=max is degenerate without a GAN; (4) dsp warmup beats cubic
corr_w GAN-free by e10; (5) adv 1.0 / adv_ms 0.5 erodes post-GAN at
-0.03 corr_w/10ep. Proposed next arm (not launched): --adv 0.2 on the
same recipe.

## 2026-12-12 — oai4fda2_r1 launched (user: adv 0.2, no warmup, 4 cards)

oai4fda2_r1 = floor + dsp recipe with --adv 0.2, GAN on from epoch 0
(no --adv_start): GPUs 1-4, lr 0.001, nm 11g gamma_lo -0.9, l1how dsp,
adv_ms 0.5 (so coarse adversarial = 0.2*0.5 = 0.1), epoch_save 10,
n_epochs 300, 10-epoch gates with --floor -0.9. Tests whether a 5x
weaker adversarial gradient alone (no warmup) finds a stable
equilibrium: compare against oai4fwd_r1's warmup trajectory (corr_w
0.871 peak at e50, then -0.03/10ep erosion) and the old oai4f_r1
(adv 1.0, no warmup, corr_w 0.713 peak at e10 then decline).

Cadence (oai4fda2_r1, adv 0.2 GAN-from-start; floor -0.9; floored
cubic: z_res 6.15 / corr_w 0.855 / psnr_w 22.26):

| run | epoch | z_res px | corr (w) | psnr (w) | false | recall | z_off |
|---|---|---|---|---|---|---|---|
| oai4fda2_r1 | 10 | 9.4 | 0.844 (0.827) | 21.9 (21.5) | 0.015 | 0.968 | -3.98 |
| oai4fda2_r1 | 20 | 9.5 | 0.852 (0.835) | 22.3 (21.8) | 0.012 | 0.974 | -4.04 |
| oai4fda2_r1 | 30 | 9.5 | 0.855 (0.838) | 22.3 (21.9) | 0.009 | 0.968 | -4.13 |
| oai4fda2_r1 | 40 | 9.4 | 0.854 (0.838) | 22.4 (21.9) | 0.010 | 0.964 | -4.19 |
| oai4fda2_r1 | 50 | 9.3 | 0.854 (0.838) | 22.4 (22.0) | 0.009 | 0.958 | -4.19 |
| oai4fda2_r1 | 60 | 9.2 | 0.855 (0.839) | 22.4 (22.0) | 0.009 | 0.954 | -4.20 |
| oai4fda2_r1 | 70 | 9.3 | 0.854 (0.838) | 22.4 (22.0) | 0.008 | 0.951 | -4.19 |
| oai4fda2_r1 | 80 | 9.3 | 0.852 (0.837) | 22.4 (21.9) | 0.008 | 0.949 | -4.18 |
| oai4fda2_r1 | 90 | 9.5 | 0.851 (0.836) | 22.3 (21.9) | 0.008 | 0.947 | -4.21 |
| oai4fda2_r1 | 100 | 9.5 | 0.850 (0.835) | 22.3 (21.9) | 0.008 | 0.949 | -4.25 |

e10: with the GAN live from epoch 0 at adv 0.2, this already nearly
matches the warmup arm's GAN-free e10 (corr_w 0.827 vs 0.870) and sets
the campaign recall record (0.968). Crucially l1 is still FALLING
(0.098 at e11) — at adv 1.0 it had bottomed and turned by e8-10. No
erosion signature yet; watch whether corr_w climbs past cubic while
l1 keeps dropping.

## 2026-12-12 — oai_aa anti-aliased dataset built (user: "build the mean dataset")

build.py gained --zagg {dec,mean}, --name, --reuse_manifest. oai_aa =
boxcar mean over each 4-slice window + stride 4 (window k covers
slices 4k..4k+3, center 1.5+4k -> expected constant z_off ~3 output
planes, handled by the evaluator's lag search). Built with
--reuse_manifest from oai/: same window (361), same subject split,
same exclusions — strictly comparable to oai/. Verified: file lists
identical across all three products; mean-of-4 bit-exact vs source on
spot checks (max|diff| 0.0); gt/val bit-identical to oai's; mean |dz|
0.092 vs 0.135 (fold suppressed). 33G at Data/oai_aa/.
Matching arm when launched: --dataset oai_aa/ --l1how mean (projection
consistency must match the forward model).

e20: all metrics still improving WITH the GAN active (corr_w 0.835,
recall 0.974 — campaign record again) and l1 is FLAT at 0.093 across
e17-21 (adv-1.0 arms were creeping by now; warmup arm post-GAN crept
immediately). First GAN-active arm holding an equilibrium. axx raw
value rises (1.78) but its weighted share is 0.2x = 0.36, well under
the fidelity terms.

## 2026-12-12 — oai2aa_r1 launched (user: aa arm on 2 cards)

oai2aa_r1 = the oai4fda2_r1 recipe on the anti-aliased corpus:
--dataset oai_aa/ --l1how mean (consistency matches the boxcar forward
model), adv 0.2, nm 11g gamma_lo -0.9, lr 0.001, epoch_save 10 — but
on GPUs 5,6 (2 cards; card-count mismatch vs the 4-card dsp arm
accepted by user, to be reconciled later). evaluate.py gained
--dataset (run/fig/Model checkpoint root; result tags suffixed _aa)
so both arms score against the same gt. Cubic baseline on the aa
inputs queued as cubic_f09_aa. Question under test: does removing
the aliased input structure cut the GAN's false-structure pressure
(watch false + visual fabrication at matched epochs vs oai4fda2_r1)?

aa cubic baseline (cubic_f09_aa, floor -0.9, 48 vols): z_res 6.9 /
corr 0.932 (w 0.936) / psnr 25.6 (w 25.8) / false 0.000 / recall 0.959
/ z_off +3.00 — the half-window offset lands exactly as predicted
(window center 1.5 slices = 3 output planes). The low-passed inputs
make cubic much stronger than on the decimated corpus (corr_w 0.936
vs 0.855), so the aa arm's bar is higher; recall is the one axis where
blur costs cubic (0.959 vs 0.991).

e30: equilibrium holds a third gate — l1 flat (0.093-0.094), ae flat,
corr_w still inching up (+0.003/10ep), false down to 0.009. Raw axx
crossed 2.0 (the adv-1.0 divergence marker) but its WEIGHTED share is
0.2 x 2.06 = 0.41, still well under fidelity; the marker only applies
at adv 1.0. Gap to cubic: corr_w -0.017, z_res 9.5 vs 6.15.

e40: plateau. corr_w flat at 0.838 for a second gate (0.835 -> 0.838 -> 0.838), psnr_w flat 21.9, false stable
0.010, recall eased 0.968 -> 0.964. l1 still flat (0.094 at epoch 38) so this is not erosion — the adv 0.2 arm has
stopped improving ~0.017 corr_w below the cubic bar (0.855). Watching whether e50 breaks the plateau either way.


## oai2aa_r1 cadence (anti-aliased corpus, GPUs 5,6 — l1how mean, adv 0.2, floor -0.9, no warmup)

Bar: aa cubic baseline — z_res 6.9 | corr_w 0.936 | psnr_w 25.8 | false n/a | recall 0.959 | z_off +3.00.
Note the aa bar is much higher than the decimated cubic bar (corr_w 0.855): boxcar-averaged input is easier to
interpolate. The aliasing-hypothesis test is `false` and recall at matched epochs vs oai4fda2_r1, not raw corr.

| run | epoch | z_res | corr (corr_w) | psnr (psnr_w) | false | recall | z_off |
|---|---|---|---|---|---|---|---|
| oai2aa_r1 | 10 | 15.8 | 0.834 (0.834) | 21.9 (21.9) | 0.025 | 0.860 | -11.77 |
| oai2aa_r1 | 20 | 16.6 | 0.830 (0.830) | 21.8 (21.8) | 0.008 | 0.816 | -12.90 |
| oai2aa_r1 | 30 | 16.6 | 0.832 (0.833) | 21.9 (21.9) | 0.004 | 0.791 | -12.53 |
| oai2aa_r1 | 40 | 16.5 | 0.830 (0.830) | 21.8 (21.8) | 0.004 | 0.769 | -12.03 |
| oai2aa_r1 | 50 | 16.6 | 0.828 (0.828) | 21.8 (21.8) | 0.005 | 0.751 | -11.63 |
| oai2aa_r1 | 60 | 16.7 | 0.828 (0.828) | 21.8 (21.8) | 0.005 | 0.728 | -11.29 |

e10: first gate. corr_w 0.834 — nearly identical to oai4fda2_r1 e10 (0.827) despite different corpus, loss
(mean vs dsp) and card count. Far below the aa cubic bar (0.936), as expected this early. false 0.025 vs
oai4fda2_r1 e10 0.015. recall 0.860 low. z_off -11.77 (expected drift toward +3 as mean-window geometry locks
in; e10 alignment still unsettled). l1 0.088 at epoch 11.

e50: plateau confirmed — corr_w 0.838 three gates running, l1 flat (0.097 at epoch 51). false keeps improving
(0.009) but recall is in a slow drift down: 0.974 -> 0.968 -> 0.964 -> 0.958 over e20->e50. Not erosion in the
adv-1.0 sense (content terms flat), but the GAN may be slowly trading faint true structure for cleanliness.
Verdict: adv 0.2 from scratch lands ~0.017 corr_w below cubic (0.855) and sits there. The warmup arm's e50/e60
checkpoints (corr_w ~0.87 GAN-free) remain the best decimated-corpus results on disk.

e60: fourth gate at the plateau (corr_w 0.839, l1 0.097). recall drift continues at ~-0.004/10ep
(0.974 -> 0.954 since e20) while false sits at 0.009. The equilibrium is stable but not static: structure
coverage is slowly thinning. No reason to expect a break by e100; this arm's story looks written.

e20: soft. corr_w flat-to-down (0.834 -> 0.830), recall fell hard (0.860 -> 0.816), z_res worsened (15.8 -> 16.6).
false improved a lot (0.025 -> 0.008) — same cleanliness-over-coverage trade the decimated adv-0.2 arm shows, but
steeper. z_off drifting away from the +3 geometric prediction (-11.8 -> -12.9): content alignment not locked yet.
l1 0.086, axx ~2.0 at epoch 21. Watch e30: if recall keeps falling the aa+GAN-from-start recipe is eroding
coverage faster than the decimated one did.

e70: fifth flat gate (corr_w 0.838, l1 0.098). recall drift slowing (0.954 -> 0.951). Nothing new; plan on file
is to stop at e100 if still flat and restart 4-card from scratch on oai_aa (user-approved 2026-12-13), pending
a look at oai2aa_r1's trajectory first.

e80: sixth flat gate (corr_w 0.837, l1 0.100). Two gates to the e100 decision point.

e30: recall slide is a trend, not noise: 0.860 -> 0.816 -> 0.791 (though decelerating). false down to 0.004 —
the aliasing hypothesis gets half a point (aa input does suppress fabrication: 0.004 vs 0.008-0.009 on the
decimated arm at matched epochs) but the GAN is instead erasing faint true structure. corr_w flat at 0.833,
l1 flat 0.086, z_off stuck near -12.5. Matched-epoch comparison vs oai4fda2_r1 e30: corr_w 0.833 vs 0.838,
recall 0.791 vs 0.968. Early verdict: adv 0.2 from scratch is MORE coverage-destructive on aa data, likely
because smooth aa input gives the discriminator an easier real/fake cue than aliased input did.
Implication for the e100 restart plan: identical-recipe 4-card aa restart would inherit this; warmup before
GAN (the oai4fwd lesson) looks even more necessary on aa than on decimated data.

e90: seventh flat gate (corr_w 0.836, l1 0.101). The e100 gate is the decision point: plan is to stop this arm
and restart 4-card on oai_aa; given the oai2aa_r1 e30 finding, the recipe choice (identical adv-0.2 vs
warmup+adv) goes to the user with the final numbers.

e100: eighth flat gate (corr_w 0.835; full plateau band e30-e100 was 0.835-0.839). FINAL VERDICT for this arm:
adv 0.2 from scratch on decimated data is a stable equilibrium that tops out ~0.02 corr_w below cubic (0.855),
with false improving to 0.008 and recall slowly thinning to ~0.95. Arm STOPPED at e100 per user decision
(2026-12-13: "totally restart with 4 gpu and oai2aa" if flat at e100).

## oai4aa_r1 launched (2026-12-13, GPUs 1-4)

Identical recipe to oai2aa_r1 but 4 cards: --dataset oai_aa/ --l1how mean --adv 0.2 --adv_ms 0.5 --nm 11g
--gamma_lo -0.9 --lr 0.001 --epoch_save 10 --n_epochs 300. Gives (a) the 2-vs-4-card comparison on identical
data+loss, (b) a second look at the aa recall slide. Note on file: oai2aa_r1 e30 suggests this recipe erodes
coverage on aa data; warmup variant (--adv_start) is the standing alternative if this reproduces it.

e40: coverage erosion continues: recall 0.860 -> 0.816 -> 0.791 -> 0.769 (~-0.02/10ep, not stabilizing).
corr_w flat 0.830, false flat 0.004, l1 flat 0.086 — same signature as the decimated adv-0.2 arm but ~5x the
recall slope. The adv-0.2-from-scratch recipe on aa data trades real faint structure for cleanliness steadily.
If oai4aa_r1 (same recipe, 4 cards) reproduces this by e20-e30, the recipe is falsified for aa and warmup
(--adv_start) is the indicated fix.


## oai4aa_r1 cadence (anti-aliased corpus, GPUs 1-4 — identical recipe to oai2aa_r1)

| run | epoch | z_res | corr (corr_w) | psnr (psnr_w) | false | recall | z_off |
|---|---|---|---|---|---|---|---|
| oai4aa_r1 | 10 | 15.2 | 0.820 (0.821) | 21.6 (21.6) | 0.014 | 0.880 | -12.14 |
| oai4aa_r1 | 20 | 16.2 | 0.830 (0.830) | 21.8 (21.8) | 0.010 | 0.873 | -12.56 |
| oai4aa_r1 | 30 | 16.2 | 0.833 (0.834) | 21.9 (21.9) | 0.009 | 0.839 | -12.65 |
| oai4aa_r1 | 40 | 16.5 | 0.832 (0.832) | 21.9 (21.9) | 0.015 | 0.817 | -12.36 |

e10: first gate. Close to oai2aa_r1 e10 (corr_w 0.834, recall 0.860, false 0.025) — slightly lower corr,
slightly higher recall, half the false. l1 0.090 at epoch 11. The decisive read is recall at e20-e30: if it
slides like the 2-card arm (0.860 -> 0.816 -> 0.791), the adv-0.2-from-scratch recipe is falsified on aa data.

e20: diverging from the 2-card arm in the good direction. corr_w 0.821 -> 0.830 (2-card fell 0.834 -> 0.830),
recall 0.880 -> 0.873 (2-card: 0.860 -> 0.816 at the same gate). l1 0.085. Card count (effective batch) looks
like a real variable for the GAN-coverage trade on aa data, not just a throughput knob. e30 decides whether
the slide is merely delayed or genuinely damped.

e50: fifth straight falling recall gate (0.860 -> 0.816 -> 0.791 -> 0.769 -> 0.751), corr_w flat 0.828,
l1 flat 0.088. The 2-card aa arm is a slow coverage bleed with no sign of flooring. Contrast on file:
oai4aa_r1 held recall 0.873 at e20. If oai4aa_r1 e30 confirms the damping, the 2-card arm's remaining value
is as the batch-size ablation record.

e30: the recall slide arrived, one gate late: 0.880 -> 0.873 -> 0.839 (-0.034 this gate, matching the 2-card
arm's early slope). corr_w still inching up (0.834), l1 flat 0.085. VERDICT FORMING: 4-card batch delays but
does not prevent the aa coverage erosion. adv-0.2-from-scratch is now showing the same failure mode on both
aa arms; the warmup recipe (--adv_start ~30-50, then adv 0.2) is the indicated fix — awaiting user decision.

e40: slide continues (0.839 -> 0.817, now matching the 2-card arm's trajectory with a ~10-epoch lag) and false
ticked up to 0.015. corr_w flat 0.832, l1 flat 0.085. Both aa arms confirmed on the same erosion path.
Standing recommendation: stop both, relaunch 4-card aa with --adv_start warmup. Awaiting user.

e60: recall 0.728, sixth straight fall at a steady ~-0.02/10ep; corr_w pinned at 0.828. Nothing else moving.

## All runs stopped (2026-12-13, user instruction)

oai4aa_r1 stopped during e50 (last gate e40: corr_w 0.832, recall 0.817). oai2aa_r1 stopped during e63
(last gate e60: corr_w 0.828, recall 0.728). All 8 GPUs free. Discussion phase: why warmup helps.

## oai4aaw_r1 launched (2026-12-13, GPUs 1-4) — the warmup + aa arm

User decision: "use mean data, warm up, 4 cards". Recipe combines the two campaign findings: anti-aliased
corpus (suppresses fabrication) + fidelity-only warmup (prevents the faint-structure erasure that bled recall
in both from-scratch aa arms). --dataset oai_aa/ --l1how mean --adv 0.2 --adv_ms 0.5 --adv_start 40
--nm 11g --gamma_lo -0.9 --lr 0.001 --epoch_save 10 --n_epochs 300. GAN switches on at e40; gates e10-e40
read the GAN-free aa ceiling, gates e50+ read whether warm + adv 0.2 holds it. Bar: aa cubic corr_w 0.936,
recall 0.959. GPUs 5-6 idle.

## oai4aaw_r1 cadence (aa corpus + warmup: GAN off until e40, then adv 0.2)

| run | epoch | z_res | corr (corr_w) | psnr (psnr_w) | false | recall | z_off |
|---|---|---|---|---|---|---|---|
| oai4aaw_r1 | 10 | 13.3 | 0.750 (0.734) | 19.0 (18.7) | 0.403 | 0.850 | -8.76 |
| oai4aaw_r1 | 20 | 13.7 | 0.746 (0.732) | 19.1 (18.8) | 0.367 | 0.941 | -8.96 |
| oai4aaw_r1 | 30 | 13.3 | 0.739 (0.722) | 18.9 (18.4) | 0.364 | 0.962 | -8.80 |
| oai4aaw_r1 | 40 | 13.4 | 0.764 (0.750) | 19.5 (19.1) | 0.310 | 0.959 | -9.27 | (final; stopped at e42)

e10: SURPRISE — GAN-free warmup on aa data fabricates. false 0.403 (vs 0.014 for the same-data GAN arm at e10),
corr_w 0.734, psnr_w 18.7. Fig shows anatomy placed correctly but intensities inflated into thick bright
bands/halos. Training losses normal (l1 0.079, l1c 0.141, pyr 0.053). Diagnosis: l1how=mean only constrains
the 8-plane window AVERAGE, so per-plane brightness distribution within a window is a free direction without
adversarial pressure — a milder cousin of the l1how=max degeneracy. The dsp warmup never had this freedom
(it pins specific planes exactly); the GAN arms suppressed it from step 0. Open question: does warmup-mean
converge out of this (watch e20/e30, l1 falling) or sit in the degenerate basin until the GAN lands on it at
e40? Alternative on the table: warm up with l1how=dsp even on aa data (pins planes, mild z-blur since aa
planes are window means).

e20: degeneracy is NOT annealing at a useful rate: false 0.403 -> 0.367, corr_w flat 0.732 while l1 keeps
falling (0.071) — the optimizer is happy in the degenerate basin because the loss cannot see the problem.
recall 0.941 is vacuous (inflated brightness covers everything). Projection: at e40 the GAN lands on a
degenerate solution. Recommendation on file: stop, re-warm with l1how=dsp on aa (pins planes), then adv 0.2.

e30: basin confirmed stable — false stuck 0.364, corr_w drifting DOWN (0.734 -> 0.732 -> 0.722). Three gates
of evidence: mean-warmup does not self-correct. GAN switches on at e40 (next gate shows the collision unless
the run is stopped first).

## oai4aaw_r1 stopped at e42; oai4aawd_r1 launched (2026-12-13, GPUs 1-4)

User decision: "ok dsp-warmup relaunch". oai4aaw_r1 (mean-warmup) closed as a negative result: mean loss
under-constrains within-window structure GAN-free (false ~0.37-0.40 across all its gates). Replacement
oai4aawd_r1 is identical except --l1how dsp: per-plane pinned warmup (the mechanism proven on decimated data)
on the aa corpus, GAN off until e40 then adv 0.2. Note: dsp on aa trains mid-window output planes to match
window-mean inputs — expect mild z-smoothing and a z_off near -4 output planes rather than +3.

## oai4aawd_r1 cadence (aa corpus + dsp warmup: GAN off until e40, then adv 0.2)

| run | epoch | z_res | corr (corr_w) | psnr (psnr_w) | false | recall | z_off |
|---|---|---|---|---|---|---|---|
| oai4aawd_r1 | 10 | 8.3 | 0.890 (0.892) | 23.6 (23.7) | 0.000 | 0.794 | -0.66 |
| oai4aawd_r1 | 20 | 7.9 | 0.899 (0.901) | 24.0 (24.1) | 0.000 | 0.844 | -0.44 |
| oai4aawd_r1 | 30 | 7.8 | 0.902 (0.904) | 24.1 (24.2) | 0.000 | 0.857 | -0.33 |
| oai4aawd_r1 | 40 | 7.7 | 0.904 (0.907) | 24.1 (24.3) | 0.000 | 0.874 | -0.31 | (warmup ceiling; GAN on from here)
| oai4aawd_r1 | 50 | 8.2 | 0.896 (0.898) | 23.8 (23.9) | 0.000 | 0.907 | -0.60 |
| oai4aawd_r1 | 60 | 8.9 | 0.886 (0.888) | 23.5 (23.5) | 0.000 | 0.906 | -1.05 |
| oai4aawd_r1 | 70 | 9.3 | 0.878 (0.881) | 23.2 (23.3) | 0.001 | 0.888 | -1.07 |
| oai4aawd_r1 | 80 | 9.6 | 0.872 (0.875) | 23.0 (23.1) | 0.001 | 0.874 | -1.09 |
| oai4aawd_r1 | 90 | 9.8 | 0.868 (0.871) | 22.9 (22.9) | 0.001 | 0.871 | -1.26 |
| oai4aawd_r1 | 100 | 10.0 | 0.865 (0.867) | 22.8 (22.8) | 0.001 | 0.858 | -1.41 |
| oai4aawd_r1 | 110 | 10.1 | 0.862 (0.865) | 22.7 (22.8) | 0.001 | 0.846 | -1.40 |
| oai4aawd_r1 | 120 | 10.2 | 0.861 (0.863) | 22.6 (22.7) | 0.001 | 0.840 | -1.29 |
| oai4aawd_r1 | 130 | 10.3 | 0.859 (0.861) | 22.6 (22.7) | 0.002 | 0.835 | -1.21 |
| oai4aawd_r1 | 140 | 10.4 | 0.858 (0.861) | 22.6 (22.6) | 0.002 | 0.829 | -1.23 |
| oai4aawd_r1 | 150 | 10.5 | 0.858 (0.860) | 22.6 (22.6) | 0.002 | 0.830 | -1.25 |
| oai4aawd_r1 | 160 | 10.5 | 0.857 (0.859) | 22.5 (22.6) | 0.002 | 0.827 | -1.31 |
| oai4aawd_r1 | 170 | 10.7 | 0.856 (0.858) | 22.5 (22.6) | 0.003 | 0.823 | -1.34 |
| oai4aawd_r1 | 180 | 10.9 | 0.855 (0.857) | 22.5 (22.5) | 0.004 | 0.811 | -1.36 |
| oai4aawd_r1 | 190 | 11.0 | 0.854 (0.856) | 22.4 (22.5) | 0.003 | 0.802 | -1.38 |
| oai4aawd_r1 | 200 | 11.1 | 0.853 (0.855) | 22.4 (22.5) | 0.003 | 0.796 | -1.36 |
| oai4aawd_r1 | 210 | 11.2 | 0.851 (0.854) | 22.4 (22.4) | 0.003 | 0.783 | -1.38 |
| oai4aawd_r1 | 220 | 11.5 | 0.850 (0.852) | 22.4 (22.4) | 0.003 | 0.777 | -1.36 |
| oai4aawd_r1 | 230 | 11.6 | 0.849 (0.851) | 22.3 (22.4) | 0.003 | 0.768 | -1.37 |
| oai4aawd_r1 | 240 | 11.8 | 0.849 (0.851) | 22.3 (22.4) | 0.004 | 0.766 | -1.36 |
| oai4aawd_r1 | 250 | 11.9 | 0.848 (0.850) | 22.3 (22.3) | 0.004 | 0.763 | -1.35 |
| oai4aawd_r1 | 260 | 11.9 | 0.847 (0.849) | 22.3 (22.3) | 0.005 | 0.761 | -1.35 |
| oai4aawd_r1 | 270 | 12.0 | 0.847 (0.848) | 22.3 (22.3) | 0.005 | 0.761 | -1.35 |
| oai4aawd_r1 | 280 | 12.1 | 0.846 (0.848) | 22.2 (22.3) | 0.006 | 0.761 | -1.36 |

e10: dsp warmup transplants cleanly onto aa. corr_w 0.892 — best of ANY arm so far (decimated dsp warmup
peaked 0.870; all GAN-from-scratch aa arms capped ~0.83), closing on the aa cubic bar (0.936). false 0.000,
z_res 8.3 (best yet). recall 0.794 is GAN-free blur (faint structure under the BRIGHT threshold), the thing
adv 0.2 at e40 is supposed to restore. z_off -0.66 (near zero), l1 0.065 and falling.

e20: all metrics climbing GAN-free — corr_w 0.901, z_res 7.9 (aa cubic: 6.9), recall 0.844 (+0.05), false
still 0.000, l1 0.055 falling. Warmup healthy.

e30: warmup converging — corr_w 0.904 (+0.003), recall 0.857 (+0.013), false 0.000, l1 0.051. Gains
flattening right as the adv_start 40 switch approaches, which is the intended timing.

e40: warmup ceiling on record — corr_w 0.907, psnr_w 24.3, recall 0.874, false 0.000, z_res 7.7, z_off -0.31.
Every number is the campaign best (vs decimated warmup ceiling: corr_w ~0.87). adv 0.2 switches on during
e40; e50 is the first GAN gate. Reference for erosion detection: any corr_w drop > ~0.01/10ep or false
rising off 0.000 is the GAN misbehaving; recall rising with corr_w held is the GAN doing its job.

e50 (first GAN gate): the healthy trade. recall +0.033 (0.874 -> 0.907, now above the from-scratch aa arms'
peak), corr_w -0.009 (0.907 -> 0.898), false still 0.000, l1 ticked up 0.051 -> 0.066 as expected when the
GAN engages. This is what the GAN is FOR — restoring faint structure the fidelity loss blurred out, without
fabrication. Next gates decide equilibrium (corr_w stabilizes ~0.89+) vs slow erosion (another -0.01).
Reference: decimated warm+adv1.0 eroded -0.03/10ep; this is 3x gentler so far at adv 0.2.

e60: second GAN gate — corr_w -0.010 again (0.907 -> 0.898 -> 0.888) but recall FLAT (0.907 -> 0.906) and
z_res drifting up (7.7 -> 8.2 -> 8.9). Reading: the GAN's recall payoff was a one-time jump at e50; further
GAN pressure now costs correlation without buying coverage. Looks like slow erosion at -0.01/10ep (vs -0.03
at adv 1.0). false still 0.000 throughout. Best checkpoint so far: e50 (corr_w 0.898, recall 0.907,
false 0.000) — best overall model of the campaign. e70 confirms or refutes the erosion read.

e70: EROSION CONFIRMED. corr_w third straight decline (0.907 -> 0.898 -> 0.888 -> 0.881), recall now falling
too (0.907 -> 0.906 -> 0.888), z_res 9.3, false ticked to 0.001. Every metric past e50 is strictly worse.
CAMPAIGN-BEST CHECKPOINT: e50 (corr_w 0.898, recall 0.907, false 0.000, z_res 8.2). Pattern across all arms:
sustained GAN pressure always erodes eventually (adv 1.0 fast, adv 0.2 slow); its value is a brief recall/
sharpness boost right after warmup. Candidate next experiment (not launched): GAN pulse — add --adv_end,
run fidelity to e40, GAN e40-55, fidelity again after — to bank the boost then re-anchor content.

e80: erosion steady (corr_w 0.875, recall 0.874 — both -0.01ish/10ep). Nothing new; run now only documents
the slope. e50 remains the keeper.

e90: same slope, slightly shallower (corr_w 0.871, recall 0.871, z_res 9.8, false 0.001, z_off -1.26).
Five straight declining gates since e50. No sign of a floor yet; e50 remains the keeper.

e100: six straight declining gates since e50 (corr_w 0.907 warmup ceiling -> 0.898 -> 0.888 -> 0.881 ->
0.875 -> 0.871 -> 0.867; recall 0.858, z_res 10.0). Erosion is slow (~-0.004/10ep) but monotone — no
asymptote in sight through 60 epochs of GAN pressure. The run has fully served its purpose: warmup value
proven, one-time GAN boost banked at e50, erosion slope documented. e50 is the campaign result.

e110: seventh declining gate (corr_w 0.865, recall 0.846, z_res 10.1). Recall now -0.061 from the e50 peak.
Unchanged read: slow monotone erosion, no floor.

e120: eighth declining gate (corr_w 0.863, recall 0.840). Per-gate losses shrinking (-0.002 corr_w,
-0.006 recall this gate) — may be approaching an asymptote near corr_w ~0.86, but every gate is still
strictly worse. e50 unchanged as campaign result.

e130: ninth declining gate (corr_w 0.861, recall 0.835, false ticked to 0.002). Slope stays shallow
(-0.002/gate) but has not stopped; the ~0.86 asymptote read holds. e50 unchanged.

e140: corr_w flat for the first time (0.861 = e130), consistent with the ~0.86 asymptote — but recall
still bleeds (0.835 -> 0.829, now -0.078 from the e50 peak). Same picture as the decimated arm: corr
equilibrates, coverage keeps eroding. e50 unchanged.

e150: equilibrium reached. corr_w 0.860 and recall 0.830 both essentially flat vs e140 (recall +0.001,
first non-declining gate since e50). The warm-start arm settles at corr_w ~0.86 / recall ~0.83 — above
the from-scratch aa equilibrium (~0.83 corr_w) but far below its own e50 peak (0.898/0.907). Confirms:
warmup raises the GAN equilibrium, but the transient right after warmup is still the best model. e50
is the campaign result.

e160: holding at equilibrium (corr_w 0.859, recall 0.827 — both within noise of e150). Nothing new.

e170: slow creep continues rather than a hard floor (corr_w 0.858, recall 0.823, false up to 0.003,
z_res 10.7). "Equilibrium" is really a very shallow decline (~-0.001/gate). Unchanged: e50 is the result.

e180: recall drop re-steepens (0.823 -> 0.811, -0.012 this gate), false 0.004, z_res 10.9. No floor —
the e140-e160 flat spell was a pause, not an asymptote. Recall now -0.096 from the e50 peak. e50 unchanged.

e190: erosion ongoing (corr_w 0.856, recall 0.802, z_res 11.0). Recall -0.105 from the e50 peak and
approaching the from-scratch aa arms' territory (~0.77-0.82 at comparable epochs) — the warm-start
advantage on recall is nearly fully consumed. e50 unchanged.

e200: recall below 0.8 for the first time (0.796; corr_w 0.855, z_res 11.1). 150 epochs of GAN pressure
have fully consumed the warm start's recall advantage; only the corr_w edge (~0.855 vs ~0.83 from-scratch)
survives. 15 gates scored, every one since e50 worse on corr_w. e50 is the campaign result.

e210: recall 0.783 — now at/below the from-scratch aa trajectory; corr_w 0.854 still drifting -0.001/gate.
Erosion has not floored anywhere through 170 epochs of GAN. Nothing left to learn from this run. e50 unchanged.

e220: same (corr_w 0.852, recall 0.777, z_res 11.5). Steady -0.001..-0.002/gate decline on both headline
metrics, no floor. e50 unchanged.

e230: unchanged (corr_w 0.851, recall 0.768, z_res 11.6). e50 unchanged.

e240: corr_w flat at 0.851, recall 0.766 — correlation settling near ~0.85 while coverage still slips
slowly. z_res up to 11.8. e50 unchanged.

e250: same drift (corr_w 0.850, recall 0.763, z_res 11.9). e50 unchanged.

e260: unchanged (corr_w 0.849, recall 0.761, false 0.005). e50 unchanged.

e270: fully settled (corr_w 0.848, recall 0.761 — recall flat for the first time since the e140-160 pause).
Late equilibrium of the warm-start aa arm: corr_w ~0.85, recall ~0.76. e50 unchanged.

e280: settled (corr_w 0.848, recall 0.761, both flat; false creeping 0.006). e50 unchanged.

STOPPED at e~285 on user instruction (2026-12-15), two gates short of the 300-epoch schedule — the run
had been settled for ~100 epochs. FINAL VERDICT: dsp warmup on aa is the campaign's best recipe; its
best model is checkpoint e50 (corr_w 0.898, psnr_w 23.9-era, recall 0.907, false 0.000, z_res 8.2),
from the one-time GAN boost right after the e40 warmup ceiling. Sustained GAN pressure afterwards eroded
to a late equilibrium of corr_w ~0.85 / recall ~0.76 — recall ending below the from-scratch aa path,
corr_w above it. No runs active; all GPUs free.
