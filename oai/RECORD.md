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

e50 is far below the cubic floor, and diagnostically so: even on
input-consistency planes (m % 4 == 0, slices the model saw) corr with
the input is only 0.60-0.73 — the VQ/recon trunk is not yet converged,
matching the still-falling ae loss. Early-checkpoint state, not a
scoring artifact (truth scores perfectly; all alignment axes verified).
