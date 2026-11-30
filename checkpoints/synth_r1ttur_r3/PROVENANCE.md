# checkpoints/synth_r1ttur_r3 — provenance

**The certified stage-4 SYNTHETIC winner** (campaign 2026-11-22 → 11-30):
`MScleanQDPSFX` trained with the R1+TTUR recipe on the synthetic proxy
dataset `synthF`, pinned at **epoch 260**. Copied on 2026-11-30 from

    /home/gary/workspace/logs/synthF/synthF/MScleanQDPSFX/r1ttur_r3/checkpoints/20261128_210837/

(rank-0 dir of a 2-GPU DDP run, launched 2026-11-28 21:08 on brcb GPUs 2,3;
the sibling `20261128_210845` is the rank-1 shell, config only).

## What this model is — and is not

- It is the **claim-intact Track A model**: inference decodes from the
  quantized multi-scale VQ latent alone (`generation_test`, codes-only).
- It is the winner of the synthetic-validation campaign: **val z_res 11.1
  at e260** (corr 0.844, false 0.012), plateau mean **≈ 11.14 over
  e180–290** — the certified best of 30+ claim-intact variants
  (`synthetic/record/2026-11-28-stage4-status.md`).
- It was trained AFTER the VQ DDP codebook-sync fix (`models/quantize.py`
  + the `on_train_batch_end` hook), i.e. with bit-identical codebooks
  across ranks (verified 0.000e+00 cross-rank deviation).
- It is **NOT the THX10 model**. `skipU_qd` (epoch 500) remains the
  canonical real-data THX10 codec. This model was trained and scored only
  on the synthetic phantom dataset; **transfer to real THX10 data is
  unverified** — no real-data evaluation of these weights exists.

## Recipe (exact launch)

    synthetic/sweep/winner.sh  — or equivalently:
    bash synthetic/sweep/proxy.sh MScleanQDPSFX/r1ttur_r3 2,3 300 \
      --models MScleanQDPSFX --l1how psf --skipl1 1 --psf_bg -0.85 \
      --save_d --adv_ms 0 --n_epochs 300 --yaml aisr_gn \
      --r1 1 --lr_g_factor 0.5

on top of proxy.sh's baseline (netG ed023emsfpnu, netD patch_16,
nm 11g γ 0.7 / γ_lo −0.8, crop 128×128×16, b 1, lamb 5, num_scales 4,
lr 5e-4, pyr_detach, lamb_coarse 1, vq_normalize, vq_restart,
n_embed_scales 128,128,256,512). The full effective hyperparameters and
the verbatim command are in `config.json["bash"]`. Ingredient attribution
(each step earned by ablation): PSF replay loss 17.2→13.4 · adv_ms 0
→13.2 · GroupNorm/no-dropout/annealing (aisr_gn) →12.4 · R1 γ=1 + TTUR
→11.1 (R1 is the primary driver; TTUR alone decays and is eliminated;
TTUR adds ≈0.6 px only under R1).

## Files

The seven `*_model_epoch_260.pth` files are EMA weights of the
generator-side modules (`encoder`, `decoder`, `quantizers`, `quant_convs`,
`post_quant_convs`, `inject_convs`, `net_g`); discriminators were saved in
the run dir (`--save_d`) but are not copied here. Weights are git-ignored
(`*.pth`, 59 MB) — re-copy from the path above or retrain with
`synthetic/sweep/winner.sh` to restore them. SHA-256 of every file (weights
included) in `SHA256SUMS`; verify with `sha256sum -c SHA256SUMS`.

Committed alongside: `config.json` (full effective hyperparameters + exact
launch command), `aisr_gn.yaml` (config snapshot) and `MScleanQDPSFX.py`
(the model source snapshot that trained this run — it predates the later
slate-7/8 experimental flags of the repo file; all of those are inert by
default and bit-exact-verified flag-off, so either file decodes these
weights identically; the registry entry loads this snapshot).

## Scoring

    ENV_NAME=brcb python -m synthetic.evaluate run \
      --method MScleanQDPSFX/r1ttur_r3 --epoch 260 --sets val

z_res = 0.5/fz50 (half-period px at 50% axial spectral transfer vs aligned
truth), lower is better. Context ladder: truth ~1 · lateral ~2 · 8 =
sampling-limit milestone · Wiener information bound ≈14.7–15.8 · cubic
interpolation 17.2 — i.e. 11.1 is prior-driven reconstruction beyond the
measured information bound; see
`synthetic/record/2026-11-28-trackA-validation.md`.
