#!/bin/bash
# The certified stage-4 synthetic winner recipe (campaign 2026-11-30):
# MScleanQDPSFX + PSF replay loss + adv_ms 0 + aisr_gn + R1 gamma=1 + TTUR.
# Reproduces checkpoints/synth_r1ttur_r3 (val z_res ~11.1 at e260, plateau
# mean ~11.14 over e180-290; see its PROVENANCE.md). Claim-intact: inference
# decodes from the quantized latent alone. Synthetic-only — real-data
# transfer unverified.
#
#   synthetic/sweep/winner.sh NAME GPUS            e.g. winner.sh MScleanQDPSFX/r1ttur_r4 2,3
#
# ~2.2 min/epoch on paired A6000s (~11 h to epoch 300); run inside the
# isofinal env with ENV_NAME set (see proxy.sh). Multi-GPU --vq_restart
# needs the DDP sync hook (MSclean.on_train_batch_end) — present since
# 2026-11-30; VQR_VERIFY=1 prints the cross-rank codebook deviation.
set -u
NAME=$1; GPUS=$2; shift 2
bash "$(dirname "$0")/proxy.sh" "$NAME" "$GPUS" 300 \
  --models MScleanQDPSFX --l1how psf --skipl1 1 --psf_bg -0.85 \
  --save_d --adv_ms 0 --n_epochs 300 --yaml aisr_gn \
  --r1 1 --lr_g_factor 0.5 "$@"
