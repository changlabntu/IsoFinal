# synthetic_abcd

One morphology per dataset: A balanced, B fibre mesh, C cell foam,
D blob-dominant (train: supervised + self-sup) and F long smooth fibres
(train: degraded observations only; 24 val blocks with WITHHELD truth =
the evaluation axis). See PLAN.md. All knobs in sets.json; build
machinery reused from synthetic_multi via SYNTH_FAMILIES_JSON.

    python -m synthetic_abcd.build --all            # ~45 min, 16 workers
    python -m synthetic_abcd.verify --physics
    for f in A B C D F; do python -m synthetic_abcd.verify --family $f; done
    python -m synthetic_abcd.mixview --build        # synthABCD_mix + val_ABCD
    python -m synthetic_abcd.mixview --check

Training: --dataset synthABCD_mix --direction deg_gt --lamb_sup <w>
(sentinel mask in MScleanQDPSFX drops F samples from the supervised L1),
plus one symlink per run:
  ln -s $LOGS/synthABCD_mix/synthABCD_mix/MScleanQDPSFX/<run> \
        $LOGS/synthF/synthF/MScleanQDPSFX/<run>
Selection (all decisions): evaluate run --root .../synthABCD/val_ABCD
Final (pre-registered):    evaluate run --root .../synthABCD/F
