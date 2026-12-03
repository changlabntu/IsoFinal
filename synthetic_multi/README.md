# synthetic_multi/

Multi-family synthetic dataset generation. See PLAN.md for the full design
and the control-knob table; families.json is the single control surface.

Quick use:

    # physics identity check (no family needed)
    python -m synthetic_multi.verify --physics

    # smoke-build one block of family a, then verify it
    python -m synthetic_multi.build --family a --smoke 1
    python -m synthetic_multi.verify --family a

    # full build (all non-external families) + verify each
    python -m synthetic_multi.build --all
    for f in a b c; do python -m synthetic_multi.verify --family $f; done

Notes:

- Physics (PSF transfer, noise, window, 8x sampling) is imported from
  synthetic.phantom and pinned to synthetic/config/degradation.json by a
  sha256 recorded in each family manifest. Nothing in synthetic/ is edited.
- `morph_mult` entries multiply the *location* of phantom.yaml priors
  (lognormal median, both ends of a uniform/range, scalars), resolved per
  variant so the parent's F/A/B/C variant mix structure is preserved.
  Probabilities are clamped to 0.9.
- train/gt follows the gt_train.make_target convention (window units,
  shifted onto the degraded grid, plane 8 i under slice i) so the existing
  paired loader direction `deg_gt` works unchanged. gt/val holds raw
  counts (float16) like the parent, for scoring.
- Family d is the parent synthF, declared external: no generation; it is
  listed in families.json so training-side tooling sees one registry.
- Val block names use the <fam>9NNNN pattern so train and val names never
  collide in a merged view.
- Block geometry (384^3 truth, 48-slice stacks) is fixed by the parent
  loader/eval and is deliberately not a knob.
