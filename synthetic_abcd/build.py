"""Build the synthetic_abcd datasets (see PLAN.md): one morphology per
dataset — A balanced, B fibre mesh, C cell foam, D blob-dominant, F long
smooth fibres (F: degraded train observations only, 24 val blocks with
withheld truth). Reuses the verified synthetic_multi build machinery on
this module's sets.json via SYNTH_FAMILIES_JSON.

    python -m synthetic_abcd.build --family A [--smoke 1]
    python -m synthetic_abcd.build --all
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['SYNTH_FAMILIES_JSON'] = os.path.join(HERE, 'sets.json')


def _main():
    import argparse
    from synthetic_multi.build import build_family, families_config
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', type=str)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--smoke', type=int, default=0)
    a = ap.parse_args()
    fams = (sorted(families_config()['families']) if a.all else [a.family])
    if not fams or fams == [None]:
        ap.error('pass --family X or --all')
    for fam in fams:
        build_family(fam, a.workers, a.threads, a.smoke)


if __name__ == '__main__':
    _main()
