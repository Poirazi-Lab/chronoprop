"""Statistics of the Supplementary Fig. 7 legend.

For each architecture and timestep, each method at its own learning rate (highest mean
validation accuracy), test accuracy at the epoch of best validation accuracy, paired on
seed: tCP against BPTT (two-sided paired t test, Holm-adjusted across the four cells),
then Fig. 3's four trends within each method.

    python paper/fig4_s7/fig4_s7_stats.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'fig2'))
from aggregate import SEEDS, best_lr, load
from fig2_stats import holm, t_two_sided

ARCHS = ('ff', 'rec')
DTS = ('coarse', 'fine')


def paired(a, b):
    """Mean of b - a over seeds, t, degrees of freedom, two-sided p, and wins of b."""
    d = np.array([b[k] - a[k] for k in sorted(a)], float)
    df = len(d) - 1
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return float(d.mean()), float(t), df, t_two_sided(float(t), df), int((d > 0).sum())


def report(title, rows):
    print(title)
    print(f"{'comparison':24s} {'n':>3s} {'diff (pp)':>9s} {'t':>7s} {'p raw':>9s} "
          f"{'p Holm':>9s} {'wins':>5s}")
    for (name, diff, t, df, p, wins), pa in zip(rows, holm([r[4] for r in rows])):
        print(f'{name:24s} {df + 1:3d} {diff:+9.2f} {t:7.2f} {p:9.2e} {pa:9.2e} '
              f'{wins:2d}/{df + 1}')


def main():
    cells = load()
    test = {}
    for key, rungs in cells.items():
        runs = rungs[best_lr(rungs)]
        test[key] = {s: runs[s]['test'] for s in sorted(SEEDS)}

    rows = [(f'{a} {dt}: tCP - BPTT', *paired(test[('sg', a, dt)], test[('rp', a, dt)]))
            for a in ARCHS for dt in DTS]
    report('Supplementary Fig. 7d: test accuracy, tCP - BPTT, paired on seed', rows)

    rows = []
    for m in ('rp', 'sg'):
        rows += [(f'{m} {a}: fine - coarse', *paired(test[(m, a, 'coarse')], test[(m, a, 'fine')]))
                 for a in ARCHS]
        rows += [(f'{m} {dt}: REC - FF', *paired(test[(m, 'ff', dt)], test[(m, 'rec', dt)]))
                 for dt in DTS]
    print()
    report("Fig 3's trends within each method, paired on seed", rows)


if __name__ == '__main__':
    main()
