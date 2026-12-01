"""Statistics of the Fig. 2 and Supplementary Fig. 2 legends.

1. Fig. 2b: for each dataset and timestep, each method at its own learning rate
   (highest mean of each run's peak validation accuracy), test accuracy at the epoch of
   best validation accuracy, paired on seed: two-sided paired t test, Holm-adjusted
   across the six cells.
2. Supplementary Fig. 2c: the epoch of peak validation accuracy at the same learning
   rates, both datasets pooled per timestep (pairs = dataset x seed).

``t_two_sided`` and ``holm`` are also used by the statistics of Figs. 4, 6 and
Supplementary Fig. 7.

    python paper/fig2/fig2_stats.py
"""
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import data

SIM_DATA = data('fig2') / 'sim_data'
BLOCK = {'rateprop': 'fig2_ns_rateprop_t50', 'surrogate': 'fig2_syn_surrogate_t50'}
DATASETS = ('MNIST', 'FashionMNIST')
DTS = (1e-4, 5e-4, 1e-3)


def load():
    """(method, dataset, dt, lr) -> {seed: (val at best epoch, test there, epoch)}."""
    runs = defaultdict(dict)
    for method, block in BLOCK.items():
        for p in (SIM_DATA / block).glob('*/*/results.pkl'):
            with open(p, 'rb') as f:
                d = pickle.load(f)
            c = d['config']
            idx = int(np.argmax(d['val_acc']))
            key = (method, c['DATASET'], float(c['DT']), float(c['LR']))
            runs[key][c['SEED']] = (d['val_acc'][idx], d['test_acc'][idx], idx + 1)
    return runs


def select(runs, method, dataset, dt):
    """The selected learning rate of one cell and its runs, keyed by seed."""
    by_lr = {lr: rs for (m, ds, t, lr), rs in runs.items()
             if m == method and ds == dataset and t == dt}
    best = max(by_lr, key=lambda lr: np.mean([v for v, _, _ in by_lr[lr].values()]))
    return best, by_lr[best]


def betainc(a, b, x):
    """Regularized incomplete beta function I_x(a, b), by Lentz's continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - betainc(b, a, 1.0 - x)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log(1.0 - x)) / a
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    f = d
    for m in range(1, 500):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            f *= c * d
        if abs(c * d - 1.0) < 1e-15:
            break
    return front * f


def t_two_sided(t, df):
    """Two-sided p-value of Student's t with ``df`` degrees of freedom."""
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def holm(pvals):
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvals, float)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired(a, b):
    """Mean of b - a over the shared keys, t, degrees of freedom and two-sided p."""
    d = np.array([b[k] - a[k] for k in sorted(a)], float)
    df = len(d) - 1
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    return float(d.mean()), float(t), df, t_two_sided(float(t), df)


def main():
    runs = load()

    print('Fig. 2b: test accuracy at the best validation epoch, BPTT - CP, paired on seed')
    print(f"{'dataset':13s} {'dt (ms)':>7s} {'LR CP':>6s} {'LR BPTT':>7s} {'n':>3s} "
          f"{'diff (pp)':>9s} {'t':>7s} {'df':>3s} {'p raw':>9s} {'p Holm':>9s}")
    rows = []
    for ds in DATASETS:
        for dt in DTS:
            lr_cp, cp = select(runs, 'rateprop', ds, dt)
            lr_bptt, bptt = select(runs, 'surrogate', ds, dt)
            diff, t, df, p = paired({s: v[1] for s, v in cp.items()},
                                    {s: v[1] for s, v in bptt.items()})
            rows.append((ds, dt, lr_cp, lr_bptt, df + 1, diff, t, df, p))
    for (ds, dt, lr_cp, lr_bptt, n, diff, t, df, p), pa in zip(rows, holm([r[-1] for r in rows])):
        print(f'{ds:13s} {dt * 1e3:7g} {lr_cp:6.0e} {lr_bptt:7.0e} {n:3d} '
              f'{diff:+9.2f} {t:7.2f} {df:3d} {p:9.2e} {pa:9.2e}')

    print('\nSupplementary Fig. 2c: epoch of peak validation accuracy, BPTT - CP, '
          'datasets pooled, paired on (dataset, seed)')
    print(f"{'dt (ms)':>7s} {'pairs':>5s} {'diff (ep)':>9s} {'t':>7s} {'df':>3s} {'p':>7s}")
    for dt in DTS:
        cp, bptt = {}, {}
        for ds in DATASETS:
            cp.update({(ds, s): v[2] for s, v in select(runs, 'rateprop', ds, dt)[1].items()})
            bptt.update({(ds, s): v[2] for s, v in select(runs, 'surrogate', ds, dt)[1].items()})
        diff, t, df, p = paired(cp, bptt)
        print(f'{dt * 1e3:7g} {df + 1:5d} {diff:+9.1f} {t:7.2f} {df:3d} {p:7.3f}')


if __name__ == '__main__':
    main()
