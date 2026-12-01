"""Statistics of the Fig. 5 legend and text (SHD grid), from the raw runs.

1. Every (N, REC) cell at its own learning rate (highest mean peak validation accuracy),
   test accuracy at each run's best validation epoch, mean and SD over 10 seeds.
2. The best cell against the next three and against every other cell: two-sided paired
   t test over seeds, Holm-adjusted.
3. Per hidden size: the best density, and what dropping recurrence (REC = 0) costs.
4. Per hidden size: the best density against its neighbours.

    python paper/fig5/fig5_stats.py
"""
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'fig2'))
from _paths import data
from fig2_stats import holm, t_two_sided

FOLDER = data('fig5') / 'sim_data' / 'fig5_final_shd_fine'


def load():
    """(N, REC, LR) -> {seed: dict(val, test, params)}."""
    runs = defaultdict(dict)
    for p in sorted(FOLDER.glob('*/*/results.pkl')):
        with open(p, 'rb') as f:
            r = pickle.load(f)
        c = r['config']
        va, te = np.asarray(r['val_accuracies']), np.asarray(r['test_accuracies'])
        runs[(int(c['NUM_HIDDEN']), float(c['RECURRENCY']), float(c['LR']))][int(c['SEED'])] = dict(
            val=float(va.max()), test=float(te[int(va.argmax())]), params=int(r['total_params']))
    return runs


def select(runs):
    """(N, REC) -> parameters, selected learning rate, ladder and test accuracy per seed."""
    out = {}
    for N, rec in sorted({(n, r) for n, r, _ in runs}):
        by_lr = {lr: rs for (n, r, lr), rs in runs.items() if (n, r) == (N, rec)}
        lr = max(by_lr, key=lambda lr: np.mean([x['val'] for x in by_lr[lr].values()]))
        out[(N, rec)] = dict(params=next(iter(by_lr[lr].values()))['params'], lr=lr,
                             rungs=sorted(by_lr),
                             test={s: x['test'] for s, x in by_lr[lr].items()})
    return out


def paired_t(a, b):
    """Mean of a - b over seeds, t, degrees of freedom and two-sided p."""
    d = np.array([a[k] - b[k] for k in sorted(a)], float)
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    return float(d.mean()), float(t), len(d) - 1, t_two_sided(float(t), len(d) - 1)


def ms(d, ddof):
    v = np.array(list(d.values()), float)
    return v.mean(), v.std(ddof=ddof)


def main():
    cells = select(load())

    print('1. SHD cells, sorted by test accuracy (n = 10 seeds each)')
    print(f"{'N':>4s} {'REC':>5s} {'REC*N':>6s} {'params':>8s} {'LR':>6s} "
          f"{'test':>15s} {'sd ddof0':>8s}")
    order = sorted(cells, key=lambda k: -ms(cells[k]['test'], 1)[0])
    for k in order:
        x = cells[k]
        m, sd = ms(x['test'], 1)
        print(f'{k[0]:4d} {k[1]:5g} {k[0] * k[1]:6g} {x["params"]:8,d} {x["lr"]:6.0e} '
              f'{m:8.2f} ± {sd:4.2f} {ms(x["test"], 0)[1]:8.2f}')
    print(f"LR picks: {sorted({x['lr'] for x in cells.values()})}, "
          f"ladder {cells[order[0]]['rungs']}")

    top = order[0]
    print(f'\n2. Best cell N={top[0]} REC={top[1]:g} against others, test accuracy, '
          f'paired on seed (best - other)')
    for label, family in (('next three cells', order[1:4]), ('every other cell', order[1:])):
        rows = [(k,) + paired_t(cells[top]['test'], cells[k]['test']) for k in family]
        print(f'  family = {label}, k = {len(rows)}')
        print(f"  {'other':>10s} {'diff':>6s} {'t':>6s} {'df':>3s} {'p raw':>9s} {'p Holm':>9s}")
        for (k, diff, t, df, p), pa in zip(rows, holm([r[4] for r in rows])):
            print(f'  {k[0]:4d}/{k[1]:<5g} {diff:+6.2f} {t:6.2f} {df:3d} {p:9.4f} {pa:9.4f}')

    print('\n3. Per hidden size: best density, REC*N there, and what REC = 0 loses')
    for N in sorted({k[0] for k in cells}):
        recs = sorted(r for n, r in cells if n == N)
        test = {r: ms(cells[(N, r)]['test'], 1)[0] for r in recs}
        peak = max(test, key=test.get)
        past = [f'{r:g}:{test[r]:.2f}' for r in recs if r > peak]
        loss = {r: test[r] - test[0.0] for r in recs if r > 0}
        print(f'  N={N}: peak REC={peak:g} (REC*N={peak * N:g}) {test[peak]:.2f}; '
              f'past the peak {past or "none (peak = densest)"}; '
              f'REC>0 minus REC=0: ' + ', '.join(f'{r:g}:{v:+.2f}' for r, v in loss.items()))

    print("\n4. Each hidden size's best density against its neighbours, paired t, "
          'Holm across the family')
    rows = []
    for N in sorted({k[0] for k in cells}):
        recs = sorted(r for n, r in cells if n == N)
        peak = max(recs, key=lambda r: ms(cells[(N, r)]['test'], 1)[0])
        for r in recs:
            if (r > 0 and r != peak and abs(recs.index(r) - recs.index(peak)) <= 1
                    or (r > 0 and r != peak and N == 128 and r == 0.5)):
                rows.append(((N, peak, r),) + paired_t(cells[(N, peak)]['test'],
                                                       cells[(N, r)]['test']))
    for (key, diff, t, df, p), pa in zip(rows, holm([r[4] for r in rows])):
        print(f'  N={key[0]} peak {key[1]:g} vs {key[2]:g}: {diff:+.2f} t={t:.2f} p={p:.4f} '
              f'Holm({len(rows)})={pa:.4f}')


if __name__ == '__main__':
    main()
