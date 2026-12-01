"""Statistics of the Fig. 4 and Supplementary Fig. 6 legends, from the raw runs.

1. Fig. 4b-e: for each dataset, architecture and timestep, each method at its own
   learning rate (highest mean of each run's peak validation accuracy), test accuracy at
   the epoch of peak validation accuracy; tCP - BPTT paired on seed, two-sided paired t
   test, Holm-adjusted across the eight cells.
2. The dashed rules: the same cell of Fig. 3 (no adaptation), paired on seed against
   Fig. 4, per method.
3. Fig. 4a: the FI plane (``fi_plane.py``) at both timesteps.
4. Supplementary Fig. 6: final training and validation loss at the selected rate.

    python paper/fig4/fig4_stats.py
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
from fi_plane import load_plane
from fig2_stats import holm, t_two_sided

FIG4 = (data('fig4') / 'sim_data', 'fig4v2_final')
FIG3 = (data('fig3') / 'sim_data', 'fig3v2_final')
DATASETS = ('shd', 'ssc')
ARCHS = ('ff', 'rec')
DTS = ('coarse', 'fine')
METHODS = ('rp', 'sg')
NAME = {'rp': 'tCP', 'sg': 'BPTT'}
N_CLASSES = {'shd': 20, 'ssc': 35}


def load(grid):
    """(ds, arch, dt, method, lr) -> {seed: run}."""
    root, prefix = grid
    runs = defaultdict(dict)
    for ds in DATASETS:
        for m in METHODS:
            for dt in DTS:
                for fp in (root / f'{prefix}_{ds}_{m}_{dt}').glob('*/*/results.pkl'):
                    with open(fp, 'rb') as f:
                        d = pickle.load(f)
                    c = d['config']
                    va = np.asarray(d['val_accuracies'], float)
                    ep = int(np.argmax(va))
                    runs[(ds, c['ARCH'], dt, m, float(c['LR']))][c['SEED']] = dict(
                        val=float(va[ep]), test=float(d['test_accuracies'][ep]),
                        train_loss=np.asarray(d['train_losses'], float),
                        val_loss=np.asarray(d['val_losses'], float),
                        n_params=int(d['n_params']))
    return runs


def select(runs, ds, arch, dt, m):
    """(selected learning rate, {seed: run}) of one cell and method."""
    by_lr = {k[4]: rs for k, rs in runs.items() if k[:4] == (ds, arch, dt, m)}
    best = max(sorted(by_lr), key=lambda lr: np.mean([r['val'] for r in by_lr[lr].values()]))
    return best, by_lr[best]


def paired(a, b):
    """Mean of b - a over seeds, t, degrees of freedom, two-sided p, and wins of b."""
    d = np.array([b[k] - a[k] for k in sorted(a)], float)
    df = len(d) - 1
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    return float(d.mean()), float(t), df, t_two_sided(float(t), df), int((d > 0).sum())


def cells():
    return [(ds, a, dt) for ds in DATASETS for a in ARCHS for dt in DTS]


def head_to_head(f4):
    print('1. Fig. 4b-e: tCP vs BPTT, test at the best validation epoch, paired on seed')
    print(f"{'cell':18s} {'tCP lr':>7s} {'tCP test':>15s} {'BPTT lr':>7s} "
          f"{'BPTT test':>15s} {'tCP-BPTT':>8s} {'t':>7s} {'p raw':>9s} {'p Holm':>9s}"
          f"   val tCP / BPTT")
    rows = []
    for ds, arch, dt in cells():
        lr_cp, cp = select(f4, ds, arch, dt, 'rp')
        lr_bptt, bptt = select(f4, ds, arch, dt, 'sg')
        diff, t, _, p, _ = paired({s: r['test'] for s, r in bptt.items()},
                                  {s: r['test'] for s, r in cp.items()})
        rows.append((ds, arch, dt, lr_cp, lr_bptt, cp, bptt, diff, t, p))
    for (ds, arch, dt, lr_cp, lr_bptt, cp, bptt, diff, t, p), pa in zip(
            rows, holm([r[-1] for r in rows])):
        tc = np.array([r['test'] for r in cp.values()])
        tb = np.array([r['test'] for r in bptt.values()])
        vc = np.mean([r['val'] for r in cp.values()])
        vb = np.mean([r['val'] for r in bptt.values()])
        print(f'{ds}/{arch}/{dt:6s}     {lr_cp:7.1e} {tc.mean():6.2f}±{tc.std(ddof=0):4.2f}'
              f'/{tc.std(ddof=1):4.2f} {lr_bptt:7.1e} {tb.mean():6.2f}±{tb.std(ddof=0):4.2f}'
              f'/{tb.std(ddof=1):4.2f} {diff:+8.2f} {t:7.2f} {p:9.1e} {pa:9.1e}'
              f'   {vc:6.2f} / {vb:6.2f}')
    print('   (± = s.d. ddof=0 / ddof=1; n = 10 seeds per bar; Holm over 8 cells)')


def lift(f4, f3):
    print('\n2. Fig. 4b-e dashed rules: adaptation lift = Fig. 4 - Fig. 3, same cell, '
          'paired on seed (test)')
    for m in METHODS:
        print(f'  {NAME[m]}')
        print(f"  {'cell':18s} {'Fig3 test':>9s} {'Fig4 test':>9s} {'lift':>7s} "
              f"{'seeds+':>6s} {'t':>7s} {'p raw':>9s} {'p Holm':>9s}  {'Fig3 val':>8s}")
        rows = []
        for ds, arch, dt in cells():
            _, off = select(f3, ds, arch, dt, m)
            _, on = select(f4, ds, arch, dt, m)
            diff, t, _, p, up = paired({s: r['test'] for s, r in off.items()},
                                       {s: r['test'] for s, r in on.items()})
            rows.append((ds, arch, dt, off, on, diff, up, t, p))
        for (ds, arch, dt, off, on, diff, up, t, p), pa in zip(rows, holm([r[-1] for r in rows])):
            m3 = np.mean([r['test'] for r in off.values()])
            m4 = np.mean([r['test'] for r in on.values()])
            v3 = np.mean([r['val'] for r in off.values()])
            print(f'  {ds}/{arch}/{dt:6s}     {m3:9.2f} {m4:9.2f} {diff:+7.2f} '
                  f'{up:>3d}/10 {t:7.2f} {p:9.1e} {pa:9.1e}  {v3:8.2f}')
    print('\n  tCP - BPTT at rec/fine, Fig. 3 -> Fig. 4 (test):')
    for ds in DATASETS:
        g = []
        for grid in (f3, f4):
            cp = np.mean([r['test'] for r in select(grid, ds, 'rec', 'fine', 'rp')[1].values()])
            bptt = np.mean([r['test'] for r in select(grid, ds, 'rec', 'fine', 'sg')[1].values()])
            g.append(cp - bptt)
        print(f'    {ds}: {g[0]:+.2f} -> {g[1]:+.2f}')


def plane():
    print('\n3. Fig. 4a: the FI plane (fi_plane.py)')
    for regime in DTS:
        p = load_plane(regime)
        print(f"  {regime:6s} dt={p['dt'] * 1e3:g} ms  K={p['K']} steps "
              f"({p['K'] * p['dt'] * 1e3:g} ms)  I in [{p['I'][0]:g}, {p['I'][-1]:g}] "
              f"({len(p['I'])} pts)  w in [{p['w'][0]:g}, {p['w'][-1]:g}] ({len(p['w'])} pts)")
        print(f"         max spikes/bin measured {p['simulated'].max():.0f}, fitted "
              f"{p['fitted'].max():.3f};  gain={p['gain']:.4f} thr0={p['thr0']:.4f} "
              f"c={p['alpha']:.5f} R2={p['r_squared']:.6f} (drawn as {p['r_squared']:.3f})")
        fires = p['simulated'] > 0
        i0 = p['I'][np.argmax(fires[:, 0])]
        w1 = p['w'][np.where(fires[-1])[0].max()]
        print(f'         rheobase at w=0: I={i0:.3f};  firing stops above w={w1:.2f} at I=1')


def params(f4):
    print('\n   parameter counts (FF vs REC):')
    for ds in DATASETS:
        for arch in ARCHS:
            ns = {r['n_params'] for k, rs in f4.items() if k[0] == ds and k[1] == arch
                  for r in rs.values()}
            print(f'     {ds}/{arch}: {sorted(ns)}')


def s6(f4):
    print('\n4. Supplementary Fig. 6: final-epoch loss at the selected rate '
          '(mean as drawn / median), n = 10')
    for ds in DATASETS:
        print(f'  {ds}: ln({N_CLASSES[ds]}) = {math.log(N_CLASSES[ds]):.4f}')
    print(f"  {'cell':18s} {'meth':4s} {'lr':>7s} {'ep':>4s} {'train mean':>10s} "
          f"{'train med':>9s} {'val mean':>8s} {'val min(mean curve)':>19s} "
          f"{'#seeds |train-lnC|<0.01':>24s}")
    for ds, arch, dt in cells():
        for m in METHODS:
            lr, rs = select(f4, ds, arch, dt, m)
            n_ep = min(len(r['train_loss']) for r in rs.values())
            tr = np.stack([r['train_loss'][:n_ep] for r in rs.values()])
            va = np.stack([r['val_loss'][:n_ep] for r in rs.values()])
            at_chance = int((np.abs(tr[:, -1] - math.log(N_CLASSES[ds])) < 0.01).sum())
            print(f'  {ds}/{arch}/{dt:6s}     {NAME[m]:4s} {lr:7.1e} {n_ep:4d} '
                  f'{tr[:, -1].mean():10.4f} {np.median(tr[:, -1]):9.4f} '
                  f'{va[:, -1].mean():8.4f} {va.mean(0).min():19.4f} {at_chance:>24d}')


def main():
    f4, f3 = load(FIG4), load(FIG3)
    head_to_head(f4)
    lift(f4, f3)
    plane()
    params(f4)
    s6(f4)


if __name__ == '__main__':
    main()
