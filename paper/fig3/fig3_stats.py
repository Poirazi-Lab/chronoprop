"""Statistics of the Fig. 3 and Supplementary Figs. 4-5 legends, from the raw runs.

1. Fig. 3c-f: for each dataset, architecture and timestep, each method at its own
   learning rate (highest mean of each run's peak validation accuracy), validation and
   test accuracy at the epoch of peak validation accuracy, n = 10 seeds, mean ± s.d.;
   tCP - BPTT paired on seed, two-sided paired t test, Holm-adjusted across the 8 cells.
2. Supplementary Fig. 5: training stability. A run never recovers when its final
   training loss is more than 0.5 nats above its own minimum, and ends at chance when its
   final training loss exceeds 0.95 ln(classes).
3. The learning rates: selected rates of the two methods, and BPTT's cost of capping its
   rate at tCP's.
4. Supplementary Fig. 4: the FI fit against the one every run recorded, and the binning
   of the drawn utterance.

    python paper/fig3/fig3_stats.py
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

DATA = data('fig3')
PREFIX = 'fig3v2_final'
DATASETS = ('shd', 'ssc')
ARCHS = ('ff', 'rec')
DTS = ('coarse', 'fine')
METHODS = ('rp', 'sg')
NAME = {'rp': 'tCP', 'sg': 'BPTT'}
N_CLASSES = {'shd': 20, 'ssc': 35}
DT_VALUE = {'coarse': 1e-3, 'fine': 1e-4}
DT_US = {'coarse': 10000, 'fine': 1000}
K_DECLARED = 0.010
UNRECOVERED_NATS = 0.5
CHANCE_FRAC = 0.95


def load():
    """(ds, arch, dt, method) -> {lr: {seed: run}}."""
    runs = defaultdict(lambda: defaultdict(dict))
    for ds in DATASETS:
        for meth in METHODS:
            for dt in DTS:
                for p in (DATA / 'sim_data' / f'{PREFIX}_{ds}_{meth}_{dt}').glob('*/*/results.pkl'):
                    with open(p, 'rb') as f:
                        d = pickle.load(f)
                    c = d['config']
                    va = np.asarray(d['val_accuracies'], float)
                    ep = int(np.argmax(va))
                    runs[(ds, c['ARCH'], dt, meth)][float(c['LR'])][c['SEED']] = dict(
                        val=float(va[ep]), test=float(d['test_accuracies'][ep]), best_ep=ep,
                        train=np.asarray(d['train_losses'], float),
                        val_loss=np.asarray(d['val_losses'], float),
                        n_params=int(d['n_params']),
                        fi_r2=d['fi_fit']['r_squared'] if d.get('fi_fit') else None)
    return runs


def select(by_lr):
    """The learning rate with the highest mean peak validation accuracy, and its runs."""
    lr = max(by_lr, key=lambda x: np.mean([r['val'] for r in by_lr[x].values()]))
    return lr, by_lr[lr]


def paired(a, b):
    """Mean of a - b over seeds, t, degrees of freedom and two-sided p."""
    d = np.array([a[k] - b[k] for k in sorted(a)], float)
    df = len(d) - 1
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    return float(d.mean()), float(t), df, t_two_sided(float(t), df)


def unrecovered(train):
    return bool(train[-1] > train.min() + UNRECOVERED_NATS)


def at_chance(train, ds):
    return bool(train[-1] > CHANCE_FRAC * math.log(N_CLASSES[ds]))


def excursion(train):
    """Largest rise of the training loss above its running minimum (nats)."""
    return float(np.max(train - np.minimum.accumulate(train)))


def cells():
    return [(ds, a, dt) for ds in DATASETS for a in ARCHS for dt in DTS]


def mean_sd(rs, k):
    return f"{np.mean([x[k] for x in rs.values()]):6.2f}±{np.std([x[k] for x in rs.values()], ddof=1):5.2f}"


def fig3_panels(runs):
    print('1. Fig. 3c-f: selected learning rate per method; validation and test accuracy at '
          'the peak-validation epoch; n = 10 seeds; mean ± s.d.')
    print('   paired t on test, tCP - BPTT, df = 9, Holm across the 8 cells')
    rows, sel = [], {}
    for ds, a, dt in cells():
        lr_cp, cp = select(runs[(ds, a, dt, 'rp')])
        lr_bptt, bptt = select(runs[(ds, a, dt, 'sg')])
        sel[(ds, a, dt)] = (lr_cp, cp, lr_bptt, bptt)
        diff, t, df, p = paired({s: r['test'] for s, r in cp.items()},
                                {s: r['test'] for s, r in bptt.items()})
        dv, _, _, pv = paired({s: r['val'] for s, r in cp.items()},
                              {s: r['val'] for s, r in bptt.items()})
        rows.append((ds, a, dt, lr_cp, lr_bptt, cp, bptt, diff, t, p, dv, pv))
    print(f"{'cell':16s} {'LR tCP':>7s} {'LR BPTT':>7s} {'tCP val':>13s} {'BPTT val':>13s} "
          f"{'tCP test':>13s} {'BPTT test':>13s} {'diff':>7s} {'t':>7s} {'p raw':>9s} "
          f"{'p Holm':>9s} | {'val diff':>8s} {'p Holm':>9s}")
    for r, pa, pva in zip(rows, holm([r[9] for r in rows]), holm([r[11] for r in rows])):
        ds, a, dt, lr_cp, lr_bptt, cp, bptt, diff, t, p, dv, pv = r
        print(f"{ds.upper()} {a:3s} {dt:6s}   {lr_cp:7.1e} {lr_bptt:7.1e} {mean_sd(cp, 'val'):>13s} "
              f"{mean_sd(bptt, 'val'):>13s} {mean_sd(cp, 'test'):>13s} {mean_sd(bptt, 'test'):>13s} "
              f"{diff:+7.2f} {t:7.2f} {p:9.2e} {pa:9.2e} | {dv:+8.2f} {pva:9.2e}")

    print('   Coarse -> fine change of the test mean (fine - coarse):')
    for ds in DATASETS:
        for a in ARCHS:
            out = []
            for i, name in ((1, 'tCP'), (3, 'BPTT')):
                m = {dt: np.mean([x['test'] for x in sel[(ds, a, dt)][i].values()]) for dt in DTS}
                out.append(f"{name} {m['fine'] - m['coarse']:+.2f}")
            print(f"   {ds.upper()} {a:3s}: " + ', '.join(out))

    print('\n   Parameter counts (every run of a dataset x architecture):')
    for ds in DATASETS:
        for a in ARCHS:
            n = {r['n_params'] for dt in DTS for m in METHODS
                 for rs in runs[(ds, a, dt, m)].values() for r in rs.values()}
            print(f'   {ds.upper()} {a:3s}: {sorted(n)}')
    return sel


def fig_s5(runs, sel):
    print(f'\n2. Supplementary Fig. 5: stability. Unrecovered = final train loss > own min + '
          f'{UNRECOVERED_NATS} nats; at chance = final > {CHANCE_FRAC} ln(classes)')
    for scope in ('all rates', 'selected rates'):
        print(f'   -- {scope} --')
        for meth in METHODS:
            tot = unrec = chance = 0
            worst = 0.0
            by = defaultdict(int)
            for ds, a, dt in cells():
                if scope == 'all rates':
                    rs = [r for by_seed in runs[(ds, a, dt, meth)].values() for r in by_seed.values()]
                else:
                    rs = list(sel[(ds, a, dt)][1 if meth == 'rp' else 3].values())
                for r in rs:
                    tot += 1
                    worst = max(worst, excursion(r['train']))
                    if unrecovered(r['train']):
                        unrec += 1
                        by[(ds, a, dt)] += 1
                    chance += at_chance(r['train'], ds)
            print(f'   {NAME[meth]:5s} unrecovered {unrec}/{tot}, at chance {chance}/{tot}, '
                  f'largest excursion {worst:.2f} nats; by cell: '
                  + (', '.join(f'{d.upper()} {a}/{t} {n}' for (d, a, t), n in sorted(by.items()))
                     or 'none'))

    print('\n   Drawn curves (mean over 10 seeds at the selected rate):')
    print(f"   {'cell':16s} {'meth':5s} {'LR':>7s} {'train end':>9s} {'train min(mean)':>15s} "
          f"{'val min(mean)':>13s} {'val end':>8s} {'train end median':>16s}")
    for ds, a, dt in cells():
        for meth, i in (('rp', 1), ('sg', 3)):
            rs = sel[(ds, a, dt)][i]
            tr = np.stack([r['train'] for r in rs.values()])
            vl = np.stack([r['val_loss'] for r in rs.values()])
            print(f"   {ds.upper()} {a:3s} {dt:6s}  {NAME[meth]:5s} "
                  f"{sel[(ds, a, dt)][i - 1]:7.1e} {tr.mean(0)[-1]:9.4f} {tr.mean(0).min():15.4f} "
                  f"{vl.mean(0).min():13.3f} {vl.mean(0)[-1]:8.3f} {np.median(tr[:, -1]):16.4f}")
    rs = sel[('ssc', 'rec', 'fine')][3]
    finals = np.array([r['train'][-1] for r in rs.values()])
    print(f'\n   SSC rec/fine BPTT final train loss per seed: min {finals.min():.6f} '
          f'max {finals.max():.6f}; ln 35 = {math.log(35):.6f}')
    vfin = np.array([r['val_loss'][-1] for r in rs.values()])
    print(f'   SSC rec/fine BPTT final val loss per seed: {np.round(vfin, 4).tolist()}')
    first_flat = []
    for r in rs.values():
        tail = np.abs(r['train'] - math.log(35)) < 1e-3
        idx = len(tail)
        while idx > 0 and tail[idx - 1]:
            idx -= 1
        first_flat.append(idx + 1)
    print(f'   ... epoch (1-based) from which each seed stays within 1e-3 of ln 35: {sorted(first_flat)}')
    print(f"   ... best-val epoch (1-based) per seed: {sorted(r['best_ep'] + 1 for r in rs.values())}")


def lr_checks(runs, sel):
    print('\n3. Learning rates')
    ratios, top_above = [], 0
    nA = fA = nB = fB = 0
    worstA = worstB = 0.0
    for ds, a, dt in cells():
        lr_cp, _, lr_bptt, _ = sel[(ds, a, dt)]
        ratios.append(lr_bptt / lr_cp)
        top_above += max(runs[(ds, a, dt, 'rp')]) > lr_bptt
        for lr, rs in runs[(ds, a, dt, 'rp')].items():
            if lr >= lr_bptt:
                for r in rs.values():
                    nA += 1
                    fA += unrecovered(r['train'])
                    worstA = max(worstA, excursion(r['train']))
        for lr, rs in runs[(ds, a, dt, 'sg')].items():
            if lr <= lr_cp:
                for r in rs.values():
                    nB += 1
                    fB += unrecovered(r['train'])
                    worstB = max(worstB, excursion(r['train']))
    print(f'   BPTT/tCP selected-rate ratio per cell: {np.round(ratios, 2).tolist()}  '
          f'(tCP smaller in {sum(x > 1 for x in ratios)}/8, range {min(ratios):.1f}-{max(ratios):.1f}x)')
    print(f'   tCP ladder top {max(runs[("shd", "ff", "coarse", "rp")]):.1e} above BPTT selected '
          f'rate in {top_above}/8 cells')
    print(f'   A. tCP at rates >= BPTT selected: {nA} runs, {fA} unrecovered, worst excursion {worstA:.2f}')
    print(f'   B. BPTT at rates <= tCP selected: {nB} runs, {fB} unrecovered, worst excursion {worstB:.2f}')
    print("   Cost to BPTT of capping its rate at tCP's selected rate (mean peak val, pp):")
    for ds, a, dt in cells():
        if a != 'rec':
            continue
        lr_cp, _, lr_bptt, _ = sel[(ds, a, dt)]
        vm = {lr: np.mean([r['val'] for r in rs.values()])
              for lr, rs in runs[(ds, a, dt, 'sg')].items()}
        capped = max(v for lr, v in vm.items() if lr <= lr_cp)
        print(f'   {ds.upper()} rec/{dt}: {vm[lr_bptt] - capped:.2f}')
    print('   Ladders: ' + '; '.join(f"{NAME[m]}: {sorted(runs[('shd', 'ff', 'coarse', m)])}"
                                     for m in METHODS))


def fig_s4(runs):
    print('\n4. Supplementary Fig. 4: FI fit and the drawn utterance')
    with open(HERE / 'fig3_s4_fi.pkl', 'rb') as f:
        sweep = pickle.load(f)
    for dt in DTS:
        stored = {r['fi_r2'] for ds in DATASETS for a in ARCHS
                  for rs in runs[(ds, a, dt, 'rp')].values() for r in rs.values()}
        rec10 = next(r for r in sweep[dt] if abs(r['k_ms'] - 10) < 1e-9)
        assert stored == {rec10['r2']}, dt
        print(f"   {dt:6s} K = 10 ms: R2 {rec10['r2']:.4f} (equal to the fi_fit of all 400 tCP runs), "
              f"max {rec10['max_spikes']:.0f} spikes per bin, {rec10['steps']} steps per bin")
    plotted = (5, 10, 15, 20, 25, 30, 35, 40)
    r2 = {dt: {r['k_ms']: r['r2'] for r in sweep[dt]} for dt in DTS}
    print('   R2 by bin duration (ms), panel c: ' + '; '.join(
        f"{k:g}: {r2['fine'][k]:.4f} / {r2['coarse'][k]:.4f}" for k in plotted) + '  (fine / coarse)')
    print(f"   fine > coarse at every plotted K: {all(r2['fine'][k] > r2['coarse'][k] for k in plotted)}; "
          f"lowest plotted value {min(min(r2[dt][k] for k in plotted) for dt in DTS):.4f}")

    c = np.load(DATA / 'fig3_shd_sample_dt10000us_K10_idx9.npz')
    f = np.load(DATA / 'fig3_shd_sample_dt1000us_K100_idx9.npz')
    tot_c = [float(c['img'][:, b * 10:(b + 1) * 10].sum()) for b in range(c['img'].shape[1] // 10)]
    tot_f = [float(f['img'][:, b * 100:(b + 1) * 100].sum()) for b in range(f['img'].shape[1] // 100)]
    n = min(len(tot_c), len(tot_f))
    shown = [i for i in range(n) if tot_c[i] >= 0.05 * max(tot_c)][-1] + 1
    print(f"   utterance label {int(c['label'])}: frames {c['img'].shape[1]} (10 ms) / "
          f"{f['img'].shape[1]} (1 ms); per-bin event totals equal at both framings: "
          f"{tot_c[:n] == tot_f[:n]}; bins drawn {shown}: {[int(x) for x in tot_c[:shown]]}")
    for dt in DTS:
        print(f'   {dt:6s}: audio frame / simulation step = {DT_US[dt] * 1e-6 / DT_VALUE[dt]:g}x; '
              f'one K = 10 ms bin = {round(K_DECLARED / DT_VALUE[dt])} steps = '
              f'{round(K_DECLARED / DT_VALUE[dt]) * DT_US[dt] / 1000:g} ms of audio')


def main():
    runs = load()
    sel = fig3_panels(runs)
    fig_s5(runs, sel)
    lr_checks(runs, sel)
    fig_s4(runs)


if __name__ == '__main__':
    main()
