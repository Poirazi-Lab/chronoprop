"""Statistics of the Fig. 6 and Supplementary Figs. 9-10 legends and text.

The unit of every test is the network (n = 10 per method): its score is the mean over
its chips (weight noise, tau mismatch PTP: 20), noise draws (membrane noise: 5) or its
single evaluation (quantization; tau mismatch HIL). Retained % divides that score by
the defect-free test accuracy of the same method and seed, as ``fig6.py`` plots.

1. Defect-free accuracy per method.
2. Every plotted point: retained % (mean and band SD over network x chip), absolute %.
3. Fig. 6 (HIL): tCP against BPTT and BPTT* per level, paired t over networks, Holm.
3b. Supplementary Fig. 10 (PTP): the same comparisons.
4. Fig. 6b at 30% device error: absolute and retained, BPTT* against tCP.
5. Supplementary Fig. 10a: BPTT* against tCP under membrane noise.
6. HIL against PTP per method and level.
7. Numbers quoted in the text (tCP unless noted).

    python paper/fig6/fig6_stats.py
"""
import glob
import math
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'fig2'))
import fig6
from _paths import data
from fig2_stats import holm, t_two_sided

SIM_DATA = data('fig6') / 'sim_data'
SEEDS = [1532, 2741, 3058, 4097, 5183, 6258, 7193, 7396, 8826, 9624]
METHODS = {'tCP': 'fig6_', 'BPTT': 'fig6_sg_', 'BPTT*': 'fig6_sgplus_'}
PANELS = {p['key']: p for p in fig6.PANELS}
LETTER = {p['key']: letter for p, letter in zip(fig6.PANELS, 'abcd')}
lv = fig6.level


def paired_t(a, b):
    """Mean of b - a over networks, t, degrees of freedom and two-sided p."""
    d = np.array([b[s] - a[s] for s in sorted(a)], float)
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    return float(d.mean()), float(t), len(d) - 1, t_two_sided(float(t), len(d) - 1)


def mean(d):
    return float(np.mean(list(d.values())))


def load():
    """Absolute and retained score per network, the per-chip retained scores fig6.py
    draws, the defect-free accuracy per network, and the raw table."""
    with open(HERE / 'fig6_data.pkl', 'rb') as f:
        table = pickle.load(f)
    absol, ret, drawn, clean = {}, {}, {}, {}
    for label in METHODS:
        drawn[label], clean[label] = fig6.retained(table[label])
        absol[label], ret[label] = {}, {}
        for key in PANELS:
            absol[label][key] = {route: {l: {s: float(np.mean(a)) for s, a in by_seed.items()}
                                         for l, by_seed in table[label][key][route].items()}
                                 for route in ('ptp', 'hil')}
            if key != 'quant':
                absol[label][key]['hil'][0.0] = dict(clean[label])
            ret[label][key] = {route: {l: {s: 100.0 * a / clean[label][s] for s, a in d.items()}
                                       for l, d in rd.items()}
                               for route, rd in absol[label][key].items()}
    return table, absol, ret, drawn, clean


def compare(ret, route, other, keys):
    rows = []
    for key in keys:
        for l in [lv(x) for x in PANELS[key]['levels']]:
            cp, ot = ret['tCP'][key][route][l], ret[other][key][route][l]
            rows.append((key, l, sum(cp[s] > ot[s] for s in SEEDS)) + paired_t(cp, ot))
    adj = holm([r[-1] for r in rows])
    print(f"   tCP vs {other}, panels {','.join(LETTER[k] for k in keys)}: "
          f'Holm across {len(rows)} levels')
    for (key, l, n_cp, diff, t, df, p), pa in zip(rows, adj):
        print(f'     ({LETTER[key]}) {l:6g}  tCP higher {n_cp:2d}/10  diff {diff:+7.2f}  '
              f't {t:7.2f}  df {df}  p {p:9.2e}  Holm {pa:9.2e}')
    print(f'     max Holm p = {adj.max():.2e}')


def main():
    table, absol, ret, drawn, clean = load()

    print('1. Defect-free accuracy, mean over 10 networks; s.d. ddof=0 / ddof=1')
    for label, d in clean.items():
        v = np.array(list(d.values()))
        print(f'   {label:6s} {v.mean():.4f}  s.d. {v.std():.2f} / {v.std(ddof=1):.2f}  n={len(v)}')

    print('\n2. Plotted points: retained % mean, band SD (network x chip, ddof=1), '
          'absolute %, n networks x evaluations per network')
    for route, name in (('hil', 'Fig. 6 (HIL)'), ('ptp', 'Supplementary Fig. 10 (PTP)')):
        print(f'   {name}')
        for key in PANELS:
            for label in METHODS:
                block = drawn[label][key][route]
                cells = []
                for l in sorted(block):
                    allv = np.concatenate([np.asarray(v) for v in block[l].values()])
                    nper = sorted({len(v) for v in block[l].values()})
                    cells.append(f'{l:g}: {allv.mean():.2f}±{allv.std(ddof=1):.2f} '
                                 f'({mean(absol[label][key][route][l]):.2f}; '
                                 f'{len(block[l])}x{nper[0] if len(nper) == 1 else nper})')
                print(f'   ({LETTER[key]}) {key:16s} {label:6s} ' + ' | '.join(cells))

    print('\n3. Fig. 6 (HIL), retained %, other - tCP, paired t over networks')
    compare(ret, 'hil', 'BPTT', ('mem_noise', 'noise', 'quant'))
    compare(ret, 'hil', 'BPTT', ('leak',))
    compare(ret, 'hil', 'BPTT*', ('mem_noise', 'noise', 'leak', 'quant'))

    print('\n3b. Supplementary Fig. 10 (PTP), retained %, other - tCP, paired t over networks')
    for other in ('BPTT', 'BPTT*'):
        compare(ret, 'ptp', other, ('mem_noise', 'noise', 'leak', 'quant'))

    print('\n4. Fig. 6b, 30% device error: absolute and retained, BPTT* vs tCP')
    for what, d in (('absolute', absol), ('retained', ret)):
        x, y = d['tCP']['noise']['hil'][0.3], d['BPTT*']['noise']['hil'][0.3]
        diff, t, df, p = paired_t(x, y)
        print(f'   {what:8s} tCP {mean(x):.2f}  BPTT* {mean(y):.2f}  '
              f'tCP higher {sum(x[s] > y[s] for s in SEEDS)}/10  BPTT*-tCP {diff:+.2f}  '
              f't {t:.2f}  p {p:.2e}')

    print('\n5. Supplementary Fig. 10a (PTP membrane), retained %, BPTT* - tCP, '
          'Holm across the 8 levels')
    rows = []
    for l in [lv(x) for x in PANELS['mem_noise']['levels']]:
        cp, sp = ret['tCP']['mem_noise']['ptp'][l], ret['BPTT*']['mem_noise']['ptp'][l]
        rows.append((l, sum(sp[s] > cp[s] for s in SEEDS), mean(cp), mean(sp),
                     mean(absol['tCP']['mem_noise']['ptp'][l]),
                     mean(absol['BPTT*']['mem_noise']['ptp'][l])) + paired_t(cp, sp))
    for (l, n_sp, mcp, msp, acp, asp, diff, t, df, p), pa in zip(rows, holm([r[-1] for r in rows])):
        print(f'   {l:5g}θ  tCP {mcp:6.2f} BPTT* {msp:6.2f} (abs {acp:.2f} / {asp:.2f})  '
              f'BPTT* higher {n_sp:2d}/10  diff {diff:+6.2f}  p {p:.2e}  Holm {pa:.2e}')

    print("\n6. HIL vs PTP, retained %, HIL - PTP, paired on seed; Holm across each "
          "method's levels (all four panels)")
    for label in METHODS:
        rows = []
        for key in PANELS:
            for l in [lv(x) for x in PANELS[key]['levels']]:
                h, q = ret[label][key]['hil'][l], ret[label][key]['ptp'][l]
                rows.append((key, l, 100.0 - mean(q), sum(h[s] > q[s] for s in SEEDS))
                            + paired_t(q, h))
        print(f'   {label}')
        for (key, l, loss, n, diff, t, df, p), pa in zip(rows, holm([r[-1] for r in rows])):
            print(f'     ({LETTER[key]}) {l:6g}  PTP loss {loss:6.2f}%  HIL>PTP {n:2d}/10  '
                  f'diff {diff:+7.2f}  p {p:9.2e}  Holm {pa:9.2e}')

    print('\n7. Numbers quoted in the text (tCP unless noted)')
    c0 = mean(clean['tCP'])
    A = absol['tCP']
    print('   HIL > PTP per network where PTP loses > 5 pp (absolute):')
    for key in PANELS:
        for l in [lv(x) for x in PANELS[key]['levels']]:
            q, h = A[key]['ptp'][l], A[key]['hil'][l]
            if c0 - mean(q) > 5:
                print(f'     ({LETTER[key]}) {l:g}: PTP drop {c0 - mean(q):.2f}, '
                      f'HIL>PTP {sum(h[s] > q[s] for s in SEEDS)}/10')
    ratios = []
    for l in [lv(x) for x in PANELS['noise']['levels']]:
        dp, dh = c0 - mean(A['noise']['ptp'][l]), c0 - mean(A['noise']['hil'][l])
        ratios.append(f'{l:g}: {dh:.2f}/{dp:.2f}={dh / dp:.2f}')
    print('   weight noise, HIL drop / PTP drop: ' + ', '.join(ratios))
    print(f"   membrane 3θ HIL drop {c0 - mean(A['mem_noise']['hil'][3.0]):.2f} pp")
    for route in ('hil', 'ptp'):
        tol = None
        for b in (8, 7, 6, 5, 4, 3, 2):
            if c0 - mean(A['quant'][route][float(b)]) > 1:
                break
            tol = b
        print(f'   quantization {route.upper()}: within 1 pp of clean down to {tol} bits')
    print('   band SD (absolute pp, network x chip, ddof=1), PTP / HIL and ratio:')
    chips = table['tCP']
    for key, levels in (('mem_noise', (0.75, 1.0, 1.5, 2.0, 2.5, 3.0)),
                        ('noise', (0.05, 0.07, 0.1, 0.15, 0.2, 0.3))):
        out = []
        for l in levels:
            sd = [np.concatenate([np.asarray(v) for v in chips[key][r][lv(l)].values()]).std(ddof=1)
                  for r in ('ptp', 'hil')]
            out.append(f'{l:g}: {sd[0]:.2f}/{sd[1]:.2f}={sd[0] / sd[1]:.1f}x')
        print(f'     {key}: ' + ', '.join(out))
    out = []
    for l in (5.0, 4.0, 3.0, 2.0):
        sdp, sdh = np.std(list(A['quant']['ptp'][l].values()), ddof=1), np.std(list(A['quant']['hil'][l].values()), ddof=1)
        out.append(f'{l:g}: {sdp:.2f}/{sdh:.2f}={sdp / sdh:.1f}x')
    print('     quant (no chip; SD over networks): ' + ', '.join(out))
    syn = {'in': 512 * 40, 'rec': 512 * 512 * 0.25, 'out': 20 * 512}
    print(f"   recurrent share of synapses: {syn['rec'] / sum(syn.values()):.3f} "
          f"(of {sum(syn.values()):.0f})")
    for arr in ('noise_in', 'noise_rec', 'noise_out'):
        d = chips[arr]['ptp']
        print(f'     PTP {arr:9s} ' + ' '.join(
            f'{l:g}:{np.mean(np.concatenate([np.asarray(v) for v in d[l].values()])):.2f}'
            for l in sorted(d)))
    print('   weight-noise selection inflation (20-chip eval - training record, '
          'per network), HIL mse:')
    for label, prefix in METHODS.items():
        deltas = []
        for f in glob.glob(str(SIM_DATA / f'{prefix}hil_wnoise/*/*/perturb_results.pkl')):
            with open(f, 'rb') as fh:
                r = pickle.load(fh)
            with open(Path(f).parent / 'results.pkl', 'rb') as fh:
                rec = pickle.load(fh)
            if rec['config'].get('WEIGHT_NOISE_MAPPING') != 'mse':
                continue
            va, te = np.asarray(rec['val_accuracies']), np.asarray(rec['test_accuracies'])
            deltas.append(np.mean(r[r['panel']][r['level']]) - te[int(va.argmax())])
        d = np.array(deltas)
        print(f'     {label:6s} n={len(d)}  median {np.median(d):+.2f}  range '
              f'{d.min():+.2f} .. {d.max():+.2f}  lower {np.sum(d < 0)}/{len(d)}')


if __name__ == '__main__':
    main()
