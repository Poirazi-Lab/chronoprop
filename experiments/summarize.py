"""Summarize experiment runs as the paper does: test accuracy at the epoch of best
validation accuracy, mean +/- SD (n - 1) over seeds, next to the paper's value.
Each learning rate gets its own row, with the seed mean of each run's peak validation
accuracy, by which the paper selected the learning rate of every condition.

    python experiments/summarize.py runs/fig2
    python experiments/summarize.py runs/fig3
    python experiments/summarize.py runs/fig4
    python experiments/summarize.py runs/fig4b
    python experiments/summarize.py runs/fig5
    python experiments/summarize.py runs/fig6
"""
import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from chronoprop import configs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    root = Path(ap.parse_args().root)
    cells = defaultdict(list)
    for f in sorted(root.rglob('results.pkl')):
        r = pickle.load(open(f, 'rb'))
        c = r['config']
        va = np.asarray(r['val_accuracies'])
        best = int(np.argmax(va))
        arch = c.get('arch') or f"{c['arm']}/N{c['num_hidden']}/rec{c['recurrent_prob']:g}"
        if 'defect' in c:
            arch += f"/{c['defect']} {c['level']:g}"
        key = (c['figure'], c.get('dataset'), arch, c.get('timestep'), c['method'], c['lr'])
        cells[key].append((c['seed'], float(r['test_accuracies'][best]), best + 1, len(va),
                           float(va[best])))
    print(f"{'condition':44s} {'n':>3s} {'test @ best val':>18s} {'peak val':>8s}   paper")
    for key, runs in sorted(cells.items()):
        fig, ds, arch, ts, method, lr = key
        acc = np.array([r[1] for r in runs])
        sd = acc.std(ddof=1) if len(acc) > 1 else float('nan')
        paper = ''
        if fig == 'fig2':
            ref = configs.fig2_cell(ds, ts, method)
            paper = f"{ref['mean']:.2f} +/- {ref['sd']:.2f} (n={len(ref['seeds'])}, lr {ref['lr']:g})"
        elif fig == 'fig3':
            ref = configs.fig3_cell(arch, ts, method, ds)
            paper = f"{ref['mean']:.2f} +/- {ref['sd']:.2f} (n={len(ref['seeds'])}, lr {ref['lr']:g})"
        elif fig == 'fig4':
            ref = configs.fig4_cell(arch, ts, method)
            paper = f"{ref['mean']:.2f} +/- {ref['sd']:.2f} (n={len(ref['seeds'])}, lr {ref['lr']:g})"
        elif fig == 'fig4b':
            ref = configs.fig4b_cell(arch, ts, method)
            paper = f"{ref['mean']:.2f} +/- {ref['sd']:.2f} (n={len(ref['seeds'])}, lr {ref['lr']:g})"
        elif fig == 'fig5' and arch.startswith('chronoprop/'):
            _, n, rec = arch.split('/')
            ref = configs.reference('fig5')['cells'].get(f'{ds}/{n[1:]}/{float(rec[3:])}')
            if ref:
                paper = f"{ref['mean']:.2f} +/- {ref['sd']:.2f} (n={len(ref['seeds'])}, lr {ref['lr']:g})"
        epochs = {r[3] for r in runs}
        name = f"{ds}/{arch}/{ts}/{method} lr {lr:g} ({'/'.join(map(str, sorted(epochs)))} ep)"
        val = np.mean([r[4] for r in runs])
        print(f'{name:44s} {len(acc):3d} {acc.mean():8.2f} +/- {sd:5.2f} {val:8.2f}   {paper}')


if __name__ == '__main__':
    main()
