"""Fig. 5's scaling grid as one table, written to ``fig5_data.pkl``.

Every network of the grid uses the techniques of Fig. 5; the grid crosses the hidden
size N, the recurrent density REC, the learning rate and 10 seeds. For each (N, REC)
cell the table holds the parameter count, the learning rate with the highest mean
validation accuracy, and there the mean and SD (ddof = 1) of the test accuracy at
each run's best validation epoch: ``{dataset: {(N, REC): dict(params, lr, test, val,
ep, n)}}``. SSC's N = 2048 row joins 15 runs of a pilot with the same settings.

    python paper/fig5/aggregate.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _paths import data

DATA = data('fig5') / 'sim_data'
DATASETS = {'SHD': ['fig5_final_shd_fine'],
            'SSC': ['fig5_final_ssc_fine', 'fig5_final_ssc_n2048', 'fig5_ssc_pilot2048']}


def load(folders):
    """{(N, REC, LR): {seed: run}}."""
    cells = {}
    for folder in folders:
        for f in sorted((DATA / folder).glob('*/*/results.pkl')):
            with open(f, 'rb') as fh:
                r = pickle.load(fh)
            c = r['config']
            va = np.asarray(r['val_accuracies'])
            iv = int(va.argmax())
            key = (int(c['NUM_HIDDEN']), float(c['RECURRENCY']), float(c['LR']))
            cells.setdefault(key, {})[int(c['SEED'])] = dict(
                val=float(va[iv]), test=float(r['test_accuracies'][iv]), ep=iv + 1,
                params=int(r['total_params']))
    return cells


def summarize(cells):
    out = {}
    for N, rec in sorted({(n, r) for n, r, _ in cells}):
        rungs = sorted(lr for n, r, lr in cells if (n, r) == (N, rec))
        lr = max(rungs, key=lambda lr: np.mean([x['val'] for x in cells[(N, rec, lr)].values()]))
        runs = cells[(N, rec, lr)]
        stat = lambda k: (float(np.mean([x[k] for x in runs.values()])),
                          float(np.std([x[k] for x in runs.values()], ddof=1)))
        out[(N, rec)] = dict(params=next(iter(runs.values()))['params'], lr=lr,
                             test=stat('test'), val=stat('val'),
                             ep=float(np.median([x['ep'] for x in runs.values()])), n=len(runs))
    return out


def main():
    table = {ds: summarize(load(folders)) for ds, folders in DATASETS.items()}
    for ds, cells in table.items():
        print(f'\n{ds}: {len(cells)} cells')
        print('| N | REC | params | LR | val | test | median ep | n |')
        print('|--:|--:|--:|--:|--:|--:|--:|--:|')
        for (N, rec), x in sorted(cells.items(), key=lambda kv: -kv[1]['test'][0]):
            print(f"| {N} | {rec:g} | {x['params']:,} | {x['lr']:g} | "
                  f"{x['val'][0]:.2f} ± {x['val'][1]:.2f} | {x['test'][0]:.2f} ± {x['test'][1]:.2f} | "
                  f"{x['ep']:.0f} | {x['n']} |")
    with open(HERE / 'fig5_data.pkl', 'wb') as f:
        pickle.dump(table, f)
    print(f"\nwrote {HERE / 'fig5_data.pkl'}")


if __name__ == '__main__':
    main()
