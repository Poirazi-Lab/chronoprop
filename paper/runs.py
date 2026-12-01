"""The runs of Figs. 3 and 4 as a table: one record per run.

Each record holds the run's block, architecture, hidden size, learning rate, time
window, seed and method, and its validation and test accuracy at the epoch of best
validation accuracy.
"""
import pickle
from collections import defaultdict

import numpy as np


def blocks(prefix):
    return sorted(f'{prefix}_{ds}_{m}_{dt}' for ds in ('shd', 'ssc') for m in ('rp', 'sg')
                  for dt in ('coarse', 'fine'))


def load_run(path, block):
    with open(path, 'rb') as f:
        r = pickle.load(f)
    c = r['config']
    val = np.asarray(r['val_accuracies'])
    test = np.asarray(r['test_accuracies'])
    ep = int(np.argmax(val))
    return dict(block=block, arch=c['ARCH'], n=int(c['NUM_HIDDEN']), lr=float(c['LR']),
                k=float(c['K_DURATION']), seed=int(c['SEED']), method=c['METHOD'],
                val=float(val[ep]), test=float(test[ep]), best_ep=ep, epochs=len(val))


def collect(root, prefix):
    return [load_run(path, block) for block in blocks(prefix)
            for path in (root / block).glob('*/*/results.pkl')]


def summary(records):
    """Per block and architecture: the learning rate with the highest mean validation
    accuracy, and the test accuracy there."""
    cells = defaultdict(lambda: defaultdict(list))
    for r in records:
        cells[(r['block'], r['arch'])][r['lr']].append(r)
    print(f"{'block':30s} {'arch':4s} {'lr':>8s} {'n':>3s} {'test mean ± SD':>15s}")
    for (block, arch), by_lr in sorted(cells.items()):
        lr = max(by_lr, key=lambda lr: np.mean([r['val'] for r in by_lr[lr]]))
        test = [r['test'] for r in by_lr[lr]]
        print(f'{block:30s} {arch:4s} {lr:8.1e} {len(test):3d} '
              f'{np.mean(test):7.2f} ± {np.std(test, ddof=1):.2f}')


def aggregate(root, prefix, out):
    records = collect(root, prefix)
    summary(records)
    with open(out, 'wb') as f:
        pickle.dump(records, f)
    print(f'wrote {len(records)} records to {out}')
