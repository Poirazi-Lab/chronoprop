"""The runs of Supplementary Fig. 7 (two-compartment neurons on addSHD).

``load()`` returns {(method, arch, timestep): {learning rate: {seed: run}}}, each run
with its validation and test accuracy at the epoch of best validation accuracy. Run as
a script, it prints every cell and marks the learning rate with the highest mean
validation accuracy.

    python paper/fig4_s7/aggregate.py
"""
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import data

SEEDS = {1234, 5678, 9876, 4321, 3197, 6543, 2109, 8765, 4567, 3214}
TIMESTEP = {1e-3: 'coarse', 1e-4: 'fine'}


def load():
    cells = defaultdict(lambda: defaultdict(dict))
    for path in sorted(data('fig4_s7').glob('sim_data/dendk10_final_*/*/*/results.pkl')):
        with open(path, 'rb') as f:
            r = pickle.load(f)
        c = r['config']
        val = np.asarray(r['val_accuracies'])
        ep = int(val.argmax())
        key = (c['METHOD'], c['ARCH'], TIMESTEP[float(c['DT'])])
        cells[key][float(c['LR'])][int(c['SEED'])] = dict(
            val=float(val[ep]), test=float(np.asarray(r['test_accuracies'])[ep]), ep=ep + 1)
    return cells


def best_lr(rungs):
    """The learning rate with the highest mean validation accuracy."""
    return max(rungs, key=lambda lr: np.mean([x['val'] for x in rungs[lr].values()]))


def main():
    cells = load()
    print('| method | arch | dt | LR | n | val | test |')
    print('|:--|:--|:--|--:|--:|--:|--:|')
    for key in sorted(cells):
        pick = best_lr(cells[key])
        for lr in sorted(cells[key]):
            runs = cells[key][lr].values()
            test = [x['test'] for x in runs]
            print(f"| {key[0]} | {key[1]} | {key[2]} | {lr:g}{' ◀' if lr == pick else ''} | "
                  f"{len(test)} | {np.mean([x['val'] for x in runs]):.2f} | "
                  f'{np.mean(test):.2f} ± {np.std(test, ddof=1):.2f} |')


if __name__ == '__main__':
    main()
