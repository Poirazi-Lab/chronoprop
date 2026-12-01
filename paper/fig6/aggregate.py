"""Fig. 6's evaluations as one table, written to ``fig6_data.pkl``.

For each method (tCP, BPTT, BPTT*), defect and route, the test accuracy (%) of every
network (seed) on every simulated chip: ``{method: {defect: {route: {level: {seed:
[accuracy per chip]}}}}}``.

- PTP (post-training perturbation): the defect-free network of each seed, evaluated
  on fresh chips at every level of every defect (``*_base_shd``).
- HIL (hardware in the loop), membrane and weight noise: the network trained with the
  defect at one level, evaluated on fresh chips at that level.
- HIL, quantization and tau mismatch: these defects are deterministic for a trained
  network (a fixed grid; the chip it trained on), so the score is the test accuracy
  of the training run at its best validation epoch.

The membrane-noise networks shown are those trained with the FI curve of a noise-free
neuron, the weight-noise ones those whose full scale minimises the mapping error
(``mse``); the archive also holds the alternatives.

    python paper/fig6/aggregate.py
"""
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _paths import data

SIM_DATA = data('fig6') / 'sim_data'
METHODS = {'tCP': 'fig6_', 'BPTT': 'fig6_sg_', 'BPTT*': 'fig6_sgplus_'}
PTP_DEFECTS = ('mem_noise', 'noise', 'leak', 'quant', 'noise_in', 'noise_rec', 'noise_out')
RECORDED = {'leak': ('hil_leak', 'LEAK_CV'), 'quant': ('hil_quant', 'TRAIN_QUANT_BITS')}


def level(x):
    return round(float(x), 6)


def evaluations(block):
    for path in sorted((SIM_DATA / block).rglob('perturb_results.pkl')):
        with open(path, 'rb') as f:
            yield pickle.load(f)


def method_table(prefix):
    table = defaultdict(lambda: {'ptp': defaultdict(dict), 'hil': defaultdict(dict)})
    for r in evaluations(f'{prefix}base_shd'):
        for defect in PTP_DEFECTS:
            for lv, accs in r.get(defect, {}).items():
                if accs:
                    table[defect]['ptp'][level(lv)][r['config']['SEED']] = list(accs)
    for block, defect, keep in (('hil_mem', 'mem_noise', lambda c: c['FI_NOISE_AWARE'] == 0),
                                ('hil_wnoise', 'noise',
                                 lambda c: c['WEIGHT_NOISE_MAPPING'] == 'mse')):
        for r in evaluations(prefix + block):
            accs = r[r['panel']].get(r['level'])
            if keep(r['config']) and accs:
                table[defect]['hil'][level(r['level'])][r['config']['SEED']] = list(accs)
    for defect, (block, key) in RECORDED.items():
        for path in sorted((SIM_DATA / f'{prefix}{block}').glob('*/*/results.pkl')):
            with open(path, 'rb') as f:
                r = pickle.load(f)
            va = np.asarray(r['val_accuracies'])
            test = float(np.asarray(r['test_accuracies'])[int(va.argmax())])
            table[defect]['hil'][level(r['config'][key])][r['config']['SEED']] = [test]
    return {d: {route: {lv: dict(by_seed) for lv, by_seed in levels.items()}
                for route, levels in routes.items()} for d, routes in table.items()}


def main():
    table = {method: method_table(prefix) for method, prefix in METHODS.items()}
    for method, t in table.items():
        clean = np.mean([np.mean(a) for a in t['noise']['ptp'][0.0].values()])
        print(f'{method}: defect-free test accuracy {clean:.2f}% over '
              f"{len(t['noise']['ptp'][0.0])} networks")
    with open(HERE / 'fig6_data.pkl', 'wb') as f:
        pickle.dump(table, f)
    print(f"wrote {HERE / 'fig6_data.pkl'}")


if __name__ == '__main__':
    main()
