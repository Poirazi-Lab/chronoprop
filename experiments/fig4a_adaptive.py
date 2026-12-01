"""Fig 4: temporal ChronoProp (tCP) vs BPTT on SHD with adaptive neurons, on your own GPU.

The Fig 3 experiment with one change: the hidden neurons adapt (every spike adds
2.0 to an adaptation current that decays with 150 ms), and ChronoProp's proxy is
fitted to the neuron's FI plane (current x adaptation) instead of its FI curve.
Every other setting is Fig 3's: 256 feedforward or 200 recurrent units, 10 ms
windows, Adam, batch 128, 400 epochs, the paper's 10 seeds, and the learning rate
the paper selected on validation for each condition. A run takes a little longer
than its Fig 3 twin (the neuron has one more state).

Examples:
    # one seed of the flagship condition, both methods
    python experiments/fig4a_adaptive.py --arch rec --timestep fine --seeds 1234
    # all four conditions, the paper's 10 seeds
    python experiments/fig4a_adaptive.py --arch ff rec --timestep coarse fine --seeds paper
    # a quick look: 5 epochs
    python experiments/fig4a_adaptive.py --epochs 5 --seeds 1234
    python experiments/summarize.py runs/fig4

Each run writes runs/fig4/<condition>/<method>/seed<N>/results.pkl and resumes
from its last finished epoch if interrupted. With --lr, the method folder is
<method>_lr<lr>.
"""
import argparse
import time
from pathlib import Path

import chronoprop as cp
from chronoprop import configs
from chronoprop.data import load_shd

from _common import device_from_arg, save_results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arch', nargs='+', default=['rec'], choices=['ff', 'rec'])
    ap.add_argument('--timestep', nargs='+', default=['fine'], choices=['coarse', 'fine'])
    ap.add_argument('--methods', nargs='+', default=['chronoprop', 'bptt'], choices=['chronoprop', 'bptt'])
    ap.add_argument('--seeds', nargs='+', default=['paper'], help="'paper' = the paper's 10 seeds")
    ap.add_argument('--epochs', default='paper', help="'paper' = 400, or a number")
    ap.add_argument('--lr', type=float, default=None, help='override the selected learning rate')
    ap.add_argument('--data', default='data/SHD')
    ap.add_argument('--out', default='runs/fig4')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--eager', action='store_true',
                    help='run uncompiled (the paper compiled every network with TorchScript)')
    a = ap.parse_args()
    lr_tag = f'_lr{a.lr:g}' if a.lr is not None else ''

    device = device_from_arg(a.device)
    seeds = configs.FIG4['seeds'] if a.seeds == ['paper'] else [int(s) for s in a.seeds]
    epochs = configs.FIG4['epochs']['shd'] if a.epochs == 'paper' else int(a.epochs)

    for ts in a.timestep:
        train, val, test = load_shd(a.data, dt_us=configs.TIMESTEPS[ts]['dt_us'])
        for arch in a.arch:
            for method in a.methods:
                for seed in seeds:
                    run = Path(a.out) / f'shd_{arch}_{ts}' / (method + lr_tag) / f'seed{seed}'
                    if (run / 'results.pkl').exists():
                        print(f'done already: {run}')
                        continue
                    cp.set_seed(seed)
                    net, info = configs.build_fig4_network(arch, method, ts, device)
                    if not a.eager:
                        net = cp.jit(net)
                    lr = a.lr if a.lr is not None else info['lr']
                    print(f'\n== {run}  (hidden {info["hidden"]}, lr {lr:g}, {epochs} epochs, {device})')
                    t0 = time.time()
                    res = cp.train.train(
                        net, train, test, val_data=val, batch_size=configs.FIG4['batch_size'],
                        epochs=epochs, lr=lr, device=device,
                        window_steps=info['window_steps'] if method == 'chronoprop' else 1,
                        recurrent=(arch == 'rec'), num_workers=a.workers,
                        pin_memory=device.type == 'cuda', resume_path=str(run / 'resume.pt'))
                    acc, ep = cp.train.test_at_best_val(res)
                    print(f'test accuracy at best validation epoch ({ep + 1}): {acc:.2f}%  '
                          f'[{(time.time() - t0) / 3600:.2f} h]')
                    config = {'figure': 'fig4', 'dataset': 'shd', 'arch': arch, 'timestep': ts,
                              'method': method, 'seed': seed, 'lr': lr, 'epochs': epochs,
                              'hidden': info['hidden'], 'window_steps': info['window_steps'],
                              'dt': info['dt'], 'batch_size': configs.FIG4['batch_size']}
                    extra = {'fi_fit': {k: v for k, v in info['fi'].items()
                                        if k not in ('currents', 'w_levels', 'counts')}} if 'fi' in info else None
                    save_results(run / 'results.pkl', res, config,
                                 sum(p.numel() for p in net.parameters()), extra)


if __name__ == '__main__':
    main()
