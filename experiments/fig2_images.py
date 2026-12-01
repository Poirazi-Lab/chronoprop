"""Fig 2: ChronoProp vs BPTT on MNIST and Fashion-MNIST, on your own GPU.

Each image is shown for 50 ms as Bernoulli spike trains (200 Hz for a white pixel) to
one hidden layer of 128 LIF neurons and a non-spiking readout. ChronoProp uses a
single time window spanning the whole image. Settings are the paper's: Adam, batch
256, 120 epochs, a stratified 20% of the training set for validation, the paper's 10
seeds, the learning rate the paper selected on validation for each condition, and
BPTT with its readout driven through the synapse (surrogate steepness 8).

Examples:
    # one seed, both methods, the three timesteps
    python experiments/fig2_images.py --dataset mnist --timestep 1.0 0.5 0.1 --seeds 42
    # the whole of Fig 2b
    python experiments/fig2_images.py --dataset mnist fmnist --timestep 1.0 0.5 0.1 --seeds paper
    python experiments/summarize.py runs/fig2

Each run writes runs/fig2/<condition>/<method>/seed<N>/results.pkl (with the seconds
per epoch and, on a GPU, the peak memory) and resumes from its last finished epoch if
interrupted. With --lr, the method folder is <method>_lr<lr>.
"""
import argparse
import time
from pathlib import Path

import chronoprop as cp
from chronoprop import configs
from chronoprop.data import load_images

from _common import device_from_arg, save_results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', nargs='+', default=['mnist'], choices=['mnist', 'fmnist'])
    ap.add_argument('--timestep', nargs='+', default=['1.0', '0.1'], choices=['1.0', '0.5', '0.1'],
                    help='simulation timestep in ms')
    ap.add_argument('--methods', nargs='+', default=['chronoprop', 'bptt'], choices=['chronoprop', 'bptt'])
    ap.add_argument('--seeds', nargs='+', default=['paper'], help="'paper' = the paper's 10 seeds")
    ap.add_argument('--epochs', default='paper', help="'paper' = 120, or a number")
    ap.add_argument('--lr', type=float, default=None, help='override the selected learning rate')
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default='runs/fig2')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--eager', action='store_true',
                    help='run uncompiled (the paper compiled every network with TorchScript)')
    a = ap.parse_args()
    lr_tag = f'_lr{a.lr:g}' if a.lr is not None else ''

    device = device_from_arg(a.device)
    seeds = configs.FIG2['seeds'] if a.seeds == ['paper'] else [int(s) for s in a.seeds]
    epochs = configs.FIG2['epochs'] if a.epochs == 'paper' else int(a.epochs)

    for ds in a.dataset:
        train, val, test = load_images(ds, a.data)
        for ts in a.timestep:
            for method in a.methods:
                for seed in seeds:
                    run = Path(a.out) / f'{ds}_{ts}ms' / (method + lr_tag) / f'seed{seed}'
                    if (run / 'results.pkl').exists():
                        print(f'done already: {run}')
                        continue
                    cp.set_seed(seed)
                    net, info = configs.build_fig2_network(method, ts, device, ds)
                    if not a.eager:
                        net = cp.jit(net)
                    lr = a.lr if a.lr is not None else info['lr']
                    print(f'\n== {run}  ({info["steps"]} steps per image, lr {lr:g}, {epochs} epochs, {device})')
                    t0 = time.time()
                    res = cp.train.train(
                        net, train, test, val_data=val, batch_size=configs.FIG2['batch_size'],
                        epochs=epochs, lr=lr, device=device, num_workers=a.workers,
                        pin_memory=device.type == 'cuda', resume_path=str(run / 'resume.pt'))
                    acc, ep = cp.train.test_at_best_val(res)
                    print(f'test accuracy at best validation epoch ({ep + 1}): {acc:.2f}%  '
                          f'[{(time.time() - t0) / 3600:.2f} h]')
                    config = {'figure': 'fig2', 'dataset': ds, 'arch': 'ff', 'timestep': ts,
                              'method': method, 'seed': seed, 'lr': lr, 'epochs': epochs,
                              'steps': info['steps'], 'dt': info['dt'],
                              'batch_size': configs.FIG2['batch_size']}
                    extra = {'fi_fit': {k: v for k, v in info['fi'].items()
                                        if k not in ('currents', 'counts')}} if 'fi' in info else None
                    save_results(run / 'results.pkl', res, config,
                                 sum(p.numel() for p in net.parameters()), extra)


if __name__ == '__main__':
    main()
