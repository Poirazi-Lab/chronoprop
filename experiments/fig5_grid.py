"""Fig 5: one hidden layer of plain LIF neurons with three techniques, on SHD.

The network of Figs 5 and 6: SHD's 700 channels summed in groups of five (140
inputs), receptive fields of 40 channels, dropout 0.025, channel jitter (sigma 4),
Adam with a cosine schedule (10 warm-up epochs, floor = learning rate / 10),
400 epochs at dt = 0.1 ms. Fig 5a varies the width and the recurrent connection
density; its best network (512 neurons, density 0.25) is the one Fig 6 tests.

Examples:
    # Fig 5's best network, the paper's 10 seeds (the paper's runs took 1.7 h each on
    # its cluster GPUs; BPTT 3.4 h, BPTT* 0.5 h)
    python experiments/fig5_grid.py --hidden 512 --density 0.25 --seeds paper
    # the whole SHD grid of Fig 5a
    python experiments/fig5_grid.py --hidden 128 256 512 --density 0 0.25 0.5 0.75 1 --seeds paper
    # Fig 6's controls: BPTT on the same network, and BPTT* (feedforward, dt = 1 ms)
    python experiments/fig5_grid.py --arm bptt bptt_star --seeds paper
    python experiments/summarize.py runs/fig5

Each run writes runs/fig5/<arm>_N<width>_rec<density>/seed<N>/results.pkl (the folder
ends in _lr<lr> with --lr) plus the
network at its best validation epoch (best.pt), and resumes if interrupted. The
channel jitter is drawn in the data-loading workers, so a run repeats the paper's run
for its seed only with the paper's 6 workers (the default). The network is built on
the training device, and a GPU draws different random numbers than a CPU, so a CPU
run of a seed starts from a different network than the paper's run of that seed.
"""
import argparse
import time
from pathlib import Path

import chronoprop as cp
from chronoprop import configs
from chronoprop.data import ChannelJitter, load_shd

from _common import device_from_arg, save_results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', nargs='+', default=['chronoprop'], choices=list(configs.TECHNIQUES_ARMS))
    ap.add_argument('--hidden', nargs='+', type=int, default=[None],
                    help="hidden widths (default: the arm's, 512)")
    ap.add_argument('--density', nargs='+', type=float, default=[None],
                    help="recurrent connection densities (default: the arm's)")
    ap.add_argument('--seeds', nargs='+', default=['paper'], help="'paper' = the paper's 10 seeds")
    ap.add_argument('--epochs', default='paper', help="'paper' = 400, or a number")
    ap.add_argument('--lr', type=float, default=None,
                    help="override the arm's learning rate (the floor follows as lr / 10)")
    ap.add_argument('--data', default='data/SHD')
    ap.add_argument('--out', default='runs/fig5')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--eager', action='store_true',
                    help='run uncompiled (the paper compiled every network with TorchScript)')
    a = ap.parse_args()
    lr_tag = f'_lr{a.lr:g}' if a.lr is not None else ''

    device = device_from_arg(a.device)
    R = configs.TECHNIQUES
    seeds = R['seeds'] if a.seeds == ['paper'] else [int(s) for s in a.seeds]
    epochs = R['epochs'] if a.epochs == 'paper' else int(a.epochs)

    for arm in a.arm:
        ts = configs.TIMESTEPS[configs.TECHNIQUES_ARMS[arm]['timestep']]
        train, val, test = load_shd(a.data, dt_us=ts['dt_us'], pool=R['input_pool_size'])
        train = ChannelJitter(train, R['channel_jitter'])
        for hidden in a.hidden:
            for density in a.density:
                for seed in seeds:
                    cp.set_seed(seed)
                    net, info = configs.build_techniques_network(arm, device, num_hidden=hidden,
                                                             recurrent_prob=density)
                    run = (Path(a.out) / (f"{arm}_N{info['num_hidden']}_rec{info['recurrent_prob']:g}" + lr_tag)
                           / f'seed{seed}')
                    if (run / 'results.pkl').exists():
                        print(f'done already: {run}')
                        continue
                    if not a.eager:
                        net = cp.jit(net)
                    lr = a.lr if a.lr is not None else info['lr']
                    print(f"\n== {run}  ({info['method']}, dt {info['dt']:g} s, lr {lr:g}, "
                          f"{epochs} epochs, {device})")
                    t0 = time.time()
                    res = cp.train.train(
                        net, train, test, val_data=val, batch_size=R['batch_size'],
                        epochs=epochs, lr=lr, device=device, window_steps=info['window_steps'],
                        recurrent=True, lr_schedule=R['lr_schedule'],
                        warmup_epochs=R['warmup_epochs'], lr_min=configs.cosine_floor(lr),
                        num_workers=a.workers, pin_memory=device.type == 'cuda',
                        checkpoint_path=str(run / 'best.pt'), resume_path=str(run / 'resume.pt'))
                    acc, ep = cp.train.test_at_best_val(res)
                    print(f'test accuracy at best validation epoch ({ep + 1}): {acc:.2f}%  '
                          f'[{(time.time() - t0) / 3600:.2f} h]')
                    n_params = (R['rf_connections'] * info['num_hidden']
                                + round(info['recurrent_prob'] * info['num_hidden'] ** 2)
                                + R['num_outputs'] * info['num_hidden'])
                    config = {**R, 'figure': 'fig5', 'dataset': 'shd', 'arm': arm,
                              'method': info['method'], 'timestep': info['timestep'],
                              'num_hidden': info['num_hidden'],
                              'recurrent_prob': info['recurrent_prob'], 'seed': seed, 'lr': lr,
                              'lr_min': configs.cosine_floor(lr), 'epochs': epochs, 'dt': info['dt'],
                              'window_steps': info['window_steps']}
                    save_results(run / 'results.pkl', res, config, n_params)


if __name__ == '__main__':
    main()
