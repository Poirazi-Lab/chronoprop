"""Fig 6: hardware defects, for the network of Fig 5 and its two BPTT controls.

Two modes:

  train  hardware-in-the-loop (HIL): train a network with one defect at one level
         and test it at that defect (as the paper did: membrane and weight noise
         are re-tested on fresh draws, quantization on its grid, tau mismatch on
         the chip it trained on).
  ptp    post-training perturbation: test defect-free networks (the released ones,
         or your own --checkpoint files) at every level of Fig 6's grids.

Defects and levels (Fig 6's grids):
  membrane_noise  sigma_Vinf / threshold   0.3 0.5 0.75 1 1.5 2 2.5 3
  weight_noise    fraction of full scale   0.03 0.05 0.07 0.1 0.15 0.2 0.3
  weight_bits     bits                     2 3 4 5 6 7 8
  tau_mismatch    CV of tau                0.025 0.05 0.1 0.15 0.2 0.25 0.3

Examples:
    # HIL: ChronoProp with 10% weight noise, the paper's 10 seeds, 400 epochs
    python experiments/fig6_defects.py train --arm chronoprop --defect weight_noise --level 0.1 --seeds paper
    # PTP: the released defect-free networks on the membrane-noise grid, 5 draws each (the paper's)
    python experiments/fig6_defects.py ptp --arm chronoprop bptt bptt_star --defect membrane_noise

Training runs write runs/fig6/<arm>_<defect>_<level>/seed<N>/results.pkl (+ best.pt)
and resume if interrupted; ptp writes runs/fig6/ptp_<arm>_<defect>.json with the
accuracy of every network, level and chip and the retained accuracy.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import chronoprop as cp
from chronoprop import configs
from chronoprop import defects as D
from chronoprop.data import ChannelJitter, PadToWindow, load_shd

from _common import device_from_arg, save_results

GRIDS = {'membrane_noise': [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0],
         'weight_noise': [0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30],
         'weight_bits': [2, 3, 4, 5, 6, 7, 8],
         'tau_mismatch': [0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]}
RANDOM = ('membrane_noise', 'weight_noise', 'tau_mismatch')


def evaluate_at(net, defect, level, loader, device, r, trained_with=None):
    """One test pass at a defect; ``r`` picks the chip or noise draw.
    ``trained_with`` = the Defects a HIL network trained with (it is deployed with
    the weight range it trained under and on its own tau-mismatch chip)."""
    torch.manual_seed(r)
    if trained_with is not None:
        ctx = trained_with.evaluation(net, device)
    elif defect == 'membrane_noise':
        tau = float(net.tau_mem_hidden_values.flatten()[0])
        ctx = D.MembraneNoise(net, D.membrane_noise_step_sigma(level, tau, net.dt))
    elif defect == 'weight_noise':
        ctx = D.WeightNoise(net, level)
    elif defect == 'weight_bits':
        ctx = D.WeightQuantization(net, int(level))
    else:
        ctx = D.tau_mismatch(net, level, seed=500_000 + r, dt=net.dt)
    with torch.no_grad(), ctx:
        return cp.train.evaluate(net, loader, device)[1]


def train(a, device, seeds, epochs):
    R = configs.TECHNIQUES
    for arm in a.arm:
        ts = configs.TIMESTEPS[configs.TECHNIQUES_ARMS[arm]['timestep']]
        tr, va, te = load_shd(a.data, dt_us=ts['dt_us'], pool=R['input_pool_size'])
        tr = ChannelJitter(tr, R['channel_jitter'])
        for level in a.level:
            defects = D.Defects(**{a.defect: int(level) if a.defect == 'weight_bits' else level})
            for seed in seeds:
                run = Path(a.out) / f'{arm}_{a.defect}_{level:g}' / f'seed{seed}'
                if (run / 'results.pkl').exists():
                    print(f'done already: {run}')
                    continue
                cp.set_seed(seed)
                net, info = configs.build_techniques_network(arm, device, defects=defects, chip_seed=seed)
                if not a.eager:
                    net = cp.jit(net)
                lr = info['lr']
                print(f'\n== {run}  ({defects}, lr {lr:g}, {epochs} epochs, {device})')
                t0 = time.time()
                res = cp.train.train(
                    net, tr, te, val_data=va, batch_size=R['batch_size'], epochs=epochs, lr=lr,
                    device=device, window_steps=info['window_steps'], recurrent=True,
                    lr_schedule=R['lr_schedule'], warmup_epochs=R['warmup_epochs'],
                    lr_min=configs.cosine_floor(lr), num_workers=a.workers, pin_memory=device.type == 'cuda',
                    defects=defects, checkpoint_path=str(run / 'best.pt'),
                    resume_path=str(run / 'resume.pt'))
                # Re-test the selected network as the paper did.
                cp.pretrained.load_checkpoint(run / 'best.pt', net, device)
                loader = DataLoader(te, batch_size=128, collate_fn=PadToWindow(info['window_steps']))
                draws = a.chips if a.defect in ('membrane_noise', 'weight_noise') else 1
                retest = [evaluate_at(net, a.defect, level, loader, device, 1000 + r, defects)
                          for r in range(draws)]
                print(f'test accuracy at the defect: {np.mean(retest):.2f}% over {draws} draw(s) '
                      f'[{(time.time() - t0) / 3600:.2f} h]')
                config = {**R, 'figure': 'fig6', 'dataset': 'shd', 'arm': arm,
                          'method': info['method'], 'timestep': info['timestep'],
                          'num_hidden': info['num_hidden'], 'recurrent_prob': info['recurrent_prob'],
                          'seed': seed, 'lr': lr, 'lr_min': configs.cosine_floor(lr), 'epochs': epochs,
                          'dt': info['dt'], 'defect': a.defect, 'level': level}
                n_params = (R['rf_connections'] * info['num_hidden']
                            + round(info['recurrent_prob'] * info['num_hidden'] ** 2)
                            + R['num_outputs'] * info['num_hidden'])
                save_results(run / 'results.pkl', res, config, n_params, {'retest': retest})


def ptp(a, device, seeds):
    levels = a.level if a.level else GRIDS[a.defect]
    for arm in a.arm:
        ts = configs.TIMESTEPS[configs.TECHNIQUES_ARMS[arm]['timestep']]
        test = cp.data.SHD(a.data, train=False, dt_us=ts['dt_us'], pool=configs.TECHNIQUES['input_pool_size'])
        K = cp.fi.window_steps(configs.WINDOW, ts['dt'])
        loader = DataLoader(test, batch_size=128, collate_fn=PadToWindow(K))
        out = {'arm': arm, 'defect': a.defect, 'levels': levels, 'networks': {}}
        for seed in seeds:
            if a.checkpoint:
                net, _ = configs.build_techniques_network(arm, device)
                cp.pretrained.load_checkpoint(a.checkpoint.format(seed=seed), net, device)
                net.eval()
            else:
                net, _ = cp.pretrained.load_network(arm, seed, device)
            clean = cp.train.evaluate(net, loader, device)[1]
            accs = {}
            for level in levels:
                draws = a.chips if a.defect in RANDOM else 1
                accs[str(level)] = [evaluate_at(net, a.defect, level, loader, device, r)
                                    for r in range(draws)]
            out['networks'][str(seed)] = {'clean': clean, 'accuracy': accs,
                                          'retained': {k: 100 * float(np.mean(v)) / clean
                                                       for k, v in accs.items()}}
            print(f'{arm} seed {seed}: clean {clean:.2f}% | retained ' + ', '.join(
                f'{k}: {v:.1f}%' for k, v in out['networks'][str(seed)]['retained'].items()))
        path = Path(a.out) / f'ptp_{arm}_{a.defect}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1))
        print(f'-> {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['train', 'ptp'])
    ap.add_argument('--arm', nargs='+', default=['chronoprop'], choices=list(configs.TECHNIQUES_ARMS))
    ap.add_argument('--defect', required=True, choices=list(GRIDS))
    ap.add_argument('--level', nargs='+', type=float, default=None,
                    help='defect level(s); ptp defaults to the whole grid of Fig 6')
    ap.add_argument('--seeds', nargs='+', default=['paper'], help="'paper' = the paper's 10 seeds")
    ap.add_argument('--epochs', default='paper', help="'paper' = 400, or a number")
    ap.add_argument('--chips', type=int, default=None,
                    help="chips / noise draws per test of a random defect (default: the paper's, "
                         "5 for membrane noise, 20 otherwise)")
    ap.add_argument('--checkpoint', default=None,
                    help="ptp: your own defect-free networks, e.g. 'runs/fig5/chronoprop_N512_rec0.25/seed{seed}/best.pt'")
    ap.add_argument('--data', default='data/SHD')
    ap.add_argument('--out', default='runs/fig6')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--eager', action='store_true',
                    help='train: run uncompiled (the paper compiled every network with TorchScript)')
    a = ap.parse_args()
    if a.chips is None:
        a.chips = 5 if a.defect == 'membrane_noise' else 20
    device = device_from_arg(a.device)
    seeds = configs.TECHNIQUES['seeds'] if a.seeds == ['paper'] else [int(s) for s in a.seeds]
    if a.mode == 'train':
        if not a.level:
            ap.error('train needs --level')
        epochs = configs.TECHNIQUES['epochs'] if a.epochs == 'paper' else int(a.epochs)
        train(a, device, seeds, epochs)
    else:
        ptp(a, device, seeds)


if __name__ == '__main__':
    main()
