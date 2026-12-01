"""Fig 2c-f: what a training step costs ChronoProp and BPTT as the simulation gets finer.

The panel b networks (MNIST, 50 ms per image, 128 hidden LIF neurons) are simulated with
50 to 2,000 steps per image. Each network is trained for 60 epochs at the paper's
learning rate for its step count, then frozen and measured:

- time and peak GPU memory of the forward and backward pass of one batch of 256
  training images (10 warm-up batches, then 187 timed batches, twice; TorchScript);
- operations per test image (EFLOPs, by the rules of Narduzzi et al. 2025; see
  chronoprop.cost), forward and backward, over the whole test set;
- the hidden layer's firing rate on the test set, and before training.

Times and memory depend on the GPU (the paper used an RTX 2080 Ti). Operation counts and
firing rates depend on the weights and on the random input spikes only: on the paper's
weights they land within 0.3% of its record. `--weights init` skips training. Time and
memory do not depend on the weights, so it gives panels c and d in under an hour;
operations and firing then describe untrained networks.

Examples:
    # the paper's grid: 2 methods x 7 step counts x 3 seeds, 60 epochs each
    # (training took 22 GPU-hours in all for the paper, up to 2 h per network)
    python experiments/fig2_cost.py
    # time and memory only, untrained networks, one seed
    python experiments/fig2_cost.py --weights init --seeds 42 --skip-count
    # print the table of a finished run next to the paper's
    python experiments/fig2_cost.py --summary

Each network writes runs/fig2_cost/<method>_T<steps>/seed<N>/ (weights.pt, results.pkl,
cost.pkl), or <method>_T<steps>_lr<lr>/ with --lr; rerunning skips what is on disk.
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch

import chronoprop as cp
from chronoprop import configs, cost
from chronoprop.data import load_images
from chronoprop.networks.static import hidden_spike_counts

from _common import device_from_arg, environment, save_results

C = configs.FIG2_COST
WINDOW = configs.FIG2['presentation']
HIDDEN = configs.FIG2['num_hidden']


def firing_rate_hz(net, images):
    state = torch.random.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    counts = torch.cat([hidden_spike_counts(net, images[i:i + 1000])
                        for i in range(0, len(images), 1000)])
    torch.random.set_rng_state(state)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    return float(counts.sum(1).mean()) / (HIDDEN * WINDOW)


def build(method, steps, seed, device):
    cp.set_seed(seed)
    return configs.build_fig2_cost_network(method, steps, device)


def train_network(run, method, steps, seed, data, a, device):
    weights = run / 'weights.pt'
    if weights.exists():
        return
    train, val, test = data
    net, info = build(method, steps, seed, device)
    test_x = test.tensors[0]
    init_rate = firing_rate_hz(net, test_x)
    lr = a.lr or info['lr']
    if lr is None:
        raise SystemExit(f'{steps} steps is off the paper grid; give --lr')
    print(f'\n== {run}  ({steps} steps per image, lr {lr:g}, {a.epochs} epochs, {device})')
    t0 = time.time()
    scripted = cp.jit(net)
    res = cp.train.train(scripted, train, test, val_data=val, batch_size=C['batch_size'],
                         epochs=a.epochs, lr=lr, device=device, num_workers=a.workers,
                         pin_memory=device.type == 'cuda', resume_path=str(run / 'resume.pt'))
    acc, ep = cp.train.test_at_best_val(res)
    print(f'test accuracy at best validation epoch ({ep + 1}): {acc:.2f}%  '
          f'[{(time.time() - t0) / 3600:.2f} h]')
    config = {'figure': 'fig2_cost', 'dataset': 'mnist', 'method': method, 'seed': seed,
              'lr': lr, 'epochs': a.epochs, 'steps': steps, 'dt': info['dt'],
              'batch_size': C['batch_size']}
    save_results(run / 'results.pkl', res, config, sum(p.numel() for p in net.parameters()),
                 {'init_rate_hz': init_rate})
    torch.save(scripted.state_dict(), weights)


def load_network(run, method, steps, seed, device, init):
    net, _ = build(method, steps, seed, device)
    if not init:
        net.load_state_dict(torch.load(run / 'weights.pt', map_location=device, weights_only=True))
    return net


def measure(run, method, steps, seed, data, a, device):
    out = run / 'cost.pkl'
    rec = pickle.load(open(out, 'rb')) if out.exists() else {}
    init = a.weights == 'init'
    train, _, test = data
    if 'timing' not in rec and not a.skip_timing:
        full_x, full_y = train.dataset.tensors
        n = (C['warmup_batches'] + C['timed_batches']) * C['batch_size']
        idx = torch.randperm(len(full_x), generator=torch.Generator().manual_seed(0))[:n]
        net = cp.jit(load_network(run, method, steps, seed, device, init))
        torch.manual_seed(0)
        sweeps = [cost.time_training_steps(net, full_x[idx], full_y[idx], C['batch_size'])
                  for _ in range(C['sweeps'])]
        w = C['warmup_batches']
        rec['timing'] = {'fwd_bwd_ms': [float(s['fwd_bwd_ms'][w:].mean()) for s in sweeps],
                         'fwd_ms': [float(s['fwd_ms'][w:].mean()) for s in sweeps],
                         'bwd_ms': [float(s['bwd_ms'][w:].mean()) for s in sweeps],
                         'peak_mb': (float(max(s['peak_mb'][w:].max() for s in sweeps))
                                     if device.type == 'cuda' else None)}
        del net
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if 'eflops' not in rec and not a.skip_count:
        net = load_network(run, method, steps, seed, device, init)
        x, y = test.tensors
        terms, stats = cost.count_dataset(net, x, y, C['count_batch'], C['count_seed'])
        conv = {k: getattr(cost.Conventions(), k) for k in ('sum_rule', 'binary_add',
                                                              'charge_accumulators',
                                                              'surrogate_elementary')}
        f, b = cost.totals(terms)
        rec['eflops'] = {'fwd': float(np.mean(f)), 'bwd': float(np.mean(b)),
                         'total': float(np.mean(f + b)), 'conventions': conv,
                         'terms': {k: float(np.mean(v)) for k, v in terms.items()}}
        rec['hidden_rate_hz'] = float(np.mean(stats['hidden_spikes'])) / (HIDDEN * WINDOW)
    if init:
        rec['init_rate_hz'] = rec.get('hidden_rate_hz')
    elif (run / 'results.pkl').exists():
        rec['init_rate_hz'] = pickle.load(open(run / 'results.pkl', 'rb')).get('init_rate_hz')
    rec.update(method=method, steps=steps, seed=seed, weights=a.weights, env=environment())
    with open(out, 'wb') as f:
        pickle.dump(rec, f)
    t = rec.get('timing', {})
    print(f"  {method:10s} T={steps:5d} seed {seed}: "
          + (f"{np.mean(t['fwd_bwd_ms']):8.2f} ms  " if t else '')
          + (f"{t['peak_mb']:8.1f} MB  " if t.get('peak_mb') is not None else '')
          + (f"{rec['eflops']['total'] / 1e6:7.3f} M EFLOPs  {rec['hidden_rate_hz']:6.1f} Hz"
             if 'eflops' in rec else ''))


def mean_sd(v):
    v = [x for x in v if x is not None]
    if not v:
        return float('nan'), float('nan')
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else float('nan'))


def bracket(v, fmt):
    return f'({v:{fmt}})' if v is not None else ''


def summary(root):
    cells = {}
    for p in sorted(Path(root).glob('*_T*/seed*/cost.pkl')):
        r = pickle.load(open(p, 'rb'))
        cells.setdefault((r['method'], r['steps']), []).append(r)
    if not cells:
        print(f'nothing measured under {root}')
        return
    paper = {(r['method'], r['steps']): r for r in configs.reference('fig2_cost')['rows']}
    gpu = configs.reference('fig2_cost')['gpu']
    print(f"\nmean over seeds; in brackets the paper's (time and memory on an {gpu})")
    print(f"{'method':10s} {'steps':>5s} {'seeds':>5s} {'ms / batch':>20s} {'peak MB':>18s} "
          f"{'M EFLOPs / image':>20s} {'hidden Hz':>16s}")
    rows = {}
    for (method, steps), rs in sorted(cells.items(), key=lambda kv: (kv[0][0] != 'chronoprop', kv[0][1])):
        ms = mean_sd([np.mean(r['timing']['fwd_bwd_ms']) for r in rs if 'timing' in r])[0]
        mb = mean_sd([r['timing']['peak_mb'] for r in rs if 'timing' in r])[0]
        ef = mean_sd([r['eflops']['total'] for r in rs if 'eflops' in r])[0]
        hz = mean_sd([r.get('hidden_rate_hz') for r in rs])[0]
        rows[(method, steps)] = dict(ms=ms, mb=mb, ef=ef, hz=hz)
        p = paper.get((method, steps), {})
        print(f"{method:10s} {steps:5d} {len(rs):5d} {ms:9.2f} {bracket(p.get('fwd_bwd_ms'), '9.2f'):>10s} "
              f"{mb:7.1f} {bracket(p.get('peak_mb'), '8.1f'):>10s} "
              f"{ef / 1e6:8.3f} {bracket(p['eflops'] / 1e6 if p else None, '9.3f'):>11s} "
              f"{hz:6.1f} {bracket(p.get('hidden_rate_hz'), '7.1f'):>9s}")
    print('\nBPTT / ChronoProp')
    for steps in sorted({s for _, s in rows}):
        c, b = rows.get(('chronoprop', steps)), rows.get(('bptt', steps))
        if c and b:
            pc, pb = paper.get(('chronoprop', steps)), paper.get(('bptt', steps))
            ref = (f"   paper {pb['fwd_bwd_ms'] / pc['fwd_bwd_ms']:.2f}x {pb['peak_mb'] / pc['peak_mb']:.1f}x "
                   f"{pb['eflops'] / pc['eflops']:.2f}x {pb['hidden_rate_hz'] / pc['hidden_rate_hz']:.1f}x"
                   if pc and pb else '')
            mem = f"{b['mb'] / c['mb']:.1f}x" if np.isfinite(c['mb']) else 'not measured'
            print(f"  {steps:5d} steps: time {b['ms'] / c['ms']:.2f}x  memory {mem}  "
                  f"operations {b['ef'] / c['ef']:.2f}x  firing {b['hz'] / c['hz']:.1f}x{ref}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', type=int, nargs='+', default=C['steps'],
                    help='simulation steps per image (multiples of 50)')
    ap.add_argument('--methods', nargs='+', default=['chronoprop', 'bptt'], choices=['chronoprop', 'bptt'])
    ap.add_argument('--seeds', nargs='+', default=['paper'], help="'paper' = 42 123 777")
    ap.add_argument('--epochs', type=int, default=C['epochs'])
    ap.add_argument('--lr', type=float, default=None, help='override the selected learning rate')
    ap.add_argument('--weights', choices=['trained', 'init'], default='trained')
    ap.add_argument('--skip-timing', action='store_true')
    ap.add_argument('--skip-count', action='store_true')
    ap.add_argument('--summary', action='store_true', help='only print the table of --out')
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default=None, help='default runs/fig2_cost (runs/fig2_cost_init with --weights init)')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    lr_tag = f'_lr{a.lr:g}' if a.lr is not None else ''
    a.out = a.out or ('runs/fig2_cost_init' if a.weights == 'init' else 'runs/fig2_cost')
    if a.summary:
        summary(a.out)
        return
    device = device_from_arg(a.device)
    if device.type != 'cuda':
        print('no GPU: times come from the CPU clock and no memory is recorded')
    seeds = C['seeds'] if a.seeds == ['paper'] else [int(s) for s in a.seeds]
    data = load_images('mnist', a.data)
    for steps in a.steps:
        for method in a.methods:
            for seed in seeds:
                run = Path(a.out) / (f'{method}_T{steps}' + lr_tag) / f'seed{seed}'
                run.mkdir(parents=True, exist_ok=True)
                if a.weights == 'trained':
                    train_network(run, method, steps, seed, data, a, device)
                measure(run, method, steps, seed, data, a, device)
    summary(a.out)


if __name__ == '__main__':
    main()
