"""Supplementary Fig. 9: what each hardware defect of Fig. 6 does, on the defect-free
network of seed 5183, with the defect models of ``chronoprop.defects``.

a, one neuron's membrane potential without and with membrane noise (SD 1 x threshold);
b, programmed against trained input weights under weight noise (10% of full scale);
c, the membrane time constants of one chip with tau mismatch (CV 30%); d, quantized
against full-precision input weights (4 bits).

    python paper/fig6/fig6_s9.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch
from torch import nn

from chronoprop import defects
from chronoprop.neurons import LIF

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paper_style as style
from _paths import data

CLEAN_COLOR = style.FINE_COLOR
DEFECT_COLOR = '#C170AB'
LEAK_HIST_ALPHA = 0.8
BASE_DIR = data('fig6') / 'sim_data' / 'fig6_base_shd'
SEED = 5183
MEM_VINF = 1.0
WNOISE = 0.10
LEAK_CV = 0.30
QUANT_BITS = 4
LEAK_CHIP_SEED = 500_000
MEM_NOISE_SEED = 53
MEM_YTICKS = (-0.5, 0.0, 0.5, 1.0)
MEM_WINDOW_MS = 50
MEM_NOISY_LW = 0.75
MEM_NOISY_ALPHA = 0.8
DOT_PT = 2.0
WEIGHT_LIM = (-0.43, 0.43)
WEIGHT_TICKS = (-0.4, -0.2, 0.0, 0.2, 0.4)
X_ROOM_FRAC = (WEIGHT_LIM[1] - WEIGHT_TICKS[-1]) / (WEIGHT_TICKS[-1] - WEIGHT_TICKS[0])


class Arrays(nn.Module):
    """The weight arrays and masks of a trained network, under the names the defect
    models look for."""

    def __init__(self, sd):
        super().__init__()
        for name in ('weights_hidden', 'recurrent_weights_hidden', 'weights_out'):
            w = sd[f'{name}.weight']
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
            lin.weight.data.copy_(w)
            setattr(self, name, lin)
        self.register_buffer('rf_mask', sd['rf_mask'].clone())
        self.register_buffer('rec_mask', sd['rec_mask'].clone())


def load_base():
    [ckpt] = sorted(BASE_DIR.glob(f'*/s_{SEED}/best.pt'))
    with open(ckpt.parent / 'results.pkl', 'rb') as f:
        cfg = pickle.load(f)['config']
    sd = torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict']
    return Arrays(sd), cfg


def input_weights(net):
    """The input synapses that exist (outside the receptive fields there are none)."""
    return defects._existing(net, 'weights_hidden', net.weights_hidden.weight).numpy().copy()


def x_room(ax, lo, hi):
    pad = X_ROOM_FRAC * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)


def simulate_lif(cfg, sigma_step, n_steps, drive, seed):
    """The membrane potential of one neuron of the network under a constant current."""
    torch.manual_seed(seed)
    lif = LIF(threshold=float(cfg['THRESHOLD']), reset=float(cfg['RESET']),
              tau_mem=float(cfg['TAU_MEM']), tau_syn=float(cfg['TAU_SYN']), R=float(cfg['R']),
              dt=float(cfg['DT']), device=torch.device('cpu'), mem_noise_sigma=sigma_step)
    lif.train()
    state = lif.initialize_state(1, 1)
    x = torch.zeros(1, 1)
    I = torch.full((1, 1), drive)
    v = np.zeros(n_steps)
    for t in range(n_steps):
        _, state = lif(x, state, external_current=I)
        v[t] = float(state[0][0, 0])
    return v


def draw_membrane(ax, cfg):
    dt = float(cfg['DT'])
    n = int(round(MEM_WINDOW_MS * 1e-3 / dt)) + 1
    sigma = defects.membrane_noise_step_sigma(MEM_VINF, float(cfg['TAU_MEM']), dt)
    v_clean = simulate_lif(cfg, 0.0, n, 0.4, seed=0)
    v_noisy = simulate_lif(cfg, sigma, n, 0.4, seed=MEM_NOISE_SEED)
    t = np.arange(n) * dt * 1e3
    ax.plot(t, v_noisy, color=DEFECT_COLOR, linewidth=MEM_NOISY_LW, alpha=MEM_NOISY_ALPHA, zorder=2)
    ax.plot(t, v_clean, color=CLEAN_COLOR, linewidth=style.DATA_LW, zorder=3)
    ax.axhline(float(cfg['THRESHOLD']), color=style.LEVEL_COLOR, linestyle=style.LEVEL_LS,
               linewidth=style.LEVEL_LW, zorder=1)
    x_room(ax, 0, MEM_WINDOW_MS)
    ax.set_yticks(MEM_YTICKS)
    ax.set_xlabel('Time (ms)', fontsize=style.FS_AXIS)
    ax.set_ylabel('Membrane potential (a.u.)', fontsize=style.FS_AXIS)


def weight_axes(ax, xlabel, ylabel):
    """The identity line, and the same limits and ticks on both axes."""
    ax.plot(WEIGHT_LIM, WEIGHT_LIM, color=CLEAN_COLOR, linewidth=style.DATA_LW, zorder=3)
    ax.set_xlim(*WEIGHT_LIM)
    ax.set_ylim(*WEIGHT_LIM)
    ax.set_xticks(WEIGHT_TICKS)
    ax.set_yticks(WEIGHT_TICKS)
    ax.set_xlabel(xlabel, fontsize=style.FS_AXIS)
    ax.set_ylabel(ylabel, fontsize=style.FS_AXIS)


def draw_weight_noise(ax, net, n_plot=3000):
    w = input_weights(net)
    torch.manual_seed(0)
    with defects.WeightNoise(net, WNOISE):
        w_dev = input_weights(net)
    idx = np.random.RandomState(0).choice(len(w), n_plot, replace=False)
    ax.scatter(w[idx], w_dev[idx], s=DOT_PT ** 2, color=DEFECT_COLOR, alpha=style.SCATTER_ALPHA,
               linewidths=0, zorder=2, rasterized=True)
    weight_axes(ax, 'Target weight', 'Programmed weight')


def draw_leak(ax, cfg):
    tau0 = float(cfg['TAU_MEM']) * 1e3
    n = int(cfg['NUM_HIDDEN'])
    f = defects.leak_factors(n, LEAK_CV, torch.Generator().manual_seed(LEAK_CHIP_SEED)).numpy()
    ax.hist(tau0 * f, bins=np.arange(0, 32.5, 1.0), weights=np.full(n, 100.0 / n),
            color=DEFECT_COLOR, alpha=LEAK_HIST_ALPHA, linewidth=0, zorder=2)
    ax.axvline(tau0, color=CLEAN_COLOR, linewidth=style.DATA_LW, zorder=3)
    x_room(ax, 0, 30)
    ax.set_xticks(range(0, 31, 5))
    ax.set_xlabel('Membrane time constant (ms)', fontsize=style.FS_AXIS)
    ax.set_ylabel('Hidden neurons (%)', fontsize=style.FS_AXIS)
    ax.set_ylim(0, 16)
    ax.set_yticks((0, 5, 10, 15))


def draw_quant(ax, net):
    w = input_weights(net)
    with defects.WeightQuantization(net, QUANT_BITS):
        w_q = input_weights(net)
    ax.scatter(w, w_q, s=DOT_PT ** 2, color=DEFECT_COLOR, alpha=style.SCATTER_ALPHA,
               linewidths=0, zorder=2, rasterized=True)
    weight_axes(ax, 'Full-precision weight', 'Quantized weight')


def main():
    plt.rcdefaults()
    style.apply()
    net, cfg = load_base()
    figsize, adjust = style.grid_figure(2, extra_top_mm=style.SUBTITLE_MM,
                                       extra_row_gap_mm=style.SUBTITLE_MM)
    fig = plt.figure(figsize=figsize)
    fig.subplots_adjust(**adjust)
    axes = [fig.add_subplot(2, 2, i + 1) for i in range(4)]
    draw_membrane(axes[0], cfg)
    draw_weight_noise(axes[1], net)
    draw_leak(axes[2], cfg)
    draw_quant(axes[3], net)
    heads = [('Membrane noise', f'SD {MEM_VINF:g} × threshold'),
             ('Weight noise', f'{WNOISE:.0%} of full scale'),
             ('τ mismatch', f'CV {LEAK_CV:.0%}'),
             ('Weight quantization', f'{QUANT_BITS} bits')]
    for ax, letter, (title, sub) in zip(axes, 'abcd', heads):
        style.panel_label(ax, letter, title=title, subtitle=sub)
        style.pin_xlabel(ax)
    handles = [Patch(facecolor=CLEAN_COLOR, edgecolor='none', label='Ideal'),
               Patch(facecolor=DEFECT_COLOR, edgecolor='none', label='Non-ideal')]
    style.legend(axes[1], handles=handles, loc='upper left', handlelength=0.8, handleheight=0.8)
    style.check_page_margins(fig, 'fig6_s9')
    style.save(fig, 'fig6_s9')


if __name__ == '__main__':
    main()
