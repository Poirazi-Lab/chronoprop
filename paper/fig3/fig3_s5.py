"""Supplementary Fig. 5: training and validation loss in every cell of Fig. 3.

One panel per dataset and architecture, split into the 1 ms and 0.1 ms timesteps. Each
curve is the mean over the 10 seeds at the learning rate selected as in Fig. 3, with a
band of one standard deviation. Supplementary Fig. 6 (``fig4/fig4_s6.py``) draws the same
layout for the adaptive neurons of Fig. 4.

    python paper/fig3/fig3_s5.py
"""
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paper_style as style
from _paths import data

HERE = Path(__file__).resolve().parent
ROOT = data('fig3') / 'sim_data'

PANELS = [('shd', 'ff'), ('shd', 'rec'), ('ssc', 'ff'), ('ssc', 'rec')]
DTS = ('coarse', 'fine')
METHODS = ('rp', 'sg')
METHOD_NAME = {'rp': 'tCP', 'sg': 'BPTT'}
DS_NAME = {'shd': 'SHD', 'ssc': 'SSC'}
ARCH_TITLE = {'ff': 'feedforward', 'rec': 'recurrent'}
DT_LABEL = {'coarse': r'$\Delta t$ = 1 ms', 'fine': r'$\Delta t$ = 0.1 ms'}

AXES = {
    'shd': dict(epochs=400, xticks=(0, 200, 400), ylim=(-0.09, 3.2), yticks=(0, 1, 2, 3)),
    'ssc': dict(epochs=150, xticks=(0, 75, 150), ylim=(0, 4.4), yticks=(0, 1, 2, 3, 4)),
}
XPAD_FRAC = 0.05
SPLITS = ('train', 'val')
SPLIT_STYLE = {'train': '-', 'val': '--'}
SPLIT_NAME = {'train': 'train', 'val': 'validation'}
SPLIT_SHADE = {'rp': {'train': style.RP_COLOR, 'val': style.RP_BRIGHT},
               'sg': {'train': style.SG_COLOR, 'val': style.SG_BRIGHT}}
BAND_ALPHA = 0.25


def overrides(path):
    """The settings encoded in a run's folder name, ``KEY=value__KEY=value``."""
    return dict(kv.split('=', 1) for kv in os.path.basename(os.path.dirname(path)).split('__')
                if '=' in kv)


def load(root=ROOT, prefix='fig3v2_final'):
    """Mean and SD loss curves per (dataset, architecture, timestep, method).

    The learning rate of each cell is the one with the highest seed-mean of each run's
    peak validation accuracy."""
    runs = defaultdict(list)
    for ds in DS_NAME:
        for meth in METHODS:
            for dt in DTS:
                for path in (root / f'{prefix}_{ds}_{meth}_{dt}').glob('*/*/results.pkl'):
                    cfg = overrides(path)
                    with open(path, 'rb') as f:
                        r = pickle.load(f)
                    runs[(ds, cfg['ARCH'], dt, meth)].append(dict(
                        lr=float(cfg['LR']),
                        peak_val=max(r['val_accuracies']),
                        train=np.asarray(r['train_losses'], dtype=float),
                        val=np.asarray(r['val_losses'], dtype=float)))
    curves = {}
    for key, rs in runs.items():
        by_lr = defaultdict(list)
        for r in rs:
            by_lr[r['lr']].append(r)
        lr = max(sorted(by_lr), key=lambda lr: np.mean([r['peak_val'] for r in by_lr[lr]]))
        picked = by_lr[lr]
        n_ep = min(len(r['train']) for r in picked)
        rec = dict(lr=lr, epochs=n_ep)
        for split in SPLITS:
            arr = np.stack([r[split][:n_ep] for r in picked])
            rec[split] = (arr.mean(axis=0), arr.std(axis=0, ddof=1))
        curves[key] = rec
    return curves


def draw_curves(ax, curves, key, ylim):
    rec = curves[key]
    x = np.arange(1, rec['epochs'] + 1)
    meth = key[-1]
    for split in SPLITS:
        color = SPLIT_SHADE[meth][split]
        m, sd = rec[split]
        ax.fill_between(x, np.maximum(m - sd, ylim[0]), m + sd, color=color,
                        alpha=BAND_ALPHA, linewidth=0, zorder=2)
        ax.plot(x, m, color=color, linewidth=style.DATA_LW, linestyle=SPLIT_STYLE[split],
                zorder=3, solid_capstyle='round', dash_capstyle='round')


def legend_handles():
    return [Line2D([], [], color=SPLIT_SHADE[m][sp], lw=style.DATA_LW,
                   linestyle=SPLIT_STYLE[sp], label=f'{METHOD_NAME[m]} {SPLIT_NAME[sp]}')
            for m in METHODS for sp in SPLITS]


def draw_panel(fig, slot, curves, ds, arch, letter, draw_legend=False):
    """Two sub-panels, 1 ms and 0.1 ms, on a shared y axis."""
    cfg = AXES[ds]
    ax_lbl = style.label_axes(fig, slot)
    style.panel_label(ax_lbl, letter, title=f'{DS_NAME[ds]} {ARCH_TITLE[arch]}')
    ax_lbl.set_xlabel('Epoch')
    style.pin_xlabel(ax_lbl)
    inner = style.subpanel_grid(slot, len(DTS))
    axes = []
    for i, dt in enumerate(DTS):
        ax = fig.add_subplot(inner[0, i], sharey=axes[0] if axes else None)
        axes.append(ax)
        for meth in METHODS:
            draw_curves(ax, curves, (ds, arch, dt, meth), cfg['ylim'])
        pad = XPAD_FRAC * cfg['epochs']
        ax.set_xlim(-pad, cfg['epochs'] + pad)
        ax.set_xticks(list(cfg['xticks']))
        ax.set_ylim(*cfg['ylim'])
        ax.yaxis.set_major_locator(FixedLocator(list(cfg['yticks'])))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f'{v:g}'))
        ax.text(0.5, 0.99, DT_LABEL[dt], transform=ax.transAxes,
                ha='center', va='top', fontsize=style.FS_TICK, color=style.INK)
        if i == 0:
            style.detach_y(ax)
            ax.set_ylabel('Loss')
        else:
            style.inner_subpanel(ax)
    if draw_legend:
        leg = style.legend(axes[1], handles=legend_handles(), loc='upper right',
                           bbox_to_anchor=(1.0, 0.89), ncol=1, handlelength=1.6,
                           labelspacing=0.3, borderpad=0.4, handletextpad=0.5)
        leg.set_zorder(50)


def main(curves=None, name='fig3_s5'):
    style.apply()
    if curves is None:
        curves = load()
    figsize, adjust = style.grid_figure(2, page_margin_mm=style.PAGE_MARGIN_MM)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2)
    for i, (ds, arch) in enumerate(PANELS):
        draw_panel(fig, gs[i // 2, i % 2], curves, ds, arch, 'abcd'[i], draw_legend=(i == 0))
    fig.subplots_adjust(**adjust)
    style.check_page_margins(fig, name)
    style.save(fig, name)


if __name__ == '__main__':
    main()
