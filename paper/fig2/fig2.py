"""Fig. 2 and Supplementary Figs. 1-3: ChronoProp (CP) and BPTT on static images.

Fig. 2: a, input encoding; b, test accuracy on MNIST and FMNIST at three timesteps;
c-f, training time, peak memory, operation count and hidden firing rate against the
number of simulation steps. S1: membrane potential and FI curve at a fine and a coarse
timestep. S2: loss curves, epoch of best validation accuracy, learning-rate sweep. S3:
cost with a spiking readout, firing rate during training, population sparsity.

Accuracy panels: for each method, dataset and timestep, the learning rate with the
highest mean of each run's peak validation accuracy, and test accuracy at the epoch of
best validation accuracy. Cost panels: ``benchmark_ns_t50_syn.pkl``.

    python paper/fig2/fig2.py
"""
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paper_style as style
from _paths import data

DATA = data('fig2')
SIM_DATA = DATA / 'sim_data'
BENCHMARK_PKL = DATA / 'benchmark_ns_t50_syn.pkl'
DEMO_PKL = DATA / 'fi_voltage_demo.pkl'
EXPERIMENTS = {'rateprop': 'fig2_ns_rateprop_t50', 'surrogate': 'fig2_syn_surrogate_t50'}
TIMING_EXEC = 'scripted'
NUM_HIDDEN = 128
DATASETS = ('MNIST', 'FashionMNIST')

INK = style.INK
METHOD_COLOR = {'rateprop': style.RP_COLOR, 'surrogate': style.SG_COLOR}
METHOD_BRIGHT = {'rateprop': style.RP_BRIGHT, 'surrogate': style.SG_BRIGHT}
METHOD_LABEL = {'rateprop': 'CP', 'surrogate': 'BPTT'}
MARKER = {'MNIST': 's', 'FashionMNIST': '^'}
DS_LABEL = {'MNIST': 'MNIST', 'FashionMNIST': 'FMNIST'}
DS_LINESTYLE = {'MNIST': '-', 'FashionMNIST': '--'}
S1_COARSE_COLOR = '#bdbdbd'
CHIP_TEXT, CHIP_TEXT_DARK, CHIP_FACE = '#1F9A3A', '#007A1F', '#EAF4EA'

MARKER_D = style.MARKER_PT
EDGE_LW = style.MARKER_EDGE_LW
DATA_LW = style.DATA_LW
FI_DOT_STRIDE = 2
FI_DOT_PT = 5.0
FI_DOT_ALPHA = 0.6
SLOPE_LW = 0.8
ANNOT_LW = 0.5
ARROW_LW = 0.7
SCALING_MARKER = 'o'

RATIO_FMT = '↓ {ratio:.1f}×'
CHIP_DY = 7.5
CHIP_STEPS = (500, 2000)

YLIM_C = (40, 125)
YLIM_D = (63, 102)
XLIM_D = (5e-6, 3e-2)
YLIM_TIME, YTICKS_TIME = (0, 1000), (0, 250, 500, 750, 1000)
YLIM_MEM, YTICKS_MEM = (0, 1000), (0, 250, 500, 750, 1000)
YLIM_E, YTICKS_E = (0, 10), (0, 2, 4, 6, 8, 10)
YMAX_F, YTICKS_F = 1000, (1, 10, 40, 100, 400, 1000)
DT_SEG_HALF = style.segment_half(3)
LOSS_XTICKS = (0, 60, 120)
LOSS_XPAD = 6
LOSS_LEGEND_Y = 0.90
YLIM_LOSS = (-0.035, 1.2)
LOSS_BAND_ALPHA = 0.25
LOSS_LS = {'train_loss': '-', 'val_loss': '--'}
LR_EXP_FS = 5.0
LR_EXP_DX_PT = 0.3
SUBS_MAX_DECADES = 2.0
EFLOP_LABEL = r'EFLOPs per sample ($\times 10^6$)'

FIG_MAIN, ADJ_MAIN = style.grid_figure(3)
FIG_S1, ADJ_S1 = style.grid_figure(2, extra_top_mm=style.SUBTITLE_MM,
                                   extra_row_gap_mm=style.SUBTITLE_MM)
FIG_S2, ADJ_S2 = style.grid_figure(2)
FIG_S3, ADJ_S3 = style.grid_figure(2)


def legend_handles():
    """Method x dataset keys, column-major so a two-column legend has one method per column."""
    return [Line2D([0], [0], marker=MARKER[ds], linestyle='none',
                   markerfacecolor=METHOD_BRIGHT[m], markeredgecolor=METHOD_COLOR[m],
                   markeredgewidth=EDGE_LW, markersize=MARKER_D,
                   label=f'{METHOD_LABEL[m]} {DS_LABEL[ds]}')
            for m in ('rateprop', 'surrogate') for ds in DATASETS]


def style_dt_axis(ax, x, dts, ylabel, letter, title, ylim):
    """An x axis cut into one segment per timestep."""
    style.cut_x_axis(ax, x, DT_SEG_HALF)
    ax.set_xticklabels([f'{dt * 1e3:g}' for dt in dts])
    ax.set_xlabel(r'$\Delta t$ (ms)')
    style.pin_xlabel(ax)
    ax.set_ylabel(ylabel)
    style.panel_label(ax, letter, title=title)
    ax.set_ylim(*ylim)


def load_run(path):
    with open(path, 'rb') as f:
        d = pickle.load(f)
    cfg = d['config']
    idx = d['best_val_epoch']
    return {'method': cfg['METHOD'], 'dataset': cfg['DATASET'], 'dt': float(cfg['DT']),
            'lr': float(cfg['LR']), 'seed': cfg['SEED'], 'best_val': d['val_acc'][idx],
            'best_test_at_val': d['best_test_at_val'], 'best_val_epoch': idx,
            'train_loss': d['train_loss'], 'val_loss': d['val_loss']}


def gather_runs():
    """runs[method][dataset][dt][lr] = [run, ...]"""
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for method, block in EXPERIMENTS.items():
        for path in (SIM_DATA / block).rglob('results.pkl'):
            r = load_run(path)
            runs[method][r['dataset']][r['dt']][r['lr']].append(r)
    return runs


def curve_stats(rs):
    """Seed mean and SD of the train and validation loss curves."""
    out = {}
    for key in ('train_loss', 'val_loss'):
        curves = [r[key] for r in rs]
        n_ep = min(len(c) for c in curves)
        arr = np.array([c[:n_ep] for c in curves], dtype=float)
        out[key] = arr.mean(axis=0)
        out[f'{key}_sd'] = arr.std(axis=0, ddof=1)
    return out


def aggregate_runs(runs):
    """The selected learning rate of every (method, dataset, dt) cell and its runs."""
    out = defaultdict(lambda: defaultdict(dict))
    for method, by_dataset in runs.items():
        for dataset, by_dt in by_dataset.items():
            for dt, by_lr in by_dt.items():
                best_lr = max(by_lr, key=lambda lr: np.mean([r['best_val'] for r in by_lr[lr]]))
                rs = by_lr[best_lr]
                tests = [r['best_test_at_val'] for r in rs]
                out[method][dataset][dt] = {
                    'best_lr': best_lr, 'tests': tests, 'mean': float(np.mean(tests)),
                    'std': float(np.std(tests, ddof=1)), 'n': len(tests),
                    'ep_to_best': [r['best_val_epoch'] + 1 for r in rs],
                    'seeds': [r['seed'] for r in rs], **curve_stats(rs)}
    return out


def aggregate_lr_sweep(runs, dataset):
    """Per method and dt: mean and SD of test accuracy at every learning rate."""
    out = defaultdict(dict)
    for method in runs:
        for dt, by_lr in runs[method][dataset].items():
            out[method][dt] = [
                {'lr': lr, 'mean': float(np.mean([r['best_test_at_val'] for r in rs])),
                 'std': float(np.std([r['best_test_at_val'] for r in rs], ddof=1))}
                for lr, rs in sorted(by_lr.items())]
    return out


def panel_accuracy(ax, agg, letter, title, legend_kwargs):
    """Fig. 2b: every seed's test accuracy, colour = method, marker = dataset."""
    dts = sorted({dt for ds in DATASETS for m in METHOD_COLOR for dt in agg[m][ds]})
    offset = {'rateprop': -0.20, 'surrogate': 0.20}
    half_w = 0.14
    x = np.arange(len(dts))
    rng = np.random.default_rng(0)
    for i, dt in enumerate(dts):
        for m in ('rateprop', 'surrogate'):
            xpos = x[i] + offset[m]
            for ds in DATASETS:
                tests = agg[m][ds][dt]['tests']
                ax.scatter(xpos + rng.normal(0, 0.045, size=len(tests)), tests,
                           marker=MARKER[ds], s=MARKER_D ** 2, facecolor=METHOD_BRIGHT[m],
                           edgecolor=METHOD_COLOR[m], linewidth=EDGE_LW, zorder=10,
                           alpha=style.SCATTER_ALPHA)
                mean = float(np.mean(tests))
                ax.plot([xpos - half_w, xpos + half_w], [mean, mean], color=INK,
                        linewidth=DATA_LW, solid_capstyle='butt', zorder=12)
    style_dt_axis(ax, x, dts, 'Test accuracy (%)', letter, title, (85, 100))
    style.legend(ax, handles=legend_handles(), **legend_kwargs)


def panel_convergence(ax, agg, letter, title):
    """S2c: the epoch of best validation accuracy, one line per seed from CP to BPTT."""
    dts = sorted({dt for ds in DATASETS for m in METHOD_COLOR for dt in agg[m][ds]})
    x = np.arange(len(dts))
    for i, dt in enumerate(dts):
        x_cp, x_bptt = x[i] - 0.20, x[i] + 0.20
        for ds in DATASETS:
            cp, bptt = agg['rateprop'][ds][dt], agg['surrogate'][ds][dt]
            cp_by_seed = dict(zip(cp['seeds'], cp['ep_to_best']))
            bptt_by_seed = dict(zip(bptt['seeds'], bptt['ep_to_best']))
            common = sorted(set(cp_by_seed) & set(bptt_by_seed))
            ys_cp = [cp_by_seed[s] for s in common]
            ys_bptt = [bptt_by_seed[s] for s in common]
            for y_cp, y_bptt in zip(ys_cp, ys_bptt):
                ax.plot([x_cp, x_bptt], [y_cp, y_bptt], color='#888',
                        linestyle=DS_LINESTYLE[ds], linewidth=SLOPE_LW, alpha=0.45, zorder=5)
            for xpos, m, ys in ((x_cp, 'rateprop', ys_cp), (x_bptt, 'surrogate', ys_bptt)):
                ax.scatter(np.full(len(ys), xpos), ys, marker=MARKER[ds], s=MARKER_D ** 2,
                           facecolor=METHOD_BRIGHT[m], edgecolor=METHOD_COLOR[m],
                           linewidth=EDGE_LW, zorder=10, alpha=style.SCATTER_ALPHA)
    style_dt_axis(ax, x, dts, 'Best epoch', letter, title, YLIM_C)


def draw_loss_curves(ax, agg, dataset, dt):
    """Train and validation loss of both methods at one timestep; returns the epochs."""
    n_ep = 0
    for m in ('rateprop', 'surrogate'):
        cell = agg[m][dataset][dt]
        ep = np.arange(1, len(cell['train_loss']) + 1)
        n_ep = max(n_ep, len(ep))
        for key, color, tag in (('train_loss', METHOD_COLOR[m], 'train'),
                                ('val_loss', METHOD_BRIGHT[m], 'validation')):
            mu, sd = cell[key], cell[f'{key}_sd']
            ax.plot(ep, mu, color=color, linestyle=LOSS_LS[key], linewidth=DATA_LW,
                    zorder=10, label=f'{METHOD_LABEL[m]} {tag}')
            ax.fill_between(ep, mu - sd, mu + sd, color=color, alpha=LOSS_BAND_ALPHA,
                            linewidth=0, zorder=5)
    return n_ep


def panel_loss(fig, slot, agg, dataset, letter, title, sharey=None, draw_legend=False):
    """S2a, b: loss curves of one dataset, one sub-panel per timestep."""
    dts = sorted({dt for m in METHOD_COLOR for dt in agg[m][dataset]})
    ax_lbl = style.label_axes(fig, slot)
    style.panel_label(ax_lbl, letter, title=title)
    inner = style.subpanel_grid(slot, len(dts))
    axes = []
    for i, dt in enumerate(dts):
        ax = fig.add_subplot(inner[0, i], sharey=axes[0] if axes else sharey)
        axes.append(ax)
        n_ep = draw_loss_curves(ax, agg, dataset, dt)
        ax.set_ylim(*YLIM_LOSS)
        ax.set_xlim(-LOSS_XPAD, n_ep + LOSS_XPAD)
        ax.set_xticks(LOSS_XTICKS)
        if i == len(dts) // 2:
            ax.set_xlabel('Epoch')
        ax.text(0.5, 0.99, rf'$\Delta t$ = {dt * 1e3:g} ms', transform=ax.transAxes,
                ha='center', va='top', fontsize=style.FS_TICK, color=INK)
        if i == 0:
            style.detach_y(ax)
            ax.set_ylabel('Loss')
        else:
            style.inner_subpanel(ax)
    if draw_legend:
        handles, labels = axes[0].get_legend_handles_labels()
        leg = style.legend(fig, handles=handles, labels=labels, loc='upper center',
                           bbox_to_anchor=(0.5, LOSS_LEGEND_Y), bbox_transform=ax_lbl.transAxes,
                           ncol=2, handlelength=1.6, columnspacing=1.0, labelspacing=0.3,
                           borderpad=0.4, handletextpad=0.5)
        leg.set_zorder(50)
    return axes


def lr_axis(ax, lrs):
    """Decade ticks over the swept range, labelled 10 with a hand-set exponent at both ends."""
    e_lo, e_hi = (int(round(np.log10(v))) for v in (min(lrs), max(lrs)))
    ax.set_xticks([10.0 ** e for e in range(e_lo, e_hi + 1)])
    ax.set_xticklabels(['10' if e in (e_lo, e_hi) else '' for e in range(e_lo, e_hi + 1)])
    ticks = ax.xaxis.get_major_ticks()
    for tick, e in zip((ticks[0], ticks[-1]), (e_lo, e_hi)):
        ax.annotate(f'−{-e}' if e < 0 else f'{e}', xy=(1, 1), xycoords=tick.label1,
                    xytext=(LR_EXP_DX_PT, 0), textcoords='offset points', ha='left',
                    va='center', fontsize=LR_EXP_FS, color=tick.label1.get_color(),
                    annotation_clip=False)


def panel_lr_sweep(fig, slot, sweep, letter, title):
    """S2d: test accuracy against learning rate, one sub-panel per timestep."""
    dts = sorted({dt for ds in MARKER for m in METHOD_COLOR for dt in sweep[ds][m]})
    ax_lbl = style.label_axes(fig, slot)
    style.panel_label(ax_lbl, letter, title=title)
    z = {'surrogate': 10, 'rateprop': 12}
    inner = style.subpanel_grid(slot, len(dts))
    axes = []
    for i, dt in enumerate(dts):
        ax = fig.add_subplot(inner[0, i], sharey=axes[0] if axes else None)
        axes.append(ax)
        for m in ('surrogate', 'rateprop'):
            for ds in DATASETS:
                rows = sweep[ds][m][dt]
                ax.errorbar([r['lr'] for r in rows], [r['mean'] for r in rows],
                            yerr=[r['std'] for r in rows], fmt='-' + MARKER[ds],
                            color=METHOD_BRIGHT[m], markersize=MARKER_D,
                            markerfacecolor=METHOD_BRIGHT[m], markeredgecolor=METHOD_COLOR[m],
                            markeredgewidth=EDGE_LW, linewidth=DATA_LW, elinewidth=style.ERR_LW,
                            capsize=style.ERR_CAPSIZE, ecolor=METHOD_COLOR[m], zorder=z[m])
        ax.set_xscale('log')
        lr_axis(ax, [r['lr'] for ds in MARKER for m in METHOD_COLOR for r in sweep[ds][m][dt]])
        if i == len(dts) // 2:
            ax.set_xlabel('Learning rate')
            style.pin_xlabel(ax)
        ax.text(0.5, 0.99, rf'$\Delta t$ = {dt * 1e3:g} ms', transform=ax.transAxes,
                ha='center', va='top', fontsize=style.FS_TICK, color=INK)
        if i == 0:
            style.detach_y(ax)
            ax.set_ylabel('Test accuracy (%)')
        else:
            style.inner_subpanel(ax)
        ax.set_ylim(*YLIM_D)
        ax.set_xlim(*XLIM_D)
    leg = style.legend(axes[len(axes) // 2], handles=legend_handles(), loc='lower center',
                       bbox_to_anchor=(0.5, 0.015), ncol=1, handlelength=1.0,
                       handleheight=1.0, labelspacing=0.3, borderpad=0.4, handletextpad=0.5)
    leg.set_zorder(50)


def chip_idx(bench, steps=CHIP_STEPS):
    """Positions of ``steps`` in the sorted step counts of ``bench``."""
    grid = sorted({r['total_steps'] for r in bench})
    return tuple(grid.index(s) for s in steps if s in grid)


def log_y(ax, max_decades=SUBS_MAX_DECADES):
    """A logarithmic y axis: ticks at 1, 2 and 5 per decade when the plotted data span at
    most ``max_decades`` decades, at every decade otherwise."""
    ax.set_yscale('log')
    ax.tick_params(axis='y', which='minor', left=True, right=False)
    group = list(ax.get_shared_y_axes().get_siblings(ax))
    vals = np.concatenate([np.asarray(ln.get_ydata(), float).ravel()
                           for a in group for ln in a.get_lines()] or [np.array([])])
    vals = vals[np.isfinite(vals) & (vals > 0)]
    wide = vals.size and np.log10(vals.max() / vals.min()) > max_decades
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,) if wide else (1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}' if v >= 1 else f'{v:.3g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())


def linestyle_legend(ax, entries, **kw):
    """A grey legend naming conditions by line style."""
    handles = [Line2D([], [], color=INK, linestyle=ls, linewidth=DATA_LW, label=lab)
               for ls, lab in entries]
    return style.legend(ax, handles=handles, labels=[lab for _, lab in entries], **kw)


def scaling_panel(ax, bench, key, ylabel, letter, title=None, ylim=None, draw_legend=False,
                  chips=(), scale=1.0, ls='-', add_label=True, log=False):
    """``key`` of both methods against the number of simulation steps.

    ``chips`` are the positions where a chip states BPTT's value over CP's. ``scale``
    multiplies the plotted values only. ``ls`` and ``add_label`` draw a second
    condition of the same quantity."""
    by_method = defaultdict(list)
    for r in bench:
        by_method[r['method']].append(r)
    keyed = []
    for m in ('rateprop', 'surrogate'):
        rows = sorted(by_method[m], key=lambda r: r['total_steps'])
        sd = ([r.get(key + '_sd', 0.0) * scale for r in rows]
              if any(r.get(key + '_sd') for r in rows) else None)
        eb = ax.errorbar([r['total_steps'] for r in rows], [r[key] * scale for r in rows],
                         yerr=sd, fmt=ls + SCALING_MARKER, color=METHOD_BRIGHT[m],
                         markersize=MARKER_D, linewidth=DATA_LW,
                         label=METHOD_LABEL[m] if add_label else None,
                         markerfacecolor=METHOD_BRIGHT[m], markeredgecolor=METHOD_COLOR[m],
                         markeredgewidth=EDGE_LW, ecolor=METHOD_COLOR[m],
                         elinewidth=style.ERR_LW, capsize=style.ERR_CAPSIZE)
        if add_label:
            keyed.append((eb.lines[0], METHOD_LABEL[m]))
    if log:
        log_y(ax)
    ax.set_xlabel('Total steps')
    ax.set_ylabel(ylabel)
    if letter is not None:
        style.panel_label(ax, letter, title=title)
    if draw_legend:
        handles = [Line2D([], [], linestyle='None', marker=h.get_marker(),
                          markersize=h.get_markersize(), markerfacecolor=h.get_markerfacecolor(),
                          markeredgecolor=h.get_markeredgecolor(),
                          markeredgewidth=h.get_markeredgewidth())
                   for h, _ in keyed]
        style.legend(ax, loc='best', handles=handles, labels=[lab for _, lab in keyed],
                     handlelength=1.0)

    cp = sorted(by_method['rateprop'], key=lambda r: r['total_steps'])
    bptt = sorted(by_method['surrogate'], key=lambda r: r['total_steps'])
    bbox = dict(boxstyle='round,pad=0.25', fc=CHIP_FACE, ec=CHIP_TEXT, lw=ANNOT_LW)
    leader = dict(arrowstyle='-', linestyle=(0, (1, 1.5)), color=CHIP_TEXT,
                  linewidth=ANNOT_LW, shrinkA=1, shrinkB=2)
    for i in chips:
        ax.annotate(RATIO_FMT.format(ratio=bptt[i][key] / cp[i][key]),
                    xy=(bptt[i]['total_steps'], cp[i][key] * scale), xytext=(0, CHIP_DY),
                    textcoords='offset points', ha='center', va='bottom',
                    fontsize=style.FS_SUBTITLE, fontweight='bold', color=CHIP_TEXT_DARK,
                    bbox=bbox, zorder=20, arrowprops=leader)
    if ylim is not None:
        ax.set_ylim(*ylim)


def select_timing(rows, mode=TIMING_EXEC):
    """The rows with one execution mode's time and memory values at the top level."""
    return [{**r, **r['timing_by_exec'][mode]} for r in rows]


def add_activity(bench):
    """Mean hidden firing rate in Hz from the measured spikes per test image."""
    for r in bench:
        denom = NUM_HIDDEN * r['time_window']
        r['hidden_rate_hz'] = r['hidden_spikes_per_image'] / denom
        r['hidden_rate_hz_sd'] = r['hidden_spikes_per_image_sd'] / denom
    return bench


def add_init_activity(ax, bench):
    """The firing rate before training, shared by both methods (same initial weights)."""
    by_T = defaultdict(dict)
    for r in bench:
        by_T[r['total_steps']][r['method']] = r['activity_init_rate_hz']
    xs = sorted(by_T)
    ys = [next(iter(by_T[T].values())) for T in xs]
    ax.plot(xs, ys, linestyle=style.REF_LS, color=style.COARSE_COLOR, linewidth=DATA_LW,
            marker=SCALING_MARKER, markersize=MARKER_D, markerfacecolor='white',
            markeredgecolor=style.COARSE_COLOR, markeredgewidth=EDGE_LW, zorder=2)
    log_y(ax)
    ax.annotate('before training', xy=(xs[-1], ys[-1]), xytext=(0, CHIP_DY * 0.6),
                textcoords='offset points', ha='right', va='bottom', fontsize=style.FS_TICK,
                color=INK, zorder=15)


def fit_marker_floor(ax):
    """Lower the y axis by one marker diameter so markers on the floor clear the spine."""
    fig = ax.figure
    fig.canvas.draw()
    h_px = ax.get_window_extent().height
    r_pt = max(ln.get_markersize() for ln in ax.get_lines())
    frac = r_pt / 72.0 * fig.dpi / h_px
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - (hi - lo) * frac, hi)


def panel_fi(ax, d, color, letter, title, subtitle, draw_legend=False):
    """S1c, d: spike count against input current, with the fitted ReLU."""
    ax.scatter(d['I'][::FI_DOT_STRIDE], d['F'][::FI_DOT_STRIDE], s=FI_DOT_PT ** 2,
               facecolor=style.lighter(color, 0.196), edgecolor='none', alpha=FI_DOT_ALPHA,
               zorder=5)
    xs = np.linspace(float(d['I'].min()), float(d['I'].max()), 200)
    ax.plot(xs, np.maximum(0.0, d['gain'] * (xs - d['thr'])), '-', color=style.FIT_COLOR,
            linewidth=DATA_LW, zorder=8, label='Fitted ReLU')
    ax.set_xlabel('Input current (a.u.)')
    ax.set_ylabel('N spikes')
    style.panel_label(ax, letter, title=title, subtitle=subtitle)
    if draw_legend:
        style.legend(ax, loc='upper left')
    ax.text(0.97, 0.04,
            f"R² = {d['r2']:.3f}\ngain = {d['gain']:.2f}\nthreshold = {d['thr']:.3f}",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=style.FS_ANNOT,
            color=INK, linespacing=1.4, zorder=15)


def panel_voltage(ax, d, threshold, color, letter, title, subtitle):
    """S1a, b: membrane potential under a regular input spike train (triangles)."""
    ax.plot(d['t'] * 1e3, d['V'], '-', color=color, linewidth=DATA_LW, zorder=7)
    ax.axhline(threshold, color=style.LEVEL_COLOR, linestyle=style.LEVEL_LS,
               linewidth=style.LEVEL_LW, zorder=3, label='Threshold')
    ist = d['in_spike_t']
    ymax = threshold * 1.12
    ax.scatter(np.asarray(ist) * 1e3, np.full(len(ist), (threshold + ymax) / 2), marker='v',
               s=MARKER_D ** 2, facecolor=INK, edgecolor='none', zorder=12,
               label='Synapse activation')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Membrane potential (a.u.)')
    ax.set_ylim(-0.05, threshold * 1.12)
    style.panel_label(ax, letter, title=title, subtitle=subtitle)


def load_mnist_four(seed=42, skip=10):
    """The ``skip``-th digit 4 in a seeded permutation of the MNIST training set."""
    from torchvision import datasets
    from torchvision.transforms import ToTensor
    train = datasets.MNIST(root=str(DATA.parent / 'datasets'), train=True, download=True,
                           transform=ToTensor())
    found = 0
    for idx in np.random.default_rng(seed).permutation(len(train)):
        img, label = train[int(idx)]
        if label == 4:
            if found == skip:
                return img.squeeze().numpy()
            found += 1


def bernoulli_frames(pixels, ticks_ms, rate_hz=200.0, dt_ms=1.0, seed=42):
    """The input frames the network sees at ``ticks_ms``: a spike with probability
    pixel x rate x dt at every step."""
    rng = np.random.default_rng(seed)
    p = np.clip(pixels * rate_hz * dt_ms * 1e-3, 0.0, 1.0)
    frames = {}
    for t in range(1, max(ticks_ms) + 1):
        frames[t] = (rng.random(p.shape) < p).astype(np.float32)
    return [frames[t] for t in ticks_ms]


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def panel_encoding(fig, slot, letter='a', title='Input encoding', ticks_ms=(1, 25, 50),
                   window_ms=50):
    """Fig. 2a: an MNIST digit and three of the Bernoulli frames drawn from it."""
    img = load_mnist_four()
    inner = slot.subgridspec(6, 3, height_ratios=[2.8, 0.14, 1.40, 2.8, 0.22, 0.45],
                             width_ratios=[1, 1, 1], hspace=0.22, wspace=0.10)
    ax_lbl = style.label_axes(fig, slot)
    style.panel_label(ax_lbl, letter, title=title)

    ax_orig = fig.add_subplot(inner[0, 1])
    ax_orig.imshow(img, cmap='gray', interpolation='nearest').set_rasterized(True)
    bare(ax_orig)
    ax_orig.text(-0.15, 0.5, 'Static\nimage', transform=ax_orig.transAxes, ha='right',
                 va='center', fontsize=style.FS_AXIS, color=INK)

    ax_arrow = fig.add_subplot(inner[2, :])
    ax_arrow.annotate('', xy=(0.5, 0.0), xytext=(0.5, 1.0), xycoords='axes fraction',
                      arrowprops=dict(arrowstyle='->', color=INK, lw=ARROW_LW))
    ax_arrow.text(0.47, 0.5, 'Bernoulli sampling', transform=ax_arrow.transAxes,
                  ha='right', va='center', fontsize=style.FS_AXIS, color=INK)
    ax_arrow.text(0.53, 0.5, r'$p \propto$ pixel intensity', transform=ax_arrow.transAxes,
                  ha='left', va='center', fontsize=style.FS_AXIS, color=INK)
    ax_arrow.axis('off')

    for col, (t, frame) in enumerate(zip(ticks_ms, bernoulli_frames(img, list(ticks_ms)))):
        ax = fig.add_subplot(inner[3, col])
        ax.imshow(frame, cmap='gray', vmin=0, vmax=1, interpolation='nearest').set_rasterized(True)
        bare(ax)
        ax_lab = fig.add_subplot(inner[4, col])
        ax_lab.text(0.5, 1.0, f'$t$ = {t} ms', transform=ax_lab.transAxes, ha='center',
                    va='top', fontsize=style.FS_AXIS, color=INK)
        ax_lab.axis('off')

    ax_bottom = fig.add_subplot(inner[5, :])
    ax_bottom.text(0.5, -1.5, f'three frames from the {window_ms:g} ms window',
                   transform=ax_bottom.transAxes, ha='center', va='center',
                   fontsize=style.FS_AXIS, color=INK)
    ax_bottom.axis('off')


def save(fig, stem):
    style.check_page_margins(fig, stem)
    style.save(fig, stem)


def render_main(agg, bench):
    fig = plt.figure(figsize=FIG_MAIN)
    g = fig.add_gridspec(3, 2)
    panel_encoding(fig, g[0, 0])
    panel_accuracy(fig.add_subplot(g[0, 1]), agg, 'b', 'Classification accuracy',
                   dict(loc='center', ncol=2, handlelength=1.0, handleheight=1.0,
                        columnspacing=1.2, labelspacing=0.35))
    ax_c = fig.add_subplot(g[1, 0])
    ax_d = fig.add_subplot(g[1, 1])
    ax_e = fig.add_subplot(g[2, 0])
    ax_f = fig.add_subplot(g[2, 1])
    chips = chip_idx(bench)
    scaling_panel(ax_c, bench, 'fwd_bwd_ms', 'Time per batch (ms)', 'c', title='Training time',
                  ylim=YLIM_TIME, draw_legend=True, chips=chips)
    ax_c.set_yticks(YTICKS_TIME)
    scaling_panel(ax_d, bench, 'peak_alloc_mb', 'Peak GPU memory (MB)', 'd',
                  title='Memory scaling', ylim=YLIM_MEM, chips=chips)
    ax_d.set_yticks(YTICKS_MEM)
    scaling_panel(ax_e, bench, 'eflop_total', EFLOP_LABEL, 'e', title='Operation count',
                  ylim=YLIM_E, scale=1e-6, chips=chips)
    ax_e.set_yticks(YTICKS_E)
    scaling_panel(ax_f, bench, 'hidden_rate_hz', 'Hidden-layer firing rate (Hz)', 'f',
                  title='Network activity', log=True, chips=chips)
    add_init_activity(ax_f, bench)
    ax_f.set_ylim(top=YMAX_F)
    ax_f.set_yticks(YTICKS_F)
    fig.subplots_adjust(**ADJ_MAIN)
    fit_marker_floor(ax_c)
    fit_marker_floor(ax_d)
    save(fig, 'fig2')


def render_s1(demo):
    fig = plt.figure(figsize=FIG_S1)
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharex=ax_a, sharey=ax_a)
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1], sharex=ax_c, sharey=ax_c)
    fi, volt = demo['fi'], demo['volt']
    thr = demo['meta']['threshold']
    dt_label = r'$\Delta t$ = {:g} ms'.format
    panel_voltage(ax_a, volt['fine'], thr, style.FINE_COLOR, 'a', 'Integration accuracy',
                  dt_label(volt['fine']['dt'] * 1e3))
    panel_voltage(ax_b, volt['coarse'], thr, S1_COARSE_COLOR, 'b', 'Integration accuracy',
                  dt_label(volt['coarse']['dt'] * 1e3))
    panel_fi(ax_c, fi['fine'], style.FINE_COLOR, 'c', 'Fitted FI curve',
             dt_label(fi['fine']['dt'] * 1e3))
    panel_fi(ax_d, fi['coarse'], S1_COARSE_COLOR, 'd', 'Fitted FI curve',
             dt_label(fi['coarse']['dt'] * 1e3), draw_legend=True)
    fig.subplots_adjust(**ADJ_S1)
    save(fig, 'fig2_s1')


def render_s2(agg, sweep):
    fig = plt.figure(figsize=FIG_S2)
    gs = fig.add_gridspec(2, 2)
    axes_a = panel_loss(fig, gs[0, 0], agg, 'MNIST', 'a', 'MNIST losses', draw_legend=True)
    panel_loss(fig, gs[0, 1], agg, 'FashionMNIST', 'b', 'FMNIST losses', sharey=axes_a[0])
    panel_convergence(fig.add_subplot(gs[1, 0]), agg, 'c', 'Convergence')
    panel_lr_sweep(fig, gs[1, 1], sweep, 'd', 'Learning-rate sensitivity')
    fig.subplots_adjust(**ADJ_S2)
    save(fig, 'fig2_s2')


def render_s3(blob):
    fig = plt.figure(figsize=FIG_S3)
    gs = fig.add_gridspec(2, 2)
    ax_time = fig.add_subplot(gs[0, 0])
    ax_mem = fig.add_subplot(gs[0, 1])
    ax_act = fig.add_subplot(gs[1, 0])
    ax_spa = fig.add_subplot(gs[1, 1])

    traj = blob['activity_trajectory']
    Ts = sorted({r['total_steps'] for r in traj})
    for m in ('rateprop', 'surrogate'):
        for T, ls in zip((Ts[0], Ts[-1]), ('-', '--')):
            pts = sorted((r for r in traj if r['method'] == m and r['total_steps'] == T),
                         key=lambda r: r['epoch'])
            ep = np.array([r['epoch'] for r in pts], float)
            hz = np.array([r['rate_hz'] for r in pts], float)
            sd = np.array([r['rate_hz_sd'] for r in pts], float)
            ax_act.fill_between(ep, hz - sd, hz + sd, color=METHOD_BRIGHT[m],
                                alpha=LOSS_BAND_ALPHA, linewidth=0, zorder=4)
            ax_act.plot(ep, hz, linestyle=ls, color=METHOD_BRIGHT[m], linewidth=DATA_LW,
                        marker=SCALING_MARKER, markersize=MARKER_D,
                        markerfacecolor=METHOD_BRIGHT[m], markeredgecolor=METHOD_COLOR[m],
                        markeredgewidth=EDGE_LW, zorder=5, label=f'{METHOD_LABEL[m]}, $T$ = {T}')
    log_y(ax_act)
    ax_act.set_xlabel('Epoch')
    ax_act.set_ylabel('Hidden-layer firing rate (Hz)')
    style.panel_label(ax_act, 'c', title='Activity during training')
    ax_act.set_ylim(top=YMAX_F)
    ax_act.set_yticks(YTICKS_F)
    linestyle_legend(ax_act, (('-', f'$T$ = {Ts[0]}'), ('--', f'$T$ = {Ts[-1]}')),
                     loc='lower right')

    last = [r for r in traj if r['epoch'] == max(r['epoch'] for r in traj)]
    scaling_panel(ax_spa, last, 'active_fraction', 'Fraction of hidden neurons', 'd',
                  title='Population sparsity', ylim=(0, 1))
    scaling_panel(ax_spa, last, 'silent_fraction', 'Fraction of hidden neurons', None,
                  ls='--', add_label=False)
    linestyle_legend(ax_spa, (('-', 'active per image'), ('--', 'never active')),
                     loc='upper right')

    spiking = select_timing(blob['spiking_rows'])
    chips = chip_idx(spiking, (1000, 2000))
    scaling_panel(ax_time, spiking, 'fwd_bwd_ms', 'Time per batch (ms)', 'a',
                  title='Training time', draw_legend=True, chips=chips)
    scaling_panel(ax_mem, spiking, 'peak_alloc_mb', 'Peak GPU memory (MB)', 'b',
                  title='Memory scaling', log=True, chips=chips)
    ax_time.set_ylim(0, None)

    fig.subplots_adjust(**ADJ_S3)
    fit_marker_floor(ax_spa)
    fit_marker_floor(ax_time)
    save(fig, 'fig2_s3')


def main():
    style.apply()
    runs = gather_runs()
    agg = aggregate_runs(runs)
    sweep = {ds: aggregate_lr_sweep(runs, ds) for ds in DATASETS}
    with open(BENCHMARK_PKL, 'rb') as f:
        blob = pickle.load(f)
    bench = add_activity(select_timing(blob['rows']))
    with open(DEMO_PKL, 'rb') as f:
        demo = pickle.load(f)

    render_main(agg, bench)
    render_s1(demo)
    render_s2(agg, sweep)
    render_s3(blob)

    print(f"{'method':10s} {'dataset':14s} {'dt':>8s} {'best_lr':>10s} {'mean':>8s} "
          f"{'std':>8s} {'n':>3s}")
    for method in ('rateprop', 'surrogate'):
        for dataset in DATASETS:
            for dt in sorted(agg[method][dataset]):
                c = agg[method][dataset][dt]
                print(f'{METHOD_LABEL[method]:10s} {dataset:14s} {dt:>8.1e} {c["best_lr"]:>10.0e} '
                      f'{c["mean"]:>7.2f}% {c["std"]:>7.2f}% {c["n"]:>3d}')


if __name__ == '__main__':
    main()
