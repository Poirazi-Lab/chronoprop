"""Fig. 3: tCP and BPTT on spoken digits (SHD) and spoken commands (SSC).

a, one gradient per sequence against one per time window; b, an SHD sample cut into
time windows; c-f, validation and test accuracy of feedforward (FF) and recurrent (REC)
networks at the 1 ms and 0.1 ms timesteps, 10 seeds per bar. Reads ``fig3_data.pkl``
(``aggregate.py``). Fig. 4 and Supplementary Fig. 7 draw their bars with ``draw_bars``.

    python paper/fig3/fig3.py
"""
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.path import Path as MPath

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paper_style as style
from _paths import data

HERE = Path(__file__).resolve().parent
INK = style.INK
RP_COLOR, SG_COLOR = style.RP_DARK, style.SG_DARK
BELOW_MM = 6.67
SAMPLE_IDX = 9
N_HIDDEN = 256
K_DECLARED = 0.010
COARSE, FINE = r'$\Delta t$ = 1 ms', r'$\Delta t$ = 0.1 ms'

SVG_SPAN = 118.500
SVG_SHAFT_H = 11.162
SVG_HEAD_W = 18.232
SVG_HEAD_L = 16.176
SVG_STROKE = 1.5
SVG_N_BINS = 4
SVG_BIN_GAP = SVG_STROKE
SVG_TICK_H = 25.266
SVG_TICK_DX = SVG_STROKE / 2.0
SIDE_MARGIN = 15.73
B_HEADROOM_MM = 2.0
ROW_LABELS = ('Static', 'Temporal')
A_ARROW_FACE = style.lighter(RP_COLOR, 1 - 0.20)
A_OUTLINE_LW = 0.8
A_CAP_GAP = 1.8
A_ROW_TITLE_GAP = 1.6
A_CAP_FS = 8.0
N_BINS_SHOWN = 4


def block_arrow(ax, x_left, y, length, h, mm):
    """A round-capped arrow with a triangular head of fixed size, ``length`` long."""
    r = h / 2.0
    hl = SVG_HEAD_L * mm
    hw = SVG_HEAD_W * mm
    x_tip = x_left + length
    x_base = x_tip - hl
    x_cap = x_left + r
    k = 0.5522847498 * r  # control-point distance of a cubic Bezier quarter circle
    verts = [(x_base, y + hw / 2), (x_base, y + r), (x_cap, y + r),
             (x_cap - k, y + r), (x_cap - r, y + k), (x_cap - r, y),
             (x_cap - r, y - k), (x_cap - k, y - r), (x_cap, y - r),
             (x_base, y - r), (x_base, y - hw / 2), (x_tip, y), (0, 0)]
    codes = ([MPath.MOVETO] + [MPath.LINETO] * 2 + [MPath.CURVE4] * 6
             + [MPath.LINETO] * 3 + [MPath.CLOSEPOLY])
    ax.add_patch(mpatches.PathPatch(
        MPath(verts, codes), facecolor=A_ARROW_FACE, edgecolor=style.SCHEMATIC_EDGE,
        linewidth=A_OUTLINE_LW, joinstyle='round', zorder=3, clip_on=False))


def window_edge(ax, x, y, mm):
    """A dashed vertical rule at the end of a time window, centred on the arrow."""
    half = SVG_TICK_H * mm / 2.0
    ax.plot([x, x], [y - half, y + half], color=INK, linewidth=style.BIN_RULE_LW,
            dashes=style.bin_rule_dashes(), zorder=2,
            solid_capstyle='butt', dash_capstyle='butt', clip_on=False)


def draw_windows(ax, bottom_mm, x_span_mm, title_bottom_mm):
    """Panel a: one arrow over the whole input against one arrow per time window.

    Coordinates are millimetres inside the panel with y pointing down. The arrows span
    ``x_span_mm``, the lower caption ends ``bottom_mm`` under the panel top, and the
    upper block sits midway between the panel title and the lower block."""
    fig = ax.get_figure()
    pos = ax.get_position()
    W = pos.width * fig.get_figwidth() * 25.4
    H = pos.height * fig.get_figheight() * 25.4
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis('off')

    mm = (W - 2 * SIDE_MARGIN) / SVG_SPAN
    left, right = x_span_mm
    x0 = left + A_OUTLINE_LW / style.PT_PER_MM / 2
    span = right - x0 - SVG_TICK_DX * mm
    xc = (left + right) / 2
    h = SVG_SHAFT_H * mm
    tick_half = SVG_TICK_H * mm / 2
    renderer = fig.canvas.get_renderer()

    def text_height(text, **kw):
        t = ax.text(0, 0, text, va='bottom', **kw)
        v = t.get_window_extent(renderer).height / fig.dpi * 25.4
        t.remove()
        return v

    cap_h = text_height('4 gradient calculations', fontsize=A_CAP_FS)
    title_kw = dict(fontsize=style.FS_TITLE, weight='bold', color=INK, ha='center',
                    clip_on=False)
    title_h = max(text_height(t, fontsize=style.FS_TITLE, weight='bold') for t in ROW_LABELS)
    y_tmp = bottom_mm - cap_h - A_CAP_GAP - tick_half
    cap_dy = tick_half + A_CAP_GAP
    block_h = title_h + A_ROW_TITLE_GAP + 2 * tick_half + A_CAP_GAP + cap_h
    y_binned_top = y_tmp - tick_half - A_ROW_TITLE_GAP - title_h
    y_static = (title_bottom_mm + y_binned_top - block_h) / 2
    y_orig = y_static + title_h + A_ROW_TITLE_GAP + tick_half
    ax.text(xc, y_static, ROW_LABELS[0], va='top', **title_kw)
    ax.text(xc, y_tmp - tick_half - A_ROW_TITLE_GAP, ROW_LABELS[1], va='bottom', **title_kw)

    block_arrow(ax, x0, y_orig, span, h, mm)
    window_edge(ax, x0 + span + SVG_TICK_DX * mm, y_orig, mm)
    ax.text(xc, y_orig + cap_dy, '1 gradient calculation', fontsize=A_CAP_FS,
            ha='center', va='top', color=INK, clip_on=False)

    bin_len = (span - (SVG_N_BINS - 1) * SVG_BIN_GAP * mm) / SVG_N_BINS
    for i in range(SVG_N_BINS):
        xs = x0 + i * (bin_len + SVG_BIN_GAP * mm)
        block_arrow(ax, xs, y_tmp, bin_len, h, mm)
        window_edge(ax, xs + bin_len + SVG_TICK_DX * mm, y_tmp, mm)
    ax.text(xc, bottom_mm, f'{SVG_N_BINS} gradient calculations', fontsize=A_CAP_FS,
            ha='center', va='bottom', color=INK, clip_on=False)


def load_shd_sample(dt_us=10000, k_steps=30, sample_idx=SAMPLE_IDX):
    """(channels x frames image, frame length in ms, label) of the drawn SHD sample."""
    with np.load(data('fig3') / f'fig3_shd_sample_dt{dt_us}us_K{k_steps}_idx{sample_idx}.npz') as d:
        return d['img'], float(d['dt_ms']), int(d['label'])


def spike_cmap(color):
    """From transparent white to ``color``."""
    return LinearSegmentedColormap.from_list(
        'spk', [(1, 1, 1, 0), style.lighter(color, 0.45), color], N=256)


def draw_sample(ax, k_steps=30, n_bins=N_BINS_SHOWN):
    """Panel b: the sample as one raster, cut into time windows by dashed rules."""
    img = load_shd_sample(k_steps=k_steps)[0]
    n_frames = n_bins * k_steps
    n_chan = img.shape[0]
    style.spike_imshow(ax, img[:, :n_frames], aspect='auto', cmap=spike_cmap(style.FINE_COLOR),
                       norm=PowerNorm(gamma=0.45, vmin=0, vmax=2.0),
                       extent=(0, n_frames, n_chan - 0.5, -0.5))
    for b in range(1, n_bins):
        ax.plot([b * k_steps] * 2, [-0.5, n_chan - 0.5], color=INK,
                linewidth=style.BIN_RULE_LW, dashes=style.bin_rule_dashes(),
                dash_capstyle='butt', solid_capstyle='butt', zorder=3, clip_on=False)
    ax.set_yticks([])
    ax.set_ylabel('Input channels', fontsize=style.FS_AXIS, labelpad=2)
    ax.set_xticks([b * k_steps for b in range(n_bins + 1)])
    ax.set_xticklabels(['0', '$K$'] + [f'${b}K$' for b in range(2, n_bins + 1)])
    ax.tick_params(axis='x', labelsize=style.FS_TICK)
    ax.set_xlim(0, n_frames)


def load_table(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def select(records, block, arch, k=None):
    """Validation and test accuracy per seed at the learning rate of ``block`` and
    ``arch`` with the highest mean validation accuracy. ``k`` keeps only runs with that
    time window."""
    recs = [r for r in records if r['block'] == block and r['arch'] == arch
            and r['n'] == N_HIDDEN and (k is None or abs(r['k'] - k) < 1e-9)]
    by_lr = defaultdict(list)
    for r in recs:
        by_lr[r['lr']].append(r)
    rs = by_lr[max(by_lr, key=lambda lr: float(np.mean([r['val'] for r in by_lr[lr]])))]
    vals = np.array([r['val'] for r in rs])
    tests = np.array([r['test'] for r in rs])
    return dict(val_m=float(vals.mean()), test_m=float(tests.mean()),
                vals=vals.tolist(), tests=tests.tolist())


BARS = ((RP_COLOR, 'tCP', True), (style.SG_BRIGHT, 'BPTT', False))
BAR_ALPHA = {RP_COLOR: 0.20, style.SG_BRIGHT: style.tint_alpha(style.SG_BRIGHT)}
DOT_COLORS = {RP_COLOR: (RP_COLOR, style.RP_BRIGHT), style.SG_BRIGHT: (SG_COLOR, style.SG_BRIGHT)}
BAR_W = 0.35


def cells(prefix, ds):
    """(tick label, architecture, tCP block, BPTT block) for the four cells of a panel."""
    return [(f'{arch.upper()}\n{label}', arch, f'{prefix}_{ds}_rp_{dt}', f'{prefix}_{ds}_sg_{dt}')
            for arch in ('ff', 'rec') for dt, label in (('coarse', COARSE), ('fine', FINE))]


def draw_bars(ax, records, cells, letter, title, metric, ylim, yticks, legend_kwargs=None,
              ref_records=None, ref_cells=None, ref_label=None, jitter_seed=0):
    """Mean accuracy per cell and method as a pale bar with an ink rule, every seed a dot.

    ``ref_records`` and ``ref_cells`` mark the mean of a second set of runs on each bar
    with a dashed rule (Fig. 4: the same cells without adaptation)."""
    offsets = (np.arange(len(BARS)) - (len(BARS) - 1) / 2) * BAR_W
    x = np.arange(len(cells))
    rng = np.random.default_rng(jitter_seed)
    for ci, (_label, arch, *blocks) in enumerate(cells):
        for bi, ((color, _name, is_tcp), block) in enumerate(zip(BARS, blocks)):
            k = K_DECLARED if is_tcp else None
            w = select(records, block, arch, k)
            x_pos = x[ci] + offsets[bi]
            mean = w[f'{metric}_m']
            ax.bar(x_pos, mean, BAR_W, facecolor=mcolors.to_rgba(color, BAR_ALPHA[color]),
                   edgecolor='none', linewidth=0)
            ax.plot([x_pos - BAR_W / 2, x_pos + BAR_W / 2], [mean, mean], color=INK,
                    linewidth=style.DATA_LW, solid_capstyle='butt', zorder=13.5)
            seeds = w[f'{metric}s']
            dark, bright = DOT_COLORS[color]
            ax.scatter(x_pos + rng.normal(0, 0.045, size=len(seeds)), seeds, marker='o',
                       s=style.MARKER_PT ** 2, facecolor=bright, edgecolor=dark,
                       linewidth=style.MARKER_EDGE_LW, alpha=style.SCATTER_ALPHA, zorder=12)
            if ref_records is not None:
                ref = select(ref_records, ref_cells[ci][2 + bi], arch, k)[f'{metric}_m']
                ax.plot([x_pos - BAR_W / 2, x_pos + BAR_W / 2], [ref, ref], color=INK,
                        lw=style.REF_LW, ls=style.REF_LS, solid_capstyle='butt', zorder=14)

    style.cut_x_axis(ax, x, style.segment_half(len(cells)))
    ax.set_xticklabels([c[0] for c in cells])
    ax.set_ylim(*ylim)
    ax.set_yticks(list(yticks))
    ax.set_ylabel('Accuracy (%)')
    if legend_kwargs is not None:
        handles = [mlines.Line2D([], [], ls='none', marker='o', markersize=style.MARKER_PT,
                                 markerfacecolor=DOT_COLORS[color][1],
                                 markeredgecolor=DOT_COLORS[color][0],
                                 markeredgewidth=style.MARKER_EDGE_LW)
                   for color, _name, _ in BARS]
        labels = [name for _color, name, _ in BARS]
        if ref_label is not None:
            handles.append(mlines.Line2D([], [], color=INK, lw=style.REF_LW, ls=style.REF_LS))
            labels.append(ref_label)
        style.legend(ax, handles=handles, labels=labels, **legend_kwargs)
    style.panel_label(ax, letter, title=title)


LEGEND = dict(loc='upper left', ncol=1, handlelength=1.2, handleheight=0.9,
              columnspacing=1.0, handletextpad=0.4)


def main():
    style.apply()
    figsize, adjust = style.grid_figure(3, below_axes_mm=BELOW_MM)
    fig = plt.figure(figsize=figsize)
    fig.subplots_adjust(**adjust)
    gs = fig.add_gridspec(3, 2)

    ax_a_lbl = style.label_axes(fig, gs[0, 0])
    style.panel_label(ax_a_lbl, 'a', title='ChronoProp')
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.patch.set_alpha(0)
    for sp in ax_a.spines.values():
        sp.set_visible(False)

    ax_b_lbl = style.label_axes(fig, gs[0, 1])
    style.panel_label(ax_b_lbl, 'b', title='Input binning')
    ax_b_lbl.set_xlabel('Time (bin duration)', fontsize=style.FS_AXIS)
    style.pin_xlabel(ax_b_lbl)
    gs_b = gs[0, 1].subgridspec(
        2, 1, height_ratios=[B_HEADROOM_MM, style.PANEL_H_MM - B_HEADROOM_MM], hspace=0.0)
    ax_b = fig.add_subplot(gs_b[1, 0])
    draw_sample(ax_b)

    records = load_table(HERE / 'fig3_data.pkl')
    panels = [('c', (1, 0), 'SHD validation', 'val', None, 'shd', 0),
              ('d', (1, 1), 'SHD test', 'test', LEGEND, 'shd', 0),
              ('e', (2, 0), 'SSC validation', 'val', None, 'ssc', 0),
              ('f', (2, 1), 'SSC test', 'test', None, 'ssc', 1)]
    axes = {}
    for letter, slot, title, metric, legend_kwargs, ds, jitter_seed in panels:
        ylim, yticks = ((50, 100), range(50, 101, 10)) if ds == 'shd' else ((10, 70), range(10, 71, 10))
        axes[letter] = ax = fig.add_subplot(gs[slot])
        draw_bars(ax, records, cells('fig3v2_final', ds), letter, title, metric, ylim, yticks,
                  legend_kwargs=legend_kwargs, jitter_seed=jitter_seed)

    # Panel a's arrows span panel c's bars and end level with panel b's tick labels;
    # panel b's y label is centred on panel d's tick labels.
    fig.canvas.draw()
    a_box = ax_a.get_window_extent()
    to_mm = 25.4 / fig.dpi
    tick_bottom = min(t.get_window_extent().y0 for t in ax_b.get_xticklabels() if t.get_text())
    bars = [p.get_window_extent() for p in axes['c'].patches if isinstance(p, mpatches.Rectangle)]
    x_span = ((min(e.x0 for e in bars) - a_box.x0) * to_mm,
              (max(e.x1 for e in bars) - a_box.x0) * to_mm)
    d_ticks = [t.get_window_extent() for t in axes['d'].get_yticklabels() if t.get_text()]
    target = (min(e.x0 for e in d_ticks) + max(e.x1 for e in d_ticks)) / 2
    b_box = ax_b.get_window_extent()
    ax_b.yaxis.set_label_coords(-0.05, 0.5)
    fig.canvas.draw()
    e = ax_b.yaxis.label.get_window_extent()
    ax_b.yaxis.set_label_coords(-0.05 + (target - (e.x0 + e.x1) / 2) / b_box.width, 0.5)
    draw_windows(ax_a, bottom_mm=(a_box.y1 - tick_bottom) * to_mm, x_span_mm=x_span,
                 title_bottom_mm=(a_box.y1 - ax_a_lbl.title.get_window_extent().y0) * to_mm)
    style.check_page_margins(fig, 'fig3')
    style.save(fig, 'fig3')


if __name__ == '__main__':
    main()
