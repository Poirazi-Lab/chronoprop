"""Fig. 5: test accuracy against parameter count for the networks built with the
techniques, on SHD (a) and SSC (b).

One curve per hidden size N, one point per recurrent density REC (labelled under or
over its marker), error bars ± 1 SD over 10 seeds; diamonds are published models.
Reads ``fig5_data.pkl`` (``aggregate.py``).

    python paper/fig5/fig5.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import FixedLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paper_style as style

WIDTH_TINT = {2048: 0.0, 1024: 0.15, 512: 0.3, 256: 0.45, 128: 0.6}
MARKER = {128: 'o', 256: '^', 512: 's', 1024: 'p', 2048: 'h'}
LIT_MARKER = 'D'
TITLES = {'SHD': 'Spiking Heidelberg Digits (SHD)', 'SSC': 'Spiking Speech Commands (SSC)'}
LETTERS = {'SHD': 'a', 'SSC': 'b'}
X_AXIS = {
    'SHD': ([1e4, 2e4, 5e4, 1e5, 2e5, 5e5], (6.0e3, 6.5e5)),
    'SSC': ([2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6], (1.5e4, 6.0e6)),
}
Y_AXIS = {'SHD': ((72, 96), (75, 80, 85, 90, 95)), 'SSC': ((40, 86), (40, 50, 60, 70, 80))}
ACC_REF = {'SHD': 90.0, 'SSC': 70.0}

# (name, parameters, accuracy, SD or None, side of the label)
LITERATURE = {
    'SHD': [
        ('BHRF', 1.0e5, 92.7, 0.7, 'above'),
        ('SE-adLIF (1 layer)', 37.5e3, 93.18, 0.74, 'above'),
        ('SE-adLIF (2 layers)', 0.45e6, 93.79, 0.76, 'above'),
    ],
    'SSC': [
        ('LIF', 1.7e6, 75.23, None, 'right'),
        ('ALIF', 0.78e6, 74.2, None, 'above'),
        ('RadLIF', 3.9e6, 77.4, None, 'below'),
        ('cAdLIF', 0.35e6, 77.5, None, 'above'),
        ('DCLS-Delays', 2.5e6, 80.69, 0.21, 'right'),
        ('EF-adLIF (2 layers)', 1.6e6, 79.80, 0.18, 'left'),
        ('SE-adLIF (2 layers)', 1.6e6, 80.44, 0.26, 'above'),
    ],
}
REC_LABEL_DY_PT = 1.5
REC_LABEL_COLOR = '#555555'
REC_LABEL_ABOVE = {('SSC', 512, 1.0), ('SSC', 2048, 0.25)}
REC_LABEL_HALO_PT = 2.5
LIT_LABEL_DY_PT = 1.5
LIT_LABEL_CLEAR_DEC = 0.04
LIT_LABEL_NUDGE_PT = {('SSC', 'EF-adLIF (2 layers)'): 0.81}


def marker_geometry(marker):
    """(largest extent, area) of a marker's outline at unit size."""
    ms = MarkerStyle(marker)
    v = ms.get_path().transformed(ms.get_transform()).vertices
    area = 0.5 * abs(np.dot(v[:, 0], np.roll(v[:, 1], 1)) - np.dot(v[:, 1], np.roll(v[:, 0], 1)))
    return np.ptp(v, axis=0).max(), area


def marker_size(marker):
    """The largest size at which ``marker`` exceeds the MARKER_PT circle neither in
    width, height nor area."""
    reach_o, area_o = marker_geometry('o')
    reach, area = marker_geometry(marker)
    return style.MARKER_PT * min(reach_o / reach, np.sqrt(area_o / area))


def marker_reach_pt(marker, side):
    """How far ``marker`` reaches from its centre towards ``side``, outline included."""
    ms = MarkerStyle(marker)
    v = ms.get_path().transformed(ms.get_transform()).vertices
    reach = {'above': v[:, 1].max(), 'below': -v[:, 1].min(),
             'right': v[:, 0].max(), 'left': -v[:, 0].min()}[side]
    return marker_size(marker) * reach + style.MARKER_EDGE_LW / 2


def width_style(n):
    """(face, edge) colour of hidden size N."""
    t = WIDTH_TINT[n]
    return style.lighter(style.RP_BRIGHT, t), style.lighter(style.RP_COLOR, t)


def x_axis(ax, ds):
    ticks, lim = X_AXIS[ds]
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([f'{t / 1e6:g}M' if t >= 1e6 else f'{t / 1e3:g}k' for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(*lim)
    ax.set_xlabel('Parameters')
    ax.set_ylabel('Test accuracy (%)')
    style.pin_xlabel(ax)


def place_rec_labels(ax, rec_labels):
    """Move each density label clear of its error bar and its marker."""
    pt_per_px = 72.0 / ax.figure.dpi
    for lab, p, m, s, above, marker in rec_labels:
        y0, y1 = ax.transData.transform([(p, m), (p, m - s)])[:, 1]
        bar_pt = (y0 - y1) * pt_per_px
        dy = REC_LABEL_DY_PT + max(0.0, marker_reach_pt(marker, 'above' if above else 'below')
                                   - bar_pt)
        lab.xyann = (0, dy if above else -dy)


def place_lit_labels(ax, lit_labels):
    """Move each published model's label clear of its marker and error bar, and for
    labels above, of our error bars within LIT_LABEL_CLEAR_DEC decades."""
    pt_per_px = 72.0 / ax.figure.dpi

    def to_pt(p, y0, dy):
        return (ax.transData.transform((p, y0 + dy))[1]
                - ax.transData.transform((p, y0))[1]) * pt_per_px

    for lab, side, p, acc, pm, reach, nudge in lit_labels:
        r_pt = marker_reach_pt(LIT_MARKER, side)
        if side in ('left', 'right'):
            dx = r_pt + LIT_LABEL_DY_PT
            lab.xyann = (dx if side == 'right' else -dx, nudge)
            continue
        dy = max([r_pt, to_pt(p, acc, pm)] + [to_pt(p, acc, d) for d in reach]) + LIT_LABEL_DY_PT
        lab.xyann = (0, dy if side == 'above' else -dy)


def draw_dataset(ax, ds, cells):
    ax.axhline(ACC_REF[ds], color=style.LEVEL_COLOR, linestyle=style.LEVEL_LS,
               linewidth=style.LEVEL_LW, zorder=1)
    rec_labels, lit_labels = [], []
    for n in sorted({n for n, _ in cells}, reverse=True):
        face, edge = width_style(n)
        pts = sorted((x['params'], rec, x['test']) for (nn, rec), x in cells.items() if nn == n)
        ax.errorbar([p for p, _, _ in pts], [t[0] for _, _, t in pts],
                    yerr=[t[1] for _, _, t in pts], fmt='-' + MARKER[n], color=face,
                    linewidth=style.DATA_LW, markersize=marker_size(MARKER[n]),
                    markerfacecolor=face, markeredgecolor=edge,
                    markeredgewidth=style.MARKER_EDGE_LW, ecolor=edge, elinewidth=style.ERR_LW,
                    capsize=style.ERR_CAPSIZE, zorder=3)
        for p, rec, (m, s) in pts:
            above = (ds, n, rec) in REC_LABEL_ABOVE
            lab = ax.annotate('1.0' if rec == 1 else f'{rec:g}', xy=(p, m + s if above else m - s),
                              xytext=(0, REC_LABEL_DY_PT if above else -REC_LABEL_DY_PT),
                              textcoords='offset points', ha='center',
                              va='bottom' if above else 'top', fontsize=style.FS_ANNOT,
                              fontweight='bold', color=REC_LABEL_COLOR, zorder=4,
                              path_effects=[patheffects.withStroke(linewidth=REC_LABEL_HALO_PT,
                                                                   foreground='white')])
            rec_labels.append((lab, p, m, s, above, MARKER[n]))

    for name, params, acc, pm, side in LITERATURE[ds]:
        ax.errorbar([params], [acc], yerr=None if pm is None else [pm], fmt=LIT_MARKER,
                    color=style.SG_BRIGHT, markersize=marker_size(LIT_MARKER),
                    markerfacecolor=style.SG_BRIGHT, markeredgecolor=style.SG_COLOR,
                    markeredgewidth=style.MARKER_EDGE_LW, ecolor=style.SG_COLOR,
                    elinewidth=style.ERR_LW, capsize=style.ERR_CAPSIZE, zorder=2.5)
        reach = ([x['test'][0] + x['test'][1] - acc for x in cells.values()
                  if abs(np.log10(x['params'] / params)) < LIT_LABEL_CLEAR_DEC]
                 if side == 'above' else [])
        ha, va = {'above': ('center', 'bottom'), 'below': ('center', 'top'),
                  'left': ('right', 'center'), 'right': ('left', 'center')}[side]
        lab = ax.annotate(name, xy=(params, acc), xytext=(0, 0), textcoords='offset points',
                          ha=ha, va=va, fontsize=style.FS_ANNOT, color='black', zorder=6)
        lit_labels.append((lab, side, params, acc, pm or 0.0, reach,
                           LIT_LABEL_NUDGE_PT.get((ds, name), 0.0)))

    x_axis(ax, ds)
    ylim, yticks = Y_AXIS[ds]
    ax.set_ylim(*ylim)
    ax.set_yticks(list(yticks))
    place_rec_labels(ax, rec_labels)
    place_lit_labels(ax, lit_labels)
    style.panel_label(ax, LETTERS[ds], title=TITLES[ds])


def draw_key(ax, widths):
    """One key for both panels: every hidden size, widest first, then published models."""
    def handle(marker, face, edge):
        return Line2D([], [], linestyle='None', marker=marker, markersize=marker_size(marker),
                      markerfacecolor=face, markeredgecolor=edge,
                      markeredgewidth=style.MARKER_EDGE_LW)
    widths = sorted(widths, reverse=True)
    handles = [handle(MARKER[n], *width_style(n)) for n in widths]
    handles.append(handle(LIT_MARKER, style.SG_BRIGHT, style.SG_COLOR))
    style.legend(ax, handles=handles, labels=[f'N = {n}' for n in widths] + ['Published'],
                 loc='lower right', title='Hidden neurons', title_fontsize=style.FS_LEGEND,
                 handlelength=1.0)


def main():
    style.apply()
    with open(HERE / 'fig5_data.pkl', 'rb') as f:
        table = pickle.load(f)
    figsize, adjust = style.grid_figure(2, ncols=1)
    fig = plt.figure(figsize=figsize)
    fig.subplots_adjust(**adjust)
    gs = fig.add_gridspec(2, 1)
    axes = {}
    for i, ds in enumerate(('SHD', 'SSC')):
        axes[ds] = fig.add_subplot(gs[i, 0])
        draw_dataset(axes[ds], ds, table[ds])
        (n, rec), best = max(table[ds].items(), key=lambda kv: kv[1]['test'][0])
        print(f"({LETTERS[ds]}) {ds}: {len(table[ds])} cells; best N={n} REC={rec:g} "
              f"{best['test'][0]:.2f} ± {best['test'][1]:.2f} at {best['params']:,} params")
    draw_key(axes['SSC'], {n for ds in table for n, _ in table[ds]})
    fig.align_ylabels(fig.axes)
    style.check_page_margins(fig, 'fig5')
    style.save(fig, 'fig5')


if __name__ == '__main__':
    main()
