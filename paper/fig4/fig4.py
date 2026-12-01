"""Fig. 4: tCP and BPTT on networks of adaptive neurons.

a, the measured and the fitted FI plane of the adaptive neuron (``fi_plane.py``);
b-e, validation and test accuracy on SHD and SSC in the cells of Fig. 3, 10 seeds per
bar; the dashed rules mark Fig. 3's means, the same cells without adaptation. Reads
``fig4_data.pkl`` (``aggregate.py``) and ``fig3/fig3_data.pkl``.

    python paper/fig4/fig4.py
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'fig3'))
import paper_style as style
from fi_plane import load_plane
from fig3 import BELOW_MM, cells, draw_bars, load_table

PLANE_CMAP = LinearSegmentedColormap.from_list(
    'fi_plane', ['#ffffff', style.lighter(style.FINE_COLOR, 0.45), style.FINE_COLOR], N=256)
CBAR_GAP_MM, CBAR_W_MM, CBAR_H_FRAC = 2.6, 2.0, 0.70
CBAR_LABEL_PAD = 8
CBAR_TICKS = (0, 2, 4)
NOTE_X_MM, NOTE_GAP_MM = 2.0, 1.2
SUB_FS, SUB_DX_PT, SUB_DROP_PT = 5.0, -1.3, 1.0
LEGEND = dict(loc='upper center', ncol=2, handlelength=1.2, handleheight=0.9,
              columnspacing=1.0, handletextpad=0.4)


def center_cbar(fig, cax, gutter, panel_y):
    """Centre the colour bar's ink (label, bar and tick labels) in the horizontal span
    ``gutter`` and the vertical span ``panel_y``, both in figure fractions."""
    fig.canvas.draw()
    ink = cax.get_tightbbox(fig.canvas.get_renderer())
    x0, x1 = (v / fig.bbox.width for v in (ink.x0, ink.x1))
    y0, y1 = (v / fig.bbox.height for v in (ink.y0, ink.y1))
    pos = cax.get_position()
    cax.set_position([pos.x0 + 0.5 * (sum(gutter) - (x0 + x1)),
                      pos.y0 + 0.5 * (sum(panel_y) - (y0 + y1)), pos.width, pos.height])


def colorbar(fig, im, cax, ticks, gutter, panel_y):
    cb = fig.colorbar(im, cax=cax, ticks=list(ticks))
    cax.set_title('Spikes', fontsize=style.FS_AXIS, pad=CBAR_LABEL_PAD)
    cb.outline.set_linewidth(mpl.rcParams['axes.linewidth'])
    cb.outline.set_edgecolor(mpl.rcParams['axes.edgecolor'])
    cax.tick_params(labelsize=style.FS_TICK)
    center_cbar(fig, cax, gutter, panel_y)


def note(ax, y_px, pieces):
    """One line of text inside the panel, its top at ``y_px`` (display pixels).

    ``pieces`` are (text, font size, drop in points), set one after another on a common
    baseline so a line can carry a subscript. Returns the pixel y of the lowest ink."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72
    to_ax = ax.transAxes.inverted()
    txt0, fs0, _ = pieces[0]
    _w, h0, d0 = r.get_text_width_height_descent(
        txt0, mpl.font_manager.FontProperties(size=fs0), ismath='$' in txt0)
    base_px = y_px - (h0 - d0)
    x_px = ax.get_window_extent(r).x0 + NOTE_X_MM / 25.4 * fig.dpi
    low = base_px
    for i, (txt, fs, drop) in enumerate(pieces):
        if i and drop:
            x_px += SUB_DX_PT * px_per_pt
        xa, ya = to_ax.transform((x_px, base_px - drop * px_per_pt))
        e = ax.text(xa, ya, txt, transform=ax.transAxes, ha='left', va='baseline',
                    fontsize=fs, color=style.INK, zorder=6).get_window_extent(r)
        x_px = e.x1
        low = min(low, e.y0)
    return low


def draw_fi_plane(ax, plane, field, title, notes, vmax, ylabel=True):
    """The measured (``field='simulated'``) or fitted plane, framed on all four sides."""
    im = style.spike_imshow(
        ax, plane[field].T, origin='lower', aspect='auto',
        extent=[plane['I'][0], plane['I'][-1], plane['w'][0], plane['w'][-1]],
        cmap=PLANE_CMAP, vmin=0.0, vmax=vmax, zorder=0)
    ax.set_xlim(plane['I'][0], plane['I'][-1])
    ax.set_ylim(plane['w'][0], plane['w'][-1])
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(['0', '0.2', '0.4', '0.6', '0.8', '1.0'])
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    for side in ('top', 'right'):
        ax.spines[side].set_visible(True)
    ax.set_xlabel('Input current (a.u.)')
    style.pin_xlabel(ax)
    if ylabel:
        ax.set_ylabel('Bin-mean adaptation $\\bar{w}$ (a.u.)')
    else:
        ax.tick_params(labelleft=False)
    ax.set_title(title, fontproperties=style.TITLE_FONT, loc='center', pad=style.TITLE_PAD)
    fig = ax.figure
    fig.canvas.draw()
    gap_px = NOTE_GAP_MM / 25.4 * fig.dpi
    y = ax.get_window_extent().y1 - gap_px
    for line in notes:
        y = note(ax, y, line) - gap_px
    return im


def draw_planes(fig, gs, plane):
    """Panel a over the first row: measured and fitted plane, the colour bar between."""
    ax_m = fig.add_subplot(gs[0, 0])
    ax_f = fig.add_subplot(gs[0, 1], sharey=ax_m)
    box_m, box_f = ax_m.get_position(), ax_f.get_position()
    fig_w_mm = fig.get_figwidth() * 25.4
    h = CBAR_H_FRAC * box_m.height
    cax = fig.add_axes([box_m.x1 + CBAR_GAP_MM / fig_w_mm, box_m.y0 + 0.5 * (box_m.height - h),
                        CBAR_W_MM / fig_w_mm, h])
    vmax = max(plane['simulated'].max(), plane['fitted'].max())
    dt_ms = plane['dt'] * 1e3
    k_ms = plane['K'] * plane['dt'] * 1e3
    fs = style.FS_ANNOT
    im = draw_fi_plane(ax_m, plane, 'simulated', 'Measured FI plane',
                       [[(f'$\\Delta t$ = {dt_ms:g} ms, $K$ = {k_ms:g} ms', fs, 0)]], vmax)
    draw_fi_plane(ax_f, plane, 'fitted', 'Fitted FI plane',
                  [[('$F = \\max(0,\\,g(I - \\theta$', fs, 0), ('0', SUB_FS, SUB_DROP_PT),
                    ('${}-c\\,\\bar{w}))$', fs, 0)],
                   [(f"R² = {plane['r_squared']:.3f}", fs, 0)]], vmax, ylabel=False)
    colorbar(fig, im, cax, CBAR_TICKS, (box_m.x1, box_f.x0), (box_m.y0, box_m.y1))
    style.panel_label(ax_m, 'a')


def main():
    style.apply()
    figsize, adjust = style.grid_figure(3, below_axes_mm=BELOW_MM)
    fig = plt.figure(figsize=figsize)
    fig.subplots_adjust(**adjust)
    gs = fig.add_gridspec(3, 2)
    draw_planes(fig, gs, load_plane('fine'))

    records = load_table(HERE / 'fig4_data.pkl')
    ref_records = load_table(HERE.parent / 'fig3' / 'fig3_data.pkl')
    panels = [('b', (1, 0), 'SHD validation', 'val', None, 'shd', 0),
              ('c', (1, 1), 'SHD test', 'test', LEGEND, 'shd', 0),
              ('d', (2, 0), 'SSC validation', 'val', None, 'ssc', 0),
              ('e', (2, 1), 'SSC test', 'test', None, 'ssc', 1)]
    for letter, slot, title, metric, legend_kwargs, ds, jitter_seed in panels:
        ylim, yticks = ((50, 100), range(50, 101, 10)) if ds == 'shd' else ((10, 70), range(10, 71, 10))
        draw_bars(fig.add_subplot(gs[slot]), records, cells('fig4v2_final', ds), letter, title,
                  metric, ylim, yticks, legend_kwargs=legend_kwargs,
                  ref_records=ref_records, ref_cells=cells('fig3v2_final', ds),
                  ref_label='No adaptation' if legend_kwargs is not None else None,
                  jitter_seed=jitter_seed)
    style.check_page_margins(fig, 'fig4')
    style.save(fig, 'fig4')


if __name__ == '__main__':
    main()
