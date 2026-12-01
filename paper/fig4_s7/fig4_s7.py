"""Supplementary Fig. 7: tCP and BPTT on networks of two-compartment neurons (addSHD).

a, the addSHD task: an English digit drives the somata, a German digit the dendrites,
and the label is their sum; b, the neuron's measured FI plane (``fi_plane_dend.py``);
c-d, validation and test accuracy in the cells of Fig. 3, 10 seeds per bar.

    python paper/fig4_s7/fig4_s7.py
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / 'fig4', HERE.parent / 'fig3', HERE.parent, HERE):
    sys.path.insert(0, str(p))
import paper_style as style
from aggregate import load
from fi_plane_dend import load_plane
from fig3 import BELOW_MM, COARSE, FINE, K_DECLARED, N_HIDDEN, draw_bars
from fig4 import CBAR_H_FRAC, CBAR_W_MM, NOTE_GAP_MM, NOTE_X_MM, PLANE_CMAP, colorbar

CBAR_STRIP_MM = 11.0
CBAR_TICKS = (0, 1, 2, 3, 4, 5)
CURRENT_TICKS = (0, 0.2, 0.4, 0.6, 0.8, 1.0)

TASK_SOMA_D = 14.0
TASK_DEND_W, TASK_DEND_H = 6.5, 17.5
TASK_DEND_R = 2.8
TASK_NECK = 3.5
TASK_NECK_W = 1.5
TASK_ARROW = 10.5
TASK_GAP = 0.8
TASK_LABEL_GAP = 1.5
TASK_LINE_PITCH = 3.3
TASK_BOX_W, TASK_BOX_H = 10.5, 8.0
TASK_NOTE_GAP = 1.8
TASK_DROP = 1.5
TASK_LW = 0.6
TASK_DASH_PT = (2.0, 1.5)
TASK_ARROWSTYLE = '-|>,head_length=0.35,head_width=0.16'
TASK_EDGE = style.INK
TASK_FACE = '#ececec'
TASK_ARROW_COLOR = style.lighter(style.INK, 0.3)
TASK_INPUTS = (('“Drei”', '(German 3)'), ('“Four”', '(English 4)'))

BLOCK = 'dendk10_final_{method}_{dt}'
CELLS = [(f'{arch.upper()}\n{label}', arch, BLOCK.format(method='rp', dt=dt),
          BLOCK.format(method='sg', dt=dt))
         for arch in ('ff', 'rec') for dt, label in (('coarse', COARSE), ('fine', FINE))]
LEGEND = dict(loc='upper left', ncol=1, handlelength=1.2, handleheight=0.9,
              columnspacing=1.0, handletextpad=0.4)


def records():
    """The runs as the records ``fig3.draw_bars`` reads."""
    return [dict(block=BLOCK.format(method=method, dt=dt), arch=arch, n=N_HIDDEN, lr=lr,
                 k=K_DECLARED, val=r['val'], test=r['test'])
            for (method, arch, dt), rungs in sorted(load().items())
            for lr, runs in rungs.items() for r in runs.values()]


def draw_task(ax):
    """Panel a, drawn in millimetres: two digits into the two compartments, their sum out."""
    fig = ax.get_figure()
    pos = ax.get_position()
    W = pos.width * fig.get_figwidth() * 25.4
    H = pos.height * fig.get_figheight() * 25.4
    ax.set_xlim(-W / 2, W / 2)
    ax.set_ylim(-H / 2, H / 2)
    ax.axis('off')
    r = TASK_SOMA_D / 2
    y_dend = r + TASK_NECK + TASK_DEND_H / 2
    ink = []

    ink.append(ax.add_patch(mpatches.Circle(
        (0, 0), r, facecolor=TASK_FACE, edgecolor=TASK_EDGE, linewidth=TASK_LW, zorder=2)))
    ink.append(ax.add_patch(mpatches.FancyBboxPatch(
        (-TASK_DEND_W / 2, r + TASK_NECK), TASK_DEND_W, TASK_DEND_H,
        boxstyle=f'round,pad=0,rounding_size={TASK_DEND_R}',
        facecolor=TASK_FACE, edgecolor=TASK_EDGE, linewidth=TASK_LW, zorder=2)))
    neck = dict(xy=(-TASK_NECK_W / 2, r - 1.0), width=TASK_NECK_W, height=TASK_NECK + 2.0)
    ax.add_patch(mpatches.Rectangle(**neck, facecolor=TASK_FACE, edgecolor=TASK_EDGE,
                                    linewidth=TASK_LW, zorder=1))
    # A borderless fill over the neck's ends hides the outlines where it joins the
    # soma and the dendrite.
    lw_mm = TASK_LW / style.PT_PER_MM
    ax.add_patch(mpatches.Rectangle(
        (neck['xy'][0] + lw_mm / 2, neck['xy'][1]), TASK_NECK_W - lw_mm,
        neck['height'], facecolor=TASK_FACE, edgecolor='none', zorder=2.5))
    ax.text(0, 0, 'Soma', ha='center', va='center', fontsize=style.FS_TICK,
            color=style.INK, zorder=3)
    ax.text(0, y_dend, 'Dendrite', ha='center', va='center', rotation=90,
            fontsize=style.FS_TICK, color=style.INK, zorder=3)

    def arrow(x0, x1, y):
        ink.append(ax.add_patch(mpatches.FancyArrowPatch(
            (x0, y), (x1, y), arrowstyle=TASK_ARROWSTYLE, mutation_scale=7,
            color=TASK_ARROW_COLOR, linewidth=TASK_LW, joinstyle='round',
            shrinkA=0, shrinkB=0, zorder=2)))

    x_tail = -r - TASK_GAP - TASK_ARROW
    labels, ys = [], (y_dend, 0.0)
    for (word, gloss), y, x_tip in zip(TASK_INPUTS, ys,
                                       (-TASK_DEND_W / 2 - TASK_GAP, -r - TASK_GAP)):
        arrow(x_tail, x_tip, y)
        labels.append((
            ax.text(0, y + TASK_LINE_PITCH, word, ha='center', va='baseline',
                    fontsize=style.FS_AXIS, fontweight='bold', fontstyle='italic',
                    color=style.INK),
            ax.text(0, y, gloss, ha='center', va='baseline', fontsize=style.FS_AXIS,
                    color=style.INK)))
    fig.canvas.draw()
    to_mm = ax.transData.inverted()

    def extent(artists):
        return mpl.transforms.Bbox.union(
            [a.get_window_extent() for a in artists]).transformed(to_mm)

    # Centre each two-line input label on its arrow, all labels in one column.
    x_label = x_tail - TASK_LABEL_GAP - max(extent(p).width for p in labels) / 2
    for pair, y in zip(labels, ys):
        bb = extent(pair)
        dy = y - (bb.y0 + bb.height / 2)
        for t in pair:
            t.set_position((x_label, t.get_position()[1] + dy))
        ink += pair

    x_box = r + 2 * TASK_GAP + TASK_ARROW
    arrow(r + TASK_GAP, x_box - TASK_GAP, 0.0)
    ink.append(ax.add_patch(mpatches.Rectangle(
        (x_box, -TASK_BOX_H / 2), TASK_BOX_W, TASK_BOX_H, facecolor='none',
        edgecolor=style.INK, linewidth=TASK_LW,
        linestyle=(0, [d / TASK_LW for d in TASK_DASH_PT]), zorder=2)))
    ink.append(ax.text(x_box + TASK_BOX_W / 2, 0, '7', ha='center', va='center',
                       fontsize=style.FS_AXIS, fontweight='bold', fontstyle='italic',
                       color=style.INK))
    ink.append(ax.text(x_box + TASK_BOX_W / 2, TASK_BOX_H / 2 + TASK_NOTE_GAP, 'Target',
                       ha='center', va='bottom', fontsize=style.FS_AXIS, color=style.INK))

    # Centre the drawing vertically in the panel, TASK_DROP below the middle.
    fig.canvas.draw()
    bb = extent(ink)
    y_mid = bb.y0 + bb.height / 2 + TASK_DROP
    ax.set_ylim(y_mid - H / 2, y_mid + H / 2)
    style.panel_label(ax, 'a', title='addSHD task')


def draw_plane(fig, slot, plane):
    """Panel b: the measured plane with its colour bar inside the panel's right edge."""
    box = fig.add_subplot(slot).get_position()
    fig.axes[-1].remove()
    mm = 1 / (fig.get_figwidth() * 25.4)
    w_img = box.width - CBAR_STRIP_MM * mm
    ax = fig.add_axes([box.x0, box.y0, w_img, box.height])
    h = CBAR_H_FRAC * box.height
    cax = fig.add_axes([box.x0 + w_img, box.y0 + 0.5 * (box.height - h), CBAR_W_MM * mm, h])

    grid, I_s, I_d = plane['simulated'], plane['I_s'], plane['I_d']
    im = style.spike_imshow(ax, grid.T, origin='lower', aspect='auto',
                            extent=[I_s[0], I_s[-1], I_d[0], I_d[-1]],
                            cmap=PLANE_CMAP, vmin=0.0, vmax=grid.max(), zorder=0)
    ax.set_xlim(I_s[0], I_s[-1])
    ax.set_ylim(I_d[0], I_d[-1])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(CURRENT_TICKS)
        axis.set_ticklabels(['0', '0.2', '0.4', '0.6', '0.8', '1.0'])
    for side in ('top', 'right'):
        ax.spines[side].set_visible(True)
    ax.set_xlabel('Somatic current (a.u.)')
    style.pin_xlabel(ax)
    ax.set_ylabel('Dendritic current (a.u.)')
    style.panel_label(ax, 'b', title='Measured FI plane')

    fig.canvas.draw()
    ax_box = ax.get_window_extent()
    px_per_mm = fig.dpi / 25.4
    ax.text(NOTE_X_MM * px_per_mm / ax_box.width, NOTE_GAP_MM * px_per_mm / ax_box.height,
            f"$\\Delta t$ = {plane['dt'] * 1e3:g} ms\n$K$ = {plane['K'] * plane['dt'] * 1e3:g} ms\n"
            f"R² = {plane['r_squared']:.3f}",
            transform=ax.transAxes, ha='left', va='bottom', fontsize=style.FS_ANNOT,
            color=style.INK, linespacing=1.3, zorder=6)
    fig.canvas.draw()
    colorbar(fig, im, cax, CBAR_TICKS, (box.x0 + w_img, box.x1), (box.y0, box.y1))


def main():
    style.apply()
    figsize, adjust = style.grid_figure(2, below_axes_mm=BELOW_MM)
    fig = plt.figure(figsize=figsize)
    fig.subplots_adjust(**adjust)
    gs = fig.add_gridspec(2, 2)
    draw_task(fig.add_subplot(gs[0, 0]))
    draw_plane(fig, gs[0, 1], load_plane('fine'))
    runs = records()
    for letter, slot, title, metric, legend_kwargs in (
            ('c', (1, 0), 'addSHD validation', 'val', None),
            ('d', (1, 1), 'addSHD test', 'test', LEGEND)):
        draw_bars(fig.add_subplot(gs[slot]), runs, CELLS, letter, title, metric,
                  (10, 80), range(10, 81, 10), legend_kwargs=legend_kwargs)
    style.check_page_margins(fig, 'fig4_s7')
    style.save(fig, 'fig4_s7')


if __name__ == '__main__':
    main()
