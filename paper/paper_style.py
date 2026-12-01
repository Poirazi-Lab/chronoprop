"""The shared style of the paper's figures: fonts, colours, panel geometry and saving.

Every figure is 180 mm wide. Panels, gaps and margins follow one grid, so a panel prints
at the same size in every figure.
"""
import os
import re

import matplotlib

matplotlib.use('Agg')

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D

from _paths import FIGURES

RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 6,
    'axes.labelsize': 7,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'hatch.linewidth': 0.6,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',
    'mathtext.fallback': 'stixsans',
}


def apply():
    plt.rcParams.update(RC)


RP_DARK, RP_BRIGHT = '#384860', '#5f6c7f'
SG_DARK, SG_BRIGHT = '#E1963C', '#E7AB62'
RP_COLOR, SG_COLOR = RP_DARK, SG_DARK
SGP_DARK, SGP_BRIGHT = '#CD5C5C', '#D77C7C'
SGP_COLOR = SGP_DARK

INK = '#333333'
SEPARATOR_COLOR = '#cccccc'
FINE_COLOR = RP_DARK
COARSE_COLOR = '#848e9c'
FIT_COLOR = '#c0392b'
INTACT_COLOR = '#0072B2'
ALTERED_COLOR = FIT_COLOR
SCHEMATIC_EDGE = RP_COLOR
SCHEMATIC_FACE = '#c8d2e0'

REF_LS = (0, (2.4, 1.6))
REF_LW = 0.7
LEVEL_LS = ':'
LEVEL_LW = 1.0
LEVEL_COLOR = '#999999'

TINT_L = 89.0


def _lightness(rgb):
    """CIE L* of an sRGB triple in [0, 1]."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return 116 * y ** (1 / 3) - 16 if y > 0.008856 else 903.3 * y


def tint_alpha(color, target_l=TINT_L):
    """The alpha at which ``color``, drawn over white, reaches lightness ``target_l``."""
    rgb = mcolors.to_rgb(color)
    lo, hi = 0.0, 1.0
    for _ in range(40):
        a = (lo + hi) / 2
        if _lightness([a * c + 1 - a for c in rgb]) > target_l:
            lo = a
        else:
            hi = a
    return round(hi, 3)


def lighter(c, factor=0.55):
    """``c`` mixed with white; ``factor`` 0 keeps it, 1 gives white."""
    r, g, b = mcolors.to_rgb(c)
    return (r + (1 - r) * factor, g + (1 - g) * factor, b + (1 - b) * factor)


LABEL_FONT = FontProperties(family='Arial', weight='bold', size=8)
TITLE_FONT = FontProperties(family='Arial', weight='bold', size=7)
FS_LETTER, FS_TITLE, FS_AXIS, FS_SUBTITLE = 8, 7, 7, 6.5
FS_TICK, FS_TICK_DENSE, FS_ANNOT, FS_LEGEND = 6, 5, 6, 6
TITLE_PAD = 6
SUBTITLE_H = 8.5

DATA_LW = 1.0
MARKER_PT = 4.0
MARKER_EDGE_LW = 1.0
ERR_LW = 0.75
ERR_CAPSIZE = 0
SCATTER_ALPHA = 0.7
BIN_RULE_LW = 0.5
BIN_RULE_DASH_PT = (1.5, 2.0)


def bin_rule_dashes(lw=BIN_RULE_LW):
    return [d / lw for d in BIN_RULE_DASH_PT]


LEGEND_KW = dict(frameon=True, fontsize=FS_LEGEND, facecolor='white',
                 edgecolor=SEPARATOR_COLOR, framealpha=0.9,
                 handlelength=1.4, labelspacing=0.3, borderpad=0.4)
FRAME_LW = 0.8


def legend(ax_or_fig, **kw):
    leg = ax_or_fig.legend(**{**LEGEND_KW, **kw})
    leg.get_frame().set_linewidth(FRAME_LW)
    return leg


MM = 1 / 25.4
PT_PER_MM = 72 / 25.4
FIG_W_MM = 180.0
PAGE_H_MAX_MM = 170.0
PAGE_MARGIN_MM = 4.0
LETTER_DX_MM = 10.5
LETTER_LEFT_OF_AXES_MM = 10.5
TITLE_ABOVE_AXES_MM = 3.98
XLABEL_BELOW_AXES_MM = 8.20
COL_GAP_MM = 23.0
ROW_GAP_MM = 16.0
PANEL_W_MM = (FIG_W_MM - 2 * PAGE_MARGIN_MM - LETTER_LEFT_OF_AXES_MM - COL_GAP_MM) / 2
PANEL_H_MM = (PAGE_H_MAX_MM - 2 * PAGE_MARGIN_MM - TITLE_ABOVE_AXES_MM
              - XLABEL_BELOW_AXES_MM - 2 * ROW_GAP_MM) / 3
SUBTITLE_MM = SUBTITLE_H / 72 * 25.4
AXIS_GAP_MM = (0.5 - 0.4) * PANEL_W_MM / 3  # the gap that x-axis segments of half-width 0.4 leave in a 3-category panel
SUBPANEL_GAP_MM = 2 * AXIS_GAP_MM


def grid_figure(nrows, ncols=2, panel_h_mm=PANEL_H_MM, page_margin_mm=PAGE_MARGIN_MM,
                extra_top_mm=0.0, panel_w_mm=PANEL_W_MM, below_axes_mm=XLABEL_BELOW_AXES_MM,
                extra_row_gap_mm=0.0):
    """(figure size in inches, ``subplots_adjust`` arguments) for a grid of panels.

    The panel letters, titles and x labels end ``page_margin_mm`` from the page edge.
    ``extra_top_mm`` makes room for a subtitle, ``extra_row_gap_mm`` for a second title
    line on the lower rows, and ``below_axes_mm`` for a bottom row whose lowest text is
    not an x label."""
    hspace = (ROW_GAP_MM + extra_row_gap_mm) / panel_h_mm
    top_mm = page_margin_mm + TITLE_ABOVE_AXES_MM + extra_top_mm
    bottom_mm = page_margin_mm + below_axes_mm
    x0_mm = page_margin_mm + LETTER_LEFT_OF_AXES_MM
    x1_mm = FIG_W_MM - page_margin_mm
    gap_mm = (x1_mm - x0_mm - ncols * panel_w_mm) / (ncols - 1) if ncols > 1 else 0.0
    body_mm = nrows * panel_h_mm + (nrows - 1) * hspace * panel_h_mm
    fig_h_mm = top_mm + body_mm + bottom_mm
    return ((FIG_W_MM * MM, fig_h_mm * MM),
            dict(left=x0_mm / FIG_W_MM, right=x1_mm / FIG_W_MM,
                 top=1 - top_mm / fig_h_mm, bottom=bottom_mm / fig_h_mm,
                 hspace=hspace, wspace=gap_mm / panel_w_mm))


def page_margins(fig, dpi=300):
    """The (left, top, right, bottom) margins of ``fig`` in mm: panel letters, titles,
    the rightmost axes and the lowest x label or tick label."""
    old = fig.dpi
    fig.set_dpi(dpi)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    to_mm = FIG_W_MM / W
    axs = [a for a in fig.axes if a.get_visible() and a.axison]
    texts = fig.findobj(lambda a: hasattr(a, 'get_text') and a.get_visible())
    letters = [t for t in texts if re.fullmatch(r'[a-z]\)?', t.get_text() or '')
               and t.get_fontweight() in ('bold', 700)]
    titles = [a.title for a in fig.axes if a.title.get_text()]
    xlabels = [a.xaxis.label for a in axs if a.xaxis.label.get_text()]
    left = min(t.get_window_extent(r).x0 for t in letters) if letters else float('nan')
    top = (H - max(t.get_window_extent(r).y1 for t in titles)) if titles else float('nan')
    right = W - max(a.get_window_extent(r).x1 for a in axs)
    xticks = [t for a in axs for t in a.get_xticklabels() if t.get_visible() and t.get_text()]
    bottoms = [t.get_window_extent(r).y0 for t in xlabels + xticks]
    bottom = min(bottoms) if bottoms else float('nan')
    fig.set_dpi(old)
    return tuple(v * to_mm for v in (left, top, right, bottom))


def check_page_margins(fig, stem, target_mm=PAGE_MARGIN_MM, tol_mm=0.15):
    """Print the four margins and warn if one is off ``target_mm``.

    With ``CHRONOPROP_PAPER_STRICT=1`` it raises instead. Margins depend on the
    matplotlib version through text metrics; the paper used matplotlib 3.10.0."""
    m = page_margins(fig)
    msg = (f'{stem}: margins L {m[0]:.2f}  T {m[1]:.2f}  R {m[2]:.2f}  B {m[3]:.2f} mm'
           f'  (page {FIG_W_MM:.2f} x {fig.get_size_inches()[1] / MM:.2f} mm)')
    print(msg)
    bad = ''.join(s for s, v in zip('LTRB', m) if v == v and abs(v - target_mm) > tol_mm)
    if bad:
        if os.environ.get('CHRONOPROP_PAPER_STRICT') == '1':
            raise ValueError(f'{msg}: side(s) {bad} not at {target_mm} mm')
        print(f'warning: {msg}: side(s) {bad} not at {target_mm} mm '
              f'(matplotlib {matplotlib.__version__}; the paper used 3.10.0)')
    return m


def panel_label(ax, letter, title=None, subtitle=None, letter_x=None, title_pad=TITLE_PAD):
    """Bold panel letter at the upper left, an optional centred title and a lighter
    subtitle under it, all ``title_pad`` points above the axes."""
    sub_h = SUBTITLE_H if subtitle else 0
    dx = -LETTER_DX_MM * PT_PER_MM if letter_x is None else 0
    ax.annotate(letter, xy=(0 if letter_x is None else letter_x, 1.0),
                xycoords='axes fraction', xytext=(dx, title_pad + sub_h),
                textcoords='offset points', ha='left', va='baseline',
                fontproperties=LABEL_FONT)
    if title:
        ax.set_title(title, fontproperties=TITLE_FONT, loc='center', pad=title_pad + sub_h)
    if subtitle:
        ax.annotate(subtitle, xy=(0.5, 1.0), xycoords='axes fraction',
                    xytext=(0, title_pad), textcoords='offset points',
                    ha='center', va='baseline', fontsize=FS_SUBTITLE, color=INK)


def place_panel_letter(fig, letter, axes, title):
    """A panel letter on the baseline of ``title``, LETTER_DX_MM left of the leftmost of
    ``axes`` or further left if their y-axis labels reach past that."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width = fig.bbox.width
    lefts = []
    for ax in axes:
        bb = ax.yaxis.get_tightbbox(renderer)
        ink = (bb.x0 if bb is not None else ax.get_window_extent(renderer).x0) / width
        box = ax.get_window_extent(renderer)
        lefts.append(min(ink, (box.x0 - LETTER_DX_MM / 25.4 * fig.dpi) / width))
    fig.canvas.draw()
    y = title.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height
    return fig.text(min(lefts), y, letter, ha='left', va='bottom', fontproperties=LABEL_FONT)


def label_axes(fig, slot):
    """An invisible axes over ``slot`` that carries the letter, title and x label of a
    panel drawn on several axes."""
    ax = fig.add_subplot(slot, zorder=-2)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return ax


def pin_xlabel(ax, panel_h_mm=PANEL_H_MM):
    """Put the bottom of the x label exactly XLABEL_BELOW_AXES_MM under the axes."""
    ax.xaxis.set_label_coords(0.5, -XLABEL_BELOW_AXES_MM / panel_h_mm)
    ax.xaxis.label.set_verticalalignment('bottom')


def segment_half(n, panel_w_mm=PANEL_W_MM):
    """Half-width, in category units, of each x-axis segment when ``n`` categories share
    a panel, so the gaps between segments are AXIS_GAP_MM wide."""
    return 0.5 - AXIS_GAP_MM / (panel_w_mm / n)


def cut_x_axis(ax, x, half):
    """Draw the x axis as one segment per category, centred on ``x``."""
    ax.set_xticks(x)
    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    spine = ax.spines['bottom']
    spine.set_visible(False)
    for xi in x:
        ax.add_artist(Line2D([xi - half, xi + half], [0, 0],
                             transform=ax.get_xaxis_transform(),
                             color=spine.get_edgecolor(), linewidth=spine.get_linewidth(),
                             solid_capstyle='butt', clip_on=False))


def subpanel_grid(slot, n, panel_w_mm=PANEL_W_MM):
    """One row of ``n`` sub-panels in ``slot``, SUBPANEL_GAP_MM apart."""
    cells = slot.subgridspec(1, 2, wspace=0, width_ratios=(
        AXIS_GAP_MM, panel_w_mm - AXIS_GAP_MM))
    sub_w = (panel_w_mm - AXIS_GAP_MM - (n - 1) * SUBPANEL_GAP_MM) / n
    return cells[0, 1].subgridspec(1, n, wspace=SUBPANEL_GAP_MM / sub_w)


def detach_y(ax):
    """Move the y axis AXIS_GAP_MM out from the axes box."""
    ax.spines['left'].set_position(('outward', AXIS_GAP_MM * PT_PER_MM))


def inner_subpanel(ax):
    """Hide the y axis of a sub-panel that shares the first sub-panel's."""
    ax.tick_params(axis='y', which='both', left=False, labelleft=False)
    ax.spines['left'].set_visible(False)


RASTER_DPI = 1000


def spike_imshow(ax, arr, **kwargs):
    """imshow for a spike raster, rasterized at RASTER_DPI when saved, so PDF viewers
    neither smooth the time bins nor average away single spikes."""
    kwargs.setdefault('interpolation', 'none')
    im = ax.imshow(arr, **kwargs)
    im.set_rasterized(True)
    return im


def _assert_raster_density(fig, pdf_dpi):
    """Refuse to save a raster at fewer dots than it has rows or columns."""
    for im in fig.findobj(AxesImage):
        if not im.get_rasterized() or im.axes is None:
            continue
        box = im.axes.get_position()
        rows, cols = im.get_array().shape[:2]
        native = max(rows / (box.height * fig.get_figheight()),
                     cols / (box.width * fig.get_figwidth()))
        if native > pdf_dpi:
            raise ValueError(f'a {rows} x {cols} raster needs {native:.0f} dpi, '
                             f'more than RASTER_DPI = {pdf_dpi}')


def save(fig, stem, dpi=300, pdf_dpi=RASTER_DPI):
    """Write ``paper/figures/<stem>.pdf`` and ``.png`` at the exact canvas size."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    pdf, png = FIGURES / f'{stem}.pdf', FIGURES / f'{stem}.png'
    if any(a.get_rasterized() for a in fig.findobj()):
        _assert_raster_density(fig, pdf_dpi)
        fig.savefig(pdf, dpi=pdf_dpi)
    else:
        fig.savefig(pdf)
    fig.savefig(png, dpi=dpi)
    print(f'wrote {pdf}')
    print(f'wrote {png}')
    return pdf, png
