"""Supplementary Fig. 8: what each technique of Fig. 5 does.

a, receptive fields: each hidden neuron receives a window of 40 neighbouring input
channels (signed initial weights; one neuron's window outlined); b, dropout: a random
set of hidden neurons is silenced for a whole sample (orchid bars over synthetic
activity); c, channel jitter: an SHD sample as recorded and shifted along the channel
axis.

    python paper/fig5/fig5_s8.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'fig3'))
import paper_style as style
from _paths import data
from fig3 import spike_cmap

INK = style.INK
KEPT_COLOR = style.FINE_COLOR
CHANGED_COLOR = '#C170AB'
DROP_BAR_ALPHA = 0.4
SHD_ALPHA = 0.9
FRAME_MS = 10.0
N_CHAN = 140
CHAN_TICKS = [0, 35, 70, 105, 140]
RASTER_VMAX = 2.0
THIN_LW = 0.6
SHD_SAMPLE_IDX = 1685
BLOB_EDGE_CH = 125


def raster(ax, arr, color, x_max, vmax=RASTER_VMAX, zorder=2, alpha=None):
    """A spike raster over [0, x_max] x [0, rows], row 0 at the top."""
    n_rows = arr.shape[0]
    style.spike_imshow(ax, arr, aspect='auto', cmap=spike_cmap(color),
                       norm=PowerNorm(gamma=0.45, vmin=0, vmax=vmax),
                       extent=(0, x_max, n_rows, 0), zorder=zorder, alpha=alpha)
    ax.set_xlim(0, x_max)
    ax.set_ylim(n_rows, 0)


def raster_axes(ax, xlabel, ylabel=None, yticks=CHAN_TICKS):
    ax.set_yticks(yticks)
    ax.tick_params(axis='both', labelsize=style.FS_TICK_DENSE, length=2, pad=1.5)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=style.FS_AXIS)
        style.pin_xlabel(ax)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=style.FS_AXIS, labelpad=2)


def draw_rf(ax, num_hidden=128, num_inputs=N_CHAN, rf_window=40, pick=64, seed=0):
    """Panel a: windows of ``rf_window`` channels whose start moves evenly across the
    input as the neuron index grows, filled with He-initialised weights."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, np.sqrt(2.0 / rf_window), size=(num_inputs, num_hidden)).astype(np.float32)
    mask = np.zeros_like(W, dtype=bool)
    stride = (num_inputs - rf_window) / (num_hidden - 1)
    for i in range(num_hidden):
        start = round(i * stride)
        mask[start:start + rf_window, i] = True
    W = np.where(mask, W, np.nan)
    vmax = float(np.nanmax(np.abs(W)))
    cmap = plt.get_cmap('RdBu').copy()
    cmap.set_bad('white')
    style.spike_imshow(ax, W, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax,
                       extent=(0, num_hidden, num_inputs, 0))

    outline = np.full_like(W, np.nan)
    start = round(pick * stride)
    outline[start:start + rf_window, pick] = 1.0
    outline_cmap = ListedColormap([INK])
    outline_cmap.set_bad(color='none')
    style.spike_imshow(ax, outline, aspect='auto', cmap=outline_cmap, vmin=0, vmax=1,
                       extent=(0, num_hidden, num_inputs, 0), zorder=4)
    ax.set_xlim(0, num_hidden)
    ax.set_ylim(num_inputs, 0)
    ax.set_xticks([0, 32, 64, 96, 128])
    raster_axes(ax, 'Hidden neuron', 'Input channel')
    ax.annotate(f'neuron {pick},\nchannels {start}–{start + rf_window - 1}',
                xy=(pick + 2.0, start + rf_window / 2), xytext=(pick + 20, start - 22),
                fontsize=style.FS_ANNOT, color=INK, ha='left', va='center',
                arrowprops=dict(arrowstyle='->', color=INK, lw=THIN_LW, shrinkA=1.0, shrinkB=1.0))


def draw_dropout(ax, num_hidden=128, T=80, dropout_p=0.15, p_spike=0.05, seed=42):
    """Panel b: random activity, each silenced neuron struck through by a bar."""
    rng = np.random.default_rng(seed)
    spikes = rng.random((T, num_hidden)) < p_spike
    dropped = np.sort(rng.permutation(num_hidden)[:int(round(dropout_p * num_hidden))])
    raster(ax, spikes.T.astype(np.float32), KEPT_COLOR, T, vmax=1.0, zorder=2)
    for r in dropped:
        ax.axhspan(r, r + 1, facecolor=CHANGED_COLOR, alpha=DROP_BAR_ALPHA, linewidth=0, zorder=3)
    ax.set_xticks([0, 20, 40, 60, 80])
    raster_axes(ax, 'Simulation step', 'Hidden neuron', yticks=[0, 32, 64, 96, 128])


def channel_jitter(x, sigma, seed):
    """Shift the [T, channels] sample by round(sigma * N(0, 1)) channels, emptying the
    channels it leaves; returns the shifted copy and the shift."""
    delta = int(round(np.random.default_rng(seed).standard_normal() * sigma))
    out = np.roll(x, shift=delta, axis=-1)
    if delta > 0:
        out[:, :delta] = 0
    elif delta < 0:
        out[:, delta:] = 0
    return out, delta


def draw_jitter(ax_l, ax_r, x, sigma=10.0, seed=54):
    """Panel c: the sample as recorded (left) and shifted (right), one channel axis."""
    shifted, delta = channel_jitter(x, sigma, seed)
    x_max = x.shape[0] * FRAME_MS
    raster(ax_l, x.T, KEPT_COLOR, x_max, alpha=SHD_ALPHA)
    raster_axes(ax_l, None, 'Input channel')
    style.detach_y(ax_l)
    ax_r.annotate(f'shifted by {abs(delta)} channels', xy=(x_max, BLOB_EDGE_CH + delta / 2),
                  xycoords='data', xytext=(-2, 0), textcoords='offset points', ha='right',
                  va='center', fontsize=style.FS_ANNOT, color=INK,
                  bbox=dict(facecolor='white', edgecolor='none', pad=0.3), zorder=6)
    raster(ax_r, shifted.T, CHANGED_COLOR, x_max)
    raster_axes(ax_r, None)
    style.inner_subpanel(ax_r)
    return delta


def main():
    style.apply()
    figsize, adjust = style.grid_figure(2, extra_row_gap_mm=style.SUBTITLE_MM)
    fig = plt.figure(figsize=figsize)
    fig.subplots_adjust(**adjust)
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    row_w_mm = style.FIG_W_MM - 2 * style.PAGE_MARGIN_MM - style.LETTER_LEFT_OF_AXES_MM
    inner = style.subpanel_grid(gs[1, :], 2, panel_w_mm=row_w_mm)
    ax_cl = fig.add_subplot(inner[0, 0])
    ax_cr = fig.add_subplot(inner[0, 1], sharey=ax_cl)

    draw_rf(ax_a)
    style.panel_label(ax_a, 'a', title='Receptive fields')
    draw_dropout(ax_b)
    style.panel_label(ax_b, 'b', title='Dropout')
    with np.load(data('fig5') / f'shd_train{SHD_SAMPLE_IDX}_dt10000us_pool5.npz') as f:
        sample = np.asarray(f['data'], dtype=np.float32)
    delta = draw_jitter(ax_cl, ax_cr, sample)

    ax_c = style.label_axes(fig, gs[1, :])
    style.panel_label(ax_c, 'c', title='Channel jitter',
                      title_pad=style.TITLE_PAD + style.SUBTITLE_H)
    ax_c.set_xlabel('Time (ms)', fontsize=style.FS_AXIS)
    style.pin_xlabel(ax_c)
    for ax, sub in ((ax_cl, 'Original'), (ax_cr, 'Jittered')):
        ax.annotate(sub, xy=(0.5, 1.0), xycoords='axes fraction', xytext=(0, style.TITLE_PAD),
                    textcoords='offset points', ha='center', va='baseline',
                    fontsize=style.FS_SUBTITLE, color=INK)
    # The upper edge of the utterance before the shift, drawn across both sub-panels,
    # and after the shift, in the right one.
    tr = blended_transform_factory(fig.transFigure, ax_cl.transData)
    fig.add_artist(Line2D([ax_cl.get_position().x0, ax_cr.get_position().x1],
                          [BLOB_EDGE_CH, BLOB_EDGE_CH], transform=tr, color=KEPT_COLOR,
                          linestyle='-', linewidth=style.DATA_LW, zorder=5))
    ax_cr.axhline(BLOB_EDGE_CH + delta, color=CHANGED_COLOR, linestyle='-',
                  linewidth=style.DATA_LW, zorder=5)
    style.check_page_margins(fig, 'fig5_s8')
    style.save(fig, 'fig5_s8')


if __name__ == '__main__':
    main()
