"""Supplementary Fig. 4: what the simulation timestep changes.

a, one SHD utterance framed at the 0.1 ms and the 1 ms timestep and cut into the same
10 ms time windows (one window holds 100 ms of audio: one audio frame is presented per
simulation step); b, the neuron's measured FI curve over one time window with the
fitted ReLU, at both timesteps; c, R² of the fit against the window length. The FI
curves are measured here with the ``chronoprop`` package and written to
``fig3_s4_fi.pkl``, which ``fig3_stats.py`` checks against the fits the runs recorded.

    python paper/fig3/fig3_s4.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import PowerNorm

from chronoprop.fi import drive_scale, fit_relu, measure_fi_curve
from chronoprop.neurons import LIF

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paper_style as style
from fig3 import load_shd_sample, spike_cmap

INK = style.INK
THRESHOLD, RESET, R_MEM = 1.0, 0.0, 5.0
TAU_MEM, TAU_SYN = 10e-3, 2e-3
FI_MAX_CURRENT, FI_NUM_CURRENTS = 1.0, 201
K_DECLARED = 10e-3
DT_COARSE, DT_FINE = 1e-3, 1e-4
DTUS_COARSE, DTUS_FINE = 10000, 1000
K_SWEEP_MS = (2.0, 3.0, 4.0, 5.0, 6.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0)
K_PLOT_MS = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)
FINE_RASTER_COLOR = '#000000'
DOT_STRIDE = 4
FACE_LIFT = 0.196
DOT_PT = 5.0
DOT_ALPHA = 0.6
DOT_XPAD = 0.04


def fi_curve(dt, k_ms):
    """The measured FI curve over one window of ``k_ms`` and its ReLU fit."""
    steps = int(round(k_ms * 1e-3 / dt))
    neuron = LIF(threshold=THRESHOLD, reset=RESET, R=R_MEM, tau_mem=TAU_MEM, tau_syn=TAU_SYN,
                 dt=dt, device=torch.device('cpu'))
    I, F = measure_fi_curve(neuron, num_steps=steps, max_current=FI_MAX_CURRENT,
                            num_currents=FI_NUM_CURRENTS)
    Fn = np.asarray(F.cpu()).ravel().astype(float)
    In = np.asarray(I.cpu()).ravel().astype(float)
    if Fn.max() < 1:
        return dict(k_ms=k_ms, dt=dt, steps=steps, I=In, F=Fn, max_spikes=0.0, r2=np.nan,
                    rel_mae=np.nan, gain=np.nan, thr=np.nan, fi_scale=np.nan)
    fit = fit_relu(I, F)
    return dict(k_ms=k_ms, dt=dt, steps=steps, I=In, F=Fn, max_spikes=float(Fn.max()),
                r2=float(fit['r_squared']), rel_mae=float(fit['relative_mae']),
                gain=float(fit['fitted_gain']), thr=float(fit['fitted_threshold']),
                fi_scale=float(drive_scale(steps, dt, TAU_SYN)))


def fi_sweep():
    sweep = {name: [fi_curve(dt, k_ms) for k_ms in K_SWEEP_MS]
             for name, dt in (('coarse', DT_COARSE), ('fine', DT_FINE))}
    with open(HERE / 'fig3_s4_fi.pkl', 'wb') as f:
        pickle.dump(sweep, f)
    return sweep


def last_active_window(img, frames_per_window):
    """The number of windows up to the last one holding 5% of the busiest window's events."""
    totals = np.array([img[:, b * frames_per_window:(b + 1) * frames_per_window].sum()
                       for b in range(img.shape[1] // frames_per_window)])
    return int(np.nonzero(totals >= 0.05 * totals.max())[0][-1]) + 1


def draw_rasters(ax_fine, ax_coarse):
    """Panel a, on a shared axis of audio time."""
    n_bin_coarse = int(round(K_DECLARED / DT_COARSE))
    n_bin_fine = int(round(K_DECLARED / DT_FINE))
    img_c, dtms_c, _ = load_shd_sample(dt_us=DTUS_COARSE, k_steps=n_bin_coarse)
    img_f, dtms_f, _ = load_shd_sample(dt_us=DTUS_FINE, k_steps=n_bin_fine)
    bin_audio_ms = n_bin_coarse * dtms_c
    n_bins = max(last_active_window(img_c, n_bin_coarse), last_active_window(img_f, n_bin_fine))
    end_ms = n_bins * bin_audio_ms

    for ax, img, dtms, sim_ms, color in (
            (ax_fine, img_f, dtms_f, DT_FINE * 1e3, FINE_RASTER_COLOR),
            (ax_coarse, img_c, dtms_c, DT_COARSE * 1e3, style.COARSE_COLOR)):
        ncol = min(img.shape[1], int(round(end_ms / dtms)))
        sub = img[:, :ncol]
        style.spike_imshow(ax, sub, aspect='auto', origin='upper', cmap=spike_cmap(color),
                           norm=PowerNorm(gamma=0.45, vmin=0, vmax=max(1.0, sub.max())),
                           extent=(0, ncol * dtms, sub.shape[0], 0))
        for b in range(1, n_bins):
            ax.axvline(b * bin_audio_ms, color=INK, lw=style.BIN_RULE_LW,
                       dashes=style.bin_rule_dashes(), dash_capstyle='butt', zorder=3)
        ax.set_xlim(0, end_ms)
        ax.set_ylim(sub.shape[0], 0)
        ax.set_yticks([0, 700])
        ax.set_yticklabels(['1', '700'])
        ax.set_ylabel('Input channels', labelpad=2)
        ax.set_xlabel('Audio time (ms)')
        style.pin_xlabel(ax)
        ax.annotate(f'$\\Delta t$ = {sim_ms:g} ms, audio frame = {dtms:g} ms',
                    xy=(0.5, 1.0), xycoords='axes fraction', xytext=(0, style.TITLE_PAD),
                    textcoords='offset points', ha='center', va='baseline',
                    fontsize=style.FS_SUBTITLE, color=INK)

    y_span = 0.075 * img_f.shape[0]
    ax_fine.annotate('', xy=(0, y_span), xytext=(bin_audio_ms, y_span), annotation_clip=False,
                     zorder=6, arrowprops=dict(arrowstyle='<->', color=INK, lw=0.5,
                                               mutation_scale=6, shrinkA=0.0, shrinkB=0.0))
    ax_fine.text(bin_audio_ms * 1.08, y_span, '$K$ = 10 ms bin\n(100 ms of audio)',
                 ha='left', va='center', fontsize=style.FS_TICK, color=INK, linespacing=1.35,
                 zorder=6, bbox=dict(boxstyle='square,pad=0.15', facecolor='white',
                                     edgecolor='none', alpha=0.9))


def draw_fi(ax, rec, color, dt_label, draw_legend=False):
    """Panel b: one dot per probe current, and the fitted ReLU."""
    ax.scatter(rec['I'][::DOT_STRIDE], rec['F'][::DOT_STRIDE], s=DOT_PT ** 2,
               facecolor=style.lighter(color, FACE_LIFT), edgecolor='none', alpha=DOT_ALPHA,
               zorder=5)
    xs = np.linspace(float(rec['I'].min()), float(rec['I'].max()), 200)
    ax.plot(xs, np.maximum(0.0, rec['gain'] * (xs - rec['thr'])), '-', color=style.FIT_COLOR,
            linewidth=style.DATA_LW, zorder=8, label='Fitted ReLU')
    ax.set_xlim(-DOT_XPAD, FI_MAX_CURRENT + DOT_XPAD)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(['0', '0.5', '1'])
    ax.set_ylim(-0.35, 4.7)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.text(0.5, 0.99, dt_label, transform=ax.transAxes, ha='center', va='top',
            fontsize=style.FS_TICK, color=INK, zorder=15)
    if draw_legend:
        style.legend(ax, loc='upper left', bbox_to_anchor=(0.03, 0.88), borderaxespad=0.0)
    ax.text(0.96, 0.04, f"R² = {rec['r2']:.3f}", transform=ax.transAxes, ha='right',
            va='bottom', fontsize=style.FS_ANNOT, color=INK, linespacing=1.4, zorder=15)


def draw_r2(ax, sweep):
    """Panel c: R² of the fit against the window length, 5-40 ms."""
    for name, color, label in (('fine', style.FINE_COLOR, r'$\Delta t$ = 0.1 ms'),
                               ('coarse', style.COARSE_COLOR, r'$\Delta t$ = 1 ms')):
        rows = sorted((r for r in sweep[name] if np.isfinite(r['r2']) and r['k_ms'] in K_PLOT_MS),
                      key=lambda r: r['k_ms'])
        ax.plot([r['k_ms'] for r in rows], [r['r2'] for r in rows], color=color,
                lw=style.DATA_LW, marker='o', ms=style.MARKER_PT,
                markerfacecolor=style.lighter(color, FACE_LIFT), markeredgecolor=color,
                markeredgewidth=style.MARKER_EDGE_LW, label=label, zorder=3)
    ax.set_xticks(list(K_PLOT_MS))
    ax.set_xlim(3.5, 41.5)
    ax.set_ylim(0.75, 1.005)
    ax.set_xlabel('Bin duration (ms)')
    style.pin_xlabel(ax)
    ax.set_ylabel('Fitted ReLU quality (R²)')
    style.legend(ax, loc='lower right', handlelength=1.6, borderaxespad=0.3)


def main():
    style.apply()
    sweep = fi_sweep()
    rec_c = next(r for r in sweep['coarse'] if abs(r['k_ms'] - 10.0) < 1e-9)
    rec_f = next(r for r in sweep['fine'] if abs(r['k_ms'] - 10.0) < 1e-9)

    figsize, adjust = style.grid_figure(2, extra_top_mm=style.SUBTITLE_MM)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2)

    ax_a = style.label_axes(fig, gs[0, :])
    style.panel_label(ax_a, 'a', title='Simulation resolutions',
                      title_pad=style.TITLE_PAD + style.SUBTITLE_H)
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[0, 1], sharex=ax_a1)
    draw_rasters(ax_a1, ax_a2)

    ax_b = style.label_axes(fig, gs[1, 0])
    style.panel_label(ax_b, 'b', title='Fitted FI curve')
    ax_b.set_xlabel('Input current (a.u.)')
    style.pin_xlabel(ax_b)
    inner = style.subpanel_grid(gs[1, 0], 2)
    ax_b1 = fig.add_subplot(inner[0, 0])
    ax_b2 = fig.add_subplot(inner[0, 1], sharex=ax_b1, sharey=ax_b1)
    draw_fi(ax_b1, rec_f, style.FINE_COLOR, r'$\Delta t$ = 0.1 ms')
    draw_fi(ax_b2, rec_c, style.COARSE_COLOR, r'$\Delta t$ = 1 ms', draw_legend=True)
    style.detach_y(ax_b1)
    ax_b1.set_ylabel('Spikes per bin')
    style.inner_subpanel(ax_b2)

    ax_c = fig.add_subplot(gs[1, 1])
    draw_r2(ax_c, sweep)
    style.panel_label(ax_c, 'c', title='Fit quality vs bin duration')

    fig.subplots_adjust(**adjust)
    style.check_page_margins(fig, 'fig3_s4')
    style.save(fig, 'fig3_s4')
    print(f'panel b: coarse R2={rec_c["r2"]:.4f} gain={rec_c["gain"]:.4f} thr={rec_c["thr"]:.4f} '
          f'| fine R2={rec_f["r2"]:.4f} gain={rec_f["gain"]:.4f} thr={rec_f["thr"]:.4f}')


if __name__ == '__main__':
    main()
