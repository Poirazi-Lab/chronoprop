"""Fig. 6 and Supplementary Fig. 10: accuracy under four hardware defects.

Fig. 6 shows networks trained with the defect (hardware in the loop, HIL), Supplementary
Fig. 10 defect-free networks perturbed after training (PTP): a, membrane noise; b,
weight noise; c, tau mismatch; d, weight quantization. Each score is divided by the
defect-free test accuracy of the same method and seed (retained %); the band is ± 1 SD
over every (network, chip) score. Reads ``fig6_data.pkl`` (``aggregate.py``).

    python paper/fig6/fig6.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paper_style as style

# (method, face, edge), in drawing order
METHODS = [('BPTT', style.SG_BRIGHT, style.SG_COLOR),
           ('BPTT*', style.SGP_BRIGHT, style.SGP_COLOR),
           ('tCP', style.RP_BRIGHT, style.RP_COLOR)]
LEGEND_ORDER = ('tCP', 'BPTT', 'BPTT*')
BAND_ALPHA = {style.RP_BRIGHT: 0.25, style.SG_BRIGHT: style.tint_alpha(style.SG_BRIGHT),
              style.SGP_BRIGHT: style.tint_alpha(style.SGP_BRIGHT)}
Y_LIM = (0.0, 106.0)
Y_TICKS = np.arange(0, 101, 20)

PANELS = [
    dict(key='mem_noise', title='Membrane noise', xlabel='Membrane noise SD (× threshold)',
         scale=1.0, levels=(0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0),
         xticks=(0, 1, 2, 3), xlim=(-0.1, 3.15)),
    dict(key='noise', title='Weight noise', xlabel='Device error (% of full scale)',
         scale=100.0, levels=(0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30),
         xticks=(0, 10, 20, 30), xlim=(-1, 31.5)),
    dict(key='leak', title='τ mismatch', xlabel='CV of τ (%)', scale=100.0,
         levels=(0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
         xticks=(0, 10, 20, 30), xlim=(-1, 31.5)),
    dict(key='quant', title='Weight quantization', xlabel='Weight precision (bits)',
         scale=1.0, levels=(2, 3, 4, 5, 6, 7, 8), xticks=(2, 3, 4, 5, 6, 7, 8),
         xlim=(1.7, 8.3), invert_x=True, legend=True),
]
NO_ZERO = {'quant'}


def level(x):
    return round(float(x), 6)


def retained(table):
    """{defect: {route: {level: {seed: [retained % per chip]}}}} and the defect-free
    accuracy per seed, for one method. Level 0 of HIL is the defect-free network."""
    clean = {s: float(np.mean(a)) for s, a in table['noise']['ptp'][0.0].items()}

    def ret(by_seed):
        return {s: [100.0 * a / clean[s] for a in accs] for s, accs in by_seed.items()}

    out = {}
    for spec in PANELS:
        d = table[spec['key']]
        grid = [level(x) for x in spec['levels']]
        ptp_levels = ([] if spec['key'] in NO_ZERO else [0.0]) + grid
        block = {'ptp': {lv: ret(d['ptp'][lv]) for lv in ptp_levels},
                 'hil': {lv: ret(d['hil'][lv]) for lv in grid if lv in d['hil']}}
        if spec['key'] not in NO_ZERO:
            block['hil'][0.0] = {s: [100.0] for s in clean}
        out[spec['key']] = block
    return out, clean


def load():
    with open(HERE / 'fig6_data.pkl', 'rb') as f:
        table = pickle.load(f)
    return {method: retained(table[method]) for method, _, _ in METHODS}


def draw_curve(ax, spec, block, face, edge):
    levels = sorted(block)
    vals = [np.concatenate([np.asarray(v) for v in block[lv].values()]) for lv in levels]
    m = np.array([v.mean() for v in vals])
    sd = np.array([v.std(ddof=1) for v in vals])
    x = np.array(levels) * spec['scale']
    ax.fill_between(x, m - sd, m + sd, color=face, alpha=BAND_ALPHA[face], linewidth=0, zorder=2)
    line, = ax.plot(x, m, color=face, linewidth=style.DATA_LW, marker='o',
                    markersize=style.MARKER_PT, markerfacecolor=face, markeredgecolor=edge,
                    markeredgewidth=style.MARKER_EDGE_LW, zorder=3)
    return line


def frame_panel(ax, spec, letter):
    ax.axhline(100.0, color=style.LEVEL_COLOR, linestyle=style.LEVEL_LS,
               linewidth=style.LEVEL_LW, zorder=1)
    ax.set_ylim(*Y_LIM)
    ax.set_yticks(Y_TICKS)
    ax.set_ylabel('Retained accuracy (%)')
    ax.set_xlabel(spec['xlabel'])
    ax.set_xticks(list(spec['xticks']))
    ax.set_xlim(*spec['xlim'])
    if spec.get('invert_x'):
        ax.invert_xaxis()
    style.pin_xlabel(ax)
    style.panel_label(ax, letter, title=spec['title'])


def draw_figure(route, data, stem):
    figsize, adjust = style.grid_figure(2)
    fig = plt.figure(figsize=figsize)
    fig.subplots_adjust(**adjust)
    gs = fig.add_gridspec(2, 2)
    for i, spec in enumerate(PANELS):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        keyed = []
        for method, face, edge in METHODS:
            scores, clean = data[method]
            line = draw_curve(ax, spec, scores[spec['key']][route], face, edge)
            keyed.append((method, line,
                          f'{method} (defect-free {np.mean(list(clean.values())):.1f}%)'))
        frame_panel(ax, spec, 'abcd'[i])
        if spec.get('legend'):
            keyed = sorted(keyed, key=lambda k: LEGEND_ORDER.index(k[0]))
            handles = [Line2D([], [], linestyle='None', marker='o', markersize=style.MARKER_PT,
                              markerfacecolor=h.get_markerfacecolor(),
                              markeredgecolor=h.get_markeredgecolor(),
                              markeredgewidth=style.MARKER_EDGE_LW) for _, h, _ in keyed]
            style.legend(ax, handles=handles, labels=[label for _, _, label in keyed],
                         loc='lower left', handlelength=1.0)
    style.check_page_margins(fig, stem)
    style.save(fig, stem)


def main():
    style.apply()
    data = load()
    draw_figure('hil', data, 'fig6')
    draw_figure('ptp', data, 'fig6_s10')


if __name__ == '__main__':
    main()
