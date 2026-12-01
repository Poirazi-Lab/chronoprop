"""Rebuild the paper's figures and print the statistics quoted in their legends.

    python paper/fetch_data.py                 # once: the per-run results from Zenodo
    python paper/make_figures.py --fig 3       # Fig. 3 and Supplementary Figs. 4-5
    python paper/make_figures.py --all

Each figure runs the scripts that drew it for the paper, in order: an aggregator that
reads every run (``sim_data/<block>/<timestamp>/<run>/results.pkl``) and applies the
paper's selection rule, the figure script, its supplements, and a statistics script
that re-derives the legend numbers from the raw runs. PDFs and PNGs go to
``paper/figures/``; the statistics are printed and saved to
``paper/figures/<fig>_stats.txt``.

Figure keys: ``2`` (Fig. 2, Supplementary Figs. 1-3), ``3`` (Fig. 3, S4, S5), ``4``
(Fig. 4, S6), ``s7`` (Supplementary Fig. 7, two-compartment neurons), ``5`` (Fig. 5,
S8), ``6`` (Fig. 6, S9, S10). Fig. 1 is a drawing (``docs/_static/fig1.png``).
"""
import argparse
import os
import subprocess
import sys
import time

from _paths import DATA, FIGURES, PAPER

# figure folder -> (title, scripts in order, figures written)
FIGURES_SPEC = {
    'fig2': ('Fig. 2: static images, cost of training',
             [['fig2.py'], ['fig2_stats.py']],
             ['fig2', 'fig2_s1', 'fig2_s2', 'fig2_s3']),
    'fig3': ('Fig. 3: spoken digits and commands (SHD, SSC)',
             [['aggregate.py'], ['fig3.py'], ['fig3_s4.py'], ['fig3_s5.py'], ['fig3_stats.py']],
             ['fig3', 'fig3_s4', 'fig3_s5']),
    'fig4': ('Fig. 4: adaptive neurons',
             [['aggregate.py'], ['fi_plane.py'], ['fig4.py'], ['fig4_s6.py'], ['fig4_stats.py']],
             ['fig4', 'fig4_s6']),
    'fig4_s7': ('Supplementary Fig. 7: two-compartment neurons (addSHD)',
                [['fi_plane_dend.py'], ['fig4_s7.py'], ['fig4_s7_stats.py']],
                ['fig4_s7']),
    'fig5': ('Fig. 5: the techniques and the scaling grid',
             [['aggregate.py'], ['fig5.py'], ['fig5_s8.py'], ['fig5_stats.py']],
             ['fig5', 'fig5_s8']),
    'fig6': ('Fig. 6: hardware defects',
             [['aggregate.py'], ['fig6.py'], ['fig6_s9.py'], ['fig6_stats.py']],
             ['fig6', 'fig6_s9', 'fig6_s10']),
}
KEYS = {'2': 'fig2', '3': 'fig3', '4': 'fig4', 's7': 'fig4_s7', '7': 'fig4_s7',
        '5': 'fig5', '6': 'fig6'}
# Fig. 4's statistics compare against Fig. 3's runs (the 'No adaptation' rule).
NEEDS = {'fig4': ['fig3']}


def run(fig, python=sys.executable, verbose=False):
    title, steps, outputs = FIGURES_SPEC[fig]
    for need in [fig] + NEEDS.get(fig, []):
        if not (DATA / need / 'sim_data').is_dir():
            sys.exit(f'{DATA / need} is missing: run python paper/fetch_data.py --fig {need}')
    print(f'\n=== {title}')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
    FIGURES.mkdir(parents=True, exist_ok=True)
    for step in steps:
        t0 = time.time()
        p = subprocess.run([python, *step], cwd=PAPER / fig, env=env,
                           capture_output=True, text=True)
        if p.returncode:
            sys.stdout.write(p.stdout)
            sys.stderr.write(p.stderr)
            sys.exit(f'{fig}/{step[0]} failed')
        print(f'  {" ".join(step):40s} {time.time() - t0:6.1f} s')
        if verbose:
            sys.stdout.write(p.stdout)
        if step[0].endswith('_stats.py'):
            (FIGURES / f'{fig}_stats.txt').write_text(p.stdout)
            if not verbose:
                sys.stdout.write(p.stdout)
    for stem in outputs:
        print(f'  -> {FIGURES / stem}.pdf')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--fig', nargs='+', choices=sorted(KEYS), help='figure keys')
    g.add_argument('--all', action='store_true')
    ap.add_argument('--verbose', action='store_true', help='print every script\'s output')
    args = ap.parse_args()
    figs = list(FIGURES_SPEC) if args.all else [KEYS[k] for k in args.fig]
    for fig in figs:
        run(fig, verbose=args.verbose)


if __name__ == '__main__':
    main()
