"""paper/: every script compiles and the figure lists of the two entry points agree.

The full rebuild needs the Zenodo archives; it is checked before release against the
research code (every table, statistic and pixel)."""
import py_compile
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent / 'paper'
sys.path.insert(0, str(PAPER))


def test_scripts_compile():
    scripts = sorted(PAPER.rglob('*.py'))
    assert len(scripts) > 20
    for p in scripts:
        py_compile.compile(str(p), doraise=True, cfile=None, optimize=-1)


def test_entry_points_agree():
    import fetch_data
    import make_figures
    assert set(make_figures.FIGURES_SPEC) == set(fetch_data.ARCHIVES)
    for fig, (_, steps, outputs) in make_figures.FIGURES_SPEC.items():
        for step in steps:
            assert (PAPER / fig / step[0]).is_file(), f'{fig}/{step[0]}'
        assert outputs
    for key, figs in fetch_data.KEYS.items():
        assert make_figures.KEYS[key] == figs[0]


def test_t_distribution():
    from fig2.fig2_stats import t_two_sided
    for df, t, p in ((9, 2.262157, 0.05), (9, 3.249836, 0.01), (9, 4.780913, 0.001),
                     (19, 2.093024, 0.05), (19, 3.883406, 0.001)):
        assert abs(t_two_sided(t, df) - p) < 1e-6 * max(1.0, 1e3 * p)
