"""Where the figure scripts find the paper's data.

``python paper/fetch_data.py`` unpacks the Zenodo archives into ``paper/data/``, one
folder per figure (``fig2``, ``fig3``, ``fig4``, ``fig4_s7``, ``fig5``, ``fig6``) plus
``datasets`` for MNIST. Set ``CHRONOPROP_PAPER_DATA`` to read them from elsewhere.
Figures are written to ``paper/figures/`` (``CHRONOPROP_PAPER_FIGURES`` overrides);
the aggregated tables and caches each script builds stay next to the script.
"""
import os
from pathlib import Path

PAPER = Path(__file__).resolve().parent
DATA = Path(os.environ.get('CHRONOPROP_PAPER_DATA', PAPER / 'data')).resolve()
FIGURES = Path(os.environ.get('CHRONOPROP_PAPER_FIGURES', PAPER / 'figures')).resolve()


def data(figure: str) -> Path:
    """The data folder of one figure, e.g. ``data('fig3') / 'sim_data'``."""
    return DATA / figure
