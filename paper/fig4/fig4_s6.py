"""Supplementary Fig. 6: training and validation loss in every cell of Fig. 4.

The layout and selection of Supplementary Fig. 5 (``fig3/fig3_s5.py``), on the runs with
adaptive neurons.

    python paper/fig4/fig4_s6.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'fig3'))
import fig3_s5
from _paths import data

if __name__ == '__main__':
    fig3_s5.main(fig3_s5.load(root=data('fig4') / 'sim_data', prefix='fig4v2_final'),
                 name='fig4_s6')
