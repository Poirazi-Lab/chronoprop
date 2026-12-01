"""Fig. 3's runs as one table, ``fig3_data.pkl`` (see ``paper/runs.py``).

    python paper/fig3/aggregate.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import data
from runs import aggregate

if __name__ == '__main__':
    aggregate(data('fig3') / 'sim_data', 'fig3v2_final', Path(__file__).parent / 'fig3_data.pkl')
