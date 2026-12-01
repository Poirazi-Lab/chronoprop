"""Fig. 4's runs as one table, ``fig4_data.pkl`` (see ``paper/runs.py``).

    python paper/fig4/aggregate.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import data
from runs import aggregate

if __name__ == '__main__':
    aggregate(data('fig4') / 'sim_data', 'fig4v2_final', Path(__file__).parent / 'fig4_data.pkl')
