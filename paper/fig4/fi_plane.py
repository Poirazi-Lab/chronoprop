"""The adaptive neuron's FI plane and its fit, for Fig. 4a.

Measures the spike count of one adaptive LIF neuron per 10 ms time window over a grid
of input currents and adaptation states, with the neuron the Fig. 4 runs recorded, and
fits F(I, w) = max(0, g (I - theta0 - c w)). The fit must equal the one the runs
trained with. Writes ``fi_plane_coarse.npz`` and ``fi_plane_fine.npz``.

    python paper/fig4/fi_plane.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from chronoprop.fi import fit_relu_adaptive, measure_fi_plane
from chronoprop.neurons import AdaptiveLIF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import data

HERE = Path(__file__).resolve().parent
REGIMES = {'coarse': 1e-3, 'fine': 1e-4}


def recorded_run(regime):
    """(config, FI fit) of the first tCP run of Fig. 4 at this timestep."""
    path = sorted((data('fig4') / 'sim_data' / f'fig4v2_final_shd_rp_{regime}').glob(
        '*/*/results.pkl'))[0]
    with open(path, 'rb') as f:
        r = pickle.load(f)
    return r['config'], r['fi_fit']


def measure(regime):
    cfg, recorded = recorded_run(regime)
    dt = REGIMES[regime]
    neuron = AdaptiveLIF(threshold=cfg['THRESHOLD'], reset=cfg['RESET'], R=cfg['R'],
                         tau_mem=cfg['TAU_MEM'], tau_syn=cfg['TAU_SYN'], tau_w=cfg['TAU_W'],
                         subthreshold_adaptation=0.0, spike_triggered_adaptation=0.0,
                         dt=dt, device=torch.device('cpu'))
    K = int(cfg['K_DURATION'] / dt)
    I_axis, w_axis, grid = measure_fi_plane(
        neuron, num_steps=K, max_current=cfg['FI_MAX_CURRENT'], w_max=cfg['W_MAX'],
        num_currents=cfg['FI_NUM_CURRENTS'], num_w=cfg['FI_NUM_W'], device=torch.device('cpu'))
    fit = fit_relu_adaptive(I_axis, w_axis, grid)
    for key in ('gain', 'thr0', 'alpha', 'r_squared'):
        assert abs(fit[key] - recorded[key]) <= 1e-6 * max(1.0, abs(recorded[key])), \
            f'{regime}: {key} = {fit[key]!r}, the runs recorded {recorded[key]!r}'
    return dict(I=I_axis.numpy(), w=w_axis.numpy(), simulated=grid.numpy(),
                gain=fit['gain'], thr0=fit['thr0'], alpha=fit['alpha'],
                r_squared=fit['r_squared'], relative_mae=fit['relative_mae'], dt=dt, K=K)


def load_plane(regime='fine'):
    """The measured plane, its fit, and the fitted surface on the same grid."""
    with np.load(HERE / f'fi_plane_{regime}.npz') as f:
        d = {k: (v.item() if v.ndim == 0 else v) for k, v in f.items()}
    I_ij, w_ij = np.meshgrid(d['I'], d['w'], indexing='ij')
    d['fitted'] = np.maximum(0.0, d['gain'] * (I_ij - d['thr0'] - d['alpha'] * w_ij))
    return d


if __name__ == '__main__':
    for regime in REGIMES:
        p = measure(regime)
        np.savez(HERE / f'fi_plane_{regime}.npz', **p)
        print(f"{regime:6s} dt = {p['dt']:.0e} s, K = {p['K']} steps, "
              f"max spikes per window {p['simulated'].max():.0f}, gain {p['gain']:.3f}, "
              f"theta0 {p['thr0']:.3f}, c {p['alpha']:.4f}, R2 {p['r_squared']:.4f}")
