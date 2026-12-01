"""The two-compartment neuron's FI plane, for Supplementary Fig. 7b.

Measures the somatic spike count per 10 ms time window over a grid of somatic and
dendritic input currents, with the neuron the runs recorded, and checks that the fit
the runs trained with, F(I_s, I_d) = max(0, g_s (I_s - theta) + g_d I_d), has the
recorded R² and relative error on it. Writes ``fi_plane_dend_coarse.npz`` and
``fi_plane_dend_fine.npz``.

    python paper/fig4_s7/fi_plane_dend.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from chronoprop.fi import measure_fi_plane_dendrite
from chronoprop.neurons import TwoCompartmentLIF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import data

HERE = Path(__file__).resolve().parent
REGIMES = {'coarse': 1e-3, 'fine': 1e-4}


def recorded_run(regime):
    """(config, FI fit) of the first tCP run at this timestep."""
    path = sorted((data('fig4_s7') / 'sim_data' / f'dendk10_final_rp_{regime}').glob(
        '*/*/results.pkl'))[0]
    with open(path, 'rb') as f:
        r = pickle.load(f)
    return r['config'], r['fi_fit']


def fit_quality(I_s, I_d, grid, fit):
    """R², relative mean absolute error and the fitted surface of ``fit`` on ``grid``."""
    s, d = np.meshgrid(I_s, I_d, indexing='ij')
    pred = np.maximum(0.0, fit['gain_dend'] * d + fit['gain_soma'] * (s - fit['threshold_soma']))
    res = grid - pred
    ss_tot = np.sum((grid - grid.mean()) ** 2)
    r2 = 1 - np.sum(res ** 2) / ss_tot if ss_tot > 0 else 1.0
    return r2, np.mean(np.abs(res)) / np.mean(grid), pred


def measure(regime):
    cfg, fit = recorded_run(regime)
    dt = REGIMES[regime]
    neuron = TwoCompartmentLIF(
        threshold_soma=cfg['THRESHOLD_SOMA'], reset_soma=cfg['RESET_SOMA'],
        tau_mem=cfg['TAU_MEM'], tau_syn=cfg['TAU_SYN'], R=cfg['R'],
        scale_dend=cfg['SCALE_DEND'], coupling=cfg['COUPLING'], dt=dt,
        device=torch.device('cpu'))
    K = int(round(cfg['K_DURATION'] / dt))
    I_s, I_d, grid = measure_fi_plane_dendrite(
        neuron, num_steps=K, max_current=cfg['FI_MAX_CURRENT'],
        num_currents=cfg['FI_NUM_CURRENTS'], device=torch.device('cpu'))
    I_s, I_d, grid = I_s.numpy(), I_d.numpy(), grid.numpy()
    r2, rel_mae, _ = fit_quality(I_s, I_d, grid, fit)
    for key, got in (('r_squared', r2), ('relative_mae', rel_mae)):
        assert abs(got - fit[key]) <= 1e-6 * max(1.0, abs(fit[key])), \
            f'{regime}: {key} = {got!r} on the measured plane, the runs recorded {fit[key]!r}'
    return dict(I_s=I_s, I_d=I_d, simulated=grid, dt=dt, K=K,
                gain_soma=fit['gain_soma'], gain_dend=fit['gain_dend'],
                threshold_soma=fit['threshold_soma'], r_squared=fit['r_squared'],
                relative_mae=fit['relative_mae'])


def load_plane(regime='fine'):
    """The measured plane, the recorded fit, and the fitted surface on the same grid."""
    with np.load(HERE / f'fi_plane_dend_{regime}.npz') as f:
        d = {k: (v.item() if v.ndim == 0 else v) for k, v in f.items()}
    d['fitted'] = fit_quality(d['I_s'], d['I_d'], d['simulated'], d)[2]
    return d


if __name__ == '__main__':
    for regime in REGIMES:
        p = measure(regime)
        np.savez(HERE / f'fi_plane_dend_{regime}.npz', **p)
        print(f"{regime:6s} dt = {p['dt']:.0e} s, K = {p['K']} steps, "
              f"max spikes per window {p['simulated'].max():.0f}, g_s {p['gain_soma']:.3f}, "
              f"g_d {p['gain_dend']:.3f}, theta {p['threshold_soma']:.3f}, "
              f"R2 {p['r_squared']:.4f}")
