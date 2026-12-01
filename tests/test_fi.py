"""Gate 2: the package's f-I fits equal the fits recorded in the paper's runs."""
import json
from pathlib import Path

import pytest
import torch

import chronoprop as cp

FITS = json.loads((Path(__file__).parent / 'fixtures' / 'fig3_fi_fits.json').read_text())


@pytest.mark.parametrize('timestep', ['coarse', 'fine'])
def test_fig3_fit_matches_recorded(timestep):
    rec = FITS[timestep]
    neuron = cp.LIF(threshold=1.0, reset=0.0, tau_mem=10e-3, tau_syn=rec['tau_syn'], R=5.0,
                    dt=rec['dt'], device=torch.device('cpu'))
    gain, thr, info = cp.fi.proxy_from_neuron(
        neuron, window=rec['window'], dt=rec['dt'], tau_syn=rec['tau_syn'],
        max_current=rec['max_current'], num_currents=rec['num_currents'])
    for key in ['fitted_gain', 'fitted_threshold', 'r_squared', 'fi_scale']:
        assert info[key] == pytest.approx(rec[key], rel=1e-6), key
    assert gain == pytest.approx(rec['applied_gain'], rel=1e-6)
    assert thr == pytest.approx(rec['applied_threshold'], rel=1e-6)


def test_fit_rejects_silent_neuron():
    neuron = cp.LIF(threshold=1.0, reset=0.0, tau_mem=10e-3, tau_syn=2e-3, R=5.0,
                    dt=1e-3, device=torch.device('cpu'))
    currents, counts = cp.fi.measure_fi_curve(neuron, num_steps=1, max_current=0.01)
    with pytest.raises(ValueError, match='never fired'):
        cp.fi.fit_relu(currents, counts)
