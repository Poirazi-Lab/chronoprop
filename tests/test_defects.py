"""The hardware defects of Fig 6 reproduce the research code's outputs.

Fixtures: recorded from the research code (the small network of
techniques_equivalence.pt). The full checks (released networks, HIL training) were run
before release.
"""
from pathlib import Path

import pytest
import torch

from chronoprop import defects as D
from chronoprop.networks import ChronoPropTechniques
from chronoprop.pretrained import load_state_dict

FIX = Path(__file__).parent / 'fixtures'


@pytest.fixture(scope='module')
def setup():
    base = torch.load(FIX / 'techniques_equivalence.pt', weights_only=False)['chronoprop']
    net = ChronoPropTechniques(140, 16, 20, 100, torch.full((16,), 10e-3), 5.0,
                           base['proxy_gain'], base['proxy_threshold'], dt=1e-4,
                           device=torch.device('cpu'))
    load_state_dict(net, base['state_dict']).eval()
    return net, torch.load(FIX / 'defects_equivalence.pt', weights_only=False)


@pytest.mark.parametrize('key, ctx', [
    ('membrane_noise', lambda m: D.MembraneNoise(m, 0.05)),
    ('weight_noise', lambda m: D.WeightNoise(m, 0.10)),
    ('weight_bits', lambda m: D.WeightQuantization(m, 3)),
])
def test_defect_matches_research(setup, key, ctx):
    net, ref = setup
    clean = net(ref['x'])
    torch.manual_seed(99)
    with torch.no_grad(), ctx(net):
        out = net(ref['x'])
    torch.testing.assert_close(out, ref[key], rtol=1e-4, atol=1e-6)
    assert torch.equal(net(ref['x']), clean)          # the weights are restored


def test_tau_mismatch_matches_research(setup):
    net, ref = setup
    with torch.no_grad(), D.tau_mismatch(net, 0.3, seed=77, dt=1e-4):
        out = net(ref['x'])
    torch.testing.assert_close(out, ref['tau_mismatch'], rtol=1e-4, atol=1e-6)


def test_membrane_noise_conversion():
    # sigma_Vinf = 1 threshold at dt = 0.1 ms, tau = 10 ms
    assert abs(D.membrane_noise_step_sigma(1.0, 10e-3, 1e-4) - 0.14072) < 1e-4


def test_noise_full_scale_is_the_minimum():
    w = torch.randn(2000, generator=torch.Generator().manual_seed(0))
    F = D.noise_full_scale(w, 0.1)
    cost = lambda f: float(((w.abs() - f).clamp(min=0) ** 2).sum() + w.numel() * (0.1 * f) ** 2)
    assert all(cost(F) <= cost(F * k) + 1e-9 for k in (0.9, 0.97, 1.03, 1.1))
