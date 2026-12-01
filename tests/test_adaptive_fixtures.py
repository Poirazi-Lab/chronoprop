"""Gates 1 and 2 for Fig 4 in CI: the adaptive networks reproduce outputs and
gradients recorded from the research code (the full-size, bit-identical comparison
was run against the research code before release), and the FI-plane
fit equals the one every Fig 4 run recorded."""
from pathlib import Path

import pytest
import torch

import chronoprop as cp
from helpers import assert_gradient_close

FIX = Path(__file__).parent / 'fixtures' / 'fig4_equivalence.pt'
CASES = sorted(torch.load(FIX, weights_only=False)) if FIX.exists() else []


@pytest.mark.skipif(not FIX.exists(), reason='fixtures not exported yet')
@pytest.mark.parametrize('name', CASES)
def test_adaptive_networks_match_research_outputs(name):
    f = torch.load(FIX, weights_only=False)[name]
    _, arch, method = name.split('/')
    dev = torch.device('cpu')
    N = cp.networks
    if method == 'rp':
        kw = dict(window_steps=f['window_steps'], proxy_gain=f['gain'], proxy_thr0=f['thr0'],
                  proxy_alpha=f['alpha'], dt=f['dt'], device=dev, **cp.configs.ADAPTATION)
        net = (N.ChronoPropAdaptiveFeedforward(700, 16, 20, **kw) if arch == 'ff' else
               N.ChronoPropAdaptiveRecurrent(700, 16, 20, recurrent_prob=1.0, **kw))
    else:
        kw = dict(dt=f['dt'], device=dev, surrogate_alpha=2.0, **cp.configs.ADAPTATION)
        net = (N.BPTTAdaptiveFeedforward(700, 16, 20, **kw) if arch == 'ff' else
               N.BPTTAdaptiveRecurrent(700, 16, 20, recurrent_prob=1.0, **kw))
    with torch.no_grad():
        for k, p in net.named_parameters():
            p.copy_(f['params'][k])
    X = torch.zeros(f['shape'][0], f['shape'][1], f['shape'][3])
    idx = f['spikes'].long()
    X[idx[:, 0], idx[:, 1], idx[:, 2]] = 1.0
    logits = net(X)
    torch.testing.assert_close(logits, f['logits'], rtol=1e-4, atol=1e-5)
    torch.nn.functional.cross_entropy(logits, f['y']).backward()
    for k, p in net.named_parameters():
        assert_gradient_close(p.grad, f['grads'][k], k)


@pytest.mark.parametrize('timestep', ['coarse', 'fine'])
def test_fi_plane_fit_matches_paper_record(timestep):
    dt = cp.configs.TIMESTEPS[timestep]['dt']
    probe = cp.neurons.AdaptiveLIF(dt=dt, device=torch.device('cpu'), tau_w=0.15,
                                   subthreshold_adaptation=0.0, spike_triggered_adaptation=0.0,
                                   **cp.configs.NEURON)
    *_, info = cp.fi.proxy_from_adaptive_neuron(probe, cp.configs.WINDOW, dt,
                                                cp.configs.NEURON['tau_syn'],
                                                **cp.configs.FI_PLANE)
    rec = cp.configs.reference('fig4')['fi_fit'][timestep]
    for k in ('gain', 'thr0', 'alpha', 'r_squared', 'applied_gain', 'applied_thr0',
              'applied_alpha', 'fi_scale'):
        assert abs(info[k] - rec[k]) < 1e-6, (k, info[k], rec[k])
