"""Gates 1 and 2 for Fig 2 in CI: the static-image networks reproduce outputs and
gradients recorded from the research code (the full-size, bit-identical comparison
was run against the research code before release), and the FI fit over
the 50 ms window equals the one every Fig 2 run recorded."""
from pathlib import Path

import pytest
import torch

import chronoprop as cp
from helpers import assert_gradient_close

FIX = Path(__file__).parent / 'fixtures' / 'fig2_equivalence.pt'
CASES = sorted(torch.load(FIX, weights_only=False)) if FIX.exists() else []


@pytest.mark.skipif(not FIX.exists(), reason='fixtures not exported yet')
@pytest.mark.parametrize('name', CASES)
def test_static_networks_match_research_outputs(name):
    f = torch.load(FIX, weights_only=False)[name]
    method = name.split('/')[1]
    kw = dict(num_input_ticks=f['ticks'], substeps_per_input=f['substeps'], dt=f['dt'],
              device=torch.device('cpu'), input_rate_hz=1000.0)   # spike probability 1
    N = cp.networks
    net = (N.ChronoPropStatic(784, 16, 10, proxy_gain=f['gain'], proxy_threshold=f['threshold'], **kw)
           if method == 'rp' else N.BPTTStatic(784, 16, 10, surrogate_alpha=8.0, **kw))
    with torch.no_grad():
        for k, p in net.named_parameters():
            p.copy_(f['params'][k])
    logits = net(f['images'])
    torch.testing.assert_close(logits, f['logits'], rtol=1e-4, atol=1e-5)
    torch.nn.functional.cross_entropy(logits, f['y']).backward()
    for k, p in net.named_parameters():
        assert_gradient_close(p.grad, f['grads'][k], k)


@pytest.mark.parametrize('timestep', ['1.0', '0.5', '0.1'])
def test_fig2_fi_fit_matches_paper_record(timestep):
    dt = cp.configs.FIG2_TIMESTEPS[timestep]
    *_, info = cp.fi.proxy_from_neuron(cp.LIF(dt=dt, device=torch.device('cpu'), **cp.configs.NEURON),
                                       window=cp.configs.FIG2['presentation'], dt=dt,
                                       tau_syn=cp.configs.NEURON['tau_syn'], **cp.configs.FI)
    rec = cp.configs.reference('fig2')['fi_fit'][timestep]
    for k in rec:
        assert abs(info[k] - rec[k]) < 1e-6, (k, info[k], rec[k])


def test_image_split_sizes():
    for ds in ('mnist', 'fmnist'):
        tr, va = cp.data.image_split(ds)
        assert (len(tr), len(va)) == (48000, 12000) and not set(tr) & set(va)
