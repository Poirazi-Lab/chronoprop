"""Gate 1 in CI: the package reproduces outputs and gradients recorded from the
research code (the full-size, bit-identical comparison was run against the research
code before release)."""
from pathlib import Path

import pytest
import torch

import chronoprop as cp
from helpers import assert_gradient_close

FIX = Path(__file__).parent / 'fixtures' / 'fig3_equivalence.pt'
pytestmark = pytest.mark.skipif(not FIX.exists(), reason='fixtures not exported yet')
CASES = sorted(torch.load(FIX, weights_only=False)) if FIX.exists() else []


@pytest.mark.parametrize('name', CASES)
def test_package_matches_research_outputs(name):
    f = torch.load(FIX, weights_only=False)[name]
    _, arch, method = name.split('/')
    dev = torch.device('cpu')
    if method == 'rp':
        kw = dict(window_steps=f['window_steps'], proxy_gain=f['gain'],
                  proxy_threshold=f['threshold'], dt=f['dt'], device=dev)
        net = (cp.networks.ChronoPropFeedforward(700, 16, 20, **kw) if arch == 'ff' else
               cp.networks.ChronoPropRecurrent(700, 16, 20, recurrent_prob=1.0, **kw))
    else:
        kw = dict(dt=f['dt'], device=dev, surrogate_alpha=2.0)
        net = (cp.networks.BPTTFeedforward(700, 16, 20, **kw) if arch == 'ff' else
               cp.networks.BPTTRecurrent(700, 16, 20, recurrent_prob=1.0, **kw))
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
