"""The network of Figs 5 and 6 reproduces the research code's outputs.

Fixtures: recorded from the research code (16 hidden neurons, synthetic input, dropout
on). The full-size check against the research code and the released networks was run
before release.
"""
from pathlib import Path

import pytest
import torch

from chronoprop.networks import BPTTTechniques, ChronoPropTechniques
from chronoprop.pretrained import load_state_dict
from helpers import assert_gradient_close

FIX = Path(__file__).parent / 'fixtures' / 'techniques_equivalence.pt'


@pytest.mark.parametrize('arm', ['chronoprop', 'bptt'])
def test_techniques_matches_research(arm):
    f = torch.load(FIX, weights_only=False)[arm]
    kw = dict(num_inputs=140, num_hidden=16, num_outputs=20, window_steps=100,
              tau_mem_hidden=torch.full((16,), 10e-3), R_hidden=5.0,
              proxy_gain=f['proxy_gain'], proxy_threshold=f['proxy_threshold'], dt=1e-4,
              device=torch.device('cpu'), recurrent_prob=0.25, rf_window=40,
              rf_connections=40, dropout_p=f['dropout_p'], input_pool_size=5)
    torch.manual_seed(5183)
    net = ChronoPropTechniques(**kw) if arm == 'chronoprop' else BPTTTechniques(**kw)
    # Same seed, same construction: the initial network equals the research one.
    sd = net.state_dict()
    for k, v in load_state_dict(net, f['state_dict']).state_dict().items():
        assert torch.equal(sd[k], v), k
    torch.manual_seed(f['dropout_seed'])
    net.train()
    out = net(f['x'])
    torch.nn.functional.cross_entropy(out, f['y']).backward()
    torch.testing.assert_close(out.detach(), f['logits_train'], rtol=1e-4, atol=1e-6)
    for k, p in net.named_parameters():
        assert_gradient_close(p.grad, f['grads'][k], k)
    # Absent input synapses get no gradient.
    assert (net.weights_hidden.weight.grad * (1 - net.rf_mask)).abs().max() == 0
