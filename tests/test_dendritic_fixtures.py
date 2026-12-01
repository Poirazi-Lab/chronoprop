"""Gates 1 and 2 for Supplementary Fig. 7 in CI: the two-compartment networks reproduce
outputs and gradients recorded from the research code (the full-size, bit-identical comparison
was run against the research code before release),
the FI-plane fit equals the one every run recorded, and addSHD pairs as the paper did."""
from pathlib import Path

import pytest
import torch

import chronoprop as cp
from helpers import assert_gradient_close

FIX = Path(__file__).parent / 'fixtures' / 'fig4b_equivalence.pt'
CASES = sorted(torch.load(FIX, weights_only=False)) if FIX.exists() else []


@pytest.mark.skipif(not FIX.exists(), reason='fixtures not exported yet')
@pytest.mark.parametrize('name', CASES)
def test_dendritic_networks_match_research_outputs(name):
    f = torch.load(FIX, weights_only=False)[name]
    _, arch, method = name.split('/')
    dev = torch.device('cpu')
    N = cp.networks
    if method == 'rp':
        kw = dict(window_steps=f['window_steps'], proxy_gain_soma=f['gain_soma'],
                  proxy_gain_dend=f['gain_dend'], proxy_threshold=f['threshold'],
                  dt=f['dt'], device=dev)
        cls = N.ChronoPropDendriteFeedforward if arch == 'ff' else N.ChronoPropDendriteRecurrent
    else:
        kw = dict(dt=f['dt'], device=dev, surrogate_alpha=2.0)
        cls = N.BPTTDendriteFeedforward if arch == 'ff' else N.BPTTDendriteRecurrent
    net = cls(700, 16, 19, **kw)
    with torch.no_grad():
        for k, p in net.named_parameters():
            p.copy_(f['params'][k])
    X = torch.zeros(f['shape'])
    idx = f['spikes'].long()
    X[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] = 1.0
    logits = net(X)
    torch.testing.assert_close(logits, f['logits'], rtol=1e-4, atol=1e-5)
    torch.nn.functional.cross_entropy(logits, f['y']).backward()
    for k, p in net.named_parameters():
        assert_gradient_close(p.grad, f['grads'][k], k)


@pytest.mark.parametrize('timestep', ['coarse', 'fine'])
def test_dendritic_fi_plane_fit_matches_paper_record(timestep):
    dt = cp.configs.TIMESTEPS[timestep]['dt']
    probe = cp.neurons.TwoCompartmentLIF(
        threshold_soma=1.0, reset_soma=0.0, tau_mem=10e-3, tau_syn=2e-3, R=5.0,
        dt=dt, device=torch.device('cpu'), **cp.configs.DENDRITE)
    *_, info = cp.fi.proxy_from_dendritic_neuron(probe, cp.configs.WINDOW, dt,
                                                 cp.configs.NEURON['tau_syn'],
                                                 **cp.configs.FI_PLANE_DENDRITE)
    rec = cp.configs.reference('fig4b')['fi_fit'][timestep]
    for k in rec:
        assert abs(info[k] - rec[k]) < 1e-6, (k, info[k], rec[k])


def test_addshd_pairs_are_fixed_for_eval_and_redrawn_for_training():
    eng = [(torch.ones(3 + i, 1, 4) * i, i % 10) for i in range(6)]
    ger = [(torch.ones(2 + i, 1, 4) * 10 * i, 10 + i % 10) for i in range(7)]
    train = cp.data.AddSHD(eng, ger, seed=1234)
    x, y = train[2]
    assert x.shape[1:] == (2, 4) and x[:5, 0].eq(2).all()
    partner = int(train.partner[2])
    assert y == 2 + partner % 10 and x.shape[0] == max(5, 2 + partner)
    before = train.partner.clone()
    train.set_epoch(1)
    assert not torch.equal(before, train.partner)
    train.set_epoch(0)
    assert torch.equal(before, train.partner)
    assert torch.equal(cp.data.AddSHD(eng, ger, seed=0).partner,
                       cp.data.AddSHD(eng, ger, seed=0).partner)
    tr, va, gtr, gva = cp.data.addshd_split()
    assert (len(tr), len(va), len(gtr), len(gva)) == (3409, 602, 3523, 622)
