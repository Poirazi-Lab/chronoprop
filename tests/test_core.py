"""Unit checks of the neuron, the proxy and the window logic."""
import math

import torch

import chronoprop as cp

CPU = torch.device('cpu')


def test_lif_constant_current_rate():
    """A LIF neuron driven by a constant current fires at the analytic rate."""
    dt, tau, R, I = 1e-4, 10e-3, 5.0, 0.4          # v_inf = R I = 2 > threshold 1
    n = cp.LIF(threshold=1.0, reset=0.0, tau_mem=tau, tau_syn=2e-3, R=R, dt=dt, device=CPU)
    _, counts = cp.fi.measure_fi_curve(n, num_steps=10000, max_current=I, num_currents=2)
    expected = 1.0 / (tau * math.log(R * I / (R * I - 1.0)))      # Hz, continuous time
    assert abs(counts[-1].item() - expected) <= 0.03 * expected + 1


def test_proxy_gradient_is_gain_times_mask():
    proxy = cp.proxy.SpikesToRate(gain=2.0, threshold=0.5)
    drive = torch.tensor([0.2, 0.6, 1.0], requires_grad=True)
    counts = torch.tensor([0.0, 3.0, 7.0])
    out = proxy(drive, counts)
    assert torch.equal(out, counts)                         # forward: counts unchanged
    out.sum().backward()
    assert torch.equal(drive.grad, torch.tensor([0.0, 2.0, 2.0]))


def test_no_gradient_crosses_a_window():
    """Window 2 sends no gradient back into window 1.

    The logits average the readout over all steps, so with two windows the
    gradient reaching window 1's inputs must be exactly half of what a run on
    window 1 alone gives; any gradient flowing back from window 2 would break it.
    """
    torch.manual_seed(0)
    K = 10
    for cls in (cp.networks.ChronoPropFeedforward, cp.networks.ChronoPropRecurrent):
        torch.manual_seed(0)
        net = cls(5, 8, 3, window_steps=K, proxy_gain=1.0, proxy_threshold=0.0,
                  dt=1e-3, device=CPU)
        x = (torch.rand(1, 2 * K, 5) < 0.4).float()
        x_two = x.clone().requires_grad_()
        x_one = x[:, :K].clone().requires_grad_()
        net(x_two)[0, 0].backward()
        net(x_one)[0, 0].backward()
        assert x_one.grad.abs().sum() > 0
        torch.testing.assert_close(x_two.grad[:, :K], 0.5 * x_one.grad, rtol=1e-6, atol=1e-7)


def test_matched_hidden_size():
    assert cp.matched_hidden_size(700, 256, 20, 1.0) == 200


def test_fig3_builder_matches_paper_settings():
    from chronoprop import configs
    net, info = configs.build_fig3_network('rec', 'chronoprop', 'fine', 'cpu')
    assert info['hidden'] == 200 and info['window_steps'] == 100 and info['lr'] == 5e-4
    assert info['fi']['r_squared'] > 0.96
    assert sum(p.numel() for p in net.parameters()) == 700 * 200 + 200 * 20 + 200 * 200
    cell = configs.fig3_cell('rec', 'fine', 'chronoprop')
    assert (cell['mean'], len(cell['seeds'])) == (80.07, 10)
    assert configs.fig3_cell('rec', 'fine', 'bptt')['mean'] == 63.60
    assert cell['seeds'] == sorted(configs.FIG3['seeds'])
