"""chronoprop.cost: the operators against hand counts, and the replay of a Fig 2 network
against the network itself (same output, gradients equal to autograd's)."""
import pytest
import torch

import chronoprop as cp
from chronoprop import cost


def test_operators():
    a = torch.tensor([[1., 0., 2.]])
    dense = torch.ones(3, 2)
    assert float(cost._matmul(a != 0, dense)) == 6.0
    sparse = torch.tensor([[1., 0.], [1., 1.], [0., 1.]])
    assert float(cost._matmul(a != 0, sparse)) == 2.0
    assert float(cost._matmul(a != 0, dense, binary=True)) == 2.0
    assert float(cost._outer(torch.tensor([[1., 0., 3.]]) != 0,
                             torch.tensor([[2., 2., 0., 1.]]) != 0)) == 6.0
    b = torch.tensor([[0., 5., 1.]])
    assert float(cost._and(a != 0, b != 0)) == 1.0 and float(cost._or(a != 0, b != 0)) == 3.0


@pytest.mark.parametrize('method', ['chronoprop', 'bptt'])
@pytest.mark.parametrize('steps', [50, 100])
def test_replay_matches_network(method, steps):
    cp.set_seed(42)
    net, _ = cp.configs.build_fig2_cost_network(method, steps, 'cpu')
    g = torch.Generator().manual_seed(11)
    x, y = torch.rand(8, 784, generator=g), torch.randint(0, 10, (8,), generator=g)
    torch.manual_seed(123)
    out = net(x)
    torch.nn.functional.cross_entropy(out, y).backward()
    torch.manual_seed(123)
    terms, stats, grads, logits = cost.count_operations(net, x, y)
    assert torch.equal(logits, out.detach())
    for got, p in zip(grads, (net.weights_hidden.weight, net.weights_out.weight)):
        assert float((got - p.grad).norm() / p.grad.norm()) < 1e-5
    assert set(terms) <= set(cost.TERM_SIDE)
    fwd, bwd = cost.totals(terms)
    assert (fwd > 0).all() and (bwd > 0).all()


def test_conventions_change_the_count():
    cp.set_seed(0)
    net, _ = cp.configs.build_fig2_cost_network('bptt', 50, 'cpu')
    x, y = torch.rand(4, 784), torch.randint(0, 10, (4,))
    terms, *_ = cost.count_operations(net, x, y)
    def total(conv):
        return sum(t.sum() for t in cost.totals(terms, conv))

    paper = total(cost.Conventions())
    assert total(cost.Conventions(binary_add=True)) < paper
    assert total(cost.Conventions(charge_accumulators=False)) < paper


def test_paper_cost_reference():
    ref = cp.configs.reference('fig2_cost')
    rows = {(r['method'], r['steps']): r for r in ref['rows']}
    assert len(rows) == 14
    for steps, lr in cp.configs.FIG2_COST['lr']['bptt'].items():
        assert rows[('bptt', steps)]['lr'] == lr
    c, b = rows[('chronoprop', 2000)], rows[('bptt', 2000)]
    assert round(b['fwd_bwd_ms'] / c['fwd_bwd_ms'], 2) == 2.98
    assert round(b['peak_mb'] / c['peak_mb'], 1) == 21.7
    assert round(b['eflops'] / c['eflops'], 2) == 4.17
    assert round(b['hidden_rate_hz'] / c['hidden_rate_hz'], 1) == 8.2
