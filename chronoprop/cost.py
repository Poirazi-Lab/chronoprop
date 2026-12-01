"""What one training step of a Fig. 2 network costs: time, memory and operations.

Time and memory are measured on the device. Operations are counted as effective
floating-point operations (EFLOPs) by the rules of Narduzzi, Zenke, Liu & Dunbar
(2025, Neuromorph. Comput. Eng. 5 034011): an operation on a zero operand is free,
so a network that fires less does less work. Counts are exact and per image. The
networks are replayed operation by operation, forward and backward, on the masks of
the tensors they actually multiply and add.

Operators, on non-zero masks ``M = [A != 0]``:

- matrix product, per output element: ``max(0, 2K - 1)``, where ``K`` counts the
  positions where both factors are non-zero;
- element-wise product: ``M_A AND M_B``; a product by a non-zero constant costs one
  per non-zero element;
- addition: ``M_A OR M_B``;
- an activation (the spike threshold, the surrogate derivative, the proxy's gate):
  one per non-zero argument; the reset after a spike is free;
- softmax: one per class.

The paper counts inference only. The backward pass is counted with the same
operators on the operations autograd executes: a weight used at many steps receives
one gradient per step, and their running sum is charged (the first is stored, each
later one added). Spike counters and the readout's voltage sum are running sums too.
A running sum is charged on the non-zero entries of what is added
(``sum_rule='inplace'``, the paper's default). :class:`Conventions` holds the
alternatives the paper reports as a sensitivity analysis.
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .networks.static import BPTTStatic, ChronoPropStatic

F64 = torch.float64


@dataclass(frozen=True)
class Conventions:
    """Where the paper of Narduzzi et al. does not fix the count. The defaults are
    Fig. 2's.

    - ``sum_rule``: ``'inplace'`` charges a running sum on the addend's non-zeros;
      ``'or'`` applies the addition operator at the size of the running total.
    - ``binary_add``: a product with a binary spike vector costs ``max(0, K - 1)``
      additions instead of ``max(0, 2K - 1)``, and a spike-by-gradient outer product
      is free.
    - ``charge_accumulators``: count spike counters and the readout's voltage sum.
    - ``surrogate_elementary``: charge the surrogate derivative's three elementary
      operations instead of one activation.
    """
    sum_rule: str = 'inplace'
    binary_add: bool = False
    charge_accumulators: bool = True
    surrogate_elementary: bool = False


SUM_RULES = ('inplace', 'or')
_RUNNING_SUMS = ('acc_input', 'acc_hidden', 'acc_readout')
_LIF_FWD = ('syn_decay', 'syn_add', 'mem_decay', 'mem_drive', 'mem_add')
FORWARD_TERMS = (
    'hid_matmul', 'hid_matmul_bin', *(f'hid_{op}' for op in _LIF_FWD), 'hid_theta',
    'out_matmul', 'out_matmul_bin', *(f'ro_{op}' for op in _LIF_FWD), 'ro_ext_add',
    *(f'{acc}_{rule}' for acc in _RUNNING_SUMS for rule in SUM_RULES), 'acc_readout_mean',
    'proxy_hid_matmul', 'proxy_out_matmul', 'softmax')
_LIF_BWD = ('surrogate', 'surrogate_ops', 'surrogate_apply', 'uhat_add', 'mem_decay',
            'mem_drive', 'syn_decay', 'syn_add')
BACKWARD_TERMS = (
    'loss_softmax_bwd', 'loss_sub_bwd', 'acc_readout_mean_bwd',
    *(f'hid_bwd_{op}' for op in _LIF_BWD),
    'rob_sum_add', 'rob_mem_decay', 'rob_mem_drive', 'rob_syn_decay', 'rob_syn_add',
    'rob_ext_acc_or', 'rob_ext_acc_inplace',
    'out_dW', 'out_dW_acc_or', 'out_dW_acc_inplace', 'out_dX',
    'hid_dW', 'hid_dW_acc_or', 'hid_dW_acc_inplace',
    *(f'rate_hid_{op}' for op in ('mask', 'apply_mask', 'apply_gain')),
    'proxy_out_dW', 'proxy_out_dX', 'proxy_hid_dW')
TERM_SIDE = {**{t: 'fwd' for t in FORWARD_TERMS}, **{t: 'bwd' for t in BACKWARD_TERMS}}


def select(terms: dict, conv: Conventions = Conventions()) -> dict:
    """The terms charged under ``conv``."""
    if conv.sum_rule not in SUM_RULES:
        raise ValueError(f'sum_rule must be one of {SUM_RULES}')
    drop = {'hid_matmul', 'out_matmul', 'hid_dW', 'out_dW'} if conv.binary_add \
        else {'hid_matmul_bin', 'out_matmul_bin'}
    if not conv.charge_accumulators:
        drop |= {f'{acc}_{rule}' for acc in _RUNNING_SUMS for rule in SUM_RULES}
        drop |= {'acc_readout_mean', 'acc_readout_mean_bwd'}
    other = 'or' if conv.sum_rule == 'inplace' else 'inplace'
    drop |= {*(f'{acc}_{other}' for acc in _RUNNING_SUMS),
             f'hid_dW_acc_{other}', f'out_dW_acc_{other}', f'rob_ext_acc_{other}'}
    if not conv.surrogate_elementary:
        drop.add('hid_bwd_surrogate_ops')
    return {k: v for k, v in terms.items() if k not in drop}


def totals(terms: dict, conv: Conventions = Conventions()):
    """Forward and backward EFLOPs per image under ``conv``."""
    kept = select(terms, conv)
    fwd = sum(v for k, v in kept.items() if TERM_SIDE[k] == 'fwd')
    bwd = sum(v for k, v in kept.items() if TERM_SIDE[k] == 'bwd')
    return fwd, bwd


def _nz(t):
    return t != 0


def _count(m):
    return m.flatten(1).sum(1, dtype=F64)


def _and(a, b):
    return _count(a & b)


def _or(a, b):
    return _count(a | b)


class _Weights:
    def __init__(self, W):
        self.mask = W != 0
        self.dense = bool(self.mask.all())
        self.n = W.shape[1]
        self.f = None if self.dense else self.mask.to(F64)


def _matmul(ma, w, binary=False):
    w = w if isinstance(w, _Weights) else _Weights(w)
    if w.dense:
        K = ma.sum(1, dtype=F64).unsqueeze(1).expand(-1, w.n)
    else:
        K = ma.to(F64) @ w.f
    cost = (K - 1.0) if binary else (2.0 * K - 1.0)
    return cost.clamp(min=0.0).sum(1)


def _outer(mg, mx):
    return mg.sum(1, dtype=F64) * mx.sum(1, dtype=F64)


class _Ledger:
    def __init__(self):
        self.terms = defaultdict(float)

    def add(self, name, v):
        self.terms[name] = self.terms[name] + v

    def running_sum(self, name, total, addend):
        m = _nz(addend)
        self.add(f'{name}_or', _or(_nz(total), m))
        self.add(f'{name}_inplace', _count(m))
        return total + addend


def draw_input_spikes(net, images, generator=None):
    """Every input frame of a batch at once, ``[ticks, batch, pixels]``."""
    p = (images.view(images.size(0), -1) * net.prob_scale).clamp(0.0, 1.0)
    return torch.bernoulli(p.unsqueeze(0).expand(net.num_input_ticks, -1, -1).contiguous(),
                           generator=generator)


def _lif_step(tag, led, layer, I, U, a, ext=None, charge_theta=True):
    lamI = layer.alpha_syn * I
    I_new = lamI + a
    led.add(f'{tag}_syn_decay', _count(_nz(I)))
    led.add(f'{tag}_syn_add', _or(_nz(lamI), _nz(a)))
    total = I_new
    if ext is not None:
        total = I_new + ext
        led.add(f'{tag}_ext_add', _or(_nz(I_new), _nz(ext)))
    lamU = layer.alpha_mem * U
    cI = layer.voltage_scale * total
    U_hat = lamU + cI
    led.add(f'{tag}_mem_decay', _count(_nz(U)))
    led.add(f'{tag}_mem_drive', _count(_nz(total)))
    led.add(f'{tag}_mem_add', _or(_nz(lamU), _nz(cI)))
    S = (U_hat > layer.threshold).float()
    if charge_theta:
        led.add(f'{tag}_theta', _count(_nz(U_hat)))
    U_new = U_hat * (1 - S) + layer.reset * S
    return S, U_new, I_new, U_hat


def _forward(net, x, led, spikes):
    chronoprop = isinstance(net, ChronoPropStatic)
    dev, B = x.device, x.size(0)
    W_h = net.weights_hidden.weight.detach()
    W_o = net.weights_out.weight.detach()
    mWh, mWo = _Weights(W_h.T), _Weights(W_o.T)
    lh, lo = net.lif_hidden, net.lif_out
    n_h, n_in = W_h.shape
    n_o = W_o.shape[0]
    def zeros(n):
        return torch.zeros(B, n, device=dev)

    zeros_in, zeros_o = zeros(n_in), zeros(n_o)
    I_h, U_h, I_o, U_o, sum_v = zeros(n_h), zeros(n_h), zeros(n_o), zeros(n_o), zeros(n_o)
    cnt_in, cnt_h = zeros(n_in), zeros(n_h)
    tape, stats = [], defaultdict(float)
    T = net.num_input_ticks * net.substeps_per_input
    p = (x * net.prob_scale).clamp(0.0, 1.0)
    for tick in range(net.num_input_ticks):
        spk_in = torch.bernoulli(p) if spikes is None else spikes[tick]
        stats['input_spikes'] = stats['input_spikes'] + spk_in.sum(1, dtype=F64)
        if chronoprop:
            cnt_in = led.running_sum('acc_input', cnt_in, spk_in)
        for s in range(net.substeps_per_input):
            inp = spk_in if s == 0 else zeros_in
            m_inp = _nz(inp)
            a_h = F.linear(inp, W_h)
            led.add('hid_matmul', _matmul(m_inp, mWh))
            led.add('hid_matmul_bin', _matmul(m_inp, mWh, binary=True))
            S_h, U_h, I_h, Uhat_h = _lif_step('hid', led, lh, I_h, U_h, a_h)
            stats['hidden_spikes'] = stats['hidden_spikes'] + S_h.sum(1, dtype=F64)
            if chronoprop:
                cnt_h = led.running_sum('acc_hidden', cnt_h, S_h)
                continue
            a_o = F.linear(S_h, W_o)
            led.add('out_matmul', _matmul(_nz(S_h), mWo))
            led.add('out_matmul_bin', _matmul(_nz(S_h), mWo, binary=True))
            _, U_o, I_o, _ = _lif_step('ro', led, lo, I_o, U_o, a_o, charge_theta=False)
            sum_v = led.running_sum('acc_readout', sum_v, U_o)
            tape.append((spk_in if s == 0 else None, Uhat_h, S_h.bool()))
    extra = {}
    if chronoprop:
        proxy_h = F.linear(cnt_in, W_h)
        led.add('proxy_hid_matmul', _matmul(_nz(cnt_in), mWh))
        proxy_o = F.linear(cnt_h, W_o)
        led.add('proxy_out_matmul', _matmul(_nz(cnt_h), mWo))
        extra = dict(cnt_in=cnt_in, cnt_h=cnt_h, proxy_h=proxy_h)
        for _ in range(T):
            _, U_o, I_o, _ = _lif_step('ro', led, lo, I_o, U_o, zeros_o, ext=proxy_o,
                                       charge_theta=False)
            sum_v = led.running_sum('acc_readout', sum_v, U_o)
    out = sum_v / float(T)
    led.add('acc_readout_mean', _count(_nz(sum_v)))
    led.add('softmax', torch.full((B,), float(n_o), dtype=F64, device=dev))
    return out, tape, extra, stats


def _loss_backward(led, out, y):
    B, n_o = out.shape
    sm = torch.softmax(out, 1)
    onehot = F.one_hot(y, n_o).to(sm.dtype)
    led.add('loss_softmax_bwd', torch.full((B,), float(n_o), dtype=F64, device=out.device))
    led.add('loss_sub_bwd', _or(_nz(sm), _nz(onehot)))
    return (sm - onehot) / B


def _hidden_step_backward(led, layer, gS, Uhat, S, gI_next, gU_next, alpha, first, last):
    u = Uhat - layer.threshold
    sp = (alpha / 2) / (1.0 + (torch.pi / 2 * alpha * u).pow(2))
    led.add('hid_bwd_surrogate', _count(_nz(Uhat)))
    led.add('hid_bwd_surrogate_ops', 3.0 * _count(_nz(u)))
    g1 = gS * sp
    led.add('hid_bwd_surrogate_apply', _and(_nz(gS), _nz(sp)))
    if last:
        gUhat = g1
    else:
        g2 = gU_next * (1 - S)
        gUhat = g1 + g2
        led.add('hid_bwd_uhat_add', _or(_nz(g1), _nz(g2)))
    b1 = layer.voltage_scale * gUhat
    led.add('hid_bwd_mem_drive', _count(_nz(gUhat)))
    if last:
        gI = b1
    else:
        b2 = layer.alpha_syn * gI_next
        led.add('hid_bwd_syn_decay', _count(_nz(gI_next)))
        gI = b1 + b2
        led.add('hid_bwd_syn_add', _or(_nz(b1), _nz(b2)))
    gU_prev = None
    if not first:
        gU_prev = layer.alpha_mem * gUhat
        led.add('hid_bwd_mem_decay', _count(_nz(gUhat)))
    return gI, gU_prev


def _readout_step_backward(led, layer, g_sum, gU_next, gI_next, first, last, synapse):
    if last:
        gU = g_sum
    else:
        gU = g_sum + gU_next
        led.add('rob_sum_add', _or(_nz(g_sum), _nz(gU_next)))
    b1 = layer.voltage_scale * gU
    led.add('rob_mem_drive', _count(_nz(gU)))
    if not synapse or last:
        gI = b1
    else:
        b2 = layer.alpha_syn * gI_next
        led.add('rob_syn_decay', _count(_nz(gI_next)))
        gI = b1 + b2
        led.add('rob_syn_add', _or(_nz(b1), _nz(b2)))
    gU_prev = None
    if not first:
        gU_prev = layer.alpha_mem * gU
        led.add('rob_mem_decay', _count(_nz(gU)))
    return gI, gU_prev


class _GradSum:
    def __init__(self, name, led):
        self.name, self.led = name, led
        self.mask = self.count = None

    def push(self, new_mask):
        if self.mask is None:
            self.mask = new_mask.clone()
            self.count = _count(self.mask)
            return
        if new_mask is not None:
            self.led.add(f'{self.name}_acc_inplace', _count(new_mask))
            self.mask |= new_mask
            self.count = _count(self.mask)
        self.led.add(f'{self.name}_acc_or', self.count)


def _backward_bptt(net, led, out, y, tape):
    W_h = net.weights_hidden.weight.detach()
    W_o = net.weights_out.weight.detach()
    mWo = _Weights(W_o)
    lh, lo = net.lif_hidden, net.lif_out
    dev, (B, _) = out.device, out.shape
    n_h, n_in = W_h.shape
    T = len(tape)
    g_out = _loss_backward(led, out, y)
    led.add('acc_readout_mean_bwd', _count(_nz(g_out)))
    g_sum = g_out / float(T)
    gI_o = gU_o = gI_h = gU_h = None
    dW_h, dW_o = torch.zeros_like(W_h), torch.zeros_like(W_o)
    sum_h, sum_o = _GradSum('hid_dW', led), _GradSum('out_dW', led)
    for t in reversed(range(T)):
        inp, Uhat_h, S_h = tape[t]
        first, last = t == 0, t == T - 1
        S_h = S_h.float()
        gI_o, gU_o = _readout_step_backward(led, lo, g_sum, gU_o, gI_o, first, last, True)
        m_g, m_sh = _nz(gI_o), _nz(S_h)
        led.add('out_dW', _outer(m_g, m_sh))
        dW_o += gI_o.T @ S_h
        sum_o.push(m_g[:, :, None] & m_sh[:, None, :])
        gS_h = gI_o @ W_o
        led.add('out_dX', _matmul(m_g, mWo))
        gI_h, gU_h = _hidden_step_backward(led, lh, gS_h, Uhat_h, S_h, gI_h, gU_h,
                                           net.surrogate_alpha, first, last)
        if inp is None:
            sum_h.push(None if sum_h.mask is not None else
                       torch.zeros(B, n_h, n_in, dtype=torch.bool, device=dev))
        else:
            m_gh, m_in = _nz(gI_h), _nz(inp)
            led.add('hid_dW', _outer(m_gh, m_in))
            dW_h += gI_h.T @ inp
            sum_h.push(m_gh[:, :, None] & m_in[:, None, :])
    return dW_h, dW_o


def _backward_chronoprop(net, led, out, y, extra):
    W_o = net.weights_out.weight.detach()
    g = _loss_backward(led, out, y)
    T = net.num_input_ticks * net.substeps_per_input
    led.add('acc_readout_mean_bwd', _count(_nz(g)))
    g_sum = g / float(T)
    drive_sum = _GradSum('rob_ext', led)
    g_po, gU = None, None
    for t in reversed(range(T)):
        g_ext, gU = _readout_step_backward(led, net.lif_out, g_sum, gU, None, t == 0,
                                           t == T - 1, False)
        drive_sum.push(_nz(g_ext))
        g_po = g_ext if g_po is None else g_po + g_ext
    cnt_h, cnt_in = extra['cnt_h'], extra['cnt_in']
    led.add('proxy_out_dW', _outer(_nz(g_po), _nz(cnt_h)))
    dW_o = g_po.T @ cnt_h
    led.add('proxy_out_dX', _matmul(_nz(g_po), _Weights(W_o)))
    g_rh = g_po @ W_o
    rates = net.rates_hidden
    mask = (extra['proxy_h'] > rates.threshold).float()
    led.add('rate_hid_mask', _count(_nz(extra['proxy_h'])))
    g1 = g_rh * mask
    led.add('rate_hid_apply_mask', _and(_nz(g_rh), _nz(mask)))
    g_ph = g1 * rates.gain
    led.add('rate_hid_apply_gain', _count(_nz(g1)))
    led.add('proxy_hid_dW', _outer(_nz(g_ph), _nz(cnt_in)))
    dW_h = g_ph.T @ cnt_in
    return dW_h, dW_o


@torch.no_grad()
def count_operations(net, images, labels, spikes=None):
    """Replay one training step of a Fig. 2 network on a batch, forward and backward.

    ``net`` is a :class:`~chronoprop.networks.ChronoPropStatic` or
    :class:`~chronoprop.networks.BPTTStatic` (eager, not TorchScript). ``spikes``
    are the input frames (:func:`draw_input_spikes`); give two networks the same
    frames to count both on the same input. Without them the frames are drawn from
    the global generator in the network's own order, so the replay returns exactly
    the network's output under the same seed. Returns ``(terms, stats, grads,
    logits)``: ``terms`` maps each ledger term to its EFLOPs per image (a float64
    tensor ``[batch]``; :func:`totals` sums them), ``stats`` holds the input and
    hidden spikes per image, ``grads`` the weight gradients ``(hidden, readout)`` of
    the mean cross-entropy, which equal autograd's, and ``logits`` the network's
    output.
    """
    if not isinstance(net, (ChronoPropStatic, BPTTStatic)):
        raise TypeError('count_operations takes a ChronoPropStatic or BPTTStatic network')
    x = images.view(images.size(0), -1)
    if spikes is None and isinstance(net, BPTTStatic):
        spikes = draw_input_spikes(net, x)
    led = _Ledger()
    out, tape, extra, stats = _forward(net, x, led, spikes)
    if isinstance(net, BPTTStatic):
        grads = _backward_bptt(net, led, out, labels, tape)
    else:
        grads = _backward_chronoprop(net, led, out, labels, extra)
    return dict(led.terms), dict(stats), grads, out


def count_dataset(net, images, labels, batch_size=1024, seed=0):
    """Per-image EFLOPs and spikes over a dataset, as Fig. 2 counts them: the input
    frames of the batch starting at image ``i`` are drawn from a generator seeded with
    ``seed * 100003 + i``, so every network counted with the same seed and batch size
    sees the same spikes. Returns ``(terms, stats)`` as numpy arrays ``[images]``."""
    device = net.prob_scale.device
    terms, stats = defaultdict(list), defaultdict(list)
    for i in range(0, len(images), batch_size):
        x = images[i:i + batch_size].view(-1, net.num_inputs).to(device)
        y = labels[i:i + batch_size].to(device)
        gen = torch.Generator(device=device).manual_seed(seed * 100003 + i)
        spikes = draw_input_spikes(net, x, generator=gen)
        t, s, _, _ = count_operations(net, x, y, spikes)
        for k, v in t.items():
            terms[k].append(v.cpu())
        for k, v in s.items():
            stats[k].append(v.cpu())
    return ({k: torch.cat(v).numpy() for k, v in terms.items()},
            {k: torch.cat(v).numpy() for k, v in stats.items()})


def time_training_steps(net, images, labels, batch_size=256):
    """Forward and backward of every full batch, weights frozen (no optimizer step).

    On a GPU, CUDA events time the forward (network and loss), the backward and both,
    and the peak memory allocated across each step is recorded. On a CPU the times
    come from ``time.perf_counter`` and no memory is recorded. Returns per-batch
    arrays ``fwd_ms``, ``bwd_ms``, ``fwd_bwd_ms`` and ``peak_mb``."""
    import time
    device = next(net.parameters()).device
    cuda = device.type == 'cuda'
    loss_fn = torch.nn.CrossEntropyLoss()
    marks, peak = [], []
    for i in range(len(images) // batch_size):
        x = images[i * batch_size:(i + 1) * batch_size].to(device)
        y = labels[i * batch_size:(i + 1) * batch_size].to(device)
        if cuda:
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            torch.cuda.reset_peak_memory_stats(device)
            ev[0].record()
            loss = loss_fn(net(x), y)
            ev[1].record()
            ev[2].record()
            loss.backward()
            ev[3].record()
            peak.append(torch.cuda.max_memory_allocated(device) / 2 ** 20)
            marks.append(ev)
        else:
            t0 = time.perf_counter()
            loss = loss_fn(net(x), y)
            t1 = time.perf_counter()
            loss.backward()
            t2 = time.perf_counter()
            marks.append((t0, t1, t1, t2))
            peak.append(float('nan'))
        net.zero_grad(set_to_none=True)
        del loss
    if cuda:
        torch.cuda.synchronize(device)
        ms = np.array([[e[0].elapsed_time(e[1]), e[2].elapsed_time(e[3]), e[0].elapsed_time(e[3])]
                       for e in marks])
    else:
        ms = np.array([[(b - a) * 1e3, (d - c) * 1e3, (d - a) * 1e3] for a, b, c, d in marks])
    return dict(fwd_ms=ms[:, 0], bwd_ms=ms[:, 1], fwd_bwd_ms=ms[:, 2], peak_mb=np.asarray(peak))
