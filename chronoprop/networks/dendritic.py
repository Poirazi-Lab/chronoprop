"""Networks of two-compartment neurons for addSHD (Supplementary Fig. 7).

The Fig 3 networks with one change: each hidden neuron is a
:class:`~chronoprop.neurons.TwoCompartmentLIF`, a spiking soma coupled to a
passive dendrite, and each compartment has its own input weights. On addSHD the
soma receives an English SHD digit and the dendrite a German one
(:class:`chronoprop.data.AddSHD`); the network reports their sum.

Inputs are spike frames of shape ``[batch, steps, 2, channels]``: channel 0 of the
third axis drives the somata, channel 1 the dendrites.

ChronoProp needs no extra state for this neuron. The proxy
(:class:`~chronoprop.proxy.SpikesToRateDendrite`) is fitted to the neuron's
soma x dendrite FI plane, ``count = max(0, g_d * I_dend + g_s * (I_soma - theta))``,
and reads the window's two drives (input counts times each compartment's weights).
Recurrent networks send the hidden spikes back to the somata. Everything else
(windows, carried states, the non-spiking readout) is as in Fig 3.

BPTT simulates the same network step by step with the surrogate spike function.

Research-code names: ``CUBAPassiveDendriticTemporalRatepropNetA2`` and
``CUBAPassiveDendriticTemporalSurrogateNet`` with ``rec_target='none'`` (feedforward)
or ``'soma'`` (recurrent), the non-spiking readout and one step per input frame.
The research classes also allocate a soma-to-dendrite recurrent matrix that the
paper never used; these networks leave it out but draw the same random numbers
for it, so a seed gives the paper's initial weights.
"""
import torch
from torch import nn

from ..neurons import TwoCompartmentLIF
from ..proxy import SpikesToRateDendrite
from .temporal import _READOUT_THRESHOLD, _lif


def _two_compartment(threshold, reset, tau_mem, tau_syn, R, scale_dend, coupling, dt, device):
    return TwoCompartmentLIF(threshold_soma=threshold, reset_soma=reset, tau_mem=tau_mem,
                             tau_syn=tau_syn, R=R, scale_dend=scale_dend, coupling=coupling,
                             dt=dt, device=device)


def _no_self_mask(num_hidden: int, device) -> torch.Tensor:
    return torch.ones(num_hidden, num_hidden, device=device) * (
        1.0 - torch.eye(num_hidden, device=device))


def _draw_recurrent(num_hidden: int, device) -> torch.Tensor:
    """Initial values of the kept (off-diagonal) recurrent weights: uniform with
    bound 1/sqrt(num_hidden), as in the research code (all-to-all, no self-loops)."""
    bound = 1.0 / (num_hidden ** 0.5)
    return torch.empty(num_hidden * (num_hidden - 1), device=device).uniform_(-bound, bound)


def _spend_unused(num_hidden: int, device, n: int) -> None:
    """Draw and discard what the research code drew for ``n`` recurrent matrices
    it allocated but did not use (their default init, then their uniform init)."""
    for _ in range(n):
        nn.Linear(num_hidden, num_hidden, bias=False, device=device)
    for _ in range(n):
        _draw_recurrent(num_hidden, device)


def _split_streams(x: torch.Tensor):
    x = x.float()
    return x[:, :, 0, :].contiguous(), x[:, :, 1, :].contiguous()


class _Dendritic(nn.Module):
    """Shared construction: soma and dendrite input weights, the hidden layer, the
    readout and (``recurrent=True``) somatic recurrent weights without self-loops."""
    num_inputs: torch.jit.Final[int]
    num_hidden: torch.jit.Final[int]
    num_outputs: torch.jit.Final[int]

    def __init__(self, num_inputs, num_hidden, num_outputs, dt, device, recurrent,
                 threshold, reset, tau_mem, tau_syn, R, scale_dend, coupling):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.device = device
        self.weights_soma = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.weights_dend = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.lif_hidden = _two_compartment(threshold, reset, tau_mem, tau_syn, R,
                                           scale_dend, coupling, dt, device)
        self.weights_out = nn.Linear(num_hidden, num_outputs, bias=False, device=device)
        self.lif_out = _lif(_READOUT_THRESHOLD, reset, tau_mem, tau_syn, R, dt, device)
        if not recurrent:
            _spend_unused(num_hidden, device, 2)
            return
        self.recurrent_weights_hidden = nn.Linear(num_hidden, num_hidden, bias=False,
                                                  device=device)
        # The research code also built a recurrent matrix onto the dendrite that it never
        # used; building and drawing it here too keeps a seed's weights the paper's.
        nn.Linear(num_hidden, num_hidden, bias=False, device=device)
        mask = _no_self_mask(num_hidden, device)
        self.register_buffer('rec_mask', mask)
        w = self.recurrent_weights_hidden.weight.data
        w[mask.bool()] = _draw_recurrent(num_hidden, device)
        w[~mask.bool()] = 0.0
        _draw_recurrent(num_hidden, device)
        self.recurrent_weights_hidden.weight.register_hook(lambda grad: grad * mask)

    @torch.jit.unused
    def apply_recurrent_mask(self) -> None:
        """Keep the self-connections at zero; call after every optimizer step."""
        with torch.no_grad():
            self.recurrent_weights_hidden.weight.copy_(
                self.recurrent_weights_hidden.weight * self.rec_mask)


class ChronoPropDendriteFeedforward(_Dendritic):
    """Feedforward network of two-compartment neurons trained by ChronoProp.

    ``proxy_gain_soma``, ``proxy_gain_dend`` and ``proxy_threshold`` are the FI-plane
    fit on the proxy's axis (:func:`chronoprop.fi.proxy_from_dendritic_neuron`).
    """
    window_steps: torch.jit.Final[int]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 window_steps: int, proxy_gain_soma: float, proxy_gain_dend: float,
                 proxy_threshold: float, dt: float, device: torch.device,
                 threshold: float = 1.0, reset: float = 0.0, tau_mem: float = 10e-3,
                 tau_syn: float = 2e-3, R: float = 5.0, scale_dend: float = 1.0,
                 coupling: float = 1.0):
        super().__init__(num_inputs, num_hidden, num_outputs, dt, device, False,
                         threshold, reset, tau_mem, tau_syn, R, scale_dend, coupling)
        self.window_steps = window_steps
        self.rates_hidden = SpikesToRateDendrite(proxy_gain_soma, proxy_gain_dend,
                                                 proxy_threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_soma, x_dend = _split_streams(x)
        B, SeqLen, _ = x_soma.shape
        F = self.window_steps
        num_bins = SeqLen // F
        soma_bins = x_soma[:, :num_bins * F, :].reshape(B, num_bins, F, -1)
        dend_bins = x_dend[:, :num_bins * F, :].reshape(B, num_bins, F, -1)
        counts_soma = soma_bins.sum(dim=2)
        counts_dend = dend_bins.sum(dim=2)

        mem_soma, mem_dend, isyn_soma, isyn_dend = self.lif_hidden.initialize_state(
            B, self.num_hidden)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        sum_v = torch.zeros(B, self.num_outputs, device=self.device)
        zero_spk_out = torch.zeros(B, self.num_outputs, device=self.device)
        total_steps = float(num_bins * F)

        for i in range(num_bins):
            with torch.no_grad():
                spk_count_hidden_bin = torch.zeros(B, self.num_hidden, device=self.device)
                for t in range(F):
                    spk_hidden, (mem_soma, mem_dend, isyn_soma, isyn_dend) = self.lif_hidden(
                        self.weights_soma(soma_bins[:, i, t, :]),
                        self.weights_dend(dend_bins[:, i, t, :]),
                        (mem_soma, mem_dend, isyn_soma, isyn_dend))
                    spk_count_hidden_bin = spk_count_hidden_bin + spk_hidden
            mem_soma, mem_dend = mem_soma.detach(), mem_dend.detach()
            isyn_soma, isyn_dend = isyn_soma.detach(), isyn_dend.detach()

            proxy_h_rate = self.rates_hidden(self.weights_soma(counts_soma[:, i, :]),
                                             self.weights_dend(counts_dend[:, i, :]),
                                             spk_count_hidden_bin)
            proxy_o = self.weights_out(proxy_h_rate)

            mem_out = mem_out.detach()
            isyn_out = isyn_out.detach()
            for _step in range(F):
                _spk, (mem_out, isyn_out) = self.lif_out(
                    zero_spk_out, (mem_out, isyn_out), proxy_o)
                sum_v = sum_v + mem_out
        return sum_v / total_steps


class ChronoPropDendriteRecurrent(_Dendritic):
    """Recurrent network of two-compartment neurons trained by ChronoProp.

    The hidden spikes return to the somata through all-to-all recurrent weights
    without self-connections; the proxy of a window adds the window's hidden spike
    counts times these weights to the somatic drive.
    """
    window_steps: torch.jit.Final[int]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 window_steps: int, proxy_gain_soma: float, proxy_gain_dend: float,
                 proxy_threshold: float, dt: float, device: torch.device,
                 threshold: float = 1.0, reset: float = 0.0, tau_mem: float = 10e-3,
                 tau_syn: float = 2e-3, R: float = 5.0, scale_dend: float = 1.0,
                 coupling: float = 1.0):
        super().__init__(num_inputs, num_hidden, num_outputs, dt, device, True,
                         threshold, reset, tau_mem, tau_syn, R, scale_dend, coupling)
        self.window_steps = window_steps
        self.rates_hidden = SpikesToRateDendrite(proxy_gain_soma, proxy_gain_dend,
                                                 proxy_threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_soma, x_dend = _split_streams(x)
        B, SeqLen, _ = x_soma.shape
        F = self.window_steps
        num_bins = SeqLen // F
        soma_bins = x_soma[:, :num_bins * F, :].reshape(B, num_bins, F, -1)
        dend_bins = x_dend[:, :num_bins * F, :].reshape(B, num_bins, F, -1)
        counts_soma = soma_bins.sum(dim=2)
        counts_dend = dend_bins.sum(dim=2)

        mem_soma, mem_dend, isyn_soma, isyn_dend = self.lif_hidden.initialize_state(
            B, self.num_hidden)
        # The last hidden spikes persist across windows, like every other state.
        spk_hidden = torch.zeros(B, self.num_hidden, device=self.device)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        sum_v = torch.zeros(B, self.num_outputs, device=self.device)
        zero_spk_out = torch.zeros(B, self.num_outputs, device=self.device)
        total_steps = float(num_bins * F)

        for i in range(num_bins):
            with torch.no_grad():
                spk_count_hidden_bin = torch.zeros(B, self.num_hidden, device=self.device)
                for t in range(F):
                    cur_soma = self.weights_soma(soma_bins[:, i, t, :]) + \
                        self.recurrent_weights_hidden(spk_hidden)
                    spk_hidden, (mem_soma, mem_dend, isyn_soma, isyn_dend) = self.lif_hidden(
                        cur_soma, self.weights_dend(dend_bins[:, i, t, :]),
                        (mem_soma, mem_dend, isyn_soma, isyn_dend))
                    spk_count_hidden_bin = spk_count_hidden_bin + spk_hidden
            mem_soma, mem_dend = mem_soma.detach(), mem_dend.detach()
            isyn_soma, isyn_dend = isyn_soma.detach(), isyn_dend.detach()

            drive_soma = self.weights_soma(counts_soma[:, i, :]) + \
                self.recurrent_weights_hidden(spk_count_hidden_bin)
            proxy_h_rate = self.rates_hidden(drive_soma,
                                             self.weights_dend(counts_dend[:, i, :]),
                                             spk_count_hidden_bin)
            proxy_o = self.weights_out(proxy_h_rate)

            mem_out = mem_out.detach()
            isyn_out = isyn_out.detach()
            for _step in range(F):
                _spk, (mem_out, isyn_out) = self.lif_out(
                    zero_spk_out, (mem_out, isyn_out), proxy_o)
                sum_v = sum_v + mem_out
        return sum_v / total_steps


class BPTTDendriteFeedforward(_Dendritic):
    """The same feedforward network trained by BPTT with a surrogate gradient."""
    surrogate_alpha: torch.jit.Final[float]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 dt: float, device: torch.device, surrogate_alpha: float = 2.0,
                 threshold: float = 1.0, reset: float = 0.0, tau_mem: float = 10e-3,
                 tau_syn: float = 2e-3, R: float = 5.0, scale_dend: float = 1.0,
                 coupling: float = 1.0):
        super().__init__(num_inputs, num_hidden, num_outputs, dt, device, False,
                         threshold, reset, tau_mem, tau_syn, R, scale_dend, coupling)
        self.surrogate_alpha = surrogate_alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_soma, x_dend = _split_streams(x)
        B, SeqLen, _ = x_soma.shape
        mem_soma, mem_dend, isyn_soma, isyn_dend = self.lif_hidden.initialize_state(
            B, self.num_hidden)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        sum_v = torch.zeros(B, self.num_outputs, device=self.device)
        for t in range(SeqLen):
            spk_hidden, (mem_soma, mem_dend, isyn_soma, isyn_dend) = self.lif_hidden(
                self.weights_soma(x_soma[:, t, :]), self.weights_dend(x_dend[:, t, :]),
                (mem_soma, mem_dend, isyn_soma, isyn_dend),
                use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
            _spk, (mem_out, isyn_out) = self.lif_out(self.weights_out(spk_hidden),
                                                     (mem_out, isyn_out))
            sum_v = sum_v + mem_out
        return sum_v / float(SeqLen)


class BPTTDendriteRecurrent(_Dendritic):
    """The same recurrent network trained by BPTT with a surrogate gradient."""
    surrogate_alpha: torch.jit.Final[float]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 dt: float, device: torch.device, surrogate_alpha: float = 2.0,
                 threshold: float = 1.0, reset: float = 0.0, tau_mem: float = 10e-3,
                 tau_syn: float = 2e-3, R: float = 5.0, scale_dend: float = 1.0,
                 coupling: float = 1.0):
        super().__init__(num_inputs, num_hidden, num_outputs, dt, device, True,
                         threshold, reset, tau_mem, tau_syn, R, scale_dend, coupling)
        self.surrogate_alpha = surrogate_alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_soma, x_dend = _split_streams(x)
        B, SeqLen, _ = x_soma.shape
        mem_soma, mem_dend, isyn_soma, isyn_dend = self.lif_hidden.initialize_state(
            B, self.num_hidden)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        spk_hidden = torch.zeros(B, self.num_hidden, device=self.device)
        sum_v = torch.zeros(B, self.num_outputs, device=self.device)
        for t in range(SeqLen):
            cur_soma = self.weights_soma(x_soma[:, t, :]) + \
                self.recurrent_weights_hidden(spk_hidden)
            spk_hidden, (mem_soma, mem_dend, isyn_soma, isyn_dend) = self.lif_hidden(
                cur_soma, self.weights_dend(x_dend[:, t, :]),
                (mem_soma, mem_dend, isyn_soma, isyn_dend),
                use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
            _spk, (mem_out, isyn_out) = self.lif_out(self.weights_out(spk_hidden),
                                                     (mem_out, isyn_out))
            sum_v = sum_v + mem_out
        return sum_v / float(SeqLen)
