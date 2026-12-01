"""Networks for static images (Fig. 2): ChronoProp as a drop-in replacement for BPTT.

An image is shown for ``num_input_ticks`` input ticks of ``input_dt`` (the paper:
50 ticks of 1 ms, a 50 ms window). At every tick each pixel fires a Bernoulli
spike with probability ``pixel * input_rate_hz * input_dt`` (200 Hz for a white
pixel). Each tick lasts ``substeps_per_input`` simulation steps (1, 2 or 10 at
Δt = 1, 0.5 or 0.1 ms), and the input spike arrives on the first of them, so the
input spike train does not depend on Δt; only the simulation's resolution does.
One hidden layer of :class:`~chronoprop.neurons.LIF` neurons feeds a non-spiking
readout whose membrane potential, averaged over all steps, is the logit.

ChronoProp uses a single time window spanning the whole image. It simulates the
hidden layer without gradients, counts the input and hidden spikes, and builds the
proxy from them: input counts times the input weights, through
:class:`~chronoprop.proxy.SpikesToRate`, times the readout weights; this drive is
held on the readout for all steps.

BPTT simulates the same network step by step with the surrogate spike function;
the hidden spikes reach the readout through its synapse, the standard wiring.

Research-code names: ``CUBAStaticRatepropNetNS`` and ``CUBAStaticSurrogateNetNS``
(``readout_via_synapse=True``), the networks of Fig. 2 and Supplementary Figs. 1-3.
"""
import torch
from torch import nn

from ..proxy import SpikesToRate
from .temporal import _READOUT_THRESHOLD, _lif


class _Static(nn.Module):
    num_input_ticks: torch.jit.Final[int]
    substeps_per_input: torch.jit.Final[int]
    num_inputs: torch.jit.Final[int]
    num_hidden: torch.jit.Final[int]
    num_outputs: torch.jit.Final[int]

    def __init__(self, num_inputs, num_hidden, num_outputs, num_input_ticks,
                 substeps_per_input, input_rate_hz, input_dt, dt, device,
                 threshold, reset, tau_mem, tau_syn, R):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.num_input_ticks = num_input_ticks
        self.substeps_per_input = substeps_per_input
        self.device = device
        # Spike probability per tick = pixel * prob_scale.
        self.register_buffer('prob_scale', torch.tensor(input_rate_hz * input_dt,
                                                        dtype=torch.float32, device=device))
        self.weights_hidden = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.lif_hidden = _lif(threshold, reset, tau_mem, tau_syn, R, dt, device)
        self.weights_out = nn.Linear(num_hidden, num_outputs, bias=False, device=device)
        self.lif_out = _lif(_READOUT_THRESHOLD, reset, tau_mem, tau_syn, R, dt, device)


class ChronoPropStatic(_Static):
    """One-hidden-layer network for images, trained by ChronoProp (one window per image).

    ``proxy_gain`` and ``proxy_threshold`` are the FI fit over the whole window, on
    the proxy's axis (:func:`chronoprop.fi.proxy_from_neuron` with the window = the
    image's presentation time).
    """

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 num_input_ticks: int, substeps_per_input: int, proxy_gain: float,
                 proxy_threshold: float, dt: float, device: torch.device,
                 input_rate_hz: float = 200.0, input_dt: float = 1e-3,
                 threshold: float = 1.0, reset: float = 0.0, tau_mem: float = 10e-3,
                 tau_syn: float = 2e-3, R: float = 5.0):
        super().__init__(num_inputs, num_hidden, num_outputs, num_input_ticks,
                         substeps_per_input, input_rate_hz, input_dt, dt, device,
                         threshold, reset, tau_mem, tau_syn, R)
        self.rates_hidden = SpikesToRate(gain=proxy_gain, threshold=proxy_threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        B = x.size(0)
        p = (x * self.prob_scale).clamp(0.0, 1.0)
        zeros_in = torch.zeros(B, self.num_inputs, device=x.device)
        spk_count_input = torch.zeros(B, self.num_inputs, device=x.device)
        spk_count_hidden = torch.zeros(B, self.num_hidden, device=x.device)

        with torch.no_grad():
            mem_h, isyn_h = self.lif_hidden.initialize_state(B, self.num_hidden)
            for _ in range(self.num_input_ticks):
                spk_input = torch.bernoulli(p)
                spk_count_input = spk_count_input + spk_input
                for s in range(self.substeps_per_input):
                    inp = spk_input if s == 0 else zeros_in
                    spk_h, (mem_h, isyn_h) = self.lif_hidden(self.weights_hidden(inp),
                                                             (mem_h, isyn_h))
                    spk_count_hidden = spk_count_hidden + spk_h

        proxy_h_rate = self.rates_hidden(self.weights_hidden(spk_count_input), spk_count_hidden)
        proxy_o = self.weights_out(proxy_h_rate)

        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        zero_spk = torch.zeros(B, self.num_outputs, device=x.device)
        sum_v = torch.zeros(B, self.num_outputs, device=x.device)
        num_total = self.num_input_ticks * self.substeps_per_input
        for _ in range(num_total):
            _spk, (mem_out, isyn_out) = self.lif_out(zero_spk, (mem_out, isyn_out), proxy_o)
            sum_v = sum_v + mem_out
        return sum_v / float(num_total)


class BPTTStatic(_Static):
    """The same network trained by BPTT with a surrogate gradient (steepness 8 in Fig. 2)."""
    surrogate_alpha: torch.jit.Final[float]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 num_input_ticks: int, substeps_per_input: int, dt: float,
                 device: torch.device, surrogate_alpha: float = 8.0,
                 input_rate_hz: float = 200.0, input_dt: float = 1e-3,
                 threshold: float = 1.0, reset: float = 0.0, tau_mem: float = 10e-3,
                 tau_syn: float = 2e-3, R: float = 5.0):
        super().__init__(num_inputs, num_hidden, num_outputs, num_input_ticks,
                         substeps_per_input, input_rate_hz, input_dt, dt, device,
                         threshold, reset, tau_mem, tau_syn, R)
        self.surrogate_alpha = surrogate_alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        B = x.size(0)
        p = (x * self.prob_scale).clamp(0.0, 1.0)
        with torch.no_grad():
            spk_input_seq = torch.bernoulli(
                p.unsqueeze(0).expand(self.num_input_ticks, -1, -1).contiguous())

        zeros_in = torch.zeros(B, self.num_inputs, device=x.device)
        mem_h, isyn_h = self.lif_hidden.initialize_state(B, self.num_hidden)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        sum_v = torch.zeros(B, self.num_outputs, device=x.device)
        num_total = self.num_input_ticks * self.substeps_per_input
        for t in range(self.num_input_ticks):
            spk_input = spk_input_seq[t]
            for s in range(self.substeps_per_input):
                inp = spk_input if s == 0 else zeros_in
                spk_h, (mem_h, isyn_h) = self.lif_hidden(
                    self.weights_hidden(inp), (mem_h, isyn_h),
                    use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
                _spk, (mem_out, isyn_out) = self.lif_out(self.weights_out(spk_h),
                                                         (mem_out, isyn_out))
                sum_v = sum_v + mem_out
        return sum_v / float(num_total)


def hidden_spike_counts(net, images: torch.Tensor) -> torch.Tensor:
    """Spikes fired by each hidden neuron on each image, ``[images, hidden]``.

    Runs the hidden layer of a Fig. 2 network (either method) on fresh input spikes,
    without gradients. Draws from the global random number generator."""
    with torch.no_grad():
        x = images.view(images.size(0), -1).to(net.prob_scale.device)
        p = (x * net.prob_scale).clamp(0.0, 1.0)
        zeros_in = torch.zeros_like(p)
        mem, isyn = net.lif_hidden.initialize_state(x.size(0), net.num_hidden)
        counts = torch.zeros(x.size(0), net.num_hidden, device=x.device)
        for _ in range(net.num_input_ticks):
            spk_input = torch.bernoulli(p)
            for s in range(net.substeps_per_input):
                spk, (mem, isyn) = net.lif_hidden(
                    net.weights_hidden(spk_input if s == 0 else zeros_in), (mem, isyn))
                counts += spk
    return counts
