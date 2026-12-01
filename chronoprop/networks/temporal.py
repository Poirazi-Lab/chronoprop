"""Networks for event streams such as SHD (Figs 3 and 4 use these).

Every network has one hidden layer of :class:`~chronoprop.neurons.LIF` neurons
(feedforward or recurrent) and a non-spiking readout: an LIF neuron whose
threshold is never reached, so its membrane potential integrates the drive. The
logit of each class is the readout's membrane potential averaged over all
simulation steps.

ChronoProp (temporal ChronoProp, tCP) cuts the input into time windows of
``window_steps`` steps. For each window it

1. simulates the hidden layer without gradients, carrying every state (membrane,
   synaptic current and, in recurrent networks, the last spikes) across window
   boundaries, so the dynamics never notice the windows;
2. builds the proxy: the window's input spike counts times the input weights
   (plus the window's hidden spike counts times the recurrent weights), passed
   through :class:`~chronoprop.proxy.SpikesToRate`;
3. drives the readout with the proxy for the window's steps, starting from a
   readout state detached from the previous window, so no gradient crosses a
   window boundary.

BPTT simulates the same network step by step with the surrogate spike function
and backpropagates through the whole sequence.

Inputs are spike frames of shape ``[batch, steps, 1, channels]`` (or
``[batch, steps, channels]``). ChronoProp ignores trailing steps that do not fill
a whole window; :class:`chronoprop.data.PadToWindow` pads batches to whole windows.

Research-code names: ``CUBATemporalRatepropNet``, ``CUBARecurrentTemporalRatepropNet``,
``CUBATemporalSurrogateNet``, ``CUBARecurrentTemporalSurrogateNet``, with the
paper's settings fixed (non-spiking readout, one step per input frame, recurrent
spikes carried across windows).
"""
import torch
from torch import nn

from ..neurons import LIF
from ..proxy import SpikesToRate

_READOUT_THRESHOLD = 1e9  # never reached: the readout integrates without spiking


def _lif(threshold, reset, tau_mem, tau_syn, R, dt, device):
    return LIF(threshold=threshold, reset=reset, R=R, tau_mem=tau_mem,
               tau_syn=tau_syn, dt=dt, device=device)


def _init_recurrent(layer: nn.Linear, recurrent_prob: float, num_hidden: int, device):
    """Sparse recurrent mask plus uniform init with the fan-in of the kept weights.

    Identical (including random-number use) to the research code.
    """
    if recurrent_prob < 1.0:
        rec_mask = (torch.rand(num_hidden, num_hidden, device=device) < recurrent_prob).float()
    elif recurrent_prob == 1.0:
        rec_mask = torch.ones(num_hidden, num_hidden, device=device)
    else:
        raise ValueError('recurrent_prob must be in the range [0.0, 1.0]')
    fan_in = max(1, int(recurrent_prob * num_hidden))
    bound = 1.0 / (fan_in ** 0.5)
    nonzero = rec_mask.bool()
    layer.weight.data[nonzero] = torch.empty(
        nonzero.sum().item(), device=device).uniform_(-bound, bound)
    layer.weight.data[~nonzero] = 0.0
    return rec_mask


class ChronoPropFeedforward(nn.Module):
    """Feedforward network trained by ChronoProp (one gradient per time window)."""
    num_inputs: torch.jit.Final[int]
    num_hidden: torch.jit.Final[int]
    num_outputs: torch.jit.Final[int]
    window_steps: torch.jit.Final[int]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 window_steps: int, proxy_gain: float, proxy_threshold: float,
                 dt: float, device: torch.device, threshold: float = 1.0,
                 reset: float = 0.0, tau_mem: float = 10e-3, tau_syn: float = 2e-3,
                 R: float = 5.0):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.window_steps = window_steps
        self.device = device

        self.weights_hidden = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.lif_hidden = _lif(threshold, reset, tau_mem, tau_syn, R, dt, device)
        self.weights_out = nn.Linear(num_hidden, num_outputs, bias=False, device=device)
        self.lif_out = _lif(_READOUT_THRESHOLD, reset, tau_mem, tau_syn, R, dt, device)
        self.rates_hidden = SpikesToRate(gain=proxy_gain, threshold=proxy_threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(2)
        x = x.float()
        B, SeqLen, _ = x.shape
        F = self.window_steps
        num_bins = SeqLen // F
        x_bins = x[:, :num_bins * F, :].reshape(B, num_bins, F, -1)
        all_input_counts = x_bins.sum(dim=2)                     # [B, windows, inputs]

        mem_hidden, isyn_hidden = self.lif_hidden.initialize_state(B, self.num_hidden)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        sum_v = torch.zeros(B, self.num_outputs, device=self.device)
        zero_spk_out = torch.zeros(B, self.num_outputs, device=self.device)
        total_steps = float(num_bins * F)

        for i in range(num_bins):
            # 1. Simulate the hidden layer for one window, without gradients.
            with torch.no_grad():
                x_bin = x_bins[:, i, :, :]
                spk_count_hidden_bin = torch.zeros(B, self.num_hidden, device=self.device)
                for t in range(F):
                    cur_hidden = self.weights_hidden(x_bin[:, t, :])
                    spk_hidden, (mem_hidden, isyn_hidden) = self.lif_hidden(
                        cur_hidden, (mem_hidden, isyn_hidden))
                    spk_count_hidden_bin += spk_hidden
            mem_hidden = mem_hidden.detach()
            isyn_hidden = isyn_hidden.detach()

            # 2. Proxy: counts forward, fitted FI curve backward.
            proxy_h = self.weights_hidden(all_input_counts[:, i, :])
            proxy_h_rate = self.rates_hidden(proxy_h, spk_count_hidden_bin)
            proxy_o = self.weights_out(proxy_h_rate)

            # 3. Readout: gradient starts fresh at the window boundary.
            mem_out = mem_out.detach()
            isyn_out = isyn_out.detach()
            for _step in range(F):
                _spk, (mem_out, isyn_out) = self.lif_out(
                    zero_spk_out, (mem_out, isyn_out), proxy_o)
                sum_v = sum_v + mem_out
        return sum_v / total_steps


class ChronoPropRecurrent(nn.Module):
    """Recurrent network trained by ChronoProp.

    ``recurrent_prob`` is the fraction of recurrent connections kept (1 = all-to-all).
    The proxy of a window uses the window's hidden spike counts as recurrent input.
    """
    num_inputs: torch.jit.Final[int]
    num_hidden: torch.jit.Final[int]
    num_outputs: torch.jit.Final[int]
    window_steps: torch.jit.Final[int]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 window_steps: int, proxy_gain: float, proxy_threshold: float,
                 dt: float, device: torch.device, recurrent_prob: float = 1.0,
                 threshold: float = 1.0, reset: float = 0.0, tau_mem: float = 10e-3,
                 tau_syn: float = 2e-3, R: float = 5.0):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.window_steps = window_steps
        self.device = device

        self.weights_hidden = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.lif_hidden = _lif(threshold, reset, tau_mem, tau_syn, R, dt, device)
        self.weights_out = nn.Linear(num_hidden, num_outputs, bias=False, device=device)
        self.lif_out = _lif(_READOUT_THRESHOLD, reset, tau_mem, tau_syn, R, dt, device)
        self.recurrent_weights_hidden = nn.Linear(num_hidden, num_hidden, bias=False, device=device)
        self.register_buffer('rec_mask', _init_recurrent(
            self.recurrent_weights_hidden, recurrent_prob, num_hidden, device))
        self.rates_hidden = SpikesToRate(gain=proxy_gain, threshold=proxy_threshold)

    @torch.jit.unused
    def apply_recurrent_mask(self) -> None:
        """Keep pruned recurrent weights at zero; call after every optimizer step."""
        with torch.no_grad():
            self.recurrent_weights_hidden.weight.copy_(
                self.recurrent_weights_hidden.weight * self.rec_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(2)
        x = x.float()
        B, SeqLen, _ = x.shape
        F = self.window_steps
        num_bins = SeqLen // F
        x_bins = x[:, :num_bins * F, :].reshape(B, num_bins, F, -1)
        all_input_counts = x_bins.sum(dim=2)

        mem_hidden, isyn_hidden = self.lif_hidden.initialize_state(B, self.num_hidden)
        # The last hidden spikes persist across windows, like every other state.
        spk_hidden = torch.zeros(B, self.num_hidden, device=self.device)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        sum_v = torch.zeros(B, self.num_outputs, device=self.device)
        zero_spk_out = torch.zeros(B, self.num_outputs, device=self.device)
        total_steps = float(num_bins * F)

        for i in range(num_bins):
            with torch.no_grad():
                x_bin = x_bins[:, i, :, :]
                spk_count_hidden_bin = torch.zeros(B, self.num_hidden, device=self.device)
                for t in range(F):
                    cur_hidden = self.weights_hidden(x_bin[:, t, :]) + \
                        self.recurrent_weights_hidden(spk_hidden)
                    spk_hidden, (mem_hidden, isyn_hidden) = self.lif_hidden(
                        cur_hidden, (mem_hidden, isyn_hidden))
                    spk_count_hidden_bin += spk_hidden
            mem_hidden = mem_hidden.detach()
            isyn_hidden = isyn_hidden.detach()

            proxy_h = self.weights_hidden(all_input_counts[:, i, :]) + \
                self.recurrent_weights_hidden(spk_count_hidden_bin)
            proxy_h_rate = self.rates_hidden(proxy_h, spk_count_hidden_bin)
            proxy_o = self.weights_out(proxy_h_rate)

            mem_out = mem_out.detach()
            isyn_out = isyn_out.detach()
            for _step in range(F):
                _spk, (mem_out, isyn_out) = self.lif_out(
                    zero_spk_out, (mem_out, isyn_out), proxy_o)
                sum_v = sum_v + mem_out
        return sum_v / total_steps


class BPTTFeedforward(nn.Module):
    """The same feedforward network trained by BPTT with a surrogate gradient."""
    num_inputs: torch.jit.Final[int]
    num_hidden: torch.jit.Final[int]
    num_outputs: torch.jit.Final[int]
    surrogate_alpha: torch.jit.Final[float]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 dt: float, device: torch.device, surrogate_alpha: float = 2.0,
                 threshold: float = 1.0, reset: float = 0.0, tau_mem: float = 10e-3,
                 tau_syn: float = 2e-3, R: float = 5.0):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.surrogate_alpha = surrogate_alpha
        self.device = device

        self.weights_hidden = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.lif_hidden = _lif(threshold, reset, tau_mem, tau_syn, R, dt, device)
        self.weights_out = nn.Linear(num_hidden, num_outputs, bias=False, device=device)
        self.lif_out = _lif(_READOUT_THRESHOLD, reset, tau_mem, tau_syn, R, dt, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(2)
        x = x.float()
        B, SeqLen, _ = x.shape
        mem_hidden, isyn_hidden = self.lif_hidden.initialize_state(B, self.num_hidden)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        out_acc = torch.zeros(B, self.num_outputs, device=self.device)
        for t in range(SeqLen):
            cur_hidden = self.weights_hidden(x[:, t, :])
            spk_hidden, (mem_hidden, isyn_hidden) = self.lif_hidden(
                cur_hidden, (mem_hidden, isyn_hidden),
                use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
            cur_out = self.weights_out(spk_hidden)
            _spk, (mem_out, isyn_out) = self.lif_out(
                cur_out, (mem_out, isyn_out),
                use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
            out_acc = out_acc + mem_out
        return out_acc / float(SeqLen)


class BPTTRecurrent(nn.Module):
    """The same recurrent network trained by BPTT with a surrogate gradient."""
    num_inputs: torch.jit.Final[int]
    num_hidden: torch.jit.Final[int]
    num_outputs: torch.jit.Final[int]
    surrogate_alpha: torch.jit.Final[float]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 dt: float, device: torch.device, recurrent_prob: float = 1.0,
                 surrogate_alpha: float = 2.0, threshold: float = 1.0,
                 reset: float = 0.0, tau_mem: float = 10e-3, tau_syn: float = 2e-3,
                 R: float = 5.0):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.surrogate_alpha = surrogate_alpha
        self.device = device

        self.weights_hidden = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.lif_hidden = _lif(threshold, reset, tau_mem, tau_syn, R, dt, device)
        self.weights_out = nn.Linear(num_hidden, num_outputs, bias=False, device=device)
        self.lif_out = _lif(_READOUT_THRESHOLD, reset, tau_mem, tau_syn, R, dt, device)
        self.recurrent_weights_hidden = nn.Linear(num_hidden, num_hidden, bias=False, device=device)
        self.register_buffer('rec_mask', _init_recurrent(
            self.recurrent_weights_hidden, recurrent_prob, num_hidden, device))

    @torch.jit.unused
    def apply_recurrent_mask(self) -> None:
        """Keep pruned recurrent weights at zero; call after every optimizer step."""
        with torch.no_grad():
            self.recurrent_weights_hidden.weight.copy_(
                self.recurrent_weights_hidden.weight * self.rec_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(2)
        x = x.float()
        B, SeqLen, _ = x.shape
        mem_hidden, isyn_hidden = self.lif_hidden.initialize_state(B, self.num_hidden)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        spk_hidden = torch.zeros(B, self.num_hidden, device=self.device)
        out_acc = torch.zeros(B, self.num_outputs, device=self.device)
        for t in range(SeqLen):
            cur_hidden = self.weights_hidden(x[:, t, :]) + \
                self.recurrent_weights_hidden(spk_hidden)
            spk_hidden, (mem_hidden, isyn_hidden) = self.lif_hidden(
                cur_hidden, (mem_hidden, isyn_hidden),
                use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
            cur_out = self.weights_out(spk_hidden)
            _spk, (mem_out, isyn_out) = self.lif_out(
                cur_out, (mem_out, isyn_out),
                use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
            out_acc = out_acc + mem_out
        return out_acc / float(SeqLen)
