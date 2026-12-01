"""Networks of adaptive neurons for event streams (Fig 4).

The Fig 3 networks (:mod:`chronoprop.networks.temporal`) with one change: the
hidden neurons are :class:`~chronoprop.neurons.AdaptiveLIF`, whose adaptation
current ``w`` grows with every spike and decays with ``tau_w``, so a neuron's
response to the same input depends on its recent firing.

ChronoProp needs one extra number per neuron and window for this: the window's
mean adaptation ``w``, read from the simulation like the spike counts. The proxy
(:class:`~chronoprop.proxy.SpikesToRateAdaptive`) is fitted to the neuron's FI
plane, ``count = max(0, gain * (I - thr0 - alpha * w))``, so adaptation moves the
threshold above which a neuron receives a gradient. Everything else (windows,
carried states, the non-spiking readout) is as in Fig 3.

BPTT simulates the same network step by step; its surrogate gradient also flows
through the adaptation current.

Research-code names: ``CUBAAdaptive2DTemporalRatepropNet``,
``CUBAAdaptive2DRecurrentTemporalRatepropNet``, ``CUBAAdaptiveTemporalSurrogateNet``,
``CUBAAdaptiveRecurrentTemporalSurrogateNet``, with the paper's settings fixed (no
refractory period, one step per input frame, recurrent spikes carried across windows).
"""
import torch
from torch import nn

from ..neurons import AdaptiveLIF
from ..proxy import SpikesToRateAdaptive
from .temporal import _READOUT_THRESHOLD, _init_recurrent, _lif


def _adaptive(threshold, reset, tau_mem, tau_syn, R, tau_w, a, b, dt, device):
    return AdaptiveLIF(threshold=threshold, reset=reset, R=R, tau_mem=tau_mem,
                       tau_syn=tau_syn, tau_w=tau_w, subthreshold_adaptation=a,
                       spike_triggered_adaptation=b, dt=dt, device=device)


class ChronoPropAdaptiveFeedforward(nn.Module):
    """Feedforward network of adaptive neurons trained by ChronoProp.

    ``proxy_gain``, ``proxy_thr0`` and ``proxy_alpha`` are the FI-plane fit on the
    proxy's axis (:func:`chronoprop.fi.proxy_from_adaptive_neuron`).
    """
    num_inputs: torch.jit.Final[int]
    num_hidden: torch.jit.Final[int]
    num_outputs: torch.jit.Final[int]
    window_steps: torch.jit.Final[int]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 window_steps: int, proxy_gain: float, proxy_thr0: float,
                 proxy_alpha: float, dt: float, device: torch.device,
                 tau_w: float = 150e-3, spike_triggered_adaptation: float = 2.0,
                 subthreshold_adaptation: float = 0.0, threshold: float = 1.0,
                 reset: float = 0.0, tau_mem: float = 10e-3, tau_syn: float = 2e-3,
                 R: float = 5.0):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.window_steps = window_steps
        self.device = device

        self.weights_hidden = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.lif_hidden = _adaptive(threshold, reset, tau_mem, tau_syn, R, tau_w,
                                    subthreshold_adaptation, spike_triggered_adaptation,
                                    dt, device)
        self.weights_out = nn.Linear(num_hidden, num_outputs, bias=False, device=device)
        self.lif_out = _lif(_READOUT_THRESHOLD, reset, tau_mem, tau_syn, R, dt, device)
        self.rates_hidden = SpikesToRateAdaptive(gain=proxy_gain, thr0=proxy_thr0,
                                                 alpha=proxy_alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(2)
        x = x.float()
        B, SeqLen, _ = x.shape
        F = self.window_steps
        num_bins = SeqLen // F
        x_bins = x[:, :num_bins * F, :].reshape(B, num_bins, F, -1)
        all_input_counts = x_bins.sum(dim=2)

        mem_hidden, isyn_hidden, w_hidden = self.lif_hidden.initialize_state(B, self.num_hidden)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        sum_v = torch.zeros(B, self.num_outputs, device=self.device)
        zero_spk_out = torch.zeros(B, self.num_outputs, device=self.device)
        total_steps = float(num_bins * F)

        for i in range(num_bins):
            # 1. Simulate the hidden layer for one window, without gradients:
            #    spike counts and the window's mean adaptation.
            with torch.no_grad():
                x_bin = x_bins[:, i, :, :]
                spk_count_hidden_bin = torch.zeros(B, self.num_hidden, device=self.device)
                w_sum_hidden_bin = torch.zeros(B, self.num_hidden, device=self.device)
                for t in range(F):
                    cur_hidden = self.weights_hidden(x_bin[:, t, :])
                    spk_hidden, (mem_hidden, isyn_hidden, w_hidden) = self.lif_hidden(
                        cur_hidden, (mem_hidden, isyn_hidden, w_hidden))
                    spk_count_hidden_bin += spk_hidden
                    w_sum_hidden_bin += w_hidden
                w_bin = w_sum_hidden_bin / float(F)
            mem_hidden = mem_hidden.detach()
            isyn_hidden = isyn_hidden.detach()
            w_hidden = w_hidden.detach()

            # 2. Proxy: counts forward, fitted FI plane backward.
            proxy_h = self.weights_hidden(all_input_counts[:, i, :])
            proxy_h_rate = self.rates_hidden(proxy_h, spk_count_hidden_bin, w_bin)
            proxy_o = self.weights_out(proxy_h_rate)

            # 3. Readout: gradient starts fresh at the window boundary.
            mem_out = mem_out.detach()
            isyn_out = isyn_out.detach()
            for _step in range(F):
                _spk, (mem_out, isyn_out) = self.lif_out(
                    zero_spk_out, (mem_out, isyn_out), proxy_o)
                sum_v = sum_v + mem_out
        return sum_v / total_steps


class ChronoPropAdaptiveRecurrent(nn.Module):
    """Recurrent network of adaptive neurons trained by ChronoProp."""
    num_inputs: torch.jit.Final[int]
    num_hidden: torch.jit.Final[int]
    num_outputs: torch.jit.Final[int]
    window_steps: torch.jit.Final[int]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 window_steps: int, proxy_gain: float, proxy_thr0: float,
                 proxy_alpha: float, dt: float, device: torch.device,
                 recurrent_prob: float = 1.0, tau_w: float = 150e-3,
                 spike_triggered_adaptation: float = 2.0,
                 subthreshold_adaptation: float = 0.0, threshold: float = 1.0,
                 reset: float = 0.0, tau_mem: float = 10e-3, tau_syn: float = 2e-3,
                 R: float = 5.0):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.window_steps = window_steps
        self.device = device

        self.weights_hidden = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.lif_hidden = _adaptive(threshold, reset, tau_mem, tau_syn, R, tau_w,
                                    subthreshold_adaptation, spike_triggered_adaptation,
                                    dt, device)
        self.weights_out = nn.Linear(num_hidden, num_outputs, bias=False, device=device)
        self.lif_out = _lif(_READOUT_THRESHOLD, reset, tau_mem, tau_syn, R, dt, device)
        self.recurrent_weights_hidden = nn.Linear(num_hidden, num_hidden, bias=False, device=device)
        self.register_buffer('rec_mask', _init_recurrent(
            self.recurrent_weights_hidden, recurrent_prob, num_hidden, device))
        self.rates_hidden = SpikesToRateAdaptive(gain=proxy_gain, thr0=proxy_thr0,
                                                 alpha=proxy_alpha)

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

        mem_hidden, isyn_hidden, w_hidden = self.lif_hidden.initialize_state(B, self.num_hidden)
        spk_hidden = torch.zeros(B, self.num_hidden, device=self.device)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        sum_v = torch.zeros(B, self.num_outputs, device=self.device)
        zero_spk_out = torch.zeros(B, self.num_outputs, device=self.device)
        total_steps = float(num_bins * F)

        for i in range(num_bins):
            with torch.no_grad():
                x_bin = x_bins[:, i, :, :]
                spk_count_hidden_bin = torch.zeros(B, self.num_hidden, device=self.device)
                w_sum_hidden_bin = torch.zeros(B, self.num_hidden, device=self.device)
                for t in range(F):
                    cur_hidden = self.weights_hidden(x_bin[:, t, :]) + \
                        self.recurrent_weights_hidden(spk_hidden)
                    spk_hidden, (mem_hidden, isyn_hidden, w_hidden) = self.lif_hidden(
                        cur_hidden, (mem_hidden, isyn_hidden, w_hidden))
                    spk_count_hidden_bin += spk_hidden
                    w_sum_hidden_bin += w_hidden
                w_bin = w_sum_hidden_bin / float(F)
            mem_hidden = mem_hidden.detach()
            isyn_hidden = isyn_hidden.detach()
            w_hidden = w_hidden.detach()

            proxy_h = self.weights_hidden(all_input_counts[:, i, :]) + \
                self.recurrent_weights_hidden(spk_count_hidden_bin)
            proxy_h_rate = self.rates_hidden(proxy_h, spk_count_hidden_bin, w_bin)
            proxy_o = self.weights_out(proxy_h_rate)

            mem_out = mem_out.detach()
            isyn_out = isyn_out.detach()
            for _step in range(F):
                _spk, (mem_out, isyn_out) = self.lif_out(
                    zero_spk_out, (mem_out, isyn_out), proxy_o)
                sum_v = sum_v + mem_out
        return sum_v / total_steps


class BPTTAdaptiveFeedforward(nn.Module):
    """The same feedforward network of adaptive neurons trained by BPTT."""
    num_inputs: torch.jit.Final[int]
    num_hidden: torch.jit.Final[int]
    num_outputs: torch.jit.Final[int]
    surrogate_alpha: torch.jit.Final[float]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 dt: float, device: torch.device, surrogate_alpha: float = 2.0,
                 tau_w: float = 150e-3, spike_triggered_adaptation: float = 2.0,
                 subthreshold_adaptation: float = 0.0, threshold: float = 1.0,
                 reset: float = 0.0, tau_mem: float = 10e-3, tau_syn: float = 2e-3,
                 R: float = 5.0):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.surrogate_alpha = surrogate_alpha
        self.device = device

        self.weights_hidden = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.lif_hidden = _adaptive(threshold, reset, tau_mem, tau_syn, R, tau_w,
                                    subthreshold_adaptation, spike_triggered_adaptation,
                                    dt, device)
        self.weights_out = nn.Linear(num_hidden, num_outputs, bias=False, device=device)
        self.lif_out = _lif(_READOUT_THRESHOLD, reset, tau_mem, tau_syn, R, dt, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(2)
        x = x.float()
        B, SeqLen, _ = x.shape
        mem_hidden, isyn_hidden, w_hidden = self.lif_hidden.initialize_state(B, self.num_hidden)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        out_acc = torch.zeros(B, self.num_outputs, device=self.device)
        for t in range(SeqLen):
            cur_hidden = self.weights_hidden(x[:, t, :])
            spk_hidden, (mem_hidden, isyn_hidden, w_hidden) = self.lif_hidden(
                cur_hidden, (mem_hidden, isyn_hidden, w_hidden),
                use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
            cur_out = self.weights_out(spk_hidden)
            _spk, (mem_out, isyn_out) = self.lif_out(
                cur_out, (mem_out, isyn_out),
                use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
            out_acc = out_acc + mem_out
        return out_acc / float(SeqLen)


class BPTTAdaptiveRecurrent(nn.Module):
    """The same recurrent network of adaptive neurons trained by BPTT."""
    num_inputs: torch.jit.Final[int]
    num_hidden: torch.jit.Final[int]
    num_outputs: torch.jit.Final[int]
    surrogate_alpha: torch.jit.Final[float]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 dt: float, device: torch.device, recurrent_prob: float = 1.0,
                 surrogate_alpha: float = 2.0, tau_w: float = 150e-3,
                 spike_triggered_adaptation: float = 2.0,
                 subthreshold_adaptation: float = 0.0, threshold: float = 1.0,
                 reset: float = 0.0, tau_mem: float = 10e-3, tau_syn: float = 2e-3,
                 R: float = 5.0):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.surrogate_alpha = surrogate_alpha
        self.device = device

        self.weights_hidden = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.lif_hidden = _adaptive(threshold, reset, tau_mem, tau_syn, R, tau_w,
                                    subthreshold_adaptation, spike_triggered_adaptation,
                                    dt, device)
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
        mem_hidden, isyn_hidden, w_hidden = self.lif_hidden.initialize_state(B, self.num_hidden)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        spk_hidden = torch.zeros(B, self.num_hidden, device=self.device)
        out_acc = torch.zeros(B, self.num_outputs, device=self.device)
        for t in range(SeqLen):
            cur_hidden = self.weights_hidden(x[:, t, :]) + \
                self.recurrent_weights_hidden(spk_hidden)
            spk_hidden, (mem_hidden, isyn_hidden, w_hidden) = self.lif_hidden(
                cur_hidden, (mem_hidden, isyn_hidden, w_hidden),
                use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
            cur_out = self.weights_out(spk_hidden)
            _spk, (mem_out, isyn_out) = self.lif_out(
                cur_out, (mem_out, isyn_out),
                use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
            out_acc = out_acc + mem_out
        return out_acc / float(SeqLen)
