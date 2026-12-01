"""The network of Figs 5 and 6, trained by ChronoProp or by BPTT.

One recurrent hidden layer of LIF neurons with a non-spiking readout, as in Fig 3,
plus the three techniques of Fig 5:

- **receptive fields**: hidden neuron ``i`` sees a window of ``rf_window``
  neighbouring input channels (after pooling), the windows spread evenly over the
  channels; the masked input weights stay zero and receive no gradient;
- **sparse recurrence**: a fraction ``recurrent_prob`` of the recurrent synapses
  exists, fixed at construction;
- **dropout**: during training each hidden neuron is silenced for a whole
  recording with probability ``dropout_p`` (one draw per neuron and recording,
  held for every step, without rescaling, so the FI fit stays valid).

Input pooling and channel jitter act on the data (:mod:`chronoprop.data`), the
cosine schedule in :func:`chronoprop.train.train`.

The hidden neurons may differ: ``tau_mem_hidden`` and ``R_hidden`` are per-neuron
tensors, and the proxy gets one FI fit per neuron. In the paper they differ only
under the time-constant mismatch of Fig 6; everywhere else they are identical.

Research-code names: ``CUBAHeterogeneousRecurrentTemporalRatepropNet`` and its
surrogate-gradient twin ``CUBAHeterogeneousRecurrentTemporalSurrogateNet``, with
the paper's settings fixed (non-spiking readout, one step per input frame,
recurrent spikes carried across windows). Parameter and buffer names are those of
the research code, so the released networks load unchanged (see
:func:`chronoprop.pretrained.load_state_dict`).
"""
import torch
from torch import nn

from ..neurons import LIF
from ..proxy import SpikesToRate
from .temporal import _READOUT_THRESHOLD, _init_recurrent


def _receptive_fields(num_hidden: int, num_inputs: int, rf_window: int,
                      rf_connections: int, device):
    """Evenly spread windows of ``rf_window`` channels, optionally sparsified to
    ``rf_connections`` random channels each (same random-number use as the paper)."""
    rf_mask = torch.zeros(num_hidden, num_inputs, device=device)
    if num_hidden == 1:
        start = (num_inputs - rf_window) // 2
        rf_mask[0, start:start + rf_window] = 1.0
    else:
        stride = (num_inputs - rf_window) / (num_hidden - 1)
        for i in range(num_hidden):
            start = round(i * stride)
            rf_mask[i, start:start + rf_window] = 1.0
    if rf_connections < rf_window:
        for i in range(num_hidden):
            active = rf_mask[i].nonzero(as_tuple=False).squeeze(1)
            drop = active[torch.randperm(len(active), device=device)[rf_connections:]]
            rf_mask[i, drop] = 0.0
    return rf_mask


class ChronoPropTechniques(nn.Module):
    """The network of Figs 5 and 6 trained by ChronoProp.

    Args:
        num_inputs: input channels the network sees (after pooling; 140 on SHD).
        num_hidden, num_outputs: layer sizes (Fig 5's best SHD network: 512, 20).
        window_steps: steps per ChronoProp time window (100 at dt = 0.1 ms).
        tau_mem_hidden: per-neuron membrane time constants, tensor ``[num_hidden]``.
        R_hidden: membrane resistance, a float or a tensor ``[num_hidden]``.
        proxy_gain, proxy_threshold: per-neuron FI fit on the proxy's axis,
            tensors ``[num_hidden]``.
        dt: simulation step in seconds.
        recurrent_prob: fraction of recurrent synapses that exist.
        rf_window, rf_connections: receptive-field width and synapses per window
            (0, 0 = every neuron sees every channel).
        dropout_p: probability that a hidden neuron is silenced for a training recording.
        input_pool_size: channels summed per input (only rescales the initial
            input weights to the pooled input's variance).
        tau_mem_out, R_out: readout neuron (floats, or per-class tensors under the
            time-constant mismatch of Fig 6).
        mem_noise_sigma, mem_noise_sigma_out: membrane noise per step (Fig 6).
    """
    num_inputs: torch.jit.Final[int]
    num_hidden: torch.jit.Final[int]
    num_outputs: torch.jit.Final[int]
    frames_per_bin: torch.jit.Final[int]
    dropout_p: torch.jit.Final[float]
    dt: torch.jit.Final[float]

    def __init__(self, num_inputs: int, num_hidden: int, num_outputs: int,
                 window_steps: int, tau_mem_hidden: torch.Tensor, R_hidden,
                 proxy_gain: torch.Tensor, proxy_threshold: torch.Tensor,
                 dt: float, device: torch.device, recurrent_prob: float = 0.25,
                 rf_window: int = 40, rf_connections: int = 40, dropout_p: float = 0.025,
                 input_pool_size: int = 5, threshold: float = 1.0, reset: float = 0.0,
                 tau_syn: float = 2e-3, tau_mem_out=10e-3, R_out=5.0,
                 mem_noise_sigma=0.0, mem_noise_sigma_out=0.0):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.frames_per_bin = window_steps
        self.dropout_p = dropout_p
        self.dt = dt
        self.device = device

        self.register_buffer('tau_mem_hidden_values', tau_mem_hidden.clone())
        if isinstance(R_hidden, torch.Tensor):
            self.register_buffer('R_hidden_values', R_hidden.clone())

        # Construction order = the research code's, so a seed gives the same network.
        self.weights_hidden = nn.Linear(num_inputs, num_hidden, bias=False, device=device)
        self.lif_hidden = LIF(threshold=threshold, reset=reset, R=R_hidden,
                              tau_mem=tau_mem_hidden, tau_syn=tau_syn, dt=dt,
                              device=device, mem_noise_sigma=mem_noise_sigma)
        self.weights_out = nn.Linear(num_hidden, num_outputs, bias=False, device=device)
        self.lif_out = LIF(threshold=_READOUT_THRESHOLD, reset=reset, R=R_out,
                           tau_mem=tau_mem_out, tau_syn=tau_syn, dt=dt, device=device,
                           mem_noise_sigma=mem_noise_sigma_out)
        self.recurrent_weights_hidden = nn.Linear(num_hidden, num_hidden, bias=False,
                                                  device=device)
        self.register_buffer('rec_mask', _init_recurrent(
            self.recurrent_weights_hidden, recurrent_prob, num_hidden, device))

        if (rf_window > 0) != (rf_connections > 0):
            raise ValueError('rf_window and rf_connections must both be 0 or both > 0')
        if rf_window > 0:
            self.register_buffer('rf_mask', _receptive_fields(
                num_hidden, num_inputs, rf_window, rf_connections, device))
            # Re-initialize the kept input weights with their true fan-in; a pooled
            # input sums input_pool_size channels, so its variance is that much larger.
            self.weights_hidden.weight.data *= self.rf_mask
            bound = 1.0 / ((rf_connections * input_pool_size) ** 0.5)
            nonzero = self.rf_mask.bool()
            self.weights_hidden.weight.data[nonzero] = torch.empty(
                nonzero.sum().item(), device=device).uniform_(-bound, bound)
        else:
            self.register_buffer('rf_mask', torch.ones(num_hidden, num_inputs, device=device))
        # Masked input weights receive no gradient.
        self.weights_hidden.weight.register_hook(lambda grad: grad * self.rf_mask)

        self.rates_hidden = SpikesToRate(gain=proxy_gain, threshold=proxy_threshold)

    @torch.jit.unused
    def apply_recurrent_mask(self) -> None:
        """Keep the absent recurrent and input synapses at zero; call after every
        optimizer step."""
        with torch.no_grad():
            self.recurrent_weights_hidden.weight.copy_(
                self.recurrent_weights_hidden.weight * self.rec_mask)
            self.weights_hidden.weight.copy_(self.weights_hidden.weight * self.rf_mask)

    def dropout_mask(self, B: int) -> torch.Tensor:
        """``[B, num_hidden]``: 0 for the neurons silenced in each of ``B`` recordings
        (training only; all ones in evaluation)."""
        if self.training and self.dropout_p > 0.0:
            return (torch.rand(B, self.num_hidden, device=self.device)
                    < 1.0 - self.dropout_p).float()
        return torch.ones(B, self.num_hidden, device=self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(2)
        x = x.float()
        B, SeqLen, _ = x.shape
        F = self.frames_per_bin
        num_bins = SeqLen // F
        x_bins = x[:, :num_bins * F, :].reshape(B, num_bins, F, -1)
        all_input_counts = x_bins.sum(dim=2)
        mask = self.dropout_mask(B)

        mem_hidden, isyn_hidden = self.lif_hidden.initialize_state(B, self.num_hidden)
        spk_hidden = torch.zeros(B, self.num_hidden, device=self.device)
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
                    cur_hidden = self.weights_hidden(x_bin[:, t, :]) + \
                        self.recurrent_weights_hidden(spk_hidden)
                    spk_hidden, (mem_hidden, isyn_hidden) = self.lif_hidden(
                        cur_hidden, (mem_hidden, isyn_hidden))
                    spk_hidden = spk_hidden * mask
                    spk_count_hidden_bin += spk_hidden
            mem_hidden = mem_hidden.detach()
            isyn_hidden = isyn_hidden.detach()

            # 2. Proxy: counts forward, per-neuron FI fit backward.
            proxy_h = self.weights_hidden(all_input_counts[:, i, :]) + \
                self.recurrent_weights_hidden(spk_count_hidden_bin)
            proxy_h_rate = self.rates_hidden(proxy_h, spk_count_hidden_bin)
            proxy_o = self.weights_out(proxy_h_rate)

            # 3. Readout, with the gradient starting fresh at the window boundary.
            mem_out = mem_out.detach()
            isyn_out = isyn_out.detach()
            for _step in range(F):
                _spk, (mem_out, isyn_out) = self.lif_out(
                    zero_spk_out, (mem_out, isyn_out), proxy_o)
                sum_v = sum_v + mem_out
        return sum_v / total_steps


class BPTTTechniques(ChronoPropTechniques):
    """The same network trained by BPTT, Fig 6's control.

    Built by the same constructor, so a seed gives the same weights and masks as
    :class:`ChronoPropTechniques`. The hidden layer is simulated with the surrogate
    spike function and differentiated through the whole recording; every hidden
    spike enters the readout synapse at the step it fires. The proxy's FI fit is
    stored and never used.
    """
    surrogate_alpha: torch.jit.Final[float]

    def __init__(self, *args, surrogate_alpha: float = 2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.surrogate_alpha = surrogate_alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(2)
        x = x.float()
        B, SeqLen, _ = x.shape
        # Whole windows only, so both methods see the same input.
        num_steps = (SeqLen // self.frames_per_bin) * self.frames_per_bin
        mask = self.dropout_mask(B)

        mem_hidden, isyn_hidden = self.lif_hidden.initialize_state(B, self.num_hidden)
        mem_out, isyn_out = self.lif_out.initialize_state(B, self.num_outputs)
        spk_hidden = torch.zeros(B, self.num_hidden, device=self.device)
        sum_v = torch.zeros(B, self.num_outputs, device=self.device)
        for t in range(num_steps):
            cur_hidden = self.weights_hidden(x[:, t, :]) + \
                self.recurrent_weights_hidden(spk_hidden)
            spk_hidden, (mem_hidden, isyn_hidden) = self.lif_hidden(
                cur_hidden, (mem_hidden, isyn_hidden),
                use_surrogate=True, surrogate_alpha=self.surrogate_alpha)
            spk_hidden = spk_hidden * mask
            _spk_out, (mem_out, isyn_out) = self.lif_out(
                self.weights_out(spk_hidden), (mem_out, isyn_out))
            sum_v = sum_v + mem_out
        return sum_v / float(num_steps)
