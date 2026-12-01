"""Neuron models used in the paper.

Every neuron is a ``torch.nn.Module`` whose ``forward`` advances the state by one
time step of length ``dt`` (exponential-Euler discretisation) and returns
``(spike, new_state)``. Parameters are stored as buffers on the device given at
construction, so build a neuron (and any network) directly on the device you will
run it on; moving it later with ``.to()`` is not supported.

All three neurons are current based: an incoming spike adds a jump to a synaptic
current that decays with ``tau_syn``, and that current drives the membrane.

- :class:`LIF`: the leaky integrate-and-fire neuron of Figs 1-3, 5 and 6.
- :class:`AdaptiveLIF`: adds a spike-triggered adaptation current (Fig 4).
- :class:`TwoCompartmentLIF`: a soma coupled to a passive dendrite (Supp. Fig. 7).

The same classes serve ChronoProp (hard threshold, simulated without gradients)
and the BPTT baseline (``use_surrogate=True``: the threshold is replaced in the
backward pass by the derivative of an arctangent, :class:`ATanSurrogate`).

Research-code names: ``LIF`` = ``CUBAPointLeaky``, ``AdaptiveLIF`` =
``CUBAPointAdaptiveLeaky`` (the paper's ChronoProp runs used its refractory twin
with a refractory period of 0, which is numerically identical),
``TwoCompartmentLIF`` = ``CUBAPassiveDendriticLeaky``.
"""
from typing import Optional

import torch
from torch import nn


class ATanSurrogate(torch.autograd.Function):
    """Heaviside step forward, arctangent-derivative surrogate backward.

    Used only by the BPTT baseline. ``alpha`` sets the steepness of the surrogate:
    d spike / d x = (alpha / 2) / (1 + (pi / 2 * alpha * x)^2).
    """

    @staticmethod
    def forward(ctx, x, alpha=2.0):
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        alpha = ctx.alpha
        grad_x = (alpha / 2) / (1.0 + (torch.pi / 2 * alpha * x).pow(2))
        return grad_output * grad_x, None


class LIF(nn.Module):
    """Current-based leaky integrate-and-fire neuron.

    One step::

        i_syn <- alpha_syn * i_syn + x                    (x: weighted input spikes)
        v     <- alpha_mem * v + R (1 - alpha_mem) (i_syn + I_ext)
        spike  = v > threshold;  v <- reset where spike

    with ``alpha = exp(-dt / tau)``. ``tau_mem`` and ``R`` may be floats or
    per-neuron tensors (Fig 6, time-constant mismatch). ``mem_noise_sigma`` adds
    Gaussian noise to ``v`` every step during training (Fig 6, membrane noise);
    it is 0 everywhere else.
    """
    mem_noise_active: torch.jit.Final[bool]
    eval_inject_noise: bool

    def __init__(self, threshold: float, reset: float, tau_mem, tau_syn: float, R,
                 dt: float, device: torch.device, mem_noise_sigma=0.0):
        super().__init__()
        self.device = device

        if isinstance(tau_mem, (int, float)):
            alpha_mem = torch.exp(torch.tensor(-dt / tau_mem))
        else:
            alpha_mem = torch.exp(-dt / tau_mem)
        alpha_syn = torch.exp(torch.tensor(-dt / tau_syn))
        one_minus_alpha_mem = 1.0 - alpha_mem

        self.register_buffer('threshold', torch.tensor(threshold, device=self.device))
        self.register_buffer('reset', torch.tensor(reset, device=self.device))
        self.register_buffer('alpha_mem', alpha_mem.to(self.device))
        self.register_buffer('alpha_syn', alpha_syn.to(self.device))
        # R * (1 - alpha_mem) turns a current into a voltage step.
        voltage_scale = R * one_minus_alpha_mem
        self.register_buffer('voltage_scale', voltage_scale.to(self.device))

        if isinstance(mem_noise_sigma, (int, float)):
            mem_noise_sigma_t = torch.tensor(float(mem_noise_sigma))
        else:
            mem_noise_sigma_t = mem_noise_sigma.float()
        self.register_buffer('mem_noise_sigma', mem_noise_sigma_t.to(self.device))
        self.mem_noise_active = bool(float(mem_noise_sigma_t.max()) > 0.0)
        # Set to True only by the hardware-defect evaluation (chronoprop.defects).
        self.eval_inject_noise = False

    @torch.jit.export
    def initialize_state(self, batch_size: int, num_neurons: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the zero state ``(v, i_syn)`` of shape ``[batch_size, num_neurons]``."""
        shape = (batch_size, num_neurons)
        mem = torch.zeros(shape, device=self.device)
        isyn = torch.zeros(shape, device=self.device)
        return mem, isyn

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor],
                external_current: Optional[torch.Tensor] = None,
                use_surrogate: bool = False, surrogate_alpha: float = 2.0):
        mem, isyn = state
        new_isyn = self.alpha_syn * isyn + x
        total_current = new_isyn
        if external_current is not None:
            total_current = total_current + external_current
        new_mem = self.alpha_mem * mem + self.voltage_scale * total_current
        if (self.mem_noise_active or self.eval_inject_noise) and \
                (self.training or self.eval_inject_noise):
            new_mem = new_mem + torch.randn_like(new_mem) * self.mem_noise_sigma
        if use_surrogate:
            spike = ATanSurrogate.apply(new_mem - self.threshold, surrogate_alpha)
        else:
            spike = (new_mem > self.threshold).float()
        mem = new_mem * (1 - spike.detach()) + self.reset * spike.detach()
        return spike, (mem, new_isyn)


class AdaptiveLIF(nn.Module):
    """Current-based LIF neuron with an adaptation current ``w`` (Fig 4).

    The adaptation current opposes the drive and decays with ``tau_w``. Every
    spike increments it by ``spike_triggered_adaptation`` (b); a subthreshold
    coupling ``subthreshold_adaptation`` (a) is supported and is 0 in the paper.
    """

    def __init__(self, threshold: float, reset: float, tau_mem: float, tau_syn: float,
                 R: float, tau_w: float, subthreshold_adaptation: float,
                 spike_triggered_adaptation: float, dt: float, device: torch.device):
        super().__init__()
        self.device = device

        alpha_mem = torch.exp(torch.tensor(-dt / tau_mem))
        alpha_syn = torch.exp(torch.tensor(-dt / tau_syn))
        beta = torch.exp(torch.tensor(-dt / tau_w))
        one_minus_alpha_mem = 1.0 - alpha_mem
        one_minus_beta = 1.0 - beta

        self.register_buffer('threshold', torch.tensor(threshold, device=self.device))
        self.register_buffer('reset', torch.tensor(reset, device=self.device))
        self.register_buffer('alpha_mem', alpha_mem.to(self.device))
        self.register_buffer('alpha_syn', alpha_syn.to(self.device))
        self.register_buffer('beta', beta.to(self.device))
        self.register_buffer('voltage_scale', (R * one_minus_alpha_mem).to(self.device))
        self.register_buffer('adaptation_scale', one_minus_alpha_mem.to(self.device))
        self.register_buffer('subthreshold_increment',
                             (subthreshold_adaptation * one_minus_beta).to(self.device))
        self.register_buffer('spike_increment',
                             torch.tensor(spike_triggered_adaptation, device=self.device))

    @torch.jit.export
    def initialize_state(self, batch_size: int, num_neurons: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the zero state ``(v, i_syn, w)``."""
        shape = (batch_size, num_neurons)
        mem = torch.zeros(shape, device=self.device)
        isyn = torch.zeros(shape, device=self.device)
        w = torch.zeros(shape, device=self.device)
        return mem, isyn, w

    def forward(self, x, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                external_current: Optional[torch.Tensor] = None,
                use_surrogate: bool = False, surrogate_alpha: float = 2.0):
        mem, isyn, w = state
        new_isyn = self.alpha_syn * isyn + x
        total_current = new_isyn
        if external_current is not None:
            total_current = total_current + external_current
        scaled_adaptation = self.adaptation_scale * w
        mem_hat = self.alpha_mem * mem + self.voltage_scale * total_current - scaled_adaptation
        if use_surrogate:
            spike = ATanSurrogate.apply(mem_hat - self.threshold, surrogate_alpha)
        else:
            spike = (mem_hat > self.threshold).float()
        mem = mem_hat * (1 - spike.detach()) + self.reset * spike.detach()
        # The spike is not detached here: under BPTT the surrogate gradient also
        # flows through the spike-triggered adaptation.
        w = self.beta * w + self.subthreshold_increment * mem + self.spike_increment * spike
        return spike, (mem, new_isyn, w)


class TwoCompartmentLIF(nn.Module):
    """Two-compartment current-based LIF: a spiking soma coupled to a passive dendrite.

    Soma and dendrite each receive their own synaptic input (``X_soma``,
    ``X_dend``). The dendrite is a leaky integrator coupled to the soma through
    ``coupling``; its input is scaled down by ``scale_dend``. Only the soma has a
    threshold and a reset (Supp. Fig. 7).
    """

    def __init__(self, threshold_soma: float, reset_soma: float, tau_mem: float,
                 tau_syn: float, R: float, scale_dend: float, coupling: float,
                 dt: float, device: torch.device):
        super().__init__()
        self.device = device

        alpha = torch.exp(torch.tensor(-dt / tau_mem))
        alpha_syn = torch.exp(torch.tensor(-dt / tau_syn))
        one_minus_alpha = 1.0 - alpha

        self.register_buffer('alpha', alpha.to(self.device))
        self.register_buffer('alpha_syn', alpha_syn.to(self.device))
        self.register_buffer('threshold_soma', torch.tensor(threshold_soma, device=self.device))
        self.register_buffer('reset_soma', torch.tensor(reset_soma, device=self.device))
        self.register_buffer('input_scale_soma', (one_minus_alpha * R).to(self.device))
        self.register_buffer('input_scale_dend', (R / scale_dend * one_minus_alpha).to(self.device))
        self.register_buffer('scaled_coupling', (coupling * one_minus_alpha).to(self.device))

    @torch.jit.export
    def initialize_state(self, batch_size: int, num_neurons: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the zero state ``(v_soma, v_dend, i_syn_soma, i_syn_dend)``."""
        shape = (batch_size, num_neurons)
        mem_soma = torch.zeros(shape, device=self.device)
        mem_dend = torch.zeros(shape, device=self.device)
        i_syn_soma = torch.zeros(shape, device=self.device)
        i_syn_dend = torch.zeros(shape, device=self.device)
        return mem_soma, mem_dend, i_syn_soma, i_syn_dend

    def forward(self, X_soma: torch.Tensor, X_dend: torch.Tensor,
                state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
                external_current_soma: Optional[torch.Tensor] = None,
                external_current_dend: Optional[torch.Tensor] = None,
                use_surrogate: bool = False, surrogate_alpha: float = 2.0):
        mem_soma, mem_dend, i_syn_soma, i_syn_dend = state
        new_i_syn_soma = self.alpha_syn * i_syn_soma + X_soma
        new_i_syn_dend = self.alpha_syn * i_syn_dend + X_dend
        total_soma = new_i_syn_soma
        total_dend = new_i_syn_dend
        if external_current_soma is not None:
            total_soma = total_soma + external_current_soma
        if external_current_dend is not None:
            total_dend = total_dend + external_current_dend

        diff = mem_soma - mem_dend
        dend_current = total_dend * self.input_scale_dend + diff * self.scaled_coupling
        mem_dend = mem_dend * self.alpha + dend_current

        scaled_input = self.input_scale_soma * total_soma
        scaled_coupling = self.scaled_coupling * diff
        mem_soma_hat = mem_soma * self.alpha + scaled_input - scaled_coupling

        if use_surrogate:
            spike_soma = ATanSurrogate.apply(mem_soma_hat - self.threshold_soma, surrogate_alpha)
        else:
            spike_soma = (mem_soma_hat > self.threshold_soma).float()
        mem_soma = mem_soma_hat * (1 - spike_soma.detach()) + self.reset_soma * spike_soma.detach()
        return spike_soma, (mem_soma, mem_dend, new_i_syn_soma, new_i_syn_dend)
