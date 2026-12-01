"""Simulated hardware defects (Fig 6).

Four defects of analog neuromorphic chips, each applied on its own:

- **membrane noise**: Gaussian noise added to every membrane potential at every
  step, declared as its steady-state standard deviation in units of the firing
  threshold (``sigma_Vinf / theta``) and converted to a per-step value by
  :func:`membrane_noise_step_sigma`;
- **weight noise**: every synapse is programmed with an error, declared as a
  fraction of the full-scale weight (``0.10`` = 10% of full scale); one draw is a
  chip, fixed for a whole evaluation pass;
- **weight quantization**: every synapse stored on a symmetric grid of
  ``2**bits - 1`` levels;
- **tau mismatch**: every neuron's membrane time constant varies across the chip.
  The spread arises in the leak conductance, so tau and the membrane resistance R
  scale together by the same factor (log-normal, median 1, the declared
  coefficient of variation); the chip is frozen for the network's lifetime.

Weight noise and quantization map each layer's weights onto the device with the
range that minimizes the expected weight error (:func:`noise_full_scale`,
:func:`quantization_full_scale`). Synapses that do not exist (outside the
receptive fields, absent recurrent connections) are not devices: they take no
error and never set a range. Every on-chip neuron takes every defect, the
readout included.

Hardware-in-the-loop (HIL) training applies the defect during training
(:class:`Defects` passed to :func:`chronoprop.train.train`); post-training
perturbation (PTP) applies it to a network trained without it, only at test.

Research-code names: ``MemNoiseContext``, ``WeightNoiseContext`` and
``WeightQuantContext`` with the ``'mse'`` mapping, ``mem_noise_step_sigma``,
``mse_full_scale``, ``mse_quant_scale``, ``sample_leak_factors``.
"""
import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch import nn

#: The weight arrays a chip stores: input, recurrent and readout synapses.
WEIGHT_ARRAYS = ('weights_hidden', 'recurrent_weights_hidden', 'weights_out')


def _structural_mask(model: nn.Module, name: str):
    if name == 'weights_hidden' and hasattr(model, 'rf_mask'):
        return model.rf_mask
    if name == 'recurrent_weights_hidden' and hasattr(model, 'rec_mask'):
        return model.rec_mask
    return None


def _arrays(model: nn.Module):
    return [(name, getattr(model, name).weight) for name in WEIGHT_ARRAYS
            if hasattr(model, name)]


def _existing(model: nn.Module, name: str, w: torch.Tensor) -> torch.Tensor:
    """The synapses of an array that exist, flattened."""
    mask = _structural_mask(model, name)
    return w.detach()[mask.bool()] if mask is not None else w.detach().flatten()


def membrane_noise_step_sigma(sigma_vinf, tau_mem, dt: float):
    """Per-step noise that gives a steady-state membrane jitter ``sigma_vinf``.

    The noisy membrane is an Ornstein-Uhlenbeck process: a per-step increment of
    standard deviation ``s`` and decay ``alpha = exp(-dt / tau)`` give a stationary
    standard deviation ``s / sqrt(1 - alpha**2)``. ``tau_mem`` may be a tensor.
    """
    is_tensor = isinstance(tau_mem, torch.Tensor)
    tau = tau_mem if is_tensor else torch.tensor(float(tau_mem))
    alpha = torch.exp(-dt / tau)
    step = sigma_vinf * torch.sqrt(1.0 - alpha * alpha)
    return step if is_tensor else float(step)


class MembraneNoise:
    """Context manager: every on-chip membrane (hidden and readout) receives
    Gaussian noise of per-step standard deviation ``sigma`` during the wrapped
    forward passes, in evaluation too. ``sigma <= 0`` does nothing."""

    def __init__(self, model: nn.Module, sigma: float):
        self.model = model
        self.sigma = float(sigma)
        self._snapshots = []

    def __enter__(self):
        if self.sigma <= 0:
            return self
        self._snapshots = []
        with torch.no_grad():
            for lif in [getattr(self.model, n) for n in ('lif_hidden', 'lif_out')
                        if hasattr(self.model, n)]:
                buf = lif.mem_noise_sigma
                self._snapshots.append((lif, buf.detach().clone(), bool(lif.eval_inject_noise)))
                buf.fill_(self.sigma) if buf.dim() == 0 else buf.copy_(torch.full_like(buf, self.sigma))
                lif.eval_inject_noise = True
        return self

    def __exit__(self, *exc):
        if self.sigma <= 0:
            return False
        with torch.no_grad():
            for lif, sigma, inject in self._snapshots:
                lif.mem_noise_sigma.copy_(sigma)
                lif.eval_inject_noise = inject
        self._snapshots = []
        return False


def noise_full_scale(existing: torch.Tensor, device_error: float) -> float:
    """The full-scale weight ``F`` minimizing the expected weight error::

        E(F) = sum_i (|w_i| - F)_+^2  +  n (device_error * F)^2

    i.e. the clipping error of the synapses above ``F`` plus the device error of all
    ``n``. Convex in ``F``; solved exactly after one sort. ``device_error = 0``
    returns ``max |w|`` (nothing is clipped).
    """
    a = existing.detach().abs().flatten().double()
    n = a.numel()
    if n == 0:
        return 0.0
    a = torch.sort(a, descending=True).values
    if not device_error > 0:
        return float(a[0])
    lam = n * float(device_error) ** 2
    k = torch.arange(1, n + 1, dtype=a.dtype, device=a.device)
    S = torch.cumsum(a, 0)
    Q = torch.cumsum(a * a, 0)
    lower = torch.cat([a[1:], a.new_zeros(1)])
    F = torch.minimum(torch.maximum(S / (k + lam), lower), a)
    cost = Q - 2.0 * F * S + (k + lam) * F * F
    return float(F[torch.argmin(cost)])


class WeightNoise:
    """Context manager: the weights programmed onto a noisy chip for the wrapped
    forward passes, the trained (master) weights restored on exit.

    Each array is clipped to its full scale (:func:`noise_full_scale` at
    ``range_error``, default ``device_error``) and every existing synapse gets
    Gaussian error of ``device_error x full scale``. One draw per ``with`` block:
    an evaluation pass sees one chip. In training, the gradient computed on the
    noisy weights updates the masters. A network trained under weight noise is
    deployed with the range it trained with: pass its training level as
    ``range_error``.
    """

    def __init__(self, model: nn.Module, device_error: float, range_error: float = None):
        self.model = model
        self.sigma = float(device_error)
        self.range_sigma = self.sigma if range_error is None else float(range_error)
        self._snapshots = []

    def __enter__(self):
        if self.sigma <= 0:
            return self
        self._snapshots = []
        with torch.no_grad():
            for name, w in _arrays(self.model):
                self._snapshots.append((w, w.detach().clone()))
                scale = noise_full_scale(_existing(self.model, name, w), self.range_sigma)
                if scale > 0:
                    w.clamp_(-scale, scale)
                    w.add_(torch.randn_like(w) * (self.sigma * scale))
                    mask = _structural_mask(self.model, name)
                    if mask is not None:
                        w.mul_(mask)
        return self

    def __exit__(self, *exc):
        if self.sigma <= 0:
            return False
        with torch.no_grad():
            for w, original in self._snapshots:
                w.copy_(original)
        self._snapshots = []
        return False


class WeightClip:
    """Context manager: the weights clipped to the range of device level
    ``range_error`` with no device error, the zero-noise point of a network
    trained under weight noise. ``range_error <= 0`` does nothing."""

    def __init__(self, model: nn.Module, range_error: float = 0.0):
        self.model = model
        self.range_sigma = float(range_error or 0.0)
        self._snapshots = []

    def __enter__(self):
        if self.range_sigma <= 0:
            return self
        self._snapshots = []
        with torch.no_grad():
            for name, w in _arrays(self.model):
                self._snapshots.append((w, w.detach().clone()))
                scale = noise_full_scale(_existing(self.model, name, w), self.range_sigma)
                if scale > 0:
                    w.clamp_(-scale, scale)
        return self

    def __exit__(self, *exc):
        if self.range_sigma <= 0:
            return False
        with torch.no_grad():
            for w, original in self._snapshots:
                w.copy_(original)
        self._snapshots = []
        return False


def _qmax(bits: int) -> int:
    """Largest level of a symmetric ``bits``-bit grid (4 bits -> 7)."""
    return max(1, (1 << (int(bits) - 1)) - 1)


def _quant_sq_error(a, Fs, qmax: int, chunk: int = 32):
    out = []
    for Fc in Fs.split(chunk):
        s = (Fc / qmax)[:, None]
        q = torch.clamp(torch.round(a[None, :] / s), -qmax, qmax) * s
        out.append(((q - a[None, :]) ** 2).sum(dim=1))
    return torch.cat(out)


def quantization_full_scale(existing: torch.Tensor, bits: int, n_grid: int = 200,
                            n_refine: int = 50) -> float:
    """The full-scale weight minimizing the squared error of storing the synapses
    on a symmetric ``bits``-bit grid (Nagel et al. 2021), found by a grid search
    and a finer search around its best point, in float64."""
    a = existing.detach().abs().flatten().double()
    if a.numel() == 0:
        return 0.0
    amax = float(a.max())
    if amax == 0.0:
        return 0.0
    qmax = _qmax(bits)
    Fs = torch.linspace(amax / n_grid, amax, n_grid, dtype=a.dtype, device=a.device)
    i = int(torch.argmin(_quant_sq_error(a, Fs, qmax)))
    lo = float(Fs[i - 1]) if i > 0 else amax / (n_grid * n_refine)
    hi = float(Fs[min(i + 1, n_grid - 1)])
    Fr = torch.linspace(lo, hi, n_refine, dtype=a.dtype, device=a.device)
    Fr = torch.cat([Fr, Fs[i:i + 1]])
    return float(Fr[torch.argmin(_quant_sq_error(a, Fr, qmax))])


class WeightQuantization:
    """Context manager: every weight array stored on a symmetric ``bits``-bit grid
    (``2**bits - 1`` levels) for the wrapped forward passes, the masters restored
    on exit. Deterministic. In training, the gradient reaches the masters
    straight-through. ``bits <= 0`` does nothing."""

    def __init__(self, model: nn.Module, bits: int):
        self.model = model
        self.bits = int(bits)
        self._snapshots = []

    def __enter__(self):
        if self.bits <= 0:
            return self
        self._snapshots = []
        with torch.no_grad():
            for name, w in _arrays(self.model):
                self._snapshots.append((w, w.detach().clone()))
                q = _qmax(self.bits)
                full_scale = quantization_full_scale(_existing(self.model, name, w), self.bits)
                if full_scale == 0:
                    continue
                step = full_scale / q
                w.div_(step).round_().clamp_(-q, q).mul_(step)
                mask = _structural_mask(self.model, name)
                if mask is not None:
                    w.mul_(mask)
        return self

    def __exit__(self, *exc):
        if self.bits <= 0:
            return False
        with torch.no_grad():
            for w, original in self._snapshots:
                w.copy_(original)
        self._snapshots = []
        return False


def leak_log_sigma(cv: float) -> float:
    """Standard deviation of ``ln f`` that gives a log-normal ``f`` (median 1) the
    coefficient of variation ``cv``: ``cv**2 = exp(sigma**2) - 1``."""
    if cv < 0:
        raise ValueError(f'tau mismatch must be >= 0, got {cv}')
    return math.sqrt(math.log1p(cv * cv))


def leak_factors(n: int, cv: float, generator: torch.Generator) -> torch.Tensor:
    """``n`` per-neuron factors (float32) for tau and R, log-normal with median 1
    and coefficient of variation ``cv``. Drawn only from ``generator``; one
    generator state gives the same pattern at every ``cv``, only scaled."""
    z = torch.randn(n, generator=generator, dtype=torch.float64)
    return torch.exp(leak_log_sigma(cv) * z).float()


def tau_mismatch_chip(num_hidden: int, num_outputs: int, cv: float, seed: int,
                      tau_mem: float = 10e-3, R: float = 5.0):
    """One chip with tau mismatch ``cv``: per-neuron ``(tau, R)`` of the hidden
    layer and of the readout, ``{'tau_hidden', 'R_hidden', 'tau_out', 'R_out'}``.
    The paper seeds a network's chip with its training seed."""
    chip = torch.Generator().manual_seed(int(seed))
    f_hidden = leak_factors(num_hidden, cv, chip)
    f_out = leak_factors(num_outputs, cv, chip)
    return {'tau_hidden': tau_mem * f_hidden, 'R_hidden': R * f_hidden,
            'tau_out': tau_mem * f_out, 'R_out': R * f_out}


def set_leak(lif: nn.Module, tau, R, dt: float) -> None:
    """Give an LIF layer per-neuron ``tau`` and ``R`` (its leak and voltage scale)."""
    device = lif.alpha_mem.device
    alpha = torch.exp(-dt / tau)
    lif.alpha_mem = alpha.to(device)
    lif.voltage_scale = (R * (1.0 - alpha)).to(device)


@contextmanager
def tau_mismatch(model: nn.Module, cv: float, seed: int, dt: float,
                 tau_mem: float = 10e-3, R: float = 5.0):
    """Context manager: the network deployed on a fresh chip with tau mismatch
    ``cv`` (seeded by ``seed``), the original neurons restored on exit. For PTP:
    nothing is refitted, since the FI fit enters only the backward pass."""
    lifs = (model.lif_hidden, model.lif_out)
    saved = [(lif.alpha_mem.clone(), lif.voltage_scale.clone()) for lif in lifs]
    try:
        if cv > 0:
            c = tau_mismatch_chip(model.num_hidden, model.num_outputs, cv, seed, tau_mem, R)
            with torch.no_grad():
                set_leak(model.lif_hidden, c['tau_hidden'], c['R_hidden'], dt)
                set_leak(model.lif_out, c['tau_out'], c['R_out'], dt)
        yield model
    finally:
        with torch.no_grad():
            for lif, (a, v) in zip(lifs, saved):
                lif.alpha_mem, lif.voltage_scale = a.clone(), v.clone()


@dataclass
class Defects:
    """The defect a network is trained with (HIL) and evaluated at.

    ``membrane_noise`` (sigma_Vinf / theta), ``weight_noise`` (fraction of full
    scale), ``weight_bits`` (0 = full precision) and ``tau_mismatch`` (CV of tau).
    Pass to :func:`chronoprop.configs.build_techniques_network` (membrane noise and
    tau mismatch are part of the network) and to :func:`chronoprop.train.train`
    (weight noise and quantization act on every training batch, and validation
    and test run at the defect, with fresh noise every pass).
    """
    membrane_noise: float = 0.0
    weight_noise: float = 0.0
    weight_bits: int = 0
    tau_mismatch: float = 0.0

    def training(self, model):
        """Context for one training batch: quantization first, then device error
        (a chip is programmed to a grid level, then the device errs)."""
        stack = ExitStack()
        stack.enter_context(WeightQuantization(model, self.weight_bits))
        stack.enter_context(WeightNoise(model, self.weight_noise))
        return stack

    @contextmanager
    def evaluation(self, model, device):
        """Context for one evaluation pass at the defect. Its noise is drawn from
        the GPU generator, whose state is restored afterwards, so evaluating at
        the defect changes which epoch is selected, never the training."""
        device = torch.device(device)
        sigma = 0.0
        if self.membrane_noise > 0:
            tau = model.tau_mem_hidden_values.flatten()
            sigma = membrane_noise_step_sigma(self.membrane_noise, float(tau[0]), model.dt)
        noisy = sigma > 0 or self.weight_noise > 0
        cuda_state = (torch.cuda.get_rng_state(device)
                      if noisy and device.type == 'cuda' else None)
        try:
            with WeightQuantization(model, self.weight_bits), MembraneNoise(model, sigma), \
                    WeightNoise(model, self.weight_noise):
                yield model
        finally:
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, device)
