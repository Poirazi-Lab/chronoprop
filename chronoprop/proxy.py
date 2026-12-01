"""The ChronoProp proxy: spike counts forward, a fitted FI curve backward.

In the forward pass a proxy layer passes the spike counts measured in the
simulation through unchanged. In the backward pass it treats them as the output of
the neuron's fitted FI curve, a rectified line ``gain * (drive - threshold)``.
The gradient with respect to the drive is therefore ``gain`` where the drive lies
above the fitted threshold and 0 elsewhere. The spike counts themselves never
receive a gradient.

- :class:`SpikesToRate`: 1-D FI curve (point neurons).
- :class:`SpikesToRateAdaptive`: 2-D FI plane of adaptive neurons. The
  threshold moves right by ``alpha * w`` (the adaptation level in the window).
- :class:`SpikesToRateDendrite`: 2-D FI plane of two-compartment neurons, with
  one gain per compartment.

Research-code names: ``SpikesToRatePoint``, ``SpikesToRateAdaptive``,
``SpikesToRateDendPassive``.
"""
import torch
from torch import nn
from torch.autograd import Function


class SpikesToRate(nn.Module):
    """Proxy for point neurons: forward returns ``counts``; backward is a ReLU of
    slope ``gain`` with threshold ``threshold`` (floats or per-neuron tensors)."""

    def __init__(self, gain=1.0, threshold=0.0):
        super().__init__()
        self.register_buffer('gain', torch.as_tensor(gain, dtype=torch.float32))
        self.register_buffer('threshold', torch.as_tensor(threshold, dtype=torch.float32))

    def forward(self, drive: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        return SpikesToRateFunction.apply(drive, counts, self.gain, self.threshold)


class SpikesToRateFunction(Function):
    @staticmethod
    def forward(ctx, drive, counts, gain, threshold):
        ctx.save_for_backward(drive, threshold, gain)
        return counts

    @staticmethod
    def backward(ctx, grad_output):
        drive, threshold, gain = ctx.saved_tensors
        mask = (drive > threshold).float()
        return grad_output * mask * gain, None, None, None


class SpikesToRateAdaptive(nn.Module):
    """Proxy for adaptive neurons, fitted to ``max(0, gain * (I - thr0 - alpha * w))``.

    ``w_window`` is the mean adaptation level of each neuron in the time window,
    taken from the simulation without a gradient; it only moves the threshold.
    """

    def __init__(self, gain=1.0, thr0=0.0, alpha=0.0):
        super().__init__()
        self.register_buffer('gain', torch.as_tensor(gain, dtype=torch.float32))
        self.register_buffer('thr0', torch.as_tensor(thr0, dtype=torch.float32))
        self.register_buffer('alpha', torch.as_tensor(alpha, dtype=torch.float32))

    def forward(self, drive: torch.Tensor, counts: torch.Tensor,
                w_window: torch.Tensor) -> torch.Tensor:
        return SpikesToRateAdaptiveFunction.apply(
            drive, counts, w_window, self.gain, self.thr0, self.alpha)


class SpikesToRateAdaptiveFunction(Function):
    @staticmethod
    def forward(ctx, drive, counts, w_window, gain, thr0, alpha):
        ctx.save_for_backward(drive, w_window, gain, thr0, alpha)
        return counts

    @staticmethod
    def backward(ctx, grad_output):
        drive, w_window, gain, thr0, alpha = ctx.saved_tensors
        mask = (drive - thr0 - alpha * w_window > 0).float()
        return grad_output * mask * gain, None, None, None, None, None


class SpikesToRateDendrite(nn.Module):
    """Proxy for two-compartment neurons, fitted to
    ``max(0, gain_dend * I_dend + gain_soma * (I_soma - threshold_soma))``."""

    def __init__(self, gain_soma, gain_dend, threshold_soma):
        super().__init__()
        self.gain_soma = gain_soma
        self.gain_dend = gain_dend
        self.threshold_soma = threshold_soma

    def forward(self, drive_soma, drive_dend, counts):
        return SpikesToRateDendriteFunction.apply(
            drive_soma, drive_dend, counts,
            self.gain_soma, self.gain_dend, self.threshold_soma)


class SpikesToRateDendriteFunction(Function):
    @staticmethod
    def forward(ctx, drive_soma, drive_dend, counts, gain_soma, gain_dend, threshold_soma):
        ctx.save_for_backward(drive_soma, drive_dend)
        ctx.gain_soma = gain_soma
        ctx.gain_dend = gain_dend
        ctx.threshold_soma = threshold_soma
        return counts

    @staticmethod
    def backward(ctx, grad_output):
        drive_soma, drive_dend = ctx.saved_tensors
        gain_soma, gain_dend = ctx.gain_soma, ctx.gain_dend
        mask = (gain_dend * drive_dend + gain_soma * (drive_soma - ctx.threshold_soma)) > 0
        return (grad_output * gain_soma * mask.float(),
                grad_output * gain_dend * mask.float(), None, None, None, None)
