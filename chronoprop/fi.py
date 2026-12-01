"""Measuring a neuron's FI curve once and turning it into a ChronoProp proxy.

ChronoProp treats the neuron as a black box. Before training, it injects constant
currents ``I`` into an isolated neuron for one time window, counts the spikes,
and fits a rectified line ``count = gain * (I - threshold)`` (:func:`fit_relu`).
The paper fits over 201 currents from 0 to 1, on a window of ``window_steps``
simulation steps (10 ms). The neuron is compiled with TorchScript for the measurement, as
in the paper: on a GPU, compiled and uncompiled code can round differently, and one count
on a rounding edge changes a fit.

During training the proxy does not read a constant current. It reads the
window's summed synaptic input, which reaches the membrane through the synaptic
low-pass filter. :func:`drive_scale` gives the factor between the two axes, and
:func:`rescale_fit` moves the fit onto the axis the proxy reads (the paper's
"A1" correction).
"""
import math

import numpy as np
import torch

from .utils import jit


def measure_fi_curve(neuron, num_steps: int, max_current: float = 1.0,
                     num_currents: int = 201, device=None):
    """Inject constant currents into ``neuron`` for ``num_steps`` steps; count spikes.

    Returns ``(currents, counts)``, both 1-D tensors of length ``num_currents``.
    Every current is simulated in parallel from the resting state, without input
    spikes; the current enters after the synapse, as ``external_current``.
    """
    if device is None:
        device = neuron.device
    neuron = jit(neuron)
    currents = torch.linspace(0, max_current, num_currents, device=device)
    spike_monitor = []
    with torch.no_grad():
        mem, isyn = neuron.initialize_state(batch_size=1, num_neurons=currents.shape[0])
        for _ in range(num_steps):
            spike, (mem, isyn) = neuron(torch.zeros_like(currents), (mem, isyn),
                                        external_current=currents)
            spike_monitor.append(spike)
    spikes = torch.stack(spike_monitor)
    counts = spikes.sum(dim=0).squeeze(0)
    return currents, counts


def _relu(X, a, b):
    return np.maximum(0, a * (X - b))


def fit_relu(currents, counts) -> dict:
    """Least-squares fit of ``counts = max(0, gain * (I - threshold))``.

    Returns a dict with ``fitted_gain``, ``fitted_threshold``, ``r_squared`` and
    ``relative_mae``. The fit starts from gain 1 and the lowest current that made
    the neuron fire (scipy ``curve_fit``, Levenberg-Marquardt).
    """
    from scipy.optimize import curve_fit

    currents_cpu = currents.cpu()
    spikes_cpu = counts.cpu()
    fired = (spikes_cpu > 0).nonzero()
    if len(fired) == 0:
        raise ValueError(
            'The neuron never fired: raise max_current or lengthen the window '
            '(num_steps) before fitting an FI curve.')
    real_threshold = currents_cpu[fired[0]].item()

    currents_np = currents_cpu.numpy()
    spikes_np = spikes_cpu.numpy()
    popt, _ = curve_fit(_relu, currents_np, spikes_np, p0=[1, real_threshold])
    fitted_gain, fitted_threshold = popt

    # Parameters as Python floats: the residuals stay in the data's float32 under
    # numpy 1 and 2 alike (numpy 2 would promote float64 scalars), so R^2 equals
    # the paper's recorded value whatever the numpy version.
    residuals = spikes_np - _relu(currents_np, *map(float, popt))
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((spikes_np - np.mean(spikes_np)) ** 2)
    r_squared = 1 - float(ss_res / ss_tot)       # float64, as numpy 1 computed it
    mae = np.mean(np.abs(residuals))
    relative_mae = mae / np.mean(spikes_np) if np.mean(spikes_np) > 0 else 0.0
    return {'fitted_gain': fitted_gain, 'fitted_threshold': fitted_threshold,
            'r_squared': r_squared, 'relative_mae': relative_mae}


def drive_scale(window_steps: int, dt: float, tau_syn: float) -> float:
    """Factor between the FI axis and the drive the proxy reads, ``K (1 - exp(-dt/tau_syn))``.

    The FI probe adds a current ``I`` after the synapse at every step, delivering
    ``K * I`` over a window of ``K`` steps. In training, the proxy reads the
    summed weighted input ``S`` of the window, which reaches the membrane through
    the synapse and delivers ``S / (1 - exp(-dt/tau_syn))``. Equating the two
    gives ``I = S / drive_scale``.
    """
    return float(window_steps) * (1.0 - math.exp(-dt / tau_syn))


def rescale_fit(fit: dict, scale: float) -> tuple:
    """Express a :func:`fit_relu` result on the proxy's axis: ``(gain / scale, threshold * scale)``.

    Only the threshold changes which neurons receive a gradient; the gain is a
    uniform rescaling of the gradient.
    """
    return fit['fitted_gain'] / scale, fit['fitted_threshold'] * scale


def window_steps(window: float, dt: float) -> int:
    """Number of simulation steps in a time window, computed as in the paper's code."""
    return int(window / dt)


def proxy_from_neuron(neuron, window: float, dt: float, tau_syn: float,
                      max_current: float = 1.0, num_currents: int = 201):
    """Measure, fit and rescale in one call; returns ``(gain, threshold, info)``.

    ``info`` holds the raw fit, the scale factor and the applied values, as the
    paper records them for every run.
    """
    K = window_steps(window, dt)
    currents, counts = measure_fi_curve(neuron, num_steps=K, max_current=max_current,
                                        num_currents=num_currents)
    fit = fit_relu(currents, counts)
    scale = drive_scale(K, dt, tau_syn)
    gain, threshold = rescale_fit(fit, scale)
    info = {**fit, 'fi_scale': scale, 'applied_gain': float(gain),
            'applied_threshold': float(threshold), 'window_steps': K,
            'currents': currents.cpu(), 'counts': counts.cpu()}
    return gain, threshold, info


def proxy_for_population(tau_mem: torch.Tensor, R, window: float, dt: float,
                         threshold: float = 1.0, reset: float = 0.0, tau_syn: float = 2e-3,
                         max_current: float = 1.0, num_currents: int = 201, device=None):
    """One FI fit per neuron of a population whose neurons may differ in ``tau_mem``
    and ``R``, moved onto the proxy's axis; returns ``(gains, thresholds, r_squared)``.

    ``tau_mem`` is a tensor ``[N]``; ``R`` a float or a tensor ``[N]``. All neurons
    are simulated in one pass, as in the paper; neurons with identical parameters
    get identical fits, so each distinct curve is fitted once. ``gains`` and
    ``thresholds`` are float32 tensors ``[N]``; ``r_squared`` a list of N floats.
    """
    from .neurons import LIF
    device = torch.device('cpu') if device is None else torch.device(device)
    N = tau_mem.shape[0]
    K = window_steps(window, dt)
    neuron = jit(LIF(threshold=threshold, reset=reset, tau_mem=tau_mem.to(device),
                     tau_syn=tau_syn, R=R.to(device) if isinstance(R, torch.Tensor) else R,
                     dt=dt, device=device))
    neuron.train(False)
    currents = torch.linspace(0, max_current, num_currents, device=device)
    drive = currents.unsqueeze(1).expand(num_currents, N)
    with torch.no_grad():
        mem, isyn = neuron.initialize_state(num_currents, N)
        counts = torch.zeros(num_currents, N, device=device)
        for _ in range(K):
            spike, (mem, isyn) = neuron(torch.zeros(num_currents, N, device=device),
                                        (mem, isyn), external_current=drive)
            counts += spike

    gains, thresholds, r_squared = torch.zeros(N), torch.zeros(N), []
    fitted = {}
    for j in range(N):
        key = tuple(counts[:, j].tolist())
        if key not in fitted:
            fitted[key] = fit_relu(currents, counts[:, j])
        fit = fitted[key]
        gains[j] = fit['fitted_gain']
        thresholds[j] = fit['fitted_threshold']
        r_squared.append(fit['r_squared'])
    scale = drive_scale(K, dt, tau_syn)
    return gains / scale, thresholds * scale, r_squared


def measure_fi_plane(neuron, num_steps: int, max_current: float = 1.0, w_max: float = 5.0,
                     num_currents: int = 201, num_w: int = 101, device=None):
    """Spike counts of an adaptive neuron over a grid of currents ``I`` and adaptation levels ``w``.

    Each cell injects a constant current ``I`` for ``num_steps`` steps while the
    adaptation current is held at ``w`` (reset to ``w`` before every step), so the
    window's mean adaptation equals ``w``: the surface is what the proxy reads at
    (drive, mean adaptation). Holding ``w`` also makes the surface independent of
    the neuron's spike-triggered adaptation. All cells run in parallel.

    Returns ``(currents, w_levels, counts)`` with ``counts`` of shape ``[num_currents, num_w]``.
    """
    if device is None:
        device = neuron.device
    neuron = jit(neuron)
    currents = torch.linspace(0.0, max_current, num_currents, device=device)
    w_levels = torch.linspace(0.0, w_max, num_w, device=device)
    total = num_currents * num_w
    I_grid = currents.repeat_interleave(num_w).unsqueeze(0)     # [1, total]
    w_clamp = w_levels.repeat(num_currents).unsqueeze(0)          # [1, total]
    with torch.no_grad():
        state = neuron.initialize_state(1, total)
        zero_in = torch.zeros(1, total, device=device)
        count = torch.zeros(total, device=device)
        for _ in range(num_steps):
            spike, state = neuron(zero_in, (state[0], state[1], w_clamp),
                                  external_current=I_grid)
            count.add_(spike.squeeze(0))
    return currents, w_levels, count.view(num_currents, num_w)


def fit_relu_adaptive(currents, w_levels, counts) -> dict:
    """Least-squares fit of ``counts = max(0, gain * (I - thr0 - alpha * w))`` to an FI plane.

    Adaptation acts as a threshold shift on the input axis; for the paper's neuron
    the fit finds ``alpha`` close to ``1/R``. Returns a dict with ``gain``, ``thr0``,
    ``alpha``, ``r_squared`` and ``relative_mae`` (scipy ``curve_fit``, bounded,
    starting from gain 10, the lowest current that fires at ``w = 0`` and alpha 0.2).
    """
    from scipy.optimize import curve_fit

    I_ij, w_ij = np.meshgrid(currents.cpu().numpy(), w_levels.cpu().numpy(), indexing='ij')
    X = np.vstack((I_ij.flatten(), w_ij.flatten()))
    y = counts.cpu().numpy().flatten()
    fired = (counts[:, 0] > 0).nonzero()
    if len(fired) == 0:
        raise ValueError('The neuron never fired at w = 0: raise max_current or lengthen '
                         'the window (num_steps) before fitting an FI plane.')
    real_threshold = currents[fired[0][0]].item()

    def threshold_shift(X, gain, thr0, alpha):
        I, w = X
        return np.maximum(0.0, gain * (I - thr0 - alpha * w))

    popt, _ = curve_fit(threshold_shift, X, y, p0=[10.0, real_threshold, 0.2],
                        bounds=([0, 0, 0], [1e3, 1.0, 10.0]), maxfev=20000)
    gain, thr0, alpha = popt
    # Parameters as Python floats: the residuals stay in the data's float32 under
    # numpy 1 and 2 alike (numpy 2 would promote float64 scalars), so R^2 equals
    # the paper's recorded value whatever the numpy version.
    residuals = y - threshold_shift(X, *map(float, popt))
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - float(np.sum(residuals ** 2) / ss_tot) if ss_tot > 0 else 1.0
    relative_mae = np.mean(np.abs(residuals)) / np.mean(y) if np.mean(y) > 0 else 0.0
    return {'gain': float(gain), 'thr0': float(thr0), 'alpha': float(alpha),
            'r_squared': float(r_squared), 'relative_mae': float(relative_mae)}


def proxy_from_adaptive_neuron(neuron, window: float, dt: float, tau_syn: float,
                               max_current: float = 1.0, num_currents: int = 201,
                               w_max: float = 5.0, num_w: int = 101):
    """Measure the FI plane, fit it and move it onto the proxy's axis, in one call.

    Returns ``(gain, thr0, alpha, info)``. ``thr0`` and ``alpha`` are both thresholds
    on the input axis, so both are multiplied by :func:`drive_scale`; the gain is
    divided by it. ``info`` holds the raw fit, the scale and the applied values,
    as the paper records them for every run, plus the measured plane.
    """
    K = window_steps(window, dt)
    currents, w_levels, counts = measure_fi_plane(
        neuron, num_steps=K, max_current=max_current, w_max=w_max,
        num_currents=num_currents, num_w=num_w)
    fit = fit_relu_adaptive(currents, w_levels, counts)
    scale = drive_scale(K, dt, tau_syn)
    gain, thr0, alpha = fit['gain'] / scale, fit['thr0'] * scale, fit['alpha'] * scale
    info = {**fit, 'fi_scale': scale, 'applied_gain': float(gain),
            'applied_thr0': float(thr0), 'applied_alpha': float(alpha), 'window_steps': K,
            'currents': currents.cpu(), 'w_levels': w_levels.cpu(), 'counts': counts.cpu()}
    return gain, thr0, alpha, info


def measure_fi_plane_dendrite(neuron, num_steps: int, max_current: float = 1.0,
                              num_currents: int = 101, device=None):
    """Spike counts of a two-compartment neuron over a grid of somatic and dendritic currents.

    Each cell injects a constant current ``I_soma`` into the soma and ``I_dend``
    into the dendrite (both after the synapse, as the network's input arrives),
    starting from rest, and counts the somatic spikes over ``num_steps`` steps.
    All cells run in parallel.

    Returns ``(currents_soma, currents_dend, counts)`` with ``counts`` of shape
    ``[num_currents, num_currents]`` (soma along the rows).
    """
    if device is None:
        device = neuron.device
    neuron = jit(neuron)
    currents_soma = torch.linspace(0.0, max_current, num_currents, device=device)
    currents_dend = torch.linspace(0.0, max_current, num_currents, device=device)
    total = num_currents * num_currents
    soma_grid = currents_soma.repeat_interleave(num_currents).unsqueeze(0)   # [1, total]
    dend_grid = currents_dend.repeat(num_currents).unsqueeze(0)              # [1, total]
    count = torch.zeros(total, device=device)
    with torch.no_grad():
        state = neuron.initialize_state(1, total)
        zero_in = torch.zeros(1, total, device=device)
        for _ in range(num_steps):
            spike, state = neuron(zero_in, zero_in, state, external_current_soma=soma_grid,
                                  external_current_dend=dend_grid)
            count.add_(spike.squeeze(0))
    return currents_soma, currents_dend, count.view(num_currents, num_currents)


def fit_relu_dendrite(currents_soma, currents_dend, counts) -> dict:
    """Least-squares fit of ``counts = max(0, gain_dend * I_dend + gain_soma * (I_soma - threshold_soma))``.

    The dendrite adds to the somatic drive with its own gain, so dendritic input
    lowers the somatic current needed to fire. Returns a dict with ``gain_soma``,
    ``gain_dend``, ``threshold_soma``, ``r_squared`` and ``relative_mae`` (scipy
    ``curve_fit``, bounded, starting from gains 10 and the lowest somatic current
    that fires without dendritic input).
    """
    from scipy.optimize import curve_fit

    S_ij, D_ij = np.meshgrid(currents_soma.cpu().numpy(), currents_dend.cpu().numpy(),
                             indexing='ij')
    X = np.vstack((S_ij.flatten(), D_ij.flatten()))
    y = counts.cpu().numpy().flatten()
    fired = (counts[:, 0] > 0).nonzero()
    if len(fired) == 0:
        raise ValueError('The neuron never fired without dendritic input: raise max_current '
                         'or lengthen the window (num_steps) before fitting an FI plane.')
    real_threshold = currents_soma[fired[0][0]].item()

    def two_compartment_relu(X, gain_soma, gain_dend, threshold_soma):
        I_soma, I_dend = X
        return np.maximum(0, gain_dend * I_dend + gain_soma * (I_soma - threshold_soma))

    popt, _ = curve_fit(two_compartment_relu, X, y, p0=[10.0, 10.0, real_threshold],
                        bounds=([0, 0, 0], [100, 100, 1]), maxfev=10000)
    gain_soma, gain_dend, threshold_soma = popt
    # Parameters as Python floats: the residuals stay in the data's float32 under
    # numpy 1 and 2 alike (numpy 2 would promote float64 scalars), so R^2 equals
    # the paper's recorded value whatever the numpy version.
    residuals = y - two_compartment_relu(X, *map(float, popt))
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - float(np.sum(residuals ** 2) / ss_tot) if ss_tot > 0 else 1.0
    relative_mae = np.mean(np.abs(residuals)) / np.mean(y) if np.mean(y) > 0 else 0.0
    return {'gain_soma': float(gain_soma), 'gain_dend': float(gain_dend),
            'threshold_soma': float(threshold_soma), 'r_squared': float(r_squared),
            'relative_mae': float(relative_mae)}


def proxy_from_dendritic_neuron(neuron, window: float, dt: float, tau_syn: float,
                                max_current: float = 1.0, num_currents: int = 101):
    """Measure the soma x dendrite FI plane, fit it and move it onto the proxy's axis.

    Returns ``(gain_soma, gain_dend, threshold_soma, info)``. Both compartments
    receive their input through the same synaptic filter, so both gains are
    divided by :func:`drive_scale` and the threshold is multiplied by it. ``info``
    holds the raw fit, the scale and the applied values, as the paper records them
    for every run, plus the measured plane.
    """
    K = window_steps(window, dt)
    currents_soma, currents_dend, counts = measure_fi_plane_dendrite(
        neuron, num_steps=K, max_current=max_current, num_currents=num_currents)
    fit = fit_relu_dendrite(currents_soma, currents_dend, counts)
    scale = drive_scale(K, dt, tau_syn)
    g_s, g_d, thr = (fit['gain_soma'] / scale, fit['gain_dend'] / scale,
                     fit['threshold_soma'] * scale)
    info = {**fit, 'fi_scale': scale, 'applied_gain_soma': float(g_s),
            'applied_gain_dend': float(g_d), 'applied_threshold_soma': float(thr),
            'window_steps': K, 'currents_soma': currents_soma.cpu(),
            'currents_dend': currents_dend.cpu(), 'counts': counts.cpu()}
    return g_s, g_d, thr, info
