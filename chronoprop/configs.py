"""The paper's settings, and builders that reproduce its networks.

Everything here is a default of the paper's final runs. The learning rate of every
condition is the one the paper selected on validation accuracy (the highest
seed-mean of each run's peak validation accuracy over the learning rates it tried); the
selected values and the paper's results ship in ``chronoprop/reference/*.json``,
derived from the raw runs (``paper/data``).
"""
import json
from functools import lru_cache
from pathlib import Path

import torch

from . import fi, networks
from .neurons import LIF, AdaptiveLIF, TwoCompartmentLIF
from .utils import matched_hidden_size

#: Current-based LIF neuron of every figure (threshold, reset, time constants, resistance).
NEURON = dict(threshold=1.0, reset=0.0, tau_mem=10e-3, tau_syn=2e-3, R=5.0)

#: ChronoProp's time window: 10 ms, equal to tau_mem; declared, not tuned.
WINDOW = 10e-3

#: The two timesteps. One input frame per simulation step: ``dt_us`` is the frame
#: width in microseconds of real recording time.
TIMESTEPS = {'coarse': {'dt': 1e-3, 'dt_us': 10000},
             'fine': {'dt': 1e-4, 'dt_us': 1000}}

#: FI measurement: 201 constant currents from 0 to 1, one window long.
FI = dict(max_current=1.0, num_currents=201)

#: Steepness of BPTT's arctangent surrogate.
SURROGATE_ALPHA = 2.0

#: Fig 3: one hidden layer; recurrent networks are shrunk to the feedforward
#: parameter count (256 feedforward units <-> 200 recurrent on SHD).
FIG3 = dict(num_inputs=700, num_hidden_ff=256, recurrent_prob=1.0, batch_size=128,
            epochs={'shd': 400, 'ssc': 150}, num_outputs={'shd': 20, 'ssc': 35},
            optimizer='Adam', val_fraction=0.15, val_seed=42,
            seeds=[1234, 5678, 9876, 4321, 3197, 6543, 2109, 8765, 4567, 3214])

_REF = Path(__file__).parent / 'reference'


@lru_cache(maxsize=None)
def reference(figure: str = 'fig3') -> dict:
    """The paper's results for one figure (selected learning rates, per-seed results,
    mean curves)."""
    return json.loads((_REF / f'{figure}.json').read_text())


def fig3_cell(arch: str, timestep: str, method: str, dataset: str = 'shd') -> dict:
    """The paper's record of one Fig 3 condition, e.g. ``fig3_cell('rec', 'fine', 'chronoprop')``."""
    return reference('fig3')['cells'][f'{dataset.lower()}/{arch}/{timestep}/{method}']


def build_fig3_network(arch: str, method: str, timestep: str, device, dataset: str = 'shd'):
    """Build a Fig 3 network exactly as the paper did.

    For ChronoProp, the FI curve of the hidden neuron is measured over one window,
    fitted and moved onto the proxy's axis before the network is created. Seed
    the random number generator (``chronoprop.set_seed``) right before calling this
    to reproduce the paper's initial weights for that seed.

    Returns ``(network, info)``; ``info`` holds the hidden size, the selected
    learning rate, the window length in steps and, for ChronoProp, the FI fit.
    """
    if arch not in ('ff', 'rec') or method not in ('chronoprop', 'bptt') or \
            timestep not in TIMESTEPS:
        raise ValueError("use arch='ff'|'rec', method='chronoprop'|'bptt', "
                         "timestep='coarse'|'fine'")
    device = torch.device(device)
    dt = TIMESTEPS[timestep]['dt']
    n_out = FIG3['num_outputs'][dataset.lower()]
    hidden = FIG3['num_hidden_ff'] if arch == 'ff' else matched_hidden_size(
        FIG3['num_inputs'], FIG3['num_hidden_ff'], n_out, FIG3['recurrent_prob'])
    info = {'hidden': hidden, 'dt': dt, 'window_steps': fi.window_steps(WINDOW, dt),
            'lr': fig3_cell(arch, timestep, method, dataset)['lr']}
    if method == 'chronoprop':
        gain, threshold, fit = fi.proxy_from_neuron(LIF(dt=dt, device=device, **NEURON),
                                                    window=WINDOW, dt=dt,
                                                    tau_syn=NEURON['tau_syn'], **FI)
        info['fi'] = fit
        kw = dict(window_steps=info['window_steps'], proxy_gain=gain,
                  proxy_threshold=threshold, dt=dt, device=device, **NEURON)
        net = (networks.ChronoPropFeedforward(FIG3['num_inputs'], hidden, n_out, **kw)
               if arch == 'ff' else
               networks.ChronoPropRecurrent(FIG3['num_inputs'], hidden, n_out,
                                            recurrent_prob=FIG3['recurrent_prob'], **kw))
    else:
        kw = dict(dt=dt, device=device, surrogate_alpha=SURROGATE_ALPHA, **NEURON)
        net = (networks.BPTTFeedforward(FIG3['num_inputs'], hidden, n_out, **kw)
               if arch == 'ff' else
               networks.BPTTRecurrent(FIG3['num_inputs'], hidden, n_out,
                                      recurrent_prob=FIG3['recurrent_prob'], **kw))
    return net, info



#: Fig 2: images shown for 50 ms (50 input ticks of 1 ms, 200 Hz for a white pixel) to
#: 128 hidden LIF neurons; ChronoProp uses one window spanning the whole image. Three
#: timesteps (ms -> s); each input tick lasts 1, 2 or 10 simulation steps.
FIG2 = dict(num_inputs=784, num_hidden=128, num_outputs=10, presentation=50e-3,
            input_dt=1e-3, input_rate_hz=200.0, batch_size=256, epochs=120,
            optimizer='Adam', val_fraction=0.2, val_seed=42, surrogate_alpha=8.0,
            seeds=[42, 123, 777, 1024, 2025, 7, 31, 256, 2048, 8192])
FIG2_TIMESTEPS = {'1.0': 1e-3, '0.5': 5e-4, '0.1': 1e-4}


def fig2_cell(dataset: str, timestep: str, method: str) -> dict:
    """The paper's record of one Fig 2 condition, e.g. ``fig2_cell('mnist', '0.1', 'chronoprop')``
    (``timestep`` in ms: ``'1.0'``, ``'0.5'`` or ``'0.1'``)."""
    return reference('fig2')['cells'][f'{dataset}/{timestep}/{method}']


def build_fig2_network(method: str, timestep: str, device, dataset: str = 'mnist'):
    """Build a Fig 2 network (MNIST or Fashion-MNIST) exactly as the paper did.

    For ChronoProp, the FI curve is measured over the whole 50 ms presentation (the
    single window), fitted and moved onto the proxy's axis before the network is
    created. Seed the random number generator (``chronoprop.set_seed``) right before
    calling this to reproduce the paper's initial weights for that seed.

    Returns ``(network, info)``; ``info`` holds the simulation steps per image, the
    selected learning rate and, for ChronoProp, the FI fit.
    """
    if method not in ('chronoprop', 'bptt') or timestep not in FIG2_TIMESTEPS or \
            dataset not in ('mnist', 'fmnist'):
        raise ValueError("use method='chronoprop'|'bptt', timestep='1.0'|'0.5'|'0.1', "
                         "dataset='mnist'|'fmnist'")
    dt = FIG2_TIMESTEPS[timestep]
    substeps = round(FIG2['input_dt'] / dt)
    return _fig2_network(method, substeps, dt, device, fig2_cell(dataset, timestep, method)['lr'])


#: Fig 2c-f: the training cost of the panel b networks (MNIST) against the number of
#: simulation steps in the 50 ms window. Each network is trained for 60 epochs at the
#: learning rate selected on validation within those epochs; its final weights are
#: measured. Time and memory: forward and backward of 187 batches of 256 training
#: images after 10 warm-up batches, twice, with TorchScript. Operations and firing:
#: the whole test set, in batches of 1024.
FIG2_COST = dict(steps=[50, 100, 200, 500, 1000, 1500, 2000], seeds=[42, 123, 777],
                 epochs=60, batch_size=256, warmup_batches=10, timed_batches=187,
                 sweeps=2, count_batch=1024, count_seed=0,
                 lr={'chronoprop': {50: 3e-4, 100: 3e-4, 200: 3e-4, 500: 3e-4, 1000: 3e-4,
                                    1500: 3e-4, 2000: 3e-4},
                     'bptt': {50: 1e-3, 100: 1e-3, 200: 3e-3, 500: 1e-3, 1000: 3e-3,
                              1500: 3e-3, 2000: 3e-3}})


def build_fig2_cost_network(method: str, steps: int, device):
    """A Fig 2 network (MNIST) simulated with ``steps`` steps per image, as in Fig 2c-f.

    Each 1 ms input tick lasts ``steps / 50`` simulation steps, so ``steps`` must be
    a multiple of 50. Returns ``(network, info)`` as :func:`build_fig2_network` does;
    ``info['lr']`` is the learning rate the paper selected for that step count (None
    off the paper's grid)."""
    ticks = round(FIG2['presentation'] / FIG2['input_dt'])
    if method not in ('chronoprop', 'bptt') or steps < ticks or steps % ticks:
        raise ValueError("use method='chronoprop'|'bptt' and a multiple of 50 steps")
    substeps = steps // ticks
    return _fig2_network(method, substeps, FIG2['input_dt'] / substeps, device,
                         FIG2_COST['lr'][method].get(steps))


def _fig2_network(method: str, substeps: int, dt: float, device, lr):
    device = torch.device(device)
    ticks = round(FIG2['presentation'] / FIG2['input_dt'])
    info = {'dt': dt, 'steps': ticks * substeps, 'lr': lr}
    kw = dict(num_input_ticks=ticks, substeps_per_input=substeps, dt=dt, device=device,
              input_rate_hz=FIG2['input_rate_hz'], input_dt=FIG2['input_dt'], **NEURON)
    sizes = (FIG2['num_inputs'], FIG2['num_hidden'], FIG2['num_outputs'])
    if method == 'chronoprop':
        gain, threshold, fit = fi.proxy_from_neuron(LIF(dt=dt, device=device, **NEURON),
                                                    window=FIG2['presentation'], dt=dt,
                                                    tau_syn=NEURON['tau_syn'], **FI)
        assert fit['window_steps'] == info['steps']
        info['fi'] = fit
        net = networks.ChronoPropStatic(*sizes, proxy_gain=gain, proxy_threshold=threshold, **kw)
    else:
        net = networks.BPTTStatic(*sizes, surrogate_alpha=FIG2['surrogate_alpha'], **kw)
    return net, info

#: Fig 4: the adaptive neuron (the Fig 3 neuron plus an adaptation current ``w``):
#: every spike adds ``spike_triggered_adaptation`` to ``w``, which decays with ``tau_w``.
ADAPTATION = dict(tau_w=150e-3, spike_triggered_adaptation=2.0, subthreshold_adaptation=0.0)

#: FI plane of the adaptive neuron: the FI grid of Fig 3 times 101 adaptation levels, 0 to 5.
FI_PLANE = dict(max_current=1.0, num_currents=201, w_max=5.0, num_w=101)

#: Fig 4 runs the Fig 3 protocol (same sizes, seeds, epochs and split) on SHD and SSC;
#: the package ships the SHD panels.
FIG4 = FIG3


def fig4_cell(arch: str, timestep: str, method: str) -> dict:
    """The paper's record of one Fig 4 (SHD) condition, e.g. ``fig4_cell('rec', 'fine', 'chronoprop')``."""
    return reference('fig4')['cells'][f'shd/{arch}/{timestep}/{method}']


def build_fig4_network(arch: str, method: str, timestep: str, device):
    """Build a Fig 4 network (SHD, adaptive neurons) exactly as the paper did.

    For ChronoProp, the FI plane of the adaptive neuron (current x adaptation
    level) is measured over one window, fitted with
    ``max(0, gain * (I - thr0 - alpha * w))`` and moved onto the proxy's axis before
    the network is created. Seed the random number generator
    (``chronoprop.set_seed``) right before calling this to reproduce the paper's
    initial weights for that seed.

    Returns ``(network, info)``; ``info`` holds the hidden size, the selected
    learning rate, the window length in steps and, for ChronoProp, the FI-plane fit.
    """
    if arch not in ('ff', 'rec') or method not in ('chronoprop', 'bptt') or \
            timestep not in TIMESTEPS:
        raise ValueError("use arch='ff'|'rec', method='chronoprop'|'bptt', "
                         "timestep='coarse'|'fine'")
    device = torch.device(device)
    dt = TIMESTEPS[timestep]['dt']
    n_out = FIG4['num_outputs']['shd']
    hidden = FIG4['num_hidden_ff'] if arch == 'ff' else matched_hidden_size(
        FIG4['num_inputs'], FIG4['num_hidden_ff'], n_out, FIG4['recurrent_prob'])
    info = {'hidden': hidden, 'dt': dt, 'window_steps': fi.window_steps(WINDOW, dt),
            'lr': fig4_cell(arch, timestep, method)['lr']}
    if method == 'chronoprop':
        # The FI plane holds w fixed, so it does not depend on the spike-triggered
        # increment; it is measured on the neuron without one, as in the paper.
        probe = AdaptiveLIF(dt=dt, device=device, tau_w=ADAPTATION['tau_w'],
                            subthreshold_adaptation=0.0, spike_triggered_adaptation=0.0,
                            **NEURON)
        gain, thr0, alpha, fit = fi.proxy_from_adaptive_neuron(
            probe, window=WINDOW, dt=dt, tau_syn=NEURON['tau_syn'], **FI_PLANE)
        info['fi'] = fit
        kw = dict(window_steps=info['window_steps'], proxy_gain=gain, proxy_thr0=thr0,
                  proxy_alpha=alpha, dt=dt, device=device, **ADAPTATION, **NEURON)
        net = (networks.ChronoPropAdaptiveFeedforward(FIG4['num_inputs'], hidden, n_out, **kw)
               if arch == 'ff' else
               networks.ChronoPropAdaptiveRecurrent(FIG4['num_inputs'], hidden, n_out,
                                                    recurrent_prob=FIG4['recurrent_prob'], **kw))
    else:
        kw = dict(dt=dt, device=device, surrogate_alpha=SURROGATE_ALPHA, **ADAPTATION, **NEURON)
        net = (networks.BPTTAdaptiveFeedforward(FIG4['num_inputs'], hidden, n_out, **kw)
               if arch == 'ff' else
               networks.BPTTAdaptiveRecurrent(FIG4['num_inputs'], hidden, n_out,
                                              recurrent_prob=FIG4['recurrent_prob'], **kw))
    return net, info



#: Supplementary Fig. 7: the two-compartment neuron (the Fig 3 soma coupled to a
#: passive dendrite with the same time constants).
DENDRITE = dict(scale_dend=1.0, coupling=1.0)

#: FI plane of the two-compartment neuron: 101 somatic x 101 dendritic currents, 0 to 1.
FI_PLANE_DENDRITE = dict(max_current=1.0, num_currents=101)

#: Supplementary Fig. 7 runs the Fig 3 protocol on addSHD (two 700-channel streams,
#: 19 classes) for 500 epochs. The input side counts both streams, so recurrent
#: networks shrink to 221 units (256 feedforward), both about 363,000 parameters.
FIG4B = dict(num_inputs=700, num_hidden_ff=256, num_outputs=19, recurrent_prob=1.0,
             batch_size=128, epochs=500, optimizer='Adam', seeds=FIG3['seeds'])


def fig4b_cell(arch: str, timestep: str, method: str) -> dict:
    """The paper's record of one Supplementary Fig. 7 condition (addSHD),
    e.g. ``fig4b_cell('rec', 'fine', 'chronoprop')``."""
    return reference('fig4b')['cells'][f'addshd/{arch}/{timestep}/{method}']


def build_fig4b_network(arch: str, method: str, timestep: str, device):
    """Build a Supplementary Fig. 7 network (addSHD, two-compartment neurons) as the paper did.

    For ChronoProp, the soma x dendrite FI plane is measured over one window, fitted
    with ``max(0, g_d * I_dend + g_s * (I_soma - theta))`` and moved onto the proxy's
    axis before the network is created. Seed the random number generator
    (``chronoprop.set_seed``) right before calling this to reproduce the paper's
    initial weights for that seed.

    Returns ``(network, info)``; ``info`` holds the hidden size, the selected
    learning rate, the window length in steps and, for ChronoProp, the FI-plane fit.
    """
    if arch not in ('ff', 'rec') or method not in ('chronoprop', 'bptt') or \
            timestep not in TIMESTEPS:
        raise ValueError("use arch='ff'|'rec', method='chronoprop'|'bptt', "
                         "timestep='coarse'|'fine'")
    device = torch.device(device)
    dt = TIMESTEPS[timestep]['dt']
    n_in, n_out = FIG4B['num_inputs'], FIG4B['num_outputs']
    hidden = FIG4B['num_hidden_ff'] if arch == 'ff' else matched_hidden_size(
        2 * n_in, FIG4B['num_hidden_ff'], n_out, FIG4B['recurrent_prob'])
    info = {'hidden': hidden, 'dt': dt, 'window_steps': fi.window_steps(WINDOW, dt),
            'lr': fig4b_cell(arch, timestep, method)['lr']}
    if method == 'chronoprop':
        probe = TwoCompartmentLIF(threshold_soma=NEURON['threshold'],
                                  reset_soma=NEURON['reset'], tau_mem=NEURON['tau_mem'],
                                  tau_syn=NEURON['tau_syn'], R=NEURON['R'], dt=dt,
                                  device=device, **DENDRITE)
        g_s, g_d, thr, fit = fi.proxy_from_dendritic_neuron(
            probe, window=WINDOW, dt=dt, tau_syn=NEURON['tau_syn'], **FI_PLANE_DENDRITE)
        info['fi'] = fit
        kw = dict(window_steps=info['window_steps'], proxy_gain_soma=g_s,
                  proxy_gain_dend=g_d, proxy_threshold=thr, dt=dt, device=device,
                  **DENDRITE, **NEURON)
        cls = (networks.ChronoPropDendriteFeedforward if arch == 'ff' else
               networks.ChronoPropDendriteRecurrent)
    else:
        kw = dict(dt=dt, device=device, surrogate_alpha=SURROGATE_ALPHA, **DENDRITE, **NEURON)
        cls = networks.BPTTDendriteFeedforward if arch == 'ff' else networks.BPTTDendriteRecurrent
    return cls(n_in, hidden, n_out, **kw), info

#: Figs 5 and 6: the network with the three techniques on SHD (Fig 5's best SHD network, the network
#: Fig 6 tests). Three training arms: ChronoProp; BPTT on the same network; BPTT*,
#: the configuration BPTT does best with in Fig 3 (feedforward, dt = 1 ms).
TECHNIQUES = dict(num_inputs=700, input_pool_size=5, num_hidden=512, num_outputs=20,
              rf_window=40, rf_connections=40, dropout_p=0.025, channel_jitter=4.0,
              batch_size=128, epochs=400, lr_schedule='cosine_warmup', warmup_epochs=10,
              optimizer='Adam', val_fraction=0.15, val_seed=42,
              seeds=[5183, 2741, 7396, 3058, 9624, 7193, 8826, 1532, 4097, 6258])

#: Per arm: timestep, recurrence and the selected learning rate (floor: :func:`cosine_floor`).
TECHNIQUES_ARMS = {
    'chronoprop': dict(method='chronoprop', timestep='fine', recurrent_prob=0.25, lr=3e-4),
    'bptt': dict(method='bptt', timestep='fine', recurrent_prob=0.25, lr=1e-3),
    'bptt_star': dict(method='bptt', timestep='coarse', recurrent_prob=0.0, lr=1e-3),
}


def cosine_floor(lr: float) -> float:
    """The floor of the cosine schedule of Figs 5 and 6: ``lr / 10`` to four significant
    digits, as the paper's runs set it (``3e-5`` for ``3e-4``, where ``3e-4 / 10`` gives
    ``2.9999999999999997e-05``)."""
    return float(f'{lr / 10:.3e}')


def build_techniques_network(arm: str, device, num_hidden: int = None,
                         recurrent_prob: float = None, defects=None, chip_seed: int = None):
    """Build the network of Figs 5 and 6 (with the three techniques) exactly as the paper did.

    ``arm`` is ``'chronoprop'``, ``'bptt'`` or ``'bptt_star'`` (Fig 6's three
    networks). ``num_hidden`` and ``recurrent_prob`` override the arm's defaults
    (Fig 5's grid). Seed the random number generator (``chronoprop.set_seed``)
    right before calling this to reproduce the paper's initial network for that
    seed. Every arm measures the FI curve, as the paper's code did, so the random
    number stream is the same; BPTT never uses the fit.

    ``defects`` (a :class:`chronoprop.defects.Defects`, Fig 6) builds the network
    for training with a defect: membrane noise in every neuron, or a chip with tau
    mismatch, seeded by ``chip_seed`` (the paper uses the training seed), whose
    neurons each get their own FI fit. The FI fit always comes from the neuron
    without membrane noise, measured once before training.

    Returns ``(network, info)``; ``info`` holds the timestep, window length, learning
    rates and the FI fit.
    """
    if arm not in TECHNIQUES_ARMS:
        raise ValueError(f"arm must be one of {list(TECHNIQUES_ARMS)}")
    a = TECHNIQUES_ARMS[arm]
    device = torch.device(device)
    dt = TIMESTEPS[a['timestep']]['dt']
    n = TECHNIQUES['num_hidden'] if num_hidden is None else num_hidden
    rec = a['recurrent_prob'] if recurrent_prob is None else recurrent_prob
    K = fi.window_steps(WINDOW, dt)
    tau, R = torch.full((n,), NEURON['tau_mem']), NEURON['R']
    tau_out, R_out = NEURON['tau_mem'], NEURON['R']
    noise_hidden = noise_out = 0.0
    if defects is not None and defects.tau_mismatch > 0:
        if chip_seed is None:
            raise ValueError('tau mismatch needs chip_seed (the paper uses the training seed)')
        from .defects import tau_mismatch_chip
        chip = tau_mismatch_chip(n, TECHNIQUES['num_outputs'], defects.tau_mismatch, chip_seed,
                                 NEURON['tau_mem'], NEURON['R'])
        tau, R = chip['tau_hidden'], chip['R_hidden']
        tau_out, R_out = chip['tau_out'].to(device), chip['R_out'].to(device)
    if defects is not None and defects.membrane_noise > 0:
        from .defects import membrane_noise_step_sigma
        noise_hidden = membrane_noise_step_sigma(defects.membrane_noise, tau, dt)
        noise_out = membrane_noise_step_sigma(defects.membrane_noise, NEURON['tau_mem'], dt)
    gains, thresholds, r2 = fi.proxy_for_population(
        tau, R, window=WINDOW, dt=dt, threshold=NEURON['threshold'],
        reset=NEURON['reset'], tau_syn=NEURON['tau_syn'], device=device, **FI)
    kw = dict(num_inputs=TECHNIQUES['num_inputs'] // TECHNIQUES['input_pool_size'],
              num_hidden=n, num_outputs=TECHNIQUES['num_outputs'], window_steps=K,
              tau_mem_hidden=tau.to(device),
              R_hidden=R.to(device) if isinstance(R, torch.Tensor) else R,
              proxy_gain=gains.to(device), proxy_threshold=thresholds.to(device),
              dt=dt, device=device, recurrent_prob=rec,
              rf_window=TECHNIQUES['rf_window'], rf_connections=TECHNIQUES['rf_connections'],
              dropout_p=TECHNIQUES['dropout_p'], input_pool_size=TECHNIQUES['input_pool_size'],
              threshold=NEURON['threshold'], reset=NEURON['reset'],
              tau_syn=NEURON['tau_syn'], tau_mem_out=tau_out, R_out=R_out,
              mem_noise_sigma=noise_hidden, mem_noise_sigma_out=noise_out)
    net = (networks.ChronoPropTechniques(**kw) if a['method'] == 'chronoprop' else
           networks.BPTTTechniques(**kw, surrogate_alpha=SURROGATE_ALPHA))
    info = {'arm': arm, 'method': a['method'], 'timestep': a['timestep'], 'dt': dt,
            'dt_us': TIMESTEPS[a['timestep']]['dt_us'], 'window_steps': K,
            'num_hidden': n, 'recurrent_prob': rec, 'lr': a['lr'], 'lr_min': cosine_floor(a['lr']),
            'proxy_gain': gains, 'proxy_threshold': thresholds, 'fi_r_squared': r2}
    return net, info
