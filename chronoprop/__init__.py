"""ChronoProp: training spiking neural networks with one gradient per time window.

The spiking network is simulated without gradients, as a black box that reports
spike counts. Each time window then receives one gradient, computed through a
rectified-linear proxy fitted once to the neuron's measured FI curve.
"""
from . import configs, cost, data, defects, fi, networks, neurons, pretrained, proxy, train
from .neurons import LIF, AdaptiveLIF, TwoCompartmentLIF
from .utils import jit, matched_hidden_size, set_seed

__version__ = '1.0.0'

__all__ = ['LIF', 'AdaptiveLIF', 'TwoCompartmentLIF', 'configs', 'cost', 'data', 'defects', 'fi',
           'networks', 'neurons', 'pretrained', 'proxy', 'train', 'jit', 'matched_hidden_size',
           'set_seed']
