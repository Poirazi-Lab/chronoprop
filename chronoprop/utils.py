"""Small helpers."""
import random
import warnings

import numpy as np
import torch

_uncompiled_notice = False


def set_seed(seed: int) -> None:
    """Seed Python, numpy and torch. The paper's scripts seeded torch only
    (``torch.manual_seed``), which is what matters for weight init and shuffling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def matched_hidden_size(num_inputs: int, num_hidden_ff: int, num_outputs: int,
                        recurrent_prob: float) -> int:
    """Hidden size of a recurrent network with the parameter count of a feedforward one.

    Solves ``p H^2 + (I + O) H = (I + O) H_ff`` for ``H`` (the paper's Figs 3, 4 and
    Supp. Fig. 7: 256 feedforward units match 200 all-to-all recurrent units on SHD).
    """
    a = recurrent_prob
    b = num_inputs + num_outputs
    c = b * num_hidden_ff
    h = (-b + torch.sqrt(torch.tensor(b * b + 4 * a * c, dtype=torch.float64)).item()) / (2 * a)
    return round(h)


def jit(module: torch.nn.Module) -> torch.nn.Module:
    """Compile a network with TorchScript, as the paper did, for faster simulation loops.

    The paper's networks were compiled with TorchScript. PyTorch has since
    deprecated TorchScript, and recent versions (such as 2.14) can no longer compile
    the surrogate gradient of the BPTT baseline (:class:`~chronoprop.neurons.ATanSurrogate`).
    Every neuron model contains it, so no network compiles there, ChronoProp's included;
    the module is then returned uncompiled, with one notice per session.
    Uncompiled, a network computes the same on a CPU; on a GPU it can round
    differently and run slower, so only a compiled run repeats the paper's.
    """
    global _uncompiled_notice
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            return torch.jit.script(module)
        except Exception:
            pass
    if not _uncompiled_notice:
        warnings.warn(f"TorchScript in PyTorch {torch.__version__} cannot compile BPTT's "
                      'surrogate gradient, which every neuron model contains, so all networks '
                      'run uncompiled (same results up to rounding, possibly slower).',
                      stacklevel=2)
        _uncompiled_notice = True
    return module
