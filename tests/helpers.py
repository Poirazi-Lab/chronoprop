"""Shared comparison for the fixture tests."""
import torch


def assert_gradient_close(actual, expected, name, limit=1e-4):
    """Relative error of the whole tensor, ``|a - b| / |b|``, below ``limit``.

    The fixtures were recorded on one processor. BPTT sums its gradients over hundreds
    of steps, and another processor or library version adds them in another order:
    on an Intel CPU with torch 2.4 the whole-tensor error reached 2.6e-5, while single
    elements near zero differ far more in relative terms. An error in the code shows
    up as 1e-2 or more.
    """
    err = float((actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-30))
    assert err < limit, f'{name}: relative error {err:.2e} (limit {limit:g})'
