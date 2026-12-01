"""MNIST and Fashion-MNIST as the paper used them (Fig. 2).

Images are scaled to [0, 1] and kept as one tensor in memory. The network turns
each pixel into a spike train itself (Bernoulli spikes at a rate proportional to
the pixel value), so the dataset holds plain images. The paper holds out a
label-stratified 20 % of the training set for validation (seed 42); the split
ships with the package, so it cannot change with a scikit-learn version.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset, TensorDataset

_SPLIT_FILE = Path(__file__).with_name('image_splits.npz')
_TORCHVISION = {'mnist': 'MNIST', 'fmnist': 'FashionMNIST'}


def _as_tensors(dataset) -> TensorDataset:
    X, y = dataset.data.unsqueeze(1).float(), dataset.targets.long()
    X /= X.max()
    return TensorDataset(X, y)


def image_split(dataset: str = 'mnist'):
    """The paper's split of the training set: ``(train_indices, val_indices)`` as lists."""
    d = np.load(_SPLIT_FILE)
    return d[f'{dataset}_train'].astype(int).tolist(), d[f'{dataset}_val'].astype(int).tolist()


def load_images(dataset: str = 'mnist', root='data', download: bool = True):
    """Return ``(train, val, test)`` for ``'mnist'`` or ``'fmnist'`` with the paper's split
    (48,000 / 12,000 / 10,000 images); items are ``(image [1, 28, 28] in [0, 1], label)``."""
    from torchvision import datasets
    if dataset not in _TORCHVISION:
        raise ValueError("dataset must be 'mnist' or 'fmnist'")
    cls = getattr(datasets, _TORCHVISION[dataset])
    full = _as_tensors(cls(root=str(root), train=True, download=download))
    test = _as_tensors(cls(root=str(root), train=False, download=download))
    tr, va = image_split(dataset)
    return Subset(full, tr), Subset(full, va), test
