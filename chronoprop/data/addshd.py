"""addSHD (Supplementary Fig. 7): two spoken digits at once, one per compartment.

Each item pairs an English SHD digit (classes 0-9) with a German one (10-19). The
English recording drives the somata, the German one the dendrites, and the label
is the sum of the two digits (0-18, 19 classes). The two recordings are padded to
a common length and stacked, so an item is ``(frames [T, 2, 700] float32, label)``
with the English stream in channel 0 and the German stream in channel 1.

Pairs: every English recording gets one German partner, drawn as one permutation
of the German pool per epoch.

- Training draws a new permutation every epoch (:meth:`AddSHD.set_epoch`, which
  :func:`chronoprop.train.train` calls before each epoch), seeded by the run's seed.
- Validation and test keep one fixed permutation (seed 0), so every run, method
  and learning rate is scored on the same pairs.

Split: the paper splits each language's training recordings separately
(label-stratified 15 % validation, seed 42); validation pairs come from the two
validation pools. Test pairs come from the SHD test file.
Research-code name: ``AddSHDPairs`` (task8 ``dend_ext.py``).
"""
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset

from .shd import SHD

_SPLIT_FILE = Path(__file__).with_name('addshd_split.json')


class AddSHD(Dataset):
    """English recordings paired with German partners; label = sum of the two digits."""

    def __init__(self, english, german, seed: int):
        self.eng = english
        self.ger = german
        self.seed = int(seed)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        """Draw the German partners of ``epoch`` (one permutation of the German pool)."""
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + int(epoch))
        self.partner = torch.randperm(len(self.ger), generator=g)

    def __len__(self):
        return len(self.eng)

    def pair(self, i):
        """``(english frames, german frames, label)`` of item ``i``, unpadded."""
        x_eng, y_eng = self.eng[i]
        x_ger, y_ger = self.ger[int(self.partner[i % len(self.partner)])]
        label = int(y_eng) % 10 + int(y_ger) % 10
        return (torch.as_tensor(x_eng, dtype=torch.float32),
                torch.as_tensor(x_ger, dtype=torch.float32), label)

    def __getitem__(self, i):
        x_eng, x_ger, label = self.pair(i)
        T = max(x_eng.shape[0], x_ger.shape[0])
        x = torch.zeros(T, 2, x_eng.shape[-1])
        x[:x_eng.shape[0], 0] = x_eng.reshape(x_eng.shape[0], -1)
        x[:x_ger.shape[0], 1] = x_ger.reshape(x_ger.shape[0], -1)
        return x, label


def addshd_split():
    """The paper's split of the SHD training file for addSHD, as lists of indices:
    ``(english_train, english_val, german_train, german_val)``."""
    d = json.loads(_SPLIT_FILE.read_text())
    return d['eng_train'], d['eng_val'], d['ger_train'], d['ger_val']


def load_addshd(root='data/SHD', dt_us: int = 1000, seed: int = 1234, download: bool = True):
    """Return ``(train, val, test)`` addSHD datasets with the paper's split and pairing.

    ``seed`` seeds the training pairs (the paper uses the run's seed); validation
    and test pairs are fixed. Sizes: 3,409 / 602 / 1,079 pairs.
    """
    train_file = SHD(root, train=True, dt_us=dt_us, download=download)
    test_file = SHD(root, train=False, dt_us=dt_us, download=download)
    eng_tr, eng_va, ger_tr, ger_va = addshd_split()
    eng_te = [i for i, y in enumerate(test_file.labels) if y <= 9]
    ger_te = [i for i, y in enumerate(test_file.labels) if y >= 10]
    train = AddSHD(Subset(train_file, eng_tr), Subset(train_file, ger_tr), seed=seed)
    val = AddSHD(Subset(train_file, eng_va), Subset(train_file, ger_va), seed=0)
    test = AddSHD(Subset(test_file, eng_te), Subset(test_file, ger_te), seed=0)
    return train, val, test
