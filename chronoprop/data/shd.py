"""Spiking Heidelberg Digits (SHD): download, spike frames and the paper's split.

SHD (Cramer et al. 2020) holds spoken digits 0-9 in English and German (20
classes), encoded as spikes on 700 channels of a cochlea model. This module reads
the dataset's h5 files directly and bins the spikes into frames exactly as the
paper's pipeline did (tonic 1.6 ``ToFrame``), without depending on tonic:

- spike times (stored as float16 seconds) are converted to microseconds in
  float32 and truncated to integers;
- frames of ``dt_us`` microseconds start at the sample's first spike;
- the last, incomplete frame is dropped;
- each frame counts the spikes per channel (int16), shape ``[frames, 1, 700]``.

The paper uses ``dt_us = 10000`` with ``dt = 1 ms`` (coarse) and ``dt_us = 1000``
with ``dt = 0.1 ms`` (fine): one frame per simulation step, so a recording plays
ten times faster than real time at either timestep.
"""
import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Subset

NUM_CHANNELS = 700
NUM_CLASSES = 20

# Same source files and checksums as tonic 1.6 (the paper's pipeline).
_BASE_URL = 'https://zenkelab.org/datasets/'
_FILES = {
    True: ('shd_train.h5.zip', 'f3252aeb598ac776c1b526422d90eecb'),
    False: ('shd_test.h5.zip', '1503a5064faa34311c398fb0a1ed0a6f'),
}


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def download_shd(root, train: bool = True) -> Path:
    """Download (if needed) and unzip one SHD split; return the path of its ``.h5`` file."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    zip_name, md5 = _FILES[train]
    h5_path = root / zip_name[:-len('.zip')]
    if h5_path.exists():
        return h5_path
    zip_path = root / zip_name
    if not zip_path.exists() or _md5(zip_path) != md5:
        url = _BASE_URL + zip_name
        print(f'Downloading {url} ...')
        tmp = zip_path.with_suffix('.part')
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, zip_path)
        if _md5(zip_path) != md5:
            raise IOError(f'Checksum mismatch for {zip_path}; delete it and retry.')
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(root)
    return h5_path


def spikes_to_frames(times_s: np.ndarray, units: np.ndarray, dt_us: int) -> np.ndarray:
    """Bin one sample's spikes into frames, identical to tonic 1.6 ``ToFrame``.

    ``times_s`` are the float16 spike times in seconds as stored in the h5 file,
    ``units`` the channel of each spike. Returns int16 counts ``[frames, 1, 700]``.
    """
    # numpy 1.x promoted float16 * 1e6 to float32; do the same explicitly, because
    # numpy 2 keeps float16 and overflows to inf.
    t = (np.asarray(times_s).astype(np.float32) * np.float32(1e6)).astype(np.int64)
    x = np.asarray(units).astype(np.int64)
    if t.size == 0:
        return np.zeros((1, 1, NUM_CHANNELS), dtype=np.int16)
    t0 = t[0]
    duration = int(t[-1] - t0)
    n_frames = max(int(np.floor((duration - dt_us) / dt_us) + 1), 1)
    frame = (t - t0) // dt_us
    keep = frame < n_frames
    counts = np.bincount(frame[keep] * NUM_CHANNELS + x[keep],
                         minlength=n_frames * NUM_CHANNELS)
    return counts.astype(np.int16).reshape(n_frames, 1, NUM_CHANNELS)


def pool_channels(frames: np.ndarray, pool: int) -> np.ndarray:
    """Sum neighbouring channels in groups of ``pool``: ``[T, 1, 700]`` -> ``[T, 1, 700 // pool]``.

    The network of Figs 5 and 6 sees SHD's 700 channels pooled to 140 (``pool=5``).
    """
    if pool == 1:
        return frames
    T, P, N = frames.shape
    if N % pool:
        raise ValueError(f'{N} channels are not divisible by pool={pool}')
    return frames.reshape(T, P, N // pool, pool).sum(axis=-1).astype(np.int16)


class SHD(Dataset):
    """One SHD split as spike frames; items are ``(frames [T, 1, 700 // pool] int16 tensor, label)``.

    The spike times are read once into memory (about 0.3 GB for the training
    split); frames are built on access. ``pool`` sums neighbouring channels
    (:func:`pool_channels`; 1 = off).
    """

    def __init__(self, root='data/SHD', train: bool = True, dt_us: int = 1000,
                 download: bool = True, pool: int = 1):
        path = download_shd(root, train) if download else Path(root) / _FILES[train][0][:-4]
        with h5py.File(path, 'r') as f:
            self.times = list(f['spikes/times'][:])
            self.units = list(f['spikes/units'][:])
            self.labels = f['labels'][:].astype(int)
            self.speakers = f['extra/speaker'][:].astype(int)
        self.dt_us = int(dt_us)
        self.pool = int(pool)
        self.train = train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        frames = spikes_to_frames(self.times[index], self.units[index], self.dt_us)
        return torch.from_numpy(pool_channels(frames, self.pool)), int(self.labels[index])


_SPLIT_FILE = Path(__file__).with_name('shd_split.json')


def paper_split():
    """The paper's exact split of the SHD training set: ``(train_indices, val_indices)``.

    Shipped with the package (computed with scikit-learn 1.7.1; versions 1.7-1.9
    give the same indices), so a future scikit-learn cannot change it.
    """
    d = json.loads(_SPLIT_FILE.read_text())
    return d['train'], d['val']


def stratified_split(labels, val_fraction: float = 0.15, seed: int = 42):
    """The paper's validation split: a label-stratified ``val_fraction`` of the training set.

    Returns ``(train_indices, val_indices)`` as lists, in the order the paper used.
    """
    from sklearn.model_selection import StratifiedShuffleSplit
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    tr, va = next(splitter.split(range(len(labels)), labels))
    return tr.tolist(), va.tolist()


def load_shd(root='data/SHD', dt_us: int = 1000, val_fraction: float = 0.15,
             seed: int = 42, download: bool = True, pool: int = 1):
    """Return ``(train, val, test)`` datasets with the paper's split (6,932 / 1,224 / 2,264).

    ``pool=5`` gives the 140 pooled channels of Figs 5 and 6.
    """
    full_train = SHD(root, train=True, dt_us=dt_us, download=download, pool=pool)
    test = SHD(root, train=False, dt_us=dt_us, download=download, pool=pool)
    if (val_fraction, seed) == (0.15, 42):
        tr_idx, va_idx = paper_split()
    else:
        tr_idx, va_idx = stratified_split(full_train.labels, val_fraction, seed)
    return Subset(full_train, tr_idx), Subset(full_train, va_idx), test
