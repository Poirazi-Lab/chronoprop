"""Datasets and batching."""
import torch

from .addshd import AddSHD, addshd_split, load_addshd
from .images import image_split, load_images
from .shd import (SHD, download_shd, load_shd, paper_split, pool_channels,
                  spikes_to_frames, stratified_split)


class ChannelJitter(torch.utils.data.Dataset):
    """Training augmentation of Figs 5 and 6: shift each recording along the channel
    axis by ``round(N(0, sigma))`` channels, filling the vacated edge with zeros.

    A new shift is drawn every time a recording is loaded, so every epoch sees new
    ones. Items come out as float32. Research-code name: ``AugmentedDataset`` with
    only ``ch_jitter_sigma`` set (the paper's other augmentations are off).
    """

    def __init__(self, dataset, sigma: float = 4.0):
        self.base = dataset
        self.sigma = float(sigma)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        x = torch.as_tensor(x, dtype=torch.float32)
        if self.sigma > 0:
            delta = int(round(torch.randn(1).item() * self.sigma))
            if delta != 0:
                x = torch.roll(x, shifts=delta, dims=-1)
                if delta > 0:
                    x[..., :delta] = 0
                else:
                    x[..., delta:] = 0
        return x, y


class PadToWindow:
    """Collate function: pad a batch of sequences with zeros to a multiple of ``window_steps``.

    Sequences in a batch are first padded to the longest one. For ChronoProp the
    batch is then padded further to a whole number of time windows, so no step is
    left out; for BPTT use ``window_steps=1``. Research-code name: ``PadTensors``.
    """

    def __init__(self, window_steps: int = 1, batch_first: bool = True):
        self.batch_first = batch_first
        self.K = max(window_steps, 1)

    def __call__(self, batch):
        if not batch:
            return torch.tensor([]), torch.tensor([])
        samples, targets = [], []
        for sample, target in batch:
            if not isinstance(sample, torch.Tensor):
                sample = torch.tensor(sample)
            if not isinstance(target, torch.Tensor):
                target = torch.tensor(target)
            samples.append(sample)
            targets.append(target)
        padded = torch.nn.utils.rnn.pad_sequence(samples, batch_first=self.batch_first,
                                                 padding_value=0.0)
        seq_dim = 1 if self.batch_first else 0
        seq_len = padded.shape[seq_dim]
        remainder = seq_len % self.K
        if remainder != 0 or seq_len == 0:
            extra = (self.K - remainder) if remainder != 0 else self.K
            pad_shape = list(padded.shape)
            pad_shape[seq_dim] = extra
            padded = torch.cat([padded, torch.zeros(pad_shape, dtype=padded.dtype,
                                                    device=padded.device)], dim=seq_dim)
        return padded, torch.stack(targets, dim=0)


__all__ = ['SHD', 'AddSHD', 'load_addshd', 'addshd_split', 'load_images', 'image_split', 'PadToWindow', 'ChannelJitter', 'download_shd', 'load_shd',
           'pool_channels', 'spikes_to_frames', 'stratified_split', 'paper_split']
