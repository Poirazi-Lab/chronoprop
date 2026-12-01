"""Gate 3: the h5 reader produces exactly the frames of the paper's tonic cache.

Needs the raw SHD files and tonic's cache from the research machine; set
CHRONOPROP_RESEARCH_ROOT to the research repository. CHRONOPROP_FULL=1 checks
every sample (default: every 25th).
"""
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from chronoprop.data import SHD

ROOT = Path(os.environ.get('CHRONOPROP_RESEARCH_ROOT', '/nonexistent'))
RAW, CACHE = ROOT / 'datasets' / 'SHD', ROOT / 'datasets' / 'cache' / 'SHD'
pytestmark = [pytest.mark.local,
              pytest.mark.skipif(not CACHE.exists(), reason='research SHD cache not available')]
STEP = 1 if os.environ.get('CHRONOPROP_FULL') else 25


@pytest.mark.parametrize('train', [True, False])
@pytest.mark.parametrize('dt_us', [10000, 1000])
def test_frames_equal_tonic_cache(train, dt_us):
    ds = SHD(RAW, train=train, dt_us=dt_us, download=False)
    split = 'train' if train else 'test'
    cache = CACHE / f'{split}_dt{dt_us}'
    checked = 0
    for i in range(0, len(ds), STEP):
        frames, label = ds[i]
        with h5py.File(cache / f'{i}_0.hdf5', 'r') as f:
            ref = f['data/0'][()]
            ref_label = int(f['target/0'][()])
        assert frames.numpy().dtype == ref.dtype, (i, frames.dtype, ref.dtype)
        assert frames.shape == ref.shape, (i, frames.shape, ref.shape)
        assert np.array_equal(frames.numpy(), ref), i
        assert label == ref_label, i
        checked += 1
    assert checked > 0


@pytest.mark.parametrize('train', [True, False])
@pytest.mark.parametrize('dt_us', [10000, 1000])
def test_pooled_frames_equal_tonic_cache(train, dt_us):
    """The 140 pooled channels of Figs 5 and 6. The paper's cache stores the
    pooled counts as int64, the package as int16; the values must be identical."""
    ds = SHD(RAW, train=train, dt_us=dt_us, download=False, pool=5)
    cache = CACHE / f"{'train' if train else 'test'}_dt{dt_us}_pool5"
    checked = 0
    for i in range(0, len(ds), STEP):
        frames, label = ds[i]
        with h5py.File(cache / f'{i}_0.hdf5', 'r') as f:
            ref = f['data/0'][()]
            ref_label = int(f['target/0'][()])
        assert frames.shape == ref.shape, (i, frames.shape, ref.shape)
        assert np.array_equal(frames.numpy().astype(np.int64), ref), i
        assert label == ref_label, i
        checked += 1
    assert checked > 0
