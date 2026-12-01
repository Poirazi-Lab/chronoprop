"""The trained networks released with the paper.

``fetch()`` downloads them once (from Zenodo) into a local folder;
``load_network(arm, seed)`` rebuilds one and loads its weights. The files are the
paper's own checkpoints, byte for byte: a dict with ``state_dict`` (the network at
its epoch of best validation accuracy), ``best_val_epoch`` and ``best_val_acc``.
A ``manifest.json`` lists every file with its checksum and the accuracies the
paper recorded for it.

The folder defaults to ``~/.cache/chronoprop``; set the environment variable
``CHRONOPROP_DATA_DIR`` to use another one (or a copy you already have).
"""
import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import torch

#: Released archives, on Zenodo (10.5281/zenodo.24461579).
ARCHIVES = {
    'shd_networks': dict(
        url='https://zenodo.org/records/24461579/files/shd_networks.zip?download=1',
        description="The 30 defect-free networks of Figs 5 and 6 on SHD: ChronoProp "
                    "(Fig 5's best network, N = 512, recurrent density 0.25), BPTT on "
                    "the same network and BPTT* (feedforward, dt = 1 ms), 10 seeds each."),
    'shd_hil_networks': dict(
        url='https://zenodo.org/records/24461579/files/shd_hil_networks.zip?download=1',
        description="The same three networks of Fig 6 trained with one hardware defect "
                    "(hardware-in-the-loop) at the levels the paper quotes: membrane noise "
                    "3 thresholds, weight noise 10% of full scale, 2-bit weights, tau "
                    "mismatch CV 30%; 10 seeds each."),
}

#: State-dict entries of the research networks that the package's networks lack.
RESEARCH_ONLY = ('rates_out.',)


def data_dir() -> Path:
    """Where released files are kept: ``$CHRONOPROP_DATA_DIR`` or ``~/.cache/chronoprop``."""
    return Path(os.environ.get('CHRONOPROP_DATA_DIR', Path.home() / '.cache' / 'chronoprop'))


def fetch(name: str = 'shd_networks') -> Path:
    """Return the folder of a released archive, downloading it on first use."""
    folder = data_dir() / name
    if (folder / 'manifest.json').exists():
        return folder
    url = ARCHIVES[name]['url']
    if url is None:
        raise FileNotFoundError(
            f"'{name}' is not in {data_dir()}, and its public download opens with the "
            f"paper. Set CHRONOPROP_DATA_DIR to a folder that contains '{name}/'.")
    folder.parent.mkdir(parents=True, exist_ok=True)
    archive = folder.parent / f'{name}.zip'
    print(f'Downloading {url} ...')
    urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(folder.parent)
    archive.unlink()
    return folder


def manifest(name: str = 'shd_networks') -> dict:
    """The archive's manifest: per arm and seed, the file, its SHA-256 and the paper's record."""
    return json.loads((fetch(name) / 'manifest.json').read_text())


def clean_state_dict(state_dict: dict) -> dict:
    """Drop the research-only entries from a research state dict."""
    return {k: v for k, v in state_dict.items()
            if not any(k.startswith(p) for p in RESEARCH_ONLY)}


def load_state_dict(model: torch.nn.Module, state_dict: dict) -> torch.nn.Module:
    """Load a research or package state dict into ``model`` (strict), in place."""
    model.load_state_dict(clean_state_dict(state_dict), strict=True)
    return model


def load_checkpoint(path, model: torch.nn.Module, device='cpu') -> dict:
    """Load a released checkpoint file into ``model``; returns the file's metadata
    (``best_val_epoch``, ``best_val_acc``)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck['state_dict'] if 'state_dict' in ck else ck
    load_state_dict(model, sd)
    return {k: v for k, v in ck.items() if k != 'state_dict'}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_network(arm: str, seed: int, device='cpu', model=None, defect: str = None):
    """A released network, ready to evaluate: ``(model, record)``.

    ``arm`` is ``'chronoprop'``, ``'bptt'`` or ``'bptt_star'``; ``seed`` one of the
    paper's ten. Without ``defect``, the defect-free network (archive
    ``shd_networks``); with ``defect`` (``'membrane_noise'``, ``'weight_noise'``,
    ``'weight_bits'`` or ``'tau_mismatch'``), the network trained with that defect
    (archive ``shd_hil_networks``), returned with its
    :class:`chronoprop.defects.Defects` as ``record['defects']``: evaluate it inside
    ``record['defects'].evaluation(model, device)``.

    ``record`` holds what the paper measured for this network (``test_acc`` at the
    epoch of best validation accuracy, ``val_acc``, ``best_val_epoch``). Pass
    ``model`` (built by :func:`chronoprop.configs.build_techniques_network`) to reuse
    one defect-free network object for several seeds; its FI fit is measured only
    once that way.
    """
    from .configs import build_techniques_network
    if defect is None:
        entry = dict(manifest('shd_networks')['arms'][arm][str(seed)])
        path = fetch('shd_networks') / entry['file']
        if model is None:
            model, _ = build_techniques_network(arm, device)
    else:
        from .defects import Defects
        man = manifest('shd_hil_networks')
        entry = dict(man['arms'][arm][defect][str(seed)])
        path = fetch('shd_hil_networks') / entry['file']
        entry['defects'] = Defects(**{defect: man['levels'][defect]})
        model, _ = build_techniques_network(arm, device, defects=entry['defects'], chip_seed=seed)
    load_checkpoint(path, model, device)
    return model.to(device).eval(), entry
