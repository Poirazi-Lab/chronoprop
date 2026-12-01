"""Shared helpers for the experiment scripts."""
import pickle
import platform
from pathlib import Path

import torch

import chronoprop as cp


def device_from_arg(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def environment() -> dict:
    return {'chronoprop': cp.__version__, 'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'python': platform.python_version()}


def save_results(path: Path, results: dict, config: dict, n_params: int, extra=None):
    """Write results.pkl with the keys of the paper's runs."""
    out = {'train_losses': results['train_loss'], 'train_accuracies': results['train_acc'],
           'test_losses': results['test_loss'], 'test_accuracies': results['test_acc'],
           'epoch_seconds': results['epoch_seconds'], 'config': config,
           'n_params': n_params, 'env': environment()}
    if 'val_acc' in results:
        out['val_losses'], out['val_accuracies'] = results['val_loss'], results['val_acc']
    if 'peak_memory_mb' in results:
        out['peak_memory_mb'] = results['peak_memory_mb']
    out.update(extra or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(out, f)
