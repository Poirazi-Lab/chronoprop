"""The scripts in experiments/, end to end, on tiny random data in the real shapes.

Each script trains two epochs of one seed with the paper's settings (only the data
loaders are replaced), writes its results, and experiments/summarize.py reads them.
The summary is also checked on runs with a known answer."""
import contextlib
import importlib.util
import io
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import Subset, TensorDataset

import chronoprop as cp

EXP = Path(__file__).resolve().parent.parent / 'experiments'


def script(name):
    if str(EXP) not in sys.path:
        sys.path.insert(0, str(EXP))
    spec = importlib.util.spec_from_file_location(f'experiment_{name}', EXP / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(mod, monkeypatch, *argv):
    monkeypatch.setattr(sys, 'argv', [mod.__file__, *argv])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        mod.main()
    return out.getvalue()


def spikes(n, channels, classes, seed, offset=0):
    g = torch.Generator().manual_seed(seed)
    data = []
    for i in range(n):
        frames = int(torch.randint(6, 13, (1,), generator=g))
        x = (torch.rand(frames, 1, channels, generator=g) < 0.1).to(torch.int16)
        data.append((x, offset + i % classes))
    return data


def fake_shd(root=None, dt_us=1000, val_fraction=0.15, seed=42, download=True, pool=1):
    c = 700 // pool
    return spikes(8, c, 20, 0), spikes(4, c, 20, 1), spikes(4, c, 20, 2)


def fake_addshd(root=None, dt_us=1000, seed=1234, download=True):
    eng, ger = spikes(8, 700, 10, 3), spikes(8, 700, 10, 4, offset=10)
    return (cp.data.AddSHD(eng, ger, seed=seed), cp.data.AddSHD(eng[:4], ger[:4], seed=0),
            cp.data.AddSHD(eng[4:], ger[4:], seed=0))


def fake_images(dataset='mnist', root=None, download=True):
    g = torch.Generator().manual_seed(0)
    full = TensorDataset(torch.rand(12, 1, 28, 28, generator=g), torch.arange(12) % 10)
    test = TensorDataset(torch.rand(4, 1, 28, 28, generator=g), torch.arange(4) % 10)
    return Subset(full, range(8)), Subset(full, range(8, 12)), test


def results(root, n, epochs=2):
    files = sorted(Path(root).rglob('results.pkl'))
    assert len(files) == n, [str(f) for f in files]
    out = []
    for f in files:
        r = pickle.load(open(f, 'rb'))
        for k in ('train_losses', 'val_accuracies', 'test_accuracies'):
            assert len(r[k]) == epochs, (f, k)
        assert np.isfinite(r['train_losses']).all()
        assert r['n_params'] > 0 and r['config']['seed'] in cp.configs.FIG3['seeds'] + \
            cp.configs.FIG2['seeds'] + cp.configs.TECHNIQUES['seeds']
        out.append(r)
    return out


def summary_rows(root, monkeypatch):
    text = run(script('summarize'), monkeypatch, str(root))
    return [line for line in text.splitlines()[1:] if line.strip()]


def test_fig2_images(tmp_path, monkeypatch):
    mod = script('fig2_images')
    monkeypatch.setattr(mod, 'load_images', fake_images)
    run(mod, monkeypatch, '--dataset', 'mnist', '--timestep', '1.0', '--seeds', '42',
        '--epochs', '2', '--workers', '0', '--device', 'cpu', '--out', str(tmp_path))
    results(tmp_path, 2)
    assert len(summary_rows(tmp_path, monkeypatch)) == 2


def test_fig3_temporal(tmp_path, monkeypatch):
    mod = script('fig3_temporal')
    monkeypatch.setattr(mod, 'load_shd', fake_shd)
    common = ['--seeds', '1234', '--epochs', '2', '--workers', '0', '--device', 'cpu',
              '--out', str(tmp_path)]
    run(mod, monkeypatch, '--arch', 'ff', 'rec', '--timestep', 'coarse', *common)
    run(mod, monkeypatch, '--arch', 'rec', '--timestep', 'fine', '--methods', 'chronoprop',
        *common)
    runs = results(tmp_path, 5)
    assert {r['config']['hidden'] for r in runs} == {256, 200}
    assert len(summary_rows(tmp_path, monkeypatch)) == 5


def test_rerun_skips_finished_runs(tmp_path, monkeypatch):
    mod = script('fig3_temporal')
    monkeypatch.setattr(mod, 'load_shd', fake_shd)
    argv = ['--arch', 'ff', '--timestep', 'coarse', '--methods', 'bptt', '--seeds', '1234',
            '--epochs', '1', '--workers', '0', '--device', 'cpu', '--out', str(tmp_path)]
    run(mod, monkeypatch, *argv)
    assert 'done already' in run(mod, monkeypatch, *argv)


def test_lr_gets_its_own_folder(tmp_path, monkeypatch):
    mod = script('fig3_temporal')
    monkeypatch.setattr(mod, 'load_shd', fake_shd)
    argv = ['--arch', 'ff', '--timestep', 'coarse', '--methods', 'chronoprop', '--seeds', '1234',
            '--epochs', '1', '--workers', '0', '--device', 'cpu', '--out', str(tmp_path)]
    run(mod, monkeypatch, *argv)
    assert 'done already' not in run(mod, monkeypatch, *argv, '--lr', '1e-3')
    runs = results(tmp_path, 2, epochs=1)
    assert {r['config']['lr'] for r in runs} == {1e-3, cp.configs.fig3_cell('ff', 'coarse', 'chronoprop')['lr']}
    assert (tmp_path / 'shd_ff_coarse' / 'chronoprop_lr0.001' / 'seed1234' / 'results.pkl').exists()
    assert len(summary_rows(tmp_path, monkeypatch)) == 2


def test_fig4a_adaptive(tmp_path, monkeypatch):
    mod = script('fig4a_adaptive')
    monkeypatch.setattr(mod, 'load_shd', fake_shd)
    run(mod, monkeypatch, '--arch', 'rec', '--timestep', 'coarse', '--seeds', '1234',
        '--epochs', '2', '--workers', '0', '--device', 'cpu', '--out', str(tmp_path))
    results(tmp_path, 2)
    assert len(summary_rows(tmp_path, monkeypatch)) == 2


def test_fig4b_dendritic(tmp_path, monkeypatch):
    mod = script('fig4b_dendritic')
    monkeypatch.setattr(mod, 'load_addshd', fake_addshd)
    run(mod, monkeypatch, '--arch', 'ff', 'rec', '--timestep', 'coarse', '--seeds', '1234',
        '--epochs', '2', '--workers', '0', '--device', 'cpu', '--out', str(tmp_path))
    runs = results(tmp_path, 4)
    assert {r['config']['hidden'] for r in runs} == {256, 221}
    assert len(summary_rows(tmp_path, monkeypatch)) == 4


def test_fig5_grid(tmp_path, monkeypatch):
    mod = script('fig5_grid')
    monkeypatch.setattr(mod, 'load_shd', fake_shd)
    common = ['--hidden', '16', '--seeds', '5183', '--epochs', '2', '--workers', '0',
              '--device', 'cpu', '--out', str(tmp_path)]
    run(mod, monkeypatch, '--arm', 'chronoprop', '--density', '0.25', *common)
    run(mod, monkeypatch, '--arm', 'bptt_star', '--eager', *common)
    runs = results(tmp_path, 2)
    assert {r['config']['lr_min'] for r in runs} == {3e-5, 1e-4}
    assert len(list(tmp_path.rglob('best.pt'))) == 2
    assert len(summary_rows(tmp_path, monkeypatch)) == 2


def test_fig6_defects(tmp_path, monkeypatch):
    mod = script('fig6_defects')
    monkeypatch.setattr(mod, 'load_shd', fake_shd)
    common = ['--seeds', '5183', '--epochs', '2', '--workers', '0', '--device', 'cpu',
              '--out', str(tmp_path)]
    run(mod, monkeypatch, 'train', '--arm', 'chronoprop', '--defect', 'weight_noise',
        '--level', '0.1', '--chips', '2', *common)
    run(mod, monkeypatch, 'train', '--arm', 'bptt_star', '--defect', 'tau_mismatch',
        '--level', '0.1', *common)
    runs = results(tmp_path, 2)
    assert len(summary_rows(tmp_path, monkeypatch)) == 2
    assert all(len(r['retest']) == (2 if r['config']['defect'] == 'weight_noise' else 1)
               for r in runs)
    best = tmp_path / 'chronoprop_weight_noise_0.1' / 'seed{seed}' / 'best.pt'
    monkeypatch.setattr(cp.data, 'SHD', lambda *a, **k: spikes(4, 140, 20, 5))
    import json
    for defect, levels, draws in (('weight_bits', ['4', '8'], 1), ('weight_noise', ['0.1'], 20),
                                  ('membrane_noise', ['1.0'], 5), ('tau_mismatch', ['0.1'], 2)):
        extra = ['--chips', '2'] if defect == 'tau_mismatch' else []
        run(mod, monkeypatch, 'ptp', '--arm', 'chronoprop', '--defect', defect, '--level', *levels,
            *extra, '--checkpoint', str(best), '--seeds', '5183', '--device', 'cpu',
            '--out', str(tmp_path))
        acc = json.loads((tmp_path / f'ptp_chronoprop_{defect}.json').read_text())['networks']['5183']['accuracy']
        assert set(acc) == {str(float(v)) for v in levels}
        assert all(len(v) == draws for v in acc.values()), defect


def test_fig2_cost(tmp_path, monkeypatch):
    mod = script('fig2_cost')
    monkeypatch.setattr(mod, 'load_images', fake_images)
    monkeypatch.setattr(mod, 'C', dict(mod.C, warmup_batches=1, timed_batches=1, batch_size=4,
                                       count_batch=4))
    text = run(mod, monkeypatch, '--steps', '50', '--seeds', '42', '--epochs', '2',
               '--workers', '0', '--device', 'cpu', '--out', str(tmp_path))
    assert 'BPTT / ChronoProp' in text
    for method in ('chronoprop', 'bptt'):
        rec = pickle.load(open(tmp_path / f'{method}_T50' / 'seed42' / 'cost.pkl', 'rb'))
        assert rec['eflops']['total'] > 0 and len(rec['timing']['fwd_bwd_ms']) == 2
    results(tmp_path, 2)


def test_summary_applies_the_paper_rule(tmp_path, monkeypatch):
    """Test accuracy at the epoch of best validation accuracy, mean and SD (n - 1) over seeds."""
    val = {1234: [50.0, 60.0, 55.0], 5678: [70.0, 65.0, 80.0], 9876: [40.0, 45.0, 44.0]}
    test = {1234: [41.0, 45.0, 99.0], 5678: [60.0, 99.0, 70.0], 9876: [30.0, 61.0, 10.0]}
    for seed in val:
        cfg = {'figure': 'fig3', 'dataset': 'shd', 'arch': 'rec', 'timestep': 'fine',
               'method': 'chronoprop', 'seed': seed, 'lr': 5e-4}
        path = tmp_path / f'seed{seed}' / 'results.pkl'
        path.parent.mkdir()
        pickle.dump({'config': cfg, 'val_accuracies': val[seed], 'test_accuracies': test[seed]},
                    open(path, 'wb'))
    (row,) = summary_rows(tmp_path, monkeypatch)
    picked = np.array([45.0, 70.0, 61.0])
    assert f'  3 {picked.mean():8.2f} +/- {picked.std(ddof=1):5.2f} {np.mean([60, 80, 45]):8.2f}' in row
    paper = cp.configs.fig3_cell('rec', 'fine', 'chronoprop')
    assert f"{paper['mean']:.2f} +/- {paper['sd']:.2f} (n=10" in row
