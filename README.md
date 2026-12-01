# ChronoProp

ChronoProp is an alternative to backpropagation through time (BPTT) for training spiking
neural networks. It counts each neuron's spikes in fixed time windows and takes one
gradient per window from its fitted FI curve, not one per simulation step. Training needs
less time and memory and stays stable at fine timesteps.

This repository holds the code of the paper *Decoupling the clocks of learning and
computing in spiking neural networks* (Pagkalos & Poirazi, [arXiv:2611.34381](https://arxiv.org/abs/2611.34381)):
the `chronoprop` package, a tutorial per figure, the scripts that trained the networks,
and the scripts that redraw every figure from the archived runs.

**Website and tutorials: [poirazi-lab.github.io/chronoprop](https://poirazi-lab.github.io/chronoprop)**

![ChronoProp versus BPTT](docs/_static/fig1.png)

## Install

```bash
pip install "chronoprop @ git+https://github.com/Poirazi-Lab/chronoprop"
```

Python 3.10 or newer, PyTorch, NumPy (1.x or 2.x), SciPy, h5py, scikit-learn and
matplotlib; torchvision for the image tutorial.

```python
import chronoprop as cp

neuron = cp.LIF(dt=1e-4, device='cpu', **cp.configs.NEURON)
gain, threshold, fit = cp.fi.proxy_from_neuron(neuron, window=10e-3, dt=1e-4, tau_syn=2e-3)
net = cp.networks.ChronoPropRecurrent(700, 200, 20, window_steps=100, proxy_gain=gain,
                                      proxy_threshold=threshold, dt=1e-4, device='cpu')
```

## Tutorials

Each tutorial reproduces one figure for one seed, with the paper's settings and fewer
training epochs, and runs in Google Colab. Visit them at
[poirazi-lab.github.io/chronoprop/tutorials](https://poirazi-lab.github.io/chronoprop/tutorials/).

## Repository

| Folder | What it holds |
|---|---|
| `chronoprop/` | the package: neurons, FI measurement and fits, the networks of every figure (ChronoProp and BPTT), data loaders, training, hardware defects, the released networks |
| `docs/tutorials/` | the tutorials (the website renders them) |
| `experiments/` | one script per figure to train the paper's networks again, any number of seeds ([Run locally](https://poirazi-lab.github.io/chronoprop/run_locally.html)) |
| `paper/` | the scripts that redraw every figure and print its legend statistics from the archived runs ([Reproduce figures](https://poirazi-lab.github.io/chronoprop/reproduce.html)) |
| `tests/` | checks that the package reproduces the research code, run on every push |

Zenodo archives the code of version 1.0.0 ([10.5281/zenodo.24718667](https://doi.org/10.5281/zenodo.24718667))
and the results of every run behind the figures, with the trained networks of Fig. 6 at the
defect levels the paper quotes, Fig. 5's best SHD network among them
([10.5281/zenodo.24461579](https://doi.org/10.5281/zenodo.24461579)).

## Cite

```bibtex
@article{pagkalos2026chronoprop,
  title   = {Decoupling the clocks of learning and computing in spiking neural networks},
  author  = {Pagkalos, Michalis and Poirazi, Panayiota},
  journal = {arXiv preprint arXiv:2611.34381},
  year    = {2026},
  doi     = {10.48550/arXiv.2611.34381}
}
```

## License

The code is under the MIT license (see [LICENSE](LICENSE)) and the data under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
