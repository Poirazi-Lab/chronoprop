# Install

In Google Colab every dependency is already installed; the first cell of each
tutorial installs ChronoProp itself. On your own machine:

```bash
pip install "chronoprop @ git+https://github.com/Poirazi-Lab/chronoprop"
```

ChronoProp needs Python 3.10 or newer, PyTorch, NumPy (1.x or 2.x), SciPy, h5py,
scikit-learn and matplotlib. The image tutorial also needs torchvision. A GPU is
recommended for every tutorial except the first.

Build networks directly on the device you will use (`device='cuda'` or `'cpu'`);
moving a built network with `.to()` is not supported.
