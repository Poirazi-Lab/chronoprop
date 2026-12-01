---
layout: landing
description: ChronoProp trains spiking neural networks with one gradient per time window instead of one per simulation step. Code, Colab tutorials and the scripts behind every figure of the paper.
cover: https://poirazi-lab.github.io/chronoprop/_static/fig1.png
---

# ChronoProp

```{rst-class} lead
```

Decoupling the clocks of learning and computing in spiking neural networks

```{container} buttons
[Paper](https://arxiv.org/abs/2611.34381){target="_blank" rel="noopener"}
[{octicon}`mark-github;1.2em` GitHub](https://github.com/Poirazi-Lab/chronoprop){target="_blank" rel="noopener"}
```

## How it works

::::{container} how-it-works
ChronoProp is an alternative to backpropagation through time (BPTT) for training spiking
neural networks. It counts each neuron's spikes in fixed time windows and takes one gradient per window
from its fitted FI curve, not one per simulation step. Training needs less time and memory and
stays stable at fine timesteps.

```{raw} html
:file: _hero_animation.html
```
::::

## Results

::::{grid} 1 1 3 3
:gutter: 3
:class-row: surface stats

:::{grid-item-card} {octicon}`zap` Efficient training
<p class="stat-prefix">up to</p>
<div class="stat-row">
<div><p class="stat-number">3×</p><p class="stat-label">faster training</p></div>
<div><p class="stat-number">20×</p><p class="stat-label">less memory</p></div>
<div><p class="stat-number">10×</p><p class="stat-label">fewer spikes</p></div>
</div>

Against BPTT at the same accuracy, on images at the finest timestep tested.
:::

:::{grid-item-card} {octicon}`clock` Learning in time
<p class="stat-prefix">up to</p>
<p class="stat-number">+39</p>
<p class="stat-label">points over BPTT</p>

In recurrent networks on speech, at a timestep of 0.1 ms.
:::

:::{grid-item-card} {octicon}`cpu` Hardware-friendly
<p class="stat-prefix">only</p>
<p class="stat-number">1</p>
<p class="stat-label">FI curve, measured once</p>

Needs only spike counts and that curve, and trains through simulated hardware defects.
:::

::::

## Explore

::::{grid} 1 1 2 2
:gutter: 3
:class-row: surface links explore

:::{grid-item-card} {octicon}`book` Tutorials
:link: tutorials/index
:link-type: doc

Seven notebooks that follow the paper figure by figure, in Google Colab with nothing
to install.
:::

:::{grid-item-card} {octicon}`graph` Reproduce figures
:link: reproduce
:link-type: doc

Redraw every figure and print its legend statistics from the archived runs.
:::

:::{grid-item-card} {octicon}`terminal` Run locally
:link: run_locally
:link-type: doc

Train the paper's networks on your own GPUs, with all epochs and any number of
seeds.
:::

:::{grid-item-card} {octicon}`code` API
:link: api
:link-type: doc

The reference of every class and function in the package.
:::

::::

```{toctree}
:maxdepth: 2
:hidden:

Tutorials <tutorials/index>
Reproduce figures <reproduce>
Run locally <run_locally>
API <api>
Cite <cite>
```
