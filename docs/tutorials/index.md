# Tutorials

```{admonition} Running the tutorials
:class: note

Each page shows the tutorial as we ran it in Google Colab Pro, on a T4 GPU or on the
CPU as noted beside its Colab badge, outputs included, so you can read it without
running anything. To run it yourself, open it in Colab, where the free T4 GPU is
enough. The free tier limits GPU time and disconnects idle sessions, so the longer
tutorials may stop early. For full-length runs, see {doc}`Run locally
<../run_locally>`.

The paper's networks were compiled with TorchScript.
Colab now runs a newer PyTorch whose TorchScript can no longer compile the surrogate
gradient of the BPTT baseline, which every neuron model contains, so the tutorials run
all networks uncompiled there. The results are the same up to rounding, and training
can take longer. We plan to port the code to `torch.compile`, PyTorch's new compiler.
```

::::::{grid} 1 1 2 2
:gutter: 3
:class-row: surface links tutorials

::::{grid-item-card} [1]{.tut-num}A gradient per time window
:link: 01_how_chronoprop_learns
:link-type: doc

Build ChronoProp's gradient in PyTorch, from the FI curve to the backward pass.
::::

::::{grid-item-card} [2]{.tut-num}Efficient image classification
:link: 02_image_classification
:link-type: doc

Compare ChronoProp and BPTT on MNIST in accuracy, cost and network activity.
::::

::::{grid-item-card} [3]{.tut-num}Learning from temporal data
:link: 03_learning_in_time
:link-type: doc

Learn how to extend ChronoProp to temporal datasets such as spoken digits.
::::

::::{grid-item-card} [4a]{.tut-num}Adaptive neurons
:link: 04a_adaptive_neurons
:link-type: doc

Train the networks of Tutorial 3 with adaptive neurons and a 2D FI curve.
::::

::::{grid-item-card} [4b]{.tut-num}Neurons with a dendrite
:link: 04b_dendritic_neurons
:link-type: doc

Train neurons whose soma and dendrite receive independent inputs.
::::

::::{grid-item-card} [5]{.tut-num}Near-SOTA LIF networks
:link: 05_plain_lif_networks
:link-type: doc

Learn the three techniques behind Fig. 5 and test the paper's trained networks.
::::

::::{grid-item-card} [6]{.tut-num}Robustness to hardware defects
:link: 06_hardware_defects
:link-type: doc

Test ChronoProp's robustness to common hardware defects and limitations.
::::

::::::

```{toctree}
:hidden:

A gradient per window <01_how_chronoprop_learns>
Image classification <02_image_classification>
Temporal data <03_learning_in_time>
Adaptive neurons <04a_adaptive_neurons>
Neurons with a dendrite <04b_dendritic_neurons>
Near-SOTA LIF networks <05_plain_lif_networks>
Hardware defects <06_hardware_defects>
```
