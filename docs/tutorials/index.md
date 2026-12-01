# Tutorials

```{admonition} Running the tutorials
:class: note

Each tutorial shows its outputs from our run in Google Colab, so you can read it
without running anything. To run it yourself, open it in Colab. The free T4 GPU is
enough, but the free tier disconnects long sessions, so the longer tutorials may stop
early. For full-length runs, see {doc}`Run locally <../run_locally>`.

Colab's PyTorch can no longer compile our networks with TorchScript, so they run
uncompiled there, with the same results up to rounding and possibly slower.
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
