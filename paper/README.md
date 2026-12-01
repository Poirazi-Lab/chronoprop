# Reproducing the paper's figures

This folder rebuilds every data figure of the paper from the results of the runs behind
it, and prints the statistics quoted in each legend. The scripts are cleaned-up versions
of the ones that drew the figures for the paper, and draw them identically (see *How
exact is it* below).

```bash
pip install -e .                       # the chronoprop package, from the repository root
pip install -r paper/requirements.txt  # the plotting environment of the paper (optional)
python paper/fetch_data.py             # the runs, from Zenodo (about 51 MB)
python paper/make_figures.py --all     # about 30 s on a laptop CPU
```

Figures are written to `paper/figures/` as PDF and PNG; each figure's statistics are
printed and saved to `paper/figures/<fig>_stats.txt`. No GPU is needed: nothing is
trained here.

| Key | Figures | Folder | Runs |
|:--|:--|:--|--:|
| `2` | Fig. 2, Supplementary Figs. 1–3 | `fig2/` | 840 |
| `3` | Fig. 3, Supplementary Figs. 4–5 | `fig3/` | 800 |
| `4` | Fig. 4, Supplementary Fig. 6 | `fig4/` | 720 |
| `s7` | Supplementary Fig. 7 (two-compartment neurons) | `fig4_s7/` | 240 |
| `5` | Fig. 5, Supplementary Fig. 8 | `fig5/` | 990 |
| `6` | Fig. 6, Supplementary Figs. 9–10 | `fig6/` | 1,050 |

Fig. 1 is a drawing. `python paper/make_figures.py --fig 3` builds one figure;
`python paper/fetch_data.py --fig 3` downloads only what it needs (Fig. 4's statistics
also read Fig. 3's runs).

## What each figure runs

For each figure, `make_figures.py` runs the scripts of its folder in order:

1. an **aggregator** (`aggregate.py`) reads every run into one table. The paper's
   selection rule: for each condition and method, the learning rate with the highest
   seed-mean of each run's peak validation accuracy, and test accuracy at that run's
   best-validation epoch. Fig. 6's table holds every network's accuracy on every
   simulated chip;
2. the **figure scripts**, which draw the figure and its supplements in the paper's
   style (`paper_style.py`);
3. a **statistics script** (`*_stats.py`), which derives every number in the legend
   from the raw runs, separately from the aggregator.

Where a figure shows a neuron's FI curve or plane (Supplementary Fig. 4, Fig. 4a,
Supplementary Fig. 7b), the script measures it again with the `chronoprop` package
and checks the fit against the one every run recorded.

## The data

`fetch_data.py` unpacks one archive per figure into `paper/data/<folder>/`
(`CHRONOPROP_PAPER_DATA` points elsewhere). Each archive holds:

- `sim_data/<block>/<timestamp>/<run>/results.pkl`, one file per run, as written by
  the training code. Each file holds the configuration (`config`), the per-epoch
  training, validation and test losses and accuracies, the FI fit used by ChronoProp
  (`fi_fit`), the parameter count and the training time. Fig. 6 adds
  `perturb_results.pkl`, the accuracy of each trained network on simulated defective
  chips. Run folders are named after the settings that differ between runs.
- a few derived files the scripts read: the Fig. 2 cost benchmark
  (`benchmark_ns_t50_syn.pkl`) and FI demonstration (`fi_voltage_demo.pkl`), the SHD
  samples drawn in Supplementary Figs. 4 and 8 (from the Spiking Heidelberg Digits,
  CC BY 4.0), and the trained network drawn in Supplementary Fig. 9.

Machine names and file paths were removed from the records; nothing else was changed.
`SHA256SUMS.json` in each folder lists every file's checksum.

**Names in the code.** The method's working name was RateProp, so the records and
scripts say `rp` or `rateprop` for ChronoProp (tCP in Figs. 3–6), `sg` or `surrogate`
for BPTT with a surrogate gradient, and `sgplus` for BPTT* of Fig. 6. `ff`/`rec` are
the feedforward and recurrent networks; `coarse`/`fine` are the 1 ms and 0.1 ms
timesteps.

## How exact is it

Before release, every figure was rebuilt from these archives and compared with the
research repository that made the paper:

- every aggregated table is identical, value for value;
- every number the statistics scripts print is identical to the research output;
- every figure is identical pixel for pixel with the paper's, in the environment of
  `requirements.txt` with the Arial font.

With newer numpy and matplotlib (for example numpy 2.0 and matplotlib 3.11) the tables
and statistics are still identical.
The figures differ only in rendering (antialiasing, raster resampling, sub-millimetre
margins), and the paper's margin check prints a warning instead of stopping. The fitted
parameters of the Fig. 4 FI plane can move in the eighth digit with the scipy version.
