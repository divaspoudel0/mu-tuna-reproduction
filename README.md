# Reproducing a fast jet-tagging paper (arXiv:2612.06529)

This project re-runs the main claims of a paper about very fast AI for
particle detectors.

The paper builds a small neural network that identifies jets (sprays of
particles from collisions) and runs it on a special chip fast enough for
real-time use: 840 nanoseconds per jet. It claims that several optimizations
— using fewer particles per jet, lower-precision arithmetic, and training
help from a larger model — keep the accuracy almost unchanged while making
the model much faster.

We cannot test the chip itself (we do not have that hardware). So we test
two things:

1. The software claims, by training the models ourselves on real data.
2. The speed claims, using the paper's own speed formula, re-implemented
   from scratch.

## What we found

| Claim in the paper | What we found |
| --- | --- |
| Using 64 particles per jet is as good as 128 | True. Accuracy was the same, with half the computation. |
| Using only 32 particles starts to hurt | True. Results dropped, mainly for one jet type (about 16% worse). |
| INT8 arithmetic (low precision) barely hurts accuracy | True. Within about 2% of full precision. Very low precision (2-bit) failed completely. |
| Training help from a larger model (distillation) improves the small model | Mixed. It helped one jet type (+3%) and hurt the other (−11%). |
| The tuned model is about 15× faster than the starting model | Not reproduced. Our speed model gives about 3×. The paper's starting point seems to include costs its formula does not describe. |
| The speed formula predicts the tuned model at 840 ns | Close. We predict 858 ns. |

The main lesson: the accuracy tricks really work and are easy to copy.
The dramatic speed claim depends on details of the original hardware
setup that are not fully described in the paper.

## How we measured quality

We used one simple score: **background rejection at 50% signal efficiency**.
In plain words: keep half of the jets we want, and count how many of the
unwanted jets we successfully reject. Bigger is better.

## Data and models

- **Data:** the JetClass dataset from CERN, a public collection of simulated
  jets. We used three jet types (QCD, Hbb, Hcc), 60,000 jets of each type:
  45,000 for training, 7,500 for checking, 7,500 for final testing.
  (The paper used far more data; we used a smaller slice so the work fits
  comfortably on one GPU.)
- **Student model:** a small DeepSets network — the same size as the
  paper's, about 13,000 parameters.
- **Teacher model:** a transformer (the same family as the paper's large
  reference model, but smaller), used only for the distillation test.
- Each jet is described by its particles (up to 128). We tested keeping
  the 128, 64, or 32 most energetic particles.

## Project structure

Everything lives on the `main` branch. One command runs every experiment;
the variant name selects which test runs.

```
src/mutuna_repro/
  data.py      loads JetClass data and builds particle features
  model.py     the networks (DeepSets, transformer) and low-precision layers
  train.py     training loops, including distillation and INT8 fine-tuning
  metrics.py   the rejection score described above
  latency.py   the paper's speed formula, re-implemented for testing
  plots.py     figures from the result files
  cli.py       entry point
  config.py    the list of experiments (variants)

results/       one JSON file per experiment, plus figures
results/SUMMARY.md   all numbers in one table
```

The flow is simple: data is loaded once and cached, each experiment trains
or evaluates one variant, and writes its numbers to `results/`.

## Running it

```bash
pip install -e .
JETCLASS_TAR=/path/to/JetClass_Pythia_val_5M.tar python -m mutuna_repro.cli --variant latency_model
python -m mutuna_repro.cli --variant baseline
python -m mutuna_repro.cli --variant particles64
python -m mutuna_repro.cli --variant particles32
python -m mutuna_repro.cli --variant quant
python -m mutuna_repro.cli --variant kd_final
python -m mutuna_repro.cli --variant make_plots
```

`latency_model` needs no training and finishes in seconds. The training
runs take seconds to a minute each on a GPU.

## What we did not test

- The actual chip measurements in the paper (they need the AMD Versal
  board used by the authors).
- Comparisons against other chip frameworks mentioned in the paper.
- The paper's exact large reference model; we trained a smaller
  transformer on the same data instead.

## More detail

`results/SUMMARY.md` has every number in one table. The full report —
paper numbers next to our numbers, claim by claim — is in the artifacts
directory of the producing project.
