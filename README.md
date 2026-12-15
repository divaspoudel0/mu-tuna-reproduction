# Reproduction of arXiv:2612.06529 — μ-TUNA on AMD ACAP for ultrafast jet tagging

Claim-by-claim software reproduction of *Algorithm-Hardware Co-Design on AMD
ACAP for Ultrafast AI Inference for Particle Detectors* (arXiv:2612.06529).

The paper's central hardware results were measured on an AMD Versal VEK280
ACAP board (AIE-ML array, 1.25 GHz AIE clock). No VEK280 is available for this
reproduction, and all training/evaluation was executed on MoLab (a hosted
marimo sandbox with an NVIDIA RTX PRO 6000 Blackwell GPU); this repository was
only used to store code. The reproduction therefore separates two kinds of
evidence:

1. **Software claims tested directly** — DeepSets jet tagging on JetClass
   (Hbb / Hcc vs QCD): the §7.1 baseline, particle-count scan (§7.3), INT8
   quantization (§7.2), and knowledge-distillation co-design (§7.5–7.6),
   scored by background rejection at 50% signal efficiency.
2. **Hardware claims tested through the paper's own analytical model** —
   §5 equations (1)–(5) are re-implemented, the §3.2 worked example
   (288 → 48 cycles) is checked exactly, and cascade-vs-DMA and
   baseline-vs-final latency predictions are compared with the paper's
   reported speedups under a sensitivity sweep of the overhead constants
   the paper does not tabulate numerically.

## What is reproduced, claim by claim

| Paper claim | Where | How tested here |
| --- | --- | --- |
| µ-TUNA cascade cuts inter-layer latency >1.8× vs prior ACAP frameworks (§6.3–6.4) | `src/mutuna_repro/latency.py` | Cascade vs direct-DMA ablation of the same model (the µ-TUNA-DMA comparison, 1.4× synthetic / 2.09× realistic in the paper); SSR/AIE4ML/hls4ml are not re-implemented |
| Overhead-aware model is accurate (1.1% single-AIE, 2.94% MAPE on 153 DeepSets, §6.6) | `latency.py` | Predicted single-AIE times vs Table 2; a grid calibration fit to the paper's 12 µs → 840 ns anchors is reported separately and labelled post-hoc |
| Global aggregation >2.8× (§6.5) | — | Not reproduced: requires AIE kernels on VEK280 |
| INT8 quantization: mild performance loss, large speedup (§7.2) | `model.py`, `train.py` (quant variant) | FP32, post-training fake-quant INT8/INT4/INT2, and INT8 QAT fine-tuning of the same DeepSets |
| 64 particles/jet ≈ 128 in performance; 32 starts to degrade (§7.3) | variants `particles64`, `particles32` | Same architecture trained at 128/64/32 particles; rejection compared on the same test split |
| KD from ParT + QAT recovers performance, within 5% of FP32 (§7.5) | variant `kd_final` | Teacher is a smaller transformer trained on the same subset (ParT itself is not retrained); student is pretrained with distillation, then INT8-QAT fine-tuned at 10× lower LR |
| Final model: 840 ns, ~15× below the 12 µs baseline at unchanged performance; rejection within 4–6× of offline transformers (§7.6) | variants `baseline`, `kd_final`, `teacher`; `latency.py` | Rejection: student vs transformer teacher trained on identical data (ratio, not the paper's absolute numbers). Latency: analytical model only |

## Substitutions and scale (honest deviations)

- **Data**: the paper trains on the full JetClass train split (100M jets,
  10 classes). Here a stratified subset of the official JetClass *validation*
  file (5M jets, Zenodo 6619768) is used: 3 classes (QCD, Hbb, Hcc),
  60,000 jets/class, split 45,000 train / 7,500 val / 7,500 test per class.
  The output layer therefore has 3 units instead of the paper's 10; the
  binary Hbb-vs-QCD and Hcc-vs-QCD rejections at 50% signal efficiency are
  the same metrics the paper reports.
- **Features**: 17 per-particle features derived from JetClass ROOT columns
  (relative kinematics, log-pt/energy ratios, charge, particle-ID flags,
  impact parameters). The paper's DeepSets workloads use 21 input features
  (Table 3); the feature list is not enumerated in the paper text.
- **Quantization**: per-tensor activation and per-output-channel weight
  symmetric fake-quantization with straight-through gradients. The paper
  additionally restricts requantization scales to powers of two.
- **Teacher**: a 4-layer transformer encoder (~1–2M parameters) trained on
  the same subset, instead of the full Particle Transformer (ParT).
- **Latency model**: overhead constants ($L_o$, $L_{epi}$, $L_{init}$,
  $L_{cas}$) are not given numerically in the paper, and the per-layer
  $P_M > 2B_M$ restriction of §5.2 cannot apply to the $M{=}1$ ρ layers, so
  partitions are restricted only by divisibility there. In Eq. (5),
  `DATA_SIZE` is interpreted as the per-tile slice transferred on the
  longest DMA connection (tiles transfer slices in parallel), not the full
  activation matrix. Mapping search is per-layer greedy subject to the
  cascade-consistency condition ($A = A'$, $C = C' = 1$, with DMA fallback
  where a cascade-consistent mapping does not exist, e.g. at the global
  aggregation boundary); the joint tile-budget constraint
  $\sum A_iB_iC_i \le 304$ and PLIO constraint are reported in the mappings
  but not enforced jointly.
- **Single-AIE / synthetic / realistic-workload measured latencies**
  (Tables 2–4, Figs. 9–12 of the paper) require VEK280 hardware and the
  original frameworks; only model-predicted orderings and ratios are
  reproduced.

## Layout

```
src/mutuna_repro/
  config.py    variant definitions (baseline, particles64/32, quant, teacher, kd_final, latency_model)
  data.py      JetClass ROOT -> feature arrays, stratified splits, caching
  model.py     DeepSets, transformer teacher, fake-quantization layers
  train.py     training loops (CE, distillation, QAT), evaluation
  metrics.py   rejection at fixed signal efficiency, AUC, accuracy
  latency.py   Sec.5 overhead-aware AIE latency model, worked examples, sweeps
  plots.py     figures from results/*.json
  cli.py       entry point: python -m mutuna_repro.cli --variant <name>
```

## Running

All compute for this reproduction ran in MoLab (no local execution):

```bash
pip install -e .
JETCLASS_TAR=/path/to/JetClass_Pythia_val_5M.tar python -m mutuna_repro.cli --variant latency_model
python -m mutuna_repro.cli --variant baseline
python -m mutuna_repro.cli --variant particles64
python -m mutuna_repro.cli --variant particles32
python -m mutuna_repro.cli --variant quant
python -m mutuna_repro.cli --variant kd_final   # trains/loads the transformer teacher first
python -m mutuna_repro.cli --variant make_plots
```

Results are written to `results/<variant>.json`; figures to
`results/figures/`. The full report (paper numbers vs observed numbers,
sample sizes, scoring, runtime, figures) is in the project artifacts
directory of the OpenResearch project that produced this repository; the
headline numbers are also summarised in `results/SUMMARY.md` once
generated.
