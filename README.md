# Reproduction of arXiv:2612.06529 — μ-TUNA on AMD ACAP for ultrafast jet tagging

Claim-by-claim software reproduction of *Algorithm-Hardware Co-Design on AMD
ACAP for Ultrafast AI Inference for Particle Detectors* (arXiv:2612.06529).

The paper's central hardware results were measured on an AMD Versal VEK280
ACAP board (AIE-ML array, 1.25 GHz AIE clock). No VEK280 is available for this
reproduction, so hardware claims are tested through the paper's own
analytical latency model and software claims are tested directly by training.
The reproduction therefore separates two kinds of evidence:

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

## Outcomes (headline numbers)

Observed on the JetClass subset described below (test split 7,500 jets/class,
single seed; full tables in `results/SUMMARY.md`):

- **Particles:** 64/jet matches 128 (Hbb rejection@50% 49.3 vs 49.0, Hcc 25.8
  vs 24.8); 32/jet degrades Hbb to 0.84× — the paper's §7.3 thresholds reproduce.
- **Quantization:** INT8 QAT is within 2% of FP32 (Hbb 1.02×, Hcc 0.98×);
  PTQ INT2 collapses to chance — the paper's §7.2 finding reproduces.
- **Distillation:** KD+QAT vs no-KD FP32 is Hbb 1.03× but Hcc 0.89×
  (paper Fig. 17: 1.01/0.98) — reproduced for Hbb, not for Hcc.
- **Latency model:** §3.2 worked example exact (288→48 cycles, 6×);
  synthetic cascade-vs-DMA mean 1.42× (paper ablation 1.4×); final INT8 64p
  predicted 858 ns vs paper 840 ns — but baseline→final speedup is only
  3.2× vs the paper's ~15×, the one headline claim that does not reproduce
  from the published model equations.

## Architecture

Single consolidated `main` branch. Each claim was first run as its own
experiment variant through one fixed entry point
(`python -m mutuna_repro.cli`, variant selected in
`src/mutuna_repro/config.py`); the variant branches were then merged into
`main`, which contains the full code, every variant's results in
`results/`, and the figures. Variants remain directly comparable because
they share the same data cache, standardization and entry point.

- `data.py` — JetClass ROOT files → 17 per-particle features (pt-sorted,
  masked, cached to a single `.npz`); stratified train/val/test splits.
- `cli.py` — loads and standardizes tensors once (statistics from the
  128-particle train split, then sliced per variant so every model sees
  identical scaling), dispatches the selected variant, writes
  `results/<variant>.json`.
- `model.py` + `train.py` — DeepSets student, transformer teacher,
  fake-quantization layers, and the training loops (cross-entropy,
  distillation, QAT fine-tuning).
- `metrics.py` — background rejection at fixed signal efficiency, AUC, accuracy.
- `latency.py` — pure-stdlib re-implementation of the §5 overhead-aware AIE
  latency model: mapping search under cascade-consistency and AIE-row
  constraints, worked-example checks, synthetic/realistic sweeps, and a
  labelled post-hoc calibration against the paper's latency anchors.
- `plots.py` — figures generated from the results JSONs.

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

Each variant runs through the same fixed entry point:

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
`results/figures/`. Headline numbers are summarised in
`results/SUMMARY.md`; the full claim-by-claim report (paper numbers vs
observed numbers, sample sizes, scoring, runtimes, figures, verdicts) is
in the project artifacts directory of the producing OpenResearch project.
