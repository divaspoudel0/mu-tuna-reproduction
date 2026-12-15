import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_json(path):
    if not Path(path).exists():
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def rejection(entry, key):
    if entry is None:
        return None
    metrics = entry.get("metrics") or {}
    part = metrics.get(key) or {}
    value = part.get("rejection_at_50pct")
    return value


def make_plots(results_dir):
    results_dir = Path(results_dir)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    produced = []
    baseline = load_json(results_dir / "baseline.json")
    particles64 = load_json(results_dir / "particles64.json")
    particles32 = load_json(results_dir / "particles32.json")
    quant = load_json(results_dir / "quant.json")
    kd_final = load_json(results_dir / "kd_final.json")
    teacher = load_json(results_dir / "teacher.json")
    entries = [
        ("baseline 128p FP32", baseline),
        ("particles 64", particles64),
        ("particles 32", particles32),
        ("quant QAT INT8", quant),
        ("KD final QAT INT8", kd_final),
        ("teacher transformer", teacher),
    ]
    available = [(label, entry) for label, entry in entries if entry is not None]
    if available:
        fig, ax = plt.subplots(figsize=(9, 5))
        x_positions = range(len(available))
        hbb = [rejection(entry, "hbb_vs_qcd") for _, entry in available]
        hcc = [rejection(entry, "hcc_vs_qcd") for _, entry in available]
        width = 0.38
        ax.bar([x - width / 2 for x in x_positions], hbb, width=width, label="Hbb vs QCD")
        ax.bar([x + width / 2 for x in x_positions], hcc, width=width, label="Hcc vs QCD")
        ax.set_yscale("log")
        ax.set_xticks(list(x_positions))
        ax.set_xticklabels([label for label, _ in available], rotation=30, ha="right")
        ax.set_ylabel("Background rejection at 50% signal efficiency")
        ax.set_title("Jet tagging rejection (JetClass subset, MoLab)")
        ax.legend()
        fig.tight_layout()
        path = figures_dir / "rejection_comparison.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        produced.append(path)
    if quant is not None:
        labels = []
        hbb_values = []
        hcc_values = []
        stages = quant.get("stages") or []
        for stage in stages:
            metrics = stage.get("metrics") or {}
            labels.append(stage.get("stage", "?"))
            hbb_values.append((metrics.get("hbb_vs_qcd") or {}).get("rejection_at_50pct"))
            hcc_values.append((metrics.get("hcc_vs_qcd") or {}).get("rejection_at_50pct"))
        if labels:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            x_positions = range(len(labels))
            width = 0.38
            ax.bar([x - width / 2 for x in x_positions], hbb_values, width=width, label="Hbb vs QCD")
            ax.bar([x + width / 2 for x in x_positions], hcc_values, width=width, label="Hcc vs QCD")
            ax.set_yscale("log")
            ax.set_xticks(list(x_positions))
            ax.set_xticklabels(labels, rotation=20, ha="right")
            ax.set_ylabel("Background rejection at 50% signal efficiency")
            ax.set_title("Quantization stages (64 particles)")
            ax.legend()
            fig.tight_layout()
            path = figures_dir / "quantization_stages.png"
            fig.savefig(path, dpi=200)
            plt.close(fig)
            produced.append(path)
    latency = load_json(results_dir / "latency_model.json")
    if latency is not None:
        realistic = latency.get("realistic_workloads") or []
        if realistic:
            fig, ax = plt.subplots(figsize=(9, 5))
            names = [row["name"] for row in realistic]
            cascade = [row["cascade_ns"] for row in realistic]
            dma = [row["dma_ns"] for row in realistic]
            x_positions = range(len(names))
            width = 0.38
            ax.bar([x - width / 2 for x in x_positions], cascade, width=width, label="Cascade model")
            ax.bar([x + width / 2 for x in x_positions], dma, width=width, label="DMA model")
            ax.axhline(1000.0, color="black", linestyle="--", linewidth=1.0)
            ax.set_xticks(list(x_positions))
            ax.set_xticklabels(names, rotation=25, ha="right")
            ax.set_ylabel("Predicted latency (ns)")
            ax.set_title("Analytical AIE latency: cascade vs DMA (Table 3 workloads)")
            ax.legend()
            fig.tight_layout()
            path = figures_dir / "latency_realistic.png"
            fig.savefig(path, dpi=200)
            plt.close(fig)
            produced.append(path)
        threshold = latency.get("particle_threshold") or []
        if threshold:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            particles = [row["particles"] for row in threshold]
            values = [row["predicted_ns"] for row in threshold]
            ax.plot(particles, values, marker="o")
            ax.axhline(1000.0, color="black", linestyle="--", linewidth=1.0)
            ax.set_xlabel("Particles per jet")
            ax.set_ylabel("Predicted latency (ns)")
            ax.set_title("DeepSets latency model vs particle count (INT8, cascade)")
            fig.tight_layout()
            path = figures_dir / "latency_particles.png"
            fig.savefig(path, dpi=200)
            plt.close(fig)
            produced.append(path)
    return produced
