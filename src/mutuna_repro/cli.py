import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from mutuna_repro.config import DATA, DEFAULT_VARIANT, VARIANTS
from mutuna_repro.data import build_dataset, get_split
from mutuna_repro.train import (
    device_name,
    run_training,
    standardize,
    to_tensors,
)


def sanitize(value):
    if isinstance(value, float):
        if math.isinf(value):
            return 1e9
        if math.isnan(value):
            return None
        return value
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return value


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(sanitize(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_standardized_tensors(work_dir, device):
    tar_path = Path(os.environ.get("JETCLASS_TAR", work_dir / "data" / "JetClass_Pythia_val_5M.tar"))
    cache_path = work_dir / "data" / "jetclass_val_subset.npz"
    arrays = build_dataset(tar_path, cache_path, DATA)
    splits = {}
    raw = {}
    for split_name in ("train", "val", "test"):
        features, mask, labels = get_split(arrays, split_name, DATA.stored_particles)
        raw[split_name] = to_tensors(features, mask, labels, device)
    train_x, train_mask, train_y = raw["train"]
    scaled_train, scaled_others, mean, std = standardize(
        train_x,
        train_mask,
        (raw["val"][0], raw["val"][1]),
        (raw["test"][0], raw["test"][1]),
    )
    splits["train"] = (scaled_train, train_mask, train_y)
    splits["val"] = (scaled_others[0], raw["val"][1], raw["val"][2])
    splits["test"] = (scaled_others[1], raw["test"][1], raw["test"][2])
    counts = {name: int(len(tensors[2])) for name, tensors in splits.items()}
    return splits, counts


def slice_tensors(splits, max_particles):
    sliced = {}
    for name, (features, mask, labels) in splits.items():
        sliced[name] = (features[:, :max_particles, :], mask[:, :max_particles], labels)
    return sliced


def save_checkpoint(results_dir, variant_name, state):
    if state is None:
        return None
    path = results_dir / f"{variant_name}.pt"
    torch.save(state, path)
    return str(path)


def print_metrics(entry):
    metrics = entry.get("metrics") or {}
    for key in ("hbb_vs_qcd", "hcc_vs_qcd"):
        part = metrics.get(key) or {}
        print(
            f"{entry.get('variant')} {key} rejection@50pct={part.get('rejection_at_50pct')} "
            f"auc={part.get('auc')}"
        )
    if metrics.get("accuracy") is not None:
        print(f"{entry.get('variant')} accuracy={metrics.get('accuracy')}")


def run_variant(variant_name, work_dir, seed):
    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    variant = VARIANTS[variant_name]
    started = time.time()
    if variant_name == "latency_model":
        from mutuna_repro.latency import run_latency_analysis

        payload = run_latency_analysis()
        payload["variant"] = variant_name
        payload["runtime_seconds"] = time.time() - started
        write_json(results_dir / "latency_model.json", payload)
        print(f"latency_model baseline_to_final_speedup={payload['baseline_to_final_speedup']}")
        print(f"latency_model final_ns={payload['final_int8_cascade_64p']['ns']}")
        print(f"results written to {results_dir / 'latency_model.json'}")
        return payload
    if variant_name == "make_plots":
        from mutuna_repro.plots import make_plots

        figures = make_plots(results_dir)
        print(f"figures written: {figures}")
        return {"variant": variant_name, "figures": [str(p) for p in figures]}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits, counts = load_standardized_tensors(work_dir, device)
    record = {}
    teacher_entry = None
    if variant_name == "kd_final":
        teacher_checkpoint = results_dir / "teacher.pt"
        teacher_json = results_dir / "teacher.json"
        if teacher_checkpoint.exists():
            record["teacher_state"] = torch.load(teacher_checkpoint, map_location=device)
            if teacher_json.exists():
                with open(teacher_json, encoding="utf-8") as handle:
                    teacher_entry = json.load(handle)
        else:
            teacher_tensors = slice_tensors(splits, VARIANTS["teacher"].max_particles)
            teacher_entry = run_training(record, VARIANTS["teacher"], teacher_tensors_for(teacher_tensors), seed)
            teacher_entry["counts"] = counts
            teacher_entry["device"] = device_name()
            write_json(teacher_json, teacher_entry)
            save_checkpoint(results_dir, "teacher", record.get("last_model_state"))
            record["teacher_state"] = record.get("last_model_state")
            record["teacher_entry"] = teacher_entry
        record["teacher_entry"] = teacher_entry
        kd_tensors = slice_tensors(splits, variant.max_particles)
        entry = run_training(record, variant, kd_tensors, seed)
    else:
        tensors = slice_tensors(splits, variant.max_particles)
        entry = run_training(record, variant, tensors, seed)
        if variant_name == "teacher":
            save_checkpoint(results_dir, "teacher", record.get("last_model_state"))
    entry["counts"] = counts
    entry["device"] = device_name()
    entry["runtime_seconds"] = time.time() - started
    entry["train_seconds"] = record.get("train_seconds")
    entry["seed"] = seed
    entry["config"] = {
        "max_particles": variant.max_particles,
        "phi": list(variant.phi),
        "rho": list(variant.rho),
        "epochs": variant.epochs,
        "precision": variant.precision,
        "teacher": variant.teacher,
    }
    write_json(results_dir / f"{variant_name}.json", entry)
    save_checkpoint(results_dir, variant_name, record.get("last_model_state"))
    print_metrics(entry)
    print(f"results written to {results_dir / f'{variant_name}.json'}")
    return entry


def teacher_tensors_for(tensors):
    return {"train": tensors["train"], "val": tensors["val"], "test": tensors["test"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default=DEFAULT_VARIANT, choices=sorted(VARIANTS))
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    work_dir = Path(args.work_dir) if args.work_dir else Path.cwd()
    run_variant(args.variant, work_dir, args.seed)


if __name__ == "__main__":
    main()
