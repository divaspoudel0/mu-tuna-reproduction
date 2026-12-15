import time

import numpy as np
import torch
from torch import nn

from mutuna_repro.metrics import evaluate_probabilities
from mutuna_repro.model import DeepSets, TransformerTeacher


def device_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


def standardize(train_features, train_mask, *others):
    flat = train_features[train_mask]
    mean = flat.mean(dim=0)
    std = flat.std(dim=0).clamp(min=1e-6)
    def apply(features, mask):
        scaled = (features - mean) / std
        scaled = torch.clamp(scaled, -10.0, 10.0)
        return scaled * mask.unsqueeze(-1).to(scaled.dtype)
    scaled_train = apply(train_features, train_mask)
    scaled_others = [apply(features, mask) for features, mask in others]
    return scaled_train, scaled_others, mean, std


def to_tensors(features, mask, labels, device):
    return (
        torch.tensor(features, dtype=torch.float32, device=device),
        torch.tensor(mask, dtype=torch.bool, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
    )


@torch.no_grad()
def predict_probabilities(model, features, mask, batch_size=1024):
    model.eval()
    outputs = []
    for start in range(0, len(features), batch_size):
        end = start + batch_size
        logits = model(features[start:end], mask[start:end])
        outputs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def evaluate_model(model, features, mask, labels):
    probabilities = predict_probabilities(model, features, mask)
    result = evaluate_probabilities(probabilities, labels.cpu().numpy())
    return result, probabilities


def distill_loss(student_logits, teacher_logits, labels, temperature, alpha):
    ce = nn.functional.cross_entropy(student_logits, labels)
    if alpha <= 0.0:
        return ce
    student_log = nn.functional.log_softmax(student_logits / temperature, dim=1)
    teacher_prob = torch.softmax(teacher_logits / temperature, dim=1)
    kd = nn.functional.kl_div(student_log, teacher_prob, reduction="batchmean")
    kd = kd * (temperature**2)
    return (1.0 - alpha) * ce + alpha * kd


def pad_to_particles(features, mask, target_particles):
    current = features.shape[1]
    if current >= target_particles:
        return features[:, :target_particles, :], mask[:, :target_particles]
    pad_features = torch.zeros(
        features.shape[0],
        target_particles - current,
        features.shape[2],
        dtype=features.dtype,
        device=features.device,
    )
    pad_mask = torch.zeros(
        features.shape[0],
        target_particles - current,
        dtype=mask.dtype,
        device=mask.device,
    )
    return torch.cat([features, pad_features], dim=1), torch.cat([mask, pad_mask], dim=1)


def train_epochs(
    model,
    features,
    mask,
    labels,
    epochs,
    learning_rate,
    seed,
    teacher=None,
    teacher_particles=128,
    distill_alpha=0.0,
    distill_temperature=2.0,
    batch_size=512,
):
    device = features.device
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0001)
    total_steps = epochs * int(np.ceil(len(features) / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps))
    if teacher is not None:
        teacher.eval()
    model.train()
    losses = []
    for epoch in range(epochs):
        permutation = torch.randperm(len(features), generator=generator).to(device)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(features), batch_size):
            index = permutation[start : start + batch_size]
            batch_x = features[index]
            batch_mask = mask[index]
            batch_y = labels[index]
            logits = model(batch_x, batch_mask)
            if teacher is None:
                loss = nn.functional.cross_entropy(logits, batch_y)
            else:
                teacher_x, teacher_mask = pad_to_particles(batch_x, batch_mask, teacher_particles)
                with torch.no_grad():
                    teacher_logits = teacher(teacher_x, teacher_mask)
                loss = distill_loss(
                    logits, teacher_logits, batch_y, distill_temperature, distill_alpha
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.detach().cpu())
            batches += 1
        losses.append(epoch_loss / max(1, batches))
    return losses


def count_parameters(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


def make_deepsets(input_dim, variant, weight_bits=0, activation_bits=0):
    return DeepSets(
        input_dim=input_dim,
        phi=variant.phi,
        rho=variant.rho,
        num_classes=3,
        weight_bits=weight_bits,
        activation_bits=activation_bits,
    )


def make_teacher(input_dim):
    return TransformerTeacher(input_dim=input_dim, num_classes=3)


def run_training(record, variant, data_tensors, seed):
    started = time.time()
    train_x, train_mask, train_y = data_tensors["train"]
    test_x, test_mask, test_y = data_tensors["test"]
    input_dim = train_x.shape[2]
    device = train_x.device
    result_entry = {"variant": variant.name}
    if variant.teacher == "transformer" and variant.name == "teacher":
        model = make_teacher(input_dim).to(device)
        losses = train_epochs(
            model, train_x, train_mask, train_y, variant.epochs, variant.learning_rate, seed
        )
        metrics, _ = evaluate_model(model, test_x, test_mask, test_y)
        result_entry["metrics"] = metrics
        result_entry["train_losses"] = losses
        result_entry["parameters"] = count_parameters(model)
        result_entry["macs"] = model.mac_count(train_x.shape[1])
        result_entry["checkpoint_role"] = "transformer_teacher"
        record["last_model_state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        record["last_model_kind"] = "teacher"
        record["train_seconds"] = time.time() - started
        return result_entry
    model = make_deepsets(input_dim, variant).to(device)
    if variant.name == "kd_final":
        teacher_entry = record.get("teacher_entry")
        teacher_state = record.get("teacher_state")
        if teacher_state is None:
            raise RuntimeError("kd_final requires a trained teacher checkpoint from the teacher variant")
        teacher = make_teacher(input_dim)
        teacher.load_state_dict(teacher_state)
        teacher = teacher.to(device)
        losses = train_epochs(
            model,
            train_x,
            train_mask,
            train_y,
            variant.epochs,
            variant.learning_rate,
            seed,
            teacher=teacher,
            teacher_particles=128,
            distill_alpha=variant.distill_alpha,
            distill_temperature=variant.distill_temperature,
        )
        metrics_fp, _ = evaluate_model(model, test_x, test_mask, test_y)
        record.setdefault("stages", []).append({"stage": "fp32_kd", "metrics": metrics_fp})
        quantized = make_deepsets(input_dim, variant, weight_bits=8, activation_bits=8).to(device)
        quantized.load_state_dict(model.state_dict())
        train_epochs(
            quantized,
            train_x,
            train_mask,
            train_y,
            4,
            variant.learning_rate * 0.1,
            seed + 1,
            teacher=teacher,
            teacher_particles=128,
            distill_alpha=variant.distill_alpha,
            distill_temperature=variant.distill_temperature,
        )
        metrics_qat, _ = evaluate_model(quantized, test_x, test_mask, test_y)
        record["stages"] = record.get("stages", [])
        record["stages"].append({"stage": "int8_qat_kd", "metrics": metrics_qat})
        result_entry["metrics"] = metrics_qat
        result_entry["metrics_fp32_kd"] = metrics_fp
        result_entry["metrics_teacher"] = teacher_entry["metrics"] if teacher_entry else None
        result_entry["parameters"] = count_parameters(quantized)
        result_entry["macs"] = quantized.mac_count(train_x.shape[1])
        result_entry["train_losses"] = losses
        record["last_model_state"] = {
            k: v.detach().cpu() for k, v in quantized.state_dict().items()
        }
        record["last_model_kind"] = "deepsets_int8"
        record["train_seconds"] = time.time() - started
        return result_entry
    if variant.name == "quant":
        losses = train_epochs(
            model, train_x, train_mask, train_y, variant.epochs, variant.learning_rate, seed
        )
        metrics_fp, _ = evaluate_model(model, test_x, test_mask, test_y)
        stages = [{"stage": "fp32", "metrics": metrics_fp}]
        ptq_metrics = {}
        for bits in (8, 4, 2):
            ptq_model = make_deepsets(input_dim, variant, weight_bits=bits, activation_bits=bits).to(device)
            ptq_model.load_state_dict(model.state_dict())
            ptq_metrics_value, _ = evaluate_model(ptq_model, test_x, test_mask, test_y)
            ptq_metrics[str(bits)] = ptq_metrics_value
            stages.append({"stage": f"ptq_int{bits}", "metrics": ptq_metrics_value})
        quantized = make_deepsets(input_dim, variant, weight_bits=8, activation_bits=8).to(device)
        quantized.load_state_dict(model.state_dict())
        train_epochs(
            quantized, train_x, train_mask, train_y, 4, variant.learning_rate * 0.1, seed + 1
        )
        metrics_qat, _ = evaluate_model(quantized, test_x, test_mask, test_y)
        stages.append({"stage": "qat_int8", "metrics": metrics_qat})
        result_entry["metrics"] = metrics_qat
        result_entry["metrics_fp32"] = metrics_fp
        result_entry["ptq_metrics"] = ptq_metrics
        result_entry["stages"] = stages
        result_entry["parameters"] = count_parameters(quantized)
        result_entry["macs"] = quantized.mac_count(train_x.shape[1])
        result_entry["train_losses"] = losses
        record["stages"] = stages
        record["last_model_state"] = {
            k: v.detach().cpu() for k, v in quantized.state_dict().items()
        }
        record["last_model_kind"] = "deepsets_int8"
        record["train_seconds"] = time.time() - started
        return result_entry
    losses = train_epochs(
        model, train_x, train_mask, train_y, variant.epochs, variant.learning_rate, seed
    )
    metrics, _ = evaluate_model(model, test_x, test_mask, test_y)
    result_entry["metrics"] = metrics
    result_entry["train_losses"] = losses
    result_entry["parameters"] = count_parameters(model)
    result_entry["macs"] = model.mac_count(train_x.shape[1])
    record["last_model_state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    record["last_model_kind"] = "deepsets_fp32"
    record["train_seconds"] = time.time() - started
    return result_entry
