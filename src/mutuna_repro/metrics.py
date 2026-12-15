import numpy as np


def rank_data(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    return ranks


def auc_score(signal_scores, background_scores):
    signal_scores = np.asarray(signal_scores, dtype=np.float64)
    background_scores = np.asarray(background_scores, dtype=np.float64)
    combined = np.concatenate([signal_scores, background_scores])
    ranks = rank_data(combined)
    rank_signal = ranks[: len(signal_scores)].sum()
    n_signal = len(signal_scores)
    n_background = len(background_scores)
    value = (rank_signal - n_signal * (n_signal + 1) / 2.0) / (n_signal * n_background)
    return float(value)


def rejection_at_efficiency(signal_scores, background_scores, efficiency=0.5):
    signal_scores = np.asarray(signal_scores, dtype=np.float64)
    background_scores = np.asarray(background_scores, dtype=np.float64)
    threshold = np.quantile(signal_scores, 1.0 - efficiency)
    false_positive_rate = float(np.mean(background_scores >= threshold))
    if false_positive_rate <= 0.0:
        return float("inf")
    return 1.0 / false_positive_rate


def binary_metrics(probabilities, labels, signal_class, background_class=0):
    probabilities = np.asarray(probabilities)
    labels = np.asarray(labels)
    signal_mask = labels == signal_class
    background_mask = labels == background_class
    signal_scores = probabilities[signal_mask, signal_class]
    background_scores = probabilities[background_mask, signal_class]
    return {
        "rejection_at_50pct": rejection_at_efficiency(signal_scores, background_scores, 0.5),
        "rejection_at_30pct": rejection_at_efficiency(signal_scores, background_scores, 0.3),
        "auc": auc_score(signal_scores, background_scores),
        "n_signal": int(signal_mask.sum()),
        "n_background": int(background_mask.sum()),
    }


def evaluate_probabilities(probabilities, labels):
    probabilities = np.asarray(probabilities)
    labels = np.asarray(labels)
    predicted = probabilities.argmax(axis=1)
    accuracy = float(np.mean(predicted == labels))
    return {
        "accuracy": accuracy,
        "hbb_vs_qcd": binary_metrics(probabilities, labels, signal_class=1),
        "hcc_vs_qcd": binary_metrics(probabilities, labels, signal_class=2),
    }
