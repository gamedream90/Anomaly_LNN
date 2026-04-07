from typing import Dict, List, Tuple

import numpy as np
import torch


def binary_classification_metrics(
    y_true: torch.Tensor,
    y_prob: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    y_true_flat = y_true.reshape(-1).detach().cpu().numpy().astype(np.int32)
    y_pred_flat = (y_prob.reshape(-1).detach().cpu().numpy() >= threshold).astype(np.int32)

    tp = int(((y_true_flat == 1) & (y_pred_flat == 1)).sum())
    fp = int(((y_true_flat == 0) & (y_pred_flat == 1)).sum())
    fn = int(((y_true_flat == 1) & (y_pred_flat == 0)).sum())
    tn = int(((y_true_flat == 0) & (y_pred_flat == 0)).sum())

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-8, precision + recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _extract_anomaly_segments(y_seq: np.ndarray) -> List[Tuple[int, int]]:
    segments = []
    in_segment = False
    start = 0
    for idx, val in enumerate(y_seq):
        if val == 1 and not in_segment:
            in_segment = True
            start = idx
        elif val == 0 and in_segment:
            in_segment = False
            segments.append((start, idx - 1))
    if in_segment:
        segments.append((start, len(y_seq) - 1))
    return segments


def reaction_time_metrics(
    t: torch.Tensor,
    y_true: torch.Tensor,
    y_prob: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    # Per-anomaly event metric:
    # reaction_time = first correct detection time - anomaly start time.
    y_pred = (y_prob >= threshold).float()

    reaction_times = []
    missed = 0
    false_positives = 0

    t_np = t.detach().cpu().numpy()
    y_true_np = y_true.detach().cpu().numpy().astype(np.int32)
    y_pred_np = y_pred.detach().cpu().numpy().astype(np.int32)

    for b in range(y_true_np.shape[0]):
        segments = _extract_anomaly_segments(y_true_np[b])

        for start, end in segments:
            detections = np.where((y_pred_np[b, start : end + 1] == 1))[0]
            if len(detections) == 0:
                missed += 1
            else:
                det_idx = start + int(detections[0])
                reaction_times.append(float(t_np[b, det_idx] - t_np[b, start]))

        false_positives += int(((y_pred_np[b] == 1) & (y_true_np[b] == 0)).sum())

    if reaction_times:
        mean_rt = float(np.mean(reaction_times))
        median_rt = float(np.median(reaction_times))
    else:
        mean_rt = float("nan")
        median_rt = float("nan")

    return {
        "mean_reaction_time": mean_rt,
        "median_reaction_time": median_rt,
        "false_positives": float(false_positives),
        "missed_detections": float(missed),
        "num_detected_events": float(len(reaction_times)),
    }


def percentile_latency(latencies_ms: List[float]) -> Dict[str, float]:
    if len(latencies_ms) == 0:
        return {"p50_latency_ms": float("nan"), "p95_latency_ms": float("nan"), "p99_latency_ms": float("nan")}

    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "p50_latency_ms": float(np.percentile(arr, 50)),
        "p95_latency_ms": float(np.percentile(arr, 95)),
        "p99_latency_ms": float(np.percentile(arr, 99)),
    }
