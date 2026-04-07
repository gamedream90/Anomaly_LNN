import time
from typing import Dict, Optional

import torch

from utils.metrics import (
    binary_classification_metrics,
    percentile_latency,
    reaction_time_metrics,
)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark_inference_latency(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    warmup_steps: int = 5,
    timed_steps: int = 30,
) -> Dict[str, float]:
    model.eval()
    iterator = iter(loader)

    for _ in range(warmup_steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        x = batch["x"].to(device)
        t = batch["t"].to(device)
        _ = model(x, t)

    latencies_ms = []
    for _ in range(timed_steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        x = batch["x"].to(device)
        t = batch["t"].to(device)

        _sync_if_cuda(device)
        start = time.perf_counter()
        _ = model(x, t)
        _sync_if_cuda(device)
        elapsed = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed)

    return percentile_latency(latencies_ms)


@torch.no_grad()
def evaluate_epoch(
    model: torch.nn.Module,
    loader,
    criterion,
    device: torch.device,
    threshold: float = 0.5,
    latency_warmup: int = 5,
    latency_timed_steps: int = 30,
) -> Dict:
    model.eval()

    losses = []
    all_probs = []
    all_targets = []
    all_t = []
    sample_payload: Optional[Dict] = None

    for batch in loader:
        x = batch["x"].to(device)
        t = batch["t"].to(device)
        y = batch["y"].to(device)

        logits = model(x, t)
        loss = criterion(logits, y)
        probs = torch.sigmoid(logits)

        losses.append(loss.item())
        all_probs.append(probs.detach().cpu())
        all_targets.append(y.detach().cpu())
        all_t.append(t.detach().cpu())

        if sample_payload is None:
            sample_payload = {
                "x": x[0].detach().cpu(),
                "t": t[0].detach().cpu(),
                "y_true": y[0].detach().cpu(),
                "y_prob": probs[0].detach().cpu(),
            }

    y_prob = torch.cat(all_probs, dim=0)
    y_true = torch.cat(all_targets, dim=0)
    t_all = torch.cat(all_t, dim=0)

    cls = binary_classification_metrics(y_true, y_prob, threshold=threshold)
    reaction = reaction_time_metrics(t_all, y_true, y_prob, threshold=threshold)
    latency = benchmark_inference_latency(
        model,
        loader,
        device,
        warmup_steps=latency_warmup,
        timed_steps=latency_timed_steps,
    )

    out = {
        "val_loss": float(sum(losses) / max(1, len(losses))),
        **cls,
        **reaction,
        **latency,
        "sample": sample_payload,
    }
    return out
