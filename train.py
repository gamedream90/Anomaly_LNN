import copy
import random
import time
from typing import Dict

import numpy as np
import torch

from evaluate import evaluate_epoch
from utils.metrics import binary_classification_metrics, reaction_time_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    logger,
    device: torch.device,
    epochs: int = 20,
    lr: float = 1e-3,
    threshold: float = 0.5,
    latency_warmup: int = 5,
    latency_timed_steps: int = 30,
) -> Dict:
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.to(device)
    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        start_time = time.perf_counter()

        train_losses = []
        train_probs = []
        train_targets = []
        train_t = []

        for batch in train_loader:
            x = batch["x"].to(device)
            t = batch["t"].to(device)
            y = batch["y"].to(device)

            optimizer.zero_grad()
            logits = model(x, t)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            probs = torch.sigmoid(logits).detach().cpu()
            train_losses.append(loss.item())
            train_probs.append(probs)
            train_targets.append(y.detach().cpu())
            train_t.append(t.detach().cpu())

        train_time = time.perf_counter() - start_time

        train_probs = torch.cat(train_probs, dim=0)
        train_targets = torch.cat(train_targets, dim=0)
        train_t = torch.cat(train_t, dim=0)
        train_cls = binary_classification_metrics(train_targets, train_probs, threshold=threshold)
        train_rt = reaction_time_metrics(train_t, train_targets, train_probs, threshold=threshold)

        val_stats = evaluate_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
            latency_warmup=latency_warmup,
            latency_timed_steps=latency_timed_steps,
        )

        row = {
            "epoch": epoch,
            "train_loss": float(sum(train_losses) / max(1, len(train_losses))),
            "val_loss": val_stats["val_loss"],
            "train_precision": train_cls["precision"],
            "train_recall": train_cls["recall"],
            "train_f1": train_cls["f1"],
            "val_precision": val_stats["precision"],
            "val_recall": val_stats["recall"],
            "val_f1": val_stats["f1"],
            "train_mean_reaction_time": train_rt["mean_reaction_time"],
            "train_median_reaction_time": train_rt["median_reaction_time"],
            "val_mean_reaction_time": val_stats["mean_reaction_time"],
            "val_median_reaction_time": val_stats["median_reaction_time"],
            "val_false_positives": val_stats["false_positives"],
            "val_missed_detections": val_stats["missed_detections"],
            "p50_latency_ms": val_stats["p50_latency_ms"],
            "p95_latency_ms": val_stats["p95_latency_ms"],
            "p99_latency_ms": val_stats["p99_latency_ms"],
            "training_time_per_epoch_sec": train_time,
        }
        logger.log_epoch(row)
        history.append(row)

        if val_stats["f1"] > best_f1:
            best_f1 = val_stats["f1"]
            best_state = copy.deepcopy(model.state_dict())

    return {
        "history": history,
        "best_f1": best_f1,
        "best_state": best_state,
    }
