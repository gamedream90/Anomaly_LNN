import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import DatasetConfig, create_train_val_datasets
from evaluate import evaluate_epoch
from models import GRUModel, LSTMModel, LTCModel
from train import count_trainable_parameters, set_seed, train_model
from utils.logger import ExperimentLogger, save_summary


def build_model(name: str, hidden_dim: int):
    if name == "ltc":
        return LTCModel(input_dim=1, hidden_dim=hidden_dim)
    if name == "lstm":
        return LSTMModel(input_dim=2, hidden_dim=hidden_dim)
    if name == "gru":
        return GRUModel(input_dim=2, hidden_dim=hidden_dim)
    raise ValueError(f"Unknown model: {name}")


def _plot_signal_overlay(sample: Dict, title: str, out_path: Path) -> None:
    t = sample["t"].numpy()
    x = sample["x"].numpy()
    y_true = sample["y_true"].numpy()
    y_prob = sample["y_prob"].numpy()
    y_pred = (y_prob >= 0.5).astype(np.float32)

    plt.figure(figsize=(11, 4))
    plt.plot(t, x, label="signal", linewidth=1.2)
    plt.fill_between(t, x.min() - 0.5, x.max() + 0.5, where=y_true > 0, alpha=0.15, label="anomaly")
    plt.plot(t, y_pred * (x.max() + 0.3), "r--", linewidth=1.0, label="prediction")
    plt.title(title)
    plt.xlabel("time")
    plt.ylabel("value")
    plt.legend(loc="upper right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def _plot_reaction_time(summary_rows: List[Dict], out_path: Path) -> None:
    labels = [f"{r['model']}\n{r['setting']}" for r in summary_rows]
    means = [r["mean_reaction_time"] for r in summary_rows]

    plt.figure(figsize=(12, 4))
    plt.bar(labels, means)
    plt.ylabel("mean reaction time")
    plt.title("Reaction Time Comparison")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def _plot_performance_vs_irregularity(summary_rows: List[Dict], out_path: Path) -> None:
    grouped = {}
    for row in summary_rows:
        grouped.setdefault(row["model"], []).append(row)

    plt.figure(figsize=(8, 5))
    for model_name, rows in grouped.items():
        rows_sorted = sorted(rows, key=lambda r: r["irregularity"])
        x = [r["irregularity"] for r in rows_sorted]
        y = [r["f1"] for r in rows_sorted]
        plt.plot(x, y, marker="o", label=model_name)

    plt.title("Performance vs Irregularity")
    plt.xlabel("irregularity level")
    plt.ylabel("F1 score")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def _plot_loss_curves(loss_curves: Dict[str, List[Dict]], out_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    for key, rows in loss_curves.items():
        epochs = [r["epoch"] for r in rows]
        train_loss = [r["train_loss"] for r in rows]
        val_loss = [r["val_loss"] for r in rows]
        plt.plot(epochs, train_loss, label=f"{key} train")
        plt.plot(epochs, val_loss, linestyle="--", label=f"{key} val")

    plt.title("Loss Curves")
    plt.xlabel("epoch")
    plt.ylabel("BCE loss")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def run() -> None:
    parser = argparse.ArgumentParser(description="Irregular Anomaly Response System")
    parser.add_argument("--model", type=str, default="all", choices=["ltc", "lstm", "gru", "all"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hidden_dim", type=int, default=48)
    parser.add_argument("--num_sequences", type=int, default=1000)
    parser.add_argument("--seq_len", type=int, default=180)
    parser.add_argument("--base_dt", type=float, default=0.05)
    parser.add_argument("--irregularity", type=float, default=0.4)
    parser.add_argument("--noise_std", type=float, default=0.08)
    parser.add_argument("--anomaly_rate", type=float, default=0.035)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--latency_warmup", type=int, default=5)
    parser.add_argument("--latency_timed_steps", type=int, default=30)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(args.output_dir)
    log_dir = output_dir / "logs"
    fig_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_names = [args.model] if args.model != "all" else ["ltc", "lstm", "gru"]

    experiment_settings = {
        "standard": {"irregularity": args.irregularity, "noise_std": args.noise_std},
        "high_irregularity": {
            "irregularity": min(1.3, args.irregularity * 2.0),
            "noise_std": args.noise_std,
        },
        "high_noise": {
            "irregularity": args.irregularity,
            "noise_std": args.noise_std * 2.0,
        },
    }

    summary_rows = []
    loss_curves = {}

    for setting_name, setting_vals in experiment_settings.items():
        cfg = DatasetConfig(
            num_sequences=args.num_sequences,
            seq_len=args.seq_len,
            base_dt=args.base_dt,
            irregularity=setting_vals["irregularity"],
            noise_std=setting_vals["noise_std"],
            anomaly_rate=args.anomaly_rate,
            seed=args.seed,
        )
        train_ds, val_ds = create_train_val_datasets(cfg)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

        for model_name in model_names:
            model = build_model(model_name, hidden_dim=args.hidden_dim)
            logger = ExperimentLogger(log_dir)

            result = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                logger=logger,
                device=device,
                epochs=args.epochs,
                lr=args.lr,
                threshold=0.5,
                latency_warmup=args.latency_warmup,
                latency_timed_steps=args.latency_timed_steps,
            )

            model.load_state_dict(result["best_state"])
            criterion = torch.nn.BCEWithLogitsLoss()
            val_eval = evaluate_epoch(
                model=model.to(device),
                loader=val_loader,
                criterion=criterion,
                device=device,
                threshold=0.5,
                latency_warmup=args.latency_warmup,
                latency_timed_steps=args.latency_timed_steps,
            )

            run_name = f"{model_name}_{setting_name}"
            logger.save(run_name)
            loss_curves[run_name] = result["history"]

            summary_rows.append(
                {
                    "model": model_name,
                    "setting": setting_name,
                    "irregularity": setting_vals["irregularity"],
                    "noise_std": setting_vals["noise_std"],
                    "params": count_trainable_parameters(model),
                    "f1": val_eval["f1"],
                    "precision": val_eval["precision"],
                    "recall": val_eval["recall"],
                    "mean_reaction_time": val_eval["mean_reaction_time"],
                    "median_reaction_time": val_eval["median_reaction_time"],
                    "false_positives": val_eval["false_positives"],
                    "missed_detections": val_eval["missed_detections"],
                    "p50_latency_ms": val_eval["p50_latency_ms"],
                    "p95_latency_ms": val_eval["p95_latency_ms"],
                    "p99_latency_ms": val_eval["p99_latency_ms"],
                }
            )

            if setting_name == "standard":
                _plot_signal_overlay(
                    sample=val_eval["sample"],
                    title=f"Signal/Anomaly/Prediction Overlay ({model_name})",
                    out_path=fig_dir / f"overlay_{model_name}.png",
                )

    _plot_reaction_time(summary_rows, fig_dir / "reaction_time_comparison.png")
    _plot_performance_vs_irregularity(summary_rows, fig_dir / "performance_vs_irregularity.png")
    _plot_loss_curves(loss_curves, fig_dir / "loss_curves.png")

    save_summary({"results": summary_rows}, output_dir / "summary.json")

    print("=== Experiment Complete ===")
    for row in summary_rows:
        print(
            f"[{row['setting']}] {row['model']} | F1={row['f1']:.4f} | "
            f"RT(mean)={row['mean_reaction_time']:.4f} | "
            f"P95 latency={row['p95_latency_ms']:.3f} ms | params={row['params']}"
        )
    print(f"Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    run()
