import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class DatasetConfig:
    num_sequences: int = 1200
    seq_len: int = 200
    base_dt: float = 0.05
    irregularity: float = 0.4
    noise_std: float = 0.08
    anomaly_rate: float = 0.035
    anomaly_amplitude: Tuple[float, float] = (1.6, 3.8)
    anomaly_width: Tuple[float, float] = (0.03, 0.22)
    train_ratio: float = 0.8
    seed: int = 42


def _make_irregular_timestamps(
    seq_len: int,
    base_dt: float,
    irregularity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    # Positive random gaps with controllable dispersion.
    sigma = max(1e-3, irregularity)
    mu = math.log(max(1e-6, base_dt)) - 0.5 * sigma * sigma
    gaps = rng.lognormal(mean=mu, sigma=sigma, size=seq_len)
    gaps = np.clip(gaps, base_dt * 0.05, base_dt * (1.0 + 6.0 * irregularity))
    t = np.cumsum(gaps)
    t -= t[0]
    return t.astype(np.float32)


def _base_signal(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # Physiological-like waveform: mixture of low and mid-frequency oscillations.
    f1 = rng.uniform(0.06, 0.14)
    f2 = rng.uniform(0.18, 0.35)
    phase1 = rng.uniform(0.0, 2.0 * np.pi)
    phase2 = rng.uniform(0.0, 2.0 * np.pi)
    trend = rng.uniform(-0.03, 0.03) * t
    sig = (
        0.9 * np.sin(2.0 * np.pi * f1 * t + phase1)
        + 0.35 * np.sin(2.0 * np.pi * f2 * t + phase2)
        + trend
    )
    return sig.astype(np.float32)


def _inject_anomalies(
    signal: np.ndarray,
    t: np.ndarray,
    anomaly_rate: float,
    amplitude_range: Tuple[float, float],
    width_range: Tuple[float, float],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    y = np.zeros_like(signal, dtype=np.float32)
    total_duration = float(t[-1] - t[0] + 1e-8)
    expected_events = max(1, int(anomaly_rate * len(signal) * total_duration * 0.1))
    n_events = rng.integers(max(1, expected_events // 2), max(2, expected_events + 2))

    anomaly_component = np.zeros_like(signal, dtype=np.float32)
    for _ in range(int(n_events)):
        center = rng.uniform(float(t[0]), float(t[-1]))
        amp = rng.uniform(*amplitude_range) * rng.choice([-1.0, 1.0])
        width = rng.uniform(*width_range)

        # Gaussian-shaped spike, with occasional high-frequency ringing for harder anomalies.
        gauss = amp * np.exp(-0.5 * ((t - center) / max(1e-5, width)) ** 2)
        if rng.uniform() < 0.35:
            freq = rng.uniform(3.0, 12.0)
            gauss *= 1.0 + 0.25 * np.sin(2 * np.pi * freq * (t - center))

        anomaly_component += gauss.astype(np.float32)
        y[(np.abs(t - center) <= 2.2 * width)] = 1.0

    signal = signal + anomaly_component
    return signal.astype(np.float32), y.astype(np.float32)


def generate_synthetic_irregular_dataset(cfg: DatasetConfig) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(cfg.seed)

    x_all = np.zeros((cfg.num_sequences, cfg.seq_len), dtype=np.float32)
    t_all = np.zeros((cfg.num_sequences, cfg.seq_len), dtype=np.float32)
    y_all = np.zeros((cfg.num_sequences, cfg.seq_len), dtype=np.float32)

    for idx in range(cfg.num_sequences):
        t = _make_irregular_timestamps(
            seq_len=cfg.seq_len,
            base_dt=cfg.base_dt,
            irregularity=cfg.irregularity,
            rng=rng,
        )
        base = _base_signal(t, rng)
        noise = rng.normal(0.0, cfg.noise_std, size=cfg.seq_len).astype(np.float32)
        signal = base + noise
        signal, y = _inject_anomalies(
            signal=signal,
            t=t,
            anomaly_rate=cfg.anomaly_rate,
            amplitude_range=cfg.anomaly_amplitude,
            width_range=cfg.anomaly_width,
            rng=rng,
        )

        x_all[idx] = signal
        t_all[idx] = t
        y_all[idx] = y

    # Normalize signal globally for stable training.
    mean = x_all.mean()
    std = x_all.std() + 1e-6
    x_all = (x_all - mean) / std

    return {
        "x": torch.tensor(x_all, dtype=torch.float32),
        "t": torch.tensor(t_all, dtype=torch.float32),
        "y": torch.tensor(y_all, dtype=torch.float32),
    }


class IrregularAnomalyDataset(Dataset):
    def __init__(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor):
        self.x = x
        self.t = t
        self.y = y

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return {
            "x": self.x[idx],
            "t": self.t[idx],
            "y": self.y[idx],
        }


def create_train_val_datasets(cfg: DatasetConfig):
    data = generate_synthetic_irregular_dataset(cfg)
    n = data["x"].shape[0]
    split_idx = int(n * cfg.train_ratio)

    train_ds = IrregularAnomalyDataset(
        x=data["x"][:split_idx],
        t=data["t"][:split_idx],
        y=data["y"][:split_idx],
    )
    val_ds = IrregularAnomalyDataset(
        x=data["x"][split_idx:],
        t=data["t"][split_idx:],
        y=data["y"][split_idx:],
    )
    return train_ds, val_ds
