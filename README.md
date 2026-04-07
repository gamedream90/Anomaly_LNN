# Irregular Anomaly Response System (LTC vs LSTM/GRU)

Research-grade PyTorch project for anomaly detection on irregularly sampled time series with reaction-time-focused evaluation.

## Features

- Synthetic irregular dataset generator with configurable:
  - non-uniform timestamps
  - Gaussian noise
  - stochastic spike anomalies (amplitude/width/frequency variation)
- Models:
  - `LTCModel` (true ODE-based dynamics via `torchdiffeq`)
  - `LSTMModel`
  - `GRUModel`
- Training with fixed seeds and fair setup across models.
- Metrics:
  - precision, recall, F1
  - reaction time (mean/median)
  - false positives, missed detections
  - latency benchmarking (P50/P95/P99) with warm-up and CUDA sync
- Logging:
  - per-epoch CSV and JSON
- Visualizations (matplotlib):
  - signal/anomaly/prediction overlays
  - reaction-time comparison
  - performance vs irregularity
  - loss curves

## Install

```bash
pip install -r requirements.txt
```

## Run

Single model:

```bash
python main.py --model ltc
```

All models (recommended for comparison):

```bash
python main.py --model all
```

Useful options:

```bash
python main.py --model all --epochs 12 --batch_size 32 --hidden_dim 48 --num_sequences 1000 --seq_len 180
```

Outputs are written to `outputs/`:

- `outputs/logs/*.csv`
- `outputs/logs/*.json`
- `outputs/figures/*.png`
- `outputs/summary.json`
