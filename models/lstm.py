import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(self, input_dim: int = 2, hidden_dim: int = 48, num_layers: int = 1):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.readout = nn.Linear(hidden_dim, 1)

    @staticmethod
    def _build_features(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        dt = torch.zeros_like(t)
        dt[:, 1:] = t[:, 1:] - t[:, :-1]
        dt = dt.unsqueeze(-1)

        features = torch.cat([x, dt], dim=-1)
        return features

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        features = self._build_features(x, t)
        out, _ = self.rnn(features)
        logits = self.readout(out).squeeze(-1)
        return logits
