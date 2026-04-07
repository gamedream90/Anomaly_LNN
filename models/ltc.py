from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint


class LTCDynamics(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, tau_min: float = 0.05):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.tau_min = tau_min

        self.f_h = nn.Linear(hidden_dim, hidden_dim)
        self.f_x = nn.Linear(input_dim, hidden_dim)
        self.f_out = nn.Linear(hidden_dim, hidden_dim)

        self.tau_h = nn.Linear(hidden_dim, hidden_dim)
        self.tau_x = nn.Linear(input_dim, hidden_dim)

        self._u: Optional[torch.Tensor] = None
        self._dt: Optional[torch.Tensor] = None

    def set_control(self, u: torch.Tensor, dt: torch.Tensor) -> None:
        # u: [B, input_dim], dt: [B, 1]
        self._u = u
        self._dt = dt

    def forward(self, _t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if self._u is None or self._dt is None:
            raise RuntimeError("Control input not set before ODE solve.")
        u = self._u
        dt = self._dt

        tau = F.softplus(self.tau_h(h) + self.tau_x(u)) + self.tau_min
        target = torch.tanh(self.f_h(h) + self.f_x(u))
        dhdt = (-h + self.f_out(target)) / tau
        return dt * dhdt


class LTCModel(nn.Module):
    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 48,
        solver: str = "dopri5",
        rtol: float = 1e-4,
        atol: float = 1e-5,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.solver = solver
        self.rtol = rtol
        self.atol = atol

        self.encoder = nn.Linear(input_dim, input_dim)
        self.dynamics = LTCDynamics(input_dim=input_dim, hidden_dim=hidden_dim)
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # x: [B, T] or [B, T, input_dim], t: [B, T]
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        bsz, seq_len, _ = x.shape
        device = x.device
        dtype = x.dtype

        x_in = self.encoder(x)
        h = torch.zeros(bsz, self.hidden_dim, device=device, dtype=dtype)
        outputs = []

        for i in range(seq_len):
            if i == 0:
                dt = torch.full((bsz, 1), 1e-2, device=device, dtype=dtype)
            else:
                dt = torch.clamp(t[:, i] - t[:, i - 1], min=1e-4).unsqueeze(-1)

            self.dynamics.set_control(x_in[:, i, :], dt)
            time_grid = torch.tensor([0.0, 1.0], device=device, dtype=dtype)
            sol = odeint(
                self.dynamics,
                h,
                time_grid,
                method=self.solver,
                rtol=self.rtol,
                atol=self.atol,
            )
            h = sol[-1]
            outputs.append(self.readout(h).squeeze(-1))

        logits = torch.stack(outputs, dim=1)
        return logits
