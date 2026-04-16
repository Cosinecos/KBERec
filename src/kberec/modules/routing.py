from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BurstinessRouter(nn.Module):
    def __init__(
        self,
        dim: int,
        num_bands: int,
        recent_window: int = 5,
        hidden_dim: int | None = None,
        tau_min: float = 0.2,
        tau_max: float = 1.0,
        m_min: int = 1,
        m_max: int = 3,
        route_dropout: float = 0.1,
        topk_in_train: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.num_bands = num_bands
        self.recent_window = recent_window
        self.hidden_dim = hidden_dim or dim
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.m_min = m_min
        self.m_max = m_max
        self.topk_in_train = topk_in_train
        self.route_dropout = nn.Dropout(route_dropout)
        self.wb = nn.Linear(dim, self.hidden_dim)
        self.ws = nn.Linear(dim, self.hidden_dim, bias=False)
        self.ur = nn.Parameter(torch.empty(self.hidden_dim))
        self.cr = nn.Parameter(torch.zeros(self.hidden_dim))
        self.a = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.ur, std=0.02)

    def _topk_mask(self, probs: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(probs)
        for i in range(probs.size(0)):
            kk = int(k[i].item())
            idx = torch.topk(probs[i], k=kk, dim=-1).indices
            out[i, idx] = 1.0
        return out

    def _compute_m(self, rho: torch.Tensor) -> torch.Tensor:
        m = self.m_min + (self.m_max - self.m_min) * torch.sigmoid(self.a * rho + self.b)
        m = torch.floor(m)
        m = torch.clamp(m, min=self.m_min, max=self.m_max)
        return m.long()

    def forward(self, details: list[torch.Tensor], embedded: torch.Tensor, rho: torch.Tensor, deterministic: bool = False) -> dict[str, torch.Tensor]:
        context = embedded[:, -self.recent_window :, :].mean(dim=1)
        if not deterministic:
            context = self.route_dropout(context)
        logits = []
        pooled_bands = []
        for detail in details:
            pooled = detail.mean(dim=1)
            if not deterministic:
                pooled = self.route_dropout(pooled)
            pooled_bands.append(pooled)
            hidden = torch.tanh(self.wb(pooled) + self.ws(context) + self.cr)
            logits.append(hidden @ self.ur)
        z = torch.stack(logits, dim=-1)
        tau = self.tau_min + (self.tau_max - self.tau_min) * torch.exp(-rho)
        probs = F.softmax(z / tau.unsqueeze(-1), dim=-1)
        m = self._compute_m(rho)
        use_topk = deterministic or self.topk_in_train
        if use_topk:
            probs = probs * self._topk_mask(probs, m)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return {
            "g": probs,
            "z": z,
            "tau": tau,
            "m": m,
            "band_pool": torch.stack(pooled_bands, dim=1),
            "context": context,
        }
