from __future__ import annotations

import torch
import torch.nn as nn

from .losses import symmetric_kl
from .modules import BurstinessRouter, LocalResidualBlock, LowRankExpert, StationaryWaveletTransform1D, WSKB


class KBERec(nn.Module):
    def __init__(
        self,
        num_items: int,
        max_len: int = 50,
        dim: int = 64,
        levels: int = 3,
        recent_window: int = 5,
        rank: int = 8,
        wavelet: str = "db4",
        dropout: float = 0.2,
        tau_min: float = 0.2,
        tau_max: float = 1.0,
        m_min: int = 1,
        m_max: int = 3,
        route_dropout: float = 0.1,
        lambda_cons: float = 0.05,
        topk_in_train: bool = False,
    ):
        super().__init__()
        self.num_items = num_items
        self.max_len = max_len
        self.dim = dim
        self.levels = levels
        self.lambda_cons = lambda_cons
        self.item_embedding = nn.Embedding(num_items + 1, dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, dim)
        self.input_norm = nn.LayerNorm(dim)
        self.input_dropout = nn.Dropout(dropout)
        self.recon_dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(dim)
        self.wavelet = StationaryWaveletTransform1D(wavelet=wavelet, levels=levels)
        self.wskb = WSKB(num_bands=levels)
        self.router = BurstinessRouter(
            dim=dim,
            num_bands=levels,
            recent_window=recent_window,
            hidden_dim=dim,
            tau_min=tau_min,
            tau_max=tau_max,
            m_min=m_min,
            m_max=m_max,
            route_dropout=route_dropout,
            topk_in_train=topk_in_train,
        )
        self.experts = nn.ModuleList([LowRankExpert(dim=dim, rank=rank) for _ in range(levels)])
        self.locals = nn.ModuleList([LocalResidualBlock(dim=dim, kernel_size=3) for _ in range(levels)])
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.item_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        with torch.no_grad():
            self.item_embedding.weight[0].fill_(0)

    def embed(self, seq: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(seq.size(1), device=seq.device).unsqueeze(0)
        x = self.item_embedding(seq) + self.position_embedding(positions)
        x = self.input_norm(x)
        x = self.input_dropout(x)
        return x

    def forward(self, seq: torch.Tensor) -> dict[str, torch.Tensor]:
        embedded = self.embed(seq)
        approx, details = self.wavelet(embedded)
        diag = self.wskb(details)
        rho = diag["rho"]
        beta = diag["beta"].unsqueeze(-1)
        if self.training:
            route_a = self.router(details, embedded, rho, deterministic=False)
            route_b = self.router(details, embedded, rho, deterministic=False)
            g = 0.5 * (route_a["g"] + route_b["g"])
            cons = symmetric_kl(route_a["g"], route_b["g"])
            route = {"g": g, "tau": route_a["tau"], "m": route_a["m"], "z": route_a["z"]}
        else:
            route = self.router(details, embedded, rho, deterministic=True)
            cons = embedded.new_zeros(())
        refined_details = []
        for i in range(self.levels):
            routed = route["g"][:, i].view(-1, 1, 1) * self.experts[i](details[i])
            local = self.locals[i](routed)
            refined = beta * local + (1.0 - beta) * routed
            refined_details.append(refined)
        recon = self.wavelet.reconstruct(approx, refined_details)
        output = self.output_norm(embedded + self.recon_dropout(recon))
        h = output[:, -1, :]
        logits = h @ self.item_embedding.weight.t()
        return {
            "logits": logits,
            "rho": rho,
            "beta": diag["beta"],
            "g": route["g"],
            "tau": route["tau"],
            "m": route["m"],
            "consistency": cons,
            "kurtosis": diag["kurtosis"],
            "band_weights": diag["band_weights"],
            "position_weights": diag["position_weights"],
        }
