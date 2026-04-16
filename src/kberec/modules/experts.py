from __future__ import annotations

import torch
import torch.nn as nn


class LowRankExpert(nn.Module):
    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.u = nn.Parameter(torch.empty(dim, rank))
        self.v = nn.Parameter(torch.empty(rank, dim))
        nn.init.xavier_uniform_(self.u)
        nn.init.xavier_uniform_(self.v)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + x @ self.u @ self.v


class LocalResidualBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim)
        self.act = nn.GELU()
        self.pw = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.transpose(1, 2)
        y = self.dw(y)
        y = self.act(y)
        y = self.pw(y)
        y = y.transpose(1, 2)
        return x + y
