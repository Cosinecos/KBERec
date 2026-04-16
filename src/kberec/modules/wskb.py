from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WSKB(nn.Module):
    def __init__(self, num_bands: int, lambda_scale: float = 1.0, eps: float = 1e-8):
        super().__init__()
        self.num_bands = num_bands
        self.lambda_scale = nn.Parameter(torch.tensor(float(lambda_scale)))
        self.band_logits = nn.Parameter(torch.zeros(num_bands))
        self.position_logits = nn.Parameter(torch.zeros(num_bands))
        self.eps = eps

    def forward(self, details: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        activities = []
        mus = []
        vars_ = []
        kurtoses = []
        for detail in details:
            activity = detail.pow(2).sum(dim=-1)
            mu = activity.mean(dim=-1, keepdim=True)
            var = ((activity - mu) ** 2).mean(dim=-1, keepdim=True)
            centered = activity - mu
            kurtosis = (centered.pow(4).mean(dim=-1) / (var.squeeze(-1) + self.eps).pow(2)) - 3.0
            activities.append(activity)
            mus.append(mu)
            vars_.append(var)
            kurtoses.append(kurtosis)
        kurtosis_stack = torch.stack(kurtoses, dim=-1)
        band_weights = F.softmax(self.band_logits, dim=0)
        rho = F.softplus((kurtosis_stack * band_weights.view(1, -1)).sum(dim=-1))
        position_weights = F.softmax(self.position_logits, dim=0)
        standardized = []
        for i, activity in enumerate(activities):
            standardized.append((activity - mus[i]) / torch.sqrt(vars_[i] + self.eps))
        x_tilde = sum(position_weights[i] * standardized[i] for i in range(self.num_bands))
        beta = torch.sigmoid(self.lambda_scale * x_tilde)
        return {
            "rho": rho,
            "beta": beta,
            "kurtosis": kurtosis_stack,
            "activity": torch.stack(activities, dim=1),
            "band_weights": band_weights,
            "position_weights": position_weights,
        }
