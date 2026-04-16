from __future__ import annotations

import torch


@torch.no_grad()
def ranks_from_full_logits(logits: torch.Tensor, targets: torch.Tensor, histories: torch.Tensor) -> torch.Tensor:
    masked_logits = logits.clone()
    masked_logits[:, 0] = -1e9
    batch_size = logits.size(0)
    target_scores = logits[torch.arange(batch_size, device=logits.device), targets]
    for i in range(batch_size):
        hist = histories[i]
        hist = hist[hist > 0].unique()
        if hist.numel() > 0:
            masked_logits[i, hist] = -1e9
    masked_logits[torch.arange(batch_size, device=logits.device), targets] = target_scores
    ranks = (masked_logits > target_scores.unsqueeze(1)).sum(dim=1) + 1
    return ranks


@torch.no_grad()
def topk_metrics_from_ranks(ranks: torch.Tensor, ks: tuple[int, ...] = (5, 10, 20)) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in ks:
        hit = (ranks <= k).float()
        ndcg = hit / torch.log2(ranks.float() + 1.0)
        out[f"HR@{k}"] = hit.mean().item()
        out[f"NDCG@{k}"] = ndcg.mean().item()
    return out
