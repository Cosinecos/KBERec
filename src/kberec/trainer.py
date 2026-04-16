from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from .losses import recommendation_loss
from .metrics import ranks_from_full_logits, topk_metrics_from_ranks
from .utils import EarlyStopping, ensure_dir, save_json


class Trainer:
    def __init__(self, model, optimizer, device, lambda_cons: float, output_dir: str | Path, verbose: bool = False):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.lambda_cons = lambda_cons
        self.output_dir = ensure_dir(output_dir)
        self.verbose = verbose

    def _move_batch(self, batch: dict) -> dict:
        return {
            "seq": batch["seq"].to(self.device),
            "history": batch["history"].to(self.device),
            "target": batch["target"].to(self.device),
            "user": batch["user"],
        }

    def train_epoch(self, loader) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_rec = 0.0
        total_cons = 0.0
        total_count = 0
        for batch in tqdm(loader, desc="train", leave=False, disable=not self.verbose):
            batch = self._move_batch(batch)
            out = self.model(batch["seq"])
            rec_loss = recommendation_loss(out["logits"], batch["target"])
            cons_loss = out["consistency"]
            loss = rec_loss + self.lambda_cons * cons_loss
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            bs = batch["seq"].size(0)
            total_loss += loss.item() * bs
            total_rec += rec_loss.item() * bs
            total_cons += cons_loss.item() * bs
            total_count += bs
        return {
            "loss": total_loss / max(total_count, 1),
            "rec_loss": total_rec / max(total_count, 1),
            "cons_loss": total_cons / max(total_count, 1),
        }

    @torch.no_grad()
    def evaluate(self, loader, ks: tuple[int, ...] = (5, 10, 20)) -> dict[str, float]:
        self.model.eval()
        all_ranks = []
        for batch in tqdm(loader, desc="eval", leave=False, disable=not self.verbose):
            batch = self._move_batch(batch)
            out = self.model(batch["seq"])
            ranks = ranks_from_full_logits(out["logits"], batch["target"], batch["history"])
            all_ranks.append(ranks)
        ranks = torch.cat(all_ranks, dim=0)
        return topk_metrics_from_ranks(ranks, ks=ks)

    def fit(self, train_loader, val_loader, epochs: int, patience: int) -> dict:
        stopper = EarlyStopping(patience=patience, mode="max")
        history = []
        best_state = None
        best_metrics = None
        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            row = {"epoch": epoch, **train_metrics, **val_metrics}
            history.append(row)
            current_score = val_metrics["NDCG@10"]
            if stopper.best is None or current_score > stopper.best:
                best_state = {k: v.cpu() for k, v in self.model.state_dict().items()}
                best_metrics = row
                torch.save(best_state, self.output_dir / "best_model.pt")
            if stopper.step(current_score):
                break
        save_json({"history": history, "best": best_metrics}, self.output_dir / "history.json")
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return {"history": history, "best": best_metrics}
