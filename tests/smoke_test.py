from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from kberec.data import create_dataloaders, preprocess_interactions
from kberec.model import KBERec
from kberec.trainer import Trainer


def run_smoke_test() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        csv_path = tmpdir / "toy.csv"
        out_path = tmpdir / "toy.pt"
        rows = []
        ts = 0
        for user in range(40):
            for step in range(12):
                item = (user * 5 + step * 3) % 80
                rows.append((f"u{user}", f"i{item}", ts))
                ts += 1
        import pandas as pd

        pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp"]).to_csv(csv_path, index=False)
        preprocess_interactions(csv_path, out_path, "user_id", "item_id", "timestamp", min_user_interactions=5, min_item_interactions=1, max_len=10)
        train_loader, val_loader, test_loader, meta = create_dataloaders(out_path, batch_size=16)
        model = KBERec(num_items=meta["num_items"], max_len=meta["max_len"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        trainer = Trainer(model, optimizer, torch.device("cpu"), lambda_cons=0.05, output_dir=tmpdir / "out")
        trainer.fit(train_loader, val_loader, epochs=2, patience=2)
        metrics = trainer.evaluate(test_loader)
        assert "HR@10" in metrics


if __name__ == "__main__":
    run_smoke_test()
