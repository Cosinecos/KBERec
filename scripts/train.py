from __future__ import annotations

import argparse
from pathlib import Path

import torch

from kberec.data import create_dataloaders
from kberec.model import KBERec
from kberec.trainer import Trainer
from kberec.utils import load_yaml, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, meta = create_dataloaders(
        processed_path=cfg["data"]["processed_path"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"].get("num_workers", 0),
    )
    model = KBERec(
        num_items=meta["num_items"],
        max_len=meta["max_len"],
        dim=cfg["model"]["dim"],
        levels=cfg["model"]["levels"],
        recent_window=cfg["model"]["recent_window"],
        rank=cfg["model"]["rank"],
        wavelet=cfg["model"]["wavelet"],
        dropout=cfg["model"]["dropout"],
        tau_min=cfg["model"]["tau_min"],
        tau_max=cfg["model"]["tau_max"],
        m_min=cfg["model"]["m_min"],
        m_max=cfg["model"]["m_max"],
        route_dropout=cfg["model"]["route_dropout"],
        lambda_cons=cfg["loss"]["lambda_cons"],
        topk_in_train=cfg["model"].get("topk_in_train", False),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=device,
        lambda_cons=cfg["loss"]["lambda_cons"],
        output_dir=cfg["train"]["output_dir"],
    )
    train_result = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=cfg["train"]["epochs"],
        patience=cfg["train"]["patience"],
    )
    test_metrics = trainer.evaluate(test_loader)
    output_dir = Path(cfg["train"]["output_dir"])
    save_json({"best": train_result["best"], "test": test_metrics, "config": cfg}, output_dir / "summary.json")
    print("Best validation:", train_result["best"])
    print("Test:", test_metrics)


if __name__ == "__main__":
    main()
