from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class SequenceExampleDataset(Dataset):
    def __init__(self, examples: list[dict], max_len: int):
        self.examples = examples
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.examples)

    def _pad(self, seq: list[int]) -> list[int]:
        seq = seq[-self.max_len :]
        pad_len = self.max_len - len(seq)
        return [0] * pad_len + seq

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        seq = torch.tensor(self._pad(ex["seq"]), dtype=torch.long)
        history = torch.tensor(self._pad(ex["history"]), dtype=torch.long)
        target = torch.tensor(ex["target"], dtype=torch.long)
        return {"seq": seq, "history": history, "target": target, "user": ex["user"]}


def collate_fn(batch: list[dict]) -> dict:
    return {
        "seq": torch.stack([x["seq"] for x in batch], dim=0),
        "history": torch.stack([x["history"] for x in batch], dim=0),
        "target": torch.stack([x["target"] for x in batch], dim=0),
        "user": [x["user"] for x in batch],
    }


def load_processed_dataset(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu")


def create_dataloaders(processed_path: str | Path, batch_size: int, num_workers: int = 0) -> tuple[DataLoader, DataLoader, DataLoader, dict]:
    payload = load_processed_dataset(processed_path)
    max_len = payload["meta"]["max_len"]
    train_ds = SequenceExampleDataset(payload["train"], max_len)
    val_ds = SequenceExampleDataset(payload["val"], max_len)
    test_ds = SequenceExampleDataset(payload["test"], max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)
    return train_loader, val_loader, test_loader, payload["meta"]


def build_examples_from_sequences(user_sequences: dict[int, list[int]], max_len: int) -> tuple[list[dict], list[dict], list[dict]]:
    train_examples: list[dict] = []
    val_examples: list[dict] = []
    test_examples: list[dict] = []
    for user, seq in user_sequences.items():
        if len(seq) < 3:
            continue
        train_seq = seq[:-2]
        val_hist = seq[:-2]
        test_hist = seq[:-1]
        if len(train_seq) >= 2:
            for end in range(1, len(train_seq)):
                hist = train_seq[:end]
                target = train_seq[end]
                train_examples.append({"user": user, "seq": hist, "history": hist, "target": target})
        val_examples.append({"user": user, "seq": val_hist, "history": val_hist, "target": seq[-2]})
        test_examples.append({"user": user, "seq": test_hist, "history": test_hist, "target": seq[-1]})
    return train_examples, val_examples, test_examples


def preprocess_interactions(
    input_csv: str | Path,
    output_path: str | Path,
    user_col: str,
    item_col: str,
    time_col: str,
    min_user_interactions: int = 5,
    min_item_interactions: int = 5,
    max_len: int = 50,
) -> None:
    df = pd.read_csv(input_csv)
    df = df[[user_col, item_col, time_col]].dropna()
    changed = True
    while changed:
        changed = False
        user_sizes = df.groupby(user_col).size()
        keep_users = user_sizes[user_sizes >= min_user_interactions].index
        if len(keep_users) != df[user_col].nunique():
            df = df[df[user_col].isin(keep_users)]
            changed = True
        item_sizes = df.groupby(item_col).size()
        keep_items = item_sizes[item_sizes >= min_item_interactions].index
        if len(keep_items) != df[item_col].nunique():
            df = df[df[item_col].isin(keep_items)]
            changed = True
    df = df.sort_values([user_col, time_col])
    user_map = {u: idx for idx, u in enumerate(df[user_col].unique(), start=1)}
    item_map = {i: idx for idx, i in enumerate(df[item_col].unique(), start=1)}
    df[user_col] = df[user_col].map(user_map)
    df[item_col] = df[item_col].map(item_map)
    user_sequences: dict[int, list[int]] = defaultdict(list)
    for row in df.itertuples(index=False):
        user_sequences[getattr(row, user_col)].append(getattr(row, item_col))
    train_examples, val_examples, test_examples = build_examples_from_sequences(user_sequences, max_len=max_len)
    payload = {
        "train": train_examples,
        "val": val_examples,
        "test": test_examples,
        "meta": {
            "num_users": len(user_map),
            "num_items": len(item_map),
            "max_len": max_len,
            "user_map": user_map,
            "item_map": item_map,
        },
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--user_col", type=str, default="user_id")
    parser.add_argument("--item_col", type=str, default="item_id")
    parser.add_argument("--time_col", type=str, default="timestamp")
    parser.add_argument("--min_user_interactions", type=int, default=5)
    parser.add_argument("--min_item_interactions", type=int, default=5)
    parser.add_argument("--max_len", type=int, default=50)
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    preprocess_interactions(
        input_csv=args.input_csv,
        output_path=args.output_path,
        user_col=args.user_col,
        item_col=args.item_col,
        time_col=args.time_col,
        min_user_interactions=args.min_user_interactions,
        min_item_interactions=args.min_item_interactions,
        max_len=args.max_len,
    )
