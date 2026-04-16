from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--num_users", type=int, default=200)
    parser.add_argument("--num_items", type=int, default=300)
    parser.add_argument("--seq_len", type=int, default=20)
    args = parser.parse_args()
    rows = []
    ts = 0
    for user in range(args.num_users):
        base = user % max(args.num_items // 10, 2)
        for step in range(args.seq_len):
            if step < args.seq_len // 2:
                item = (base + step) % args.num_items
            else:
                item = (base * 7 + step * 3) % args.num_items
            rows.append({"user_id": f"u{user}", "item_id": f"i{item}", "timestamp": ts})
            ts += 1
    df = pd.DataFrame(rows)
    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)


if __name__ == "__main__":
    main()
