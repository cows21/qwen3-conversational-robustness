#!/usr/bin/env python3
"""Summarize LongMemEval retrieval JSONL logs into publication-style tables."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from src.retrieval.result_entry_utils import has_target_entry, is_abstention_entry


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log_dir", type=Path, required=True, help="Directory searched recursively for retrievallog files.")
    p.add_argument("--out_csv", type=Path, required=True)
    p.add_argument("--granularity", choices=["session", "turn"], default="session")
    p.add_argument("--prefix", default=None, help="Optional filename prefix filter.")
    return p.parse_args()


def iter_log_files(root: Path, prefix: str | None):
    for path in root.rglob("*retrievallog*"):
        if path.name.endswith(".meta.json") or not path.is_file():
            continue
        if prefix and not path.name.startswith(prefix):
            continue
        yield path


def parse_setting(path: Path) -> dict:
    name = path.name
    model = re.search(r"(flat-[a-zA-Z0-9.-]+)", name)
    ratio = re.search(r"_r([0-9.]+)_|noise([0-9.]+)", name)
    category = re.search(r"random_([a-zA-Z0-9_]+)$", name)
    return {
        "file": str(path),
        "model": model.group(1) if model else "unknown",
        "ratio": float(next(g for g in ratio.groups() if g is not None)) if ratio else 0.0,
        "use_query_prompt": "with_prompt" in name,
        "noise_category": category.group(1) if category else "clean",
    }


def update_noise_stats(stats: dict, ranked_items: list[dict], k: int = 5) -> None:
    topk = ranked_items[:k]
    first_noise_rank = None
    for idx, item in enumerate(ranked_items, start=1):
        if item.get("is_noise") or str(item.get("corpus_id", "")).startswith("NOISE_"):
            first_noise_rank = idx
            break
    noise_topk = sum(1 for item in topk if item.get("is_noise") or str(item.get("corpus_id", "")).startswith("NOISE_"))
    stats["noise_at_1"] += int(bool(ranked_items[:1]) and (ranked_items[0].get("is_noise") or str(ranked_items[0].get("corpus_id", "")).startswith("NOISE_")))
    stats["noise_at_5"] += int(noise_topk > 0)
    stats["noise_count_at_5"] += noise_topk
    if first_noise_rank is not None:
        stats["first_noise_rank_sum"] += first_noise_rank
        stats["first_noise_rank_count"] += 1


def summarize_file(path: Path, granularity: str) -> dict | None:
    metric_sums = defaultdict(float)
    stats = defaultdict(float)
    count = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            if is_abstention_entry(entry) or not has_target_entry(entry):
                continue
            rr = entry.get("retrieval_results", {})
            metrics = rr.get("metrics", {}).get(granularity, {})
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    metric_sums[key] += value
            update_noise_stats(stats, rr.get("ranked_items", []), k=5)
            count += 1
    if count == 0:
        return None
    row = {key: value / count for key, value in metric_sums.items()}
    row.update({
        "sample_count": count,
        "noise@1_pct": 100 * stats["noise_at_1"] / count,
        "noise@5_pct": 100 * stats["noise_at_5"] / count,
        "noise_count@5": stats["noise_count_at_5"] / count,
        "first_noise_rank": (stats["first_noise_rank_sum"] / stats["first_noise_rank_count"]) if stats["first_noise_rank_count"] else "",
    })
    return row


def main() -> None:
    args = parse_args()
    rows = []
    for path in iter_log_files(args.log_dir, args.prefix):
        metrics = summarize_file(path, args.granularity)
        if metrics is None:
            continue
        rows.append({**parse_setting(path), **metrics})
    if not rows:
        raise SystemExit(f"No valid retrieval logs found under {args.log_dir}")
    key_cols = ["model", "ratio", "use_query_prompt", "noise_category", "sample_count"]
    metric_cols = sorted([c for c in rows[0] if c not in set(key_cols + ["file"])])
    fieldnames = key_cols + metric_cols + ["file"]
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["model"], r["noise_category"], r["use_query_prompt"], r["ratio"])):
            writer.writerow(row)
    print(f"Saved {len(rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
