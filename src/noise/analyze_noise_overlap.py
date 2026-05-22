#!/usr/bin/env python3
"""Sanity-check accidental lexical overlap between injected noise and LongMemEval."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean

STOPWORDS = set(
    "a an the and or but if then else when where what who whom whose why how is are was were "
    "be been being do does did can could should would will may might must i you he she it we they "
    "me my your his her its our their to of in on at for from with about as by into like than that "
    "this these those there here have has had not no yes help please thanks thank sorry hi hello"
    .split()
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--longmemeval_file", type=Path, required=True)
    p.add_argument("--noise_file", type=Path, required=True)
    p.add_argument("--noise_categories", nargs="+", required=True)
    p.add_argument("--out_file", type=Path, default=None)
    return p.parse_args()


def tokens(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[a-zA-Z][a-zA-Z']+", (text or "").lower())
        if t not in STOPWORDS and len(t) > 1
    }


def load_noise(path: Path, categories: list[str]) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows: list[str] = []
    for cat in categories:
        rows.extend(data.get(cat, []))
    return rows


def gold_user_evidence(entry: dict) -> list[str]:
    rows = []
    for sess in entry.get("haystack_sessions", []):
        for turn in sess:
            if turn.get("role") == "user" and turn.get("has_answer"):
                rows.append(turn.get("content", ""))
    return rows


def summarize(noise: list[str], texts: list[str]) -> dict:
    lower_texts = {t.strip().lower() for t in texts}
    text_tokens = [tokens(t) for t in texts]
    max_scores = []
    for item in noise:
        item_tokens = tokens(item)
        best = 0.0
        if item_tokens:
            for text_tok in text_tokens:
                if text_tok:
                    score = len(item_tokens & text_tok) / len(item_tokens | text_tok)
                    best = max(best, score)
        max_scores.append(best)
    return {
        "exact_matches": sum(1 for item in noise if item.strip().lower() in lower_texts),
        "mean_max_jaccard": round(mean(max_scores), 6) if max_scores else 0.0,
        "max_jaccard": round(max(max_scores), 6) if max_scores else 0.0,
        "pct_ge_0.2": round(100 * sum(s >= 0.2 for s in max_scores) / len(max_scores), 3) if max_scores else 0.0,
        "pct_ge_0.3": round(100 * sum(s >= 0.3 for s in max_scores) / len(max_scores), 3) if max_scores else 0.0,
        "pct_ge_0.5": round(100 * sum(s >= 0.5 for s in max_scores) / len(max_scores), 3) if max_scores else 0.0,
    }


def main() -> None:
    args = parse_args()
    entries = json.loads(args.longmemeval_file.read_text(encoding="utf-8"))
    noise = load_noise(args.noise_file, args.noise_categories)
    report = {
        "noise_file": str(args.noise_file),
        "noise_categories": args.noise_categories,
        "noise_count": len(noise),
        "query_overlap": summarize(noise, [e.get("question", "") for e in entries]),
        "gold_user_evidence_overlap": summarize(noise, [x for e in entries for x in gold_user_evidence(e)]),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out_file:
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        args.out_file.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
