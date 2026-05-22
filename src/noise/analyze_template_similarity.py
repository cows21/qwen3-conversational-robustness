#!/usr/bin/env python3
"""Compare candidate noise strings with synthetic conversational templates using char n-gram TF-IDF."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EXCLUDED_TEMPLATE_CATEGORIES = {
    "role_prefix", "timestamp_markers", "delimiter_separators", "xml_html_tags",
    "json_fragments", "metadata_headers", "error_logs", "system_prompts_leaked",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate_file", type=Path, required=True)
    p.add_argument("--candidate_categories", nargs="+", required=True)
    p.add_argument("--template_file", type=Path, default=Path("data/noise/llm_template.json"))
    p.add_argument("--out_file", type=Path, default=None)
    return p.parse_args()


def load_categories(path: Path, categories: list[str] | None = None, exclude: set[str] | None = None) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    keys = categories if categories is not None else list(data)
    for key in keys:
        if exclude and key in exclude:
            continue
        rows.extend(data.get(key, []))
    return rows


def main() -> None:
    args = parse_args()
    candidates = load_categories(args.candidate_file, args.candidate_categories)
    templates = load_categories(args.template_file, None, EXCLUDED_TEMPLATE_CATEGORIES)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    matrix = vectorizer.fit_transform(templates + candidates)
    template_matrix = matrix[: len(templates)]
    candidate_matrix = matrix[len(templates):]
    max_sim = cosine_similarity(candidate_matrix, template_matrix).max(axis=1)
    report = {
        "candidate_file": str(args.candidate_file),
        "candidate_categories": args.candidate_categories,
        "candidate_count": len(candidates),
        "template_count": len(templates),
        "method": "max cosine similarity to any template; char_wb TF-IDF ngrams=(3,5)",
        "pct_ge_0.90": round(100 * float((max_sim >= 0.90).mean()), 3),
        "pct_0.80_0.90": round(100 * float(((max_sim >= 0.80) & (max_sim < 0.90)).mean()), 3),
        "pct_ge_0.80": round(100 * float((max_sim >= 0.80).mean()), 3),
        "max_similarity": round(float(max_sim.max()), 6),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out_file:
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        args.out_file.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
