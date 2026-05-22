#!/usr/bin/env python3
"""Build short real-world noise templates from LMSYS-Chat-1M.

The script uses objective filters only: language, role, moderation flag,
length, and simple format checks. It then performs reservoir sampling so the
output remains random and reproducible without loading the whole dataset.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pyarrow.parquet as pq


DEFAULT_LMSYS_DIR = Path("data/external/LMSYS-CHAT-1M/data")

URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
CODE_RE = re.compile(
    r"```|\b(def|class|import|SELECT|function|const|var|let)\b|[{};]{3,}",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmsys_data_dir", type=Path, default=DEFAULT_LMSYS_DIR,
                        help="Directory containing LMSYS-Chat-1M parquet shards. Default: data/external/LMSYS-CHAT-1M/data")
    parser.add_argument("--out_file", type=Path, required=True)
    parser.add_argument("--meta_out", type=Path, default=None)
    parser.add_argument("--sample_size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_words", type=int, default=3)
    parser.add_argument("--max_words", type=int, default=12)
    parser.add_argument("--language", default="English")
    parser.add_argument("--roles", nargs="+", default=["assistant", "user"])
    parser.add_argument("--max_conversations", type=int, default=None)
    parser.add_argument("--allow_redacted", action="store_true", default=False)
    return parser.parse_args()


def clean_text(text: str) -> str:
    return " ".join((text or "").split())


def word_len(text: str) -> int:
    return len(text.split())


def ascii_ratio(text: str) -> float:
    if not text:
        return 1.0
    return sum(1 for ch in text if ord(ch) < 128) / len(text)


def is_safe_moderation(entry: Dict[str, Any] | None) -> bool:
    return not bool((entry or {}).get("flagged"))


def passes_format_filters(text: str) -> bool:
    if URL_RE.search(text):
        return False
    if CODE_RE.search(text):
        return False
    if ascii_ratio(text) < 0.90:
        return False
    # Avoid punctuation-only fragments and id-like artifacts.
    alpha_count = sum(1 for ch in text if ch.isalpha())
    if alpha_count < 3:
        return False
    return True


def category_for_role(role: str) -> str:
    return f"lmsys_{role}_short_random"


def add_reservoir(
    samples: Dict[str, List[str]],
    counts: Counter,
    category: str,
    text: str,
    sample_size: int,
    rng: random.Random,
) -> None:
    counts[category] += 1
    bucket = samples[category]
    if len(bucket) < sample_size:
        bucket.append(text)
        return
    idx = rng.randrange(counts[category])
    if idx < sample_size:
        bucket[idx] = text


def iter_parquet_files(data_dir: Path) -> Iterable[Path]:
    return sorted(data_dir.glob("*.parquet"))


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    roles = set(args.roles)

    samples: Dict[str, List[str]] = defaultdict(list)
    candidate_counts: Counter = Counter()
    raw_role_counts: Counter = Counter()
    skipped: Counter = Counter()
    word_lengths: Dict[str, List[int]] = defaultdict(list)
    source_files = [str(path) for path in iter_parquet_files(args.lmsys_data_dir)]

    seen_texts: Dict[str, set] = defaultdict(set)
    english_conversations = 0
    scanned_conversations = 0
    scanned_messages = 0

    for parquet_path in iter_parquet_files(args.lmsys_data_dir):
        pf = pq.ParquetFile(parquet_path)
        for batch in pf.iter_batches(
            batch_size=4000,
            columns=[
                "language",
                "redacted",
                "conversation",
                "openai_moderation",
            ],
        ):
            data = batch.to_pydict()
            rows = zip(
                data["language"],
                data["redacted"],
                data["conversation"],
                data["openai_moderation"],
            )
            for language, redacted, conversation, moderation in rows:
                scanned_conversations += 1
                if language != args.language:
                    skipped["non_target_language_conversation"] += 1
                    continue
                if redacted and not args.allow_redacted:
                    skipped["redacted_conversation"] += 1
                    continue

                english_conversations += 1
                conversation = conversation or []
                moderation = moderation or []

                for msg_index, msg in enumerate(conversation):
                    scanned_messages += 1
                    role = (msg or {}).get("role") or ""
                    raw_role_counts[role] += 1
                    if role not in roles:
                        skipped["role_not_selected"] += 1
                        continue

                    text = clean_text((msg or {}).get("content") or "")
                    if not text:
                        skipped["empty"] += 1
                        continue
                    if msg_index < len(moderation) and not is_safe_moderation(moderation[msg_index]):
                        skipped["flagged"] += 1
                        continue

                    n_words = word_len(text)
                    if n_words < args.min_words or n_words > args.max_words:
                        skipped["length_out_of_range"] += 1
                        continue
                    if not passes_format_filters(text):
                        skipped["format_filter"] += 1
                        continue

                    category = category_for_role(role)
                    dedup_key = text.lower()
                    if dedup_key in seen_texts[category]:
                        skipped["duplicate_within_category"] += 1
                        continue
                    seen_texts[category].add(dedup_key)

                    word_lengths[category].append(n_words)
                    add_reservoir(samples, candidate_counts, category, text, args.sample_size, rng)

                if args.max_conversations is not None and english_conversations >= args.max_conversations:
                    break
            if args.max_conversations is not None and english_conversations >= args.max_conversations:
                break
        if args.max_conversations is not None and english_conversations >= args.max_conversations:
            break

    payload = {category: samples.get(category, []) for category in sorted(samples)}
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)
        f.write("\n")

    def summarize_lengths(values: List[int]) -> Dict[str, float | int | None]:
        if not values:
            return {"count": 0, "mean": None, "min": None, "max": None}
        sorted_values = sorted(values)
        return {
            "count": len(values),
            "mean": round(sum(values) / len(values), 3),
            "min": sorted_values[0],
            "p50": sorted_values[len(sorted_values) // 2],
            "p90": sorted_values[int((len(sorted_values) - 1) * 0.9)],
            "max": sorted_values[-1],
        }

    metadata = {
        "source": "LMSYS-Chat-1M",
        "source_files": source_files,
        "seed": args.seed,
        "language": args.language,
        "roles": sorted(roles),
        "allow_redacted": args.allow_redacted,
        "min_words": args.min_words,
        "max_words": args.max_words,
        "sample_size_per_category": args.sample_size,
        "max_conversations": args.max_conversations,
        "scanned_conversations": scanned_conversations,
        "target_language_conversations_used": english_conversations,
        "scanned_messages_in_target_conversations": scanned_messages,
        "raw_role_counts_in_target_conversations": dict(raw_role_counts),
        "candidate_counts_after_dedup": dict(candidate_counts),
        "sample_counts": {category: len(items) for category, items in payload.items()},
        "word_length_stats": {
            category: summarize_lengths(values) for category, values in word_lengths.items()
        },
        "skipped": dict(skipped),
        "filters": {
            "message_moderation_flagged_required": False,
            "exclude_url": True,
            "exclude_code_like": True,
            "min_ascii_ratio": 0.90,
            "min_alpha_chars": 3,
            "deduplicate_case_insensitive_within_category": True,
        },
    }

    if args.meta_out:
        args.meta_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.meta_out, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=True, indent=2)
            f.write("\n")

    print(f"Saved noise templates to: {args.out_file}")
    if args.meta_out:
        print(f"Saved metadata to: {args.meta_out}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
