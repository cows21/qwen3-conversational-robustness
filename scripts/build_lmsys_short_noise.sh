#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LMSYS_DATA_DIR="${LMSYS_DATA_DIR:-$ROOT_DIR/data/external/LMSYS-CHAT-1M/data}"
OUT_FILE="${OUT_FILE:-$ROOT_DIR/data/noise/lmsys_english_short_noise.json}"
META_FILE="${META_FILE:-$ROOT_DIR/data/noise/lmsys_english_short_noise.meta.json}"

cd "$ROOT_DIR"
python -m src.noise.build_lmsys_short_noise \
  --lmsys_data_dir "$LMSYS_DATA_DIR" \
  --out_file "$OUT_FILE" \
  --meta_out "$META_FILE" \
  --language English \
  --roles assistant user \
  --min_words 3 \
  --max_words 12 \
  --sample_size 1000 \
  --seed 42
