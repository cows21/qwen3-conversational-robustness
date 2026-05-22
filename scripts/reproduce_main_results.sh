#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_FILE:?Please set DATA_FILE to LongMemEval-S JSON, e.g. /path/to/longmemeval_s.json}"

if [[ ! -f "$ROOT_DIR/data/noise/lmsys_english_short_noise.json" ]]; then
  : "${LMSYS_DATA_DIR:?LMSYS noise file is absent. Set LMSYS_DATA_DIR or run scripts/build_lmsys_short_noise.sh first.}"
  LMSYS_DATA_DIR="$LMSYS_DATA_DIR" bash "$ROOT_DIR/scripts/build_lmsys_short_noise.sh"
fi

DATA_FILE="$DATA_FILE" bash "$ROOT_DIR/scripts/run_synthetic_noise_qwen3_4b.sh"
DATA_FILE="$DATA_FILE" bash "$ROOT_DIR/scripts/run_lmsys_short_qwen3_4b.sh"
bash "$ROOT_DIR/scripts/summarize_results.sh"
bash "$ROOT_DIR/scripts/make_ratio_figure.sh"
