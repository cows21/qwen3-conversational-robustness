#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/outputs/retrieval}"
OUT_CSV="${OUT_CSV:-$ROOT_DIR/outputs/tables/retrieval_summary.csv}"

cd "$ROOT_DIR"
python -m src.analysis.summarize_retrieval_logs \
  --log_dir "$LOG_DIR" \
  --out_csv "$OUT_CSV" \
  --granularity session
