#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_CSV="${INPUT_CSV:-$ROOT_DIR/outputs/tables/retrieval_summary.csv}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/outputs/figures}"

cd "$ROOT_DIR"
python -m src.visualization.ratio_curve_session.plot_ratio_curves \
  --input_csv "$INPUT_CSV" \
  --output_dir "$OUT_DIR" \
  --granularity session \
  --metrics ndcg_any@5 recall_any@5 recall_all@5 noise_in_top@5 noise_highest_rank@5 \
  --figsize 4 5 \
  --font_scale 1.7 \
  --legend_side right \
  --layout 1x4 \
  --use_big_titles \
  --output_format png
