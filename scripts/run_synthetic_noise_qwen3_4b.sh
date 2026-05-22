#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_FILE="${DATA_FILE:-$ROOT_DIR/data/longmemeval_s.json}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/outputs/retrieval/synthetic_qwen3_4b}"
NOISE_FILE="${NOISE_FILE:-$ROOT_DIR/data/noise/llm_template.json}"
CATEGORY="${CATEGORY:-exp_group_A_assistant_style}"
MODEL="${MODEL:-flat-qwen3-4b}"
RATIO="${RATIO:-0.05}"
GPU="${GPU:-0}"

mkdir -p "$OUT_DIR"
cd "$ROOT_DIR"

CUDA_VISIBLE_DEVICES="$GPU" python -m src.retrieval.run_retrieval_with_noise \
  --in_file "$DATA_FILE" \
  --out_dir "$OUT_DIR" \
  --outfile_prefix "synthetic_${MODEL}_r${RATIO}_no_prompt" \
  --retriever "$MODEL" \
  --granularity session \
  --noise_template_file "$NOISE_FILE" \
  --noise_categories "$CATEGORY" \
  --noise_ratio "$RATIO" \
  --noise_strategy random \
  --noise_seed 42 \
  --output_mode lite

CUDA_VISIBLE_DEVICES="$GPU" python -m src.retrieval.run_retrieval_with_noise \
  --in_file "$DATA_FILE" \
  --out_dir "$OUT_DIR" \
  --outfile_prefix "synthetic_${MODEL}_r${RATIO}_with_prompt" \
  --retriever "$MODEL" \
  --granularity session \
  --use_query_prompt \
  --noise_template_file "$NOISE_FILE" \
  --noise_categories "$CATEGORY" \
  --noise_ratio "$RATIO" \
  --noise_strategy random \
  --noise_seed 42 \
  --output_mode lite
