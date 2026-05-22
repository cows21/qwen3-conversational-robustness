#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_FILE="${DATA_FILE:-$ROOT_DIR/data/longmemeval_s.json}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/outputs/retrieval/lmsys_short_qwen3_4b}"
NOISE_FILE="${NOISE_FILE:-$ROOT_DIR/data/noise/lmsys_english_short_noise.json}"
MODEL="${MODEL:-flat-qwen3-4b}"
RATIO="${RATIO:-0.05}"
GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-1}"

mkdir -p "$OUT_DIR"
cd "$ROOT_DIR"

run_one() {
  local gpu="$1"
  local category="$2"
  local prompt_flag="$3"
  local prompt_name="$4"
  local extra_args=()
  if [[ "$prompt_flag" == "with_prompt" ]]; then
    extra_args+=(--use_query_prompt)
  fi
  CUDA_VISIBLE_DEVICES="$gpu" python -m src.retrieval.run_retrieval_with_noise \
    --in_file "$DATA_FILE" \
    --out_dir "$OUT_DIR" \
    --outfile_prefix "lmsys_short_${MODEL}_r${RATIO}_${category}_${prompt_name}" \
    --retriever "$MODEL" \
    --granularity session \
    "${extra_args[@]}" \
    --noise_template_file "$NOISE_FILE" \
    --noise_categories "lmsys_${category}_short_random" \
    --noise_ratio "$RATIO" \
    --noise_strategy random \
    --noise_seed 42 \
    --output_mode lite
}

run_one "$GPU_A" assistant no_prompt no_prompt &
pid1=$!
run_one "$GPU_B" user no_prompt no_prompt &
pid2=$!
wait "$pid1" "$pid2"

run_one "$GPU_A" assistant with_prompt with_prompt &
pid3=$!
run_one "$GPU_B" user with_prompt with_prompt &
pid4=$!
wait "$pid3" "$pid4"
