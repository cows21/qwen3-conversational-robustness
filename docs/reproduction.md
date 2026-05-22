# Reproduction Notes

Required external inputs:

- LongMemEval-S JSON file.
- HuggingFace/local checkpoints for the retriever models.
- Optional: LMSYS-Chat-1M parquet shards to regenerate real-world short noise.

Main commands:

```bash
DATA_FILE=/path/to/longmemeval_s.json GPU=0 bash scripts/run_synthetic_noise_qwen3_4b.sh
DATA_FILE=/path/to/longmemeval_s.json GPU_A=0 GPU_B=1 bash scripts/run_lmsys_short_qwen3_4b.sh
bash scripts/summarize_results.sh
bash scripts/make_ratio_figure.sh
```

Generated files are written to `outputs/retrieval/`, `outputs/tables/`, `outputs/figures/`, and `outputs/diagnostics/`.
