# 🧭 LongMemEval Retriever Noise Bias

This repository contains the code used in our EMNLP 2026 study on **Prompt-Sensitive Noise Intrusion in Qwen3 Embeddings for Conversational Retrieval**. We systematically investigate how structured dialogue-style noise (greetings, system messages, templates, etc.) can intrude into top-ranked results, and how **lightweight query prompting** mitigates this effect.

<p align="center">
  <img src="assets/main_pic.png" alt="Prompt-sensitive noise intrusion in Qwen3-Embedding-4B" width="850">
</p>

---

## 🔎 Public Entry Points

The public entry points are intentionally small:

| Entry point | Purpose |
|---|---|
| `src/retrieval/run_retrieval_with_noise.py` | retrieval and noise injection. |
| `src/noise/build_lmsys_short_noise.py` | construct real-world short noise from LMSYS-Chat-1M. |
| `src/noise/analyze_noise_overlap.py` | sanity-check accidental overlap with LongMemEval queries/evidence. |
| `src/analysis/summarize_retrieval_logs.py` | aggregate retrieval logs into tables. |
| `src/visualization/ratio_curve_session/plot_ratio_curves.py` | generate the main ratio curves. |
| `scripts/` | shell wrappers for the main paper experiments. |

---

## 🛠️ Setup

Recommended environment: Python 3.11.14, PyTorch 2.6.0+cu124, CUDA 12.4. Full package versions are listed in `requirements.txt` and `docs/environment.md`.

```bash
pip install -r requirements.txt
```

Put LongMemEval-S at `data/longmemeval_s.json`, or set `DATA_FILE=/path/to/longmemeval_s.json` when running scripts. Please obtain LongMemEval-S from the official benchmark release. (see https://github.com/xiaowu0162/longmemeval)

Model paths default to HuggingFace model ids. For local checkpoints, set environment variables such as `QWEN3_EMBEDDING_4B_MODEL=/path/to/Qwen3-Embedding-4B`, `QWEN3_EMBEDDING_8B_MODEL=/path/to/Qwen3-Embedding-8B`, or the corresponding variables documented in `src/retrieval/run_retrieval_with_noise.py`.

LMSYS-Chat-1M is not bundled. To regenerate LMSYS short noise, place parquet shards under `data/external/LMSYS-CHAT-1M/data`, or set `LMSYS_DATA_DIR=/path/to/LMSYS-CHAT-1M/data`. Please obtain LMSYS-Chat-1M from its official dataset release. (see https://huggingface.co/datasets/OpenLeecher/lmsys_chat_1m_clean)

---

## 🚀 Reproduce Main Experiments

**🧪 Synthetic assistant-style noise with Qwen3-Embedding-4B:**

```bash
DATA_FILE=/path/to/longmemeval_s.json GPU=0 bash scripts/run_synthetic_noise_qwen3_4b.sh
```

**💬 LMSYS assistant/user short noise, using two GPUs:**

```bash
DATA_FILE=/path/to/longmemeval_s.json GPU_A=0 GPU_B=1 bash scripts/run_lmsys_short_qwen3_4b.sh
```

**📊 Aggregate results:**

```bash
bash scripts/summarize_results.sh
```

**🖼️ Generate figures:**

```bash
bash scripts/make_ratio_figure.sh
```

**⚡ End-to-end convenience wrapper:**

```bash
DATA_FILE=/path/to/longmemeval_s.json GPU_A=0 GPU_B=1 bash scripts/reproduce_main_results.sh
```

---

## 📦 Data Policy

- `data/noise/llm_template.json` contains the synthetic template pool.
- `data/noise/lmsys_english_short_noise.meta.json` records the LMSYS sampling recipe and statistics.
