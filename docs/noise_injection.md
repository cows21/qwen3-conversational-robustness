# Noise Injection Protocol

At session granularity, each original document is one LongMemEval conversation session, represented by concatenating user utterances in that session. Each injected noise string is a standalone retrievable document, not a prefix/suffix appended to an existing document.

For query `q`, the original corpus is `C_q`. Following the paper, `eta` denotes the target noise concentration in the final corpus, `eta = |D_noise| / (|D_orig| + |D_noise|)`. We therefore inject the nearest integer count:

```text
n_q = max(1, round(eta * |C_q| / (1 - eta)))
```

For the main session-level LongMemEval-S setting with `eta=0.05`:

| Subset | #queries | Original docs | Avg original docs/query | Injected noise docs | Avg noise/query |
|---|---:|---:|---:|---:|---:|
| all LongMemEval-S | 500 | 25,112 | 50.22 | 1,367 | 2.73 |
| effective eval subset | 419 | 20,963 | 50.03 | 1,139 | 2.72 |

Because document counts are integers, the realized session-level concentration is approximate; with nearest-integer rounding it is 5.16% on all LongMemEval-S queries and 5.15% on the effective evaluation subset when `eta=5%`.

Noise strings are selected from a category-specific pool. Within each query corpus, we sample without replacement if `n_q <= pool_size`; otherwise, we sample with replacement. The same template may appear in different query corpora because each query corpus is built independently. Noise ids use the form `NOISE_{question_id}_{i}`, and noise documents are randomly interleaved into the corpus with a fixed seed.

Gold labels are not recomputed after injection. All injected documents are assigned non-gold ids and treated as irrelevant by construction. Original LongMemEval gold documents are unchanged.

Overlap sanity check:

| Noise pool | Exact match with query | Exact match with gold evidence | Max Jaccard with query | Max Jaccard with gold evidence | % noise Jaccard >= 0.3 to query | % noise Jaccard >= 0.3 to gold |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic assistant-style | 0 | 0 | 0.143 | 0.100 | 0.0% | 0.0% |
| LMSYS assistant short | 0 | 0 | 0.400 | 0.250 | 0.8% | 0.0% |
| LMSYS user short | 0 | 0 | 0.333 | 0.250 | 0.7% | 0.0% |

Recompute overlap:

```bash
python -m src.noise.analyze_noise_overlap \
  --longmemeval_file /path/to/longmemeval_s.json \
  --noise_file data/noise/llm_template.json \
  --noise_categories exp_group_A_assistant_style \
  --out_file outputs/diagnostics/synthetic_overlap.json
```
