# Environment

The experiments were organized with the following software environment:

| Component | Version |
|---|---:|
| Python | 3.11.14 |
| PyTorch | 2.6.0+cu124 |
| CUDA runtime reported by PyTorch | 12.4 |
| numpy | 2.2.6 |
| pandas | 2.3.3 |
| tqdm | 4.67.1 |
| scikit-learn | 1.8.0 |
| scipy | 1.16.3 |
| matplotlib | 3.10.9 |
| pyarrow | 22.0.0 |
| rank-bm25 | 0.2.2 |
| sentence-transformers | 5.1.2 |
| transformers | 4.51.3 |
| openai | 2.9.0 |

Install with:

```bash
pip install -r requirements.txt
```

For systems with a different CUDA driver/runtime, install the matching PyTorch wheel from the official PyTorch index and then install the remaining packages from `requirements.txt`.
