# Fact-Checking Numerical Claims (IR Project — Topic 2)

CheckThat! 2025 Task 3: Retrieve evidence from ~420k English web snippets and classify numerical/temporal claims as `True`, `False`, or `Conflicting`.

> **Dataset Setup (Required First Step):**  
> The dataset files are too large for GitHub and are gitignored. Before running anything, download the `Topic 2/English/` folder from the [course Google Drive](https://drive.google.com/drive/folders/1j62-d7MkVf0_wxAzmRLxl3EchYYRkMn5?usp=sharing) and place it in the repository root (`ir-team3/Topic 2/English/`).

---

## 1. Introduction

<!-- Short paragraph on the task and what your system does. -->

## 2. Method

<!-- Step-by-step description of your system, models, retrieval settings, and hyperparameters. -->

## 3. Results

<!-- Table with MRR@1, MRR@5, and Macro-F1 on dev and test, for your final system and ablations. -->

| System / Ablation | Dev Macro-F1 | Test Macro-F1 | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Claim-only TF-IDF + LogReg) | 0.5366 | - | - | - | - | - |
| Baseline (TF-IDF Retrieval top-3 + TF-IDF LogReg) | 0.5089 | - | - | - | - | - |
| Vectorized BM25 (top-3 + TF-IDF LogReg) | 0.5094 | - | - | - | - | - |
| Hybrid RRF (BM25 + TF-IDF top-3 + TF-IDF LogReg) | 0.5050 | - | - | - | - | - |
| Provided BM25 Decomposed (top-3 + TF-IDF LogReg) | 0.5157 | - | - | - | - | - |
| Provided BM25 Claim-Only (top-3 + TF-IDF LogReg) | 0.5194 | - | - | - | - | - |
| Final System | - | - | - | - | - | - |

## 4. Discussion

<!-- One paragraph describing which parts of the course you used in this project and how. -->

## 5. How to Run

### Execution Paths

| Path | Intended User | What to Run | Expected Outcome |
| :--- | :--- | :--- | :--- |
| **Local CPU** | Quick baseline/ablation verification | `src/baseline_tfidf_logreg.py` and `src/run_retrieval_ablation.py` | Reproduces TF-IDF / BM25 dev scores in minutes; no neural training |
| **Local NVIDIA GPU** | Machine with CUDA GPU | `python run.py` (dev) / `python run.py --run-test` (final test) | Runs full neural retrieval + DeBERTa-v3 pipeline |
| **Colab / Kaggle GPU** | No local NVIDIA GPU | [notebooks/run_pipeline.ipynb](notebooks/run_pipeline.ipynb) | Thin wrapper calling the exact same `run.py` |

### Environment & Hardware Notes
- **Python & PyTorch CUDA:** Local CPU baselines were verified on Python 3.14.7; for the GPU pipeline, use Python 3.10–3.12 (standard on Colab/Kaggle) with CUDA-enabled PyTorch (if default `pip install -r requirements.txt` installs CPU-only `torch` on a CUDA machine, install the CUDA build from PyTorch's instructions first).
- **CUDA vs. CPU/MPS:** `run.py` selects `cuda` or `cpu` (not Apple Silicon MPS), so a Mac will fall back to CPU, where the first neural run over 426,740 snippets is impractically slow.
- **Why `faiss-cpu`:** `faiss-cpu` runs vector index search on CPU while BGE encoding, Cross-Encoder reranking, and DeBERTa fine-tuning run on the NVIDIA GPU.
- **Caching & First Run:** The first neural run downloads HuggingFace model weights and builds `cache/retrieval_bge_rerank/corpus_bge.faiss`; later runs reuse the cached index (pass `--skip-retrieval` to also reuse cached retrieved passages).

### Setup
```bash
git clone https://github.com/k-yashwant/ir-team3.git
cd ir-team3
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce Baselines & Ablations (Local CPU)
Requires `Topic 2/English/` placed in the repo root:
```bash
# Produces predictions/dev_claim_only.csv
python src/baseline_tfidf_logreg.py --mode claim_only --out-dev predictions/dev_claim_only.csv

# Produces predictions/dev_predictions.csv
python src/baseline_tfidf_logreg.py --mode retrieval --out-dev predictions/dev_predictions.csv

# Produces predictions/dev_bm25.csv, predictions/dev_hybrid_rrf.csv,
#          predictions/dev_provided_bm25_claimonly.csv, predictions/dev_provided_bm25_decomp.csv
python src/run_retrieval_ablation.py
```

### Reproduce Final System (NVIDIA GPU / Colab / Kaggle)
`run.py` auto-detects `Topic 2/English/`, `/kaggle/input`, or `/content/drive` (or downloads via `gdown` if missing), runs hybrid retrieval + reranking, fine-tunes `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, and calls `evaluate_t3.py`.

```bash
# Dev run: produces predictions/dev_deberta.csv and prints Dev Macro-F1
python run.py

# Final test run (once at the end): also produces predictions/test_predictions.csv and prints Test Macro-F1
python run.py --run-test
```

On **Kaggle or Colab**, open [notebooks/run_pipeline.ipynb](notebooks/run_pipeline.ipynb) with **Accelerator: GPU** and **Internet: On**. Its `RUN_TEST` variable (`False` by default) directly toggles `--run-test` on `run.py`.

Tunable hyperparameters (`run.py` flags): `--rrf-k` (`60`), `--dense-top-k` (`50`), `--bm25-top-k` (`50`), `--fuse-top-n` (`20`), `--final-top-k` (`5`), `--epochs` (`3`), `--lr` (`2e-5`), `--batch-size` (`16`), `--max-length` (`384`), `--seed` (`42`).

### Standalone Evaluation
```bash
python evaluate_t3.py --gold "Topic 2/English/val_claims_quantemp.json" --pred predictions/dev_deberta.csv
python evaluate_t3.py --gold "Topic 2/English/english_test_gold_labels.json" --pred predictions/test_predictions.csv
```

## 6. Team

| Name | Roll Number | Contribution |
| :--- | :--- | :--- |
| Member 1 | - | - |
| Member 2 | - | - |
| Member 3 | - | - |
| Member 4 | - | - |
| Member 5 | - | - |
