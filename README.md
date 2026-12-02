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

### Setup
```bash
git clone https://github.com/k-yashwant/ir-team3.git
cd ir-team3
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Final System (Local GPU, Colab, or Kaggle)
`run.py` automatically detects `Topic 2/English/` (or `/kaggle/input`, `/content/drive`), or downloads the course dataset via `gdown` if missing, then runs hybrid retrieval (`BAAI/bge-base-en-v1.5` + FAISS + BM25 + RRF + `BAAI/bge-reranker-base`), trains/evaluates `DeBERTa-v3`, and scores with `evaluate_t3.py`.

```bash
# Develop & evaluate on dev (Macro-F1)
python run.py

# Final test run (generates predictions/test_predictions.csv and scores test set — run once at the end)
python run.py --run-test
```

Or run the same pipeline via [notebooks/run_pipeline.ipynb](notebooks/run_pipeline.ipynb) on Kaggle / Google Colab (**Accelerator:** GPU, **Internet:** On; no manual dataset upload needed).

Tunable hyperparameters (flags on `run.py`): `--rrf-k` (`60`), `--dense-top-k` (`50`), `--bm25-top-k` (`50`), `--fuse-top-n` (`20`), `--final-top-k` (`5`), `--epochs` (`3`), `--lr` (`2e-5`), `--batch-size` (`16`), `--max-length` (`384`), `--seed` (`42`).

### Baselines & Retrieval Ablations (Optional, Local CPU)
```bash
python src/baseline_tfidf_logreg.py --mode claim_only --out-dev predictions/dev_claim_only.csv
python src/baseline_tfidf_logreg.py --mode retrieval --out-dev predictions/dev_predictions.csv
python src/run_retrieval_ablation.py
```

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
