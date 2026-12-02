# Team Catch-Up Guide (Temporary)

> Delete this file before final submission — everything final belongs in `README.md`.

---

## 1. What We Are Building (Project Target)
**CheckThat! 2025 Task 3 — Fact-Checking Numerical Claims** (`[IR Project] Topic 2.pdf`):
- **Input**: A numerical/temporal claim (e.g., *"40,000 australian children disappear each year..."*).
- **Step 1 (Retrieval)**: Retrieve relevant evidence snippets from **426,740** English web snippets (`Topic 2/English/Evidence corpus/final_english_corpus.json`).
- **Step 2 (Classification)**: Predict one verdict: `True`, `False`, or `Conflicting`.
- **Primary Metric**: **Macro-F1** across all three classes (`evaluate_t3.py`), plus **MRR@1** and **MRR@5** for retrieval in the `README.md` results table.

### Hard Rules
- **No LLM APIs** (only open-source models runnable on free Colab/Kaggle).
- **Never use the `doc` field** in train/dev as evidence (it is the fact-checker's own article containing the answer).
- **Develop & tune on train/dev only**; run test predictions (`test_set_english_claim.json`) **once at the end**.
- Everything is graded from **`README.md` + reproducible code** in this repo (no separate report).

---

## 2. Dataset Layout & Gotchas (`Topic 2/English/`)
Download `Topic 2/English/` from the course Google Drive and place it at `ir-team3/Topic 2/English/` (gitignored).

| File / Folder | Rows | Purpose |
| :--- | :---: | :--- |
| `train_claims_quantemp.json` | 9,935 | Training (`False`: 5,770, `Conflicting`: 2,341, `True`: 1,824) |
| `val_claims_quantemp.json` | 3,084 | **Dev / Validation** (`False`: 1,795, `Conflicting`: 672, `True`: 617) |
| `test_set_english_claim.json` | 3,656 | Final test claims (**no pre-retrieved evidence**) |
| `english_test_gold_labels.json` | 3,656 | Final test scoring only |
| `Evidence corpus/final_english_corpus.json` | 426,740 | Full snippet corpus (`doc_id -> text`) |
| `claim_to_bm25_evidence_mapping/` | train + dev | Up to 3 BM25 passages per claim (texts only, no scores/IDs) |
| `bm25_evidence/val_claim_only_evidence_final.json` | dev only | Top 100 BM25 passages per dev claim **with `doc_id` and `scores`** |
| `decomposed_questions_with_mapped_bm25_evidence/` | train, dev, test | Sub-questions per claim (with top BM25 passage for train/dev; **questions only** for test) |

### Important Gotchas
1. **"dev" = "val"**: `val_claims_quantemp.json` is the dev set.
2. **Label name mismatch**: Evidence files call the third class `"Half True/False"`, while claim files call it `"Conflicting"`. (`evaluate_t3.py` normalizes both.)
3. **Row order mismatch**: `val_claimonly_evidence_question_mapping.json` and `val_claim_only_evidence_final.json` are **not** in the same order as `val_claims_quantemp.json`. Always join by `claim` text, never by row index.
4. **No test evidence**: Because `test_set_english_claim.json` has no pre-retrieved evidence, our final pipeline must run retrieval over `Evidence corpus/` itself.

---

## 3. What's Done So Far
- Repo structure, `.gitignore`, `requirements.txt`, `evaluate_t3.py`, and `README.md` are set up.
- **TF-IDF + Logistic Regression Baseline** (`src/baseline_tfidf_logreg.py`) & **Local Retrieval Ablations** (`src/retriever.py`, `src/run_retrieval_ablation.py`) evaluated on dev (`3,084` claims, seeded with `random_state=42`):

| Variant (all using TF-IDF + LogReg classifier) | Dev Macro-F1 | Output CSV |
| :--- | :---: | :--- |
| Claim-only (no retrieval) | **0.5366** | `predictions/dev_claim_only.csv` |
| Provided BM25 Claim-Only (top-3, verified via `evaluate_t3.py`) | **0.5194** | `predictions/dev_provided_bm25_claimonly.csv` |
| Provided BM25 Decomposed-Questions (top-3) | **0.5157** | `predictions/dev_provided_bm25_decomp.csv` |
| Vectorized BM25 (top-3, `k1=1.5, b=0.75`) | **0.5094** | `predictions/dev_bm25.csv` |
| TF-IDF Retrieval (top-3) | **0.5089** | `predictions/dev_predictions.csv` |
| Hybrid RRF (BM25 + TF-IDF, top-3, `k=60`) | **0.5050** | `predictions/dev_hybrid_rrf.csv` |

*(Bag-of-words TF-IDF drops slightly with raw snippets concatenated because extra unigrams/bigrams dilute the claim signal—a neural cross-encoder/NLI classifier will be able to compare claims against evidence directly.)*
- **Kaggle GPU Dense + Reranker Retriever** (`src/kaggle_retrieve.py`): Implemented `BAAI/bge-base-en-v1.5` + FAISS `IndexFlatIP` + `VectorizedBM25` + RRF + `BAAI/bge-reranker-base`, with tunable hyperparameters (`--rrf-k`, `--dense-top-k`, `--bm25-top-k`, `--fuse-top-n`, `--final-top-k`) and `--seed 42` for reproducibility.
- **Kaggle GPU DeBERTa-v3 Classifier** (`src/kaggle_classify.py`): Implemented `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` fine-tuning on `(claim, top-k evidence)` with inverse-frequency class weights, fp16 mixed precision, cosine LR warmup, `--seed 42`, best-Dev Macro-F1 checkpointing (`checkpoints/deberta_v3`), and `--run-test` support.
- **End-to-End Kaggle/Colab Runner** (`notebooks/run_pipeline.py` synced to `notebooks/run_pipeline.ipynb` via `jupytext`): Auto-clones branch `four`, installs GPU dependencies, auto-detects `Topic 2/English` or `/kaggle/input/...`, runs `kaggle_retrieve.py` -> `kaggle_classify.py` -> `evaluate_t3.py` on dev (`RUN_TEST = False` by default).

---

## 4. Quick Start
```bash
git clone https://github.com/k-yashwant/ir-team3.git
cd ir-team3
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run baselines & local retrieval ablations
python src/baseline_tfidf_logreg.py --mode claim_only --out-dev predictions/dev_claim_only.csv
python src/baseline_tfidf_logreg.py --mode retrieval --out-dev predictions/dev_predictions.csv
python src/run_retrieval_ablation.py

# Run Dense + Hybrid RRF + Cross-Encoder reranking + DeBERTa-v3 on Kaggle GPU
pip install -q sentence-transformers faiss-cpu transformers accelerate
python src/kaggle_retrieve.py --data-dir "Topic 2/English" --out-dir cache/retrieval_bge_rerank --rrf-k 60 --fuse-top-n 20 --final-top-k 5 --seed 42
python src/kaggle_classify.py --data-dir "Topic 2/English" --retrieval-dir cache/retrieval_bge_rerank --out-dev predictions/dev_deberta.csv --seed 42

# Or import notebooks/run_pipeline.ipynb on Kaggle with:
#   1. Accelerator: GPU T4 x2 or GPU P100
#   2. Internet: On (for git clone, pip install, and HuggingFace model downloads)
#   3. Input Data: Topic 2/English dataset attached in Kaggle Input panel

# Score on dev
python evaluate_t3.py --gold "Topic 2/English/val_claims_quantemp.json" --pred predictions/dev_deberta.csv
```

---

## 5. Next Steps
1. **Push & Run on Kaggle GPU**:
   - Commit and push branch `four`, import `notebooks/run_pipeline.ipynb` into Kaggle, manually enable **GPU**, **Internet On**, and attach the `Topic 2/English` dataset, then run with `RUN_TEST = False`.
2. **Dev Tuning & Ablations**:
   - Record Dev Macro-F1 for `DeBERTa-v3` and tune hyperparameters (`--final-top-k`, `--epochs`, `--lr`, class weights / prediction thresholds) on dev if needed.
3. **Final Test Run & Report (`README.md`)**:
   - Set `RUN_TEST = True` once at the end to generate `predictions/test_predictions.csv` and score with `evaluate_t3.py` against `english_test_gold_labels.json`.
   - Fill in Sections 1–6 of `README.md` (with Dev/Test results, method, and team contributions) and delete this `CATCHUP.md`.
