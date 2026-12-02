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
- **TF-IDF + Logistic Regression Baseline** implemented in `src/baseline_tfidf_logreg.py` and verified with `evaluate_t3.py`:

| Baseline Variant | Dev Macro-F1 | `True` F1 | `False` F1 | `Conflicting` F1 | Output CSV |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Claim-only TF-IDF + LogReg | **0.5366** | 0.4344 | 0.7556 | 0.4197 | `predictions/dev_claim_only.csv` |
| TF-IDF Retrieval (top-3) + TF-IDF LogReg | **0.5089** | 0.3819 | 0.7478 | 0.3970 | `predictions/dev_predictions.csv` |

*(Bag-of-words TF-IDF drops slightly with raw snippets concatenated because extra unigrams/bigrams dilute the claim signal—a neural cross-encoder/NLI classifier will be able to compare claims against evidence directly.)*

---

## 4. Quick Start
```bash
git clone https://github.com/k-yashwant/ir-team3.git
cd ir-team3
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run baselines
python src/baseline_tfidf_logreg.py --mode claim_only --out-dev predictions/dev_claim_only.csv
python src/baseline_tfidf_logreg.py --mode retrieval --out-dev predictions/dev_predictions.csv

# Score on dev
python evaluate_t3.py --gold "Topic 2/English/val_claims_quantemp.json" --pred predictions/dev_predictions.csv
```

---

## 5. Next Steps (What We Need to Build)
1. **Retrieval Upgrade + MRR@1 / MRR@5 evaluation**:
   - Test BM25 (`bm25s` / `rank_bm25`), Dense retrieval (e.g. `BAAI/bge-base-en-v1.5` + `faiss`), and **Hybrid (BM25 + Dense via RRF)**.
   - Add a **Cross-Encoder reranker** (e.g. `BAAI/bge-reranker-base`) on top-$N$ candidates (`N=50 -> K=3/5`).
   - Test **decomposed sub-questions** (`test_english_final_claim_question_mapping.json`) as an ablation.
2. **Classifier Upgrade**:
   - Fine-tune an NLI/encoder model (e.g. `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` or `microsoft/deberta-v3-base`) on `(claim, top-k evidence) -> {True, False, Conflicting}`.
   - Handle class imbalance (class weights / focal loss) and tune prediction thresholds on dev for **Macro-F1**.
   - Include a fallback for claims with no retrieved evidence.
3. **Ablations & Final Report (`README.md`)**:
   - Log Dev/Test Macro-F1, MRR@1, and MRR@5 for each ablation in `README.md`.
   - Run test predictions once at the end (`predictions/test_predictions.csv`), fill in Sections 1–6 of `README.md`, and remove this `CATCHUP.md`.
