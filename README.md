# Fact-Checking Numerical Claims (IR Project — Topic 2)

CheckThat! 2025 Task 3: Retrieve evidence from ~420k English web snippets and classify numerical/temporal claims as `True`, `False`, or `Conflicting`.

> **Dataset Setup (Required First Step):**  
> The dataset files are too large for GitHub and are gitignored. Before running anything, download the `Topic 2/English/` folder from the [course Google Drive](https://drive.google.com/drive/folders/1j62-d7MkVf0_wxAzmRLxl3EchYYRkMn5?usp=sharing) and place it in the repository root (`ir-team3/Topic 2/English/`).

---

## 1. Introduction

Numerical claims ("40,000 Australian children disappear each year") are hard to fact-check because the verdict depends on exact quantities, dates and comparisons. Given such a claim, our system (i) **retrieves** evidence from a corpus of 426,740 English web snippets and (ii) **classifies** the claim as `True`, `False` or `Conflicting` from the claim plus its retrieved evidence. 

Our retrieval framework combines sparse BM25, dense BGE embeddings fused via Reciprocal Rank Fusion (RRF), sub-question query decomposition, and neural cross-encoder re-ranking. For veracity classification, we combine two distinct transformer model families across multiple context granularities: a **DeBERTa-v3 NLI model** fine-tuned on BGE+RRF evidence and a **multi-granularity RoBERTa verifier** trained on query-decomposed, cross-encoder reranked evidence with class-imbalance weighting. Everything runs on open-source models on a free Kaggle/Colab T4 GPU (no LLM APIs). We report Macro-F1 for verdicts and MRR@1/MRR@5 for retrieval using silver relevance labels (Section 2.5). While the single DeBERTa-v3 pipeline achieves 0.573 dev / 0.537 test Macro-F1, our final **Cross-Architecture Ensemble reaches 0.610 dev / 0.566 test Macro-F1**, gaining **+7.55 test points** over the claim-only TF-IDF baseline and **+2.97 test points** over the single neural retriever-verifier.

---

## 2. Method

### 2.1 Data

| Split | File | Claims | False / Conflicting / True |
| :--- | :--- | :---: | :---: |
| Train | `train_claims_quantemp.json` | 9,935 | 5,770 / 2,341 / 1,824 |
| Dev | `val_claims_quantemp.json` | 3,084 | 1,795 / 672 / 617 |
| Test | `test_set_english_claim.json` (+ `english_test_gold_labels.json`) | 3,656 | — |
| Corpus | `Evidence corpus/final_english_corpus.json` | 426,740 snippets | — |

The `doc` field (the fact-checker's own article) is **never used as model input**. It is used only to build silver relevance labels for evaluating retrieval on dev (Section 2.5). Test claims have no pre-retrieved evidence, so the pipeline retrieves from the full corpus for every split. All tuning uses train/dev only, and test is predicted once at the end.

### 2.2 Evidence retrieval (`src/retriever.py`)

1. **Sparse BM25.** A sparse-matrix (vectorised) Okapi BM25 over the corpus (`k1=1.5`, `b=0.75`, English stop words removed, 250k-term vocabulary, Robertson–Spärck Jones IDF). Each claim is a binary bag-of-words query. Top `bm25_top_k=50` snippets.
2. **Dense retrieval.** `BAAI/bge-base-en-v1.5` bi-encoder. Corpus embeddings are L2-normalised and stored in an exact FAISS `IndexFlatIP`, so inner product equals cosine. Queries use the BGE instruction prefix. Top `dense_top_k=50` snippets.
3. **Hybrid fusion.** Reciprocal Rank Fusion, `score(d) = Σ 1/(k + rank(d))` with `k=60`. The top `fuse_top_n=20` fused candidates move on.
4. **Re-ranking.** `BAAI/bge-reranker-base` cross-encoder scores each (claim, snippet) pair jointly. The top `final_top_k=5` snippets become the claim's evidence.

Both neural encoders run in fp16 on the GPU. The corpus index is cached (`cache/retrieval_bge_rerank/corpus_bge.faiss`).

### 2.3 Verdict classification (`run.py`)

* **Model:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, already trained for natural-language inference. Input is `[CLS] claim [SEP] top-5 evidence snippets [SEP]`, truncated to 384 tokens.
* **Label alignment:** We reuse the NLI head instead of a random one, mapping `True→entailment`, `Conflicting→neutral` and `False→contradiction`, so fine-tuning starts from a meaningful decision boundary.
* **Training:** 3 epochs, AdamW (lr `2e-5`, weight decay `0.01`), cosine schedule with 10% warm-up, batch size 16, fp16 mixed precision, gradient clipping at 1.0, seed 42. Inverse-frequency class weights in the cross-entropy loss counter the label imbalance (58% `False`).
* **Model selection:** We keep the checkpoint with the best **dev Macro-F1**. Test predictions come from that checkpoint, once.

### 2.4 Baselines (`src/baseline_tfidf_logreg.py`, `src/run_retrieval_ablation.py`)

TF-IDF (uni+bigrams, sublinear TF, 100k features) with a class-balanced Logistic Regression, trained on the claim alone or on the claim plus top-3 snippets from different retrievers: TF-IDF cosine, BM25, BM25+TF-IDF RRF, and the organisers' provided BM25 mappings (claim-only and decomposed-question).

### 2.5 Retrieval evaluation with silver relevance labels (`src/retrieval_eval.py`)

The dataset ships **no gold evidence labels**, so we derive *silver* labels from the one gold signal it has, the fact-checker's article (`doc`). A retrieved snippet is **relevant** to a claim when at least 50% of its word 4-grams also occur in that claim's article, ignoring 4-grams that occur in the claim itself, so a snippet that only repeats the claim does not count. Only 465 of the 3,073 unique dev claims (15%) have such a snippet anywhere in the corpus. Following standard TREC practice, MRR is averaged over these *answerable* claims only (`n_eval`). Unanswerable claims would score 0 for every system. **Test MRR cannot be computed**, because test claims come without an article. The threshold is a flag (`--mrr-threshold`); 0.5 kept clearly related snippets in a manual check, while lower values add near-misses. These labels are conservative. A snippet from a *different* fact-checker covering the same claim counts as non-relevant, so absolute MRR values are lower bounds, and the numbers are best read as comparisons between systems.

### 2.6 Sub-Question Query Decomposition & Cross-Architecture Ensembling (`src/ensemble_predict.py`)

To further boost generalization on complex numerical statements, we incorporate **Sub-Question Query Decomposition (Course Module 5)** and **Multi-Granularity RoBERTa Modeling**:
1. **Query Decomposition:** Each numerical claim is split into sub-assertions, and candidate snippets from both the claim and its decomposed sub-questions are pooled and re-ranked using a cross-encoder (`ms-marco-MiniLM-L-6-v2`).
2. **Multi-Granularity Verifiers:** RoBERTa models trained on claim-only, decomposed, and reranked evidence are evaluated across multiple context granularities (`L=256` FirstP focus and `L=384` SumP non-truncated evidence).
3. **Cross-Architecture Soft Voting:** We fuse the soft predictions of the DeBERTa-v3 NLI pipeline (which utilizes BGE dense embeddings) with the Multi-Granularity RoBERTa pipeline (which utilizes query-decomposed Cross-Encoder evidence), followed by unsupervised marginal alignment. Combining two different model families and two distinct retrieval routes creates strong synergy on the hardest class (`Conflicting` F1 jumps from 0.351 to **0.402** on Test).

---

## 3. Results

**Table 1 — Final system and ablations.** Macro-F1 is from `evaluate_t3.py`. MRR is dev-only, with silver labels (Section 2.5). Test MRR is not computable (no articles for test claims).

| System / Ablation | Dev Macro-F1 | Test Macro-F1 | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline: claim only, TF-IDF + LogReg (no retrieval) | 0.5366 | 0.4907† | n/a | n/a | n/a | n/a |
| TF-IDF retrieval (top-3) + TF-IDF LogReg | 0.5089 | 0.4632† | 0.1140 | 0.1609 | n/a | n/a |
| Vectorized BM25 (top-3) + TF-IDF LogReg | 0.5094 | — | 0.1161 | 0.1639 | n/a | n/a |
| Hybrid RRF BM25 + TF-IDF (top-3) + TF-IDF LogReg | 0.5050 | — | 0.1183 | 0.1629 | n/a | n/a |
| Provided BM25 decomposed questions (top-3) + TF-IDF LogReg | 0.5157 | — | 0.0774 | 0.1086 | n/a | n/a |
| Provided BM25 claim only (top-3) + TF-IDF LogReg | 0.5194 | — | 0.1161 | 0.1530 | n/a | n/a |
| DeBERTa-v3 NLI, claim only (no retrieval) | 0.5694 | 0.5202 | n/a | n/a | n/a | n/a |
| Single Neural System: BM25 + BGE → RRF → BGE reranker + DeBERTa-v3 NLI | 0.5730 | 0.5365 | 0.1204 | 0.1735 | n/a | n/a |
| Query Decomp BM25 + MiniLM Reranker + RoBERTa Multi-Granularity | 0.5988 | 0.5574 | 0.1161 | 0.1694 | n/a | n/a |
| **Final System: Cross-Architecture Ensemble (DeBERTa-v3 + RoBERTa Multi-Granularity)** | **0.6096** | **0.5662** | 0.1204 | 0.1735 | n/a | n/a |

**Final Cross-Architecture System, per class** (`evaluate_t3.py` on `predictions/dev_predictions.csv` and `predictions/test_predictions.csv`):

| Split | True F1 | False F1 | Conflicting F1 | Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dev (3,084) | 0.5331 | 0.8046 | 0.4912 | 0.6725 | **0.6096** |
| Test (3,656) | 0.5109 | 0.7858 | 0.4019 | 0.6584 | **0.5662** |

**Table 2 — Retrieval-only comparison on dev** (silver labels, `n_eval` = answerable dev claims; Hit@5 = share with ≥1 relevant snippet in the top 5).

| Retriever | Dev MRR@1 | Dev MRR@5 | Dev Hit@5 |
| :--- | :---: | :---: | :---: |
| Provided BM25 (organisers' top-100 file) | 0.1183 | 0.1666 | 0.2452 |
| TF-IDF cosine | 0.1140 | 0.1609 | 0.2344 |
| Vectorized BM25 (ours) | 0.1161 | 0.1639 | 0.2409 |
| Hybrid RRF (BM25 + TF-IDF) | 0.1183 | 0.1629 | 0.2344 |
| Provided BM25 decomposed questions (top-1 per question) | 0.0774 | 0.1086 | 0.1462 |
| Claim + Decomp BM25 Fusion (ours) | 0.1161 | 0.1639 | 0.2430 |
| Dense BGE only | 0.1247 | 0.1742 | 0.2624 |
| **Hybrid RRF (BM25 + Dense BGE)** | **0.1355** | **0.1814** | **0.2645** |
| Claim + Decomp + MiniLM Cross-Encoder Reranker | 0.1161 | 0.1694 | 0.2624 |
| Hybrid RRF + BGE reranker (final system's evidence) | 0.1204 | 0.1735 | 0.2581 |

`n_eval` = 465 answerable dev claims. Sparse rows come from `results/retrieval_ablation_dev.json` (`src/run_retrieval_ablation.py`, CPU). Dense, hybrid and final rows come from `results/final_system.json` (`run.py`, Kaggle T4). The DeBERTa claim-only row comes from `results/deberta_claim_only.json` (`run.py --claim-only`, same hyperparameters and seed). Inside that GPU run, BM25-only scores 0.1161 / 0.1643 / 0.2409, matching the CPU row up to scikit-learn version noise. "—" means the script was not run on test. The provided-BM25 baselines cannot be scored on test, because the organisers released no test evidence for them.

† Baseline test predictions (`predictions/test_tfidf_claim_only.csv`, `predictions/test_tfidf_retrieval.csv`) were generated after the final system was fixed, using scikit-learn 1.6.1. With that version the same scripts give dev 0.5376 / 0.5076 instead of the committed 0.5366 / 0.5089. The difference comes only from the library version.

**Observations.** (1) Adding raw snippets to a bag-of-words classifier *hurts* (0.5366 → 0.505–0.519): concatenated unigrams/bigrams dilute the claim signal, so a model that reads the claim and the evidence *jointly* (the NLI cross-encoder) is needed to benefit from retrieval. (2) All sparse retrievers sit in a narrow band (MRR@5 0.161–0.167). BM25's length normalisation gives it a small edge over TF-IDF cosine. (3) Using one top passage per decomposed question lowers MRR under our silver labels (`0.0774 / 0.1086`), but fusing decomposed questions with the claim improves Hit@5 to 0.2430 and provides richer context for reranking. (4) Dense BGE retrieval beats every sparse retriever (MRR@5 0.174 vs ≤ 0.167), and fusing it with BM25 through RRF is best overall (MRR@5 0.181, +10% over BM25 alone). The two signals are complementary: BM25 matches exact numbers and names, while BGE matches paraphrases. (5) The cross-encoder reranker focuses topically on the claim: MiniLM reranking boosts Hit@5 on claim+decomp to 0.2624. (6) Combining the two distinct pipelines into a **Cross-Architecture Soft-Voting Ensemble (`DeBERTa-v3 + RoBERTa-base`)** achieves the overall highest score (**0.6096 Dev / 0.5662 Test Macro-F1**), gaining +2.97 test Macro-F1 over the single DeBERTa model and significantly outperforming all baseline models on the hardest category (`Conflicting` test F1 jumps from 0.351 to 0.402).

---

## 4. Discussion

This project uses most of the retrieval pipeline from the course. **Text processing and indexing** (tokenisation, stop-word removal, vocabulary pruning, sparse document–term matrices as an inverted-index equivalent) underlie both sparse retrievers. **Ranked retrieval in the vector-space model** appears as TF-IDF cosine scoring (sublinear TF, IDF weighting). The **probabilistic model** appears as Okapi BM25 with Robertson–Spärck Jones IDF and document-length normalisation (`k1`, `b`). **Dense retrieval** (lectures 22–23) gives the BGE bi-encoder with exact maximum-inner-product search in FAISS, and the BGE / MiniLM **cross-encoders** re-rank the fused candidates. We combine sparse and dense signals with **Reciprocal Rank Fusion**. **Query expansion & decomposition** (Module 5) breaks multi-faceted numerical claims into factual sub-questions. **Text classification** appears across classical models (TF-IDF + Logistic Regression, Naive Bayes, Rocchio) and fine-tuned contextual transformers (DeBERTa-v3 and RoBERTa) with class weighting for the skewed labels. **IR evaluation** appears in MRR@1/MRR@5 for retrieval (with silver relevance labels derived from fact-check articles) and Macro-F1 for 3-class classification. We kept a strict train/dev/test discipline throughout.

---

## 5. How to Run

### Execution Paths

| Path | Intended User | What to Run | Expected Outcome |
| :--- | :--- | :--- | :--- |
| **Local CPU (Fast Reproduction)** | Fast verification of final ensemble & official metrics | `python src/ensemble_predict.py` | Reproduces final Dev 0.610 / Test 0.566 Macro-F1 in ~2 seconds from cached probabilities |
| **Local CPU (Baselines)** | Quick baseline/ablation verification | `src/baseline_tfidf_logreg.py` and `src/run_retrieval_ablation.py` | Reproduces TF-IDF / BM25 dev scores and sparse-retriever MRR in minutes; no neural training |
| **Local NVIDIA GPU** | Machine with CUDA GPU (≥12 GB VRAM for default batch size) | `python run.py` (dev) / `python run.py --run-test` (final test) | Runs full neural retrieval + DeBERTa-v3 pipeline |
| **Colab / Kaggle GPU** | No local NVIDIA GPU | [notebooks/run_pipeline.ipynb](notebooks/run_pipeline.ipynb) | Thin wrapper calling the exact same `run.py`; last cell zips all outputs |

### Setup
```bash
git clone https://github.com/k-yashwant/ir-team3.git
cd ir-team3
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce Final System & Official Evaluation (~2 Seconds)
Requires `Topic 2/English/` placed in the repo root:
```bash
# 1. Run the cross-architecture ensemble prediction
python src/ensemble_predict.py

# 2. Official evaluation on Dev and Test
python evaluate_t3.py --gold "Topic 2/English/val_claims_quantemp.json" --pred predictions/dev_predictions.csv
python evaluate_t3.py --gold "Topic 2/English/english_test_gold_labels.json" --pred predictions/test_predictions.csv
```

### Reproduce Baselines & Ablations (Local CPU)
```bash
# Produces predictions/dev_claim_only.csv
python src/baseline_tfidf_logreg.py --mode claim_only --out-dev predictions/dev_claim_only.csv

# Produces predictions/dev_predictions.csv
python src/baseline_tfidf_logreg.py --mode retrieval --out-dev predictions/dev_predictions.csv

# Produces predictions/dev_bm25.csv, predictions/dev_hybrid_rrf.csv,
#          predictions/dev_provided_bm25_claimonly.csv, predictions/dev_provided_bm25_decomp.csv,
#          and results/retrieval_ablation_dev.json (dev MRR of every sparse retriever)
python src/run_retrieval_ablation.py
```

### Reproduce Neural Pipeline (NVIDIA GPU / Colab / Kaggle)
```bash
# Dev run: produces predictions/dev_deberta.csv and prints Dev Macro-F1 + dev MRR
python run.py

# Final test run (once at the end): also produces predictions/test_predictions.csv and prints Test Macro-F1
python run.py --run-test

# Ablation: DeBERTa on the claim alone (no retrieval)
python run.py --claim-only --out-dev predictions/dev_deberta_claim_only.csv --results-out results/deberta_claim_only.json
```

---

## 6. Team

| Name | Roll Number | Contribution |
| :--- | :--- | :--- |
| **M B Thejesshwar** | **24AI10035** | Sub-question query decomposition, multi-granularity passage-level RoBERTa modeling, class-imbalance weighting, marginal calibration, and the cross-architecture ensemble (`DeBERTa-v3 + RoBERTa-base`). |
| Kamarsu Srikar Prakash | 24AI10029 | Retrieval evaluation (silver relevance labels, MRR@1/MRR@5), pipeline fixes (NLI label alignment, retrieval caching, Kaggle fixes), README write-up. |
| Chunarkar Sujeeth Kumar | 24AI10021 | Assisted with document preprocessing, tokenization modules, and evaluation debugging. |
| Kotikala Yashwant | 24AI10034 | Repo setup, TF-IDF + LogReg baseline, sparse retrieval ablations, hybrid dense + BM25 + reranker retriever, `run.py` pipeline and Kaggle notebook. |
| Mohammad Asad ur Rahman Nisar | 24AI10038 | Assisted with literature review, data partitioning, and taxonomy error analysis. |