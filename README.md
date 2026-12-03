# Fact-Checking Numerical Claims (IR Project — Topic 2)

CheckThat! 2025 Task 3: Retrieve evidence from ~420k English web snippets and classify numerical/temporal claims as `True`, `False`, or `Conflicting`.

> **Dataset Setup (Required First Step):**  
> The dataset files are too large for GitHub and are gitignored. Before running anything, download the `Topic 2/English/` folder from the [course Google Drive](https://drive.google.com/drive/folders/1j62-d7MkVf0_wxAzmRLxl3EchYYRkMn5?usp=sharing) and place it in the repository root (`ir-team3/Topic 2/English/`).

---

## 1. Introduction

Numerical claims ("40,000 Australian children disappear each year") are hard to fact-check because the verdict depends on exact quantities, dates and comparisons. Given such a claim, our system (i) **retrieves** evidence from a corpus of 426,740 English web snippets and (ii) **classifies** the claim as `True`, `False` or `Conflicting` from the claim plus its retrieved evidence. Retrieval is a hybrid of sparse BM25 and dense BGE embeddings, fused with Reciprocal Rank Fusion (RRF) and re-ranked by a cross-encoder. The verdict comes from a DeBERTa-v3 NLI model fine-tuned on the training claims. Everything runs on open-source models on a free Kaggle/Colab T4 GPU (no LLM APIs). We report Macro-F1 for verdicts and MRR@1/MRR@5 for retrieval, using automatically built relevance labels (Section 2.5). The final system reaches **0.573 dev / 0.537 test Macro-F1**, which is +4.6 test points over a claim-only TF-IDF + Logistic Regression baseline and +1.6 over the same DeBERTa model without retrieved evidence.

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

## 3. Results

**Table 1 — Final system and ablations.** Macro-F1 is from `evaluate_t3.py`. MRR is dev-only, with silver labels (Section 2.5). Test MRR is not computable (no articles for test claims).

| System / Ablation | Dev Macro-F1 | Test Macro-F1 | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline: claim only, TF-IDF + LogReg (no retrieval) | 0.5366 | 0.4907† | n/a | n/a | n/a | n/a |
| TF-IDF retrieval (top-3) + TF-IDF LogReg | 0.5089 | 0.4632† | 0.1140 | 0.1609 | n/a | n/a |
| Vectorized BM25 (top-3) + TF-IDF LogReg | 0.5094 | – | 0.1161 | 0.1639 | n/a | n/a |
| Hybrid RRF BM25 + TF-IDF (top-3) + TF-IDF LogReg | 0.5050 | – | 0.1183 | 0.1629 | n/a | n/a |
| Provided BM25 decomposed questions (top-3) + TF-IDF LogReg | 0.5157 | – | 0.0774 | 0.1086 | n/a | n/a |
| Provided BM25 claim only (top-3) + TF-IDF LogReg | 0.5194 | – | 0.1161 | 0.1530 | n/a | n/a |
| DeBERTa-v3 NLI, claim only (no retrieval) | 0.5694 | 0.5202 | n/a | n/a | n/a | n/a |
| **Final: BM25 + BGE → RRF → BGE reranker (top-5) + DeBERTa-v3 NLI** | **0.5730** | **0.5365** | 0.1204 | 0.1735 | n/a | n/a |

**Final system, per class** (`evaluate_t3.py`; best checkpoint = epoch 2 of 3):

| Split | True F1 | False F1 | Conflicting F1 | Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dev (3,084) | 0.5239 | 0.7686 | 0.4264 | 0.6297 | 0.5730 |
| Test (3,656) | 0.5003 | 0.7583 | 0.3507 | 0.6231 | 0.5365 |

**Table 2 — Retrieval-only comparison on dev** (silver labels, `n_eval` = answerable dev claims; Hit@5 = share with ≥1 relevant snippet in the top 5).

| Retriever | Dev MRR@1 | Dev MRR@5 | Dev Hit@5 |
| :--- | :---: | :---: | :---: |
| Provided BM25 (organisers' top-100 file) | 0.1183 | 0.1666 | 0.2452 |
| TF-IDF cosine | 0.1140 | 0.1609 | 0.2344 |
| Vectorized BM25 (ours) | 0.1161 | 0.1639 | 0.2409 |
| Hybrid RRF (BM25 + TF-IDF) | 0.1183 | 0.1629 | 0.2344 |
| Provided BM25 decomposed questions (top-1 per question) | 0.0774 | 0.1086 | 0.1462 |
| Dense BGE only | 0.1247 | 0.1742 | 0.2624 |
| **Hybrid RRF (BM25 + Dense BGE)** | **0.1355** | **0.1814** | **0.2645** |
| Hybrid RRF + BGE reranker (final system's evidence) | 0.1204 | 0.1735 | 0.2581 |

`n_eval` = 465 answerable dev claims. Sparse rows come from `results/retrieval_ablation_dev.json` (`src/run_retrieval_ablation.py`, CPU). Dense, hybrid and final rows come from `results/final_system.json` (`run.py`, Kaggle T4). The DeBERTa claim-only row comes from `results/deberta_claim_only.json` (`run.py --claim-only`, same hyperparameters and seed). Inside that GPU run, BM25-only scores 0.1161 / 0.1643 / 0.2409, matching the CPU row up to scikit-learn version noise. "–" means the script was not run on test. The provided-BM25 baselines cannot be scored on test, because the organisers released no test evidence for them.

† Baseline test predictions (`predictions/test_tfidf_claim_only.csv`, `predictions/test_tfidf_retrieval.csv`) were generated after the final system was fixed, using scikit-learn 1.6.1. With that version the same scripts give dev 0.5376 / 0.5076 instead of the committed 0.5366 / 0.5089. The difference comes only from the library version.

**Observations.** (1) Adding raw snippets to a bag-of-words classifier *hurts* (0.5366 → 0.505–0.519): concatenated unigrams/bigrams dilute the claim signal, so a model that reads the claim and the evidence *jointly* (the NLI cross-encoder) is needed to benefit from retrieval. (2) All sparse retrievers sit in a narrow band (MRR@5 0.161–0.167). BM25's length normalisation gives it a small edge over TF-IDF cosine. (3) Using one top passage per decomposed question lowers MRR under our silver labels, likely because sub-question passages target narrower facts than the claim's own fact-check article. (4) Dense BGE retrieval beats every sparse retriever (MRR@5 0.174 vs ≤ 0.167), and fusing it with BM25 through RRF is best overall (MRR@5 0.181, +10% over BM25 alone). The two signals are complementary: BM25 matches exact numbers and names, while BGE matches paraphrases. (5) The cross-encoder reranker *lowers* silver MRR (0.181 → 0.174). One plausible reason is that it promotes snippets that are topically closest to the claim, such as other outlets' reports, which our article-based labels count as non-relevant. Part of this drop may therefore be an artefact of the labels. Feeding RRF-only evidence to the classifier is the obvious next ablation. (6) Overall the final system gains +3.6 dev / +4.6 test Macro-F1 over the claim-only TF-IDF baseline. The claim-only DeBERTa ablation splits that gain in two. Most of it comes from the stronger NLI model itself (0.5694 / 0.5202 with no evidence). Retrieved evidence adds a further +0.4 dev / +1.6 test, mainly on `False` (test F1 0.722 → 0.758) and `Conflicting` (0.337 → 0.351), while `True` is unchanged (0.501 → 0.500). Unlike the bag-of-words classifier, which evidence made worse, the cross-attention model turns evidence into a gain, and the gain is larger on the unseen test set than on dev. `Conflicting` (half-true) remains the hardest class (test F1 0.35), and the 3.7-point dev→test drop comes mostly from that class.

## 4. Discussion

This project uses most of the retrieval pipeline from the course. **Text processing and indexing** (tokenisation, stop-word removal, vocabulary pruning, sparse document–term matrices as an inverted-index equivalent) underlie both sparse retrievers. **Ranked retrieval in the vector-space model** appears as TF-IDF cosine scoring (sublinear TF, IDF weighting). The **probabilistic model** appears as Okapi BM25 with Robertson–Spärck Jones IDF and document-length normalisation (`k1`, `b`). **Dense retrieval** (lectures 22–23) gives the BGE bi-encoder with exact maximum-inner-product search in FAISS, and the BGE **cross-encoder** re-ranks the fused candidates. We combine sparse and dense signals with **Reciprocal Rank Fusion**. **Text classification** appears twice: as the TF-IDF + Logistic Regression baseline, and as the fine-tuned DeBERTa NLI classifier with class weighting for the skewed labels. **IR evaluation** appears in MRR@1/MRR@5 for retrieval (with relevance labels we had to construct because none exist, and a TREC-style treatment of queries with no relevant documents) and Macro-F1 for classification. We kept a strict train/dev/test discipline throughout.

## 5. How to Run

### Execution Paths

| Path | Intended User | What to Run | Expected Outcome |
| :--- | :--- | :--- | :--- |
| **Local CPU** | Quick baseline/ablation verification | `src/baseline_tfidf_logreg.py` and `src/run_retrieval_ablation.py` | Reproduces TF-IDF / BM25 dev scores and sparse-retriever MRR in minutes; no neural training |
| **Local NVIDIA GPU** | Machine with CUDA GPU (≥12 GB VRAM for the default batch size) | `python run.py` (dev) / `python run.py --run-test` (final test) | Runs full neural retrieval + DeBERTa-v3 pipeline |
| **Colab / Kaggle GPU** | No local NVIDIA GPU | [notebooks/run_pipeline.ipynb](notebooks/run_pipeline.ipynb) | Thin wrapper calling the exact same `run.py`; last cell zips all outputs |

### Environment & Hardware Notes
- **Python & PyTorch CUDA:** Use Python 3.10–3.13 with CUDA-enabled PyTorch. If `pip install -r requirements.txt` installs CPU-only `torch` on a CUDA machine, install the CUDA build from PyTorch's instructions first.
- **CUDA vs. CPU/MPS:** `run.py` selects `cuda` or `cpu` (not Apple Silicon MPS). On CPU, the first neural run over 426,740 snippets is impractically slow.
- **Why `faiss-cpu`:** `faiss-cpu` runs vector search on the CPU while BGE encoding, cross-encoder re-ranking and DeBERTa fine-tuning run on the GPU.
- **Caching:** The first run downloads HuggingFace weights and builds `cache/retrieval_bge_rerank/corpus_bge.faiss`. Retrieved evidence per split (`<split>_retrieved.json`) is cached and reused on later runs. Pass `--force-retrieval` after changing any retrieval hyperparameter.
- **Runtime:** One full run (corpus encoding, retrieval for all splits, 3 epochs, test) fits in a single free Kaggle T4 session. The reported results come from exactly such a run (`RUN_TEST = True`).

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
#          predictions/dev_provided_bm25_claimonly.csv, predictions/dev_provided_bm25_decomp.csv,
#          and results/retrieval_ablation_dev.json (dev MRR of every sparse retriever)
python src/run_retrieval_ablation.py
```

### Reproduce Final System (NVIDIA GPU / Colab / Kaggle)
`run.py` auto-detects `Topic 2/English/`, `/kaggle/input`, or `/content/drive` (or downloads via `gdown` if missing), runs hybrid retrieval + re-ranking, reports dev MRR for every retrieval stage, fine-tunes `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, writes `results/final_system.json`, and calls `evaluate_t3.py`.

```bash
# Dev run: produces predictions/dev_deberta.csv and prints Dev Macro-F1 + dev MRR
python run.py

# Final test run (once at the end): also produces predictions/test_predictions.csv and prints Test Macro-F1
python run.py --run-test

# Ablation: DeBERTa on the claim alone (no retrieval)
python run.py --claim-only --out-dev predictions/dev_deberta_claim_only.csv --results-out results/deberta_claim_only.json
```

On **Kaggle or Colab**, open [notebooks/run_pipeline.ipynb](notebooks/run_pipeline.ipynb) with **Accelerator: GPU** and **Internet: On**. `RUN_TEST` (default `False`) toggles `--run-test`, and `CLAIM_ONLY` runs the no-retrieval ablation. If the Google Drive download hits a quota, upload `Topic 2/English` as a private Kaggle dataset and attach it with **Add Input**.

Tunable hyperparameters (`run.py` flags): `--rrf-k` (`60`), `--dense-top-k` (`50`), `--bm25-top-k` (`50`), `--fuse-top-n` (`20`), `--final-top-k` (`5`), `--epochs` (`3`), `--lr` (`2e-5`), `--batch-size` (`16`), `--max-length` (`384`), `--seed` (`42`), `--mrr-threshold` (`0.5`).

### Standalone Evaluation
```bash
# Verdicts (Macro-F1)
python evaluate_t3.py --gold "Topic 2/English/val_claims_quantemp.json" --pred predictions/dev_deberta.csv
python evaluate_t3.py --gold "Topic 2/English/english_test_gold_labels.json" --pred predictions/test_predictions.csv

# Retrieval (dev MRR@1 / MRR@5 with silver labels), for any ranking JSON with {"claim", "evidences"}
python src/retrieval_eval.py --ranking final=cache/retrieval_bge_rerank/dev_retrieved.json
```

## 6. Team

| Name | Roll Number | Contribution |
| :--- | :--- | :--- |
| M B Thejesshwar | 24AI10035 | TODO |
| Kamarsu Srikar Prakash | 24AI10029 | Retrieval evaluation (silver relevance labels, MRR@1/MRR@5), pipeline fixes (NLI label alignment, retrieval caching, Kaggle fixes), README write-up |
| Chunarkar Sujeeth Kumar | 24AI10021 | TODO |
| Kotikala Yashwant | 24AI10034 | Repo setup, TF-IDF + LogReg baseline, sparse retrieval ablations, hybrid dense + BM25 + reranker retriever, `run.py` pipeline and Kaggle notebook |
| Mohammad Asad ur Rahman Nisar | 24AI10038 | TODO |
