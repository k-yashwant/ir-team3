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
| Final System | - | - | - | - | - | - |

## 4. Discussion

<!-- One paragraph describing which parts of the course you used in this project and how. -->

## 5. How to Run

### Setup
```bash
git clone https://github.com/k-yashwant/ir-team3.git
cd ir-team3
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the dataset under `Topic 2/English/`.

### Run Baseline
```bash
python src/baseline_tfidf_logreg.py --mode claim_only --out-dev predictions/dev_claim_only.csv
python src/baseline_tfidf_logreg.py --mode retrieval --out-dev predictions/dev_predictions.csv
```

### Evaluation
```bash
python evaluate_t3.py --gold "Topic 2/English/val_claims_quantemp.json" --pred predictions/dev_predictions.csv
```

For final test scoring (run once at the end):
```bash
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
