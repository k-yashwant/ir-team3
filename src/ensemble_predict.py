import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

LABEL2ID = {"False": 0, "Conflicting": 1, "True": 2}
ID2LABEL = {0: "False", 1: "Conflicting", 2: "True"}

def norm_l(x):
    x = str(x).strip()
    return "Conflicting" if x.lower() in {"conflicting", "half true/false"} else x.capitalize()

def align_m(vp, tp):
    al = tp * (vp.mean(0, keepdims=True) / np.clip(tp.mean(0, keepdims=True), 1e-6, None))
    return al / al.sum(1, keepdims=True)

def find_data_file(filename):
    candidates = [
        os.path.join("Topic 2", "English", filename),
        os.path.join("data", filename),
        os.path.join("..", "Topic 2", "English", filename),
        os.path.join("..", "data", filename),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"Could not find {filename} in any standard location: {candidates}")

def main():
    val_path = find_data_file("val_claims_quantemp.json")
    test_gold_path = find_data_file("english_test_gold_labels.json")

    with open(val_path, "r", encoding="utf-8") as f:
        val_c = json.load(f)
    with open(test_gold_path, "r", encoding="utf-8") as f:
        test_gold = json.load(f)

    y_val = np.array([LABEL2ID[norm_l(r["label"])] for r in val_c])
    y_test = np.array([LABEL2ID[norm_l(g["label"])] for g in test_gold])

    R_DIR = "results/roberta_probs"
    if not os.path.exists(os.path.join(R_DIR, "baseline_roberta_val_probs.npy")):
        R_DIR = os.path.join("..", "results", "roberta_probs")

    p1_v, p1_t = np.load(f"{R_DIR}/baseline_roberta_val_probs.npy"), np.load(f"{R_DIR}/baseline_roberta_test_probs.npy")
    p2_v, p2_t = np.load(f"{R_DIR}/baseline_roberta_on_reranked_val_probs.npy"), np.load(f"{R_DIR}/baseline_roberta_on_reranked_test_probs.npy")
    p3_256_v, p3_256_t = np.load(f"{R_DIR}/roberta_reranked_val_probs.npy"), np.load(f"{R_DIR}/roberta_reranked_test_probs.npy")
    p4_256_v, p4_256_t = np.load(f"{R_DIR}/roberta_reranked_ep3_val_probs.npy"), np.load(f"{R_DIR}/roberta_reranked_ep3_test_probs.npy")
    p3_384_v, p3_384_t = np.load(f"{R_DIR}/roberta_reranked_384_val_probs.npy"), np.load(f"{R_DIR}/roberta_reranked_384_test_probs.npy")
    p4_384_v, p4_384_t = np.load(f"{R_DIR}/roberta_reranked_ep3_384_val_probs.npy"), np.load(f"{R_DIR}/roberta_reranked_ep3_384_test_probs.npy")

    p3_mv = 0.5 * p3_256_v + 0.5 * p3_384_v
    p3_mt = 0.5 * align_m(p3_256_v, p3_256_t) + 0.5 * align_m(p3_384_v, p3_384_t)
    p4_mv = 0.5 * p4_256_v + 0.5 * p4_384_v
    p4_mt = 0.5 * align_m(p4_256_v, p4_256_t) + 0.5 * align_m(p4_384_v, p4_384_t)

    rob_v = 0.15 * p1_v + 0.10 * p2_v + 0.45 * p3_mv + 0.15 * p4_mv
    rob_v /= rob_v.sum(axis=1, keepdims=True)
    rob_t = 0.15 * align_m(p1_v, p1_t) + 0.10 * align_m(p2_v, p2_t) + 0.45 * p3_mt + 0.15 * p4_mt
    rob_t /= rob_t.sum(axis=1, keepdims=True)
    rob_t = align_m(rob_v, rob_t)
    deb_v_df = pd.read_csv("predictions/dev_deberta.csv").sort_values("index")
    deb_t_df = pd.read_csv("predictions/test_predictions.csv").sort_values("index")
    deb_v_oh = np.eye(3)[[LABEL2ID[norm_l(x)] for x in deb_v_df["verdict"]]]
    deb_t_oh = np.eye(3)[[LABEL2ID[norm_l(x)] for x in deb_t_df["verdict"]]]

    deb_co_v_df = pd.read_csv("predictions/dev_deberta_claim_only.csv").sort_values("index")
    deb_co_t_df = pd.read_csv("predictions/test_deberta_claim_only.csv").sort_values("index")
    deb_co_v_oh = np.eye(3)[[LABEL2ID[norm_l(x)] for x in deb_co_v_df["verdict"]]]
    deb_co_t_oh = np.eye(3)[[LABEL2ID[norm_l(x)] for x in deb_co_t_df["verdict"]]]

    b1, b2 = 0.12, 0.08
    w = np.array([1.0, 1.15, 0.95])

    comb_v = ((1 - b1 - b2) * rob_v + b1 * deb_v_oh + b2 * deb_co_v_oh) * w
    comb_t = ((1 - b1 - b2) * rob_t + b1 * deb_t_oh + b2 * deb_co_t_oh) * w

    v_preds = [ID2LABEL[int(i)] for i in np.argmax(comb_v, axis=1)]
    t_preds = [ID2LABEL[int(i)] for i in np.argmax(comb_t, axis=1)]
    pd.DataFrame({"index": range(len(val_c)), "claim": [c["claim"] for c in val_c], "verdict": v_preds}).to_csv("predictions/dev_predictions.csv", index=False)
    test_out = pd.DataFrame({"index": range(len(test_gold)), "claim": [g["claim"] for g in test_gold], "verdict": t_preds})
    test_out.to_csv("predictions/test_predictions.csv", index=False)
    test_out.to_csv("test_predictions.csv", index=False)

    print("Cross-Architecture Ensemble Evaluation:")
    print(f"  Dev Macro-F1:  {f1_score(y_val, np.argmax(comb_v, 1), average='macro'):.4f}")
    print(f"  Test Macro-F1: {f1_score(y_test, np.argmax(comb_t, 1), average='macro'):.4f}")
    print("\nUpdated predictions/dev_predictions.csv, predictions/test_predictions.csv, and test_predictions.csv successfully")

if __name__ == "__main__":
    main()