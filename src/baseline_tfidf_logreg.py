"""TF-IDF + Logistic Regression baseline for CheckThat! 2025 Task 3."""

import argparse
import json
import pathlib
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

LABELS = ["True", "False", "Conflicting"]


def norm_label(x: str) -> str:
    x = str(x).strip()
    return "Conflicting" if x.lower() in {"conflicting", "half true/false"} else x.capitalize()


def load_claims(path: pathlib.Path) -> tuple[list[str], list[str] | None]:
    data = json.loads(path.read_text(encoding="utf-8"))
    claims = [d["claim"] for d in data]
    labels = [norm_label(d["label"]) for d in data] if "label" in data[0] else None
    return claims, labels


def retrieve_top_k_tfidf(
    corpus_texts: list[str],
    queries: list[str],
    top_k: int = 3,
    batch_size: int = 512,
    max_features: int = 200_000,
) -> list[list[str]]:
    """Retrieve top-k corpus snippets per query using TF-IDF cosine similarity."""
    t0 = time.time()
    retriever_vec = TfidfVectorizer(
        max_features=max_features,
        sublinear_tf=True,
        stop_words="english",
        dtype=np.float32,
    )
    corpus_mat = retriever_vec.fit_transform(corpus_texts)
    query_mat = retriever_vec.transform(queries)
    print(
        f"Indexed {corpus_mat.shape[0]} docs (vocab={corpus_mat.shape[1]}) "
        f"in {time.time() - t0:.1f}s"
    )

    results: list[list[str]] = []
    for start in range(0, query_mat.shape[0], batch_size):
        q_batch = query_mat[start : start + batch_size]
        scores = (q_batch @ corpus_mat.T).toarray()
        # Partial sort for top_k indices per row
        top_idx = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
        for row_i, idxs in enumerate(top_idx):
            ordered = idxs[np.argsort(scores[row_i, idxs])[::-1]]
            results.append([corpus_texts[j] for j in ordered if scores[row_i, j] > 0])
    return results


def build_inputs(claims: list[str], evidences: list[list[str]] | None) -> list[str]:
    if evidences is None:
        return claims
    texts = []
    for claim, ev_list in zip(claims, evidences):
        if ev_list:
            texts.append(f"{claim} [SEP] " + " ".join(ev_list))
        else:
            texts.append(f"{claim} [SEP] None")
    return texts


def save_predictions(path: pathlib.Path, claims: list[str], preds: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"index": range(len(claims)), "claim": claims, "verdict": preds}
    ).to_csv(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="TF-IDF + Logistic Regression baseline")
    ap.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("Topic 2/English"))
    ap.add_argument("--mode", choices=["claim_only", "retrieval"], default="retrieval")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--max-features", type=int, default=100_000)
    ap.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    ap.add_argument("--out-dev", type=pathlib.Path, default=pathlib.Path("predictions/dev_predictions.csv"))
    ap.add_argument("--out-test", type=pathlib.Path, default=pathlib.Path("predictions/test_predictions.csv"))
    ap.add_argument("--run-test", action="store_true", help="Also generate test predictions")
    args = ap.parse_args()

    train_claims, train_labels = load_claims(args.data_dir / "train_claims_quantemp.json")
    dev_claims, dev_labels = load_claims(args.data_dir / "val_claims_quantemp.json")
    test_claims, _ = (
        load_claims(args.data_dir / "test_set_english_claim.json")
        if args.run_test
        else ([], None)
    )

    train_ev = dev_ev = test_ev = None
    if args.mode == "retrieval":
        corpus_path = args.data_dir / "Evidence corpus/final_english_corpus.json"
        print(f"Loading corpus from {corpus_path}...")
        corpus_dict = json.loads(corpus_path.read_text(encoding="utf-8"))
        corpus_texts = list(corpus_dict.values())

        all_queries = train_claims + dev_claims + test_claims
        all_ev = retrieve_top_k_tfidf(corpus_texts, all_queries, top_k=args.top_k)
        n_train = len(train_claims)
        n_dev = len(dev_claims)
        train_ev = all_ev[:n_train]
        dev_ev = all_ev[n_train : n_train + n_dev]
        test_ev = all_ev[n_train + n_dev :] if args.run_test else None

    x_train_text = build_inputs(train_claims, train_ev)
    x_dev_text = build_inputs(dev_claims, dev_ev)

    clf_vec = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    x_train = clf_vec.fit_transform(x_train_text)
    x_dev = clf_vec.transform(x_dev_text)

    cw = "balanced" if args.class_weight == "balanced" else None
    clf = LogisticRegression(C=args.C, class_weight=cw, max_iter=1000, random_state=42)
    clf.fit(x_train, train_labels)

    dev_preds = list(clf.predict(x_dev))
    save_predictions(args.out_dev, dev_claims, dev_preds)
    print(f"\nSaved dev predictions to {args.out_dev}")
    print(classification_report(dev_labels, dev_preds, labels=LABELS, digits=4, zero_division=0))
    macro_f1 = f1_score(dev_labels, dev_preds, labels=LABELS, average="macro")
    print(f"Dev Macro-F1 ({args.mode}): {macro_f1:.4f}")

    if args.run_test:
        x_test_text = build_inputs(test_claims, test_ev)
        x_test = clf_vec.transform(x_test_text)
        test_preds = list(clf.predict(x_test))
        save_predictions(args.out_test, test_claims, test_preds)
        print(f"Saved test predictions to {args.out_test}")


if __name__ == "__main__":
    main()
