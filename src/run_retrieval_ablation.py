from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from retrieval_eval import SilverQrels, format_table, load_ranking
from retriever import (
    TfidfRetriever,
    VectorizedBM25,
    load_corpus,
    load_mapped_evidence,
    reciprocal_rank_fusion,
)

LABELS = ["True", "False", "Conflicting"]


def norm_label(x: str) -> str:
    low = x.strip().lower()
    if low in ("conflicting", "half true/false"):
        return "Conflicting"
    return low.capitalize()


def load_claims(path: pathlib.Path) -> tuple[list[str], list[str] | None]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    claims = [r["claim"] for r in rows]
    labels = [norm_label(r["label"]) for r in rows] if "label" in rows[0] else None
    return claims, labels


def format_inputs(claims: list[str], ev_lists: list[list[str]]) -> list[str]:
    out = []
    for c, ev in zip(claims, ev_lists):
        joined = " ".join(ev).strip() if ev else "None"
        out.append(f"{c} [SEP] {joined}")
    return out


def eval_classifier(
    train_texts: list[str],
    train_labels: list[str],
    dev_texts: list[str],
    dev_labels: list[str],
    name: str,
    out_csv: pathlib.Path | None = None,
    dev_claims: list[str] | None = None,
) -> float:
    vec = TfidfVectorizer(
        max_features=100_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_tr = vec.fit_transform(train_texts)
    X_dv = vec.transform(dev_texts)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_tr, train_labels)
    preds = clf.predict(X_dv).tolist()
    macro_f1 = f1_score(dev_labels, preds, labels=LABELS, average="macro")
    print(f"\n=== {name} ===")
    print(f"Dev Macro-F1: {macro_f1:.4f}")
    print(classification_report(dev_labels, preds, labels=LABELS, digits=4))

    if out_csv is not None and dev_claims is not None:
        import pandas as pd

        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"index": range(len(dev_claims)), "claim": dev_claims, "verdict": preds}
        ).to_csv(out_csv, index=False)
        print(f"Saved {out_csv}")
    return float(macro_f1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="Topic 2/English")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--mrr-threshold", type=float, default=0.5)
    parser.add_argument("--results-out", default="results/retrieval_ablation_dev.json")
    args = parser.parse_args()

    base = pathlib.Path(args.data_dir)
    train_claims, train_labels = load_claims(base / "train_claims_quantemp.json")
    dev_claims, dev_labels = load_claims(base / "val_claims_quantemp.json")
    assert train_labels is not None and dev_labels is not None

    # 1. Provided BM25 claim-only mapping
    tr_co_map = load_mapped_evidence(
        base / "claim_to_bm25_evidence_mapping/train_claimonly_evidence_question_mapping.json"
    )
    dv_co_map = load_mapped_evidence(
        base / "claim_to_bm25_evidence_mapping/val_claimonly_evidence_question_mapping.json"
    )
    tr_co_ev = [tr_co_map.get(c, [])[: args.top_k] for c in train_claims]
    dv_co_ev = [dv_co_map.get(c, [])[: args.top_k] for c in dev_claims]
    eval_classifier(
        format_inputs(train_claims, tr_co_ev),
        train_labels,
        format_inputs(dev_claims, dv_co_ev),
        dev_labels,
        f"Provided BM25 Claim-Only (top-{args.top_k})",
        pathlib.Path("predictions/dev_provided_bm25_claimonly.csv"),
        dev_claims,
    )

    # 2. Provided BM25 decomposed-questions mapping
    tr_dc_map = load_mapped_evidence(
        base / "decomposed_questions_with_mapped_bm25_evidence/train_claimdecomp_evidence_question_mapping.json"
    )
    dv_dc_map = load_mapped_evidence(
        base / "decomposed_questions_with_mapped_bm25_evidence/val_claimdecomp_evidence_question_mapping.json"
    )
    tr_dc_ev = [tr_dc_map.get(c, [])[: args.top_k] for c in train_claims]
    dv_dc_ev = [dv_dc_map.get(c, [])[: args.top_k] for c in dev_claims]
    eval_classifier(
        format_inputs(train_claims, tr_dc_ev),
        train_labels,
        format_inputs(dev_claims, dv_dc_ev),
        dev_labels,
        f"Provided BM25 Decomposed-Questions (top-{args.top_k})",
        pathlib.Path("predictions/dev_provided_bm25_decomp.csv"),
        dev_claims,
    )

    # 3 & 4. Our VectorizedBM25 and Hybrid RRF (BM25 + TF-IDF)
    t0 = time.time()
    print("\nLoading corpus...")
    _, corpus_texts = load_corpus(base / "Evidence corpus/final_english_corpus.json")
    print(f"Loaded {len(corpus_texts)} docs in {time.time() - t0:.1f}s")

    t0 = time.time()
    bm25 = VectorizedBM25(corpus_texts, max_features=250_000)
    print(f"Built VectorizedBM25 index in {time.time() - t0:.1f}s")
    tr_bm25 = bm25.retrieve(train_claims, top_k=50)
    dv_bm25 = bm25.retrieve(dev_claims, top_k=50)

    tr_bm25_ev = [[corpus_texts[i] for i, _ in row[: args.top_k]] for row in tr_bm25]
    dv_bm25_ev = [[corpus_texts[i] for i, _ in row[: args.top_k]] for row in dv_bm25]
    eval_classifier(
        format_inputs(train_claims, tr_bm25_ev),
        train_labels,
        format_inputs(dev_claims, dv_bm25_ev),
        dev_labels,
        f"Vectorized BM25 (top-{args.top_k})",
        pathlib.Path("predictions/dev_bm25.csv"),
        dev_claims,
    )

    t0 = time.time()
    tfidf = TfidfRetriever(corpus_texts, max_features=250_000)
    print(f"Built TfidfRetriever index in {time.time() - t0:.1f}s")
    tr_tfidf = tfidf.retrieve(train_claims, top_k=50)
    dv_tfidf = tfidf.retrieve(dev_claims, top_k=50)

    tr_rrf_ev = [
        [corpus_texts[i] for i, _ in reciprocal_rank_fusion([b, t], top_k=args.top_k)]
        for b, t in zip(tr_bm25, tr_tfidf)
    ]
    dv_rrf_ev = [
        [corpus_texts[i] for i, _ in reciprocal_rank_fusion([b, t], top_k=args.top_k)]
        for b, t in zip(dv_bm25, dv_tfidf)
    ]
    eval_classifier(
        format_inputs(train_claims, tr_rrf_ev),
        train_labels,
        format_inputs(dev_claims, dv_rrf_ev),
        dev_labels,
        f"Hybrid RRF (BM25 + TF-IDF, top-{args.top_k})",
        pathlib.Path("predictions/dev_hybrid_rrf.csv"),
        dev_claims,
    )

    # 5. Dev retrieval MRR@1 / MRR@5 with silver relevance labels (src/retrieval_eval.py)
    def by_claim(ranked: list[list[str]]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for claim, docs in zip(dev_claims, ranked):
            out.setdefault(claim, docs)
        return out

    top = 10
    rankings = {
        "Provided BM25 (top-100 file)": load_ranking(
            base / "bm25_evidence/val_claim_only_evidence_final.json"
        ),
        "Provided BM25 claim-only (top-3)": dv_co_map,
        "Provided BM25 decomposed (top-1/question)": dv_dc_map,
        "TF-IDF": by_claim([[corpus_texts[i] for i, _ in r[:top]] for r in dv_tfidf]),
        "Vectorized BM25": by_claim([[corpus_texts[i] for i, _ in r[:top]] for r in dv_bm25]),
        "Hybrid RRF (BM25 + TF-IDF)": by_claim(
            [
                [corpus_texts[i] for i, _ in reciprocal_rank_fusion([b, t], top_k=top)]
                for b, t in zip(dv_bm25, dv_tfidf)
            ]
        ),
    }
    t0 = time.time()
    dev_rows = json.loads((base / "val_claims_quantemp.json").read_text(encoding="utf-8"))
    qrels = SilverQrels(dev_rows, corpus_texts, threshold=args.mrr_threshold)
    print(
        f"\nSilver qrels: {int((qrels.n_relevant > 0).sum())}/{len(qrels.claim_index)} dev claims "
        f"have >=1 relevant snippet (threshold={args.mrr_threshold}, {time.time() - t0:.0f}s)"
    )
    results = {name: qrels.evaluate(r) for name, r in rankings.items()}
    print(format_table(results))
    out = pathlib.Path(args.results_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"threshold": args.mrr_threshold, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
