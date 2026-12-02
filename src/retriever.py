from __future__ import annotations

import json
import pathlib
from typing import Iterable

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def load_corpus(corpus_path: pathlib.Path) -> tuple[list[str], list[str]]:
    """Load corpus JSON ({doc_id: text}) into aligned (doc_ids, texts)."""
    raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        doc_ids = list(raw.keys())
        texts = [str(raw[k]) for k in doc_ids]
        return doc_ids, texts
    doc_ids = [str(i) for i in range(len(raw))]
    texts = [str(x) for x in raw]
    return doc_ids, texts


def load_mapped_evidence(mapping_path: pathlib.Path) -> dict[str, list[str]]:
    """Load pre-mapped BM25/decomposed evidence keyed by claim text."""
    rows = json.loads(mapping_path.read_text(encoding="utf-8"))
    by_claim: dict[str, list[str]] = {}
    for row in rows:
        claim = row["claim"]
        docs: list[str] = []
        seen: set[str] = set()
        for ev in row.get("evidences", []):
            for d in ev.get("top_k_doc", []):
                if d and d not in seen:
                    seen.add(d)
                    docs.append(d)
        by_claim[claim] = docs
    return by_claim


class VectorizedBM25:
    """Fast sparse-matrix Okapi BM25 retriever over a large text corpus."""

    def __init__(
        self,
        corpus_texts: list[str],
        max_features: int = 250_000,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.corpus_texts = corpus_texts
        self.k1 = k1
        self.b = b
        self.vectorizer = CountVectorizer(
            max_features=max_features,
            stop_words="english",
            dtype=np.float32,
        )
        tf = self.vectorizer.fit_transform(corpus_texts).tocsr()
        n_docs, _ = tf.shape

        # Document lengths and average length
        dl = np.asarray(tf.sum(axis=1)).ravel().astype(np.float32)
        avgdl = float(dl.mean()) if n_docs > 0 else 1.0
        norm = k1 * (1.0 - b + b * (dl / max(avgdl, 1e-6)))

        # Compute BM25 TF weight in-place on CSR data
        row_idx = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        tf_data = tf.data
        tf.data = (tf_data * (k1 + 1.0)) / (tf_data + norm[row_idx] + 1e-9)

        # Robertson-Sparck Jones IDF
        df = np.bincount(tf.indices, minlength=tf.shape[1]).astype(np.float32)
        self.idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)

        # Pre-multiply doc matrix by IDF so query scoring is binary/TF dot product
        self.doc_bm25 = tf.multiply(self.idf).tocsr()

    def retrieve(
        self,
        queries: list[str],
        top_k: int = 50,
        batch_size: int = 256,
    ) -> list[list[tuple[int, float]]]:
        """Return [(doc_idx, score), ...] of length <= top_k per query."""
        q_mat = self.vectorizer.transform(queries)
        # Use binary query term presence (or capped TF) for standard BM25
        q_mat.data = np.ones_like(q_mat.data, dtype=np.float32)

        results: list[list[tuple[int, float]]] = []
        n_queries = len(queries)
        for start in range(0, n_queries, batch_size):
            end = min(start + batch_size, n_queries)
            scores = (q_mat[start:end] @ self.doc_bm25.T).toarray()
            for row in scores:
                if top_k >= len(row):
                    idx = np.argsort(-row)
                else:
                    part = np.argpartition(-row, top_k)[:top_k]
                    idx = part[np.argsort(-row[part])]
                results.append(
                    [(int(i), float(row[i])) for i in idx if row[i] > 0.0]
                )
        return results


class TfidfRetriever:
    """Sparse TF-IDF cosine retriever."""

    def __init__(self, corpus_texts: list[str], max_features: int = 250_000) -> None:
        self.corpus_texts = corpus_texts
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            sublinear_tf=True,
            stop_words="english",
            dtype=np.float32,
        )
        self.doc_mat = self.vectorizer.fit_transform(corpus_texts).tocsr()

    def retrieve(
        self,
        queries: list[str],
        top_k: int = 50,
        batch_size: int = 512,
    ) -> list[list[tuple[int, float]]]:
        q_mat = self.vectorizer.transform(queries)
        results: list[list[tuple[int, float]]] = []
        for start in range(0, len(queries), batch_size):
            end = min(start + batch_size, len(queries))
            scores = (q_mat[start:end] @ self.doc_mat.T).toarray()
            for row in scores:
                part = np.argpartition(-row, top_k)[:top_k]
                idx = part[np.argsort(-row[part])]
                results.append(
                    [(int(i), float(row[i])) for i in idx if row[i] > 0.0]
                )
        return results


def reciprocal_rank_fusion(
    ranked_lists: Iterable[list[tuple[int, float]]],
    k: int = 60,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked lists of (doc_idx, score) using RRF."""
    fused: dict[int, float] = {}
    for rlist in ranked_lists:
        for rank, (doc_idx, _) in enumerate(rlist, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (k + rank)
    sorted_items = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return sorted_items[:top_k]
