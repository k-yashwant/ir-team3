from __future__ import annotations

import gc
import json
import pathlib
import time
from typing import Any, Iterable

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


def build_or_load_faiss(
    corpus_texts: list[str],
    model_name: str,
    cache_dir: pathlib.Path,
    batch_size: int = 256,
) -> tuple[Any, Any]:
    """Encode corpus into normalized embeddings and cache/load a FAISS IndexFlatIP."""
    import faiss
    import torch
    from sentence_transformers import SentenceTransformer

    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "corpus_bge.faiss"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        model.half()  # fp16 inference roughly halves corpus encoding time on T4

    if index_path.exists():
        print(f"Loading cached FAISS index from {index_path}")
        index = faiss.read_index(str(index_path))
        return index, model

    print(f"Encoding {len(corpus_texts)} corpus snippets with {model_name} on {device}...")
    t0 = time.time()
    emb = model.encode(
        corpus_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(index_path))
    print(f"Built & saved FAISS index ({index.ntotal} vecs, dim={emb.shape[1]}) in {time.time() - t0:.1f}s")
    return index, model


def dense_retrieve(
    queries: list[str],
    index: Any,
    model: Any,
    model_name: str,
    top_k: int = 50,
    batch_size: int = 128,
) -> list[list[tuple[int, float]]]:
    """Search FAISS index with query prefixes appropriate for BGE/E5 models."""
    if "bge" in model_name.lower():
        prefixed = [f"Represent this sentence for searching relevant passages: {q}" for q in queries]
    elif "e5" in model_name.lower():
        prefixed = [f"query: {q}" for q in queries]
    else:
        prefixed = queries

    q_emb = model.encode(
        prefixed,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    scores, indices = index.search(q_emb, top_k)
    return [
        [(int(i), float(s)) for i, s in zip(row_idx, row_sc) if i >= 0]
        for row_idx, row_sc in zip(indices, scores)
    ]


def rerank_split(
    claims: list[str],
    corpus_texts: list[str],
    dense_hits: list[list[tuple[int, float]]],
    bm25_hits: list[list[tuple[int, float]]],
    reranker: Any,
    rrf_k: int = 60,
    fuse_top_n: int = 20,
    final_top_k: int = 5,
    batch_size: int = 64,
) -> list[dict]:
    """Fuse dense + BM25 rankings via RRF and rerank top candidates with a CrossEncoder."""
    fused_candidates: list[list[int]] = []
    all_pairs: list[tuple[str, str]] = []
    pair_offsets: list[tuple[int, int]] = []

    for claim, d_hit, b_hit in zip(claims, dense_hits, bm25_hits):
        fused = reciprocal_rank_fusion([d_hit, b_hit], k=rrf_k, top_k=fuse_top_n)
        cand_ids = [idx for idx, _ in fused]
        fused_candidates.append(cand_ids)
        start = len(all_pairs)
        for idx in cand_ids:
            all_pairs.append((claim, corpus_texts[idx]))
        pair_offsets.append((start, len(all_pairs)))

    print(f"Reranking {len(all_pairs)} (claim, snippet) pairs...")
    scores = reranker.predict(all_pairs, batch_size=batch_size, show_progress_bar=True)

    outputs: list[dict] = []
    for claim, cand_ids, (s, e) in zip(claims, fused_candidates, pair_offsets):
        cand_scores = sorted(
            ((idx, float(sc)) for idx, sc in zip(cand_ids, scores[s:e])),
            key=lambda x: x[1],
            reverse=True,
        )[:final_top_k]
        outputs.append(
            {
                "claim": claim,
                "doc_indices": [idx for idx, _ in cand_scores],
                "scores": [sc for _, sc in cand_scores],
                "evidences": [corpus_texts[idx] for idx, _ in cand_scores],
                "rrf_doc_indices": cand_ids,
            }
        )
    return outputs


def save_stage_ranking(
    path: pathlib.Path,
    claims: list[str],
    ranked_ids: list[list[int]],
    corpus_texts: list[str],
    top_k: int = 10,
) -> None:
    """Save one retrieval stage's ranking ({claim, evidences}) for MRR ablations."""
    rows = [
        {"claim": c, "evidences": [corpus_texts[i] for i in ids[:top_k]]}
        for c, ids in zip(claims, ranked_ids)
    ]
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def run_hybrid_retrieval(
    data_dir: pathlib.Path,
    out_dir: pathlib.Path,
    dense_model_name: str = "BAAI/bge-base-en-v1.5",
    rerank_model_name: str = "BAAI/bge-reranker-base",
    dense_top_k: int = 50,
    bm25_top_k: int = 50,
    rrf_k: int = 60,
    fuse_top_n: int = 20,
    final_top_k: int = 5,
    run_test: bool = False,
    force: bool = False,
) -> None:
    """Run Dense + BM25 -> RRF -> CrossEncoder reranking for train/dev (and test).

    Splits whose `<split>_retrieved.json` already exists in `out_dir` are reused
    unless `force=True` (pass --force-retrieval after changing retrieval settings).
    For dev, the dense-only, BM25-only and RRF rankings are also saved so their
    MRR can be reported as retrieval ablations.
    """
    import torch
    from sentence_transformers import CrossEncoder

    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [
        ("train", data_dir / "train_claims_quantemp.json"),
        ("dev", data_dir / "val_claims_quantemp.json"),
    ]
    if run_test:
        splits.append(("test", data_dir / "test_set_english_claim.json"))

    todo = []
    for split_name, split_path in splits:
        out_path = out_dir / f"{split_name}_retrieved.json"
        if out_path.exists() and not force:
            print(f"Reusing cached {out_path} (pass --force-retrieval to rebuild)")
        else:
            todo.append((split_name, split_path))
    if not todo:
        return

    _, corpus_texts = load_corpus(data_dir / "Evidence corpus/final_english_corpus.json")
    index, dense_model = build_or_load_faiss(corpus_texts, dense_model_name, out_dir)
    bm25 = VectorizedBM25(corpus_texts, max_features=250_000)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    reranker = CrossEncoder(rerank_model_name, device=device, max_length=512)
    if device == "cuda":
        reranker.model.half()

    for split_name, split_path in todo:
        rows = json.loads(split_path.read_text(encoding="utf-8"))
        claims = [r["claim"] for r in rows]
        print(f"\n--- Retrieving {split_name} ({len(claims)} claims) ---")
        d_hits = dense_retrieve(claims, index, dense_model, dense_model_name, top_k=dense_top_k)
        b_hits = bm25.retrieve(claims, top_k=bm25_top_k)
        reranked = rerank_split(
            claims,
            corpus_texts,
            d_hits,
            b_hits,
            reranker,
            rrf_k=rrf_k,
            fuse_top_n=fuse_top_n,
            final_top_k=final_top_k,
        )
        if split_name == "dev":
            stages = {
                "dense": [[i for i, _ in h] for h in d_hits],
                "bm25": [[i for i, _ in h] for h in b_hits],
                "rrf": [r["rrf_doc_indices"] for r in reranked],
            }
            for stage, ids in stages.items():
                save_stage_ranking(out_dir / f"dev_{stage}.json", claims, ids, corpus_texts)
        out_path = out_dir / f"{split_name}_retrieved.json"
        out_path.write_text(json.dumps(reranked, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {out_path}")

    # Release retriever/reranker GPU memory before downstream NLI training
    del dense_model, reranker, index, bm25
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
