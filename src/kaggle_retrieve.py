"""Kaggle GPU retrieval pipeline: Dense (BGE + FAISS) + BM25 -> RRF -> Cross-Encoder reranker.

Usage on Kaggle (with GPU T4/P100):
    pip install -q sentence-transformers faiss-cpu FlagEmbedding
    python src/kaggle_retrieve.py \
        --data-dir "Topic 2/English" \
        --out-dir cache/retrieval_bge_rerank
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

import faiss
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from tqdm import tqdm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from retriever import VectorizedBM25, load_corpus, reciprocal_rank_fusion


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_claims_raw(path: pathlib.Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_or_load_faiss(
    corpus_texts: list[str],
    model_name: str,
    cache_dir: pathlib.Path,
    batch_size: int = 256,
) -> tuple[faiss.Index, SentenceTransformer]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "corpus_bge.faiss"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)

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

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)
    faiss.write_index(index, str(index_path))
    print(f"Built & saved FAISS index ({index.ntotal} vecs, dim={dim}) in {time.time() - t0:.1f}s")
    return index, model


def dense_retrieve(
    queries: list[str],
    index: faiss.Index,
    model: SentenceTransformer,
    model_name: str,
    top_k: int = 50,
    batch_size: int = 128,
) -> list[list[tuple[int, float]]]:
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
    results: list[list[tuple[int, float]]] = []
    for row_idx, row_sc in zip(indices, scores):
        results.append(
            [(int(i), float(s)) for i, s in zip(row_idx, row_sc) if i >= 0]
        )
    return results


def rerank_split(
    claims: list[str],
    corpus_texts: list[str],
    dense_hits: list[list[tuple[int, float]]],
    bm25_hits: list[list[tuple[int, float]]],
    reranker: CrossEncoder,
    rrf_k: int = 60,
    fuse_top_n: int = 20,
    final_top_k: int = 5,
    batch_size: int = 64,
) -> list[dict]:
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
        cand_scores = [(idx, float(sc)) for idx, sc in zip(cand_ids, scores[s:e])]
        cand_scores.sort(key=lambda x: x[1], reverse=True)
        top = cand_scores[:final_top_k]
        outputs.append(
            {
                "claim": claim,
                "doc_indices": [idx for idx, _ in top],
                "scores": [sc for _, sc in top],
                "evidences": [corpus_texts[idx] for idx, _ in top],
            }
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="Topic 2/English")
    parser.add_argument("--out-dir", default="cache/retrieval_bge_rerank")
    parser.add_argument("--dense-model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--rerank-model", default="BAAI/bge-reranker-base")
    parser.add_argument("--dense-top-k", type=int, default=50)
    parser.add_argument("--bm25-top-k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--fuse-top-n", type=int, default=20)
    parser.add_argument("--final-top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-test", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)

    base = pathlib.Path(args.data_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, corpus_texts = load_corpus(base / "Evidence corpus/final_english_corpus.json")
    index, dense_model = build_or_load_faiss(corpus_texts, args.dense_model, out_dir)
    bm25 = VectorizedBM25(corpus_texts, max_features=250_000)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    reranker = CrossEncoder(args.rerank_model, device=device, max_length=512)

    splits = [
        ("train", base / "train_claims_quantemp.json"),
        ("dev", base / "val_claims_quantemp.json"),
    ]
    if args.run_test:
        splits.append(("test", base / "test_set_english_claim.json"))

    for split_name, split_path in splits:
        rows = load_claims_raw(split_path)
        claims = [r["claim"] for r in rows]
        print(f"\n--- Retrieving {split_name} ({len(claims)} claims) ---")
        d_hits = dense_retrieve(
            claims, index, dense_model, args.dense_model, top_k=args.dense_top_k
        )
        b_hits = bm25.retrieve(claims, top_k=args.bm25_top_k)
        reranked = rerank_split(
            claims,
            corpus_texts,
            d_hits,
            b_hits,
            reranker,
            rrf_k=args.rrf_k,
            fuse_top_n=args.fuse_top_n,
            final_top_k=args.final_top_k,
        )
        out_path = out_dir / f"{split_name}_retrieved.json"
        out_path.write_text(json.dumps(reranked, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
