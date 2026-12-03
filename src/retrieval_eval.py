"""Retrieval evaluation (MRR@1, MRR@5, Hit@5) for CheckThat! 2025 Task 3.

The dataset ships no gold evidence labels, so we build *silver* relevance
labels from the one gold signal it does contain: the fact-checker's article
(`doc` field, present for train/dev only, never used as model input).

A retrieved snippet counts as relevant to a claim when at least
`threshold` (default 0.5) of its word 4-grams also occur in that claim's
fact-checking article, after removing 4-grams that occur in the claim
itself (so a snippet that merely repeats the claim is not rewarded).

Only about 10% of dev claims have such a snippet anywhere in the 426,740
snippet corpus. Following standard TREC practice, claims with no relevant
snippet in the corpus are excluded, and the number of evaluated claims is
reported as `n_eval`. Test claims have no article, so test MRR cannot be
computed with this definition.

Usage:
    python src/retrieval_eval.py --data-dir "Topic 2/English" \
        --ranking hybrid_rerank=cache/retrieval_bge_rerank/dev_retrieved.json \
        --ranking provided_bm25="Topic 2/English/bm25_evidence/val_claim_only_evidence_final.json"
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
from collections import defaultdict
from typing import Iterable

import numpy as np

NGRAM = 4
_TOKEN = re.compile(r"[a-z0-9]+")


def shingles(text: str, n: int = NGRAM) -> set[int]:
    """Hashed word n-grams of lower-cased alphanumeric tokens."""
    tk = _TOKEN.findall(str(text).lower())
    return {hash(tuple(tk[i : i + n])) for i in range(len(tk) - n + 1)}


class SilverQrels:
    """Silver relevance labels derived from each claim's fact-checking article."""

    def __init__(
        self,
        claim_rows: list[dict],
        corpus_texts: Iterable[str],
        threshold: float = 0.5,
    ) -> None:
        self.threshold = threshold
        self.claim_index: dict[str, int] = {}
        self.article_shingles: list[set[int]] = []
        for row in claim_rows:
            claim = row["claim"]
            if claim in self.claim_index:  # duplicate claim texts share labels
                continue
            self.claim_index[claim] = len(self.article_shingles)
            self.article_shingles.append(shingles(row.get("doc", "")) - shingles(claim))

        # One pass over the corpus to count relevant snippets per claim.
        inverted: dict[int, list[int]] = defaultdict(list)
        for qi, sh in enumerate(self.article_shingles):
            for h in sh:
                inverted[h].append(qi)
        self.n_relevant = np.zeros(len(self.article_shingles), dtype=np.int64)
        for text in corpus_texts:
            sh = shingles(text)
            if not sh:
                continue
            counts: dict[int, int] = defaultdict(int)
            for h in sh:
                for qi in inverted.get(h, ()):
                    counts[qi] += 1
            for qi, c in counts.items():
                if c / len(sh) >= threshold:
                    self.n_relevant[qi] += 1

    def answerable(self, claim: str) -> bool:
        qi = self.claim_index.get(claim)
        return qi is not None and self.n_relevant[qi] > 0

    def is_relevant(self, claim: str, snippet: str) -> bool:
        qi = self.claim_index.get(claim)
        if qi is None:
            return False
        sh = shingles(snippet)
        return bool(sh) and len(sh & self.article_shingles[qi]) / len(sh) >= self.threshold

    def evaluate(self, ranking: dict[str, list[str]], ks: tuple[int, ...] = (1, 5)) -> dict:
        """MRR@k and Hit@max(k) over answerable claims; missing claims score 0."""
        max_k = max(ks)
        rr: dict[int, list[float]] = {k: [] for k in ks}
        hits: list[float] = []
        for claim in self.claim_index:
            if not self.answerable(claim):
                continue
            docs = ranking.get(claim, [])[:max_k]
            first = next((i for i, d in enumerate(docs) if self.is_relevant(claim, d)), None)
            for k in ks:
                rr[k].append(1.0 / (first + 1) if first is not None and first < k else 0.0)
            hits.append(1.0 if first is not None else 0.0)
        out = {"n_eval": len(hits), "n_claims": len(self.claim_index)}
        for k in ks:
            out[f"MRR@{k}"] = float(np.mean(rr[k])) if rr[k] else 0.0
        out[f"Hit@{max_k}"] = float(np.mean(hits)) if hits else 0.0
        return out


def load_ranking(path: pathlib.Path) -> dict[str, list[str]]:
    """Load a ranking file into {claim: [snippet texts in rank order]}.

    Supports our retriever output ({"claim", "evidences": [str]}), the provided
    claim/question mappings ({"claim", "evidences": [{"top_k_doc": [...]}]})
    and the provided top-100 BM25 file ({"claim", "docs": [...]}).
    """
    rows = json.loads(path.read_text(encoding="utf-8"))
    ranking: dict[str, list[str]] = {}
    for row in rows:
        claim = row["claim"]
        if claim in ranking:
            continue
        if "docs" in row:
            docs = list(row["docs"])
        else:
            docs, seen = [], set()
            for ev in row.get("evidences", []):
                items = ev.get("top_k_doc", []) if isinstance(ev, dict) else [ev]
                for d in items:
                    if d and d not in seen:
                        seen.add(d)
                        docs.append(d)
        ranking[claim] = docs
    return ranking


def build_dev_qrels(data_dir: pathlib.Path, corpus_texts: Iterable[str] | None = None, threshold: float = 0.5) -> SilverQrels:
    rows = json.loads((data_dir / "val_claims_quantemp.json").read_text(encoding="utf-8"))
    if corpus_texts is None:
        corpus = json.loads(
            (data_dir / "Evidence corpus/final_english_corpus.json").read_text(encoding="utf-8")
        )
        corpus_texts = corpus.values()
    return SilverQrels(rows, corpus_texts, threshold=threshold)


def format_table(results: dict[str, dict]) -> str:
    lines = [f"{'System':<34} {'n_eval':>6} {'MRR@1':>7} {'MRR@5':>7} {'Hit@5':>7}"]
    for name, r in results.items():
        lines.append(
            f"{name:<34} {r['n_eval']:>6} {r['MRR@1']:>7.4f} {r['MRR@5']:>7.4f} {r['Hit@5']:>7.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Dev MRR@1/MRR@5 with silver relevance labels")
    ap.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("Topic 2/English"))
    ap.add_argument(
        "--ranking",
        action="append",
        required=True,
        help="NAME=path/to/ranking.json (repeatable)",
    )
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    t0 = time.time()
    qrels = build_dev_qrels(args.data_dir, threshold=args.threshold)
    print(
        f"Silver qrels: {int((qrels.n_relevant > 0).sum())}/{len(qrels.claim_index)} dev claims "
        f"have >=1 relevant snippet in the corpus (threshold={args.threshold}, {time.time() - t0:.0f}s)"
    )

    results = {}
    for spec in args.ranking:
        name, _, path = spec.partition("=")
        if not path:
            name, path = pathlib.Path(spec).stem, spec
        results[name] = qrels.evaluate(load_ranking(pathlib.Path(path)))
    print(format_table(results))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"threshold": args.threshold, "results": results}, indent=2), encoding="utf-8"
        )
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
