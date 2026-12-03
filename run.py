"""Single-command end-to-end pipeline for CheckThat! 2025 Task 3.

Works identically on a local GPU machine, Google Colab, or Kaggle:
  1. Auto-detects Topic 2/English locally or in /kaggle/input or /content/drive,
     or downloads the course folder via gdown if missing.
  2. Runs Dense (BGE + FAISS) + BM25 -> RRF -> Cross-Encoder reranking
     (src/retriever.py).
  3. Fine-tunes DeBERTa-v3 on (claim, top-k evidence) and saves predictions.
  4. Runs official evaluate_t3.py on dev (and test when --run-test is passed).

Usage:
    python run.py                 # train + dev tuning/evaluation
    python run.py --run-test      # final run including test predictions & score
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))
from retrieval_eval import build_dev_qrels, format_table, load_ranking
from retriever import run_hybrid_retrieval

DRIVE_FOLDER_ID = "1j62-d7MkVf0_wxAzmRLxl3EchYYRkMn5"
LABELS = ["True", "False", "Conflicting"]
# Windows cannot pickle the locally defined Dataset into worker processes.
NUM_WORKERS = 0 if os.name == "nt" else 2


def label_ids_for(model_name: str) -> dict[str, int]:
    """Map verdicts onto the model's NLI head when it has one.

    MNLI/FEVER/ANLI checkpoints already output entailment/neutral/contradiction,
    which line up with True/Conflicting/False. Reusing those rows of the head
    (instead of an arbitrary order) gives fine-tuning a meaningful start.
    """
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_name)
    l2i = {str(k).lower(): int(v) for k, v in (cfg.label2id or {}).items()}
    if cfg.num_labels == 3 and {"entailment", "neutral", "contradiction"} <= set(l2i):
        return {
            "True": l2i["entailment"],
            "Conflicting": l2i["neutral"],
            "False": l2i["contradiction"],
        }
    return {lbl: i for i, lbl in enumerate(LABELS)}


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_or_download_data_dir(explicit: str | None) -> pathlib.Path:
    """Locate Topic 2/English locally or on Kaggle/Colab, else fetch via gdown."""
    if explicit:
        p = pathlib.Path(explicit)
        if (p / "val_claims_quantemp.json").exists():
            return p
        raise FileNotFoundError(f"val_claims_quantemp.json not found in {explicit}")

    for root in (
        pathlib.Path("Topic 2"),
        pathlib.Path("data"),
        pathlib.Path("/kaggle/input"),
        pathlib.Path("/content/drive"),
    ):
        if root.exists():
            for match in root.rglob("val_claims_quantemp.json"):
                return match.parent

    print(
        f"Dataset not found locally. Downloading course folder ({DRIVE_FOLDER_ID}) via gdown..."
    )
    import gdown

    out_root = pathlib.Path("Topic 2")
    out_root.mkdir(parents=True, exist_ok=True)
    # Note: gdown>=6 removed the `remaining_ok` argument, so it is not passed.
    gdown.download_folder(id=DRIVE_FOLDER_ID, output=str(out_root), quiet=False)

    for match in out_root.rglob("val_claims_quantemp.json"):
        return match.parent

    raise RuntimeError(
        "Dataset download did not produce val_claims_quantemp.json. "
        "Download Topic 2/English manually and pass --data-dir."
    )


def norm_label(x: str) -> str:
    low = x.strip().lower()
    if low in ("conflicting", "half true/false"):
        return "Conflicting"
    return low.capitalize()


def load_claims(
    path: pathlib.Path, label2id: dict[str, int]
) -> tuple[list[str], list[int] | None]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    claims = [r["claim"] for r in rows]
    labels = (
        [label2id[norm_label(r["label"])] for r in rows]
        if rows and "label" in rows[0]
        else None
    )
    return claims, labels


def load_retrieved_evidence(
    retrieval_path: pathlib.Path | None,
    claims: list[str],
    top_k: int,
) -> list[str]:
    """Join the top-k retrieved snippets per claim ("" for every claim if None)."""
    if retrieval_path is None:
        return ["" for _ in claims]
    if not retrieval_path.exists():
        raise FileNotFoundError(
            f"{retrieval_path} is missing. Run without --skip-retrieval to build it, "
            "or pass --claim-only to train without evidence."
        )
    rows = json.loads(retrieval_path.read_text(encoding="utf-8"))
    by_claim = {r["claim"]: r.get("evidences", []) for r in rows}
    return [" ".join(by_claim.get(c, [])[:top_k]).strip() for c in claims]


def save_csv(
    path: pathlib.Path, claims: list[str], pred_ids: list[int], id2label: dict[int, str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "index": range(len(claims)),
            "claim": claims,
            "verdict": [id2label[i] for i in pred_ids],
        }
    ).to_csv(path, index=False)


def evaluate_dev_retrieval(
    data_dir: pathlib.Path, retrieval_dir: pathlib.Path, threshold: float = 0.5
) -> dict[str, dict]:
    """Dev MRR@1/MRR@5 for each retrieval stage with silver labels (src/retrieval_eval.py)."""
    stages = {
        "Provided BM25 (top-100 file)": data_dir / "bm25_evidence/val_claim_only_evidence_final.json",
        "BM25 only": retrieval_dir / "dev_bm25.json",
        "Dense BGE only": retrieval_dir / "dev_dense.json",
        "Hybrid RRF (BM25 + Dense)": retrieval_dir / "dev_rrf.json",
        "Hybrid RRF + BGE reranker (final)": retrieval_dir / "dev_retrieved.json",
    }
    stages = {name: p for name, p in stages.items() if p.exists()}
    if not stages:
        return {}
    print("\nComputing dev retrieval MRR with silver relevance labels...")
    qrels = build_dev_qrels(data_dir, threshold=threshold)
    results = {name: qrels.evaluate(load_ranking(p)) for name, p in stages.items()}
    print(format_table(results))
    return results


def train_and_predict(args: argparse.Namespace, data_dir: pathlib.Path) -> dict:
    """Fine-tune the sequence classifier on retrieved evidence and write predictions."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    class ClaimEvidenceDataset(Dataset):
        def __init__(
            self,
            claims: list[str],
            evidences: list[str],
            labels: list[int] | None,
            tokenizer: AutoTokenizer,
            max_length: int,
        ) -> None:
            self.claims = claims
            self.evidences = evidences
            self.labels = labels
            self.tokenizer = tokenizer
            self.max_length = max_length

        def __len__(self) -> int:
            return len(self.claims)

        def __getitem__(self, idx: int) -> dict:
            enc = self.tokenizer(
                self.claims[idx],
                self.evidences[idx] if self.evidences[idx] else None,
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt",
            )
            item = {k: v.squeeze(0) for k, v in enc.items()}
            if self.labels is not None:
                item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    @torch.no_grad()
    def predict_probs(
        model: AutoModelForSequenceClassification,
        loader: DataLoader,
        device: str,
    ) -> np.ndarray:
        model.eval()
        all_probs = []
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(**inputs).logits
            all_probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.vstack(all_probs)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device} | Classifier: {args.model_name}")

    label2id = label_ids_for(args.model_name)
    id2label = {i: lbl for lbl, i in label2id.items()}
    label_order = [label2id[lbl] for lbl in LABELS]
    print(f"Label ids: {label2id}")

    ret_dir = None if args.claim_only else pathlib.Path(args.retrieval_dir)
    tr_claims, tr_labels = load_claims(data_dir / "train_claims_quantemp.json", label2id)
    dv_claims, dv_labels = load_claims(data_dir / "val_claims_quantemp.json", label2id)
    assert tr_labels is not None and dv_labels is not None

    tr_ev = load_retrieved_evidence(
        ret_dir / "train_retrieved.json" if ret_dir else None, tr_claims, args.final_top_k
    )
    dv_ev = load_retrieved_evidence(
        ret_dir / "dev_retrieved.json" if ret_dir else None, dv_claims, args.final_top_k
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tr_ds = ClaimEvidenceDataset(tr_claims, tr_ev, tr_labels, tokenizer, args.max_length)
    dv_ds = ClaimEvidenceDataset(dv_claims, dv_ev, dv_labels, tokenizer, args.max_length)

    tr_loader = DataLoader(
        tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=NUM_WORKERS
    )
    dv_loader = DataLoader(
        dv_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=NUM_WORKERS
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    # transformers>=5 keeps the checkpoint's stored dtype (fp16 here); AMP needs fp32 master weights.
    model = model.float().to(device)

    if args.use_class_weights:
        counts = np.bincount(tr_labels, minlength=len(LABELS)).astype(np.float32)
        weights = counts.sum() / (len(LABELS) * np.maximum(counts, 1.0))
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
        print(f"Class weights: { {id2label[i]: round(float(w), 3) for i, w in enumerate(weights)} }")
    else:
        loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(tr_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    ckpt_dir = pathlib.Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(tr_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            optimizer.zero_grad()
            labels_t = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(**inputs).logits
                loss = loss_fn(logits, labels_t)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())

        dv_probs = predict_probs(model, dv_loader, device)
        dv_preds = dv_probs.argmax(axis=-1).tolist()
        macro_f1 = f1_score(dv_labels, dv_preds, labels=label_order, average="macro")
        print(
            f"Epoch {epoch} | Train Loss: {total_loss / len(tr_loader):.4f} | Dev Macro-F1: {macro_f1:.4f}"
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_epoch = epoch
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            save_csv(pathlib.Path(args.out_dev), dv_claims, dv_preds, id2label)
            print(f"  -> New best Dev Macro-F1: {best_f1:.4f} (saved to {ckpt_dir} & {args.out_dev})")

    del model
    best_model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).float().to(device)
    best_probs = predict_probs(best_model, dv_loader, device)
    best_preds = best_probs.argmax(axis=-1).tolist()
    print("\n=== Best Dev Classification Report ===")
    print(
        classification_report(
            dv_labels, best_preds, labels=label_order, target_names=LABELS, digits=4
        )
    )
    summary = {"best_epoch": best_epoch, "dev_macro_f1": round(float(best_f1), 4)}

    if args.run_test:
        te_claims, _ = load_claims(data_dir / "test_set_english_claim.json", label2id)
        te_ev = load_retrieved_evidence(
            ret_dir / "test_retrieved.json" if ret_dir else None, te_claims, args.final_top_k
        )
        te_ds = ClaimEvidenceDataset(te_claims, te_ev, None, tokenizer, args.max_length)
        te_loader = DataLoader(
            te_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=NUM_WORKERS
        )
        te_probs = predict_probs(best_model, te_loader, device)
        te_preds = te_probs.argmax(axis=-1).tolist()
        save_csv(pathlib.Path(args.out_test), te_claims, te_preds, id2label)
        print(f"Saved test predictions to {args.out_test}")
        gold_path = data_dir / "english_test_gold_labels.json"
        if gold_path.exists():
            _, te_gold = load_claims(gold_path, label2id)
            if te_gold is not None and len(te_gold) == len(te_preds):
                summary["test_macro_f1"] = round(
                    float(f1_score(te_gold, te_preds, labels=label_order, average="macro")), 4
                )
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Run full retrieval + NLI pipeline.")
    parser.add_argument("--data-dir", default=None, help="Path to Topic 2/English (auto-detected if omitted)")
    parser.add_argument("--retrieval-dir", default="cache/retrieval_bge_rerank")
    parser.add_argument("--dense-model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--rerank-model", default="BAAI/bge-reranker-base")
    parser.add_argument("--model-name", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    parser.add_argument("--dense-top-k", type=int, default=50)
    parser.add_argument("--bm25-top-k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--fuse-top-n", type=int, default=20)
    parser.add_argument("--final-top-k", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--use-class-weights", action="store_true", default=True)
    parser.add_argument("--no-class-weights", dest="use_class_weights", action="store_false")
    parser.add_argument("--checkpoint-dir", default="checkpoints/deberta_v3")
    parser.add_argument("--out-dev", default="predictions/dev_deberta.csv")
    parser.add_argument("--out-test", default="predictions/test_predictions.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-retrieval", action="store_true", help="Reuse cached retrieval JSONs")
    parser.add_argument(
        "--force-retrieval",
        action="store_true",
        help="Rebuild retrieval JSONs even if cached (use after changing retrieval settings)",
    )
    parser.add_argument(
        "--claim-only",
        action="store_true",
        help="Ablation: skip retrieval and fine-tune on the claim text alone",
    )
    parser.add_argument("--mrr-threshold", type=float, default=0.5, help="Silver relevance threshold")
    parser.add_argument("--results-out", default="results/final_system.json")
    parser.add_argument("--run-test", action="store_true", help="Also predict and score test set (run once at end)")
    args = parser.parse_args()

    set_seed(args.seed)
    data_dir = find_or_download_data_dir(args.data_dir)
    print(f"Using DATA_DIR: {data_dir}")

    summary: dict = {"config": vars(args)}
    if not args.claim_only:
        if not args.skip_retrieval:
            run_hybrid_retrieval(
                data_dir=data_dir,
                out_dir=pathlib.Path(args.retrieval_dir),
                dense_model_name=args.dense_model,
                rerank_model_name=args.rerank_model,
                dense_top_k=args.dense_top_k,
                bm25_top_k=args.bm25_top_k,
                rrf_k=args.rrf_k,
                fuse_top_n=args.fuse_top_n,
                final_top_k=args.final_top_k,
                run_test=args.run_test,
                force=args.force_retrieval,
            )
        summary["dev_retrieval_silver"] = evaluate_dev_retrieval(
            data_dir, pathlib.Path(args.retrieval_dir), threshold=args.mrr_threshold
        )

    summary.update(train_and_predict(args, data_dir))
    results_path = pathlib.Path(args.results_out)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved run summary to {results_path}")
    sys.stdout.flush()

    subprocess.run(
        [
            sys.executable,
            "-u",
            "evaluate_t3.py",
            "--gold",
            str(data_dir / "val_claims_quantemp.json"),
            "--pred",
            args.out_dev,
        ],
        check=True,
    )

    if args.run_test:
        subprocess.run(
            [
                sys.executable,
                "-u",
                "evaluate_t3.py",
                "--gold",
                str(data_dir / "english_test_gold_labels.json"),
                "--pred",
                args.out_test,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
