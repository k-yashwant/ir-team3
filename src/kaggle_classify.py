"""Fine-tune a DeBERTa-v3 classifier on (claim, retrieved evidence) for CheckThat! Task 3.

Usage:
    python src/kaggle_classify.py \
        --data-dir "Topic 2/English" \
        --retrieval-dir cache/retrieval_bge_rerank \
        --out-dev predictions/dev_deberta.csv
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

LABELS = ["True", "False", "Conflicting"]
LABEL2ID = {lbl: i for i, lbl in enumerate(LABELS)}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def norm_label(x: str) -> str:
    low = x.strip().lower()
    if low in ("conflicting", "half true/false"):
        return "Conflicting"
    return low.capitalize()


def load_claims(path: pathlib.Path) -> tuple[list[str], list[int] | None]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    claims = [r["claim"] for r in rows]
    labels = [LABEL2ID[norm_label(r["label"])] for r in rows] if "label" in rows[0] else None
    return claims, labels


def load_retrieved_evidence(
    retrieval_path: pathlib.Path | None,
    claims: list[str],
    top_k: int,
) -> list[str]:
    if retrieval_path is None or not retrieval_path.exists():
        return ["" for _ in claims]
    rows = json.loads(retrieval_path.read_text(encoding="utf-8"))
    by_claim = {r["claim"]: r.get("evidences", []) for r in rows}
    out = []
    for c in claims:
        evs = by_claim.get(c, [])[:top_k]
        out.append(" ".join(evs).strip())
    return out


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
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
    return np.vstack(all_probs)


def save_csv(path: pathlib.Path, claims: list[str], pred_ids: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "index": range(len(claims)),
            "claim": claims,
            "verdict": [LABELS[i] for i in pred_ids],
        }
    ).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="Topic 2/English")
    parser.add_argument("--retrieval-dir", default="cache/retrieval_bge_rerank")
    parser.add_argument("--model-name", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    parser.add_argument("--top-k-evidence", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--use-class-weights", action="store_true", default=True)
    parser.add_argument("--no-class-weights", dest="use_class_weights", action="store_false")
    parser.add_argument("--checkpoint-dir", default="checkpoints/deberta_v3")
    parser.add_argument("--out-dev", default="predictions/dev_deberta.csv")
    parser.add_argument("--out-test", default="predictions/test_predictions.csv")
    parser.add_argument("--run-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} | Model: {args.model_name}")

    base = pathlib.Path(args.data_dir)
    ret_dir = pathlib.Path(args.retrieval_dir) if args.retrieval_dir else None

    tr_claims, tr_labels = load_claims(base / "train_claims_quantemp.json")
    dv_claims, dv_labels = load_claims(base / "val_claims_quantemp.json")
    assert tr_labels is not None and dv_labels is not None

    tr_ev = load_retrieved_evidence(
        ret_dir / "train_retrieved.json" if ret_dir else None, tr_claims, args.top_k_evidence
    )
    dv_ev = load_retrieved_evidence(
        ret_dir / "dev_retrieved.json" if ret_dir else None, dv_claims, args.top_k_evidence
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tr_ds = ClaimEvidenceDataset(tr_claims, tr_ev, tr_labels, tokenizer, args.max_length)
    dv_ds = ClaimEvidenceDataset(dv_claims, dv_ev, dv_labels, tokenizer, args.max_length)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    dv_loader = DataLoader(dv_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=2)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(LABELS), ignore_mismatched_sizes=True
    ).to(device)

    if args.use_class_weights:
        counts = np.bincount(tr_labels, minlength=len(LABELS)).astype(np.float32)
        weights = counts.sum() / (len(LABELS) * np.maximum(counts, 1.0))
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
        print(f"Class weights: {dict(zip(LABELS, np.round(weights, 3)))}")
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
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())

        dv_probs = predict_probs(model, dv_loader, device)
        dv_preds = dv_probs.argmax(axis=-1).tolist()
        macro_f1 = f1_score(dv_labels, dv_preds, average="macro")
        print(
            f"Epoch {epoch} | Train Loss: {total_loss / len(tr_loader):.4f} | Dev Macro-F1: {macro_f1:.4f}"
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            save_csv(pathlib.Path(args.out_dev), dv_claims, dv_preds)
            print(f"  -> New best Dev Macro-F1: {best_f1:.4f} (saved to {ckpt_dir} & {args.out_dev})")

    # Final report from best checkpoint
    best_model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    best_probs = predict_probs(best_model, dv_loader, device)
    best_preds = best_probs.argmax(axis=-1).tolist()
    print("\n=== Best Dev Classification Report ===")
    print(
        classification_report(
            dv_labels, best_preds, target_names=LABELS, digits=4
        )
    )

    if args.run_test:
        te_claims, _ = load_claims(base / "test_set_english_claim.json")
        te_ev = load_retrieved_evidence(
            ret_dir / "test_retrieved.json" if ret_dir else None, te_claims, args.top_k_evidence
        )
        te_ds = ClaimEvidenceDataset(te_claims, te_ev, None, tokenizer, args.max_length)
        te_loader = DataLoader(te_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=2)
        te_probs = predict_probs(best_model, te_loader, device)
        te_preds = te_probs.argmax(axis=-1).tolist()
        save_csv(pathlib.Path(args.out_test), te_claims, te_preds)
        print(f"Saved test predictions to {args.out_test}")


if __name__ == "__main__":
    main()
