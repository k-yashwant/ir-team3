"""Single-command end-to-end pipeline for CheckThat! 2025 Task 3.

Works identically on a local GPU machine, Google Colab, or Kaggle:
  1. Auto-detects the dataset locally, in /kaggle/input, or downloads it from
     the course Google Drive folder if missing.
  2. Runs hybrid retrieval + cross-encoder reranking (src/kaggle_retrieve.py).
  3. Fine-tunes DeBERTa-v3 and generates predictions (src/kaggle_classify.py).
  4. Evaluates dev predictions (and test predictions when --run-test is passed).

Usage:
    python run.py                 # train + dev tuning/evaluation
    python run.py --run-test      # final run including test predictions & score
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

DRIVE_FOLDER_ID = "1j62-d7MkVf0_wxAzmRLxl3EchYYRkMn5"


def find_or_download_data_dir(explicit: str | None) -> str:
    """Locate Topic 2/English locally or on Kaggle/Colab, else fetch via gdown."""
    if explicit:
        p = pathlib.Path(explicit)
        if (p / "val_claims_quantemp.json").exists():
            return str(p)
        raise FileNotFoundError(f"val_claims_quantemp.json not found in {explicit}")

    search_roots = [
        pathlib.Path("Topic 2"),
        pathlib.Path("data"),
        pathlib.Path("/kaggle/input"),
        pathlib.Path("/content/drive"),
    ]
    for root in search_roots:
        if root.exists():
            for match in root.rglob("val_claims_quantemp.json"):
                return str(match.parent)

    print(
        f"Dataset not found locally. Downloading course folder ({DRIVE_FOLDER_ID}) via gdown..."
    )
    import gdown  # lazy import so gdown is only needed when downloading

    out_root = pathlib.Path("Topic 2")
    out_root.mkdir(parents=True, exist_ok=True)
    gdown.download_folder(
        id=DRIVE_FOLDER_ID, output=str(out_root), quiet=False, remaining_ok=True
    )

    for match in out_root.rglob("val_claims_quantemp.json"):
        return str(match.parent)

    raise RuntimeError(
        "Dataset download did not produce val_claims_quantemp.json. "
        "Download Topic 2/English manually and pass --data-dir."
    )


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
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
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--out-dev", default="predictions/dev_deberta.csv")
    parser.add_argument("--out-test", default="predictions/test_predictions.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-retrieval", action="store_true", help="Reuse cached retrieval JSONs")
    parser.add_argument("--run-test", action="store_true", help="Also predict and score test set (run once at end)")
    args = parser.parse_args()

    data_dir = find_or_download_data_dir(args.data_dir)
    print(f"Using DATA_DIR: {data_dir}")

    py = sys.executable

    if not args.skip_retrieval:
        retrieve_cmd = [
            py, "src/kaggle_retrieve.py",
            "--data-dir", data_dir,
            "--out-dir", args.retrieval_dir,
            "--dense-model", args.dense_model,
            "--rerank-model", args.rerank_model,
            "--dense-top-k", str(args.dense_top_k),
            "--bm25-top-k", str(args.bm25_top_k),
            "--rrf-k", str(args.rrf_k),
            "--fuse-top-n", str(args.fuse_top_n),
            "--final-top-k", str(args.final_top_k),
            "--seed", str(args.seed),
        ]
        if args.run_test:
            retrieve_cmd.append("--run-test")
        run_step(retrieve_cmd)

    classify_cmd = [
        py, "src/kaggle_classify.py",
        "--data-dir", data_dir,
        "--retrieval-dir", args.retrieval_dir,
        "--model-name", args.model_name,
        "--top-k-evidence", str(args.final_top_k),
        "--max-length", str(args.max_length),
        "--batch-size", str(args.batch_size),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--out-dev", args.out_dev,
        "--out-test", args.out_test,
        "--seed", str(args.seed),
    ]
    if args.run_test:
        classify_cmd.append("--run-test")
    run_step(classify_cmd)

    run_step([
        py, "evaluate_t3.py",
        "--gold", str(pathlib.Path(data_dir) / "val_claims_quantemp.json"),
        "--pred", args.out_dev,
    ])

    if args.run_test:
        run_step([
            py, "evaluate_t3.py",
            "--gold", str(pathlib.Path(data_dir) / "english_test_gold_labels.json"),
            "--pred", args.out_test,
        ])


if __name__ == "__main__":
    main()
