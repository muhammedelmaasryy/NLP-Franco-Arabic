"""
Kaggle Mock Benchmark Evaluator — Pure Raw BiLSTM-CTC Model + Chunking + Regrouping.

Usage:
    python 04_inference_and_demo/evaluate_kaggle_mock.py --limit 100
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent.parent
for _sub in ("01_eda_and_preprocessing", "02_pilot_experiments", "04_inference_and_demo"):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd
import torch

import modeling_utils as mu
import preprocess_utils as pu
from predict_submission import DEFAULT_CKPT, DEFAULT_VOCAB, load_model

MOCK_DIR = ROOT / "kaggle_mock"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pure raw BiLSTM-CTC pipeline on Kaggle Mock CSV.")
    parser.add_argument("--test", type=Path, default=MOCK_DIR / "kaggle_mock_test.csv")
    parser.add_argument("--solution", type=Path, default=MOCK_DIR / "kaggle_mock_solution.csv")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    test_df = pd.read_csv(args.test, dtype=str, keep_default_na=False)
    sol_df = pd.read_csv(args.solution, dtype=str, keep_default_na=False)
    if args.limit:
        test_df = test_df.iloc[: args.limit].copy()
        sol_df = sol_df.iloc[: args.limit].copy()

    docs = test_df["Franco"].tolist()
    refs = sol_df["Egyptian"].tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab = load_model(args.ckpt, args.vocab, device)

    t0 = time.perf_counter()
    preds = mu.predict_documents_end_to_end(
        lambda ch: mu.predict_chunks_ctc(model, ch, src_vocab, tgt_vocab, device, batch_size=args.batch_size),
        docs,
    )
    preds = [p if d.strip() else "" for d, p in zip(docs, preds)]
    dt = time.perf_counter() - t0

    cer = pu.compute_corpus_cer(preds, refs) * 100.0
    wer = pu.compute_wer(preds, refs) * 100.0
    em = pu.compute_exact_match(preds, refs) * 100.0
    print(f"Evaluated {len(docs):,} docs in {dt:.1f}s -> CER={cer:.4f}% | WER={wer:.4f}% | EM={em:.4f}%")


if __name__ == "__main__":
    main()
