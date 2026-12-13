"""
Kaggle Hidden-Test Submission Generator — Egyptian Arabizi (Franco) -> Egyptian Arabic.

Reads raw test CSV, runs lossless multi-line chunking + 4-Layer BiLSTM-CTC inference
+ restitching, and writes a Kaggle-ready UTF-8 CSV with exact ID alignment.

Usage:
    python 04_inference_and_demo/predict_submission.py --test test.csv --out submission.csv
    python 04_inference_and_demo/predict_submission.py --test test.csv --sample sample_submission.csv --out submission.csv
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent.parent
for _sub in ("01_eda_and_preprocessing", "02_pilot_experiments"):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd
import torch

import modeling_utils as mu

DEFAULT_CKPT = ROOT / "full_scale_bilstm_ctc" / "final_full_9_8m_bilstm_ctc.pt"
DEFAULT_VOCAB = ROOT / "full_scale_bilstm_ctc" / "vocabs_full_9_8m_bilstm_ctc.json"


def load_model(ckpt_path: Path, vocab_path: Path, device: torch.device):
    """Load saved BiLSTM-CTC weights and vocabularies, auto-inferring layer dims."""
    vdata = json.loads(vocab_path.read_text(encoding="utf-8"))
    src_vocab = mu.CharVocab.from_dict(vdata["src_vocab_lower"])
    tgt_vocab = mu.CharVocab.from_dict(vdata["tgt_vocab"])

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    d_emb = int(state["char_emb.weight"].shape[1])
    d_hid = int(state["rnn.weight_hh_l0"].shape[1])
    num_layers = max(int(m.group(1)) for k in state for m in [re.match(r"rnn\.weight_ih_l(\d+)$", k)] if m) + 1

    model = mu.RecurrentCTCModel(
        len(src_vocab), len(tgt_vocab), feat_mode="char_rich", rnn_type="lstm",
        d_emb=d_emb, d_hid=d_hid, num_layers=num_layers,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, src_vocab, tgt_vocab


def pick_col(df: pd.DataFrame, preferred: list[str], fallback_idx: int) -> str:
    """Return the first matching column name (case-insensitive) or fall back by position."""
    lower_map = {c.lower(): c for c in df.columns}
    for name in preferred:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return df.columns[fallback_idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Kaggle submission CSV from raw Franco test CSV.")
    parser.add_argument("--test", type=Path, required=True, help="Path to Kaggle test.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "submission.csv", help="Output submission CSV path")
    parser.add_argument("--sample", type=Path, default=None, help="Optional sample_submission.csv to match column names")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="Model .pt checkpoint")
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB, help="Vocab .json file")
    parser.add_argument("--batch-size", type=int, default=128, help="Inference chunk batch size")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.ckpt.name} on {device}...")
    model, src_vocab, tgt_vocab = load_model(args.ckpt, args.vocab, device)

    # keep_default_na=False ensures empty cells or literal "nan" stay strings, never floats
    test_df = pd.read_csv(args.test, dtype=str, keep_default_na=False)
    id_col = pick_col(test_df, ["ID", "id"], 0)
    fr_col = pick_col(test_df, ["Franco", "franco", "text", "input"], 1)

    out_id_col, out_tgt_col = id_col, "Egyptian"
    if args.sample is not None and args.sample.exists():
        sample_cols = list(pd.read_csv(args.sample, nrows=1).columns)
        out_id_col, out_tgt_col = sample_cols[0], sample_cols[1]

    docs = test_df[fr_col].tolist()
    print(f"Translating {len(docs):,} documents (cols: {id_col!r} -> {out_id_col!r}, {fr_col!r} -> {out_tgt_col!r})...")

    t0 = time.perf_counter()
    preds = mu.predict_documents_end_to_end(
        lambda ch: mu.predict_chunks_ctc(model, ch, src_vocab, tgt_vocab, device, batch_size=args.batch_size),
        docs,
    )
    # Keep empty inputs strictly empty
    preds = [p if d.strip() else "" for d, p in zip(docs, preds)]
    dt = time.perf_counter() - t0

    sub_df = pd.DataFrame({out_id_col: test_df[id_col], out_tgt_col: preds})
    assert len(sub_df) == len(test_df), "Row count mismatch!"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(args.out, index=False, encoding="utf-8")

    print(f"Saved {len(sub_df):,} predictions to {args.out} in {dt:.1f}s ({len(docs)/max(dt, 1e-6):.1f} docs/s)")
    preview = sub_df.head(3).copy()
    preview[out_tgt_col] = preview[out_tgt_col].str.replace("\n", " / ").str.slice(0, 90)
    print(preview.to_string(index=False))


if __name__ == "__main__":
    main()
