"""
Kaggle Competition Solution Generator — Egyptian Arabizi (Franco) -> Egyptian Arabic.

Strictly inference-only (zero training on test data, zero output post-processing):
  1. Read raw test.csv (ID, Franco) with dtype=str & keep_default_na=False.
  2. Split multi-line/long docs into <=224-char chunks preserving exact space/newline seps.
  3. Run pure raw 4-Layer BiLSTM-CTC model (PyTorch FP32 .pt by default, or --onnx INT8).
  4. Regroup predicted chunks with the exact original separators and validate IDs/formatting.

Usage:
    python 04_inference_and_demo/predict_submission.py
    python 04_inference_and_demo/predict_submission.py --onnx
    python 04_inference_and_demo/predict_submission.py --test test.csv --out solution.csv --target-col Egyptian
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable, List, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
for _sub in ("01_eda_and_preprocessing", "02_pilot_experiments"):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import modeling_utils as mu
import preprocess_utils as pu

DEFAULT_TEST = ROOT / "test.csv"
DEFAULT_OUT = ROOT / "solution.csv"
DEFAULT_CKPT = ROOT / "full_scale_bilstm_ctc" / "final_full_9_8m_bilstm_ctc.pt"
DEFAULT_VOCAB = ROOT / "full_scale_bilstm_ctc" / "vocabs_full_9_8m_bilstm_ctc.json"
DEFAULT_ONNX = ROOT / "hf_static_space" / "model" / "bilstm_ctc_int8.onnx"


def load_bilstm_pt(ckpt_path: Path, vocab_path: Path, device: torch.device):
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


def make_chunk_predictor_pt(model, src_vocab, tgt_vocab, device: torch.device, batch_size: int) -> Callable[[Sequence[str]], List[str]]:
    def _predict(chunks: Sequence[str]) -> List[str]:
        preds: List[str] = []
        for start in tqdm(range(0, len(chunks), batch_size), desc="BiLSTM-CTC (FP32)", unit="batch"):
            preds.extend(mu.predict_chunks_ctc(model, chunks[start : start + batch_size], src_vocab, tgt_vocab, device, batch_size=batch_size))
        return preds
    return _predict


def make_chunk_predictor_onnx(onnx_path: Path, vocab_path: Path) -> Callable[[Sequence[str]], List[str]]:
    import onnxruntime as ort

    vdata = json.loads(vocab_path.read_text(encoding="utf-8"))
    src_vocab = mu.CharVocab.from_dict(vdata["src_vocab_lower"])
    tgt_vocab = mu.CharVocab.from_dict(vdata["tgt_vocab"])
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    itos = tgt_vocab.itos

    def _predict(chunks: Sequence[str]) -> List[str]:
        preds: List[str] = []
        for ch in tqdm(chunks, desc="BiLSTM-CTC (INT8 ONNX)", unit="chunk"):
            enc = src_vocab.encode(ch, add_bos_eos=False, lowercase=True)
            if not enc:
                enc = [mu.PAD_IDX]
            ids_np = np.array([enc], dtype=np.int64)
            feats_np = mu.extract_franco_char_features(ch)[None, :, :] if ch else np.zeros((1, 1, 6), dtype=np.float32)
            pred_ids = sess.run(None, {"src_ids": ids_np, "src_feats": feats_np})[0][0].tolist()
            out_chars: List[str] = []
            prev = -1
            for tok in pred_ids:
                if tok != prev and tok > 4 and tok < len(itos):
                    out_chars.append(itos[tok])
                prev = tok
            preds.append("".join(out_chars))
        return preds
    return _predict


def pick_col(df: pd.DataFrame, preferred: list[str], fallback_idx: int) -> str:
    """Return the first matching column name (case-insensitive) or fall back by position."""
    lower_map = {c.lower(): c for c in df.columns}
    for name in preferred:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return df.columns[fallback_idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Kaggle solution CSV using pure raw BiLSTM-CTC (no post-processing).")
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST, help="Path to test CSV (default: test.csv)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output solution CSV path (default: solution.csv)")
    parser.add_argument("--sample", type=Path, default=ROOT / "sample_submission.csv", help="Optional sample_submission.csv to match column names")
    parser.add_argument("--target-col", type=str, default="Egyptian", help="Output target column name if no sample CSV (e.g. Egyptian or Arabic)")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="BiLSTM-CTC .pt checkpoint")
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB, help="Vocab .json file")
    parser.add_argument("--onnx", action="store_true", help="Use quantized INT8 ONNX BiLSTM-CTC for ~4x faster CPU inference")
    parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX, help="Path to ONNX model")
    parser.add_argument("--batch-size", type=int, default=64, help="PyTorch inference batch size (GPU can use 128-256)")
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for quick smoke testing")
    args = parser.parse_args()

    # Read with dtype=str & keep_default_na=False so literal "nan" or blanks never become float NaN
    test_df = pd.read_csv(args.test, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if args.limit is not None:
        test_df = test_df.iloc[: args.limit].copy()

    id_col = pick_col(test_df, ["ID", "id"], 0)
    fr_col = pick_col(test_df, ["Franco", "franco", "text", "input"], 1)

    out_id_col, out_tgt_col = id_col, args.target_col
    if args.sample is not None and args.sample.exists():
        sample_cols = list(pd.read_csv(args.sample, nrows=1, encoding="utf-8-sig").columns)
        if len(sample_cols) >= 2:
            out_id_col, out_tgt_col = sample_cols[0], sample_cols[1]

    if args.onnx:
        print(f"Loading INT8 ONNX BiLSTM-CTC: {args.onnx_path.name} on CPU...")
        chunk_fn = make_chunk_predictor_onnx(args.onnx_path, args.vocab)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading FP32 BiLSTM-CTC: {args.ckpt.name} on {device}...")
        model, src_vocab, tgt_vocab = load_bilstm_pt(args.ckpt, args.vocab, device)
        chunk_fn = make_chunk_predictor_pt(model, src_vocab, tgt_vocab, device, batch_size=args.batch_size)

    docs = test_df[fr_col].tolist()
    print(f"Running pure raw BiLSTM-CTC on {len(docs):,} rows ({id_col!r}->{out_id_col!r}, {fr_col!r}->{out_tgt_col!r})...")

    t0 = time.perf_counter()
    preds = mu.predict_documents_end_to_end(chunk_fn, docs, max_chunk_len=224)
    dt = time.perf_counter() - t0

    sol_df = pd.DataFrame({out_id_col: test_df[id_col].tolist(), out_tgt_col: preds})

    # Strict Kaggle integrity & formatting checks (Note 4)
    assert len(sol_df) == len(test_df), f"Row count mismatch: {len(sol_df)} vs {len(test_df)}"
    assert sol_df[out_id_col].tolist() == test_df[id_col].tolist(), "ID order or values do not match test CSV!"
    assert int(sol_df.isna().sum().sum()) == 0, "Found NaN values in solution DataFrame!"
    nl_in = [d.count("\n") for d in docs]
    nl_out = [p.count("\n") for p in preds]
    nl_matches = sum(a == b for a, b in zip(nl_in, nl_out))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sol_df.to_csv(args.out, index=False, encoding="utf-8")

    print(f"\nSaved {len(sol_df):,} rows to {args.out} in {dt:.1f}s ({len(docs)/max(dt, 1e-6):.2f} docs/s)")
    print(f"Checks PASSED: exact IDs={len(sol_df):,}/{len(test_df):,} | newline-count match={nl_matches:,}/{len(docs):,} | 0 NaNs")
    preview = sol_df.head(3).copy()
    preview[out_tgt_col] = preview[out_tgt_col].str.replace("\n", " / ").str.slice(0, 90)
    print("\nPreview:")
    print(preview.to_string(index=False))


if __name__ == "__main__":
    main()
