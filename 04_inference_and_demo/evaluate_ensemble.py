"""
Side-by-Side Held-Out Test Set Evaluator (Baseline Greedy vs. Multi-Model + Corpus LM).

Evaluates strictly on your untouched held-out `local_test_docs.parquet` (4,834 docs)
or `kaggle_mock/` (never on competition `test.csv`):
  1. Baseline: Pure Raw 4-Layer BiLSTM-CTC (Greedy CTC)
  2. Enhanced: BiLSTM-CTC (+ optional Conformer-CTC) + 9.81M Corpus LM (Viterbi Ensemble)

Usage (on Colab GPU):
    python 04_inference_and_demo/evaluate_ensemble.py --limit 500
    python 04_inference_and_demo/evaluate_ensemble.py --conformer /path/to/best_full_9_8m_conformer_ctc.pt --limit 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
for _sub in ("01_eda_and_preprocessing", "02_pilot_experiments", "04_inference_and_demo"):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import modeling_utils as mu
import preprocess_utils as pu
import ctc_beam_lm as cbl

if getattr(pu, "_RFLev", None) is None:
    try:
        from rapidfuzz.distance import Levenshtein as _RFLev
        pu._RFLev = _RFLev
    except ImportError:
        pass
from predict_ensemble_submission import (
    DEFAULT_BILSTM,
    DEFAULT_LM,
    DEFAULT_VOCAB,
    extract_batched_logprobs,
    load_bilstm,
    load_conformer,
)


def greedy_from_lp(lp: np.ndarray, itos: List[str]) -> str:
    if lp.shape[0] == 0:
        return ""
    pids = np.argmax(lp, axis=-1).tolist()
    out, prev = [], -1
    for tok in pids:
        if tok != prev and 4 < tok < len(itos):
            out.append(itos[tok])
        prev = tok
    return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Baseline vs. Ensemble+LM on local_test_docs.parquet.")
    parser.add_argument("--parquet", type=Path, default=ROOT / "processed_splits" / "local_test_docs.parquet")
    parser.add_argument("--bilstm", type=Path, default=DEFAULT_BILSTM)
    parser.add_argument("--conformer", type=Path, default=None)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--lm", type=Path, default=DEFAULT_LM)
    parser.add_argument("--w-bilstm", type=float, default=0.55)
    parser.add_argument("--w-conformer", type=float, default=0.45)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=500, help="Number of held-out test docs to evaluate (None = all 4,834)")
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    if args.limit is not None:
        df = df.iloc[: args.limit].copy()
    docs = df["Franco"].astype(str).tolist()
    refs = df["Egyptian"].astype(str).tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vdata = json.loads(args.vocab.read_text(encoding="utf-8"))
    sv = mu.CharVocab.from_dict(vdata["src_vocab_lower"])
    tv = mu.CharVocab.from_dict(vdata["tgt_vocab"])
    itos, stoi = tv.itos, tv.stoi
    space_idx = stoi[" "]

    lm = cbl.EgyptianCorpusLM(args.lm) if args.lm.exists() else None
    print(f"Evaluating {len(docs):,} held-out local_test docs on {device} | LM={lm is not None}")

    flat_chunks: List[str] = []
    doc_meta: List[Tuple[int, int, List[str]]] = []
    for d in docs:
        ch, seps = pu.chunk_franco_for_inference(d, max_len=224, lowercase=False)
        doc_meta.append((len(flat_chunks), len(ch), seps))
        flat_chunks.extend(ch)

    bilstm = load_bilstm(args.bilstm, len(sv), len(tv), device)
    bilstm_lps = extract_batched_logprobs(bilstm, flat_chunks, sv, device, batch_size=args.batch_size, desc="BiLSTM-CTC")
    del bilstm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_ch = [greedy_from_lp(lp, itos) for lp in bilstm_lps]
    base_preds = [pu.restitch_chunks(base_ch[s : s + n], seps) for s, n, seps in doc_meta]
    b_cer = pu.compute_corpus_cer(base_preds, refs) * 100.0
    b_wer = pu.compute_wer(base_preds, refs) * 100.0
    b_em = pu.compute_exact_match(base_preds, refs) * 100.0
    print(f"\n[1. Baseline Greedy BiLSTM-CTC] CER = {b_cer:.4f}% | WER = {b_wer:.4f}% | EM = {b_em:.2f}%", flush=True)

    model_lps_list = [(bilstm_lps, args.w_bilstm)]
    if args.conformer is not None and args.conformer.exists():
        conf = load_conformer(args.conformer, len(sv), len(tv), device)
        conf_lps = extract_batched_logprobs(conf, flat_chunks, sv, device, batch_size=args.batch_size, desc="Conformer-CTC")
        model_lps_list.append((conf_lps, args.w_conformer))
        del conf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    t0 = time.perf_counter()
    enh_ch: List[str] = []
    for ci in tqdm(range(len(flat_chunks)), desc="Viterbi+LM Decode", unit="chunk", mininterval=1.0):
        weighted = [(lps[ci], w) for lps, w in model_lps_list]
        enh_ch.append(
            cbl.viterbi_multi_model_decode(
                flat_chunks[ci],
                weighted,
                itos,
                stoi,
                space_idx,
                lm=lm,
                beam_per_model=6,
                temp=1.15,
                alpha_word=0.14,
                word_center=10.8,
                alpha_char=0.0,
            )
        )
    enh_preds = [pu.restitch_chunks(enh_ch[s : s + n], seps) for s, n, seps in doc_meta]
    dt = time.perf_counter() - t0

    e_cer = pu.compute_corpus_cer(enh_preds, refs) * 100.0
    e_wer = pu.compute_wer(enh_preds, refs) * 100.0
    e_em = pu.compute_exact_match(enh_preds, refs) * 100.0
    print(f"[2. Enhanced Ensemble + LM]     CER = {e_cer:.4f}% ({e_cer - b_cer:+.4f}%) | WER = {e_wer:.4f}% ({e_wer - b_wer:+.4f}%) | EM = {e_em:.2f}% ({dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
