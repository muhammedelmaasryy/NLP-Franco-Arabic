"""
Enhanced Multi-Model + Corpus LM Solution Generator for Kaggle (`solution.csv`).

Combines:
  1. 4-Layer BiLSTM-CTC (`final_full_9_8m_bilstm_ctc.pt`, 23.14M params)
  2. Optional 6-Layer Character Conformer-CTC (`best_full_9_8m_conformer_ctc.pt`, 20.94M params)
  3. Span-Anchored Viterbi Log-Linear Decoding + 9.81M-Chunk Egyptian Corpus Word/Char LM
     (`egyptian_train_lm.pkl`, built strictly from `train_chunks.parquet` — zero external data!)

Strictly inference-only: zero training on `test.csv`, zero rule-based post-processing.

Usage (on Colab GPU or local):
    python 04_inference_and_demo/predict_ensemble_submission.py --test test.csv --out solution.csv
    python 04_inference_and_demo/predict_ensemble_submission.py --test test.csv --conformer best_full_9_8m_conformer_ctc.pt --out solution.csv
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
for _sub in ("01_eda_and_preprocessing", "02_pilot_experiments"):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import modeling_utils as mu
import preprocess_utils as pu
import ctc_beam_lm as cbl

DEFAULT_TEST = ROOT / "test.csv"
DEFAULT_OUT = ROOT / "solution.csv"
DEFAULT_BILSTM = ROOT / "full_scale_bilstm_ctc" / "final_full_9_8m_bilstm_ctc.pt"
DEFAULT_VOCAB = ROOT / "full_scale_bilstm_ctc" / "vocabs_full_9_8m_bilstm_ctc.json"
DEFAULT_LM = ROOT / "full_scale_bilstm_ctc" / "egyptian_train_lm.pkl"


def load_bilstm(ckpt_path: Path, src_len: int, tgt_len: int, device: torch.device) -> mu.RecurrentCTCModel:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    d_emb = int(state["char_emb.weight"].shape[1])
    d_hid = int(state["rnn.weight_hh_l0"].shape[1])
    num_layers = max(int(m.group(1)) for k in state for m in [re.match(r"rnn\.weight_ih_l(\d+)$", k)] if m) + 1
    model = mu.RecurrentCTCModel(
        src_len, tgt_len, feat_mode="char_rich", rnn_type="lstm",
        d_emb=d_emb, d_hid=d_hid, num_layers=num_layers,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_conformer(ckpt_path: Path, src_len: int, tgt_len: int, device: torch.device) -> mu.CharConformerCTCModel:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    d_model = int(state["char_emb.weight"].shape[1])
    layer_ids = {int(m.group(1)) for k in state for m in [re.match(r"layers\.(\d+)\.", k)] if m}
    num_layers = (max(layer_ids) + 1) if layer_ids else 6
    conv_kernel = int(state["layers.0.conv_dw.weight"].shape[-1])
    # Infer nhead safely: default 6 for d_model=384, 8 for 256/512
    nhead = 6 if d_model % 6 == 0 and d_model == 384 else (8 if d_model % 8 == 0 else 4)
    model = mu.CharConformerCTCModel(
        src_len, tgt_len, d_model=d_model, nhead=nhead, num_layers=num_layers, conv_kernel=conv_kernel,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def extract_batched_logprobs(
    model: torch.nn.Module,
    chunks: Sequence[str],
    src_vocab: mu.CharVocab,
    device: torch.device,
    batch_size: int = 256,
    desc: str = "LogProbs",
) -> List[np.ndarray]:
    """Compute per-chunk float32 log_softmax matrices `(2*T_i, V)` batched & length-sorted on GPU/CPU."""
    model.eval()
    amp_dtype, _ = mu.get_amp_config(device)
    out_lps: List[Optional[np.ndarray]] = [None] * len(chunks)
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))

    for s in tqdm(range(0, len(order), batch_size), desc=desc, unit="batch"):
        idxs = order[s : s + batch_size]
        sub = [chunks[i] for i in idxs]
        enc = [src_vocab.encode(c, add_bos_eos=False, lowercase=True) for c in sub]
        lens = [max(1, len(x)) for x in enc]
        max_s = max(lens)

        src_ids = torch.full((len(sub), max_s), mu.PAD_IDX, dtype=torch.long, device=device)
        feats_np = np.zeros((len(sub), max_s, 6), dtype=np.float32)
        for bi, (c, seq) in enumerate(zip(sub, enc)):
            if seq:
                src_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            if c:
                feats_np[bi, : len(c)] = mu.extract_franco_char_features(c)

        src_feats = torch.from_numpy(feats_np).to(device)
        src_lens = torch.tensor(lens, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, out_lens = model(src_ids, src_lens, src_feats)
            lps = F.log_softmax(logits.float(), dim=-1).cpu().numpy()

        for bi, orig_i in enumerate(idxs):
            if not chunks[orig_i]:
                out_lps[orig_i] = np.zeros((0, lps.shape[-1]), dtype=np.float32)
            else:
                out_lps[orig_i] = lps[bi, : int(out_lens[bi])]

    return out_lps  # type: ignore


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhanced BiLSTM + Conformer + Corpus LM Viterbi Kaggle runner.")
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sample", type=Path, default=ROOT / "sample_submission.csv")
    parser.add_argument("--target-col", type=str, default="Egyptian")
    parser.add_argument("--bilstm", type=Path, default=DEFAULT_BILSTM)
    parser.add_argument("--conformer", type=Path, default=None, help="Optional Conformer-CTC .pt checkpoint")
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--lm", type=Path, default=DEFAULT_LM)
    parser.add_argument("--w-bilstm", type=float, default=0.55)
    parser.add_argument("--w-conformer", type=float, default=0.45)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vdata = json.loads(args.vocab.read_text(encoding="utf-8"))
    src_vocab = mu.CharVocab.from_dict(vdata["src_vocab_lower"])
    tgt_vocab = mu.CharVocab.from_dict(vdata["tgt_vocab"])
    itos, stoi = tgt_vocab.itos, tgt_vocab.stoi
    space_idx = stoi[" "]

    lm = cbl.EgyptianCorpusLM(args.lm) if args.lm.exists() else None
    print(f"Device: {device} | Corpus LM loaded: {lm is not None}")

    test_df = pd.read_csv(args.test, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if args.limit is not None:
        test_df = test_df.iloc[: args.limit].copy()

    id_col = next((c for c in test_df.columns if c.lower() == "id"), test_df.columns[0])
    fr_col = next((c for c in test_df.columns if c.lower() in ("franco", "text", "input")), test_df.columns[1])
    out_id_col, out_tgt_col = id_col, args.target_col
    if args.sample is not None and args.sample.exists():
        scols = list(pd.read_csv(args.sample, nrows=1, encoding="utf-8-sig").columns)
        if len(scols) >= 2:
            out_id_col, out_tgt_col = scols[0], scols[1]

    docs = test_df[fr_col].tolist()
    flat_chunks: List[str] = []
    doc_meta: List[Tuple[int, int, List[str]]] = []
    for d in docs:
        ch, seps = pu.chunk_franco_for_inference(d, max_len=224, lowercase=False)
        doc_meta.append((len(flat_chunks), len(ch), seps))
        flat_chunks.extend(ch)
    print(f"Chunked {len(docs):,} docs -> {len(flat_chunks):,} chunks (max 224 chars).")

    t0 = time.perf_counter()
    print(f"Running BiLSTM-CTC ({args.bilstm.name})...")
    bilstm = load_bilstm(args.bilstm, len(src_vocab), len(tgt_vocab), device)
    model_lps_list: List[Tuple[List[np.ndarray], float]] = [
        (extract_batched_logprobs(bilstm, flat_chunks, src_vocab, device, batch_size=args.batch_size, desc="BiLSTM-CTC"), args.w_bilstm)
    ]
    del bilstm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.conformer is not None and args.conformer.exists():
        print(f"Running Conformer-CTC ({args.conformer.name})...")
        conf = load_conformer(args.conformer, len(src_vocab), len(tgt_vocab), device)
        model_lps_list.append(
            (extract_batched_logprobs(conf, flat_chunks, src_vocab, device, batch_size=args.batch_size, desc="Conformer-CTC"), args.w_conformer)
        )
        del conf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("Decoding with Span-Anchored Viterbi Log-Linear Ensemble + Corpus LM...")
    chunk_preds: List[str] = []
    for ci in tqdm(range(len(flat_chunks)), desc="Viterbi+LM Decode", unit="chunk"):
        weighted = [(lps[ci], w) for lps, w in model_lps_list]
        chunk_preds.append(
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

    preds = [pu.restitch_chunks(chunk_preds[s : s + n], seps) for s, n, seps in doc_meta]
    dt = time.perf_counter() - t0

    sol_df = pd.DataFrame({out_id_col: test_df[id_col].tolist(), out_tgt_col: preds})
    assert len(sol_df) == len(test_df), "Row count mismatch!"
    assert sol_df[out_id_col].tolist() == test_df[id_col].tolist(), "ID mismatch!"
    assert int(sol_df.isna().sum().sum()) == 0, "NaNs found!"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sol_df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"\nDONE in {dt:.1f}s -> Saved {len(sol_df):,} rows to {args.out}")


if __name__ == "__main__":
    main()
