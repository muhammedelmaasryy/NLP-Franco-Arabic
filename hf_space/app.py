"""
Hugging Face Spaces & Local Web Server — Egyptian Arabizi (Franco) -> Egyptian Arabic.

Serves a custom UI built with FastAPI + Uvicorn (port 7860, zero Gradio share links).
Automatically loads the 9.81M Full-Scale BiLSTM-CTC checkpoint and auto-infers model
dimensions from the state_dict.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import modeling_utils as mu
import preprocess_utils as pu

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# Locate model weights: prefer self-contained hf_space/model/, fallback to ../full_scale_bilstm_ctc/
MODEL_CANDIDATES = [
    BASE_DIR / "model" / "final_full_9_8m_bilstm_ctc.pt",
    BASE_DIR.parent / "full_scale_bilstm_ctc" / "final_full_9_8m_bilstm_ctc.pt",
]
VOCAB_CANDIDATES = [
    BASE_DIR / "model" / "vocabs_full_9_8m_bilstm_ctc.json",
    BASE_DIR.parent / "full_scale_bilstm_ctc" / "vocabs_full_9_8m_bilstm_ctc.json",
]


def _resolve_existing(candidates: List[Path], label: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {label}. Searched: {[str(c) for c in candidates]}")


def infer_rnn_hparams(state_dict: Dict[str, torch.Tensor]) -> Dict[str, int]:
    d_emb = int(state_dict["char_emb.weight"].shape[1])
    d_hid = int(state_dict["rnn.weight_hh_l0"].shape[1])
    layer_ids = {
        int(m.group(1))
        for k in state_dict
        for m in [re.match(r"rnn\.weight_ih_l(\d+)$", k)]
        if m
    }
    num_layers = (max(layer_ids) + 1) if layer_ids else 4
    return {"d_emb": d_emb, "d_hid": d_hid, "num_layers": num_layers}


class TransliterationEngine:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = _resolve_existing(MODEL_CANDIDATES, "model checkpoint (.pt)")
        self.vocab_path = _resolve_existing(VOCAB_CANDIDATES, "vocab file (.json)")

        vocab_data = json.loads(self.vocab_path.read_text(encoding="utf-8"))
        self.src_vocab = mu.CharVocab.from_dict(vocab_data["src_vocab_lower"])
        self.tgt_vocab = mu.CharVocab.from_dict(vocab_data["tgt_vocab"])

        state = torch.load(self.model_path, map_location=self.device, weights_only=True)
        self.hparams = infer_rnn_hparams(state)
        self.model = mu.RecurrentCTCModel(
            src_vocab_size=len(self.src_vocab),
            tgt_vocab_size=len(self.tgt_vocab),
            feat_mode="char_rich",
            rnn_type="lstm",
            d_emb=self.hparams["d_emb"],
            d_hid=self.hparams["d_hid"],
            num_layers=self.hparams["num_layers"],
        ).to(self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.num_params = mu.count_parameters(self.model)

    @torch.no_grad()
    def transliterate(self, text: str) -> Dict:
        if not text or not text.strip():
            return {
                "arabic": "",
                "latency_ms": 0.0,
                "input_chars": 0,
                "output_chars": 0,
                "chunks": 0,
            }

        t0 = time.perf_counter()
        chunks, _ = pu.chunk_franco_for_inference(text, max_len=224, lowercase=False)
        arabic = mu.predict_documents_end_to_end(
            lambda ch: mu.predict_chunks_ctc(self.model, ch, self.src_vocab, self.tgt_vocab, self.device, batch_size=32),
            [text],
        )[0]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "arabic": arabic,
            "latency_ms": latency_ms,
            "input_chars": len(text),
            "output_chars": len(arabic),
            "chunks": len(chunks),
        }


app = FastAPI(title="Egyptian Franco to Arabic Transliterator", version="1.0.0")
engine = TransliterationEngine()

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class TransliterateRequest(BaseModel):
    text: str = Field(..., max_length=20000, description="Egyptian Arabizi (Franco) input text")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": engine.device.type,
        "params": engine.num_params,
        "hparams": engine.hparams,
        "model_file": engine.model_path.name,
    }


@app.post("/api/transliterate")
def api_transliterate(req: TransliterateRequest):
    try:
        return engine.transliterate(req.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=False)
