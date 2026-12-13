"""
Local Interactive Demo — Egyptian Arabizi (Franco) -> Egyptian Arabic Transliteration.

Loads trained checkpoints from `pilot_runs_colab/` (or any `--ckpt-dir`) and runs
fast CPU/GPU inference (<20 ms/sentence on CPU) via a Gradio web UI or CLI.

Usage:
    python 04_inference_and_demo/demo.py                  # Opens Gradio web UI in browser (http://127.0.0.1:7860)
    python 04_inference_and_demo/demo.py --cli            # Interactive terminal mode
    python 04_inference_and_demo/demo.py --smoke-test     # Verify model loading & inference on sample sentences
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent.parent
for _sub in ("01_eda_and_preprocessing", "02_pilot_experiments"):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

import modeling_utils as mu
import preprocess_utils as pu


def infer_rnn_hparams(state_dict: Dict[str, torch.Tensor]) -> Dict[str, int]:
    """Auto-infer d_emb, d_hid, and num_layers from a RecurrentCTCModel state_dict."""
    d_emb = int(state_dict["char_emb.weight"].shape[1])
    # rnn.weight_hh_l0 has shape [4*d_hid, d_hid] (LSTM) or [3*d_hid, d_hid] (GRU)
    d_hid = int(state_dict["rnn.weight_hh_l0"].shape[1])
    layer_ids = {
        int(m.group(1))
        for k in state_dict
        for m in [re.match(r"rnn\.weight_ih_l(\d+)$", k)]
        if m
    }
    num_layers = (max(layer_ids) + 1) if layer_ids else 3
    return {"d_emb": d_emb, "d_hid": d_hid, "num_layers": num_layers}


def load_rnn_ctc(
    ckpt_path: Path,
    src_vocab_size: int,
    tgt_vocab_size: int,
    rnn_type: str,
    device: torch.device,
) -> mu.RecurrentCTCModel:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    hp = infer_rnn_hparams(state)
    model = mu.RecurrentCTCModel(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        feat_mode="char_rich",
        rnn_type=rnn_type,
        d_emb=hp["d_emb"],
        d_hid=hp["d_hid"],
        num_layers=hp["num_layers"],
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_chunks_ctc_ensemble(
    models: Sequence[mu.RecurrentCTCModel],
    weights: Sequence[float],
    chunks: Sequence[str],
    src_vocab: mu.CharVocab,
    tgt_vocab: mu.CharVocab,
    device: torch.device,
    batch_size: int = 32,
) -> List[str]:
    """Frame-level CTC probability averaging across multiple aligned 2x-upsampled models."""
    preds: List[str] = []
    w_sum = sum(weights)
    norm_w = [w / w_sum for w in weights]

    for start in range(0, len(chunks), batch_size):
        batch_texts = chunks[start : start + batch_size]
        items = []
        for fr in batch_texts:
            if not fr:
                items.append({"src_ids": [mu.UNK_IDX], "tgt_ids": [mu.UNK_IDX], "src_feats": mu.extract_franco_char_features(" ")})
            else:
                items.append({
                    "src_ids": src_vocab.encode(fr, add_bos_eos=False, lowercase=True),
                    "tgt_ids": [mu.UNK_IDX],
                    "src_feats": mu.extract_franco_char_features(fr),
                })
        batch = mu.collate_batch(items)
        src_ids = batch["src_ids"].to(device)
        src_lens = batch["src_lens"].to(device)
        src_feats = batch["src_feats"].to(device)

        avg_probs = None
        out_lens = None
        for m, w in zip(models, norm_w):
            logits, ol = m(src_ids, src_lens, src_feats, None, None)
            probs = logits.float().softmax(dim=-1)
            avg_probs = probs * w if avg_probs is None else (avg_probs + probs * w)
            out_lens = ol

        best_ids = avg_probs.argmax(dim=-1).cpu().tolist()
        out_lens_list = out_lens.cpu().tolist()
        for orig_fr, seq, ol in zip(batch_texts, best_ids, out_lens_list):
            if not orig_fr:
                preds.append("")
                continue
            collapsed: List[int] = []
            prev = -1
            for idx in seq[:ol]:
                if idx != prev and idx != mu.BLANK_IDX:
                    collapsed.append(idx)
                prev = idx
            preds.append(tgt_vocab.decode(collapsed, stop_at_eos=False))
    return preds


class FrancoTransliterator:
    def __init__(self, ckpt_dir: Path, preset: str = "gpu_full_200k", device: Optional[str] = None):
        self.ckpt_dir = Path(ckpt_dir)
        self.preset = preset
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        vocab_path = self.ckpt_dir / f"vocabs_{preset}.json"
        if not vocab_path.exists():
            raise FileNotFoundError(f"Missing vocab file: {vocab_path}")
        vocab_data = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.src_vocab = mu.CharVocab.from_dict(vocab_data["src_vocab_lower"])
        self.tgt_vocab = mu.CharVocab.from_dict(vocab_data["tgt_vocab"])

        self.models: Dict[str, mu.RecurrentCTCModel] = {}
        lstm_path = self.ckpt_dir / f"{preset}_model_bilstm_ctc.pt"
        gru_path = self.ckpt_dir / f"{preset}_feat4_char_rich.pt"

        if lstm_path.exists():
            self.models["BiLSTM-CTC (Best - 6.71% CER)"] = load_rnn_ctc(
                lstm_path, len(self.src_vocab), len(self.tgt_vocab), "lstm", self.device
            )
        if gru_path.exists():
            self.models["BiGRU-CTC (7.08% CER)"] = load_rnn_ctc(
                gru_path, len(self.src_vocab), len(self.tgt_vocab), "gru", self.device
            )
        if not self.models:
            raise FileNotFoundError(f"No .pt checkpoints found in {self.ckpt_dir} for preset '{preset}'")

        self.choices = list(self.models.keys())
        if len(self.models) >= 2:
            self.ensemble_label = "Ensemble: BiLSTM + BiGRU (CTC Prob-Avg)"
            self.choices.append(self.ensemble_label)
        else:
            self.ensemble_label = None

    def transliterate(self, text: str, model_choice: Optional[str] = None) -> tuple[str, float]:
        if not text or not text.strip():
            return "", 0.0
        choice = model_choice or self.choices[0]
        t0 = time.perf_counter()

        if self.ensemble_label and choice == self.ensemble_label:
            model_list = list(self.models.values())
            # Slightly higher weight (0.6 / 0.4) to BiLSTM-CTC since it achieved lower CER
            weights = [0.6, 0.4][: len(model_list)]
            pred = mu.predict_documents_end_to_end(
                lambda ch: predict_chunks_ctc_ensemble(
                    model_list, weights, ch, self.src_vocab, self.tgt_vocab, self.device, batch_size=32
                ),
                [text],
            )[0]
        else:
            model = self.models.get(choice) or next(iter(self.models.values()))
            pred = mu.predict_documents_end_to_end(
                lambda ch: mu.predict_chunks_ctc(model, ch, self.src_vocab, self.tgt_vocab, self.device, batch_size=32),
                [text],
            )[0]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return pred, elapsed_ms


def launch_gradio(engine: FrancoTransliterator, port: int = 7860, share: bool = False) -> None:
    import gradio as gr

    def _run(text: str, model_choice: str):
        pred, ms = engine.transliterate(text, model_choice)
        if not pred:
            return "", "Ready"
        return pred, f"Done in {ms:.1f} ms on {engine.device.type.upper()} ({model_choice})"

    with gr.Blocks(title="Egyptian Franco -> Arabic Demo") as demo:
        gr.Markdown(
            "# Egyptian Arabizi (Franco) → Egyptian Arabic Transliteration\n"
            f"*Loaded from `{engine.ckpt_dir.name}` (`{engine.preset}`) on **{engine.device.type.upper()}** — 100% trained from scratch.*"
        )
        with gr.Row():
            inp = gr.Textbox(
                lines=5,
                label="Franco Input (Single sentence or multi-line paragraph)",
                placeholder="e.g. ezayak ya sa7by, 3amel eh elnaharda?",
            )
            out = gr.Textbox(lines=5, label="Egyptian Arabic Output", rtl=True)

        with gr.Row():
            model_dd = gr.Dropdown(choices=engine.choices, value=engine.choices[0], label="Model")
            btn = gr.Button("Transliterate", variant="primary")
        status = gr.Markdown("Ready")

        btn.click(_run, inputs=[inp, model_dd], outputs=[out, status])
        inp.submit(_run, inputs=[inp, model_dd], outputs=[out, status])

        gr.Examples(
            examples=[
                ["ezayak ya sa7by, 3amel eh elnaharda?"],
                ["ana raye7 el gam3a el sa3a 9 el sob7 w harge3 3ala el 3asr"],
                ["el gaw 7elw awi fi el qahera, ta3ala neshrob 2ahwa"],
                ["el mashroo3 da sha3'al tamam gedan, rabena yostor fi el emte7an"],
                ["masr om el donya w el tarikh beta3ha akbar mn 7000 sana"],
            ],
            inputs=inp,
        )

    demo.launch(server_name="127.0.0.1", server_port=port, share=share, inbrowser=True)


def run_cli(engine: FrancoTransliterator) -> None:
    print(f"Loaded {len(engine.models)} model(s) on {engine.device}. Active: {engine.choices[0]}")
    print("Type Franco text and press Enter (type 'quit' to exit):\n")
    while True:
        try:
            text = input("Franco> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() in {"quit", "exit", "q"}:
            break
        pred, ms = engine.transliterate(text)
        print(f"Arabic> {pred}   [{ms:.1f} ms]\n")


def run_smoke_test(engine: FrancoTransliterator) -> None:
    samples = [
        "ezayak ya sa7by, 3amel eh elnaharda?",
        "ana raye7 el gam3a el sa3a 9 el sob7",
        "el mashroo3 da sha3'al tamam gedan",
    ]
    print(f"Device: {engine.device} | Choices: {engine.choices}")
    for choice in engine.choices:
        print(f"\n--- {choice} ---")
        for s in samples:
            pred, ms = engine.transliterate(s, choice)
            print(f"  [{ms:5.1f} ms] {s}  -->  {pred}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Egyptian Franco -> Arabic Transliteration Demo")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "pilot_runs_colab")
    parser.add_argument("--preset", type=str, default="gpu_full_200k")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--cli", action="store_true", help="Run in interactive terminal mode instead of Gradio UI")
    parser.add_argument("--smoke-test", action="store_true", help="Run a quick non-interactive verification test")
    args = parser.parse_args()

    engine = FrancoTransliterator(args.ckpt_dir, preset=args.preset)
    if args.smoke_test:
        run_smoke_test(engine)
    elif args.cli:
        run_cli(engine)
    else:
        launch_gradio(engine, port=args.port, share=args.share)


if __name__ == "__main__":
    main()
