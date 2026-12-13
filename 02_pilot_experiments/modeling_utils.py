"""
Modular Feature Extraction, Vocabularies, Neural Models (BiGRU-CTC, BiLSTM-CTC,
Char Transformer Seq2Seq), Beam Search, End-to-End Document Evaluation, and
3-Way Character-Level Ensemble Voting for Egyptian Arabizi -> Egyptian Arabic.

Strictly zero external data or pretrained weights.
"""

from __future__ import annotations

import difflib
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_PREP_DIR = Path(__file__).resolve().parent.parent / "01_eda_and_preprocessing"
if _PREP_DIR.exists() and str(_PREP_DIR) not in sys.path:
    sys.path.insert(0, str(_PREP_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler

import preprocess_utils as pu

# ==============================================================================
# 1. Special Token Indices & Vocabularies (Built Strictly from Train Data)
# ==============================================================================
BLANK_IDX = 0   # CTC blank
PAD_IDX = 1     # Padding for both CTC inputs & Seq2Seq
UNK_IDX = 2     # Unknown char
BOS_IDX = 3     # Seq2Seq start-of-sequence
EOS_IDX = 4     # Seq2Seq end-of-sequence

SPECIAL_TOKENS = ["<blank>", "<pad>", "<unk>", "<bos>", "<eos>"]

# 1-to-1 ASCII lowercasing (avoids Unicode length expansion like Turkish 'İ'.lower() -> 2 chars!)
_ASCII_LOWER = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"
)


class CharVocab:
    def __init__(self, itos: Optional[List[str]] = None):
        self.itos: List[str] = list(itos) if itos is not None else list(SPECIAL_TOKENS)
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.itos)}

    @classmethod
    def build(
        cls, texts: Iterable[str], min_freq: int = 20, lowercase: bool = False
    ) -> "CharVocab":
        counts: Counter = Counter()
        for t in texts:
            counts.update(t.translate(_ASCII_LOWER) if lowercase else t)
        itos = list(SPECIAL_TOKENS)
        for ch, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if c >= min_freq and ch not in SPECIAL_TOKENS:
                itos.append(ch)
        return cls(itos)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(
        self, text: str, add_bos_eos: bool = False, lowercase: bool = False
    ) -> List[int]:
        s = text.translate(_ASCII_LOWER) if lowercase else text
        stoi = self.stoi
        ids = [stoi.get(ch, UNK_IDX) for ch in s]
        if add_bos_eos:
            return [BOS_IDX] + ids + [EOS_IDX]
        return ids

    def decode(self, ids: Sequence[int], stop_at_eos: bool = True) -> str:
        out: List[str] = []
        itos = self.itos
        n = len(itos)
        for idx in ids:
            if stop_at_eos and idx == EOS_IDX:
                break
            if idx in (BLANK_IDX, PAD_IDX, BOS_IDX, EOS_IDX):
                continue
            if idx == UNK_IDX or idx >= n:
                continue
            out.append(itos[idx])
        return "".join(out)

    def to_dict(self) -> Dict:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, d: Dict) -> "CharVocab":
        return cls(d["itos"])


class CharNGramExtractor:
    """
    Indexed Character Bigram & Trigram extractor built strictly from training Franco strings.
    At every character position t, provides:
      - bigram_id:  index of s[t:t+2] (with end marker '$')
      - trigram_id: index of s[t-1:t+2] (with start '^' and end '$')
    """

    def __init__(
        self,
        bigram_itos: Optional[List[str]] = None,
        trigram_itos: Optional[List[str]] = None,
    ):
        self.bigram_itos = list(bigram_itos) if bigram_itos is not None else ["<unk>"]
        self.trigram_itos = list(trigram_itos) if trigram_itos is not None else ["<unk>"]
        self.bi_stoi = {g: i for i, g in enumerate(self.bigram_itos)}
        self.tri_stoi = {g: i for i, g in enumerate(self.trigram_itos)}

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        min_freq: int = 25,
        max_bigrams: int = 3000,
        max_trigrams: int = 8000,
    ) -> "CharNGramExtractor":
        bi_c: Counter = Counter()
        tri_c: Counter = Counter()
        for t in texts:
            s = "^" + t.translate(_ASCII_LOWER) + "$"
            n = len(t)
            for i in range(n):
                bi_c[s[i + 1 : i + 3]] += 1
                tri_c[s[i : i + 3]] += 1
        bi_itos = ["<unk>"] + [g for g, c in bi_c.most_common(max_bigrams) if c >= min_freq]
        tri_itos = ["<unk>"] + [g for g, c in tri_c.most_common(max_trigrams) if c >= min_freq]
        return cls(bi_itos, tri_itos)

    def encode_ngrams(self, text: str) -> Tuple[List[int], List[int]]:
        s = "^" + text.translate(_ASCII_LOWER) + "$"
        n = len(text)
        bi_get = self.bi_stoi.get
        tri_get = self.tri_stoi.get
        bi_ids = [bi_get(s[i + 1 : i + 3], 0) for i in range(n)]
        tri_ids = [tri_get(s[i : i + 3], 0) for i in range(n)]
        return bi_ids, tri_ids

    def to_dict(self) -> Dict:
        return {"bigram_itos": self.bigram_itos, "trigram_itos": self.trigram_itos}

    @classmethod
    def from_dict(cls, d: Dict) -> "CharNGramExtractor":
        return cls(d["bigram_itos"], d["trigram_itos"])


# ==============================================================================
# 2. Explicit 6-Dim Per-Character Linguistic Features (TA Note 6)
# ==============================================================================
_RE_APOSTROPHE_DIGRAPH = re.compile(r"[235679]'")
_RE_LATIN_WORD = re.compile(r"[A-Za-z]")


def extract_franco_char_features(text: str) -> np.ndarray:
    """
    Returns float32 array of shape (len(text), 6):
      f0: is_uppercase
      f1: is_standalone_number_token (e.g. 2021 -> Arabic digits ٢٠٢١)
      f2: is_arabizi_phonetic_digit (digit 2..9 inside a Latin word, e.g. 3amel -> ع)
      f3: is_apostrophe_digraph (both chars of 2', 3', 5', 6', 7', 9')
      f4: is_word_start
      f5: is_word_end
    """
    n = len(text)
    feats = np.zeros((n, 6), dtype=np.float32)
    if n == 0:
        return feats

    # f0, f4, f5
    for i, ch in enumerate(text):
        if "A" <= ch <= "Z":
            feats[i, 0] = 1.0
        if ch != " ":
            if i == 0 or text[i - 1] == " ":
                feats[i, 4] = 1.0
            if i == n - 1 or text[i + 1] == " ":
                feats[i, 5] = 1.0

    # f1: standalone number spans
    for m in pu.RE_STANDALONE_NUM.finditer(text):
        s_idx, e_idx = m.span(1)
        feats[s_idx:e_idx, 1] = 1.0

    # f2: Arabizi phonetic digits inside mixed Latin+digit tokens
    i = 0
    while i < n:
        if text[i] == " ":
            i += 1
            continue
        j = text.find(" ", i)
        if j == -1:
            j = n
        tok = text[i:j]
        if _RE_LATIN_WORD.search(tok):
            for k in range(i, j):
                if "2" <= text[k] <= "9":
                    feats[k, 2] = 1.0
        i = j + 1

    # f3: apostrophe digraphs (2', 3', 5', 6', 7', 9')
    for m in _RE_APOSTROPHE_DIGRAPH.finditer(text):
        s_idx, e_idx = m.span()
        feats[s_idx:e_idx, 3] = 1.0

    return feats


# ==============================================================================
# 3. Length-Bucketed Sampler, Datasets & Collates
# ==============================================================================
class BucketBatchSampler(Sampler[List[int]]):
    """Groups sequences of similar length into batches to minimize GPU padding waste."""

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        shuffle: bool = True,
        bucket_mult: int = 20,
        seed: int = 42,
    ):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.bucket_size = max(batch_size, batch_size * bucket_mult)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        n = len(self.lengths)
        indices = list(range(n))
        if self.shuffle:
            rng.shuffle(indices)
            batches = []
            for start in range(0, n, self.bucket_size):
                chunk = indices[start : start + self.bucket_size]
                chunk.sort(key=lambda idx: self.lengths[idx])
                for b_start in range(0, len(chunk), self.batch_size):
                    batches.append(chunk[b_start : b_start + self.batch_size])
            rng.shuffle(batches)
            yield from batches
        else:
            indices.sort(key=lambda idx: self.lengths[idx])
            for b_start in range(0, n, self.batch_size):
                yield indices[b_start : b_start + self.batch_size]

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


class TransliterationDataset(Dataset):
    def __init__(
        self,
        franco_list: Sequence[str],
        egyptian_list: Sequence[str],
        src_vocab: CharVocab,
        tgt_vocab: CharVocab,
        feat_mode: str = "char_rich",
        ngram_extractor: Optional[CharNGramExtractor] = None,
        add_tgt_bos_eos: bool = False,
        tashkeel_mode: str = "keep_all",
    ):
        self.franco_list = list(franco_list)
        self.egyptian_list = list(egyptian_list)
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.feat_mode = feat_mode
        self.ngram_extractor = ngram_extractor
        self.add_tgt_bos_eos = add_tgt_bos_eos
        self.tashkeel_mode = tashkeel_mode

    def __len__(self) -> int:
        return len(self.franco_list)

    def _apply_tashkeel(self, s: str) -> str:
        if self.tashkeel_mode == "keep_tanween_fath_only":
            return pu.strip_tashkeel(s, keep_tanween_fath=True)
        if self.tashkeel_mode == "strip_all":
            return pu.strip_tashkeel(s, keep_tanween_fath=False)
        return s

    def __getitem__(self, idx: int) -> Dict:
        fr = self.franco_list[idx]
        eg = self._apply_tashkeel(self.egyptian_list[idx])

        # Lowercase char lookup when using char_rich (case is preserved in f0!) or char_ngram
        use_lower = self.feat_mode in ("char_rich", "char_ngram")
        src_ids = self.src_vocab.encode(fr, add_bos_eos=False, lowercase=use_lower)
        tgt_ids = self.tgt_vocab.encode(eg, add_bos_eos=self.add_tgt_bos_eos, lowercase=False)

        item = {"src_ids": src_ids, "tgt_ids": tgt_ids}
        if self.feat_mode == "char_rich":
            item["src_feats"] = extract_franco_char_features(fr)
        elif self.feat_mode == "char_ngram" and self.ngram_extractor is not None:
            bi, tri = self.ngram_extractor.encode_ngrams(fr)
            item["bi_ids"] = bi
            item["tri_ids"] = tri
        return item


def collate_batch(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    bsz = len(batch)
    src_lens = [len(x["src_ids"]) for x in batch]
    tgt_lens = [len(x["tgt_ids"]) for x in batch]
    max_s = max(src_lens)
    max_t = max(tgt_lens)

    src_ids = torch.full((bsz, max_s), PAD_IDX, dtype=torch.long)
    tgt_ids = torch.full((bsz, max_t), PAD_IDX, dtype=torch.long)

    has_feats = "src_feats" in batch[0]
    has_ngrams = "bi_ids" in batch[0]

    src_feats = torch.zeros((bsz, max_s, 6), dtype=torch.float32) if has_feats else None
    bi_ids = torch.zeros((bsz, max_s), dtype=torch.long) if has_ngrams else None
    tri_ids = torch.zeros((bsz, max_s), dtype=torch.long) if has_ngrams else None

    for i, item in enumerate(batch):
        sl = len(item["src_ids"])
        tl = len(item["tgt_ids"])
        src_ids[i, :sl] = torch.tensor(item["src_ids"], dtype=torch.long)
        tgt_ids[i, :tl] = torch.tensor(item["tgt_ids"], dtype=torch.long)
        if has_feats:
            src_feats[i, :sl] = torch.from_numpy(item["src_feats"])
        if has_ngrams:
            bi_ids[i, :sl] = torch.tensor(item["bi_ids"], dtype=torch.long)
            tri_ids[i, :sl] = torch.tensor(item["tri_ids"], dtype=torch.long)

    out = {
        "src_ids": src_ids,
        "src_lens": torch.tensor(src_lens, dtype=torch.long),
        "tgt_ids": tgt_ids,
        "tgt_lens": torch.tensor(tgt_lens, dtype=torch.long),
    }
    if has_feats:
        out["src_feats"] = src_feats
    if has_ngrams:
        out["bi_ids"] = bi_ids
        out["tri_ids"] = tri_ids
    return out


# ==============================================================================
# 4. Feature Rep 1 Baseline: Word-Level Statistical Lexicon + Char Fallback
# ==============================================================================
_FALLBACK_CHAR_MAP = {
    "3'": "غ", "7'": "خ", "5'": "خ", "6'": "ظ", "9'": "ض", "2'": "أ",
    "sh": "ش", "ch": "ش", "kh": "خ", "gh": "غ", "th": "ث", "ph": "ف", "ee": "ي", "oo": "و", "ou": "و",
    "2": "ا", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "ق", "9": "ص",
    "a": "ا", "b": "ب", "c": "ك", "d": "د", "e": "ي", "f": "ف", "g": "ج",
    "h": "ه", "i": "ي", "j": "ج", "k": "ك", "l": "ل", "m": "م", "n": "ن",
    "o": "و", "p": "ب", "q": "ق", "r": "ر", "s": "س", "t": "ت", "u": "و",
    "v": "ف", "w": "و", "x": "كس", "y": "ي", "z": "ز",
    ",": "،", "?": "؟", ";": "؛",
}


class WordLexiconTransliterator:
    """Word-level statistical lookup baseline (strictly trained on provided training chunks)."""

    def __init__(self, tashkeel_mode: str = "keep_all"):
        self.tashkeel_mode = tashkeel_mode
        self.word_map: Dict[str, str] = {}
        self.oov_count = 0
        self.total_toks = 0

    def fit(self, fr_chunks: Sequence[str], eg_chunks: Sequence[str]) -> "WordLexiconTransliterator":
        pair_counts: Dict[str, Counter] = defaultdict(Counter)
        for fr, eg in zip(fr_chunks, eg_chunks):
            if self.tashkeel_mode == "keep_tanween_fath_only":
                eg = pu.strip_tashkeel(eg, keep_tanween_fath=True)
            elif self.tashkeel_mode == "strip_all":
                eg = pu.strip_tashkeel(eg, keep_tanween_fath=False)
            fw = fr.split()
            ew = eg.split()
            if len(fw) == len(ew):
                for ftok, etok in zip(fw, ew):
                    _, fc, _ = pu._split_token_punct(ftok)
                    _, ec, _ = pu._split_token_punct(etok)
                    if fc and ec:
                        pair_counts[fc.lower()][ec] += 1
        self.word_map = {w: cnt.most_common(1)[0][0] for w, cnt in pair_counts.items()}
        return self

    def _fallback_word(self, word: str) -> str:
        s = word.lower()
        if s.isdigit():
            return s.translate(pu.WESTERN_TO_EASTERN)
        out: List[str] = []
        i = 0
        n = len(s)
        while i < n:
            if i + 2 <= n and s[i : i + 2] in _FALLBACK_CHAR_MAP:
                out.append(_FALLBACK_CHAR_MAP[s[i : i + 2]])
                i += 2
            else:
                ch = s[i]
                if "0" <= ch <= "9":
                    out.append(ch.translate(pu.WESTERN_TO_EASTERN))
                else:
                    out.append(_FALLBACK_CHAR_MAP.get(ch, ch))
                i += 1
        return "".join(out)

    def predict_chunks(self, fr_chunks: Sequence[str]) -> List[str]:
        preds: List[str] = []
        wmap = self.word_map
        for chunk in fr_chunks:
            out_toks: List[str] = []
            for tok in chunk.split():
                lead, core, trail = pu._split_token_punct(tok)
                lead_ar = lead.translate(pu.EG_SMART_NORM)
                trail_ar = trail.replace(",", "،").replace("?", "؟").replace(";", "؛").translate(pu.EG_SMART_NORM)
                if not core:
                    out_toks.append(lead_ar + trail_ar)
                    continue
                self.total_toks += 1
                if re.fullmatch(r"[0-9]+(?:[.,:/-][0-9]+)*", core):
                    mapped = core.translate(pu.WESTERN_TO_EASTERN)
                else:
                    key = core.lower()
                    if key in wmap:
                        mapped = wmap[key]
                    else:
                        self.oov_count += 1
                        mapped = self._fallback_word(core)
                out_toks.append(lead_ar + mapped + trail_ar)
            preds.append(" ".join(out_toks))
        return preds


# ==============================================================================
# 5. Neural Model Family A: BiGRU-CTC & BiLSTM-CTC (2x Temporal Upsampling)
# ==============================================================================
class RecurrentCTCModel(nn.Module):
    """
    Bidirectional GRU / LSTM + 2x Temporal Upsampler + CTC Head.
    Supports 3 input feature modes on the exact same backbone:
      - "char_only":  pure trainable character embeddings
      - "char_ngram": char + char-2gram + char-3gram trainable embeddings
      - "char_rich":  lowercase char emb + 6-dim explicit linguistic features + Conv1d(k=3)
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        feat_mode: str = "char_rich",
        rnn_type: str = "gru",
        d_emb: int = 128,
        d_hid: int = 256,
        num_layers: int = 3,
        dropout: float = 0.15,
        bi_vocab_size: int = 1,
        tri_vocab_size: int = 1,
    ):
        super().__init__()
        self.feat_mode = feat_mode
        self.rnn_type = rnn_type.lower()
        self.d_hid = d_hid

        self.char_emb = nn.Embedding(src_vocab_size, d_emb, padding_idx=PAD_IDX)

        if feat_mode == "char_ngram":
            self.bi_emb = nn.Embedding(bi_vocab_size, d_emb // 2, padding_idx=0)
            self.tri_emb = nn.Embedding(tri_vocab_size, d_emb // 2, padding_idx=0)
            rnn_in = d_emb * 2
        elif feat_mode == "char_rich":
            self.feat_proj = nn.Linear(6, d_emb)
            self.local_conv = nn.Sequential(
                nn.Conv1d(d_emb, d_emb, kernel_size=3, padding=1),
                nn.GELU(),
            )
            rnn_in = d_emb
        else:
            rnn_in = d_emb

        self.in_drop = nn.Dropout(dropout)
        rnn_cls = nn.GRU if self.rnn_type == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=rnn_in,
            hidden_size=d_hid,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # 2x Temporal Upsampler: guarantees T_out = 2*T_in >= len(egyptian) + repeats (0.00% CTC overflow!)
        self.upsample_proj = nn.Linear(d_hid * 2, d_hid * 2)
        self.out_norm = nn.LayerNorm(d_hid)
        self.out_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_hid, tgt_vocab_size)
        # Anti-blank CTC initialization: prevents early all-<blank> collapse
        with torch.no_grad():
            self.classifier.bias.zero_()
            self.classifier.bias[BLANK_IDX] = -3.0

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        src_feats: Optional[torch.Tensor] = None,
        bi_ids: Optional[torch.Tensor] = None,
        tri_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.char_emb(src_ids)
        if self.feat_mode == "char_ngram" and bi_ids is not None and tri_ids is not None:
            x = torch.cat([x, self.bi_emb(bi_ids), self.tri_emb(tri_ids)], dim=-1)
        elif self.feat_mode == "char_rich" and src_feats is not None:
            x = x + self.feat_proj(src_feats)
            x = x + self.local_conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.in_drop(x)

        packed = nn.utils.rnn.pack_padded_sequence(
            x, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=src_ids.size(1)
        )
        # 2x upsample along time: (B, T, 2*H) -> (B, 2*T, H)
        bsz, seq_t, _ = h.shape
        up = self.upsample_proj(h).view(bsz, seq_t * 2, self.d_hid)
        up = self.out_drop(F.gelu(self.out_norm(up)))
        logits = self.classifier(up)
        return logits, src_lens * 2


def ctc_greedy_decode(
    logits: torch.Tensor, out_lens: torch.Tensor, tgt_vocab: CharVocab
) -> List[str]:
    pred_ids = logits.argmax(dim=-1).cpu().tolist()
    lens = out_lens.cpu().tolist()
    results: List[str] = []
    for seq, sl in zip(pred_ids, lens):
        collapsed: List[int] = []
        prev = -1
        for idx in seq[:sl]:
            if idx != prev:
                if idx != BLANK_IDX:
                    collapsed.append(idx)
                prev = idx
        results.append(tgt_vocab.decode(collapsed, stop_at_eos=False))
    return results


# ==============================================================================
# 6. Neural Model Family B: Character Transformer Encoder-Decoder + Beam Search
# ==============================================================================
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class CharTransformerCTCModel(nn.Module):
    """
    Fast Non-Autoregressive Character Transformer-Encoder + 2x Temporal Upsampler + CTC Head.
    Uses depthwise-separable Conv1d local positional bias + Sinusoidal PE + anti-blank CTC init,
    so it converges rapidly even on CPU/small pilots and decodes in parallel in milliseconds.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.feat_mode = "char_rich"
        self.char_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD_IDX)
        self.feat_proj = nn.Linear(6, d_model)
        self.conv_pos = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=1024, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.upsample_proj = nn.Linear(d_model, d_model * 2)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, tgt_vocab_size)
        with torch.no_grad():
            self.classifier.bias.zero_()
            self.classifier.bias[BLANK_IDX] = -3.0

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        src_feats: Optional[torch.Tensor] = None,
        bi_ids: Optional[torch.Tensor] = None,
        tri_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.char_emb(src_ids)
        if src_feats is not None:
            x = x + self.feat_proj(src_feats)
        x = x + self.conv_pos(x.transpose(1, 2)).transpose(1, 2)
        x = self.pos_enc(x)
        h = self.encoder(x, src_key_padding_mask=src_ids.eq(PAD_IDX))
        bsz, seq_t, _ = h.shape
        up = self.upsample_proj(h).view(bsz, seq_t * 2, self.d_model)
        up = self.out_drop(F.gelu(self.out_norm(up)))
        return self.classifier(up), src_lens * 2


class ConformerBlock(nn.Module):
    """Macaron FFN + Multi-Head Self-Attention + Depthwise Conv + Macaron FFN (Gulati et al., 2020)."""

    def __init__(self, d_model: int, nhead: int, conv_kernel: int = 7, ff_mult: int = 4, dropout: float = 0.15):
        super().__init__()
        ff_dim = d_model * ff_mult
        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(d_model)
        self.conv_pw1 = nn.Linear(d_model, d_model * 2)  # GLU gating
        self.conv_dw = nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=d_model)
        self.conv_ln = nn.LayerNorm(d_model)
        self.conv_pw2 = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model), nn.Dropout(dropout))

        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        nx = self.attn_norm(x)
        attn_out, _ = self.attn(nx, nx, nx, key_padding_mask=pad_mask, need_weights=False)
        x = x + self.attn_drop(attn_out)

        cx = F.glu(self.conv_pw1(self.conv_norm(x)), dim=-1)
        cx = cx.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        cx = self.conv_dw(cx.transpose(1, 2)).transpose(1, 2)
        x = x + self.conv_pw2(self.conv_ln(cx))

        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)


class CharConformerCTCModel(nn.Module):
    """Character Conformer-Encoder + 2x Temporal Upsampler + Anti-Blank CTC Head."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 384,
        nhead: int = 6,
        num_layers: int = 6,
        conv_kernel: int = 7,
        ff_mult: int = 4,
        dropout: float = 0.15,
        feat_mode: str = "char_rich",
    ):
        super().__init__()
        self.feat_mode = feat_mode
        self.d_model = d_model
        self.char_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD_IDX)
        self.feat_proj = nn.Linear(6, d_model)
        with torch.no_grad():
            nn.init.normal_(self.char_emb.weight, mean=0.0, std=d_model ** -0.5)
            self.char_emb.weight[PAD_IDX].zero_()
            nn.init.normal_(self.feat_proj.weight, mean=0.0, std=0.1)
            self.feat_proj.bias.zero_()

        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=1024, dropout=dropout)
        self.layers = nn.ModuleList([
            ConformerBlock(d_model, nhead, conv_kernel=conv_kernel, ff_mult=ff_mult, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.upsample_proj = nn.Linear(d_model, d_model * 2)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, tgt_vocab_size)
        with torch.no_grad():
            self.classifier.bias.zero_()
            self.classifier.bias[BLANK_IDX] = -3.0

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        src_feats: Optional[torch.Tensor] = None,
        bi_ids: Optional[torch.Tensor] = None,
        tri_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pad_mask = src_ids.eq(PAD_IDX)
        x = self.char_emb(src_ids)
        if src_feats is not None:
            x = x + self.feat_proj(src_feats)
        x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x, pad_mask)
        bsz, seq_t, _ = x.shape
        up = self.upsample_proj(x).view(bsz, seq_t * 2, self.d_model)
        up = self.out_drop(F.gelu(self.out_norm(up)))
        return self.classifier(up), src_lens * 2


class CharTransformerSeq2Seq(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.src_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD_IDX)
        self.feat_proj = nn.Linear(6, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD_IDX)
        with torch.no_grad():
            nn.init.normal_(self.src_emb.weight, mean=0.0, std=d_model ** -0.5)
            nn.init.normal_(self.tgt_emb.weight, mean=0.0, std=d_model ** -0.5)
            self.src_emb.weight[PAD_IDX].zero_()
            self.tgt_emb.weight[PAD_IDX].zero_()
            nn.init.normal_(self.feat_proj.weight, mean=0.0, std=0.1)
            self.feat_proj.bias.zero_()
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=1024, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        custom_enc = nn.TransformerEncoder(
            enc_layer, num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model), enable_nested_tensor=False,
        )
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            custom_encoder=custom_enc,
            batch_first=True,
            norm_first=True,
        )
        self.out_proj = nn.Linear(d_model, tgt_vocab_size)
        self._scale = math.sqrt(d_model)

    def encode(
        self,
        src_ids: torch.Tensor,
        src_feats: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.src_emb(src_ids) * self._scale + self.feat_proj(src_feats)
        x = self.pos_enc(x)
        return self.transformer.encoder(x, src_key_padding_mask=src_key_padding_mask)

    def decode_step(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        t_len = tgt_in.size(1)
        tgt_mask = torch.triu(
            torch.ones((t_len, t_len), dtype=torch.bool, device=tgt_in.device),
            diagonal=1,
        )
        y = self.pos_enc(self.tgt_emb(tgt_in) * self._scale)
        dec = self.transformer.decoder(
            y,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.out_proj(dec)

    def forward(
        self,
        src_ids: torch.Tensor,
        src_feats: torch.Tensor,
        tgt_in: torch.Tensor,
    ) -> torch.Tensor:
        src_pad = src_ids.eq(PAD_IDX)
        tgt_pad = tgt_in.eq(PAD_IDX)
        mem = self.encode(src_ids, src_feats, src_pad)
        return self.decode_step(tgt_in, mem, src_pad, tgt_pad)

    @torch.no_grad()
    def greedy_decode_batch(
        self,
        src_ids: torch.Tensor,
        src_feats: torch.Tensor,
        src_lens: torch.Tensor,
        max_extra: int = 20,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> List[List[int]]:
        device = src_ids.device
        bsz = src_ids.size(0)
        max_steps = min(320, int(src_lens.max().item() * 1.30) + 12)
        src_pad = src_ids.eq(PAD_IDX)

        use_amp = amp_dtype is not None and device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            mem = self.encode(src_ids, src_feats, src_pad)
            ys = torch.full((bsz, 1), BOS_IDX, dtype=torch.long, device=device)
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)
            for _ in range(max_steps):
                logits = self.decode_step(ys, mem, src_pad)
                next_tok = logits[:, -1, :].argmax(dim=-1)
                next_tok = torch.where(finished, torch.full_like(next_tok, EOS_IDX), next_tok)
                ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
                finished |= next_tok.eq(EOS_IDX)
                if finished.all():
                    break
        return ys[:, 1:].cpu().tolist()

    @torch.no_grad()
    def beam_search_batch(
        self,
        src_ids: torch.Tensor,
        src_feats: torch.Tensor,
        src_lens: torch.Tensor,
        beam_size: int = 4,
        alpha: float = 0.6,
        max_extra: int = 20,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> List[List[int]]:
        """Vectorized batched beam search with length penalty ((5+len)/6)^alpha."""
        device = src_ids.device
        bsz = src_ids.size(0)
        k = beam_size
        max_steps = min(320, int(src_lens.max().item() * 1.30) + 12)
        src_pad = src_ids.eq(PAD_IDX)

        use_amp = amp_dtype is not None and device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            mem = self.encode(src_ids, src_feats, src_pad)  # (B, S, D)
            # Repeat for K beams: (B*K, S, D)
            mem_k = mem.unsqueeze(1).expand(bsz, k, -1, -1).reshape(bsz * k, mem.size(1), mem.size(2))
            pad_k = src_pad.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, src_pad.size(1))

            ys = torch.full((bsz * k, 1), BOS_IDX, dtype=torch.long, device=device)
            scores = torch.full((bsz, k), -1e9, dtype=torch.float32, device=device)
            scores[:, 0] = 0.0
            finished = torch.zeros((bsz, k), dtype=torch.bool, device=device)
            lengths = torch.ones((bsz, k), dtype=torch.float32, device=device)

            vocab_size = self.out_proj.out_features

            for _ in range(max_steps):
                logits = self.decode_step(ys, mem_k, pad_k)[:, -1, :].float()  # (B*K, V)
                log_probs = F.log_softmax(logits, dim=-1).view(bsz, k, vocab_size)

                # For finished beams, only allow EOS with 0 added cost
                if finished.any():
                    fin_mask = finished.unsqueeze(-1)
                    eos_lp = torch.full_like(log_probs, -1e9)
                    eos_lp[:, :, EOS_IDX] = 0.0
                    log_probs = torch.where(fin_mask, eos_lp, log_probs)

                cand_scores = scores.unsqueeze(-1) + log_probs  # (B, K, V)
                flat_scores = cand_scores.view(bsz, k * vocab_size)
                top_scores, top_idx = flat_scores.topk(k, dim=-1)  # (B, K)

                beam_idx = top_idx // vocab_size
                tok_idx = top_idx % vocab_size

                # Gather parent sequences
                base = (torch.arange(bsz, device=device) * k).unsqueeze(1)
                gather_idx = (base + beam_idx).view(-1)
                ys = torch.cat([ys[gather_idx], tok_idx.view(-1, 1)], dim=1)

                parent_fin = finished.gather(1, beam_idx)
                parent_len = lengths.gather(1, beam_idx)
                finished = parent_fin | tok_idx.eq(EOS_IDX)
                lengths = parent_len + (~parent_fin).float()
                scores = top_scores

                if finished.all():
                    break

            # Apply Google NMT length penalty to pick best beam per example
            lp = ((5.0 + lengths) / 6.0) ** alpha
            norm_scores = scores / lp
            best_b = norm_scores.argmax(dim=-1)  # (B,)
            best_flat = torch.arange(bsz, device=device) * k + best_b
            best_seqs = ys[best_flat, 1:].cpu().tolist()
        return best_seqs


# ==============================================================================
# 7. Training Loops (AMP + Length Bucketing + Best Checkpoint Saving)
# ==============================================================================
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_amp_config(device: torch.device) -> Tuple[Optional[torch.dtype], bool]:
    if device.type != "cuda":
        return None, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def train_ctc_model(
    model: RecurrentCTCModel,
    train_ds: TransliterationDataset,
    val_ds: TransliterationDataset,
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 2e-3,
    ckpt_path: Optional[str] = None,
    seed: int = 42,
    show_progress: bool = False,
) -> Dict:
    model.to(device)
    amp_dtype, use_scaler = get_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    train_lens = [len(s) for s in train_ds.franco_list]
    val_lens = [len(s) for s in val_ds.franco_list]
    train_sampler = BucketBatchSampler(train_lens, batch_size=batch_size, shuffle=True, seed=seed)
    val_sampler = BucketBatchSampler(val_lens, batch_size=batch_size, shuffle=False, seed=seed)

    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_batch, num_workers=0)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate_batch, num_workers=0)

    total_steps = max(4, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=total_steps, pct_start=min(0.3, max(0.1, 2.0 / total_steps))
    )

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    t0 = time.time()

    _tqdm = None
    if show_progress:
        try:
            from tqdm.auto import tqdm as _tqdm
        except ImportError:
            _tqdm = None

    for ep in range(1, epochs + 1):
        train_sampler.set_epoch(ep)
        model.train()
        tr_sum, tr_n = 0.0, 0
        loader_iter = _tqdm(train_loader, desc=f"CTC ep {ep}/{epochs}", leave=False) if _tqdm else train_loader
        for batch in loader_iter:
            src_ids = batch["src_ids"].to(device)
            src_lens = batch["src_lens"].to(device)
            tgt_ids = batch["tgt_ids"].to(device)
            tgt_lens = batch["tgt_lens"].to(device)
            src_feats = batch["src_feats"].to(device) if "src_feats" in batch else None
            bi_ids = batch["bi_ids"].to(device) if "bi_ids" in batch else None
            tri_ids = batch["tri_ids"].to(device) if "tri_ids" in batch else None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits, out_lens = model(src_ids, src_lens, src_feats, bi_ids, tri_ids)
                # Compute CTC log_softmax in float32 for numerical stability
                log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
                loss = criterion(log_probs, tgt_ids, out_lens, tgt_lens)

            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                tr_sum += loss.item() * src_ids.size(0)
                tr_n += src_ids.size(0)
            scheduler.step()

        model.eval()
        vl_sum, vl_n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                src_ids = batch["src_ids"].to(device)
                src_lens = batch["src_lens"].to(device)
                tgt_ids = batch["tgt_ids"].to(device)
                tgt_lens = batch["tgt_lens"].to(device)
                src_feats = batch["src_feats"].to(device) if "src_feats" in batch else None
                bi_ids = batch["bi_ids"].to(device) if "bi_ids" in batch else None
                tri_ids = batch["tri_ids"].to(device) if "tri_ids" in batch else None

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits, out_lens = model(src_ids, src_lens, src_feats, bi_ids, tri_ids)
                    log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
                    loss = criterion(log_probs, tgt_ids, out_lens, tgt_lens)
                if torch.isfinite(loss):
                    vl_sum += loss.item() * src_ids.size(0)
                    vl_n += src_ids.size(0)

        tr_loss = tr_sum / max(1, tr_n)
        vl_loss = vl_sum / max(1, vl_n)
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(vl_loss, 4))
        print(f"  [CTC ep {ep}/{epochs}] train_loss={tr_loss:.4f} | val_loss={vl_loss:.4f} | elapsed={time.time()-t0:.1f}s")

        if vl_loss < best_val:
            best_val = vl_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ckpt_path:
                torch.save(best_state, ckpt_path)

    if best_state is not None:
        model.load_state_dict(best_state)
    history["train_seconds"] = round(time.time() - t0, 1)
    history["best_val_loss"] = round(best_val, 4)
    return history


def train_transformer_model(
    model: CharTransformerSeq2Seq,
    train_ds: TransliterationDataset,
    val_ds: TransliterationDataset,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 8e-4,
    ckpt_path: Optional[str] = None,
    seed: int = 42,
    show_progress: bool = False,
) -> Dict:
    model.to(device)
    amp_dtype, use_scaler = get_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=1e-2)

    train_lens = [len(s) for s in train_ds.franco_list]
    val_lens = [len(s) for s in val_ds.franco_list]
    train_sampler = BucketBatchSampler(train_lens, batch_size=batch_size, shuffle=True, seed=seed)
    val_sampler = BucketBatchSampler(val_lens, batch_size=batch_size, shuffle=False, seed=seed)

    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_batch, num_workers=0)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate_batch, num_workers=0)

    total_steps = max(4, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=total_steps, pct_start=min(0.3, max(0.1, 2.0 / total_steps))
    )

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    t0 = time.time()

    _tqdm = None
    if show_progress:
        try:
            from tqdm.auto import tqdm as _tqdm
        except ImportError:
            _tqdm = None

    for ep in range(1, epochs + 1):
        train_sampler.set_epoch(ep)
        model.train()
        tr_sum, tr_n = 0.0, 0
        loader_iter = _tqdm(train_loader, desc=f"TF  ep {ep}/{epochs}", leave=False) if _tqdm else train_loader
        for batch in loader_iter:
            src_ids = batch["src_ids"].to(device)
            src_feats = batch["src_feats"].to(device)
            tgt_ids = batch["tgt_ids"].to(device)
            tgt_in = tgt_ids[:, :-1]
            tgt_out = tgt_ids[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(src_ids, src_feats, tgt_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                tr_sum += loss.item() * src_ids.size(0)
                tr_n += src_ids.size(0)
            scheduler.step()

        model.eval()
        vl_sum, vl_n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                src_ids = batch["src_ids"].to(device)
                src_feats = batch["src_feats"].to(device)
                tgt_ids = batch["tgt_ids"].to(device)
                tgt_in = tgt_ids[:, :-1]
                tgt_out = tgt_ids[:, 1:]
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits = model(src_ids, src_feats, tgt_in)
                    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                if torch.isfinite(loss):
                    vl_sum += loss.item() * src_ids.size(0)
                    vl_n += src_ids.size(0)

        tr_loss = tr_sum / max(1, tr_n)
        vl_loss = vl_sum / max(1, vl_n)
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(vl_loss, 4))
        print(f"  [TF  ep {ep}/{epochs}] train_loss={tr_loss:.4f} | val_loss={vl_loss:.4f} | elapsed={time.time()-t0:.1f}s")

        if vl_loss < best_val:
            best_val = vl_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ckpt_path:
                torch.save(best_state, ckpt_path)

    if best_state is not None:
        model.load_state_dict(best_state)
    history["train_seconds"] = round(time.time() - t0, 1)
    history["best_val_loss"] = round(best_val, 4)
    return history


# ==============================================================================
# 8. Batched Inference Wrappers, End-to-End Document Eval & 3-Way Char Ensemble
# ==============================================================================
@torch.no_grad()
def predict_chunks_ctc(
    model: RecurrentCTCModel,
    fr_chunks: Sequence[str],
    src_vocab: CharVocab,
    tgt_vocab: CharVocab,
    device: torch.device,
    ngram_extractor: Optional[CharNGramExtractor] = None,
    batch_size: int = 256,
) -> List[str]:
    model.eval()
    amp_dtype, _ = get_amp_config(device)
    use_lower = model.feat_mode in ("char_rich", "char_ngram")
    preds: List[str] = []

    for start in range(0, len(fr_chunks), batch_size):
        sub = fr_chunks[start : start + batch_size]
        enc = [src_vocab.encode(s, add_bos_eos=False, lowercase=use_lower) for s in sub]
        lens = [max(1, len(x)) for x in enc]
        max_s = max(lens)
        src_ids = torch.full((len(sub), max_s), PAD_IDX, dtype=torch.long, device=device)
        for i, seq in enumerate(enc):
            if seq:
                src_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

        src_feats = None
        bi_ids = None
        tri_ids = None
        if model.feat_mode == "char_rich":
            feats_np = np.zeros((len(sub), max_s, 6), dtype=np.float32)
            for i, s in enumerate(sub):
                if s:
                    feats_np[i, : len(s)] = extract_franco_char_features(s)
            src_feats = torch.from_numpy(feats_np).to(device)
        elif model.feat_mode == "char_ngram" and ngram_extractor is not None:
            bi_ids = torch.zeros((len(sub), max_s), dtype=torch.long, device=device)
            tri_ids = torch.zeros((len(sub), max_s), dtype=torch.long, device=device)
            for i, s in enumerate(sub):
                if s:
                    b_seq, t_seq = ngram_extractor.encode_ngrams(s)
                    bi_ids[i, : len(b_seq)] = torch.tensor(b_seq, dtype=torch.long, device=device)
                    tri_ids[i, : len(t_seq)] = torch.tensor(t_seq, dtype=torch.long, device=device)

        src_lens = torch.tensor(lens, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, out_lens = model(src_ids, src_lens, src_feats, bi_ids, tri_ids)
        preds.extend(ctc_greedy_decode(logits, out_lens, tgt_vocab))
    return preds


@torch.no_grad()
def predict_chunks_transformer(
    model: CharTransformerSeq2Seq,
    fr_chunks: Sequence[str],
    src_vocab: CharVocab,
    tgt_vocab: CharVocab,
    device: torch.device,
    batch_size: int = 128,
    beam_size: int = 1,
) -> List[str]:
    model.eval()
    amp_dtype, _ = get_amp_config(device)
    preds: List[str] = []

    for start in range(0, len(fr_chunks), batch_size):
        sub = fr_chunks[start : start + batch_size]
        enc = [src_vocab.encode(s, add_bos_eos=False, lowercase=True) for s in sub]
        lens = [max(1, len(x)) for x in enc]
        max_s = max(lens)
        src_ids = torch.full((len(sub), max_s), PAD_IDX, dtype=torch.long, device=device)
        feats_np = np.zeros((len(sub), max_s, 6), dtype=np.float32)
        for i, (s, seq) in enumerate(zip(sub, enc)):
            if seq:
                src_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                feats_np[i, : len(s)] = extract_franco_char_features(s)
        src_feats = torch.from_numpy(feats_np).to(device)
        src_lens = torch.tensor(lens, dtype=torch.long, device=device)

        if beam_size > 1:
            seq_ids = model.beam_search_batch(src_ids, src_feats, src_lens, beam_size=beam_size, amp_dtype=amp_dtype)
        else:
            seq_ids = model.greedy_decode_batch(src_ids, src_feats, src_lens, amp_dtype=amp_dtype)
        preds.extend(tgt_vocab.decode(seq, stop_at_eos=True) for seq in seq_ids)
    return preds


def predict_documents_end_to_end(
    predict_chunks_fn: Callable[[Sequence[str]], List[str]],
    franco_docs: Sequence[str],
    max_chunk_len: int = 224,
) -> List[str]:
    """
    Full production inference flow:
      1. Chunk every document via pu.chunk_franco_for_inference (preserving exact seps).
      2. Sort all chunks by length for maximum GPU batch efficiency.
      3. Run batched prediction, restore original order, and restitch documents losslessly.
    """
    doc_meta: List[Tuple[int, int, List[str]]] = []
    flat_chunks: List[str] = []
    for doc in franco_docs:
        chunks, seps = pu.chunk_franco_for_inference(doc, max_len=max_chunk_len, lowercase=False)
        start = len(flat_chunks)
        flat_chunks.extend(chunks)
        doc_meta.append((start, len(chunks), seps))

    # Sort chunks by length to avoid padding waste during GPU inference
    order = sorted(range(len(flat_chunks)), key=lambda i: len(flat_chunks[i]))
    sorted_chunks = [flat_chunks[i] for i in order]
    sorted_preds = predict_chunks_fn(sorted_chunks)

    restored_preds = [""] * len(flat_chunks)
    for orig_i, pred in zip(order, sorted_preds):
        restored_preds[orig_i] = pred

    doc_preds: List[str] = []
    for start, count, seps in doc_meta:
        doc_preds.append(pu.restitch_chunks(restored_preds[start : start + count], seps))
    return doc_preds


def evaluate_on_dev_docs(
    predict_chunks_fn: Callable[[Sequence[str]], List[str]],
    franco_docs: Sequence[str],
    egyptian_refs: Sequence[str],
    max_chunk_len: int = 224,
) -> Dict:
    t0 = time.time()
    preds = predict_documents_end_to_end(predict_chunks_fn, franco_docs, max_chunk_len=max_chunk_len)
    dt = max(1e-6, time.time() - t0)
    cer = pu.compute_corpus_cer(preds, egyptian_refs)
    wer = pu.compute_wer(preds, egyptian_refs)
    em = pu.compute_exact_match(preds, egyptian_refs)
    return {
        "cer": round(cer * 100.0, 3),
        "wer": round(wer * 100.0, 3),
        "exact_match": round(em * 100.0, 3),
        "docs_per_sec": round(len(franco_docs) / dt, 2),
        "eval_seconds": round(dt, 2),
        "preds": preds,
    }


def _align_to_anchor(anchor: str, other: str) -> List[str]:
    """Align `other` onto character slots of `anchor` (returns list of len(anchor)+1 slots)."""
    slots = [""] * (len(anchor) + 1)
    sm = difflib.SequenceMatcher(None, anchor, other, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                slots[i1 + k] = other[j1 + k]
        elif tag == "replace":
            a_len = i2 - i1
            o_sub = other[j1:j2]
            if a_len == len(o_sub):
                for k in range(a_len):
                    slots[i1 + k] = o_sub[k]
            else:
                slots[i1] = o_sub
        elif tag == "insert":
            slots[i1] += other[j1:j2]
        # delete -> empty string ""
    return slots


def ensemble_align_vote(
    preds_primary: Sequence[str],
    preds_b: Sequence[str],
    preds_c: Sequence[str],
) -> List[str]:
    """
    3-way character-level alignment majority voting anchored on `preds_primary` (e.g., Transformer Beam-4):
    At each line and aligned character slot, if models B and C agree on an edit over primary, adopt it;
    otherwise keep primary (zero ties!).
    """
    voted_docs: List[str] = []
    for da, db, dc in zip(preds_primary, preds_b, preds_c):
        la, lb, lc = da.split("\n"), db.split("\n"), dc.split("\n")
        if not (len(la) == len(lb) == len(lc)):
            voted_docs.append(da)
            continue
        out_lines: List[str] = []
        for a, b, c in zip(la, lb, lc):
            if b == c:
                out_lines.append(b)
                continue
            if a == b or a == c:
                out_lines.append(a)
                continue
            sb = _align_to_anchor(a, b)
            sc = _align_to_anchor(a, c)
            chars: List[str] = []
            for idx in range(len(a)):
                ca = a[idx]
                cb, cc = sb[idx], sc[idx]
                if cb == cc:
                    chars.append(cb)
                else:
                    chars.append(ca)
            # Trailing insertion slot if both B and C agree
            if sb[len(a)] == sc[len(a)] and sb[len(a)]:
                chars.append(sb[len(a)])
            out_lines.append("".join(chars))
        voted_docs.append("\n".join(out_lines))
    return voted_docs
