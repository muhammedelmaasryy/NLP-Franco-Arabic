"""
Enhanced CTC Inference & Multi-Model Decoding Suite:
  1. Context-Preserving Packed & Sliding-Window Overlap Chunking (space-peak 2x CTC frame slicing).
  2. Confidence-Gated CTC Prefix Beam Search (exact sum over 2x-upsampled CTC alignments).
  3. Shallow Fusion with 9.81M-Chunk Egyptian Corpus Word Bigram/Unigram + Char 4-Gram LM
     (built 100% strictly from `train_chunks.parquet` — zero external data).
  4. Multi-Model Frame-Level Log-Probability Ensembling (BiLSTM-CTC + Conformer-CTC + ...)
     & N-Best Candidate List Generation for Autoregressive Seq2Seq Rescoring.
"""

from __future__ import annotations

import math
import pickle
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import preprocess_utils as pu

NEG_INF = -1e18
_PUNCT_STRIP = ".,;:!?،؛؟\"'()[]{}«»-–—/\\"
_CLITIC_NO_CUT = {"w", "f", "b", "el", "al", "ya", "la", "le", "bi", "fi", "wa"}


def _logaddexp(a: float, b: float) -> float:
    if a <= NEG_INF / 2:
        return b
    if b <= NEG_INF / 2:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


# ==============================================================================
# 1. Corpus Language Model (Strictly from train_chunks.parquet)
# ==============================================================================
class EgyptianCorpusLM:
    def __init__(self, lm_path: str | Path):
        with open(lm_path, "rb") as f:
            data = pickle.load(f)
        self.total_words: float = float(max(1, data["total_words"]))
        self.word_unigrams: Dict[str, int] = data["word_unigrams"]
        self.word_bigrams: Dict[Tuple[str, str], int] = data["word_bigrams"]
        self.char_3grams: Dict[str, int] = data["char_3grams"]
        self.char_4grams: Dict[str, int] = data["char_4grams"]
        self._oov_logp: float = math.log(0.25 / self.total_words)
        self._word_cache: Dict[Tuple[str, str], float] = {}

    def word_logp(self, prev_w: str, cur_w: str) -> float:
        w = cur_w.strip(_PUNCT_STRIP)
        if not w:
            return 0.0
        # Do not apply lexical penalties to numeric tokens
        for ch in w:
            if "0" <= ch <= "9" or "\u0660" <= ch <= "\u0669":
                return 0.0

        key = (prev_w, w)
        cached = self._word_cache.get(key)
        if cached is not None:
            return cached

        u_cnt = self.word_unigrams.get(w, 0)
        if prev_w:
            b_cnt = self.word_bigrams.get(key, 0)
            if b_cnt > 0:
                p_prev = self.word_unigrams.get(prev_w, b_cnt)
                p_bi = b_cnt / max(1, p_prev)
                p_uni = u_cnt / self.total_words
                val = math.log(0.70 * p_bi + 0.30 * max(p_uni, 1e-12))
                if len(self._word_cache) < 500_000:
                    self._word_cache[key] = val
                return val

        if u_cnt > 0:
            val = math.log(0.40 * (u_cnt / self.total_words))
        else:
            val = self._oov_logp
        if len(self._word_cache) < 500_000:
            self._word_cache[key] = val
        return val

    def char4_logp(self, ctx3: str, ch: str) -> float:
        c4 = self.char_4grams.get(ctx3 + ch, 0)
        if c4 == 0:
            c3 = self.char_3grams.get(ctx3, 0)
            return math.log(0.25 / (c3 + 120.0))
        c3 = self.char_3grams.get(ctx3, c4)
        return math.log((c4 + 0.25) / (c3 + 50.0))


# ==============================================================================
# 2. Packed & Sliding-Window Overlap Context Chunking + Space-Peak 2x Frame Slice
# ==============================================================================
def _find_safe_pack_cut(line: str, max_len: int) -> int:
    """
    Choose a clean split index <= max_len in `line`:
      1. Prefer sentence-ending punctuation (. ! ? ;) in [max_len*0.55, max_len]
      2. Prefer clause punctuation (, : -) in [max_len*0.65, max_len]
      3. Fall back to rightmost space ' ' <= max_len that is NOT right after a short clitic.
    """
    lo_sent = int(max_len * 0.50)
    for m in reversed(list(re.finditer(r"[.!?;] ", line[: max_len + 1]))):
        pos = m.start() + 1  # index of the space ' '
        if pos >= lo_sent:
            return pos

    lo_clause = int(max_len * 0.65)
    for m in reversed(list(re.finditer(r"[,:] ", line[: max_len + 1]))):
        pos = m.start() + 1
        if pos >= lo_clause:
            return pos

    # Search spaces backwards, avoiding cuts right after standalone clitics like 'w', 'el'
    idx = max_len
    fallback_cut = -1
    while idx > 0:
        sp = line.rfind(" ", 0, idx + 1)
        if sp <= 0:
            break
        if fallback_cut < 0:
            fallback_cut = sp
        prev_sp = line.rfind(" ", 0, sp)
        prev_word = line[prev_sp + 1 : sp].lower().strip(".,;:!?\"'()-")
        if prev_word not in _CLITIC_NO_CUT or sp < max_len // 3:
            return sp
        idx = sp - 1
    return fallback_cut


def split_line_packed(line: str, max_len: int = 200) -> Tuple[List[str], List[str]]:
    """Pack multiple short sentences together up to `max_len` instead of over-fragmenting."""
    if len(line) <= max_len:
        return [line], []
    chunks: List[str] = []
    seps: List[str] = []
    rem = line
    while len(rem) > max_len:
        cut = _find_safe_pack_cut(rem, max_len)
        if cut > 0:
            chunks.append(rem[:cut])
            seps.append(" ")
            rem = rem[cut + 1 :]
        else:
            chunks.append(rem[:max_len])
            seps.append("")
            rem = rem[max_len:]
    chunks.append(rem)
    return chunks, seps


def build_overlap_windows_for_doc(
    doc_text: str,
    core_max_len: int = 176,
    ctx_chars: int = 32,
) -> Tuple[List[Tuple[str, int, int]], List[str]]:
    """
    Split a raw Franco document into packed core chunks (`<= core_max_len`) with exact separators,
    and wrap each core chunk in up to `ctx_chars` of word-aligned left and right context from the
    same line!

    Returns:
      windows: list of (window_text, L_left, L_core) where window_text[L_left : L_left+L_core] == core
      seps:    exact separators ("\n", " ", "") so pu.restitch_chunks(core_preds, seps) reconstructs doc.
    """
    norm_doc = pu.normalize_franco(doc_text, lowercase=False)
    if not norm_doc:
        return [("", 0, 0)], []

    lines = norm_doc.split("\n")
    windows: List[Tuple[str, int, int]] = []
    all_seps: List[str] = []

    for l_idx, line in enumerate(lines):
        if l_idx > 0:
            all_seps.append("\n")
        cores, l_seps = split_line_packed(line, max_len=core_max_len)
        all_seps.extend(l_seps)

        if len(cores) == 1 or ctx_chars <= 0:
            for c in cores:
                windows.append((c, 0, len(c)))
            continue

        # Compute exact start/end offsets of each core chunk inside `line`
        offsets: List[Tuple[int, int]] = []
        pos = 0
        for c_i, c in enumerate(cores):
            s_pos = pos
            e_pos = s_pos + len(c)
            offsets.append((s_pos, e_pos))
            pos = e_pos + (len(l_seps[c_i]) if c_i < len(l_seps) else 0)

        n_line = len(line)
        for s_pos, e_pos in offsets:
            # Word-aligned left context ending right at s_pos (so line[s_pos-1] == ' ' when s_pos > 0)
            if s_pos == 0:
                w_start = 0
            else:
                raw_lo = max(0, s_pos - ctx_chars)
                if raw_lo > 0 and line[raw_lo - 1] != " ":
                    nxt_sp = line.find(" ", raw_lo, s_pos)
                    w_start = (nxt_sp + 1) if nxt_sp != -1 else s_pos
                else:
                    w_start = raw_lo

            # Word-aligned right context starting right at e_pos (so line[e_pos] == ' ' when e_pos < n_line)
            if e_pos >= n_line:
                w_end = n_line
            else:
                raw_hi = min(n_line, e_pos + ctx_chars)
                if raw_hi < n_line and line[raw_hi] != " ":
                    prv_sp = line.rfind(" ", e_pos, raw_hi)
                    w_end = prv_sp if prv_sp > e_pos else e_pos
                else:
                    w_end = raw_hi

            win_str = line[w_start:w_end]
            l_left = s_pos - w_start
            l_core = e_pos - s_pos
            windows.append((win_str, l_left, l_core))

    return windows, all_seps


def slice_ctc_core_logprobs(
    log_probs: np.ndarray,
    l_left: int,
    l_core: int,
    space_idx: int,
) -> np.ndarray:
    """
    Given frame log-probabilities `log_probs` of shape (2 * L_total, V) for `left_ctx + core + right_ctx`,
    slice out strictly the CTC frames belonging to `core`, anchoring on the boundary space peak!
    """
    t_total = log_probs.shape[0]
    l_total = t_total // 2
    if l_left == 0 and l_core == l_total:
        return log_probs

    # Left seam: left_ctx ends with ' ' at char index (l_left - 1), frames ~ 2*l_left - 2 .. 2*l_left - 1
    if l_left == 0:
        f_start = 0
    else:
        center = 2 * l_left - 1
        lo = max(0, center - 4)
        hi = min(t_total, center + 4)
        window_sp = log_probs[lo:hi, space_idx]
        best_rel = int(np.argmax(window_sp))
        if window_sp[best_rel] > -1.20:
            f_sp = lo + best_rel
            # Step past any consecutive frames where space is the top token
            f_start = f_sp + 1
            while f_start < min(t_total, center + 5) and int(np.argmax(log_probs[f_start])) == space_idx:
                f_start += 1
        else:
            f_start = 2 * l_left

    # Right seam: right_ctx starts with ' ' at char index (l_left + l_core), frames ~ 2*(l_left + l_core)
    if l_left + l_core >= l_total:
        f_end = t_total
    else:
        center_r = 2 * (l_left + l_core)
        lo_r = max(f_start, center_r - 3)
        hi_r = min(t_total, center_r + 5)
        if hi_r > lo_r:
            window_sp_r = log_probs[lo_r:hi_r, space_idx]
            best_rel_r = int(np.argmax(window_sp_r))
            if window_sp_r[best_rel_r] > -1.20:
                f_sp_r = lo_r + best_rel_r
                f_end = f_sp_r
                while f_end > max(f_start, center_r - 4) and int(np.argmax(log_probs[f_end - 1])) == space_idx:
                    f_end -= 1
            else:
                f_end = center_r
        else:
            f_end = center_r

    if f_end <= f_start:
        f_start = min(t_total, 2 * l_left)
        f_end = min(t_total, 2 * (l_left + l_core))
    return log_probs[f_start:f_end]


# ==============================================================================
# 3. Confidence-Gated CTC Prefix Beam Search + Shallow Fusion LM
# ==============================================================================
def ctc_prefix_beam_decode(
    log_probs: np.ndarray,
    itos: Sequence[str],
    lm: Optional[EgyptianCorpusLM] = None,
    beam_size: int = 8,
    top_k_tokens: int = 5,
    conf_skip_logp: float = -0.003,
    alpha_word: float = 0.18,
    word_bonus: float = 1.90,
    alpha_char: float = 0.05,
    char_bonus: float = 0.15,
    blank_shift: float = 0.0,
    return_nbest: bool = False,
) -> str | List[Tuple[str, float, float]]:
    """
    Exact CTC Prefix Beam Search (Hannun et al.) over (T_frames, V) log-probabilities,
    with optional Shallow Fusion word + char 4-gram LM and confidence-gated fast frames.
    """
    t_steps, vocab_size = log_probs.shape
    if t_steps == 0:
        return [("", 0.0, 0.0)] if return_nbest else ""

    # State per prefix string `pref`:
    #   (p_blank, p_non_blank, lm_acc_score, last_tok_id, prev_completed_word, cur_partial_word)
    beams: Dict[str, Tuple[float, float, float, int, str, str]] = {
        "": (0.0, NEG_INF, 0.0, -1, "", "")
    }

    use_lm = (lm is not None) and (alpha_word > 0.0 or alpha_char > 0.0)

    for t in range(t_steps):
        row = log_probs[t]
        if blank_shift != 0.0:
            lp_blank = float(row[0]) + blank_shift
        else:
            lp_blank = float(row[0])

        best_tok = int(np.argmax(row))
        best_lp = float(row[best_tok]) if best_tok != 0 else lp_blank

        # Fast path: 92%+ of frames have >99.7% probability on a single token!
        if best_lp > conf_skip_logp and (blank_shift == 0.0 or best_tok != 0 or lp_blank > conf_skip_logp):
            cand_tokens = [(best_tok, lp_blank if best_tok == 0 else float(row[best_tok]))]
        else:
            k = min(top_k_tokens, vocab_size)
            top_idx = np.argpartition(row, -k)[-k:]
            cand_tokens = []
            has_blank = False
            for idx_i in top_idx:
                ti = int(idx_i)
                if ti == 0:
                    has_blank = True
                    cand_tokens.append((0, lp_blank))
                else:
                    cand_tokens.append((ti, float(row[ti])))
            if not has_blank:
                cand_tokens.append((0, lp_blank))

        next_beams: Dict[str, Tuple[float, float, float, int, str, str]] = {}

        for pref, (pb, pnb, lm_sc, last_tok, prev_w, cur_w) in beams.items():
            p_tot = _logaddexp(pb, pnb)

            for tok, lp in cand_tokens:
                if tok == 0:
                    # Blank transition: prefix string unchanged
                    old = next_beams.get(pref)
                    new_pb = p_tot + lp
                    if old is None:
                        next_beams[pref] = (new_pb, NEG_INF, lm_sc, last_tok, prev_w, cur_w)
                    else:
                        next_beams[pref] = (_logaddexp(old[0], new_pb), old[1], old[2], old[3], old[4], old[5])
                    continue

                if tok <= 4 or tok >= len(itos):
                    continue

                ch = itos[tok]

                # Same token as last emitted character in `pref`:
                #   1) Collapse continuation (pnb + lp) -> keeps `pref`
                #   2) Repeated distinct character (pb + lp) -> extends `pref + ch`
                if tok == last_tok:
                    if pnb > NEG_INF / 2:
                        old = next_beams.get(pref)
                        cont_pnb = pnb + lp
                        if old is None:
                            next_beams[pref] = (NEG_INF, cont_pnb, lm_sc, last_tok, prev_w, cur_w)
                        else:
                            next_beams[pref] = (old[0], _logaddexp(old[1], cont_pnb), old[2], old[3], old[4], old[5])

                    if pb <= NEG_INF / 2:
                        continue
                    ext_pnb = pb + lp
                else:
                    ext_pnb = p_tot + lp

                new_pref = pref + ch
                old_ext = next_beams.get(new_pref)
                if old_ext is not None:
                    next_beams[new_pref] = (
                        old_ext[0],
                        _logaddexp(old_ext[1], ext_pnb),
                        old_ext[2],
                        tok,
                        old_ext[4],
                        old_ext[5],
                    )
                else:
                    new_lm = lm_sc + char_bonus
                    if use_lm and alpha_char > 0.0:
                        ctx3 = ("^" + pref)[-3:]
                        new_lm += alpha_char * lm.char4_logp(ctx3, ch)
                    if ch == " ":
                        if use_lm and alpha_word > 0.0 and cur_w:
                            new_lm += alpha_word * lm.word_logp(prev_w, cur_w) + word_bonus
                        n_prev_w = cur_w.strip(_PUNCT_STRIP) or prev_w
                        n_cur_w = ""
                    else:
                        n_prev_w = prev_w
                        n_cur_w = cur_w + ch
                    next_beams[new_pref] = (NEG_INF, ext_pnb, new_lm, tok, n_prev_w, n_cur_w)

        if len(next_beams) > beam_size:
            scored = sorted(
                next_beams.items(),
                key=lambda kv: _logaddexp(kv[1][0], kv[1][1]) + kv[1][2],
                reverse=True,
            )[:beam_size]
            beams = dict(scored)
        else:
            beams = next_beams

    # Finalize word LM score for the trailing word at end-of-chunk
    final_list: List[Tuple[str, float, float, float]] = []
    for pref, (pb, pnb, lm_sc, _, prev_w, cur_w) in beams.items():
        ctc_sc = _logaddexp(pb, pnb)
        tot_lm = lm_sc
        if use_lm and alpha_word > 0.0 and cur_w:
            tot_lm += alpha_word * lm.word_logp(prev_w, cur_w) + word_bonus
        final_list.append((pref, ctc_sc + tot_lm, ctc_sc, tot_lm))

    final_list.sort(key=lambda x: x[1], reverse=True)
    if return_nbest:
        return [(x[0], x[2], x[3]) for x in final_list]
    return final_list[0][0] if final_list else ""


# ==============================================================================
# 4. Numba-Accelerated Exact CTC Forward Log-Likelihood + Span-Anchored Viterbi
#    Log-Linear Ensemble: BiLSTM-CTC + 9.81M Conditional Lexicon + Word Bigram LM
# ==============================================================================
try:
    import numba as _nb

    @_nb.njit(cache=True)
    def _logadd2(a: float, b: float) -> float:
        if a <= -1e17:
            return b
        if b <= -1e17:
            return a
        if a > b:
            return a + math.log1p(math.exp(b - a))
        return b + math.log1p(math.exp(a - b))

    @_nb.njit(cache=True)
    def _ctc_forward_numba(lp: np.ndarray, target_ids: np.ndarray) -> float:
        t_len = lp.shape[0]
        u_len = target_ids.shape[0]
        if u_len == 0:
            s = 0.0
            for t in range(t_len):
                s += float(lp[t, 0])
            return s

        # Minimum required CTC frames = U + count(adjacent repeats)
        min_f = u_len
        for i in range(1, u_len):
            if target_ids[i] == target_ids[i - 1]:
                min_f += 1
        if t_len < min_f:
            return -1e15

        s_len = 2 * u_len + 1
        ext = np.zeros(s_len, dtype=np.int64)
        for i in range(u_len):
            ext[2 * i + 1] = target_ids[i]

        alpha_prev = np.full(s_len, -1e18, dtype=np.float64)
        alpha_cur = np.full(s_len, -1e18, dtype=np.float64)
        alpha_prev[0] = float(lp[0, 0])
        alpha_prev[1] = float(lp[0, ext[1]])

        for t in range(1, t_len):
            for s in range(s_len):
                acc = alpha_prev[s]
                if s >= 1:
                    acc = _logadd2(acc, alpha_prev[s - 1])
                if s >= 2 and ext[s] != 0 and ext[s] != ext[s - 2]:
                    acc = _logadd2(acc, alpha_prev[s - 2])
                if acc > -1e17:
                    alpha_cur[s] = acc + float(lp[t, ext[s]])
                else:
                    alpha_cur[s] = -1e18
            for s in range(s_len):
                alpha_prev[s] = alpha_cur[s]

        return _logadd2(alpha_prev[s_len - 1], alpha_prev[s_len - 2])

except ImportError:
    _ctc_forward_numba = None


def ctc_forward_logprob(lp: np.ndarray, target_ids: Sequence[int]) -> float:
    arr = np.asarray(target_ids, dtype=np.int64)
    if _ctc_forward_numba is not None:
        return float(_ctc_forward_numba(lp, arr))
    # Pure Python fallback
    t_len = lp.shape[0]
    u_len = len(target_ids)
    if u_len == 0:
        return float(np.sum(lp[:, 0]))
    s_len = 2 * u_len + 1
    ext = [0] * s_len
    for i, tid in enumerate(target_ids):
        ext[2 * i + 1] = tid
    prev = [NEG_INF] * s_len
    prev[0] = float(lp[0, 0])
    prev[1] = float(lp[0, ext[1]])
    for t in range(1, t_len):
        cur = [NEG_INF] * s_len
        row = lp[t]
        for s in range(s_len):
            acc = prev[s]
            if s >= 1:
                acc = _logaddexp(acc, prev[s - 1])
            if s >= 2 and ext[s] != 0 and ext[s] != ext[s - 2]:
                acc = _logaddexp(acc, prev[s - 2])
            if acc > NEG_INF / 2:
                cur[s] = acc + float(row[ext[s]])
        prev = cur
    return _logaddexp(prev[s_len - 1], prev[s_len - 2])


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


class FrancoEgyptianLexicon:
    """Conditional word model P_train(w_ar | w_fr) built strictly from 9.81M train_chunks.parquet."""

    def __init__(self, lex_path: str | Path):
        with open(lex_path, "rb") as f:
            payload = pickle.load(f)
        raw_lex: Dict[str, List[Tuple[str, int]]] = payload["lexicon"]
        self.entries: Dict[str, Tuple[int, Dict[str, float], List[str]]] = {}
        for fk, pairs in raw_lex.items():
            tot = sum(c for _, c in pairs)
            # Laplace-smoothed conditional log-prob log P(w_ar | w_fr)
            lmap = {ew: math.log((c + 0.25) / (tot + 1.5)) for ew, c in pairs}
            unseen_lp = math.log(0.25 / (tot + 1.5))
            lmap[""] = unseen_lp
            top_words = [ew for ew, _ in pairs]
            self.entries[fk] = (tot, lmap, top_words)

    def lookup(self, fr_word: str) -> Optional[Tuple[int, Dict[str, float], List[str]]]:
        fk = fr_word.strip(_PUNCT_STRIP).translate(_ASCII_LOWER)
        if not fk:
            return None
        return self.entries.get(fk)


def _split_edge_punct(s: str) -> Tuple[str, str, str]:
    n = len(s)
    i = 0
    while i < n and s[i] in _PUNCT_STRIP:
        i += 1
    j = n
    while j > i and s[j - 1] in _PUNCT_STRIP:
        j -= 1
    return s[:i], s[i:j], s[j:]


def split_into_anchored_spans(
    fr_chunk: str,
    log_probs: np.ndarray,
    space_idx: int,
    min_space_logp: float = -0.16,
) -> List[Tuple[str, np.ndarray]]:
    """
    Split (fr_chunk, log_probs) at joint high-confidence space boundaries where BOTH
    Franco has ' ' AND the CTC model confidently emits ' ' (P > ~85%).
    Multi-word fused clitics ('w el' -> 'وال...') stay intact as a single span!
    """
    t_total = log_probs.shape[0]
    if not fr_chunk or t_total == 0:
        return [(fr_chunk, log_probs)]

    argmax_frames = np.argmax(log_probs, axis=-1)
    cuts: List[Tuple[int, int, int]] = []  # (fr_space_idx, frame_left_end, frame_right_start)
    last_f_right = 0
    last_fr_idx = -1

    for i, ch in enumerate(fr_chunk):
        if ch != " " or i == 0 or i == len(fr_chunk) - 1:
            continue
        if i <= last_fr_idx + 1:
            continue
        center = 2 * i
        lo = max(last_f_right + 2, center - 3)
        hi = min(t_total - 2, center + 5)
        if hi <= lo:
            continue
        win_sp = log_probs[lo:hi, space_idx]
        rel = int(np.argmax(win_sp))
        if float(win_sp[rel]) < min_space_logp:
            continue
        f_sp = lo + rel
        if int(argmax_frames[f_sp]) != space_idx:
            continue
        f_l = f_sp
        while f_l > last_f_right + 1 and int(argmax_frames[f_l - 1]) == space_idx:
            f_l -= 1
        f_r = f_sp + 1
        while f_r < t_total - 1 and int(argmax_frames[f_r]) == space_idx:
            f_r += 1
        # Verify no extra space peak gets stranded right next to this one
        if f_l <= last_f_right or f_r >= t_total:
            continue
        cuts.append((i, f_l, f_r))
        last_f_right = f_r
        last_fr_idx = i

    if not cuts:
        return [(fr_chunk, log_probs)]

    spans: List[Tuple[str, np.ndarray]] = []
    fr_s, f_s = 0, 0
    for fr_i, f_l, f_r in cuts:
        spans.append((fr_chunk[fr_s:fr_i], log_probs[f_s:f_l]))
        fr_s = fr_i + 1
        f_s = f_r
    spans.append((fr_chunk[fr_s:], log_probs[f_s:t_total]))
    return spans


def apply_temperature_logprobs(lp: np.ndarray, temp: float) -> np.ndarray:
    if abs(temp - 1.0) < 1e-4 or lp.shape[0] == 0:
        return lp
    scaled = lp / temp
    m = np.max(scaled, axis=-1, keepdims=True)
    lse = m + np.log(np.sum(np.exp(scaled - m), axis=-1, keepdims=True))
    return (scaled - lse).astype(np.float32)


def viterbi_span_decode(
    fr_chunk: str,
    log_probs: np.ndarray,
    itos: Sequence[str],
    stoi: Dict[str, int],
    space_idx: int,
    lm: Optional[EgyptianCorpusLM] = None,
    lex: Optional[FrancoEgyptianLexicon] = None,
    beam_size: int = 6,
    temp: float = 1.35,
    alpha_lex: float = 0.25,
    min_lex_freq: int = 10,
    alpha_word: float = 0.18,
    word_center: float = 11.2,
    alpha_char: float = 0.04,
    char_center: float = 1.8,
) -> str:
    """
    Joint Log-Linear Ensemble Decoder across anchored spans of a chunk:
      Score({y_m}) = sum_m [
          log P_CTC(y_m | lp_span_m)
        + alpha_lex  * log P_train_lex(core(y_m) | core(fr_m))
        + alpha_word * (log P_corpus_word(y_m | y_{m-1}) + word_center * num_words(y_m))
        + alpha_char * sum_c (log P_char4(c) + char_center)
      ]
    Solved globally & exactly via Viterbi Dynamic Programming!
    """
    spans = split_into_anchored_spans(fr_chunk, log_probs, space_idx=space_idx)
    span_cands: List[List[Tuple[str, float, str, str]]] = []
    # Each candidate entry: (surface_str, local_unary_score, first_clean_word, last_clean_word)

    for fr_sp, lp_sp in spans:
        if lp_sp.shape[0] == 0:
            span_cands.append([("", 0.0, "", "")])
            continue

        lp_prop = apply_temperature_logprobs(lp_sp, temp) if temp != 1.0 else lp_sp
        nbest = ctc_prefix_beam_decode(
            lp_prop,
            itos,
            lm=None,
            beam_size=beam_size,
            top_k_tokens=6,
            conf_skip_logp=-0.0004,
            alpha_word=0.0,
            alpha_char=0.0,
            char_bonus=0.0,
            blank_shift=0.0,
            return_nbest=True,
        )
        cand_set: List[str] = []
        seen = set()
        for surf, _, _ in nbest:
            if surf not in seen:
                seen.add(surf)
                cand_set.append(surf)

        # Inject top-4 training lexicon candidates if single Franco word & frequent in 9.81M train set
        lex_entry = None
        if lex is not None and alpha_lex > 0.0 and " " not in fr_sp and cand_set:
            lex_entry = lex.lookup(fr_sp)
            if lex_entry is not None and lex_entry[0] >= min_lex_freq:
                lead_ar, _, trail_ar = _split_edge_punct(cand_set[0])
                for w_lex in lex_entry[2][:4]:
                    injected = lead_ar + w_lex + trail_ar
                    if injected not in seen and " " not in injected:
                        seen.add(injected)
                        cand_set.append(injected)

        scored_cands: List[Tuple[str, float, str, str]] = []
        best_ctc_ll = NEG_INF
        raw_items = []
        for surf in cand_set:
            tids = [stoi[c] for c in surf if c in stoi and stoi[c] > 4]
            if len(tids) != len(surf):
                continue
            ctc_ll = ctc_forward_logprob(lp_sp, tids)
            if ctc_ll > best_ctc_ll:
                best_ctc_ll = ctc_ll
            raw_items.append((surf, ctc_ll))

        raw_items.sort(key=lambda x: x[1], reverse=True)
        for surf, ctc_ll in raw_items:
            # Prune acoustically implausible candidates (>10 nats worse than neural top-1)
            if ctc_ll < best_ctc_ll - 10.0 and len(scored_cands) >= 1:
                continue

            unary = ctc_ll
            # Conditional lexicon score P_train(w_ar | w_fr)
            if lex_entry is not None and alpha_lex > 0.0 and lex_entry[0] >= min_lex_freq and " " not in surf:
                _, ar_core, _ = _split_edge_punct(surf)
                lmap = lex_entry[1]
                unary += alpha_lex * lmap.get(ar_core, lmap[""])

            # Character 4-gram fluency score
            if lm is not None and alpha_char > 0.0 and surf:
                s_pad = "^" + surf
                c_sc = 0.0
                for ci in range(1, len(s_pad)):
                    ctx3 = s_pad[max(0, ci - 3) : ci]
                    c_sc += lm.char4_logp(ctx3, s_pad[ci]) + char_center
                unary += alpha_char * c_sc

            # Internal word transitions if span contains multiple words (e.g. 'في البيت')
            words_in_sp = [w.strip(_PUNCT_STRIP) for w in surf.split(" ") if w.strip(_PUNCT_STRIP)]
            if lm is not None and alpha_word > 0.0 and len(words_in_sp) >= 2:
                for wi in range(1, len(words_in_sp)):
                    unary += alpha_word * (lm.word_logp(words_in_sp[wi - 1], words_in_sp[wi]) + word_center)

            first_w = words_in_sp[0] if words_in_sp else ""
            last_w = words_in_sp[-1] if words_in_sp else ""
            scored_cands.append((surf, unary, first_w, last_w))

        if not scored_cands:
            scored_cands.append((cand_set[0] if cand_set else "", 0.0, "", ""))
        span_cands.append(scored_cands)

    # Exact Viterbi Dynamic Programming across spans 0 .. M-1
    m_spans = len(span_cands)
    if m_spans == 0:
        return ""

    # Initialize m = 0
    dp_prev: List[Tuple[float, List[str], str]] = []
    for surf, unary, first_w, last_w in span_cands[0]:
        sc = unary
        if lm is not None and alpha_word > 0.0 and first_w:
            sc += alpha_word * (lm.word_logp("", first_w) + word_center)
        dp_prev.append((sc, [surf], last_w))

    for m in range(1, m_spans):
        cur_cands = span_cands[m]
        dp_cur: List[Tuple[float, List[str], str]] = []
        for surf, unary, first_w, last_w in cur_cands:
            best_sc = NEG_INF
            best_path: List[str] = []
            for prev_sc, prev_path, prev_last_w in dp_prev:
                trans = 0.0
                if lm is not None and alpha_word > 0.0 and first_w:
                    trans = alpha_word * (lm.word_logp(prev_last_w, first_w) + word_center)
                cand_tot = prev_sc + unary + trans
                if cand_tot > best_sc:
                    best_sc = cand_tot
                    best_path = prev_path
            n_last_w = last_w if last_w else (dp_prev[0][2] if dp_prev else "")
            dp_cur.append((best_sc, best_path + [surf], n_last_w))
        dp_prev = dp_cur

    best_final = max(dp_prev, key=lambda x: x[0])
    return " ".join(best_final[1])


# ==============================================================================
# 5. Phase-Shift-Invariant Multi-Model CTC Viterbi Ensemble
#    (BiLSTM-CTC + Conformer-CTC + MultiScale-BiGRU-CTC + Corpus Word/Char LM)
# ==============================================================================
def split_multi_model_anchored_spans(
    fr_chunk: str,
    model_lps: Sequence[np.ndarray],
    space_idx: int,
    min_space_logp: float = -0.20,
) -> List[Tuple[str, List[np.ndarray]]]:
    """
    Partition `fr_chunk` and each model's `(2T, V)` log-prob matrix at joint space boundaries
    where EVERY model confidently emits `' '`, slicing each model at its OWN space peak `(f_l, f_r)`
    so 1-2 frame CTC phase shifts between BiLSTM and Conformer NEVER misalign!
    """
    if not fr_chunk or not model_lps or model_lps[0].shape[0] == 0:
        return [(fr_chunk, list(model_lps))]

    n_models = len(model_lps)
    t_totals = [lp.shape[0] for lp in model_lps]
    argmax_list = [np.argmax(lp, axis=-1) for lp in model_lps]

    last_f_rights = [0] * n_models
    last_fr_idx = -1
    cuts: List[Tuple[int, List[Tuple[int, int]]]] = []

    for i, ch in enumerate(fr_chunk):
        if ch != " " or i == 0 or i == len(fr_chunk) - 1 or i <= last_fr_idx + 1:
            continue
        center = 2 * i
        per_model_bounds: List[Tuple[int, int]] = []
        ok = True
        for k in range(n_models):
            t_tot = t_totals[k]
            lp_k = model_lps[k]
            am_k = argmax_list[k]
            lo = max(last_f_rights[k] + 2, center - 4)
            hi = min(t_tot - 2, center + 5)
            if hi <= lo:
                ok = False
                break
            win_sp = lp_k[lo:hi, space_idx]
            rel = int(np.argmax(win_sp))
            if float(win_sp[rel]) < min_space_logp:
                ok = False
                break
            f_sp = lo + rel
            if int(am_k[f_sp]) != space_idx:
                ok = False
                break
            f_l = f_sp
            while f_l > last_f_rights[k] + 1 and int(am_k[f_l - 1]) == space_idx:
                f_l -= 1
            f_r = f_sp + 1
            while f_r < t_tot - 1 and int(am_k[f_r]) == space_idx:
                f_r += 1
            if f_l <= last_f_rights[k] or f_r >= t_tot:
                ok = False
                break
            per_model_bounds.append((f_l, f_r))

        if ok:
            cuts.append((i, per_model_bounds))
            for k in range(n_models):
                last_f_rights[k] = per_model_bounds[k][1]
            last_fr_idx = i

    if not cuts:
        return [(fr_chunk, list(model_lps))]

    spans: List[Tuple[str, List[np.ndarray]]] = []
    fr_s = 0
    f_starts = [0] * n_models
    for fr_i, bounds in cuts:
        spans.append((
            fr_chunk[fr_s:fr_i],
            [model_lps[k][f_starts[k] : bounds[k][0]] for k in range(n_models)],
        ))
        fr_s = fr_i + 1
        for k in range(n_models):
            f_starts[k] = bounds[k][1]

    spans.append((
        fr_chunk[fr_s:],
        [model_lps[k][f_starts[k] : t_totals[k]] for k in range(n_models)],
    ))
    return spans


def viterbi_multi_model_decode(
    fr_chunk: str,
    weighted_model_lps: Sequence[Tuple[np.ndarray, float]],
    itos: Sequence[str],
    stoi: Dict[str, int],
    space_idx: int,
    lm: Optional[EgyptianCorpusLM] = None,
    beam_per_model: int = 6,
    temp: float = 1.25,
    alpha_word: float = 0.16,
    word_center: float = 11.2,
    alpha_char: float = 0.04,
    char_center: float = 1.8,
    return_nbest_chunks: int = 0,
) -> str | List[Tuple[str, float]]:
    """
    Exact Span-Anchored Viterbi Log-Linear Ensemble combining K diverse CTC models
    (e.g. 4-Layer BiLSTM-CTC + 6-Layer Conformer-CTC + 5-Layer MultiScale BiGRU-CTC)
    with the 9.81M-chunk Egyptian Corpus Word Bigram & Char 4-Gram LM!
    """
    if not weighted_model_lps:
        return [] if return_nbest_chunks > 0 else ""

    model_lps = [x[0] for x in weighted_model_lps]
    w_sum = sum(x[1] for x in weighted_model_lps)
    weights = [x[1] / max(1e-9, w_sum) for x in weighted_model_lps]

    spans = split_multi_model_anchored_spans(fr_chunk, model_lps, space_idx=space_idx)
    span_cands: List[List[Tuple[str, float, str, str]]] = []

    for fr_sp, lps_k in spans:
        if any(lp.shape[0] == 0 for lp in lps_k):
            span_cands.append([("", 0.0, "", "")])
            continue

        cand_set: List[str] = []
        seen = set()
        for lp_k in lps_k:
            lp_prop = apply_temperature_logprobs(lp_k, temp) if temp != 1.0 else lp_k
            nbest = ctc_prefix_beam_decode(
                lp_prop,
                itos,
                lm=None,
                beam_size=beam_per_model,
                top_k_tokens=6,
                conf_skip_logp=-0.0004,
                alpha_word=0.0,
                alpha_char=0.0,
                char_bonus=0.0,
                blank_shift=0.0,
                return_nbest=True,
            )
            for surf, _, _ in nbest:
                if surf not in seen:
                    seen.add(surf)
                    cand_set.append(surf)

        raw_items: List[Tuple[str, float]] = []
        for surf in cand_set:
            tids = [stoi[c] for c in surf if c in stoi and stoi[c] > 4]
            if len(tids) != len(surf):
                continue
            ens_ll = 0.0
            for lp_k, w_k in zip(lps_k, weights):
                ens_ll += w_k * ctc_forward_logprob(lp_k, tids)
            raw_items.append((surf, ens_ll))

        raw_items.sort(key=lambda x: x[1], reverse=True)
        best_ll = raw_items[0][1] if raw_items else NEG_INF
        scored_cands: List[Tuple[str, float, str, str]] = []

        for surf, ens_ll in raw_items:
            if ens_ll < best_ll - 10.0 and len(scored_cands) >= 1:
                continue
            unary = ens_ll
            if lm is not None and alpha_char > 0.0 and surf:
                s_pad = "^" + surf
                c_sc = 0.0
                for ci in range(1, len(s_pad)):
                    ctx3 = s_pad[max(0, ci - 3) : ci]
                    c_sc += lm.char4_logp(ctx3, s_pad[ci]) + char_center
                unary += alpha_char * c_sc

            words_in_sp = [w.strip(_PUNCT_STRIP) for w in surf.split(" ") if w.strip(_PUNCT_STRIP)]
            if lm is not None and alpha_word > 0.0 and len(words_in_sp) >= 2:
                for wi in range(1, len(words_in_sp)):
                    unary += alpha_word * (lm.word_logp(words_in_sp[wi - 1], words_in_sp[wi]) + word_center)

            first_w = words_in_sp[0] if words_in_sp else ""
            last_w = words_in_sp[-1] if words_in_sp else ""
            scored_cands.append((surf, unary, first_w, last_w))

        if not scored_cands:
            scored_cands.append((cand_set[0] if cand_set else "", 0.0, "", ""))
        span_cands.append(scored_cands)

    m_spans = len(span_cands)
    if m_spans == 0:
        return [] if return_nbest_chunks > 0 else ""

    k_paths = max(1, return_nbest_chunks)
    dp_prev: List[Tuple[float, List[str], str]] = []
    for surf, unary, first_w, last_w in span_cands[0]:
        sc = unary
        if lm is not None and alpha_word > 0.0 and first_w:
            sc += alpha_word * (lm.word_logp("", first_w) + word_center)
        dp_prev.append((sc, [surf], last_w))

    for m in range(1, m_spans):
        cur_cands = span_cands[m]
        dp_cur: List[Tuple[float, List[str], str]] = []
        for surf, unary, first_w, last_w in cur_cands:
            if k_paths == 1:
                best_sc = NEG_INF
                best_path: List[str] = []
                for prev_sc, prev_path, prev_last_w in dp_prev:
                    trans = 0.0
                    if lm is not None and alpha_word > 0.0 and first_w:
                        trans = alpha_word * (lm.word_logp(prev_last_w, first_w) + word_center)
                    cand_tot = prev_sc + unary + trans
                    if cand_tot > best_sc:
                        best_sc = cand_tot
                        best_path = prev_path
                n_last_w = last_w if last_w else (dp_prev[0][2] if dp_prev else "")
                dp_cur.append((best_sc, best_path + [surf], n_last_w))
            else:
                local_list = []
                for prev_sc, prev_path, prev_last_w in dp_prev:
                    trans = 0.0
                    if lm is not None and alpha_word > 0.0 and first_w:
                        trans = alpha_word * (lm.word_logp(prev_last_w, first_w) + word_center)
                    n_last_w = last_w if last_w else prev_last_w
                    local_list.append((prev_sc + unary + trans, prev_path + [surf], n_last_w))
                local_list.sort(key=lambda x: x[0], reverse=True)
                dp_cur.extend(local_list[:k_paths])
        if k_paths > 1 and len(dp_cur) > k_paths * 3:
            dp_cur.sort(key=lambda x: x[0], reverse=True)
            dp_cur = dp_cur[: k_paths * 3]
        dp_prev = dp_cur

    dp_prev.sort(key=lambda x: x[0], reverse=True)
    if return_nbest_chunks > 0:
        out_nb: List[Tuple[str, float]] = []
        seen_s = set()
        for sc, path, _ in dp_prev:
            txt = " ".join(path)
            if txt not in seen_s:
                seen_s.add(txt)
                out_nb.append((txt, sc))
                if len(out_nb) >= return_nbest_chunks:
                    break
        return out_nb
    return " ".join(dp_prev[0][1])


