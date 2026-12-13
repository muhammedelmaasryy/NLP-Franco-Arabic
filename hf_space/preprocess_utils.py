"""
Reusable preprocessing, phonetic alignment, sub-chunking, inference reconstruction,
and CER/WER evaluation utilities for Egyptian Arabizi (Franco) -> Egyptian Arabic.

Shared across:
  - preprocessing.ipynb (Colab / Kaggle / local split & Parquet builder)
  - Model DataLoaders (toggleable lowercase & strip_tashkeel flags)
  - predict_submission.py & Working Demo (lossless chunking & re-stitching)
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from typing import Dict, List, Sequence, Tuple

try:
    from rapidfuzz.distance import Levenshtein as _RFLev
except ImportError:
    _RFLev = None

# ==============================================================================
# 1. Pre-Compiled Regexes & Translation Tables
# ==============================================================================
RE_EMOJI = re.compile(
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2300-\u23FF\u2B50\uFE0F\u200D]"
)
RE_INVISIBLE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060\uFEFF]")
RE_URL_EMAIL = re.compile(
    r"(?:https?://\S+|www\.\S+|\b[\w.+-]+@[\w-]+\.[\w.-]+\b)", re.IGNORECASE
)
RE_EMOTICON = re.compile(
    r"(?:^|(?<=\s))[:;=8xX][-']?[DpP)(\\/|oO3]+(?=\s|$)"
)

# All Arabic letters (including dialectal/Persian loan letters), excluding Tatweel & Tashkeel
RE_AR_ANY_LETTER = re.compile(r"[\u0621-\u063F\u0641-\u064A\u0671-\u06D3]")
# All Latin letters (ASCII + Latin Extended accented chars like ā)
RE_LAT_ALL = re.compile(r"[A-Za-z\u00C0-\u024F]")

RE_W_DIG = re.compile(r"[0-9]")
RE_E_DIG = re.compile(r"[\u0660-\u0669]")

# Standalone number detector (excludes apostrophe ' so Arabizi 3'/7' are preserved;
# includes Arabic punctuation ، ؛ ؟ ٪ ـ ٫ ٬)
RE_STANDALONE_NUM = re.compile(
    r"(?:^|[\s(\[{,;:!?\-\"\u060C\u061B\u061F\u0640])"
    r"([0-9\u0660-\u0669]+(?:[.,:/\-\u066B\u066C][0-9\u0660-\u0669]+)*)"
    r"(?=$|[\s)\]}.,;:!?%\"\-\u060C\u061B\u061F\u066A])"
)

# Smart Tatweel cleanup: strip decorative multi-tatweel (جمــــيل) and mid-word Arabic-to-Arabic
# tatweel (الـجلوكوما -> الجلوكوما), while preserving grammatical الـ٤٨, لـ٤, هـ)
RE_MULTI_TATWEEL = re.compile(r"\u0640{2,}")
RE_MIDWORD_TATWEEL = re.compile(
    r"(?<=[\u0621-\u063F\u0641-\u064A\u0671-\u06D3])\u0640"
    r"(?=[\u0621-\u063F\u0641-\u064A\u0671-\u06D3])"
)
RE_DANGLING_CLITIC = re.compile(
    r"(?:^|\s)(?:و?الـ|بالـ|للـ|بـ|لـ|كـ|فـ)(?=\s*$|\s*[،.؟!:؛,\)\]\-\"])"
)

RE_TASHKEEL_ALL = re.compile(r"[\u064B-\u065F\u0670]")
RE_TASHKEEL_NO_FATHATAN = re.compile(r"[\u064C-\u065F\u0670]")

RE_HORIZ_SPACE = re.compile(r"[ \t\r\f\v]+")
RE_EMPTY_BRACKETS = re.compile(r"\(\s*\)|\[\s*\]|«\s*»|\"\"|''")
RE_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?،؛؟])")
RE_SENT_SPLIT_FR = re.compile(r"(?<=[.!?;])\s+")
RE_SENT_SPLIT_EG = re.compile(r"(?<=[.!?؟؛])\s+")
RE_NON_ALNUM = re.compile(r"[^a-z0-9]+")

EASTERN_TO_WESTERN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
WESTERN_TO_EASTERN = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

FR_SMART_NORM = str.maketrans({
    "’": "'", "‘": "'",
    "“": '"', "”": '"', "«": '"', "»": '"',
    "–": "-", "—": "-",
    "،": ",", "؛": ";", "؟": "?", "٪": "%",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
})

EG_SMART_NORM = str.maketrans({
    "’": "'", "‘": "'",
    "“": '"', "”": '"',
    "–": "-", "—": "-",
    "0": "٠", "1": "١", "2": "٢", "3": "٣", "4": "٤",
    "5": "٥", "6": "٦", "7": "٧", "8": "٨", "9": "٩",
})

_LEAD_PUNCT = "([{\"'«،,:;-–—"
_TRAIL_PUNCT = ")]}\"'».,;:!?،؛؟-–—"


# ==============================================================================
# 2. Normalization & Tashkeel Helpers
# ==============================================================================
def strip_tashkeel(text: str, keep_tanween_fath: bool = False) -> str:
    """Strip Arabic diacritics, optionally preserving Tanween Fath (U+064B)."""
    if keep_tanween_fath:
        return RE_TASHKEEL_NO_FATHATAN.sub("", text)
    return RE_TASHKEEL_ALL.sub("", text)


def _collapse_line_spaces(text: str) -> str:
    if "\n" not in text:
        return RE_HORIZ_SPACE.sub(" ", text).strip()
    return "\n".join(RE_HORIZ_SPACE.sub(" ", line).strip() for line in text.split("\n"))


def normalize_franco(text: str, lowercase: bool = False) -> str:
    """
    CER-safe Franco normalization:
      - Unicode NFC, remove emojis & invisible control chars
      - Standardize smart quotes/dashes, Eastern digits -> 0-9, Arabic punct -> ASCII
      - Preserve all Arabizi numerals & apostrophe digraphs (2, 3, 3', 5, 6, 7, 7', 8, 9...)
      - Preserve original [A-Z] casing unless lowercase=True
    """
    s = unicodedata.normalize("NFC", text)
    s = RE_EMOJI.sub("", s)
    s = RE_INVISIBLE.sub("", s)
    s = s.translate(FR_SMART_NORM)
    s = _collapse_line_spaces(s)
    if lowercase:
        s = s.lower()
    return s


def normalize_egyptian(
    text: str,
    strip_tashkeel_flag: bool = False,
    keep_tanween_fath: bool = True,
) -> str:
    """
    CER-safe Egyptian Arabic normalization:
      - Unicode NFC, remove emojis & invisible control chars
      - Map Western digits 0-9 -> Eastern Arabic digits ٠-٩ (TA Note 5)
      - Strip decorative multi-tatweel & mid-word Arabic-to-Arabic tatweel,
        while preserving grammatical single tatweel (الـ٤٨, لـ٤, هـ))
      - NEVER normalize Hamzas (أ/إ/آ/ؤ/ئ), ة, ى, or dialectal چ/ڤ/پ/گ
      - Keep Tashkeel intact unless strip_tashkeel_flag=True
    """
    s = unicodedata.normalize("NFC", text)
    s = RE_EMOJI.sub("", s)
    s = RE_INVISIBLE.sub("", s)
    s = s.translate(EG_SMART_NORM)
    s = RE_MULTI_TATWEEL.sub("", s)
    s = RE_MIDWORD_TATWEEL.sub("", s)
    if strip_tashkeel_flag:
        s = strip_tashkeel(s, keep_tanween_fath=keep_tanween_fath)
    s = _collapse_line_spaces(s)
    return s


def doc_fingerprint(fr_doc: str) -> str:
    """Deterministic near-duplicate fingerprint from first + last 120 alphanumeric chars."""
    cleaned = RE_NON_ALNUM.sub("", fr_doc.lower())
    sig = cleaned if len(cleaned) <= 240 else f"{cleaned[:120]}|{cleaned[-120:]}"
    return hashlib.blake2b(sig.encode("utf-8"), digest_size=8).hexdigest()


# ==============================================================================
# 3. Phonetic Consonant Skeleton & Levenshtein Alignment
# ==============================================================================
_AR_TO_SKEL: Dict[int, str] = {
    ord("أ"): "2", ord("إ"): "2", ord("آ"): "2", ord("ء"): "2", ord("ؤ"): "2", ord("ئ"): "2",
    ord("ب"): "b", ord("پ"): "b",
    ord("ت"): "t", ord("ط"): "t", ord("ة"): "t",
    ord("ث"): "s", ord("س"): "s", ord("ص"): "s", ord("ش"): "s", ord("ز"): "s", ord("ذ"): "s", ord("ظ"): "s",
    ord("ج"): "g", ord("چ"): "g", ord("ق"): "g", ord("ك"): "g", ord("ک"): "g", ord("گ"): "g",
    ord("ح"): "7", ord("خ"): "7", ord("ه"): "7",
    ord("ع"): "3", ord("غ"): "3",
    ord("د"): "d", ord("ض"): "d",
    ord("ر"): "r", ord("ف"): "f", ord("ڤ"): "f", ord("ل"): "l", ord("م"): "m", ord("ن"): "n",
    ord("و"): "w", ord("ي"): "y", ord("ى"): "y", ord("ی"): "y",
    ord("٠"): "0", ord("١"): "1", ord("٢"): "2", ord("٣"): "3", ord("٤"): "4",
    ord("٥"): "5", ord("٦"): "6", ord("٧"): "7", ord("٨"): "8", ord("٩"): "9",
    ord("0"): "0", ord("1"): "1", ord("2"): "2", ord("3"): "3", ord("4"): "4",
    ord("5"): "5", ord("6"): "6", ord("7"): "7", ord("8"): "8", ord("9"): "9",
}

_FR_DIGRAPHS: Tuple[Tuple[str, str], ...] = (
    ("sh", "s"), ("ch", "s"), ("th", "s"), ("dh", "s"),
    ("kh", "7"), ("gh", "3"), ("ph", "f"),
    ("3'", "3"), ("7'", "7"), ("5'", "7"), ("6'", "s"), ("9'", "d"), ("2'", "2"),
)

_FR_CHAR_MAP: Dict[str, str] = {
    "2": "2", "3": "3", "5": "7", "6": "t", "7": "7", "8": "g", "9": "s",
    "b": "b", "p": "b", "t": "t", "s": "s", "z": "s", "x": "s",
    "c": "g", "k": "g", "q": "g", "g": "g", "j": "g",
    "h": "7", "d": "d", "r": "r", "f": "f", "v": "f",
    "l": "l", "m": "m", "n": "n", "w": "w", "y": "y",
}


def ar_skeleton(text: str) -> str:
    """Map Arabic text into a coarse phonetic consonant skeleton."""
    out: List[str] = []
    prev = ""
    for ch in text:
        m = _AR_TO_SKEL.get(ord(ch))
        if m:
            if m != prev or ("0" <= ch <= "9") or ("\u0660" <= ch <= "\u0669"):
                out.append(m)
            prev = m
        elif ch == " ":
            prev = ""
    return "".join(out)


def fr_skeleton(text: str) -> str:
    """Map Franco text into the same coarse phonetic consonant skeleton."""
    s = text.lower()
    for dg, rep in _FR_DIGRAPHS:
        if dg in s:
            s = s.replace(dg, rep)
    out: List[str] = []
    prev = ""
    for ch in s:
        m = _FR_CHAR_MAP.get(ch)
        if m:
            if m != prev:
                out.append(m)
            prev = m
        elif ch in "014":
            out.append(ch)
            prev = ch
        elif ch == " ":
            prev = ""
    return "".join(out)


def _py_levenshtein(a: Sequence, b: Sequence) -> int:
    if len(a) > len(b):
        a, b = b, a
    prev = list(range(len(a) + 1))
    for j, cb in enumerate(b, 1):
        curr = [j] + [0] * len(a)
        for i, ca in enumerate(a, 1):
            cost = 0 if ca == cb else 1
            curr[i] = min(curr[i - 1] + 1, prev[i] + 1, prev[i - 1] + cost)
        prev = curr
    return prev[-1]


def levenshtein_distance(a: Sequence, b: Sequence) -> int:
    if _RFLev is not None:
        return int(_RFLev.distance(a, b))
    return _py_levenshtein(a, b)


def banded_edit_similarity(a: str, b: str, max_len_diff_ratio: float = 0.60) -> float:
    """Fast normalized Levenshtein similarity in [0, 1] with length-ratio early exit."""
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 1.0
    if la == 0 or lb == 0:
        return 0.0
    mx = la if la >= lb else lb
    if abs(la - lb) / mx > max_len_diff_ratio:
        return 0.0
    if _RFLev is not None:
        return float(_RFLev.normalized_similarity(a, b))
    return 1.0 - _py_levenshtein(a, b) / mx


def align_document_lines(
    fr_doc: str, eg_doc: str, min_sim: float = 0.55
) -> Tuple[List[Tuple[str, str]], str]:
    """
    Align multi-line Franco and Egyptian documents into paired lines.
      - Equal non-empty line counts: pair 1-to-1 with silent-shift skeleton sanity check.
      - Mismatched line counts (or silently shifted equal-count docs): monotonic window
        phonetic skeleton alignment, salvaging clean pairs (e.g., ID=2, ID=17, ID=32).
    """
    flines = [x.strip() for x in fr_doc.splitlines() if x.strip()]
    elines = [x.strip() for x in eg_doc.splitlines() if x.strip()]
    if not flines or not elines:
        return [], "empty"

    if len(flines) == len(elines):
        shifted = False
        for fl, el in zip(flines, elines):
            if len(fl) >= 15 and len(el) >= 15:
                r = len(el) / len(fl)
                if r < 0.35 or r > 1.65:
                    if banded_edit_similarity(fr_skeleton(fl), ar_skeleton(el), 0.75) < 0.30:
                        shifted = True
                        break
        if not shifted:
            return list(zip(flines, elines)), "matched_1to1"

    # Monotonic window phonetic skeleton alignment
    el_skels = [ar_skeleton(el) for el in elines]
    window = max(6, abs(len(elines) - len(flines)) + 4)
    pairs: List[Tuple[str, str]] = []
    ei = 0
    for fl in flines:
        if ei >= len(elines):
            break
        fsk = fr_skeleton(fl)
        best_j = -1
        best_s = 0.0
        end_j = min(len(elines), ei + window)
        for j in range(ei, end_j):
            sim = banded_edit_similarity(fsk, el_skels[j], max_len_diff_ratio=0.65)
            if sim > best_s:
                best_s = sim
                best_j = j
        if best_s >= min_sim and best_j >= 0:
            pairs.append((fl, elines[best_j]))
            ei = best_j + 1
    return pairs, "salvaged_monotonic"


# ==============================================================================
# 4. Line Filtering & Surgical Dual-Side Cleaning (TA Notes 2, 3, 4, 5, 6)
# ==============================================================================
def _split_token_punct(tok: str) -> Tuple[str, str, str]:
    i = 0
    n = len(tok)
    while i < n and tok[i] in _LEAD_PUNCT:
        i += 1
    j = n
    while j > i and tok[j - 1] in _TRAIL_PUNCT:
        j -= 1
    return tok[:i], tok[i:j], tok[j:]


def _remove_tokens_from_line(line: str, targets: Counter, case_insensitive: bool) -> str:
    rem = Counter(targets)
    out_toks: List[str] = []
    for tok in line.split():
        lead, core, trail = _split_token_punct(tok)
        key = core.lower() if case_insensitive else core
        if core and rem.get(key, 0) > 0:
            rem[key] -= 1
            leftover = lead + trail
            if leftover and leftover not in ("()", "[]", '""', "''", "«»"):
                # Keep trailing sentence punctuation cleanly
                clean_lo = RE_EMPTY_BRACKETS.sub("", leftover).strip()
                if clean_lo:
                    out_toks.append(clean_lo)
        else:
            out_toks.append(tok)
    s = " ".join(out_toks)
    s = RE_EMPTY_BRACKETS.sub("", s)
    s = RE_SPACE_BEFORE_PUNCT.sub(r"\1", s)
    return RE_HORIZ_SPACE.sub(" ", s).strip()


def _normalize_num_str(s: str) -> str:
    return (
        s.translate(EASTERN_TO_WESTERN)
        .replace("٫", ".")
        .replace("٬", "")
        .replace(",", "")
        .strip(".:/-")
    )


def clean_aligned_line_pair(fr_line: str, eg_line: str) -> Tuple[str, str, str]:
    """
    Apply all TA Notes (2, 3, 4, 5, 6) and normalization to an aligned line pair.
    Returns: (clean_fr, clean_eg, status_tag)
      Kept statuses: "kept_clean", "kept_surgical"
      Dropped statuses: "drop_*"
    """
    fl = unicodedata.normalize("NFC", fr_line)
    el = unicodedata.normalize("NFC", eg_line)
    had_surgical = False

    # 1. Strip Unicode emojis & invisible control chars (TA Note 4)
    fl = RE_INVISIBLE.sub("", RE_EMOJI.sub("", fl))
    el = RE_INVISIBLE.sub("", RE_EMOJI.sub("", el))

    # Strip ASCII emoticons (Cluster 3B)
    if RE_EMOTICON.search(fl) or RE_EMOTICON.search(el):
        fl = RE_EMOTICON.sub("", fl)
        el = RE_EMOTICON.sub("", el)
        had_surgical = True

    # 2. Drop URLs / emails (Cluster 3A)
    if RE_URL_EMAIL.search(fl) or RE_URL_EMAIL.search(el):
        return "", "", "drop_3a_url_email"

    # 3. TA Note 2: Arabic letters in Franco
    if RE_AR_ANY_LETTER.search(fl):
        ar_cnt = len(RE_AR_ANY_LETTER.findall(fl))
        lat_cnt = len(RE_LAT_ALL.findall(fl))
        if ar_cnt > lat_cnt:
            return "", "", "drop_2a_mostly_arabic"

        pure_ar_fr = Counter()
        for tok in fl.split():
            _, core, _ = _split_token_punct(tok)
            if not core:
                continue
            has_ar = bool(RE_AR_ANY_LETTER.search(core))
            has_lat_or_dig = bool(RE_LAT_ALL.search(core) or RE_W_DIG.search(core))
            if has_ar and has_lat_or_dig:
                return "", "", "drop_2b_glued_hybrid"
            if has_ar:
                pure_ar_fr[core] += 1

        if pure_ar_fr:
            eg_core_counts = Counter(_split_token_punct(t)[1] for t in el.split())
            if all(eg_core_counts.get(k, 0) == cnt for k, cnt in pure_ar_fr.items()):
                fl = _remove_tokens_from_line(fl, pure_ar_fr, case_insensitive=False)
                el = _remove_tokens_from_line(el, pure_ar_fr, case_insensitive=False)
                had_surgical = True
            else:
                return "", "", "drop_2c2_unmatched_arabic"

    # 4. TA Note 3: Latin letters in Egyptian
    if RE_LAT_ALL.search(el):
        lat_eg = Counter()
        for tok in el.split():
            if not RE_LAT_ALL.search(tok):
                continue
            _, core, _ = _split_token_punct(tok)
            if not core or RE_AR_ANY_LETTER.search(core) or "\u0640" in core:
                # Glued Arabic+Latin token in Egyptian like وPG2a, بالـrbST, ناسا/CXC
                return "", "", "drop_3d_unmatched_latin"
            lat_eg[core.lower()] += 1

        if lat_eg:
            fr_core_counts = Counter(_split_token_punct(t)[1].lower() for t in fl.split())
            if all(fr_core_counts.get(k, 0) == cnt for k, cnt in lat_eg.items()):
                fl = _remove_tokens_from_line(fl, lat_eg, case_insensitive=True)
                el = _remove_tokens_from_line(el, lat_eg, case_insensitive=True)
                had_surgical = True
            else:
                return "", "", "drop_3d_unmatched_latin"

    # 5. TA Note 6: Standalone number mismatch (5B / 5C)
    fr_nums = RE_STANDALONE_NUM.findall(fl)
    eg_nums = RE_STANDALONE_NUM.findall(el)
    if fr_nums and not eg_nums:
        return "", "", "drop_5b_num_mismatch"
    if eg_nums and not fr_nums:
        return "", "", "drop_5c_num_mismatch"
    if fr_nums and eg_nums:
        fn_set = {_normalize_num_str(x) for x in fr_nums}
        en_set = {_normalize_num_str(x) for x in eg_nums}
        if fn_set.isdisjoint(en_set):
            return "", "", "drop_5b_num_mismatch"

    # 6. Stage 4 Normalization (preserves Franco case, Egyptian Hamzas/ة/ى/Tashkeel & grammatical ـ)
    fl = normalize_franco(fl, lowercase=False)
    el = normalize_egyptian(el, strip_tashkeel_flag=False)
    fl = RE_SPACE_BEFORE_PUNCT.sub(r"\1", RE_EMPTY_BRACKETS.sub("", fl))
    el = RE_SPACE_BEFORE_PUNCT.sub(r"\1", RE_EMPTY_BRACKETS.sub("", el))
    fl = RE_HORIZ_SPACE.sub(" ", fl).strip()
    el = RE_HORIZ_SPACE.sub(" ", el).strip()

    # 7. Hard post-clean safety & length-ratio gates
    if (
        RE_AR_ANY_LETTER.search(fl)
        or RE_LAT_ALL.search(el)
        or RE_W_DIG.search(el)
        or RE_E_DIG.search(fl)
    ):
        return "", "", "drop_residual_noise"

    if RE_DANGLING_CLITIC.search(el):
        return "", "", "drop_3d_dangling_clitic"

    if len(fl) < 2 or len(el) < 2:
        return "", "", "drop_empty"

    ratio = len(el) / len(fl)
    if ratio < 0.35 or ratio > 1.65:
        return "", "", "drop_length_ratio"

    return fl, el, ("kept_surgical" if had_surgical else "kept_clean")


# ==============================================================================
# 5. <= 224-Char Sub-Chunking (Train) & Lossless Inference Chunker
# ==============================================================================
def _find_fr_cut(text: str, max_len: int) -> int:
    """Find best word/punctuation split index <= max_len in Franco text."""
    cut = text.rfind(" ", 0, max_len + 1)
    if cut >= max_len // 3:
        return cut
    for p in (",", ";", ":", "-", "/", ")"):
        pcut = text.rfind(p, 0, max_len)
        if pcut >= max_len // 3:
            return pcut + 1
    return -1


def subchunk_aligned_pair(
    fr_line: str, eg_line: str, max_len: int = 224, _depth: int = 0
) -> List[Tuple[str, str]]:
    """
    Split a clean aligned training line pair into <= max_len char sub-chunks:
      Pass 1: Aligned sentence punctuation split (. ? ! ; <-> . ! ? ؟ ؛)
      Pass 2: Word-boundary phonetic skeleton Levenshtein split
    """
    if len(fr_line) <= max_len:
        return [(fr_line, eg_line)]
    if _depth > 8:
        return []

    # Pass 1: Aligned sentence split
    f_parts = RE_SENT_SPLIT_FR.split(fr_line)
    e_parts = RE_SENT_SPLIT_EG.split(eg_line)
    if len(f_parts) > 1 and len(f_parts) == len(e_parts):
        ok = True
        for fp, ep in zip(f_parts, e_parts):
            if not fp or not ep:
                ok = False
                break
            r = len(ep) / len(fp)
            if r < 0.35 or r > 1.65:
                ok = False
                break
            if len(fp) >= 12 and banded_edit_similarity(fr_skeleton(fp), ar_skeleton(ep), 0.70) < 0.45:
                ok = False
                break
        if ok:
            chunks: List[Tuple[str, str]] = []
            for fp, ep in zip(f_parts, e_parts):
                chunks.extend(subchunk_aligned_pair(fp.strip(), ep.strip(), max_len=max_len, _depth=_depth + 1))
            return chunks

    # Pass 2: Iterative word-boundary skeleton alignment split
    results: List[Tuple[str, str]] = []
    fr_rem, eg_rem = fr_line, eg_line
    guard = 0
    while len(fr_rem) > max_len and guard < 40:
        guard += 1
        cut_f = _find_fr_cut(fr_rem, max_len)
        if cut_f <= 0:
            return results  # degenerate unsplittable >224-char token
        fr_head = fr_rem[:cut_f].strip()
        fr_tail = fr_rem[cut_f:].strip()
        if not fr_head or not fr_tail:
            break

        eg_words = eg_rem.split()
        if len(eg_words) < 2:
            break

        prop = len(fr_head) / max(1, len(fr_rem))
        est_w = max(1, min(len(eg_words) - 1, round(prop * len(eg_words))))
        f_head_sk = fr_skeleton(fr_head)
        f_tail_sk = fr_skeleton(fr_tail)

        best_w = -1
        best_score = -1.0
        best_head_sim = 0.0
        lo = max(1, est_w - 7)
        hi = min(len(eg_words), est_w + 8)
        for w in range(lo, hi):
            eg_h = " ".join(eg_words[:w])
            eg_t = " ".join(eg_words[w:])
            rh = len(eg_h) / max(1, len(fr_head))
            if rh < 0.32 or rh > 1.75:
                continue
            sh = banded_edit_similarity(f_head_sk, ar_skeleton(eg_h), 0.70)
            st = banded_edit_similarity(f_tail_sk, ar_skeleton(eg_t), 0.70)
            score = 0.6 * sh + 0.4 * st
            if score > best_score:
                best_score = score
                best_w = w
                best_head_sim = sh

        if best_w < 0 or best_head_sim < 0.42:
            return results

        eg_head = " ".join(eg_words[:best_w]).strip()
        eg_tail = " ".join(eg_words[best_w:]).strip()
        rh = len(eg_head) / max(1, len(fr_head))
        if 0.35 <= rh <= 1.65 and len(fr_head) <= max_len:
            results.append((fr_head, eg_head))
        fr_rem, eg_rem = fr_tail, eg_tail

    if fr_rem and eg_rem and len(fr_rem) <= max_len:
        rt = len(eg_rem) / max(1, len(fr_rem))
        if 0.35 <= rt <= 1.65:
            results.append((fr_rem, eg_rem))
    return results


def _split_single_line_inference(line: str, max_len: int) -> Tuple[List[str], List[str]]:
    """Split one normalized Franco line into <= max_len pieces with exact separators."""
    if len(line) <= max_len:
        return [line], []

    chunks: List[str] = []
    seps: List[str] = []

    # First try splitting on sentence boundaries separated by single space
    sent_parts = re.split(r"(?<=[.!?;]) ", line)
    for s_idx, sp in enumerate(sent_parts):
        if s_idx > 0:
            seps.append(" ")
        rem = sp
        first_in_sp = True
        while len(rem) > max_len:
            if not first_in_sp:
                pass
            cut = rem.rfind(" ", 0, max_len + 1)
            if cut > 0:
                chunks.append(rem[:cut])
                seps.append(" ")
                rem = rem[cut + 1:]
            else:
                chunks.append(rem[:max_len])
                seps.append("")
                rem = rem[max_len:]
            first_in_sp = False
        chunks.append(rem)
    return chunks, seps


def chunk_franco_for_inference(
    doc_text: str, max_len: int = 224, lowercase: bool = False
) -> Tuple[List[str], List[str]]:
    """
    Losslessly split a raw or normalized multi-line Franco document into <= max_len chunks
    for model inference, preserving exact newline & space separators so:
        restitch_chunks(*chunk_franco_for_inference(doc)) == normalize_franco(doc)
    """
    norm_doc = normalize_franco(doc_text, lowercase=lowercase)
    if not norm_doc:
        return [""], []

    lines = norm_doc.split("\n")
    all_chunks: List[str] = []
    all_seps: List[str] = []
    for l_idx, line in enumerate(lines):
        if l_idx > 0:
            all_seps.append("\n")
        c_list, s_list = _split_single_line_inference(line, max_len=max_len)
        all_chunks.extend(c_list)
        all_seps.extend(s_list)
    return all_chunks, all_seps


def restitch_chunks(preds: Sequence[str], seps: Sequence[str]) -> str:
    """Re-assemble chunk predictions using the exact separators from chunk_franco_for_inference."""
    if not preds:
        return ""
    if len(seps) != len(preds) - 1:
        raise ValueError(f"Expected len(seps) == len(preds)-1, got {len(seps)} vs {len(preds)}")
    parts: List[str] = [preds[0]]
    for sep, pred in zip(seps, preds[1:]):
        parts.append(sep)
        parts.append(pred)
    return "".join(parts)


# ==============================================================================
# 6. Competition Evaluation Metrics (Corpus CER, WER, Exact-Match)
# ==============================================================================
def compute_corpus_cer(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Corpus-level Character Error Rate: sum(char edit distance) / sum(ref chars)."""
    if len(preds) != len(refs):
        raise ValueError("preds and refs must have equal length.")
    total_edits = 0
    total_chars = 0
    for p, r in zip(preds, refs):
        total_edits += levenshtein_distance(p, r)
        total_chars += len(r)
    return total_edits / max(1, total_chars)


def compute_wer(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Corpus-level Word Error Rate: sum(word edit distance) / sum(ref words)."""
    if len(preds) != len(refs):
        raise ValueError("preds and refs must have equal length.")
    total_edits = 0
    total_words = 0
    for p, r in zip(preds, refs):
        pw = p.split()
        rw = r.split()
        total_edits += levenshtein_distance(pw, rw)
        total_words += len(rw)
    return total_edits / max(1, total_words)


def compute_exact_match(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Fraction of predictions matching references exactly (after outer strip)."""
    if not refs:
        return 0.0
    if len(preds) != len(refs):
        raise ValueError("preds and refs must have equal length.")
    matches = sum(1 for p, r in zip(preds, refs) if p.strip() == r.strip())
    return matches / len(refs)
