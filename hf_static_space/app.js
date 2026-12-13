/**
 * Browser-side Egyptian Arabizi (Franco) -> Egyptian Arabic Transliteration Engine.
 * Runs the INT8-quantized 4-Layer BiLSTM-CTC model 100% locally via ONNX Runtime Web (WASM).
 * Zero backend server required — deploys free on Hugging Face Static Spaces & GitHub Pages.
 */

const MODEL_URL = "./model/bilstm_ctc_int8.onnx";
const VOCAB_URL = "./model/vocabs.json";
const CACHE_NAME = "egyptian-franco-ctc-v1";

const BLANK_IDX = 0;
const PAD_IDX = 1;
const UNK_IDX = 2;
const BOS_IDX = 3;
const EOS_IDX = 4;

// Exact JS ports of preprocess_utils.py regexes & maps
const RE_EMOJI = /[\u{1F300}-\u{1FAFF}\u2600-\u27BF\u2300-\u23FF\u2B50\uFE0F\u200D]/gu;
const RE_INVISIBLE = /[\u200B-\u200F\u202A-\u202E\u2060\uFEFF]/g;
const RE_HORIZ_SPACE = /[ \t\r\f\v]+/g;
const RE_LATIN_WORD = /[A-Za-z]/;
const RE_APOSTROPHE_DIGRAPH = /[235679]'/g;
const RE_STANDALONE_NUM =
  /(?:^|[\s(\[{,;:!?\-"\u060C\u061B\u061F\u0640])([0-9\u0660-\u0669]+(?:[.,:/\-\u066B\u066C][0-9\u0660-\u0669]+)*)(?=$|[\s)\]}.,;:!?%"\-\u060C\u061B\u061F\u066A])/g;

const FR_SMART_NORM = {
  "\u2019": "'", "\u2018": "'",
  "\u201C": '"', "\u201D": '"', "\u00AB": '"', "\u00BB": '"',
  "\u2013": "-", "\u2014": "-",
  "\u060C": ",", "\u061B": ";", "\u061F": "?", "\u066A": "%",
  "\u0660": "0", "\u0661": "1", "\u0662": "2", "\u0663": "3", "\u0664": "4",
  "\u0665": "5", "\u0666": "6", "\u0667": "7", "\u0668": "8", "\u0669": "9",
};

function asciiLower(str) {
  let out = "";
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    out += c >= 65 && c <= 90 ? String.fromCharCode(c + 32) : str[i];
  }
  return out;
}

function normalizeFranco(text) {
  let s = text.normalize("NFC").replace(RE_EMOJI, "").replace(RE_INVISIBLE, "");
  let mapped = "";
  for (let i = 0; i < s.length; i++) {
    mapped += FR_SMART_NORM[s[i]] ?? s[i];
  }
  if (!mapped.includes("\n")) {
    return mapped.replace(RE_HORIZ_SPACE, " ").trim();
  }
  return mapped
    .split("\n")
    .map((ln) => ln.replace(RE_HORIZ_SPACE, " ").trim())
    .join("\n");
}

function splitSingleLineInference(line, maxLen) {
  if (line.length <= maxLen) return { chunks: [line], seps: [] };
  const chunks = [];
  const seps = [];
  const sentParts = line.split(/(?<=[.!?;]) /);
  for (let sIdx = 0; sIdx < sentParts.length; sIdx++) {
    if (sIdx > 0) seps.push(" ");
    let rem = sentParts[sIdx];
    while (rem.length > maxLen) {
      const cut = rem.lastIndexOf(" ", maxLen);
      if (cut > 0) {
        chunks.push(rem.slice(0, cut));
        seps.push(" ");
        rem = rem.slice(cut + 1);
      } else {
        chunks.push(rem.slice(0, maxLen));
        seps.push("");
        rem = rem.slice(maxLen);
      }
    }
    chunks.push(rem);
  }
  return { chunks, seps };
}

function chunkFrancoForInference(docText, maxLen = 224) {
  const normDoc = normalizeFranco(docText);
  if (!normDoc) return { chunks: [""], seps: [] };
  const lines = normDoc.split("\n");
  const allChunks = [];
  const allSeps = [];
  for (let lIdx = 0; lIdx < lines.length; lIdx++) {
    if (lIdx > 0) allSeps.push("\n");
    const line = lines[lIdx];
    const { chunks, seps } = splitSingleLineInference(line, maxLen);
    allChunks.push(...chunks);
    allSeps.push(...seps);
  }
  return { chunks: allChunks, seps: allSeps };
}

function restitchChunks(chunks, seps) {
  if (!chunks.length) return "";
  let out = chunks[0];
  for (let i = 0; i < seps.length; i++) {
    out += seps[i] + (chunks[i + 1] ?? "");
  }
  return out;
}

/**
 * Exact JS port of modeling_utils.extract_franco_char_features (shape: [T * 6] float32):
 *   f0: is_uppercase
 *   f1: is_standalone_number_token
 *   f2: is_arabizi_phonetic_digit
 *   f3: is_apostrophe_digraph (2', 3', 5', 6', 7', 9')
 *   f4: is_word_start
 *   f5: is_word_end
 */
function extractFrancoCharFeatures(text) {
  const n = text.length;
  const feats = new Float32Array(n * 6);
  if (n === 0) return feats;

  // f0, f4, f5
  for (let i = 0; i < n; i++) {
    const ch = text[i];
    const code = text.charCodeAt(i);
    if (code >= 65 && code <= 90) {
      feats[i * 6 + 0] = 1.0;
    }
    if (ch !== " ") {
      if (i === 0 || text[i - 1] === " ") feats[i * 6 + 4] = 1.0;
      if (i === n - 1 || text[i + 1] === " ") feats[i * 6 + 5] = 1.0;
    }
  }

  // f1: standalone number spans
  RE_STANDALONE_NUM.lastIndex = 0;
  let m;
  while ((m = RE_STANDALONE_NUM.exec(text)) !== null) {
    const full = m[0];
    const num = m[1];
    const offset = full.length - num.length;
    const sIdx = m.index + offset;
    const eIdx = sIdx + num.length;
    for (let k = sIdx; k < eIdx; k++) {
      feats[k * 6 + 1] = 1.0;
    }
  }

  // f2: Arabizi phonetic digits inside mixed Latin+digit tokens
  let i = 0;
  while (i < n) {
    if (text[i] === " ") {
      i++;
      continue;
    }
    let j = text.indexOf(" ", i);
    if (j === -1) j = n;
    const tok = text.slice(i, j);
    if (RE_LATIN_WORD.test(tok)) {
      for (let k = i; k < j; k++) {
        const c = text.charCodeAt(k);
        if (c >= 50 && c <= 57) {
          // '2'..'9'
          feats[k * 6 + 2] = 1.0;
        }
      }
    }
    i = j + 1;
  }

  // f3: apostrophe digraphs (2', 3', 5', 6', 7', 9')
  RE_APOSTROPHE_DIGRAPH.lastIndex = 0;
  while ((m = RE_APOSTROPHE_DIGRAPH.exec(text)) !== null) {
    const sIdx = m.index;
    const eIdx = sIdx + m[0].length;
    for (let k = sIdx; k < eIdx; k++) {
      feats[k * 6 + 3] = 1.0;
    }
  }

  return feats;
}

function encodeSrcIds(text, srcStoi) {
  const lowered = asciiLower(text);
  const arr = new BigInt64Array(lowered.length);
  for (let i = 0; i < lowered.length; i++) {
    const idx = srcStoi.get(lowered[i]);
    arr[i] = BigInt(idx !== undefined ? idx : UNK_IDX);
  }
  return arr;
}

function decodeCtcIds(predIds, tgtItos) {
  let out = "";
  let prev = -1;
  const vocabLen = tgtItos.length;
  for (let i = 0; i < predIds.length; i++) {
    const idx = Number(predIds[i]);
    if (idx !== prev) {
      if (
        idx !== BLANK_IDX &&
        idx !== PAD_IDX &&
        idx !== UNK_IDX &&
        idx !== BOS_IDX &&
        idx !== EOS_IDX &&
        idx < vocabLen
      ) {
        out += tgtItos[idx];
      }
      prev = idx;
    }
  }
  return out;
}

async function fetchWithProgress(url, onProgress) {
  // Use browser Cache API so subsequent visits load instantaneously with 0 MB network traffic
  if ("caches" in window) {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        onProgress(100, true);
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch (_) {}
  }

  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url} (HTTP ${res.status})`);

  const total = Number(res.headers.get("content-length") || 0);
  if (!res.body || !total) {
    const buf = new Uint8Array(await res.arrayBuffer());
    onProgress(100, false);
    if ("caches" in window) {
      try {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(url, new Response(buf));
      } catch (_) {}
    }
    return buf;
  }

  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress(Math.min(99, Math.round((loaded / total) * 100)), false);
  }

  const full = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    full.set(c, offset);
    offset += c.byteLength;
  }
  onProgress(100, false);

  if ("caches" in window) {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(url, new Response(full));
    } catch (_) {}
  }
  return full;
}

// =====================================================================
// UI & Runtime Controller
// =====================================================================
const inp = document.getElementById("franco-input");
const out = document.getElementById("arabic-output");
const runBtn = document.getElementById("run-btn");
const clearBtn = document.getElementById("clear-btn");
const copyBtn = document.getElementById("copy-btn");
const liveToggle = document.getElementById("live-toggle");
const inChars = document.getElementById("in-chars");
const outChars = document.getElementById("out-chars");
const mLatency = document.getElementById("m-latency");
const mChunks = document.getElementById("m-chunks");
const statusText = document.getElementById("status-text");
const statusDot = document.getElementById("status-dot");
const loaderBanner = document.getElementById("loader-banner");
const loaderLabel = document.getElementById("loader-label");
const loaderFill = document.getElementById("loader-fill");

let ortSession = null;
let srcStoi = null;
let tgtItos = null;
let debounceTimer = null;
let isRunning = false;
let pendingText = null;

async function initEngine() {
  try {
    // Configure single-threaded WASM + explicit CDN wasmPaths so it works on every static host
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;

    loaderLabel.textContent = "LOADING VOCABULARIES...";
    const vRes = await fetch(VOCAB_URL);
    if (!vRes.ok) throw new Error(`Vocab fetch failed: HTTP ${vRes.status}`);
    const vData = await vRes.json();
    srcStoi = new Map(vData.src_itos.map((ch, idx) => [ch, idx]));
    tgtItos = vData.tgt_itos;

    const modelBytes = await fetchWithProgress(MODEL_URL, (pct, fromCache) => {
      loaderFill.style.width = `${pct}%`;
      loaderLabel.textContent = fromCache
        ? "LOADED INT8 MODEL FROM BROWSER CACHE (100%)"
        : `DOWNLOADING INT8 BILSTM-CTC MODEL (${pct}%) — CACHED AUTOMATICALLY FOR NEXT VISIT`;
    });

    loaderLabel.textContent = "INITIALIZING ONNX RUNTIME WEB ENGINE...";
    ortSession = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    loaderBanner.classList.add("hidden");
    statusDot.classList.add("ready");
    statusText.textContent = "BROWSER ENGINE READY • 23.1M INT8 WASM";
    runBtn.disabled = false;
    runBtn.textContent = "Transliterate";

    if (inp.value.trim()) {
      transliterateNow();
    }
  } catch (err) {
    console.error(err);
    loaderLabel.textContent = `FAILED TO LOAD MODEL: ${err.message}`;
    statusText.textContent = "LOAD ERROR";
  }
}

async function runInference(text) {
  const { chunks, seps } = chunkFrancoForInference(text, 224);
  const preds = [];
  for (let i = 0; i < chunks.length; i++) {
    const fr = chunks[i];
    const seqLen = Math.max(1, fr.length);
    const ids = fr ? encodeSrcIds(fr, srcStoi) : new BigInt64Array([BigInt(PAD_IDX)]);
    const feats = fr ? extractFrancoCharFeatures(fr) : new Float32Array(6);

    const feeds = {
      src_ids: new ort.Tensor("int64", ids, [1, seqLen]),
      src_feats: new ort.Tensor("float32", feats, [1, seqLen, 6]),
    };
    const results = await ortSession.run(feeds);
    preds.push(decodeCtcIds(results.pred_ids.data, tgtItos));
  }
  return { arabic: restitchChunks(preds, seps), chunks: chunks.length };
}

async function transliterateNow() {
  const text = inp.value;
  inChars.textContent = `${text.length} CHARS`;

  if (!text.trim()) {
    out.value = "";
    outChars.textContent = "0 CHARS";
    mLatency.textContent = "—";
    mChunks.textContent = "0";
    return;
  }

  if (!ortSession) return;
  if (isRunning) {
    pendingText = text;
    return;
  }

  isRunning = true;
  runBtn.disabled = true;
  runBtn.textContent = "Converting...";

  try {
    const t0 = performance.now();
    const { arabic, chunks } = await runInference(text);
    const ms = (performance.now() - t0).toFixed(1);
    out.value = arabic;
    outChars.textContent = `${arabic.length} CHARS`;
    mLatency.textContent = `${ms} ms`;
    mChunks.textContent = `${chunks}`;
  } catch (err) {
    console.error(err);
    out.value = `Inference error: ${err.message}`;
  } finally {
    isRunning = false;
    runBtn.disabled = false;
    runBtn.textContent = "Transliterate";
    if (pendingText !== null && pendingText !== text) {
      const next = pendingText;
      pendingText = null;
      if (next === inp.value) transliterateNow();
    } else {
      pendingText = null;
    }
  }
}

inp.addEventListener("input", () => {
  inChars.textContent = `${inp.value.length} CHARS`;
  if (!liveToggle.checked) return;
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(transliterateNow, 220);
});

inp.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    clearTimeout(debounceTimer);
    transliterateNow();
  }
});

runBtn.addEventListener("click", () => {
  clearTimeout(debounceTimer);
  transliterateNow();
});

clearBtn.addEventListener("click", () => {
  inp.value = "";
  out.value = "";
  inChars.textContent = "0 CHARS";
  outChars.textContent = "0 CHARS";
  mLatency.textContent = "—";
  mChunks.textContent = "0";
  inp.focus();
});

copyBtn.addEventListener("click", async () => {
  if (!out.value) return;
  try {
    await navigator.clipboard.writeText(out.value);
    copyBtn.textContent = "Copied!";
    copyBtn.classList.add("copied");
    setTimeout(() => {
      copyBtn.textContent = "Copy Arabic";
      copyBtn.classList.remove("copied");
    }, 1400);
  } catch (_) {}
});

document.querySelectorAll(".example-card").forEach((card) => {
  card.addEventListener("click", () => {
    inp.value = card.dataset.text;
    transliterateNow();
  });
});

initEngine();
