# Egyptian Arabizi (Franco) → Egyptian Arabic Transliteration

**Cairo University — Faculty of Engineering, Computer Engineering Department (NLP Fall 2026)**  
Primary evaluation metric: **Corpus Character Error Rate (CER)** (alongside WER and Exact-Match Accuracy). Strictly trained from scratch on `dataset-001.csv` (`542,947` paired examples) with zero external datasets or pretrained weights.

**Final Model (`4L BiLSTM-CTC`, `9.81M` chunks, `23.14M` params, Top-3 Avg):**
- **Full-Dev (`4,840` docs):** `4.607%` CER | `13.192%` WER
- **Untouched Local-Test (`4,834` docs):** **`4.605%` CER** | **`13.089%` WER** | `0.430%` Exact-Match

---

## Project Structure (Organized by Pipeline Stage)

### `01_eda_and_preprocessing/` — Data Exploration & Cleaning
- **`preprocess_utils.py`** — Normalization, phonetic consonant skeleton alignment, surgical dual-side cleaning (TA Notes 2–6), `<= 224`-char sub-chunking, lossless inference chunking/regrouping, and CER/WER/Exact-Match metrics.
- **`eda.ipynb`** — Memory-safe streaming EDA over `dataset-001.csv` (`542,947` rows, `3.25 GB`).
- **`preprocessing.ipynb`** — Leakage-proof grouped document splitting, alignment, cleaning & Parquet builder (`9,815,554` Train chunks + Dev/Test splits).
- **`pre.ipynb`** — Initial quick data inspection notebook.

### `02_pilot_experiments/` — Feature & Architecture Comparison (`200k` Chunks)
- **`modeling_utils.py`** — Character & `1..3`-gram vocabularies, 6-dim Arabizi linguistic features, `BucketBatchSampler`, `WordLexiconTransliterator`, `RecurrentCTCModel` (`BiGRU-CTC` / `BiLSTM-CTC`), `CharTransformerCTCModel`, `CharConformerCTCModel`, and `CharTransformerSeq2Seq`.
- **`pilot_experiments_colab.ipynb`** / **`pilot_experiments_local.ipynb`** / **`pilot_experiments.ipynb`** — Controlled 12-experiment Pilot suite (3 Tashkeel policies, 4 feature representations comparing Char vs. Word, 4 neural architectures + 3-way ensemble).

### `03_full_scale_training/` — Full `9.81M`-Chunk Training
- **`full_scale_train_colab.ipynb`** — Streaming resumable GPU trainer for the winning `4L BiLSTM-CTC` (`23.14M` params) + Top-3 checkpoint averaging + untouched Local-Test evaluation.
- **`conformer_train_colab.ipynb`** — Streaming resumable trainer for `6L CharConformerCTCModel` (`20.9M` params).

### `04_inference_and_demo/` — Hidden-Test Submission & Local Demo
- **`predict_submission.py`** — Reads raw Kaggle `test.csv`, runs lossless chunking + `BiLSTM-CTC` + regrouping, and writes `submission.csv`.
- **`evaluate_kaggle_mock.py`** — Scores predictions on held-out test CSVs.
- **`demo.py`** — Local Gradio / CLI interactive demo.

### Web Apps & Artifacts
- **`hf_static_space/`** — Zero-server browser demo (INT8 ONNX `23.27 MB`, deploys free to Hugging Face Static Spaces).
- **`hf_space/`** — Custom FastAPI + Docker web app deployment.
- **`full_scale_bilstm_ctc/`**, **`pilot_runs_colab/`**, **`pilot_runs_local/`**, **`processed_splits/`** — Trained model metadata/vocabs, pilot charts/CSVs, and preprocessing stats (`.parquet`, `.pt`, `.onnx`, `dataset-001.csv`, `kaggle_mock/`, and local `docs/` notes are excluded via `.gitignore`).

---

## Setup & Quick Commands

```bash
pip install -r requirements.txt
```

```powershell
# Generate Kaggle submission from hidden test.csv
python 04_inference_and_demo/predict_submission.py --test test.csv --sample sample_submission.csv --out submission.csv

# Launch zero-server browser demo (INT8 ONNX)
python -m http.server 8000 --directory hf_static_space

# Launch PyTorch FastAPI web demo
python hf_space/app.py
```
