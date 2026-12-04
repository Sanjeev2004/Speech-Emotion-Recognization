# Speech Emotion Recognition

[![CI](https://github.com/Sanjeev2004/Speech-Emotion-Recognization/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanjeev2004/Speech-Emotion-Recognization/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-18-61DAFB.svg?logo=react&logoColor=white)](frontend/)
[![Live demo](https://img.shields.io/badge/demo-Vercel-black.svg)](https://ser-frontend-beta.vercel.app)
[![API docs](https://img.shields.io/badge/API-Swagger-85EA2D.svg)](https://ser-backend-bice.vercel.app/docs)

Detect the emotion in a voice clip: **neutral, happy, sad, angry, fear or disgust**.

The training code can compare 9 model families on two public emotional-speech datasets (RAVDESS and CREMA-D). **The numbers published in this repository come from one finished run:** speaker-independent CREMA-D, on CPU, three models (BiLSTM + attention, RBF SVM, Random Forest). The BiLSTM is the one served by the FastAPI + ONNX backend and the React app. The other six models are implemented and covered by a synthetic-audio smoke test; they do not have published scores yet.

Nothing needs Docker. A full comparison is meant to run on a free Kaggle GPU. The app is set up for Vercel's free tier.

**Live demo:** https://ser-frontend-beta.vercel.app  
**API docs (Swagger):** https://ser-backend-bice.vercel.app/docs

> **Repo tip:** Suggested GitHub description — *End-to-end speech emotion recognition: speaker-independent BiLSTM (~53% UAR) served via FastAPI + ONNX and a React demo. Fixed a legacy notebook that scored near chance (~22%).*

---

## Project strengths

- **Speaker-independent evaluation** — no actor leaks from train into test, so scores reflect emotion, not voice ID.
- **Fair comparison** — 9 model families (classical → spectrogram → SSL) on the same splits, with UAR as the primary SER metric.
- **Production path that fits free hosting** — BiLSTM exported to ONNX (2.52 MB, see `backend/models/bilstm__cremad.json`), FastAPI + `onnxruntime`, React UI. The server does not import PyTorch. No Docker.
- **Training ↔ serving parity** — identical feature code in `ml/` and `backend/`, guarded by a sync test, so production numbers match the leaderboard.
- **Honest baseline lift** — legacy notebook ~22% → current BiLSTM ~53% UAR vs ~16.7% random (6 classes).

### Baseline comparison

| System | Metric | Score | Notes |
|---|---|---|---|
| Random guess (6 emotions) | chance | **~16.7%** | Uniform over neutral / happy / sad / angry / fear / disgust |
| Legacy TensorFlow notebook | test accuracy | **~22%** | Near chance; wrong RAVDESS labels, random split, broken CNN-LSTM reshape ([§11](#11-what-changed-from-the-original-notebook)) |
| **This repo — BiLSTM + attention** | **UAR** (CREMA-D held-out speakers) | **~53%** | Deployed ONNX model; accuracy / macro-F1 similar ([§2](#2-results-so-far)) |

---

## Problem this project solves

**Interview pitch (30–45 seconds):**

> “I rebuilt speech emotion recognition end-to-end after an early notebook scored near chance. The core bugs were wrong emotion labels, speaker leakage in the split, and a reshape that mixed time and frequency. With a speaker-independent pipeline, shared log-mel features, and a BiLSTM with attention, we reach about **53% UAR** on held-out CREMA-D actors versus **~17% random** and **~22%** on the old notebook. The same feature code trains the model and serves it: FastAPI loads a small ONNX file, and a React app lets you record or upload audio. I’d position it as an assistive signal for call-center QA, mental-health triage support, or emotion-aware UX — always with human review, and knowing acted English data won’t match messy real calls.”

**Talking points**

| Use case | How this project helps | Ethical / limitation framing |
|---|---|---|
| **Call-center QA** | Flag high-arousal segments (anger / frustration) for coach review instead of listening to every call | Assistive only — not a score for agents; accents, noise, and code-switching will hurt accuracy |
| **Mental-health triage assist** | Surface possible low-arousal / negative affect as a *queueing hint* for a clinician or hotline worker | **Not diagnosis.** Acted corpora ≠ clinical speech; false positives/negatives can harm; keep a human in the loop |
| **Emotion-aware apps / UX** | Adapt tone of replies, pacing, or UI when the user sounds stressed or delighted | Consent and transparency matter; avoid dark patterns that exploit predicted affect |

**Hard limits to say out loud:** acted studio English, six discrete labels, CREMA-D-only CPU model in production today, and no claim of robustness on real telephony or clinical audio. See [§19 Limitations](#19-limitations-and-future-work).

---

## Table of contents

0. [Problem this project solves](#problem-this-project-solves)
1. [What the project does](#1-what-the-project-does)
2. [Results so far](#2-results-so-far)
3. [Key concepts in plain words](#3-key-concepts-in-plain-words)
4. [System architecture](#4-system-architecture)
5. [Repository structure](#5-repository-structure)
6. [Datasets](#6-datasets)
7. [Audio pre-processing and features](#7-audio-pre-processing-and-features)
8. [Models](#8-models)
9. [Training setup](#9-training-setup)
10. [Evaluation method](#10-evaluation-method)
11. [What changed from the original notebook](#11-what-changed-from-the-original-notebook)
12. [Getting started (local)](#12-getting-started-local)
13. [Training all models on Kaggle](#13-training-all-models-on-kaggle)
14. [Command reference](#14-command-reference)
15. [Backend API reference](#15-backend-api-reference)
16. [Frontend](#16-frontend)
17. [Deployment](#17-deployment)
18. [Testing](#18-testing)
19. [Limitations and future work](#19-limitations-and-future-work)
20. [Troubleshooting](#20-troubleshooting)
21. [Credits and dataset licences](#21-credits-and-dataset-licences)

---

## 1. What the project does

| Part | What it does |
|---|---|
| **ML pipeline** (`ml/`) | Reads RAVDESS and CREMA-D, splits by speaker, caches features, and can train 9 models. The committed leaderboard is the three models that were actually run. It also exports a chosen spectrogram model to ONNX. |
| **Backend** (`backend/`) | A FastAPI server. It accepts an audio file, turns it into a spectrogram, runs the ONNX model and returns a probability for each emotion. |
| **Frontend** (`frontend/`) | A React app. You can record from the microphone or upload a file and see the prediction. It also shows the model comparison and explains how the system works. |

The user flow:

1. Open the website and record a sentence (or upload a file).
2. The browser converts the audio to a 16 kHz mono WAV file and sends it to the API.
3. The API predicts the emotion and returns all 6 probabilities.
4. The website shows the top emotion, its confidence and a bar for each emotion.

---

## 2. Results so far

**First run:** CREMA-D only, trained on CPU, so no GPU models yet. The test set holds 14 actors (1,147 clips) that the models never saw during training. Random guessing among 6 emotions scores about 16.7%.

| Rank | Model | Accuracy | UAR | Macro-F1 | Parameters |
|---|---|---|---|---|---|
| 1 | BiLSTM + attention | 0.526 | **0.529** | 0.522 | 0.63 M |
| 2 | SVM (RBF) | 0.499 | 0.498 | 0.496 | - |
| 3 | Random Forest | 0.477 | 0.479 | 0.457 | - |

![Model comparison](reports/uar_by_model.png)

**Per-emotion F1 of the deployed model (BiLSTM, CREMA-D test set):**

| Neutral | Happy | Sad | Angry | Fear | Disgust |
|---|---|---|---|---|---|
| 0.604 | 0.403 | 0.538 | 0.680 | 0.412 | 0.492 |

**Confusion matrix of the BiLSTM** (rows = true emotion, columns = predicted):

| true \ predicted | neutral | happy | sad | angry | fear | disgust |
|---|---|---|---|---|---|---|
| **neutral** | **109** | 8 | 24 | 5 | 15 | 6 |
| **happy** | 16 | **75** | 14 | 35 | 33 | 23 |
| **sad** | 32 | 5 | **113** | 2 | 7 | 37 |
| **angry** | 7 | 26 | 1 | **140** | 4 | 18 |
| **fear** | 14 | 38 | 47 | 11 | **69** | 17 |
| **disgust** | 16 | 24 | 25 | 23 | 11 | **97** |

**How to read this:**

- **Angry** is the easiest emotion to detect: it is loud and high-energy.
- **Happy is often confused with angry.** Both are high-energy ("high arousal").
- **Fear is often confused with sad.** Both have a shaky, low-energy voice.
- This pattern is well known in speech emotion research. Models that understand speech better, such as wav2vec2, usually reduce it.

**Still to run (needs a GPU, see [section 13](#13-training-all-models-on-kaggle)):**

- CNN, CNN-LSTM, CRNN, wav2vec2, HuBERT and WavLM
- All runs on RAVDESS and on the combined data
- Cross-dataset tests

After that run, replace `reports/` and `backend/models/`, and the website's comparison tab updates automatically.

Full numbers are in `reports/leaderboard.md`, `reports/leaderboard.csv` and `reports/leaderboard.json`.

---

## 3. Key concepts in plain words

Short notes. Each term is explained the first time it matters.

| Term | Meaning |
|---|---|
| **SER** | Speech Emotion Recognition: predicting emotion from *how* something is said, not *what* is said. |
| **Sample rate (16 kHz)** | How many numbers per second describe the sound. 16,000 per second is the standard for speech models. |
| **Waveform** | The raw audio: one long list of numbers (air pressure over time). |
| **Spectrogram** | A picture of sound. x-axis = time, y-axis = frequency (pitch), brightness = loudness. |
| **Mel scale** | A frequency scale that matches human hearing: more detail at low pitches, less at high pitches. |
| **Log-mel spectrogram** | A spectrogram on the mel scale with loudness in decibels (dB). This is the main input for the deep models here: 64 mel bands x 301 time steps for a 3-second clip. |
| **MFCC** | Mel-Frequency Cepstral Coefficients: a compressed summary of the log-mel spectrogram (40 numbers per time step). A classic speech feature. |
| **Speaker-independent split** | No actor appears in more than one of train / validation / test. Without this, a model can recognise the *voice* instead of the *emotion*, and the test score looks better than reality. |
| **Validation set** | Data used during training to pick the best epoch. It is never used for the final score. |
| **Accuracy (WA)** | Share of test clips predicted correctly. |
| **UAR** | Unweighted Average Recall. Recall = "of all truly sad clips, how many did we call sad". UAR averages recall over the 6 emotions, so every emotion counts equally. It is the **main metric** in SER research. |
| **Macro-F1** | Average F1 over the 6 emotions. F1 balances precision ("when we said sad, were we right?") with recall. |
| **Confusion matrix** | A table of true vs predicted emotion. It shows which emotions get mixed up. |
| **CNN** | Convolutional Neural Network: slides small filters over an image (here, the spectrogram) to find local patterns. |
| **LSTM / GRU** | Recurrent networks: they read a sequence step by step and remember what came before. "Bi" (bidirectional) means they read forwards and backwards. |
| **Attention pooling** | The model learns a weight for each time step, so the emotional peak of a sentence counts more than silence. |
| **Self-supervised learning (SSL)** | A model is first trained on large amounts of *unlabelled* speech to understand voices in general. It is then fine-tuned on a small labelled dataset. wav2vec2, HuBERT and WavLM work like this. |
| **Fine-tuning** | Continuing to train a pre-trained model on your own task. |
| **SpecAugment** | A training trick: hide random time and frequency strips of the spectrogram, so the model cannot rely on one small detail. |
| **Class weights** | Rare emotions get a larger weight in the loss, so the model does not ignore them. |
| **Label smoothing** | Train towards 90% confidence instead of 100%. This reduces over-confidence. |
| **Early stopping** | Stop training when the validation score stops improving. |
| **ONNX** | Open Neural Network Exchange: a standard file format for trained networks. The server runs it with `onnxruntime`, so it does not need PyTorch. That makes the server much smaller and lighter on RAM. |
| **FastAPI** | A Python web framework for building APIs. |
| **CORS** | A browser security rule. The backend must explicitly allow the frontend's domain to call it. |
| **Cold start** | On free hosting the server sleeps when idle, so the first request after a pause is slower. |

---

## 4. System architecture

```mermaid
flowchart TB
    subgraph Training ["Training (Kaggle GPU or local)"]
        A[RAVDESS + CREMA-D wav files] --> B[Speaker-independent split]
        B --> C[Pre-process + cache log-mel / MFCC / stats]
        C --> D[Train up to 9 models]
        D --> E[Leaderboard + charts in reports/]
        D --> F[Export best small model to ONNX]
    end
    subgraph Serving ["Serving (Vercel free tier)"]
        G[React: mic or upload] -->|decode to 16 kHz mono WAV| H[FastAPI /api/predict]
        H --> I[Shared audio_features.py]
        I --> J[onnxruntime + bilstm.onnx]
        J -->|emotion + 6 probabilities| G
        E -.->|leaderboard.json| H
    end
    F --> J
```

**Why the pieces are split this way:**

- **Training is heavy** (GPU, PyTorch, transformers), so it runs on Kaggle, and only the small `.onnx` file plus a JSON leaderboard come back.
- **Serving is light.** The backend needs only `numpy`, `scipy`, `soundfile`, `onnxruntime` and `fastapi`. It does not import PyTorch or librosa.
- **The frontend does the audio decoding.** The browser decodes any format (webm from the mic, mp3, m4a) and sends a plain WAV. The server never needs `ffmpeg`.
- **Feature extraction is the same code in training and serving.** `ml/ser/audio_features.py` and `backend/app/audio_features.py` are identical (a test checks this). If the two ever differed, the model would see different numbers in production and accuracy would silently drop.

---

## 5. Repository structure

```
Speech-Emotion-Recognization/
├── README.md
├── LICENSE                          MIT (Copyright 2026 Sanjeev Kumar)
├── Makefile / run.sh                Local backend + frontend helpers
├── .github/workflows/ci.yml         pytest (backend + ml) + frontend build
├── render.yaml                      Render config (alternative backend host, no Docker)
├── reports/                         Leaderboard and charts from the latest training run
│   ├── leaderboard.md / .csv / .json
│   └── uar_by_model.png
├── notebooks/legacy/
│   └── SER_cnn_lstm_tensorflow.ipynb  The original notebook (kept for reference)
│
├── ml/                              Training code (Python package "ser")
│   ├── requirements.txt
│   ├── notebooks/train_on_kaggle.ipynb   One notebook that trains and compares everything
│   ├── ser/
│   │   ├── labels.py                The 6 emotions and dataset code -> emotion mapping
│   │   ├── datasets.py              Find files, read labels from names, speaker split
│   │   ├── audio_features.py        Pure-NumPy pre-processing + log-mel (shared with backend)
│   │   ├── features.py              Extract and cache waveforms, log-mels, statistics
│   │   ├── models/
│   │   │   ├── __init__.py          Model registry (name, type, input, defaults)
│   │   │   ├── classical.py         SVM, Random Forest
│   │   │   ├── deep.py              BiLSTM, CNN, CNN-LSTM, CRNN-attention, SpecAugment
│   │   │   └── ssl.py               wav2vec2 / HuBERT / WavLM classifier
│   │   ├── train.py                 Train one model on one dataset (with resume)
│   │   ├── run_all.py               Train every model x dataset, then compare
│   │   ├── compare.py               Build leaderboard tables and charts
│   │   ├── export_onnx.py           PyTorch -> ONNX (+ correctness check)
│   │   └── metrics.py               Accuracy, UAR, macro-F1, confusion matrix
│   └── tests/test_smoke.py          End-to-end test on synthetic audio
│
├── backend/                         FastAPI inference server
│   ├── index.py                     Entry point for Vercel
│   ├── app/
│   │   ├── main.py                  Routes: /api/health, /api/models, /api/results, /api/predict
│   │   ├── inference.py             Load ONNX models, decode audio, predict
│   │   └── audio_features.py        Copy of ml/ser/audio_features.py
│   ├── models/                      Deployed model(s) + leaderboard.json
│   ├── requirements.txt             Runtime dependencies (no PyTorch)
│   ├── requirements-dev.txt         + pytest, httpx
│   ├── .env.example
│   └── tests/                       API tests with a fake ONNX model
│
└── frontend/                        React + TypeScript + Vite
    ├── src/
    │   ├── App.tsx                  Tabs: Analyze / Model comparison / How it works
    │   ├── api.ts                   Typed API client
    │   ├── audio.ts                 Mic recording + convert anything to 16 kHz WAV
    │   ├── components/Analyze.tsx   Record / upload, model picker, result bars
    │   ├── components/Compare.tsx   Leaderboard, details table, cross-dataset table
    │   ├── components/About.tsx     Pipeline and model explanations
    │   └── styles.css               Light and dark theme
    ├── vercel.json
    └── .env.example
```

---

## 6. Datasets

| | RAVDESS | CREMA-D |
|---|---|---|
| Full name | Ryerson Audio-Visual Database of Emotional Speech and Song | Crowd-sourced Emotional Multimodal Actors Dataset |
| Speakers | 24 professional actors (12 female, 12 male) | 91 actors (48 male, 43 female), ages 20-74, several ethnicities |
| Content | 2 fixed sentences | 12 fixed sentences |
| Clips used here | 1,056 | 7,442 |
| Recording | Studio, very clean | More varied quality |
| Where to download | [Zenodo 1188976](https://zenodo.org/records/1188976), file `Audio_Speech_Actors_01-24.zip` (CC BY-NC-SA 4.0). Kaggle mirror used by the notebook: `uwrfkaggler/ravdess-emotional-speech-audio` | [CREMA-D GitHub](https://github.com/CheyneyComputerScience/CREMA-D), folder `AudioWAV` (ODbL). Kaggle mirror: `ejlok1/cremad` |

**Label mapping.** Only the 6 emotions present in **both** datasets are used, so models can be trained on one dataset and tested on the other.

| Emotion | RAVDESS code (3rd field of file name) | CREMA-D code (3rd field) |
|---|---|---|
| neutral | `01` | `NEU` |
| happy | `03` | `HAP` |
| sad | `04` | `SAD` |
| angry | `05` | `ANG` |
| fear | `06` | `FEA` |
| disgust | `07` | `DIS` |
| *(dropped)* | `02` calm, `08` surprised | - |

How the file names are read:

- RAVDESS `03-01-05-01-02-01-12.wav` = modality `03` (audio only), channel `01` (speech), emotion `05` (angry), intensity, statement, repetition, actor `12`.
- CREMA-D `1001_DFA_ANG_XX.wav` = actor `1001`, sentence `DFA`, emotion `ANG`, level `XX`.

**Split.** For each dataset separately, the actors are shuffled with a fixed seed (42) and divided 70% / 15% / 15% into train / validation / test **by actor**. The committed leaderboard's CREMA-D test split has **1,147** clips (`reports/leaderboard.json`). The author's full-corpus count for that seed is 63 / 14 / 14 actors and 5,153 / 1,142 / 1,147 clips (those three clip counts sum to 7,442). CI checks the 1,147 and the metrics. It does not re-count train and validation, because the wav files are not in git. "Combined" means the union of both datasets' splits. There is no combined run in the published leaderboard.

---

## 7. Audio pre-processing and features

All of this lives in `ml/ser/audio_features.py` (pure NumPy + SciPy).

| Step | What happens | Setting |
|---|---|---|
| 1. Mono | Average the channels | - |
| 2. Resample | Change the sample rate | 16 kHz |
| 3. Trim silence | Cut leading and trailing parts quieter than the peak minus 30 dB | 30 dB |
| 4. Peak normalise | Scale so the loudest sample is 1.0 | - |
| 5. Fix length | Centre-crop or zero-pad | 3.0 s = 48,000 samples |
| 6. STFT | Short-time Fourier transform (frequency content in small windows) | window 25 ms (400), hop 10 ms (160), FFT 512, Hann |
| 7. Mel filterbank | Group frequencies into mel bands | 64 bands, 20 Hz - 8 kHz |
| 8. Log | Convert power to decibels, clip the floor at 80 dB below max | top_db 80 |
| 9. Normalise | Per clip: subtract mean, divide by std | - |

The result is a `(1, 64, 301)` array per clip. Log-mel is computed in this NumPy file, not by calling librosa, so training and the API share one implementation. It uses the usual speech settings (25 ms window, 10 ms hop, 64 mel bands, HTK mel scale) and is regression-locked by a unit test. It is **not** bit-identical to `librosa.feature.melspectrogram`. The shipped BiLSTM was trained on this NumPy front-end. Swapping in librosa features without retraining would change the inputs the model sees. librosa is used only for the 208-D `stats` vector (SVM and Random Forest).

**At inference**, a recording longer than 3 s is cut into 3-second windows with 50% overlap (up to 10 windows, and the tail is always covered). The model's probabilities are averaged over the windows.

**Three cached feature types** (`ml/ser/features.py`), computed once per dataset:

| Name | Shape per clip | Used by |
|---|---|---|
| `waves` | (48000,) float16 | wav2vec2, HuBERT, WavLM |
| `logmel` | (1, 64, 301) float16 | BiLSTM, CNN, CNN-LSTM, CRNN |
| `stats` | (208,) float32 | SVM, Random Forest |

The 208 `stats` numbers are the mean and standard deviation over time of: 40 MFCCs, 40 MFCC deltas (how MFCCs change), 12 chroma bins (pitch classes), 7 spectral contrast bands, spectral centroid, bandwidth, roll-off, zero-crossing rate and RMS energy.

---

## 8. Models

| # | Name in code | Family | Input | Parameters | Idea in one line |
|---|---|---|---|---|---|
| 1 | `svm` | Classical ML | stats | - | RBF Support Vector Machine (C=10, balanced class weights) on scaled statistics |
| 2 | `random_forest` | Classical ML | stats | - | 500 decision trees voting |
| 3 | `bilstm` | Deep, sequence | log-mel | 0.63 M | 2-layer BiLSTM over the 301 frames + attention pooling |
| 4 | `cnn2d` | Deep, image | log-mel | 1.17 M | 4 conv blocks (32-64-128-256 channels) + global average pooling |
| 5 | `cnn_lstm` | Deep, hybrid | log-mel | 1.34 M | 3 conv blocks, then a 2-layer BiLSTM over time (fixed version of the original model) |
| 6 | `crnn_attention` | Deep, hybrid | log-mel | 0.75 M | 3 conv blocks, then a BiGRU, then attention pooling |
| 7 | `wav2vec2` | Self-supervised | waveform | ~95 M (upstream base; not fine-tuned in the published run) | `facebook/wav2vec2-base`, fine-tuned |
| 8 | `hubert` | Self-supervised | waveform | ~95 M (upstream base; not fine-tuned in the published run) | `facebook/hubert-base-ls960`, fine-tuned |
| 9 | `wavlm` | Self-supervised | waveform | ~95 M (upstream base; not fine-tuned in the published run) | `microsoft/wavlm-base-plus`, fine-tuned |

Spectrogram parameter counts in the table are from constructing the modules (628,615 for the BiLSTM; CI checks all four). The "~95 M" SSL figures are the upstream base checkpoints. This repository has no fine-tuned SSL checkpoint and no SSL score.

**Details worth knowing:**

- **Conv block** = Conv 3x3 -> BatchNorm -> ReLU, twice, then MaxPool and Dropout.
- **CNN-LSTM / CRNN.** The pooling shrinks frequency more than time (64 -> 4 bands, 301 -> 75 steps), so the recurrent layer still sees a long sequence.
- **SSL models:**
  - The convolutional feature encoder stays frozen, and the transformer layers are fine-tuned.
  - Instead of using only the last layer, a learnable weighted sum of *all* hidden layers is used. Emotion information tends to sit in the middle layers.
  - LayerDrop is turned off so the number of layers stays fixed.
  - The head is Linear(768 -> 256) -> ReLU -> Dropout -> Linear(256 -> 6).
  - With `--freeze-backbone` only the head is trained. That uses less memory. This repo has no score for that setting.
- **Deployable models.** Spectrogram models are a few MB as ONNX (the shipped BiLSTM file is 2.52 MB), so they suit free hosting. SSL checkpoints are hundreds of MB, so they stay in the comparison only.

All models are registered in `ml/ser/models/__init__.py`. Adding a new model means adding one entry there plus its class.

---

## 9. Training setup

| Setting | Spectrogram models | SSL models |
|---|---|---|
| Optimiser | AdamW, weight decay 1e-4 | AdamW, weight decay 1e-2 |
| Learning rate | 1e-3 | 3e-5 backbone, 1e-3 head |
| Schedule | 6% linear warm-up, then cosine decay | same |
| Batch size | 64 | 16 |
| Max epochs | 60 | 15 |
| Early-stopping patience | 12 epochs | 4 epochs |
| Augmentation | SpecAugment (2 frequency masks up to 8 bands, 2 time masks up to 30 frames) + random time shift up to ±0.3 s | random gain 0.6-1.0, light Gaussian noise, random time shift up to ±0.25 s |
| Loss | Cross-entropy with class weights and label smoothing 0.1 | same |
| Other | gradient clipping 1.0; mixed precision (fp16) on GPU | same |

- **Model selection:** after every epoch the validation UAR is computed. The best epoch's weights are saved as `best.pt` and used for testing.
- **Resume:** `last.pt` is saved after every epoch (weights, optimiser, scheduler, history). `--resume` continues an interrupted run, and `run_all` always resumes. A Kaggle or Colab session timeout therefore does not lose progress.
- **Classical models** are trained on train + validation together, because they have no epochs to select.

---

## 10. Evaluation method

Every trained model is tested on **every** test split that exists, not only its own:

| Trained on -> tested on | Answers the question |
|---|---|
| RAVDESS -> RAVDESS, CREMA-D -> CREMA-D | Which model is best on clean, matched data? |
| RAVDESS -> CREMA-D, CREMA-D -> RAVDESS | Does the model generalise to new speakers, sentences and recording conditions? (cross-corpus) |
| Combined -> each | Does more varied training data help? |

Each run writes `runs/<model>__<dataset>/result.json` with:

- accuracy, UAR and macro-F1
- per-class F1 and the confusion matrix
- milliseconds per clip
- parameter count and training time

`python -m ser.compare` turns all runs into the leaderboard files and charts in `reports/`.

---

## 11. What changed from the original notebook

The original TensorFlow notebook (`notebooks/legacy/`) reached about **22%** test accuracy. That is close to random guessing for 6 classes. The causes and fixes:

| # | Problem in the original | Fix |
|---|---|---|
| 1 | **Wrong labels.** RAVDESS codes were mapped as `01 -> Angry, 02 -> Happy, ...`, but `01` is neutral and `05` is angry. Codes `07`/`08` became `"unknown"`. The model was learning the wrong targets. | Correct official mapping in `labels.py`; calm and surprised dropped. |
| 2 | **Random split.** The same actor could be in train and test. | Speaker-independent split. |
| 3 | **CNN-LSTM reshape.** The CNN output was flattened and reshaped to `(40, -1)`, which mixed time and frequency. | Time stays the sequence axis: `(batch, time, channels x freq)`. |
| 4 | Stacked MFCC + chroma + mel resized to 40x100 with `zoom`, using the original sample rate. | One clean pipeline: 16 kHz, 3 s, 64-band log-mel. |
| 5 | Missing imports (`l2`, `compute_class_weight`, `EarlyStopping`). Old librosa call style (`time_stretch(audio, rate)`). | Rewritten as a tested package. |
| 6 | Single model, single dataset, no comparison. | Code trains up to 9 models x 3 training sets and writes a leaderboard. The published leaderboard is 3 models on CREMA-D. |

---

## 12. Getting started (local)

**Requirements:**

- Python 3.12+ (the pinned wheels require it; CI uses 3.12)
- Node.js 18+ (CI uses 20)
- Git
- No Docker

Dependencies are pinned in `backend/requirements.txt`, `backend/requirements-dev.txt`, and `ml/requirements.txt`.

### Clone

```bash
git clone https://github.com/Sanjeev2004/Speech-Emotion-Recognization.git
cd Speech-Emotion-Recognization
```

### Quick start (both servers)

```bash
./run.sh
# or: make run   (prints the same instructions; use `make backend` / `make frontend` in two terminals)
```

Then open http://localhost:5173 (UI) and http://localhost:8000/docs (API). Vite proxies `/api` to the backend in development.

### Backend (manual)

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
```

Then open http://localhost:8000/docs. The model in `backend/models/` loads automatically.

Check that the ONNX file loads. The command prints an emotion for a sine wave, which has **no emotion label**. That printout is not accuracy. From `backend/`, with the venv active:

```bash
python -m app.predict --check
python -m app.predict path/to/clip.wav
# or, from the repo root, after `make install-backend`:  make check-model
```

### Frontend (manual)

```bash
cd frontend
npm install
npm run dev
```

Then open http://localhost:5173. In development, Vite forwards `/api` calls to `localhost:8000`, so no extra setup is needed.

### ML (optional locally)

```bash
cd ml
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                          # unit tests + synthetic smoke test; no datasets
```

Download the wavs ([section 6](#6-datasets)). They are not in this repository. Then run:

```bash
python -m ser.train --model svm --dataset cremad --cremad-dir path/to/cremad
python -m ser.train --model bilstm --dataset cremad --cremad-dir path/to/cremad
python -m ser.compare --runs runs --out ../reports
python -m ser.export_onnx --run runs/bilstm__cremad --out ../backend/models --leaderboard ../reports/leaderboard.json
```

Timing from the committed CREMA-D CPU run (`train_seconds` in `reports/leaderboard.json`):

- Random Forest: 15.3 s
- SVM: 5.8 s
- BiLSTM: 2,942 s

CNN and SSL models were not part of that run. Use a GPU for those.

---

## 13. Training all models on Kaggle

1. Push this repo to GitHub.
2. On Kaggle: Create -> New Notebook -> File -> Import Notebook -> upload `ml/notebooks/train_on_kaggle.ipynb`.
3. In the right panel, set:
   - Accelerator: **GPU T4 x2** (or P100)
   - Internet: **On**
4. Add Input -> search and add:
   - `uwrfkaggler/ravdess-emotional-speech-audio`
   - `ejlok1/cremad`
5. If your repo URL differs, edit `REPO_URL` in the first code cell.
6. Run all cells. The notebook:
   - checks the split (actor counts and emotion counts per dataset)
   - trains the classical and spectrogram models (about 1 hour)
   - trains the SSL models (about 30-60 min per run). If GPU time is short, use `--datasets ravdess cremad` or `--freeze-backbone`.
   - shows the leaderboard and charts
   - exports the best deployable model. A combined-data run is preferred when one exists; otherwise the best same-dataset spectrogram model is used (on the committed leaderboard, that is the CREMA-D BiLSTM)
   - zips everything into `ser_outputs.zip`
7. Download the zip, then:
   - copy `export/*` into `backend/models/`
   - copy `reports/*` into `reports/`
8. Commit and push. The website picks up the new model and leaderboard on the next deploy.

If a session stops, run the notebook again. Finished runs are skipped and unfinished ones resume from `last.pt`.

---

## 14. Command reference

### `python -m ser.train`

| Argument | Meaning | Default |
|---|---|---|
| `--model` | one of `svm, random_forest, bilstm, cnn2d, cnn_lstm, crnn_attention, wav2vec2, hubert, wavlm` | required |
| `--dataset` | `ravdess`, `cremad` or `combined` | required |
| `--ravdess-dir`, `--cremad-dir` | dataset folders (searched recursively for `.wav`) | - |
| `--cache-dir` | where features are cached | `cache` |
| `--out` | where runs are written | `runs` |
| `--epochs`, `--lr`, `--batch-size`, `--patience` | override the model defaults | model default |
| `--freeze-backbone` | SSL models: train only the head | off |
| `--resume` | continue from `last.pt` | off |
| `--seed` | random seed (also controls the split) | 42 |
| `--n-jobs` | CPU workers for feature extraction | all cores |

### Other commands

| Command | What it does |
|---|---|
| `python -m ser.run_all --ravdess-dir ... --cremad-dir ... [--models ...] [--datasets ...]` | Every model x dataset, skips finished runs, then builds the report |
| `python -m ser.compare --runs runs --out reports` | Leaderboard `.md/.csv/.json` + `uar_by_model.png` + `cross_dataset.png` |
| `python -m ser.export_onnx --run runs/<model>__<dataset> --out ../backend/models` | Export to ONNX, check it matches PyTorch (max abs diff under 1e-4), write metadata JSON |
| `python -m ser.export_onnx --best-from reports/leaderboard.csv --runs-dir runs --out ../backend/models` | Export the row `best_deployable` would pick |
| `python -m app.predict --check` (from `backend/`) | Load the ONNX model on a synthetic tone. Not an accuracy number |
| `python -m app.predict clip.wav` (from `backend/`) | Predict one file. Prints the file's probabilities and, separately, the model's reported test UAR |

---

## 15. Backend API reference

Base URL (production): `https://ser-backend-bice.vercel.app`. Interactive docs are at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Server status and number of loaded models |
| GET | `/api/models` | Loaded models with description and test scores |
| GET | `/api/results` | The leaderboard JSON used by the comparison page |
| POST | `/api/predict` | Predict emotion from an audio file |

**Predict request:** `multipart/form-data` with a `file` field (WAV recommended; FLAC/OGG also work). There is an optional query `?model=<id>`.

```bash
curl -F "file=@hello.wav" https://ser-backend-bice.vercel.app/api/predict
```

**Example response** (values are illustrative):

```json
{
  "model": "bilstm__cremad",
  "emotion": "angry",
  "confidence": 0.71,
  "probabilities": {"neutral": 0.03, "happy": 0.12, "sad": 0.02, "angry": 0.71, "fear": 0.04, "disgust": 0.08},
  "duration_seconds": 2.4,
  "windows": 1,
  "latency_ms": 38.5
}
```

**Errors:**

| Code | Reason |
|---|---|
| `400` | Audio that cannot be decoded, or is shorter than 0.3 s |
| `404` | Unknown model |
| `413` | File larger than 10 MB |
| `503` | No model loaded |

**Environment variables:**

| Variable | Purpose | Default |
|---|---|---|
| `ALLOWED_ORIGINS` | Comma-separated frontend URLs allowed by CORS | `http://localhost:5173` |
| `ALLOWED_ORIGIN_REGEX` | Regex for allowed origins, e.g. `https://.*\.vercel\.app` | - |
| `DEFAULT_MODEL` | Model id used when none is given | best test UAR |
| `MODEL_DIR` | Folder with `.onnx` + `.json` files | `backend/models` |
| `MODEL_BASE_URL` | If an `.onnx` file is missing locally, download it from this URL folder into `/tmp` | - |
| `MAX_UPLOAD_MB` / `MAX_AUDIO_SECONDS` | Upload limits; longer audio is truncated | 10 / 30 |
| `ORT_THREADS` | onnxruntime CPU threads | 1 |

---

## 16. Frontend

**Stack:** React 18, TypeScript and Vite. There are no UI or chart libraries; the bars are plain CSS. The theme follows the system light or dark mode.

**Pages:**

- **Analyze:**
  - Record (up to 10 s) or upload.
  - Preview the audio and pick a model.
  - See the top emotion, the confidence and all 6 probabilities.
  - If the free server is waking up, the page shows a notice.
- **Model comparison:**
  - Filter by training dataset and metric (UAR, accuracy, macro-F1).
  - Ranked bars, a details table (params, train time, speed) and a cross-dataset table.
- **How it works:** the pipeline steps, the model families and the datasets.

**Config:** `VITE_API_URL` is the backend URL used in production builds. Leave it empty locally.

---

## 17. Deployment

### Current setup: Vercel (no Docker)

| Project | Root | Framework | URL |
|---|---|---|---|
| `ser-backend` | `backend/` | FastAPI (Python) | https://ser-backend-bice.vercel.app |
| `ser-frontend` | `frontend/` | Vite | https://ser-frontend-beta.vercel.app |

Settings:

- **Backend environment:**
  - `ALLOWED_ORIGIN_REGEX = https://.*\.vercel\.app`
  - `MODEL_BASE_URL = https://raw.githubusercontent.com/Sanjeev2004/Speech-Emotion-Recognization/main/backend/models`
- **Frontend environment:** `VITE_API_URL = https://ser-backend-bice.vercel.app`

To deploy your own copy from GitHub:

1. Vercel -> Add New Project -> import the repo -> set **Root Directory** to `backend` -> deploy.
2. Repeat with root `frontend`, and set `VITE_API_URL` to the backend URL.

Vercel functions sleep when idle. The first request after a pause takes a few seconds while the model loads.

> `MODEL_BASE_URL` should point at the **`main`** branch (the old `full-project` branch was merged). Prefer deploying from Git so the `.onnx` file is part of the upload; then the variable is only a fallback if the weight is missing from the deployment bundle.

### Alternative: Render (no Docker)

`render.yaml` describes a native Python web service (`rootDir: backend`, `uvicorn app.main:app`).

1. Render -> New -> Blueprint -> pick the repo.
2. Then point the frontend's `VITE_API_URL` at the Render URL.

The free tier has 512 MB RAM, which is enough for the spectrogram models.

---

## 18. Testing

GitHub Actions (`.github/workflows/ci.yml`) runs the same three checks on every push and PR to `main`.

```bash
cd ml && pytest -q        # synthetic dataset: manifest + split, log-mel shape, trains 6 models, compare, ONNX export
cd backend && pytest -q   # /api/health, /api/models, /api/results, /api/predict, bad audio, features in sync
cd frontend && npm run build
# or: make ml-test backend-test frontend-build
```

**What CI actually checks:**

- Backend: `/api/health`, `/api/models`, `/api/results`, `/api/predict`, bad audio, the feature-file copy, and `python -m app.predict` (including `--check` on the committed ONNX file). The synthetic tone's predicted emotion is not asserted.
- The confusion matrices in `reports/leaderboard.json` recompute to the stored accuracy, UAR, macro-F1, and per-class F1. The README results table, the BiLSTM confusion matrix, and `backend/models/bilstm__cremad.json` must match those files.
- ML: speaker-independent split, a locked log-mel vector, a one-file feature cache, parameter counts for the four spectrogram nets, and an end-to-end smoke test on synthetic tones (six models, no dataset download).
- `python -m ser.export_onnx` refuses to write metadata if a freshly exported ONNX file differs from PyTorch by more than 1e-4. The training checkpoint (`best.pt`) is gitignored, so CI cannot repeat that check on the committed ONNX file. CI only checks that the committed file returns a 6-way probability distribution.

---

## 19. Limitations and future work

**Limitations:**

- **Acted speech.** Both datasets use actors reading fixed sentences. Real conversations are subtler, so expect lower accuracy on everyday speech.
- **English only**, mostly North American accents.
- **Only 6 emotions.** Calm, surprise, contempt and mixed emotions are not modelled.
- **The current deployed model is CPU-trained on CREMA-D only.** The GPU run should improve it, and SSL models typically do better on this task.
- **No speaker or gender adaptation**, and no noise-robustness training beyond light augmentation.

**Ideas for future work:**

- Run the full Kaggle sweep and add the cross-dataset results.
- Distil a wav2vec2 model into a small CNN for deployment.
- Add more corpora (TESS, SAVEE, IEMOCAP) and multilingual data.
- Add a valence/arousal output (positive vs negative, calm vs excited) as well as categories.
- Stream predictions while recording.

---

## 20. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Website says "Cannot reach the backend" | Wrong `VITE_API_URL`, or the backend is down. Open `<backend>/api/health`. |
| Website says "no model is loaded" | `backend/models/` has a `.json` but no matching `.onnx`. Add the file, or set `MODEL_BASE_URL`. |
| CORS error in the browser console | Add the frontend URL to `ALLOWED_ORIGINS` or `ALLOWED_ORIGIN_REGEX` on the backend. |
| Microphone does not work | The page must be served over HTTPS (or localhost), and the browser must have mic permission. |
| `No audio found` when training | Check `--ravdess-dir` / `--cremad-dir`. Files are searched recursively for `.wav`. |
| Training is very slow | Use a GPU (Kaggle). On CPU use `svm`, `random_forest` or `bilstm`. |
| Kaggle session stopped mid-way | Run the notebook again. Runs resume from `last.pt`. |
| `test_features_in_sync` fails | Run `cp ml/ser/audio_features.py backend/app/audio_features.py`. |
| Feature cache seems to ignore a preprocessing change | The cache folder name includes a hash of the front-end settings (`feature_stamp`). A new hash extracts features again. Delete `ml/cache/` to reclaim disk. |

---

## 21. Credits and dataset licences

**Datasets:**

- **RAVDESS:** Livingstone S.R., Russo F.A. (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).* PLoS ONE 13(5). Licence: CC BY-NC-SA 4.0.
- **CREMA-D:** Cao H., Cooper D.G., Keutmann M.K., Gur R.C., Nenkova A., Verma R. (2014). *CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset.* IEEE Transactions on Affective Computing. Licence: Open Database License (ODbL).

**Pre-trained models (Hugging Face):**

- `facebook/wav2vec2-base`
- `facebook/hubert-base-ls960`
- `microsoft/wavlm-base-plus`

Both datasets are for non-commercial research use. The audio files are **not** stored in this repository; download them from the sources above.

**Code licence:** this repository’s source is under the [MIT License](LICENSE) (Copyright 2026 Sanjeev Kumar). Dataset licences above still apply to the audio you download separately.
