# News Veracity Pipeline Advanced

Hybrid fake news detection platform that combines reusable TF-IDF classifiers, optional DistilBERT inference, and evidence-aware web verification behind a Flask API and a React + Tailwind research dashboard.

## Overview

This project was built as a deployment-ready fake news detection system rather than a notebook-only prototype. It supports:

- reusable saved model artifacts so inference does not require retraining
- multiple inference modes for low-end, balanced, and high-capacity devices
- a hybrid verification layer that escalates uncertain predictions to web evidence
- evaluation-only reporting workflows that generate metrics and plots without retraining
- a polished frontend suitable for demos, project reviews, and research presentations

The current best saved classical model is `TF-IDF + Voting Ensemble`, which is automatically reused through `models/best_model.pkl` and `models/best_model_info.json`.

## Key Features

- `TF-IDF + Logistic Regression` baseline for lightweight CPU inference
- `TF-IDF + Voting Ensemble` for stronger balanced performance
- optional `DistilBERT` support for higher-capacity environments
- shared spaCy-based preprocessing in [utils/preprocess.py](C:/Users/USER/pcl/JivanMitra/news-veracity/utils/preprocess.py)
- hybrid verification in [utils/verifier.py](C:/Users/USER/pcl/JivanMitra/news-veracity/utils/verifier.py)
- Flask REST API in [backend/app.py](C:/Users/USER/pcl/JivanMitra/news-veracity/backend/app.py)
- single-file React + Tailwind frontend in [frontend/index.html](C:/Users/USER/pcl/JivanMitra/news-veracity/frontend/index.html)
- report-ready metrics, confusion matrices, and plots in [results](C:/Users/USER/pcl/JivanMitra/news-veracity/results)
- conference-style paper artifacts in [paper](C:/Users/USER/pcl/JivanMitra/news-veracity/paper)

## Architecture

```text
                                 +----------------------+
                                 |    data/news.csv     |
                                 | title | text | label |
                                 +----------+-----------+
                                            |
                                            v
                                 +----------------------+
                                 | utils/preprocess.py  |
                                 | regex + lemmas + SW  |
                                 +----------+-----------+
                                            |
                     +----------------------+----------------------+
                     |                                             |
                     v                                             v
         +---------------------------+               +---------------------------+
         | TF-IDF + Logistic Reg.    |               | DistilBERT (optional)     |
         | TF-IDF + Voting Ensemble  |               | transformers + PyTorch    |
         +-------------+-------------+               +-------------+-------------+
                       |                                             |
                       +----------------------+----------------------+
                                              v
                                 +------------------------------+
                                 | models/best_model_info.json  |
                                 | models/best_model.pkl        |
                                 +---------------+--------------+
                                                 |
                                                 v
                                 +------------------------------+
                                 | backend/app.py               |
                                 | Flask API + hybrid verifier  |
                                 +---------------+--------------+
                                                 |
                    +----------------------------+----------------------------+
                    |                                                         |
                    v                                                         v
      +-------------------------------+                        +-------------------------------+
      | ML-only prediction            |                        | ML + Web verification         |
      | if confidence >= 0.80         |                        | Wikipedia + trusted web + LLM |
      +-------------------------------+                        +-------------------------------+
                    |                                                         |
                    +----------------------------+----------------------------+
                                                 v
                                 +------------------------------+
                                 | frontend/index.html          |
                                 | React + Tailwind dashboard   |
                                 +------------------------------+
```

## Project Structure

```text
news-veracity-pipeline-advanced/
├── backend/
│   └── app.py
├── data/
│   └── news.csv
├── frontend/
│   └── index.html
├── models/
│   ├── best_model.pkl
│   ├── best_model_info.json
│   ├── tfidf_ensemble.pkl
│   └── tfidf_lr.pkl
├── paper/
│   ├── CONFERENCE_PAPER.md
│   ├── CONFERENCE_PAPER.pdf
│   └── generate_paper_pdf.py
├── results/
│   ├── metrics.json
│   ├── hybrid_metrics.json
│   └── plots/
├── training/
│   └── train.py
├── utils/
│   ├── preprocess.py
│   └── verifier.py
├── predictions.log
├── requirements.txt
└── README.md
```

## Inference Modes

| Mode | Model Routing | Intended Use |
|---|---|---|
| `lightweight` | `tfidf_lr` | Fastest CPU-only inference |
| `balanced` | `tfidf_ensemble` | Best overall classical deployment path |
| `high_accuracy` | `distilbert` if available, otherwise fallback | Higher-capacity devices |
| `auto` | best saved model | Default production path |
| `all` | all available models | Comparison / demo mode |

## Saved Model Status

Current saved best model metadata from [models/best_model_info.json](C:/Users/USER/pcl/JivanMitra/news-veracity/models/best_model_info.json):

```json
{
  "model_type": "tfidf_ensemble",
  "path": "models/tfidf_ensemble.pkl",
  "test_f1": 0.9443,
  "test_accuracy": 0.944
}
```

Notes:

- the reusable `.pkl` artifacts are included for the TF-IDF models
- `DistilBERT` is supported by the codebase but its full weights are not tracked in GitHub because the saved checkpoint exceeds GitHub’s standard file size limit
- if you want DistilBERT locally, run training again on a suitable machine or store it outside standard Git tracking

## Reported Metrics

Observed metrics from [results/metrics.json](C:/Users/USER/pcl/JivanMitra/news-veracity/results/metrics.json):

| Model | CV Accuracy | Test Accuracy | Precision | Recall | F1 Score | ROC-AUC | Inference Time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.9270 ± 0.0073 | 0.9376 | 0.9469 | 0.9274 | 0.9371 | 0.9836 | 2.36 |
| TF-IDF + Voting Ensemble | 0.9371 ± 0.0042 | 0.9440 | 0.9392 | 0.9495 | 0.9443 | 0.9862 | 2.54 |
| DistilBERT | Not evaluated in saved artifacts | Not evaluated in saved artifacts | Not evaluated in saved artifacts | Not evaluated in saved artifacts | Not evaluated in saved artifacts | Not evaluated in saved artifacts | Not evaluated in saved artifacts |

Fast hybrid evaluation snapshot from [results/hybrid_metrics.json](C:/Users/USER/pcl/JivanMitra/news-veracity/results/hybrid_metrics.json):

- sample size: `20`
- verification threshold: `0.80`
- verification triggered on `6` samples

## Visual Artifacts

Saved report assets are already available:

- [results/plots/tfidf_lr_confusion_matrix.png](C:/Users/USER/pcl/JivanMitra/news-veracity/results/plots/tfidf_lr_confusion_matrix.png)
- [results/plots/tfidf_lr_classification_report.png](C:/Users/USER/pcl/JivanMitra/news-veracity/results/plots/tfidf_lr_classification_report.png)
- [results/plots/tfidf_ensemble_confusion_matrix.png](C:/Users/USER/pcl/JivanMitra/news-veracity/results/plots/tfidf_ensemble_confusion_matrix.png)
- [results/plots/tfidf_ensemble_classification_report.png](C:/Users/USER/pcl/JivanMitra/news-veracity/results/plots/tfidf_ensemble_classification_report.png)
- [results/plots/best_model_confusion_matrix.png](C:/Users/USER/pcl/JivanMitra/news-veracity/results/plots/best_model_confusion_matrix.png)
- [results/plots/hybrid_vs_ml_fast.png](C:/Users/USER/pcl/JivanMitra/news-veracity/results/plots/hybrid_vs_ml_fast.png)

## Setup

### Requirements

- Python `3.10+`
- spaCy English model: `en_core_web_sm`

### Install

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Train or Reuse Models

Train from scratch:

```bash
python training/train.py --force-retrain
```

Reuse saved artifacts immediately:

```bash
python training/train.py
```

Generate report metrics and plots without retraining:

```bash
python training/train.py --evaluate-only
```

Generate fast hybrid evaluation without retraining:

```bash
python training/train.py --evaluate-only --evaluate-hybrid --hybrid-max-samples 20
```

### Run Backend

```bash
python backend/app.py
```

### Launch Frontend

Open [frontend/index.html](C:/Users/USER/pcl/JivanMitra/news-veracity/frontend/index.html) in a browser after starting the backend.

## API

### `POST /predict`

Request:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"Paste article text here with more than twenty characters.\",\"model_selection\":\"balanced\"}"
```

Response shape:

```json
{
  "prediction": "FAKE",
  "confidence": 0.7421,
  "ml_confidence": 0.6844,
  "ml_real_score": 0.3118,
  "search_verdict": "INCONCLUSIVE",
  "search_score": 0.5,
  "verification_reason": "Available snippets are weak, sparse, or mixed, so the claim cannot be verified conservatively.",
  "verification_provider": "heuristic",
  "sources": [],
  "verification_triggered": true,
  "verification_mode": "ML + Web Verified",
  "model_used": "tfidf_ensemble",
  "display_name": "TF-IDF + Voting Ensemble",
  "device_profile": "balanced",
  "inference_time_ms": 41.17,
  "top_features": ["claim", "breaking", "viral"]
}
```

### `GET /model-info`

```bash
curl http://localhost:5000/model-info
```

Returns:

- best saved model metadata
- available model inventory
- recommended device profiles
- runtime device
- verification threshold

### `GET /health`

```bash
curl http://localhost:5000/health
```

### `GET /examples?label=REAL|FAKE`

```bash
curl "http://localhost:5000/examples?label=REAL"
curl "http://localhost:5000/examples?label=FAKE"
```

This endpoint returns dataset-backed demo articles aligned with the saved model behavior when possible.

## Hybrid Verification

The hybrid verifier in [utils/verifier.py](C:/Users/USER/pcl/JivanMitra/news-veracity/utils/verifier.py) is designed to be conservative.

Workflow:

1. run the ML model first
2. if prediction confidence is below `0.80`, trigger external verification
3. retrieve evidence from:
   - Wikipedia first
   - trusted domains with higher weighting
   - DuckDuckGo fallback results
4. optionally adjudicate evidence with Gemini if `GEMINI_API_KEY` is provided
5. combine scores:

```text
final_score = (ml_real_score * 0.6) + (search_score * 0.4)
```

The verifier returns one of:

- `SUPPORTED`
- `UNSUPPORTED`
- `INCONCLUSIVE`

## Frontend Experience

The single-file frontend supports:

- dark-mode research dashboard styling
- large article textarea
- character counter and validation
- dataset-backed real/fake example buttons
- model strategy selection cards
- confidence visualization
- `ML Only` vs `ML + Web Verified` badges
- clickable evidence cards
- model availability panel

## Tech Stack

| Layer | Technologies |
|---|---|
| Data processing | pandas, regex, spaCy |
| Classical ML | scikit-learn, TF-IDF, Logistic Regression, LinearSVC, MultinomialNB |
| Deep learning | PyTorch, HuggingFace Transformers, DistilBERT |
| Verification | requests, Wikipedia API, DuckDuckGo Search, optional Gemini adjudication |
| Serving | Flask, Flask-CORS |
| Frontend | React CDN, Tailwind CDN |
| Persistence | joblib, JSON metadata |
| Reporting | matplotlib, seaborn, PDF/markdown paper artifacts |

## Conference Paper Artifacts

This repository already includes the paper deliverables:

- [paper/CONFERENCE_PAPER.md](C:/Users/USER/pcl/JivanMitra/news-veracity/paper/CONFERENCE_PAPER.md)
- [paper/CONFERENCE_PAPER.pdf](C:/Users/USER/pcl/JivanMitra/news-veracity/paper/CONFERENCE_PAPER.pdf)

## Abstract

News Veracity Pipeline Advanced presents a hybrid framework for fake news detection that combines sparse lexical modeling, optional transformer-based inference, and evidence-aware verification from web sources. The system is designed to move beyond classroom-only prototypes by supporting reusable model artifacts, device-aware inference routing, a RESTful deployment interface, and a professional analyst-facing frontend. On the saved evaluation split, the TF-IDF voting ensemble achieves strong held-out performance while maintaining millisecond-scale CPU inference, making it suitable for practical deployment in constrained environments. To improve trust under uncertainty, low-confidence predictions can be escalated to a conservative verification layer that prioritizes Wikipedia, trusted sources, and optional LLM-based adjudication using retrieved evidence only. The resulting pipeline supports both applied deployment and research-style reporting through saved metrics, visual artifacts, and conference-paper deliverables.
