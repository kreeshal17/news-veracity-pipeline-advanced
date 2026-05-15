from __future__ import annotations

import json
import logging
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

HF_CACHE_DIR = ROOT_DIR / ".cache" / "huggingface"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils.preprocess import combine_title_text, preprocess_text
from utils.verifier import verify_with_search


APP = Flask(__name__)
CORS(APP)

MODELS_DIR = ROOT_DIR / "models"
DATASET_PATH = ROOT_DIR / "data" / "news.csv"
BEST_MODEL_INFO_PATH = MODELS_DIR / "best_model_info.json"
PREDICTIONS_LOG_PATH = ROOT_DIR / "predictions.log"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM = random.Random(42)
ML_VERIFICATION_THRESHOLD = 0.80

logging.basicConfig(
    filename=PREDICTIONS_LOG_PATH,
    level=logging.INFO,
    format="%(message)s",
)

BEST_MODEL_INFO: Dict[str, Any] = {}
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {}
EXAMPLE_POOL: Dict[str, List[Dict[str, str]]] = {"REAL": [], "FAKE": []}


MODEL_PROFILES = {
    "tfidf_lr": {
        "display_name": "TF-IDF + Logistic Regression",
        "device_profile": "lightweight",
        "description": "Fastest option for low-memory or CPU-bound devices.",
    },
    "tfidf_ensemble": {
        "display_name": "TF-IDF + Voting Ensemble",
        "device_profile": "balanced",
        "description": "Balanced accuracy and latency for most laptops.",
    },
    "distilbert": {
        "display_name": "DistilBERT",
        "device_profile": "high_accuracy",
        "description": "Best suited for higher-capacity systems or GPU-backed inference.",
    },
}


def load_best_model_info() -> Dict[str, Any]:
    if not BEST_MODEL_INFO_PATH.exists():
        raise FileNotFoundError(
            f"Missing model metadata at {BEST_MODEL_INFO_PATH}. Run training/train.py first."
        )
    return json.loads(BEST_MODEL_INFO_PATH.read_text(encoding="utf-8"))


def label_to_name(label_id: int) -> str:
    return "REAL" if label_id == 1 else "FAKE"


def normalize_dataset_label(label: Any) -> str:
    value = str(label).strip().lower()
    if value in {"1", "real", "true"}:
        return "REAL"
    return "FAKE"


def select_example_model_key() -> Optional[str]:
    if BEST_MODEL_INFO.get("model_type") in MODEL_REGISTRY:
        return BEST_MODEL_INFO["model_type"]
    if "tfidf_ensemble" in MODEL_REGISTRY:
        return "tfidf_ensemble"
    if "tfidf_lr" in MODEL_REGISTRY:
        return "tfidf_lr"
    if "distilbert" in MODEL_REGISTRY:
        return "distilbert"
    return None


def predict_label_for_example(model_key: str, raw_text: str) -> Optional[str]:
    try:
        model_entry = MODEL_REGISTRY[model_key]
        if model_key == "distilbert":
            prediction_id, _, real_score = score_distilbert_prediction(
                model_entry["object"],
                model_entry["tokenizer"],
                raw_text,
            )
            return "REAL" if real_score >= 0.5 else "FAKE"

        processed_text = preprocess_text(raw_text)
        if not processed_text:
            return None
        prediction_id, _, real_score = score_sklearn_prediction(model_entry["object"], processed_text)
        return "REAL" if real_score >= 0.5 else "FAKE"
    except Exception:
        return None


def load_example_pool() -> Dict[str, List[Dict[str, str]]]:
    if not DATASET_PATH.exists():
        return {"REAL": [], "FAKE": []}

    df = pd.read_csv(DATASET_PATH)
    if not {"title", "text", "label"}.issubset(df.columns):
        return {"REAL": [], "FAKE": []}

    df = df.dropna(subset=["title", "text", "label"]).copy()
    df["normalized_label"] = df["label"].apply(normalize_dataset_label)
    examples = {"REAL": [], "FAKE": []}
    example_model_key = select_example_model_key()

    for label_name in ("REAL", "FAKE"):
        subset = df[df["normalized_label"] == label_name].head(300)
        matching_examples: List[Dict[str, str]] = []
        fallback_examples: List[Dict[str, str]] = []
        for _, row in subset.iterrows():
            example_payload = {
                "title": str(row["title"]).strip(),
                "text": combine_title_text(row["title"], row["text"]),
                "label": label_name,
            }
            fallback_examples.append(example_payload)
            if example_model_key is None:
                continue

            predicted_label = predict_label_for_example(example_model_key, example_payload["text"])
            if predicted_label == label_name:
                matching_examples.append(example_payload)
                if len(matching_examples) >= 24:
                    break

        examples[label_name] = matching_examples[:24] if matching_examples else fallback_examples[:24]
    return examples


def load_single_model(model_type: str) -> Optional[Dict[str, Any]]:
    if model_type not in MODEL_PROFILES:
        return None

    if model_type == "tfidf_lr":
        model_path = MODELS_DIR / "tfidf_lr.pkl"
        if not model_path.exists():
            return None
        model = joblib.load(model_path)
        return {
            "model_type": model_type,
            "display_name": MODEL_PROFILES[model_type]["display_name"],
            "path": str(model_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "object": model,
            "tokenizer": None,
            "device_profile": MODEL_PROFILES[model_type]["device_profile"],
            "description": MODEL_PROFILES[model_type]["description"],
        }

    if model_type == "tfidf_ensemble":
        model_path = MODELS_DIR / "tfidf_ensemble.pkl"
        if not model_path.exists():
            return None
        model = joblib.load(model_path)
        return {
            "model_type": model_type,
            "display_name": MODEL_PROFILES[model_type]["display_name"],
            "path": str(model_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "object": model,
            "tokenizer": None,
            "device_profile": MODEL_PROFILES[model_type]["device_profile"],
            "description": MODEL_PROFILES[model_type]["description"],
        }

    model_path = MODELS_DIR / "distilbert"
    if not model_path.exists():
        return None
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(DEVICE)
    model.eval()
    return {
        "model_type": model_type,
        "display_name": MODEL_PROFILES[model_type]["display_name"],
        "path": str(model_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "object": model,
        "tokenizer": tokenizer,
        "device_profile": MODEL_PROFILES[model_type]["device_profile"],
        "description": MODEL_PROFILES[model_type]["description"],
    }


def load_model_registry() -> Dict[str, Dict[str, Any]]:
    registry: Dict[str, Dict[str, Any]] = {}
    for model_type in ("tfidf_lr", "tfidf_ensemble", "distilbert"):
        model_entry = load_single_model(model_type)
        if model_entry is not None:
            registry[model_type] = model_entry
    return registry


def validate_text_payload(payload: Dict[str, Any]) -> str:
    if "text" not in payload:
        raise ValueError("Request body must include a 'text' field.")
    text = payload["text"]
    if not isinstance(text, str):
        raise ValueError("'text' must be a string.")
    if not text.strip():
        raise ValueError("'text' cannot be empty.")
    if len(text.strip()) < 20:
        raise ValueError("'text' must be at least 20 characters long.")
    return text


def score_sklearn_prediction(model: Any, processed_text: str) -> Tuple[int, float, float]:
    prediction = int(model.predict([processed_text])[0])
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([processed_text])[0]
        predicted_confidence = float(probabilities[prediction])
        real_score = float(probabilities[1])
        return prediction, predicted_confidence, real_score

    if hasattr(model, "decision_function"):
        decision_score = model.decision_function([processed_text])
        if isinstance(decision_score, np.ndarray) and decision_score.ndim > 1:
            decision_score = decision_score[0, prediction]
        elif isinstance(decision_score, np.ndarray):
            decision_score = float(decision_score[0])
        real_score = float(1.0 / (1.0 + np.exp(-decision_score)))
        predicted_confidence = float(real_score if prediction == 1 else 1 - real_score)
        return prediction, predicted_confidence, real_score

    real_score = float(prediction)
    return prediction, 1.0, real_score


def extract_top_features(model: Any, processed_text: str, predicted_label: int, top_k: int = 10) -> Optional[List[str]]:
    if not hasattr(model, "named_steps"):
        return None

    vectorizer = model.named_steps.get("tfidf")
    classifier = model.named_steps.get("clf")
    if vectorizer is None or classifier is None:
        return None

    transformed = vectorizer.transform([processed_text])
    if transformed.nnz == 0:
        return []

    feature_names = np.asarray(vectorizer.get_feature_names_out())
    aggregated = np.zeros(transformed.shape[1], dtype=float)
    estimators = []

    if hasattr(classifier, "named_estimators_"):
        estimators.extend(classifier.named_estimators_.values())
    else:
        estimators.append(classifier)

    for estimator in estimators:
        if hasattr(estimator, "coef_"):
            direction = estimator.coef_[0]
            if predicted_label == 0:
                direction = -direction
            aggregated += transformed.multiply(direction).toarray().ravel()
            continue

        if hasattr(estimator, "feature_log_prob_"):
            class_index = predicted_label
            other_index = 1 - predicted_label
            direction = estimator.feature_log_prob_[class_index] - estimator.feature_log_prob_[other_index]
            aggregated += transformed.multiply(direction).toarray().ravel()

    non_zero_indices = transformed.indices
    if aggregated.any():
        ranked_indices = non_zero_indices[np.argsort(aggregated[non_zero_indices])[::-1]]
    else:
        weights = transformed.toarray().ravel()
        ranked_indices = non_zero_indices[np.argsort(weights[non_zero_indices])[::-1]]

    unique_features = []
    for index in ranked_indices:
        token = str(feature_names[index])
        if token not in unique_features:
            unique_features.append(token)
        if len(unique_features) >= top_k:
            break
    return unique_features


@torch.no_grad()
def score_distilbert_prediction(model: Any, tokenizer: Any, raw_text: str) -> Tuple[int, float, float]:
    encoded = tokenizer(
        raw_text,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt",
    )
    encoded = {key: value.to(DEVICE) for key, value in encoded.items()}
    outputs = model(**encoded)
    probabilities = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    prediction = int(np.argmax(probabilities))
    predicted_confidence = float(probabilities[prediction])
    real_score = float(probabilities[1])
    return prediction, predicted_confidence, real_score


def run_prediction_for_model(model_key: str, raw_text: str) -> Dict[str, Any]:
    model_entry = MODEL_REGISTRY[model_key]
    start = time.perf_counter()

    if model_key == "distilbert":
        prediction_id, ml_confidence, ml_real_score = score_distilbert_prediction(
            model_entry["object"],
            model_entry["tokenizer"],
            raw_text,
        )
        top_features = None
    else:
        processed_text = preprocess_text(raw_text)
        if not processed_text:
            raise ValueError("Input text is empty after preprocessing.")
        prediction_id, ml_confidence, ml_real_score = score_sklearn_prediction(model_entry["object"], processed_text)
        top_features = extract_top_features(model_entry["object"], processed_text, prediction_id)

    verification_triggered = ml_confidence < ML_VERIFICATION_THRESHOLD
    search_payload = {
        "search_verdict": "SKIPPED",
        "sources": [],
        "search_score": ml_real_score,
        "verdict_confidence": ml_confidence,
        "reason": "Web verification was skipped because ML confidence was above the threshold.",
        "verification_provider": "none",
    }
    if verification_triggered:
        search_payload = verify_with_search(raw_text)

    final_score = (ml_real_score * 0.6) + (search_payload["search_score"] * 0.4)
    prediction_label = "REAL" if final_score >= 0.5 else "FAKE"
    inference_time_ms = (time.perf_counter() - start) * 1000

    return {
        "prediction": prediction_label,
        "confidence": round(final_score, 4),
        "ml_confidence": round(ml_confidence, 4),
        "ml_real_score": round(ml_real_score, 4),
        "search_verdict": search_payload["search_verdict"],
        "search_score": round(search_payload["search_score"], 4),
        "verifier_confidence": round(search_payload.get("verdict_confidence", search_payload["search_score"]), 4),
        "verification_reason": search_payload.get("reason"),
        "verification_provider": search_payload.get("verification_provider", "heuristic"),
        "sources": search_payload["sources"],
        "verification_triggered": verification_triggered,
        "verification_mode": "ML + Web Verified" if verification_triggered else "ML Only",
        "model_used": model_key,
        "display_name": model_entry["display_name"],
        "device_profile": model_entry["device_profile"],
        "inference_time_ms": round(inference_time_ms, 2),
        "top_features": top_features,
    }


def resolve_requested_models(selection: Optional[str]) -> List[str]:
    choice = (selection or "auto").strip().lower()
    available = list(MODEL_REGISTRY.keys())
    best_type = BEST_MODEL_INFO.get("model_type")

    if choice == "all":
        return available
    if choice == "auto":
        return [best_type] if best_type in MODEL_REGISTRY else available[:1]
    if choice == "lightweight":
        if "tfidf_lr" in MODEL_REGISTRY:
            return ["tfidf_lr"]
        if "tfidf_ensemble" in MODEL_REGISTRY:
            return ["tfidf_ensemble"]
        return [best_type] if best_type in MODEL_REGISTRY else available[:1]
    if choice == "balanced":
        if "tfidf_ensemble" in MODEL_REGISTRY:
            return ["tfidf_ensemble"]
        if "tfidf_lr" in MODEL_REGISTRY:
            return ["tfidf_lr"]
        return [best_type] if best_type in MODEL_REGISTRY else available[:1]
    if choice == "high_accuracy":
        if "distilbert" in MODEL_REGISTRY:
            return ["distilbert"]
        return [best_type] if best_type in MODEL_REGISTRY else available[:1]
    if choice in MODEL_REGISTRY:
        return [choice]
    raise ValueError(
        "Unsupported model selection. Use one of: auto, lightweight, balanced, "
        "high_accuracy, tfidf_lr, tfidf_ensemble, distilbert, all."
    )


def build_prediction_response(raw_text: str, requested_model: Optional[str]) -> Dict[str, Any]:
    selected_models = resolve_requested_models(requested_model)
    results = [run_prediction_for_model(model_key, raw_text) for model_key in selected_models]

    if len(results) == 1:
        return results[0]

    real_votes = sum(1 for item in results if item["prediction"] == "REAL")
    final_prediction = "REAL" if real_votes >= math.ceil(len(results) / 2) else "FAKE"
    average_confidence = float(np.mean([item["confidence"] for item in results]))
    average_ml_confidence = float(np.mean([item["ml_confidence"] for item in results]))
    average_search_score = float(np.mean([item["search_score"] for item in results]))
    total_inference = float(np.sum([item["inference_time_ms"] for item in results]))
    verification_triggered = any(item["verification_triggered"] for item in results)

    verdicts = [item["search_verdict"] for item in results if item["search_verdict"] != "SKIPPED"]
    search_verdict = "INCONCLUSIVE"
    if verdicts:
        if verdicts.count("SUPPORTED") >= max(1, len(verdicts) // 2 + len(verdicts) % 2):
            search_verdict = "SUPPORTED"
        elif verdicts.count("UNSUPPORTED") >= max(1, len(verdicts) // 2 + len(verdicts) % 2):
            search_verdict = "UNSUPPORTED"

    combined_sources = []
    seen_urls = set()
    for item in results:
        for source in item["sources"]:
            url = source.get("url")
            if url and url not in seen_urls:
                seen_urls.add(url)
                combined_sources.append(source)

    return {
        "prediction": final_prediction,
        "confidence": round(average_confidence, 4),
        "ml_confidence": round(average_ml_confidence, 4),
        "search_verdict": search_verdict if verification_triggered else "SKIPPED",
        "search_score": round(average_search_score, 4),
        "verification_reason": "Combined result across multiple models.",
        "verification_provider": "mixed",
        "sources": combined_sources[:6],
        "verification_triggered": verification_triggered,
        "verification_mode": "ML + Web Verified" if verification_triggered else "ML Only",
        "model_used": "all",
        "display_name": "All Available Models",
        "device_profile": "comparison",
        "inference_time_ms": round(total_inference, 2),
        "top_features": None,
        "per_model_results": results,
    }


def available_models_payload() -> Dict[str, Any]:
    best_type = BEST_MODEL_INFO.get("model_type")
    payload = {}
    for model_key, model_entry in MODEL_REGISTRY.items():
        payload[model_key] = {
            "available": True,
            "display_name": model_entry["display_name"],
            "path": model_entry["path"],
            "device_profile": model_entry["device_profile"],
            "description": model_entry["description"],
            "recommended": model_key == best_type,
        }

    for model_key, profile in MODEL_PROFILES.items():
        if model_key not in payload:
            payload[model_key] = {
                "available": False,
                "display_name": profile["display_name"],
                "path": None,
                "device_profile": profile["device_profile"],
                "description": profile["description"],
                "recommended": False,
            }
    return payload


def log_prediction_event(
    input_text: str,
    requested_model: Optional[str],
    prediction_payload: Dict[str, Any],
) -> None:
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "requested_model": requested_model or "auto",
        "prediction": prediction_payload.get("prediction"),
        "confidence": prediction_payload.get("confidence"),
        "ml_confidence": prediction_payload.get("ml_confidence"),
        "search_verdict": prediction_payload.get("search_verdict"),
        "search_score": prediction_payload.get("search_score"),
        "verification_triggered": prediction_payload.get("verification_triggered"),
        "model_used": prediction_payload.get("model_used"),
        "inference_time_ms": prediction_payload.get("inference_time_ms"),
        "preview": input_text[:120],
    }
    logging.info(json.dumps(payload))


@APP.route("/predict", methods=["POST"])
def predict() -> Tuple[Any, int]:
    try:
        if not MODEL_REGISTRY:
            return jsonify({"error": "No models are loaded. Run training/train.py first."}), 500

        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Invalid or missing JSON payload."}), 400

        raw_text = validate_text_payload(payload)
        requested_model = payload.get("model_selection")
        response_payload = build_prediction_response(raw_text, requested_model)
        log_prediction_event(raw_text, requested_model, response_payload)
        return jsonify(response_payload), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": "Prediction failed.", "details": str(exc)}), 500


@APP.route("/model-info", methods=["GET"])
def model_info() -> Tuple[Any, int]:
    try:
        payload = dict(BEST_MODEL_INFO)
        payload["available_models"] = available_models_payload()
        payload["recommended_profiles"] = {
            "low_end_device": "tfidf_lr" if MODEL_REGISTRY.get("tfidf_lr") else BEST_MODEL_INFO.get("model_type"),
            "mid_range_device": "tfidf_ensemble" if MODEL_REGISTRY.get("tfidf_ensemble") else BEST_MODEL_INFO.get("model_type"),
            "high_end_device": "distilbert" if MODEL_REGISTRY.get("distilbert") else BEST_MODEL_INFO.get("model_type"),
        }
        payload["runtime_device"] = DEVICE.type
        payload["verification_threshold"] = ML_VERIFICATION_THRESHOLD
        return jsonify(payload), 200
    except Exception as exc:
        return jsonify({"error": "Failed to load model metadata.", "details": str(exc)}), 500


@APP.route("/examples", methods=["GET"])
def examples() -> Tuple[Any, int]:
    label = request.args.get("label", "").strip().upper()
    if label not in {"REAL", "FAKE"}:
        return jsonify({"error": "Query parameter 'label' must be REAL or FAKE."}), 400

    examples_for_label = EXAMPLE_POOL.get(label, [])
    if not examples_for_label:
        return jsonify({"error": f"No {label} examples found in dataset."}), 404

    sample = RANDOM.choice(examples_for_label)
    return jsonify(sample), 200


@APP.route("/health", methods=["GET"])
def health() -> Tuple[Any, int]:
    return jsonify({"status": "ok", "model_loaded": bool(MODEL_REGISTRY), "loaded_models": list(MODEL_REGISTRY.keys())}), 200


def bootstrap() -> None:
    global BEST_MODEL_INFO, MODEL_REGISTRY, EXAMPLE_POOL
    try:
        BEST_MODEL_INFO = load_best_model_info()
        MODEL_REGISTRY = load_model_registry()
        EXAMPLE_POOL = load_example_pool()
    except Exception as exc:
        BEST_MODEL_INFO = {"error": str(exc), "model_type": None, "path": None}
        MODEL_REGISTRY = {}
        EXAMPLE_POOL = {"REAL": [], "FAKE": []}


bootstrap()


if __name__ == "__main__":
    APP.run(host="0.0.0.0", port=5000, debug=False)
