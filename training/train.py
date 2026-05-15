from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

HF_CACHE_DIR = ROOT_DIR / ".cache" / "huggingface"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils.preprocess import combine_title_text, preprocess_texts


SEED = 42
MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5


@dataclass
class ModelResult:
    model_name: str
    model_type: str
    save_path: str
    cv_accuracy_mean: Optional[float]
    cv_accuracy_std: Optional[float]
    test_accuracy: Optional[float]
    test_precision: Optional[float]
    test_recall: Optional[float]
    test_f1: Optional[float]
    roc_auc: Optional[float]
    inference_time_ms: Optional[float]
    classification_report_text: Optional[str] = None
    confusion_matrix_values: Optional[List[List[int]]] = None
    hybrid_metrics: Optional[Dict[str, Any]] = None


class NewsDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer: Any, max_length: int = MAX_LENGTH):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dataset_exists(dataset_path: Path) -> None:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. "
            "Expected a CSV with title, text, and label columns."
        )


def infer_label_mapping(series: pd.Series) -> pd.Series:
    if series.nunique() != 2:
        raise ValueError("Fake news detection requires a binary label column with exactly two classes.")

    if pd.api.types.is_numeric_dtype(series):
        unique_values = sorted(series.dropna().astype(int).unique().tolist())
        if unique_values != [0, 1]:
            raise ValueError("Numeric labels must be encoded as 0/1.")
        return series.astype(int)

    normalized = series.astype(str).str.strip().str.lower()
    label_map = {
        "fake": 0,
        "false": 0,
        "0": 0,
        "real": 1,
        "true": 1,
        "1": 1,
    }
    if not normalized.isin(label_map).all():
        invalid_values = sorted(normalized[~normalized.isin(label_map)].unique().tolist())
        raise ValueError(f"Unsupported label values detected: {invalid_values}")
    return normalized.map(label_map).astype(int)


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    ensure_dataset_exists(dataset_path)
    df = pd.read_csv(dataset_path)
    required_columns = {"title", "text", "label"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    df = df.dropna(subset=["title", "text", "label"]).copy()
    df["content"] = df.apply(lambda row: combine_title_text(row["title"], row["text"]), axis=1)
    df = df[df["content"].str.len() > 0].copy()
    df["label"] = infer_label_mapping(df["label"])
    return df[["title", "text", "content", "label"]].reset_index(drop=True)


def build_tfidf_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=50000,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            ("clf", estimator),
        ]
    )


def get_probability_scores(model: Any, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(texts)
        return probabilities[:, 1], probabilities

    if hasattr(model, "decision_function"):
        decision_scores = model.decision_function(texts)
        if decision_scores.ndim > 1:
            decision_scores = decision_scores[:, 1]
        probabilities = 1.0 / (1.0 + np.exp(-decision_scores))
        return probabilities, np.column_stack([1 - probabilities, probabilities])

    predictions = model.predict(texts)
    probabilities = np.asarray(predictions, dtype=float)
    return probabilities, np.column_stack([1 - probabilities, probabilities])


def measure_sklearn_inference_time(model: Pipeline, sample_texts: List[str], runs: int = 5) -> float:
    if not sample_texts:
        return 0.0
    elapsed = []
    for _ in range(runs):
        start = time.perf_counter()
        model.predict(sample_texts)
        elapsed.append((time.perf_counter() - start) * 1000 / len(sample_texts))
    return float(np.mean(elapsed))


def format_metric(value: Optional[float], digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    return f"{value:.{digits}f}"


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    positive_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    metrics["roc_auc"] = (
        float(roc_auc_score(y_true, positive_scores))
        if positive_scores is not None
        else None
    )
    return metrics


def print_metrics_table(results: List[ModelResult]) -> None:
    headers = ["Model", "Accuracy", "Precision", "Recall", "F1 Score"]
    rows = [
        [
            result.model_name,
            format_metric(result.test_accuracy),
            format_metric(result.test_precision),
            format_metric(result.test_recall),
            format_metric(result.test_f1),
        ]
        for result in results
    ]

    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(str(cell)))

    def render_row(items: List[str]) -> str:
        return "| " + " | ".join(str(item).ljust(widths[idx]) for idx, item in enumerate(items)) + " |"

    separator = "|-" + "-|-".join("-" * width for width in widths) + "-|"
    print("\nEvaluation Metrics")
    print(render_row(headers))
    print(separator)
    for row in rows:
        print(render_row(row))


def print_comparison_table(results: List[ModelResult]) -> None:
    headers = [
        "Model",
        "CV Accuracy",
        "Test Accuracy",
        "Test F1",
        "ROC-AUC",
        "Inference Time(ms)",
    ]
    rows = []
    for result in results:
        cv_text = "N/A"
        if result.cv_accuracy_mean is not None and result.cv_accuracy_std is not None:
            cv_text = f"{result.cv_accuracy_mean:.4f} ± {result.cv_accuracy_std:.4f}"
        rows.append(
            [
                result.model_name,
                cv_text,
                format_metric(result.test_accuracy),
                format_metric(result.test_f1),
                format_metric(result.roc_auc),
                format_metric(result.inference_time_ms, digits=2),
            ]
        )

    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(str(cell)))

    def render_row(items: List[str]) -> str:
        return "| " + " | ".join(str(item).ljust(widths[idx]) for idx, item in enumerate(items)) + " |"

    separator = "|-" + "-|-".join("-" * width for width in widths) + "-|"
    print("\nModel Comparison")
    print(render_row(headers))
    print(separator)
    for row in rows:
        print(render_row(row))


def evaluate_sklearn_model(
    model_name: str,
    model_type: str,
    model: Pipeline,
    save_path: Path,
    x_train: List[str],
    y_train: np.ndarray,
    x_test: List[str],
    y_test: np.ndarray,
    raw_test_texts: List[str],
    evaluate_hybrid: bool = False,
    hybrid_max_samples: Optional[int] = None,
) -> ModelResult:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="accuracy", n_jobs=1)

    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    positive_scores, probabilities = get_probability_scores(model, x_test)
    predicted_confidences = probabilities[np.arange(len(predictions)), predictions]
    base_metrics = compute_binary_metrics(y_test, predictions, positive_scores)

    result = ModelResult(
        model_name=model_name,
        model_type=model_type,
        save_path=str(save_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        cv_accuracy_mean=float(np.mean(cv_scores)),
        cv_accuracy_std=float(np.std(cv_scores)),
        test_accuracy=base_metrics["accuracy"],
        test_precision=base_metrics["precision"],
        test_recall=base_metrics["recall"],
        test_f1=base_metrics["f1"],
        roc_auc=base_metrics["roc_auc"],
        inference_time_ms=measure_sklearn_inference_time(model, x_test[: min(32, len(x_test))]),
        classification_report_text=classification_report(y_test, predictions, target_names=["FAKE", "REAL"]),
        confusion_matrix_values=base_metrics["confusion_matrix"],
        hybrid_metrics=evaluate_hybrid_metrics(
            raw_test_texts=raw_test_texts,
            y_true=y_test,
            ml_positive_scores=positive_scores,
            ml_predicted_confidences=predicted_confidences,
            evaluate_hybrid=evaluate_hybrid,
            hybrid_max_samples=hybrid_max_samples,
        ),
    )

    joblib.dump(model, save_path)
    return result


def estimate_distilbert_skip_reason(num_samples: int, device: torch.device) -> Optional[str]:
    if device.type == "cuda":
        return None

    estimated_minutes = (num_samples * 15) / 60000
    if num_samples > 5000 or estimated_minutes > 30:
        return (
            "Estimated DistilBERT fine-tuning time on CPU may exceed 30 minutes. "
            f"Samples detected: {num_samples}. Skipping transformer training."
        )
    return None


def train_one_epoch(model: Any, dataloader: DataLoader, optimizer: AdamW, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        optimizer.zero_grad()
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(dataloader), 1)


@torch.no_grad()
def predict_distilbert(model: Any, dataloader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_collection = []
    labels_collection = []
    for batch in dataloader:
        labels = batch["labels"].cpu().numpy()
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        logits_collection.append(outputs.logits.detach().cpu().numpy())
        labels_collection.append(labels)
    logits = np.concatenate(logits_collection, axis=0)
    labels = np.concatenate(labels_collection, axis=0)
    return logits, labels


def run_distilbert_cross_validation(
    texts: List[str],
    labels: np.ndarray,
    tokenizer: Any,
    device: torch.device,
) -> Tuple[float, float]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    accuracies = []

    for fold_index, (train_idx, val_idx) in enumerate(skf.split(texts, labels), start=1):
        print(f"Starting DistilBERT CV fold {fold_index}/5...")
        model = AutoModelForSequenceClassification.from_pretrained(
            "distilbert-base-uncased",
            num_labels=2,
        ).to(device)
        optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

        train_dataset = NewsDataset([texts[i] for i in train_idx], labels[train_idx].tolist(), tokenizer)
        val_dataset = NewsDataset([texts[i] for i in val_idx], labels[val_idx].tolist(), tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

        for _ in range(EPOCHS):
            train_one_epoch(model, train_loader, optimizer, device)

        logits, val_labels = predict_distilbert(model, val_loader, device)
        predictions = np.argmax(logits, axis=1)
        accuracies.append(accuracy_score(val_labels, predictions))

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return float(np.mean(accuracies)), float(np.std(accuracies))


def train_and_evaluate_distilbert(
    x_train: List[str],
    y_train: np.ndarray,
    x_test: List[str],
    y_test: np.ndarray,
    raw_test_texts: List[str],
    save_dir: Path,
    force_train: bool = False,
    max_train_samples: Optional[int] = None,
    evaluate_hybrid: bool = False,
    hybrid_max_samples: Optional[int] = None,
) -> Optional[ModelResult]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    capped_x_train, capped_y_train = maybe_cap_distilbert_training_data(x_train, y_train, max_train_samples)
    skip_reason = estimate_distilbert_skip_reason(len(capped_x_train), device)
    if skip_reason and not force_train:
        warnings.warn(skip_reason)
        print(f"Warning: {skip_reason}")
        return None
    if skip_reason and force_train:
        print(f"Warning override: {skip_reason}")

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    cv_mean, cv_std = run_distilbert_cross_validation(capped_x_train, capped_y_train, tokenizer, device)

    print("Training final DistilBERT model on train split...")
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    train_dataset = NewsDataset(capped_x_train, capped_y_train.tolist(), tokenizer)
    test_dataset = NewsDataset(x_test, y_test.tolist(), tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    for epoch_index in range(EPOCHS):
        epoch_loss = train_one_epoch(model, train_loader, optimizer, device)
        print(f"Epoch {epoch_index + 1}/{EPOCHS} - loss: {epoch_loss:.4f}")

    logits, true_labels = predict_distilbert(model, test_loader, device)
    probabilities = torch.softmax(torch.tensor(logits), dim=1).numpy()
    predictions = np.argmax(probabilities, axis=1)
    predicted_confidences = probabilities[np.arange(len(predictions)), predictions]
    base_metrics = compute_binary_metrics(true_labels, predictions, probabilities[:, 1])

    sample_loader = DataLoader(
        NewsDataset(x_test[: min(16, len(x_test))], y_test[: min(16, len(y_test))].tolist(), tokenizer),
        batch_size=min(16, len(x_test)),
        shuffle=False,
    )
    start = time.perf_counter()
    predict_distilbert(model, sample_loader, device)
    inference_time_ms = ((time.perf_counter() - start) * 1000) / max(min(16, len(x_test)), 1)

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    return ModelResult(
        model_name="DistilBERT",
        model_type="distilbert",
        save_path=str(save_dir.relative_to(ROOT_DIR)).replace("\\", "/"),
        cv_accuracy_mean=cv_mean,
        cv_accuracy_std=cv_std,
        test_accuracy=base_metrics["accuracy"],
        test_precision=base_metrics["precision"],
        test_recall=base_metrics["recall"],
        test_f1=base_metrics["f1"],
        roc_auc=base_metrics["roc_auc"],
        inference_time_ms=float(inference_time_ms),
        classification_report_text=classification_report(true_labels, predictions, target_names=["FAKE", "REAL"]),
        confusion_matrix_values=base_metrics["confusion_matrix"],
        hybrid_metrics=evaluate_hybrid_metrics(
            raw_test_texts=raw_test_texts,
            y_true=true_labels,
            ml_positive_scores=probabilities[:, 1],
            ml_predicted_confidences=predicted_confidences,
            evaluate_hybrid=evaluate_hybrid,
            hybrid_max_samples=hybrid_max_samples,
        ),
    )


def save_best_model_info(best_result: ModelResult, output_path: Path) -> None:
    payload = {
        "model_type": best_result.model_type,
        "path": best_result.save_path,
        "test_f1": round(best_result.test_f1 or 0.0, 4),
        "test_accuracy": round(best_result.test_accuracy or 0.0, 4),
        "label_map": {"0": "FAKE", "1": "REAL"},
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_best_model_alias(best_result: ModelResult, output_path: Path) -> None:
    if best_result.model_type in {"tfidf_lr", "tfidf_ensemble"}:
        source_path = ROOT_DIR / Path(best_result.save_path)
        best_model = joblib.load(source_path)
        joblib.dump(best_model, output_path)
        return

    joblib.dump(
        {
            "model_type": best_result.model_type,
            "path": best_result.save_path,
            "note": "DistilBERT weights are stored in HuggingFace save_pretrained format.",
        },
        output_path,
    )


def artifacts_ready(models_dir: Path) -> bool:
    required_paths = [
        models_dir / "best_model.pkl",
        models_dir / "best_model_info.json",
        models_dir / "tfidf_lr.pkl",
        models_dir / "tfidf_ensemble.pkl",
    ]
    return all(path.exists() for path in required_paths)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or reuse fake news detection models.")
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Ignore saved artifacts and retrain all eligible models from scratch.",
    )
    parser.add_argument(
        "--force-distilbert",
        action="store_true",
        help="Train DistilBERT even if the CPU safety skip would normally prevent it.",
    )
    parser.add_argument(
        "--max-distilbert-train-samples",
        type=int,
        default=None,
        help="Optional cap for DistilBERT training samples to speed up CPU-only runs.",
    )
    parser.add_argument(
        "--evaluate-hybrid",
        action="store_true",
        help="Optionally evaluate ML + verification on the test set for a capped sample subset.",
    )
    parser.add_argument(
        "--hybrid-max-samples",
        type=int,
        default=50,
        help="Maximum number of test samples to use for optional hybrid evaluation.",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Load saved model artifacts and generate report metrics/plots without retraining.",
    )
    return parser.parse_args()


def maybe_cap_distilbert_training_data(
    x_train: List[str],
    y_train: np.ndarray,
    max_samples: Optional[int],
) -> Tuple[List[str], np.ndarray]:
    if max_samples is None or max_samples <= 0 or len(x_train) <= max_samples:
        return x_train, y_train

    x_sampled, _, y_sampled, _ = train_test_split(
        x_train,
        y_train,
        train_size=max_samples,
        stratify=y_train,
        random_state=SEED,
    )
    print(
        f"Using a capped DistilBERT training subset for speed: "
        f"{len(x_sampled)} of {len(x_train)} train samples."
    )
    return x_sampled, y_sampled


def evaluate_hybrid_metrics(
    raw_test_texts: List[str],
    y_true: np.ndarray,
    ml_positive_scores: np.ndarray,
    ml_predicted_confidences: np.ndarray,
    evaluate_hybrid: bool,
    hybrid_max_samples: Optional[int],
    verification_threshold: float = 0.8,
) -> Optional[Dict[str, Any]]:
    if not evaluate_hybrid:
        return None

    try:
        from utils.verifier import verify_with_search
    except Exception as exc:
        return {
            "available": False,
            "reason": f"Hybrid verification unavailable: {exc}",
        }

    capped_size = min(len(raw_test_texts), hybrid_max_samples or len(raw_test_texts))
    subset_texts = raw_test_texts[:capped_size]
    subset_y_true = y_true[:capped_size]
    subset_positive_scores = ml_positive_scores[:capped_size]
    subset_confidences = ml_predicted_confidences[:capped_size]

    ml_only_predictions = (subset_positive_scores >= 0.5).astype(int)
    hybrid_predictions = []
    triggered_count = 0

    for text, ml_real_score, ml_confidence in zip(subset_texts, subset_positive_scores, subset_confidences):
        search_score = float(ml_real_score)
        if float(ml_confidence) < verification_threshold:
            triggered_count += 1
            try:
                verification_payload = verify_with_search(text)
                search_score = float(verification_payload.get("search_score", ml_real_score))
            except Exception:
                search_score = float(ml_real_score)
        final_score = (float(ml_real_score) * 0.6) + (search_score * 0.4)
        hybrid_predictions.append(1 if final_score >= 0.5 else 0)

    hybrid_predictions_array = np.asarray(hybrid_predictions, dtype=int)
    ml_only_metrics = compute_binary_metrics(subset_y_true, ml_only_predictions, subset_positive_scores)
    hybrid_metrics = compute_binary_metrics(subset_y_true, hybrid_predictions_array)
    return {
        "available": True,
        "sample_size": int(capped_size),
        "verification_threshold": verification_threshold,
        "verification_triggered_count": int(triggered_count),
        "ml_only": ml_only_metrics,
        "ml_plus_verification": hybrid_metrics,
    }


def evaluate_saved_sklearn_model(
    model_name: str,
    model_type: str,
    model_path: Path,
    x_test: List[str],
    y_test: np.ndarray,
    raw_test_texts: List[str],
    evaluate_hybrid: bool,
    hybrid_max_samples: Optional[int],
) -> Optional[ModelResult]:
    if not model_path.exists():
        return None

    model = joblib.load(model_path)
    predictions = model.predict(x_test)
    positive_scores, probabilities = get_probability_scores(model, x_test)
    predicted_confidences = probabilities[np.arange(len(predictions)), predictions]
    metrics = compute_binary_metrics(y_test, predictions, positive_scores)
    return ModelResult(
        model_name=model_name,
        model_type=model_type,
        save_path=str(model_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        cv_accuracy_mean=None,
        cv_accuracy_std=None,
        test_accuracy=metrics["accuracy"],
        test_precision=metrics["precision"],
        test_recall=metrics["recall"],
        test_f1=metrics["f1"],
        roc_auc=metrics["roc_auc"],
        inference_time_ms=measure_sklearn_inference_time(model, x_test[: min(32, len(x_test))]),
        classification_report_text=classification_report(y_test, predictions, target_names=["FAKE", "REAL"]),
        confusion_matrix_values=metrics["confusion_matrix"],
        hybrid_metrics=evaluate_hybrid_metrics(
            raw_test_texts=raw_test_texts,
            y_true=y_test,
            ml_positive_scores=positive_scores,
            ml_predicted_confidences=predicted_confidences,
            evaluate_hybrid=evaluate_hybrid,
            hybrid_max_samples=hybrid_max_samples,
        ),
    )


def evaluate_saved_models(
    models_dir: Path,
    x_test: List[str],
    y_test: np.ndarray,
    raw_test_texts: List[str],
    evaluate_hybrid: bool,
    hybrid_max_samples: Optional[int],
) -> List[ModelResult]:
    results: List[ModelResult] = []
    for model_name, model_type, filename in [
        ("TF-IDF + Logistic Regression", "tfidf_lr", "tfidf_lr.pkl"),
        ("TF-IDF + Voting Ensemble", "tfidf_ensemble", "tfidf_ensemble.pkl"),
    ]:
        result = evaluate_saved_sklearn_model(
            model_name=model_name,
            model_type=model_type,
            model_path=models_dir / filename,
            x_test=x_test,
            y_test=y_test,
            raw_test_texts=raw_test_texts,
            evaluate_hybrid=evaluate_hybrid,
            hybrid_max_samples=hybrid_max_samples,
        )
        if result is not None:
            results.append(result)
    return results


def save_metrics(results: List[ModelResult], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": {
            "test_size": 0.2,
            "random_state": SEED,
        },
        "models": {
            result.model_type: {
                "model_name": result.model_name,
                "save_path": result.save_path,
                "cv_accuracy_mean": result.cv_accuracy_mean,
                "cv_accuracy_std": result.cv_accuracy_std,
                "accuracy": result.test_accuracy,
                "precision": result.test_precision,
                "recall": result.test_recall,
                "f1_score": result.test_f1,
                "roc_auc": result.roc_auc,
                "confusion_matrix": result.confusion_matrix_values,
                "inference_time_ms": result.inference_time_ms,
                "hybrid_evaluation": result.hybrid_metrics,
            }
            for result in results
        },
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_hybrid_metrics(results: List[ModelResult], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": {
            "test_size": 0.2,
            "random_state": SEED,
        },
        "verification_threshold": 0.8,
        "models": {},
    }

    for result in results:
        hybrid = result.hybrid_metrics
        if not hybrid:
            continue
        payload["models"][result.model_type] = {
            "model_name": result.model_name,
            "save_path": result.save_path,
            "hybrid_evaluation": hybrid,
        }

    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def ensure_results_dirs(results_dir: Path) -> Path:
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir


def plot_confusion_matrix(result: ModelResult, output_dir: Path) -> None:
    if not result.confusion_matrix_values:
        return
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        np.array(result.confusion_matrix_values),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["FAKE", "REAL"],
        yticklabels=["FAKE", "REAL"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {result.model_name}")
    plt.tight_layout()
    plt.savefig(output_dir / f"{result.model_type}_confusion_matrix.png", dpi=200)
    plt.close()


def plot_metrics_bar_chart(results: List[ModelResult], output_dir: Path) -> None:
    plottable = [result for result in results if result.test_accuracy is not None]
    if not plottable:
        return
    labels = [result.model_name for result in plottable]
    x = np.arange(len(labels))
    width = 0.2
    metric_map = {
        "Accuracy": [result.test_accuracy for result in plottable],
        "Precision": [result.test_precision for result in plottable],
        "Recall": [result.test_recall for result in plottable],
        "F1 Score": [result.test_f1 for result in plottable],
    }
    plt.figure(figsize=(10, 6))
    for index, (metric_name, values) in enumerate(metric_map.items()):
        plt.bar(x + (index - 1.5) * width, values, width=width, label=metric_name)
    plt.xticks(x, labels, rotation=10, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Model Evaluation Metrics Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_comparison.png", dpi=200)
    plt.close()


def plot_inference_time(results: List[ModelResult], output_dir: Path) -> None:
    plottable = [result for result in results if result.inference_time_ms is not None]
    if not plottable:
        return
    plt.figure(figsize=(8, 5))
    plt.bar(
        [result.model_name for result in plottable],
        [result.inference_time_ms for result in plottable],
        color=["#38bdf8", "#34d399", "#f59e0b"][: len(plottable)],
    )
    plt.ylabel("Inference Time (ms)")
    plt.title("Inference Time Comparison")
    plt.xticks(rotation=10, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "inference_time_comparison.png", dpi=200)
    plt.close()


def plot_hybrid_comparison(results: List[ModelResult], output_dir: Path) -> None:
    candidate = next(
        (
            result for result in results
            if result.hybrid_metrics and result.hybrid_metrics.get("available")
        ),
        None,
    )
    if candidate is None:
        return
    hybrid = candidate.hybrid_metrics
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    ml_only = [
        hybrid["ml_only"]["accuracy"],
        hybrid["ml_only"]["precision"],
        hybrid["ml_only"]["recall"],
        hybrid["ml_only"]["f1"],
    ]
    ml_plus_verification = [
        hybrid["ml_plus_verification"]["accuracy"],
        hybrid["ml_plus_verification"]["precision"],
        hybrid["ml_plus_verification"]["recall"],
        hybrid["ml_plus_verification"]["f1"],
    ]
    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, ml_only, width=width, label="ML Only", color="#38bdf8")
    plt.bar(x + width / 2, ml_plus_verification, width=width, label="ML + Verification", color="#f59e0b")
    plt.xticks(x, labels)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Hybrid System Evaluation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "hybrid_vs_ml.png", dpi=200)
    plt.close()


def generate_report_plots(results: List[ModelResult], results_dir: Path) -> None:
    plots_dir = ensure_results_dirs(results_dir)
    for result in results:
        plot_confusion_matrix(result, plots_dir)
    plot_metrics_bar_chart(results, plots_dir)
    plot_inference_time(results, plots_dir)
    plot_hybrid_comparison(results, plots_dir)


def main() -> None:
    args = parse_args()
    set_seed(SEED)

    data_path = ROOT_DIR / "data" / "news.csv"
    models_dir = ROOT_DIR / "models"
    results_dir = ROOT_DIR / "results"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from {data_path}...")
    df = load_dataset(data_path)
    print(f"Loaded {len(df)} articles.")

    print("Running spaCy preprocessing...")
    df["processed_content"] = preprocess_texts(df["content"].tolist())
    df = df[df["processed_content"].str.len() > 0].reset_index(drop=True)

    x = df["processed_content"].tolist()
    raw_x = df["content"].tolist()
    y = df["label"].to_numpy()
    x_train, x_test, raw_x_train, raw_x_test, y_train, y_test = train_test_split(
        x,
        raw_x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=SEED,
    )

    if args.evaluate_only:
        saved_results = evaluate_saved_models(
            models_dir=models_dir,
            x_test=x_test,
            y_test=y_test,
            raw_test_texts=raw_x_test,
            evaluate_hybrid=args.evaluate_hybrid,
            hybrid_max_samples=args.hybrid_max_samples,
        )
        if not saved_results:
            raise RuntimeError("No saved TF-IDF model artifacts were found for evaluation.")
        save_metrics(saved_results, results_dir / "metrics.json")
        if args.evaluate_hybrid:
            save_hybrid_metrics(saved_results, results_dir / "hybrid_metrics.json")
        generate_report_plots(saved_results, results_dir)
        print_metrics_table(saved_results)
        if args.evaluate_hybrid:
            print("Saved report outputs to results/metrics.json, results/hybrid_metrics.json, and results/plots/")
        else:
            print("Saved report outputs to results/metrics.json and results/plots/")
        return

    if artifacts_ready(models_dir) and not args.force_retrain:
        print("Existing trained artifacts detected. Reusing saved models.")
        print(f"Best model metadata: {(models_dir / 'best_model_info.json').as_posix()}")
        print(f"Best model pickle: {(models_dir / 'best_model.pkl').as_posix()}")
        print("Use --force-retrain to rebuild the models from scratch or --evaluate-only for report outputs.")
        return

    lr_pipeline = build_tfidf_pipeline(
        LogisticRegression(max_iter=2000, solver="liblinear", random_state=SEED)
    )
    ensemble_pipeline = build_tfidf_pipeline(
        VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(max_iter=2000, solver="liblinear", random_state=SEED)),
                (
                    "svm",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(random_state=SEED),
                        cv=3,
                    ),
                ),
                ("nb", MultinomialNB()),
            ],
            voting="soft",
        )
    )

    results: List[ModelResult] = []

    print("Training TF-IDF + Logistic Regression...")
    lr_result = evaluate_sklearn_model(
        model_name="TF-IDF + Logistic Regression",
        model_type="tfidf_lr",
        model=lr_pipeline,
        save_path=models_dir / "tfidf_lr.pkl",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        raw_test_texts=raw_x_test,
        evaluate_hybrid=args.evaluate_hybrid,
        hybrid_max_samples=args.hybrid_max_samples,
    )
    results.append(lr_result)

    print("Training TF-IDF + Voting Ensemble...")
    ensemble_result = evaluate_sklearn_model(
        model_name="TF-IDF + Voting Ensemble",
        model_type="tfidf_ensemble",
        model=ensemble_pipeline,
        save_path=models_dir / "tfidf_ensemble.pkl",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        raw_test_texts=raw_x_test,
        evaluate_hybrid=args.evaluate_hybrid,
        hybrid_max_samples=args.hybrid_max_samples,
    )
    results.append(ensemble_result)

    print("Training DistilBERT...")
    distilbert_result = train_and_evaluate_distilbert(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        raw_test_texts=raw_x_test,
        save_dir=models_dir / "distilbert",
        force_train=args.force_distilbert,
        max_train_samples=args.max_distilbert_train_samples,
        evaluate_hybrid=args.evaluate_hybrid,
        hybrid_max_samples=args.hybrid_max_samples,
    )
    if distilbert_result is not None:
        results.append(distilbert_result)
    else:
        results.append(
            ModelResult(
                model_name="DistilBERT",
                model_type="distilbert",
                save_path="models/distilbert",
                cv_accuracy_mean=None,
                cv_accuracy_std=None,
                test_accuracy=None,
                test_precision=None,
                test_recall=None,
                test_f1=None,
                roc_auc=None,
                inference_time_ms=None,
            )
        )

    scorable_results = [result for result in results if result.test_f1 is not None]
    if not scorable_results:
        raise RuntimeError("No model results were produced.")

    best_result = max(scorable_results, key=lambda item: item.test_f1 if item.test_f1 is not None else -1)
    save_best_model_info(best_result, models_dir / "best_model_info.json")
    save_best_model_alias(best_result, models_dir / "best_model.pkl")
    save_metrics(results, results_dir / "metrics.json")
    if args.evaluate_hybrid:
        save_hybrid_metrics(results, results_dir / "hybrid_metrics.json")
    generate_report_plots(results, results_dir)

    print_metrics_table(results)
    print_comparison_table(results)
    print("\nBest Model")
    print(f"Model: {best_result.model_name}")
    print(f"Saved path: {best_result.save_path}")
    print(f"Test Accuracy: {format_metric(best_result.test_accuracy)}")
    print(f"Test F1: {format_metric(best_result.test_f1)}")
    print(f"ROC-AUC: {format_metric(best_result.roc_auc)}")
    print("Classification Report:")
    print(best_result.classification_report_text or "N/A")
    print("Confusion Matrix:")
    print(np.array(best_result.confusion_matrix_values or []))


if __name__ == "__main__":
    main()
