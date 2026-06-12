"""Benchmark CNN/RNN/LSTM + sklearn baselines; save best model for inference."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

import config
from src.data.generator import load_or_generate
from src.data.preprocess import (
    build_preprocessor,
    fit_transform_features,
    reshape_for_sequence_models,
)
from src.models.baselines import logistic_regression_pipeline, random_forest_pipeline

NN_BUILDERS = {
    "cnn_1d": "build_cnn_model",
    "rnn": "build_rnn_model",
    "lstm": "build_lstm_model",
}


@dataclass
class ModelResult:
    name: str
    accuracy: float
    precision_delayed: float
    recall_delayed: float
    f1_delayed: float
    estimator: Any
    preprocessor: Any | None = None
    model_type: str = "sklearn"


def _delayed_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float, float]:
    return (
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred, pos_label=config.DELAYED_CLASS, zero_division=0),
        recall_score(y_true, y_pred, pos_label=config.DELAYED_CLASS, zero_division=0),
        f1_score(y_true, y_pred, pos_label=config.DELAYED_CLASS, zero_division=0),
    )


def _best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.2, 0.8, 25):
        preds = (probs >= t).astype(int)
        f1 = f1_score(y_true, preds, pos_label=config.DELAYED_CLASS, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def _evaluate_sklearn(name: str, pipeline, X_train, X_val, y_train, y_val) -> ModelResult:
    pipeline.fit(X_train, y_train)
    probs = pipeline.predict_proba(X_val)[:, config.DELAYED_CLASS]
    threshold = _best_threshold(y_val, probs)
    y_pred = (probs >= threshold).astype(int)
    acc, prec, rec, f1 = _delayed_class_metrics(y_val, y_pred)
    result = ModelResult(name, acc, prec, rec, f1, pipeline, model_type="sklearn")
    result.estimator.threshold_ = threshold
    return result


def _get_nn_builder(name: str):
    from src.models import architectures

    return getattr(architectures, NN_BUILDERS[name])


def _evaluate_keras(
    name: str,
    builder,
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    preprocessor,
    epochs: int,
) -> ModelResult:
    from tensorflow import keras

    X_train_seq = reshape_for_sequence_models(X_train)
    X_val_seq = reshape_for_sequence_models(X_val)

    model = builder(X_train.shape[1])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    ]
    model.fit(
        X_train_seq,
        y_train,
        validation_data=(X_val_seq, y_val),
        epochs=epochs,
        batch_size=config.NN_BATCH_SIZE,
        verbose=0,
        callbacks=callbacks,
    )

    probs = model.predict(X_val_seq, verbose=0).ravel()
    y_pred = (probs >= 0.5).astype(int)
    acc, prec, rec, f1 = _delayed_class_metrics(y_val, y_pred)
    return ModelResult(name, acc, prec, rec, f1, model, preprocessor, model_type="keras")


def _feature_importance_top3(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    preprocessor,
) -> list[dict[str, float]]:
    X_arr = preprocessor.transform(X_train)
    names = preprocessor.get_feature_names_out()
    rf = RandomForestClassifier(
        n_estimators=80,
        max_depth=10,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_arr, y_train)
    importances = rf.feature_importances_
    top_idx = np.argsort(importances)[::-1][:3]
    return [{"feature": str(names[i]), "importance": round(float(importances[i]), 4)} for i in top_idx]


def train_and_benchmark(records: int, quick: bool, epochs: int, neural: bool, refresh_data: bool) -> dict:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_or_generate(records, refresh=refresh_data)
    X = df[config.FEATURE_COLS]
    y = df["delayed"].to_numpy()

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
    val_ratio = config.VAL_SIZE / (1 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=config.RANDOM_STATE
    )

    results: list[ModelResult] = []

    # Classical baselines — SMOTE inside pipeline (training data only).
    results.append(_evaluate_sklearn("logistic_regression", logistic_regression_pipeline(), X_train, X_val, y_train, y_val))
    if not quick:
        results.append(_evaluate_sklearn("random_forest", random_forest_pipeline(), X_train, X_val, y_train, y_val))

    preprocessor = None
    if neural:
        # Neural benchmark — SMOTE on train fold only, then reshape for sequence models.
        X_train_nn, y_train_nn, preprocessor = fit_transform_features(
            X_train, X_val, y_train, apply_smote=True
        )
        X_val_nn = preprocessor.transform(X_val).astype(np.float32)

        nn_names = ["lstm"] if quick else ["cnn_1d", "rnn", "lstm"]
        for name in nn_names:
            results.append(
                _evaluate_keras(
                    name,
                    _get_nn_builder(name),
                    X_train_nn,
                    X_val_nn,
                    y_train_nn,
                    y_val,
                    preprocessor,
                    epochs,
                )
            )

    best = max(results, key=lambda r: (r.f1_delayed, r.recall_delayed, r.accuracy))
    print(f"\nSelected model: {best.name} (F1 delayed={best.f1_delayed:.4f}, recall={best.recall_delayed:.4f})")

    # Retrain winner on train+val for deployment metrics.
    X_fit = pd.concat([X_train, X_val], ignore_index=True)
    y_fit = np.concatenate([y_train, y_val])

    if best.model_type == "sklearn":
        best.estimator.fit(X_fit, y_fit)
        threshold = getattr(best.estimator, "threshold_", 0.5)
        test_probs = best.estimator.predict_proba(X_test)[:, config.DELAYED_CLASS]
        y_test_pred = (test_probs >= threshold).astype(int)
        deploy_estimator = best.estimator
        deploy_preprocessor = None
    else:
        X_fit_nn, y_fit_nn, preprocessor = fit_transform_features(X_fit, X_test, y_fit, apply_smote=True)
        X_test_nn = preprocessor.transform(X_test).astype(np.float32)
        builder = _get_nn_builder(best.name)
        deploy_estimator = builder(X_fit_nn.shape[1])
        deploy_estimator.fit(
            reshape_for_sequence_models(X_fit_nn),
            y_fit_nn,
            epochs=epochs,
            batch_size=config.NN_BATCH_SIZE,
            verbose=0,
        )
        y_test_pred = (deploy_estimator.predict(reshape_for_sequence_models(X_test_nn), verbose=0).ravel() >= 0.5).astype(int)
        deploy_preprocessor = preprocessor

    test_acc, test_prec, test_rec, test_f1 = _delayed_class_metrics(y_test, y_test_pred)
    always_on_time_acc = float((y_test == 0).mean())

    importance_preprocessor = deploy_preprocessor or build_preprocessor()
    if deploy_preprocessor is None:
        importance_preprocessor.fit(X_fit)
    top_features = _feature_importance_top3(X_fit, y_fit, importance_preprocessor)

    metrics = {
        "project": "Airline Delay Prediction",
        "n_records_after_cleaning": int(len(df)),
        "delayed_rate": round(float(y.mean()), 4),
        "selection_criterion": "F1 on delayed class (tie-break: recall, then accuracy)",
        "selected_model": best.name,
        "validation": {
            "accuracy": round(best.accuracy, 4),
            "precision_delayed": round(best.precision_delayed, 4),
            "recall_delayed": round(best.recall_delayed, 4),
            "f1_delayed": round(best.f1_delayed, 4),
        },
        "test": {
            "accuracy": round(test_acc, 4),
            "precision_delayed": round(test_prec, 4),
            "recall_delayed": round(test_rec, 4),
            "f1_delayed": round(test_f1, 4),
            "always_on_time_baseline_accuracy": round(always_on_time_acc, 4),
        },
        "benchmark": [
            {
                "model": r.name,
                "accuracy": round(r.accuracy, 4),
                "precision_delayed": round(r.precision_delayed, 4),
                "recall_delayed": round(r.recall_delayed, 4),
                "f1_delayed": round(r.f1_delayed, 4),
            }
            for r in results
        ],
        "top_features": top_features,
        "smote": "Applied inside training folds only (never on validation/test)",
        "deployment": "hybrid-cloud: train in cloud/batch; inference via FastAPI JSON endpoint",
    }

    if best.model_type == "keras":
        deploy_estimator.save(config.MODEL_PATH)
        joblib.dump(deploy_preprocessor, config.PIPELINE_PATH)
    else:
        if config.MODEL_PATH.exists():
            config.MODEL_PATH.unlink()
        joblib.dump(deploy_estimator, config.PIPELINE_PATH)

    meta = {
        "model_name": best.name,
        "model_type": best.model_type,
        "feature_cols": config.FEATURE_COLS,
        "threshold": getattr(best.estimator, "threshold_", 0.5) if best.model_type == "sklearn" else 0.5,
        "metrics": metrics,
    }
    joblib.dump(meta, config.META_PATH)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))
    print(f"\nArtifacts saved to {config.ARTIFACTS_DIR}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train airline delay benchmark")
    parser.add_argument("--records", type=int, default=80_000, help="Rows to use (539383 for full resume number)")
    parser.add_argument("--quick", action="store_true", help="Sklearn + LSTM only when --neural is set")
    parser.add_argument("--neural", action="store_true", help="Include CNN/RNN/LSTM benchmark (slower; needs TensorFlow)")
    parser.add_argument("--epochs", type=int, default=config.NN_EPOCHS)
    parser.add_argument("--refresh-data", action="store_true", help="Regenerate synthetic flight parquet")
    args = parser.parse_args()
    train_and_benchmark(args.records, args.quick, args.epochs, args.neural, args.refresh_data)


if __name__ == "__main__":
    main()
