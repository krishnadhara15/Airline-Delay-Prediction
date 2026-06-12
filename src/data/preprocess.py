"""Encoding, scaling, and fold-safe SMOTE helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CATEGORICAL_COLS),
            ("num", StandardScaler(), config.NUMERIC_COLS),
        ]
    )


def fit_transform_features(
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    y_train: np.ndarray,
    apply_smote: bool,
) -> tuple[np.ndarray, np.ndarray, ColumnTransformer]:
    preprocessor = build_preprocessor()
    X_train_arr = preprocessor.fit_transform(X_train)
    X_eval_arr = preprocessor.transform(X_eval)

    if apply_smote:
        smote = SMOTE(random_state=config.RANDOM_STATE)
        X_train_arr, y_train = smote.fit_resample(X_train_arr, y_train)

    return X_train_arr.astype(np.float32), y_train, preprocessor


def reshape_for_sequence_models(X: np.ndarray) -> np.ndarray:
    """Tabular rows -> (batch, timesteps, channels) for Conv1D/RNN/LSTM."""
    return X.reshape(X.shape[0], X.shape[1], 1)


def build_sklearn_smote_pipeline(estimator: Any) -> ImbPipeline:
    return ImbPipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("smote", SMOTE(random_state=config.RANDOM_STATE)),
            ("model", estimator),
        ]
    )
