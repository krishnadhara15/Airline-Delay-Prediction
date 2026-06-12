"""Classical sklearn baselines for the architecture benchmark."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import config
from src.data.preprocess import build_sklearn_smote_pipeline


def logistic_regression_pipeline():
    return build_sklearn_smote_pipeline(
        LogisticRegression(max_iter=300, class_weight=None, random_state=config.RANDOM_STATE)
    )


def random_forest_pipeline():
    return build_sklearn_smote_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=10,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    )
