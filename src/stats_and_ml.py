from typing import TypedDict

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier

def bootstrap_ci(data, statistic, n_bootstrap = 1000, confidence_level = 0.95):
    estimates = []

    data = np.asarray(data)

    for i in range(n_bootstrap):
        sample = np.random.choice(data, size=len(data), replace = True)

        estimates.append(statistic(sample))

    alpha = 1 - confidence_level
    ordered = np.sort(estimates)
    lower = np.percentile(ordered, alpha / 2 * 100)
    upper = np.percentile(ordered, (1 - alpha / 2) * 100)

    return lower, upper

class MLPipelineResult(TypedDict):
    metrics: pd.DataFrame
    models: dict[str, Pipeline]
    feature_importances: pd.DataFrame


def run_ml_pipeline(
    data: pd.DataFrame,
    target_column: str = "diabetes_risk",
    group_column: str = "patient_id",
    test_size: float = 0.3,
    random_state: int = 42,
) -> MLPipelineResult:
    """Train and evaluate baseline and classification models with a group holdout."""
    required_columns = {target_column, group_column}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    if data[target_column].isna().any():
        raise ValueError(f"{target_column!r} contains missing values.")
    if data[group_column].isna().any():
        raise ValueError(f"{group_column!r} contains missing values.")
    if data[group_column].nunique() < 2:
        raise ValueError(f"{group_column!r} must contain at least two distinct groups.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    excluded_columns = {
        target_column,
        group_column,
        "patient_id",
        "fasting_blood_sugar",
        "hba1c_level",
    }
    feature_columns = [column for column in data.columns if column not in excluded_columns]
    if not feature_columns:
        raise ValueError("No predictor columns remain after excluding target and leakage columns.")

    X = data[feature_columns]
    y = data[target_column]
    groups = data[group_column]
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical_pipeline, make_column_selector(dtype_exclude=np.number)),
        ]
    )
    split = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_indices, test_indices = next(split.split(X, y, groups))
    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]

    estimators = {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
    }
    models: dict[str, Pipeline] = {}
    scores = []
    for name, estimator in estimators.items():
        model = Pipeline(
            [
                ("preprocessor", clone(preprocessor)),
                ("classifier", estimator),
            ]
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        scores.append(
            {
                "model": name,
                "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
            }
        )
        models[name] = model

    importance = permutation_importance(
        models["Random Forest"],
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=5,
        random_state=random_state,
        n_jobs=-1,
    )
    feature_importances = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, ignore_index=True)

    return {
        "metrics": pd.DataFrame(scores),
        "models": models,
        "feature_importances": feature_importances,
    }

# Bootstrap reference
# How to Calculate Bootstrap Confidence Intervals For Machine Learning Results in Python; Jason Brownlee; 14/08/2020; https://machinelearningmastery.com/calculate-bootstrap-confidence-intervals-machine-learning-results-python/

# ML references
# Scikit-learn Pipeline: https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
# Scikit-learn ColumnTransformer: https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html
# Scikit-learn compose guide: https://scikit-learn.org/stable/modules/compose.html
# Scikit-learn GroupShuffleSplit: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html
# Scikit-learn permutation importance: https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html
# Scikit-learn f1_score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
