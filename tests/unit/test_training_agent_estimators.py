"""Unit tests for Training Agent estimators and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from training_agent.errors import TrainingValidationError
from training_agent.estimators import (
    build_estimator,
    compute_metrics,
    resolve_model_type,
    stringify_params,
)


def test_resolve_model_type_defaults():
    assert resolve_model_type("classification", None) == "RandomForestClassifier"
    assert resolve_model_type("regression", None) == "RandomForestRegressor"


def test_resolve_model_type_rejects_mismatch():
    with pytest.raises(TrainingValidationError, match="not supported"):
        resolve_model_type("classification", "LinearRegression")
    with pytest.raises(TrainingValidationError, match="not supported"):
        resolve_model_type("regression", "LogisticRegression")


def test_build_random_forest_and_logistic():
    rf = build_estimator(
        "RandomForestClassifier",
        random_seed=42,
        hyperparams={"n_estimators": 10},
    )
    assert type(rf).__name__ == "RandomForestClassifier"
    lr = build_estimator(
        "LogisticRegression",
        random_seed=7,
        hyperparams={"max_iter": 200},
    )
    assert type(lr).__name__ == "LogisticRegression"


def test_build_regression_estimators():
    rfr = build_estimator(
        "RandomForestRegressor",
        random_seed=1,
        hyperparams={"n_estimators": 8},
    )
    assert type(rfr).__name__ == "RandomForestRegressor"
    lin = build_estimator("LinearRegression", random_seed=1, hyperparams={})
    assert type(lin).__name__ == "LinearRegression"


def test_classification_metrics_and_reproducibility():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 3))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)

    model_a = build_estimator(
        "RandomForestClassifier",
        random_seed=42,
        hyperparams={"n_estimators": 20, "max_depth": 3},
    )
    model_b = build_estimator(
        "RandomForestClassifier",
        random_seed=42,
        hyperparams={"n_estimators": 20, "max_depth": 3},
    )
    model_a.fit(x, y)
    model_b.fit(x, y)
    pred_a = model_a.predict(x)
    pred_b = model_b.predict(x)
    assert np.array_equal(pred_a, pred_b)

    metrics = compute_metrics("classification", y, pred_a)
    assert set(metrics) >= {"accuracy", "precision", "recall", "f1"}
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_regression_metrics():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 2))
    y = x[:, 0] * 2.0 + 0.1
    model = build_estimator(
        "LinearRegression",
        random_seed=0,
        hyperparams={},
    )
    model.fit(x, y)
    pred = model.predict(x)
    metrics = compute_metrics("regression", y, pred)
    assert set(metrics) >= {"rmse", "mae", "r2", "mse"}
    assert metrics["rmse"] >= 0.0


def test_stringify_params():
    assert stringify_params({"n_estimators": 50, "flag": True}) == {
        "n_estimators": "50",
        "flag": "True",
    }
