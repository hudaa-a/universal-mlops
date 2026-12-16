"""Training preprocessing, label metrics, leakage, and MLflow reload."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from training_agent.estimators import compute_metrics, select_binary_pos_label
from training_agent.preprocessing import (
    build_training_pipeline,
    prepare_feature_frame,
)


def _fit_classifier(frame: pd.DataFrame, y: np.ndarray):
    prepared = prepare_feature_frame(frame)
    spec = build_training_pipeline(
        "LogisticRegression",
        random_seed=0,
        hyperparams={"max_iter": 300},
        feature_frame=prepared,
    )
    spec.pipeline.fit(prepared, y)
    return spec


def test_binary_string_and_bm_labels_use_the_positive_class():
    yes_no_true = np.array(["no", "yes", "yes", "no"])
    yes_no_pred = np.array(["no", "yes", "no", "no"])
    assert select_binary_pos_label(yes_no_true) == "yes"
    yes_metrics = compute_metrics("classification", yes_no_true, yes_no_pred)
    assert yes_metrics["precision"] == pytest.approx(1.0)
    assert yes_metrics["recall"] == pytest.approx(0.5)

    bm_true = np.array(["B", "M", "M", "B"])
    bm_pred = np.array(["B", "M", "B", "B"])
    assert select_binary_pos_label(bm_true) == "M"
    assert compute_metrics("classification", bm_true, bm_pred)["precision"] == (
        pytest.approx(1.0)
    )
    assert select_binary_pos_label(np.array([0, 1, 0, 1])) == 1
    assert select_binary_pos_label(np.array([2, 3, 2])) == 3


def test_multiclass_string_labels():
    y_true = np.array(["setosa", "versicolor", "virginica", "setosa"])
    y_pred = np.array(["setosa", "versicolor", "setosa", "setosa"])
    metrics = compute_metrics("classification", y_true, y_pred)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1"}


def test_numeric_regression_pipeline_scales_and_forest_does_not():
    frame = prepare_feature_frame(pd.DataFrame({"n": [1.0, 2.0, 3.0, 4.0]}))
    y = np.array([1.0, 2.0, 3.0, 4.0])
    linear = build_training_pipeline(
        "LinearRegression",
        random_seed=0,
        hyperparams={},
        feature_frame=frame,
    )
    forest = build_training_pipeline(
        "RandomForestRegressor",
        random_seed=0,
        hyperparams={"n_estimators": 4, "max_depth": 2},
        feature_frame=frame,
    )
    assert linear.scale_numeric is True
    assert forest.scale_numeric is False
    linear.pipeline.fit(frame, y)
    forest.pipeline.fit(frame, y)
    numeric = linear.pipeline.named_steps["preprocess"].named_transformers_["num"]
    tree_numeric = forest.pipeline.named_steps["preprocess"].named_transformers_["num"]
    assert "scaler" in numeric.named_steps
    assert "scaler" not in tree_numeric.named_steps
    assert linear.pipeline.predict(frame).shape == (4,)


def test_preprocessing_is_fit_on_training_rows_only_and_accepts_unseen_categories():
    train = pd.DataFrame(
        {"n": [1.0, 2.0, None], "c": ["a", "a", "b"]}
    )
    test = pd.DataFrame({"n": [1000.0, None], "c": ["z", None]})
    spec = _fit_classifier(train, np.array(["no", "yes", "no"]))
    imputer = (
        spec.pipeline.named_steps["preprocess"]
        .named_transformers_["num"]
        .named_steps["imputer"]
    )
    encoder = (
        spec.pipeline.named_steps["preprocess"]
        .named_transformers_["cat"]
        .named_steps["encoder"]
    )
    # Median of the training values 1 and 2. The test value 1000 is not used.
    assert imputer.statistics_[0] == pytest.approx(1.5)
    assert list(encoder.categories_[0]) == ["a", "b"]
    assert "label" not in spec.numeric_columns
    predictions = spec.pipeline.predict(prepare_feature_frame(test))
    assert len(predictions) == 2
    assert set(predictions).issubset({"yes", "no"})


def test_same_seed_same_predictions_on_mixed_data():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "age": rng.normal(size=30),
            "city": rng.choice(["a", "b", "c"], size=30),
        }
    )
    y = rng.choice(["yes", "no"], size=30)
    prepared = prepare_feature_frame(frame)

    def predict() -> np.ndarray:
        spec = build_training_pipeline(
            "RandomForestClassifier",
            random_seed=42,
            hyperparams={"n_estimators": 8, "max_depth": 3},
            feature_frame=prepared,
        )
        spec.pipeline.fit(prepared, y)
        return spec.pipeline.predict(prepared)

    assert np.array_equal(predict(), predict())


def test_mlflow_saves_and_reloads_the_fitted_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", str(tmp_path / "mlruns"))
    train = pd.DataFrame(
        {
            "n": [0.0, 1.0, 2.0, 3.0, None, 5.0],
            "c": ["a", "b", "a", None, "b", "a"],
        }
    )
    y = np.array(["no", "yes", "no", "yes", "no", "yes"])
    spec = _fit_classifier(train, y)
    sample = prepare_feature_frame(train).iloc[:4]
    sample_pred = spec.pipeline.predict(sample)

    import mlflow
    from mlflow.models import infer_signature

    model_path = tmp_path / "model"
    mlflow.sklearn.save_model(
        sk_model=spec.pipeline,
        path=str(model_path),
        signature=infer_signature(sample, sample_pred),
        input_example=sample,
        serialization_format="cloudpickle",
    )
    loaded = mlflow.sklearn.load_model(str(model_path))
    prepared = prepare_feature_frame(train)
    assert np.array_equal(loaded.predict(prepared), spec.pipeline.predict(prepared))

    pyfunc = mlflow.pyfunc.load_model(str(model_path))
    unseen = prepare_feature_frame(pd.DataFrame({"n": [1.5], "c": ["never-seen"]}))
    reloaded = pyfunc.predict(unseen)
    assert len(np.asarray(reloaded)) == 1
    assert np.asarray(reloaded).reshape(-1)[0] in {"yes", "no"}

    missing = prepare_feature_frame(pd.DataFrame({"n": [None], "c": [None]}))
    filled = pyfunc.predict(missing)
    assert len(np.asarray(filled)) == 1
