"""Unit tests for Training Agent orchestration (mocked I/O / MLflow)."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
import pytest

from contracts import TrainingResult, json_ready
from contracts.common import AgentError, ColumnSchema, DatasetSchema
from contracts.training import TrainingRequest
from datasets.models import Dataset
from training_agent.service import train_model

SOURCE_ID = str(uuid4())
PROCESSED_ID = str(uuid4())
CHECKSUM = "a" * 64
SOURCE_CHECKSUM = "b" * 64
TRANSFORM = "c" * 64
PIPELINE = str(uuid4())
REQUEST_ID = str(uuid4())
RUN_ID = "runtrain001abc"
EXPERIMENT_ID = "77"


def _schema() -> DatasetSchema:
    return DatasetSchema(
        columns=[
            ColumnSchema(name="age", dtype="float", nullable=False),
            ColumnSchema(name="income", dtype="float", nullable=True),
            ColumnSchema(name="churn", dtype="int", nullable=False),
        ],
        row_count=40,
    )


def _regression_schema() -> DatasetSchema:
    return DatasetSchema(
        columns=[
            ColumnSchema(name="x1", dtype="float", nullable=False),
            ColumnSchema(name="x2", dtype="float", nullable=False),
            ColumnSchema(name="y", dtype="float", nullable=False),
        ],
        row_count=40,
    )


def _clf_frame(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    age = rng.normal(40, 10, size=n)
    income = rng.normal(50, 15, size=n)
    churn = (age + income > 90).astype(int)
    return pd.DataFrame({"age": age, "income": income, "churn": churn})


def _reg_frame(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2.0 * x1 - 0.5 * x2 + 0.01
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _processed(dataset_id: str = PROCESSED_ID) -> Dataset:
    return Dataset(
        id=UUID(dataset_id),
        name="processed",
        format="csv",
        bucket="mlops",
        object_key="datasets/p/out.csv",
        original_filename="out.csv",
        content_type="text/csv",
        size_bytes=200,
        checksum_sha256=CHECKSUM,
        status="ready",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )


def _clf_request(**overrides) -> TrainingRequest:
    values = {
        "pipeline_run_id": PIPELINE,
        "request_id": REQUEST_ID,
        "processed_dataset_id": PROCESSED_ID,
        "dataset_checksum_sha256": CHECKSUM,
        "dataset_schema": _schema(),
        "source_dataset_id": SOURCE_ID,
        "transform_hash": TRANSFORM,
        "task_type": "classification",
        "target_column": "churn",
        "model_type": "LogisticRegression",
        "random_seed": 42,
        "hyperparams": {"max_iter": 200},
        "experiment_name": "unit-training",
        "register_candidate": False,
    }
    values.update(overrides)
    return TrainingRequest(**values)


def _reg_request(**overrides) -> TrainingRequest:
    values = {
        "pipeline_run_id": PIPELINE,
        "request_id": REQUEST_ID,
        "processed_dataset_id": PROCESSED_ID,
        "dataset_checksum_sha256": CHECKSUM,
        "dataset_schema": _regression_schema(),
        "source_dataset_id": SOURCE_ID,
        "transform_hash": TRANSFORM,
        "task_type": "regression",
        "target_column": "y",
        "model_type": "LinearRegression",
        "random_seed": 7,
        "experiment_name": "unit-training-reg",
    }
    values.update(overrides)
    return TrainingRequest(**values)


def _patch_success_stack(
    *,
    frame: pd.DataFrame,
    register_side_effect=None,
    register_return=None,
):
    """Common patches for a successful train path."""
    source = Dataset(
        id=UUID(SOURCE_ID),
        name="source",
        format="csv",
        bucket="mlops",
        object_key="datasets/s/raw.csv",
        original_filename="raw.csv",
        content_type="text/csv",
        size_bytes=100,
        checksum_sha256=SOURCE_CHECKSUM,
        status="ready",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    processed = _processed()

    def fake_get(dataset_id, **kwargs):
        if str(dataset_id) == SOURCE_ID:
            return source
        return processed

    model_uri = f"runs:/{RUN_ID}/model"
    patches = [
        patch(
            "training_agent.service.resolve_source_checksum",
            return_value=SOURCE_CHECKSUM,
        ),
        patch(
            "training_agent.service.fetch_and_verify_processed_dataset",
            return_value=processed,
        ),
        patch(
            "training_agent.service.download_processed_frame",
            return_value=frame,
        ),
        patch(
            "training_agent.service.create_training_run",
            return_value=(EXPERIMENT_ID, RUN_ID),
        ),
        patch("training_agent.service.log_training_metadata"),
        patch(
            "training_agent.service.save_and_log_sklearn_model",
            return_value=model_uri,
        ),
        patch("training_agent.service.reload_and_check_predictions"),
        patch("training_agent.service.finish_run"),
    ]
    if register_side_effect is not None or register_return is not None:
        if register_return is not None:
            patches.append(
                patch(
                    "training_agent.service.try_register_candidate",
                    return_value=register_return,
                )
            )
        else:
            patches.append(
                patch(
                    "training_agent.service.try_register_candidate",
                    side_effect=register_side_effect,
                )
            )
    return patches


def test_train_classification_success_contract():
    request = _clf_request()
    patches = _patch_success_stack(frame=_clf_frame())
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[
        5
    ], patches[6], patches[7]:
        result = train_model(request)

    assert isinstance(result, TrainingResult)
    assert result.status == "SUCCEEDED"
    assert result.run_id == RUN_ID
    assert result.model_uri == f"runs:/{RUN_ID}/model"
    assert result.task_type == "classification"
    assert result.model_type == "LogisticRegression"
    assert result.random_seed == 42
    assert result.processed_dataset_id == PROCESSED_ID
    assert result.dataset_checksum_sha256 == CHECKSUM
    assert result.lineage is not None
    assert result.registry_outcome == "SKIPPED"
    assert "accuracy" in result.metrics
    assert result.params["random_seed"] == "42"
    # Contract round-trip
    restored = TrainingResult.model_validate(json_ready(result))
    assert restored.run_id == result.run_id


def test_train_regression_success():
    request = _reg_request()
    patches = _patch_success_stack(frame=_reg_frame())
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[
        5
    ], patches[6], patches[7]:
        result = train_model(request)

    assert result.status == "SUCCEEDED"
    assert result.task_type == "regression"
    assert result.model_type == "LinearRegression"
    assert "rmse" in result.metrics
    assert "r2" in result.metrics


def _mixed_frame(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    age = rng.normal(40, 10, size=n)
    age[0] = np.nan
    city = rng.choice(["paris", "lyon", "nice"], size=n).astype(object)
    city[1] = None
    label = np.where(rng.normal(size=n) > 0, "yes", "no")
    return pd.DataFrame({"age": age, "city": city, "label": label})


def _mixed_request(**overrides) -> TrainingRequest:
    schema = DatasetSchema(
        columns=[
            ColumnSchema(name="age", dtype="float", nullable=True),
            ColumnSchema(name="city", dtype="string", nullable=True),
            ColumnSchema(name="label", dtype="string", nullable=False),
        ],
        row_count=40,
    )
    return _clf_request(
        dataset_schema=schema,
        target_column="label",
        model_type="LogisticRegression",
        **overrides,
    )


def test_train_mixed_features_missing_values_and_string_labels():
    frame = _mixed_frame()
    request = _mixed_request()
    captured: dict[str, object] = {}

    def _capture(run_id, model, **kwargs):
        captured["model"] = model
        return f"runs:/{run_id}/model"

    patches = _patch_success_stack(frame=frame)
    patches[5] = patch(
        "training_agent.service.save_and_log_sklearn_model",
        side_effect=_capture,
    )
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[
        5
    ], patches[6], patches[7]:
        result = train_model(request)

    assert result.status == "SUCCEEDED", result.error
    assert result.params["preprocessing"] == "column_transformer"
    assert result.params["numeric_feature_count"] == "1"
    assert result.params["categorical_feature_count"] == "1"
    assert result.params["scale_numeric_features"] == "True"
    assert result.params["positive_label"] == "yes"
    assert "label" not in result.feature_columns
    model = captured["model"]
    preprocess = model.named_steps["preprocess"]
    numeric = preprocess.named_transformers_["num"]
    categorical = preprocess.named_transformers_["cat"]
    assert numeric.named_steps["imputer"].strategy == "median"
    assert "scaler" in numeric.named_steps
    encoder = categorical.named_steps["encoder"]
    assert encoder.handle_unknown == "ignore"
    assert set(encoder.categories_[0]) <= {"paris", "lyon", "nice"}


def test_train_mixed_reproducible_with_fixed_seed():
    frame = _mixed_frame()

    def run_once(seed: int) -> dict[str, float]:
        request = _mixed_request(request_id=str(uuid4()), random_seed=seed)
        patches = _patch_success_stack(frame=frame.copy())
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[
            5
        ], patches[6], patches[7]:
            result = train_model(request)
        assert result.status == "SUCCEEDED", result.error
        return result.metrics

    assert run_once(11) == run_once(11)


def test_train_reproducibility_same_seed_same_metrics():
    request_a = _clf_request(request_id=str(uuid4()), random_seed=42)
    request_b = _clf_request(request_id=str(uuid4()), random_seed=42)
    frame = _clf_frame()

    def run_once(req: TrainingRequest) -> TrainingResult:
        patches = _patch_success_stack(frame=frame.copy())
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[
            5
        ], patches[6], patches[7]:
            return train_model(req)

    result_a = run_once(request_a)
    result_b = run_once(request_b)
    assert result_a.status == "SUCCEEDED"
    assert result_b.status == "SUCCEEDED"
    assert result_a.metrics == result_b.metrics


def test_missing_lineage_fields_fail():
    request = _clf_request(source_dataset_id=None, transform_hash=None)
    result = train_model(request)
    assert result.status == "FAILED"
    assert result.error is not None
    assert result.error.code == "VALIDATION_ERROR"
    assert result.registry_outcome == "SKIPPED"


def test_dataset_error_is_failed():
    request = _clf_request()
    with (
        patch(
            "training_agent.service.resolve_source_checksum",
            return_value=SOURCE_CHECKSUM,
        ),
        patch(
            "training_agent.service.fetch_and_verify_processed_dataset",
            side_effect=__import__(
                "training_agent.errors", fromlist=["TrainingDatasetError"]
            ).TrainingDatasetError("checksum bad"),
        ),
    ):
        result = train_model(request)
    assert result.status == "FAILED"
    assert result.error.code == "DATASET_ERROR"


def test_optional_registration_success():
    request = _clf_request(
        register_candidate=True,
        registered_model_name="demo_model",
    )
    patches = _patch_success_stack(
        frame=_clf_frame(),
        register_return=(
            "REGISTERED",
            "demo_model",
            "1",
            "candidate",
            None,
        ),
    )
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[
        5
    ], patches[6], patches[7], patches[8]:
        result = train_model(request)

    assert result.status == "SUCCEEDED"
    assert result.registry_outcome == "REGISTERED"
    assert result.registered_model_name == "demo_model"
    assert result.model_version == "1"
    assert result.candidate_alias == "candidate"
    assert result.registry_error is None


def test_registry_failure_keeps_training_succeeded():
    request = _clf_request(
        register_candidate=True,
        registered_model_name="demo_model",
    )
    patches = _patch_success_stack(
        frame=_clf_frame(),
        register_return=(
            "FAILED",
            None,
            None,
            None,
            AgentError(
                code="REGISTRY_FAILED",
                message="Registry down.",
                retryable=True,
            ),
        ),
    )
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[
        5
    ], patches[6], patches[7], patches[8]:
        result = train_model(request)

    assert result.status == "SUCCEEDED"
    assert result.model_uri is not None
    assert result.registry_outcome == "FAILED"
    assert result.registry_error is not None
    assert result.registry_error.code == "REGISTRY_FAILED"
    assert result.error is None


def test_example_json_validates_against_contract():
    from pathlib import Path

    example = (
        Path(__file__).resolve().parents[2]
        / "training_agent"
        / "examples"
        / "training_result_succeeded.json"
    )
    payload = example.read_text(encoding="utf-8")
    import json

    result = TrainingResult.model_validate(json.loads(payload))
    assert result.status == "SUCCEEDED"
    assert result.candidate_alias is None
    assert result.registry_outcome == "SKIPPED"


def test_try_register_candidate_never_sets_champion():
    from training_agent.mlflow_logging import try_register_candidate

    version = SimpleNamespace(version="3")
    with (
        patch(
            "training_agent.mlflow_logging.register_logged_model",
            return_value=version,
        ) as reg,
        patch("training_agent.mlflow_logging.set_model_alias") as alias,
    ):
        outcome, name, ver, cand, err = try_register_candidate(
            RUN_ID,
            model_uri=f"runs:/{RUN_ID}/model",
            registered_model_name="m",
        )
    assert outcome == "REGISTERED"
    assert cand == "candidate"
    assert err is None
    alias.assert_called_once()
    assert alias.call_args.args[1] == "candidate"
    assert alias.call_args.args[1] not in {"champion", "production"}
    reg.assert_called_once()
