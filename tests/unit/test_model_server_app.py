"""Unit tests for the model-server FastAPI app (no live MLflow required)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
APP_PATH = ROOT / "docker" / "model-server" / "app.py"


def _load_app_module():
    spec = importlib.util.spec_from_file_location("model_server_app", APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["model_server_app"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def app_module(monkeypatch):
    monkeypatch.setenv("MODEL_URI", "runs:/dummy/model")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    module = _load_app_module()

    def _fake_load() -> None:
        module._model = object()
        module._model_uri = "runs:/dummy/model"
        module._load_error = None

    monkeypatch.setattr(module, "load_model", _fake_load)
    return module


def test_ready_ok_when_model_loaded(app_module):
    with TestClient(app_module.app) as client:
        response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_ready_503_when_model_missing(app_module, monkeypatch):
    def _fail_load() -> None:
        app_module._model = None
        app_module._model_uri = "runs:/dummy/model"
        app_module._load_error = "boom"

    monkeypatch.setattr(app_module, "load_model", _fail_load)
    with TestClient(app_module.app) as client:
        response = client.get("/ready")
    assert response.status_code == 503


def test_predict_pipeline_records_and_instances(app_module, monkeypatch, tmp_path):
    """Serving accepts the fitted preprocess+model pipeline, including new categories."""
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", str(tmp_path / "mlruns"))

    import mlflow
    import numpy as np
    import pandas as pd
    from mlflow.models import infer_signature

    from training_agent.preprocessing import (
        build_training_pipeline,
        prepare_feature_frame,
    )

    frame = pd.DataFrame(
        {
            "n": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "c": ["a", "b", "a", "b", "a", "b"],
        }
    )
    prepared = prepare_feature_frame(frame)
    spec = build_training_pipeline(
        "LogisticRegression",
        random_seed=0,
        hyperparams={"max_iter": 200},
        feature_frame=prepared,
    )
    y = np.array(["no", "yes", "no", "yes", "no", "yes"])
    spec.pipeline.fit(prepared, y)
    sample = prepared.iloc[:4]
    model_path = tmp_path / "served-model"
    mlflow.sklearn.save_model(
        sk_model=spec.pipeline,
        path=str(model_path),
        signature=infer_signature(sample, spec.pipeline.predict(sample)),
        input_example=sample,
        serialization_format="cloudpickle",
    )
    loaded = mlflow.pyfunc.load_model(str(model_path))

    def _load() -> None:
        app_module._model = loaded
        app_module._model_uri = "runs:/dummy/model"
        app_module._load_error = None

    monkeypatch.setattr(app_module, "load_model", _load)
    with TestClient(app_module.app) as client:
        by_records = client.post(
            "/predict",
            json={"records": [{"n": 1.0, "c": "never-seen"}, {"n": None, "c": "a"}]},
        )
        by_instances = client.post(
            "/predict",
            json={"instances": [[1.0, "never-seen"], [None, "a"]]},
        )
    assert by_records.status_code == 200, by_records.text
    assert by_instances.status_code == 200, by_instances.text
    assert by_records.json()["predictions"] == by_instances.json()["predictions"]
    assert by_records.json()["model_uri"] == "runs:/dummy/model"


def test_coerce_keeps_integral_columns_as_int64(app_module):
    import numpy as np
    import pandas as pd

    frame = pd.DataFrame(
        {
            "age": [40, 41],
            "income": [40.0, 50.0],
            "score": [1.5, 2.0],
            "missing": [1.0, None],
            "infinite": [1.0, np.inf],
        }
    )
    result = app_module._coerce_predict_frame(frame)
    assert str(result["age"].dtype) == "int64"
    assert str(result["income"].dtype) == "int64"
    assert result["score"].dtype.kind == "f"
    assert result["missing"].dtype.kind == "f"
    assert result["infinite"].isna().iloc[1]


def test_predict_validation_requires_one_payload(app_module, monkeypatch):
    class _Model:
        def predict(self, data):
            return [1, 0]

    def _load() -> None:
        app_module._model = _Model()
        app_module._model_uri = "runs:/dummy/model"
        app_module._load_error = None

    monkeypatch.setattr(app_module, "load_model", _load)
    with TestClient(app_module.app) as client:
        bad = client.post("/predict", json={})
        assert bad.status_code == 422
        ok = client.post(
            "/predict",
            json={"instances": [[1.0, 2.0], [3.0, 4.0]]},
        )
    assert ok.status_code == 200
    assert ok.json()["predictions"] == [1, 0]
