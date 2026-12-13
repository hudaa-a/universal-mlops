"""E2E demo: train a real sklearn model and log it to the local MLflow server.

Separate from production packages (tracking/, model_artifacts/, api/).
Does not register the model in the Model Registry.

Usage (venv activated, MLflow up)::

    python scripts/e2e_log_sklearn_model.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000").strip()
ARTIFACT_PATH = "model"
RANDOM_STATE = 42
TEST_SIZE = 0.25
N_ESTIMATORS = 50
MAX_DEPTH = 5


def main() -> int:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    experiment_name = f"e2e_model_registry_{stamp}"
    run_name = f"e2e_rf_breast_cancer_{stamp}"

    print(f"tracking_uri={TRACKING_URI}")
    print(f"experiment_name={experiment_name}")
    print(f"run_name={run_name}")

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)

    # --- Dataset & train ---
    data = load_breast_cancer()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data.target,
    )

    params = {
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "dataset": "sklearn.datasets.load_breast_cancer",
        "model_type": "RandomForestClassifier",
    }

    model = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        random_state=params["random_state"],
        n_jobs=1,
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
    }

    input_example = x_train[:5]
    signature = infer_signature(x_train, model.predict(x_train))

    # --- Log to MLflow (Fluent API for sklearn flavor; artifacts via proxy) ---
    experiment_id = client.create_experiment(experiment_name)
    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=run_name,
    ) as active_run:
        run_id = active_run.info.run_id
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics(metrics)

        # MLflow 3.18 defaults to skops; RandomForest needs an explicit
        # trusted type for sklearn.tree._tree.Tree (model trained locally).
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name=ARTIFACT_PATH,
            signature=signature,
            input_example=input_example,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        model_uri = model_info.model_uri
        if not model_uri.startswith("runs:/"):
            model_uri = f"runs:/{run_id}/{ARTIFACT_PATH}"

    # Ensure terminal status
    finished = client.get_run(run_id)
    if finished.info.status != "FINISHED":
        print(
            f"ERROR: expected FINISHED, got {finished.info.status}",
            file=sys.stderr,
        )
        return 1

    # --- Validate artifacts via Tracking client (proxy) ---
    artifacts = client.list_artifacts(run_id, path=ARTIFACT_PATH)
    artifact_paths = [item.path for item in artifacts]
    has_mlmodel = any(
        item.path.endswith("MLmodel") or item.path == f"{ARTIFACT_PATH}/MLmodel"
        for item in artifacts
    )
    # MLmodel may be nested; also list recursively via download check
    if not has_mlmodel:
        nested = client.list_artifacts(run_id, path=ARTIFACT_PATH)
        # Some servers list only dirs at top; check for model dir contents
        for item in nested:
            if item.is_dir:
                children = client.list_artifacts(run_id, path=item.path)
                artifact_paths.extend(c.path for c in children)
                if any(c.path.endswith("MLmodel") for c in children):
                    has_mlmodel = True

    # Direct list at model root often includes MLmodel as file
    root_listing = client.list_artifacts(run_id, path=ARTIFACT_PATH)
    root_names = [Path(a.path).name for a in root_listing]
    has_mlmodel = has_mlmodel or ("MLmodel" in root_names)

    # --- Reload and predict ---
    loaded = mlflow.sklearn.load_model(model_uri)
    sample = x_test[:3]
    original_pred = model.predict(sample)
    loaded_pred = loaded.predict(sample)
    preds_match = np.array_equal(original_pred, loaded_pred)

    report = {
        "tracking_uri": TRACKING_URI,
        "dataset": "sklearn.datasets.load_breast_cancer",
        "model_type": "RandomForestClassifier",
        "training_config": params,
        "metrics": metrics,
        "experiment_name": experiment_name,
        "experiment_id": experiment_id,
        "run_id": run_id,
        "run_status": finished.info.status,
        "run_params": finished.data.params,
        "run_metrics": {k: v for k, v in finished.data.metrics.items()},
        "model_uri": model_uri,
        "artifact_path": ARTIFACT_PATH,
        "artifacts_under_model": root_names,
        "has_mlmodel": has_mlmodel,
        "reload_prediction_match": bool(preds_match),
        "sample_predictions": loaded_pred.tolist(),
    }

    print("--- E2E MODEL LOG REPORT ---")
    print(json.dumps(report, indent=2, sort_keys=False))
    print(f"MODEL_URI={model_uri}")

    if not has_mlmodel:
        print("ERROR: MLmodel artifact not found under model/", file=sys.stderr)
        return 1
    if not preds_match:
        print("ERROR: reloaded model predictions differ", file=sys.stderr)
        return 1

    print("VERIFICATION: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
