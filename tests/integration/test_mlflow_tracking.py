"""Tests d'intégration Tracking MLflow (expériences + runs).

Utilisent le Tracking Server Docker réel via ``MLFLOW_TRACKING_URI``.
Marqueur ``integration`` : exclus de ``pytest`` seul.
Aucun ``docker compose down`` / ``down -v``.
Chaque expérience créée porte un nom unique ``pytest/tracking/...``
et est enregistrée auprès de ``cleanup_mlflow_experiment``.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from tracking.errors import TrackingValidationError
from tracking.experiments import (
    create_experiment,
    ensure_experiment,
    get_experiment,
    get_experiment_by_name,
    search_experiments,
)
from tracking.runs import (
    end_run,
    get_run,
    log_metric,
    log_param,
    log_params,
    search_runs,
    set_tag,
    set_tags,
    start_run,
)

pytestmark = pytest.mark.integration


def _unique_name(suffix: str) -> str:
    return f"pytest/tracking/{suffix}-{uuid4().hex}"


def _fail_if_unavailable(exc: BaseException) -> None:
    pytest.fail(
        "Le Tracking Server MLflow est indisponible. "
        "Depuis universal-mlops : "
        ".\\scripts\\init_mlflow_postgres.ps1 ; "
        ".\\scripts\\init_mlflow_minio.ps1 ; "
        "docker compose up -d --build mlflow. "
        "Vérifier curl.exe http://127.0.0.1:5000/health. "
        "Aucun volume n'a été supprimé. "
        f"Message : {exc}"
    )


def test_create_and_get_experiment(
    mlflow_integration_settings,
    cleanup_mlflow_experiment,
):
    """Création puis lecture par ID et par nom."""
    name = _unique_name("create-get")
    try:
        experiment_id = create_experiment(
            name,
            tags={"suite": "integration"},
            settings=mlflow_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_mlflow_experiment(experiment_id)

    loaded = get_experiment(
        experiment_id, settings=mlflow_integration_settings
    )
    assert loaded.experiment_id == experiment_id
    assert loaded.name == name

    by_name = get_experiment_by_name(
        name, settings=mlflow_integration_settings
    )
    assert by_name is not None
    assert by_name.experiment_id == experiment_id


def test_ensure_experiment_is_idempotent(
    mlflow_integration_settings,
    cleanup_mlflow_experiment,
):
    """Deux appels successifs renvoient le même identifiant."""
    name = _unique_name("ensure")
    try:
        first = ensure_experiment(
            name,
            tags={"suite": "integration"},
            settings=mlflow_integration_settings,
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_mlflow_experiment(first)

    second = ensure_experiment(
        name, settings=mlflow_integration_settings
    )
    assert second == first


def test_search_experiments_finds_created(
    mlflow_integration_settings,
    cleanup_mlflow_experiment,
):
    """search_experiments avec filtre name inclut l'expérience créée."""
    token = uuid4().hex
    name = f"pytest/tracking/search-{token}"
    try:
        experiment_id = create_experiment(
            name, settings=mlflow_integration_settings
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_mlflow_experiment(experiment_id)

    results = search_experiments(
        filter_string=f"name = '{name}'",
        max_results=10,
        settings=mlflow_integration_settings,
    )
    ids = {item.experiment_id for item in results}
    assert experiment_id in ids


def test_run_metadata_roundtrip(
    mlflow_integration_settings,
    cleanup_mlflow_experiment,
):
    """Run : params, métriques, tags, puis lecture et immutabilité param."""
    name = _unique_name("run-meta")
    try:
        experiment_id = ensure_experiment(
            name, settings=mlflow_integration_settings
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_mlflow_experiment(experiment_id)

    run = start_run(
        experiment_id=experiment_id,
        run_name="meta-roundtrip",
        tags={"suite": "integration"},
        settings=mlflow_integration_settings,
    )
    run_id = run.info.run_id

    log_param(
        run_id, "alpha", "0.1", settings=mlflow_integration_settings
    )
    log_params(
        run_id,
        {"solver": "lbfgs"},
        settings=mlflow_integration_settings,
    )
    log_metric(
        run_id, "accuracy", 0.91, step=0, settings=mlflow_integration_settings
    )
    set_tag(run_id, "owner", "houda", settings=mlflow_integration_settings)
    set_tags(
        run_id,
        {"phase": "4.2"},
        settings=mlflow_integration_settings,
    )

    loaded = get_run(run_id, settings=mlflow_integration_settings)
    assert loaded.data.params["alpha"] == "0.1"
    assert loaded.data.params["solver"] == "lbfgs"
    assert loaded.data.metrics["accuracy"] == pytest.approx(0.91)
    assert loaded.data.tags.get("owner") == "houda"
    assert loaded.data.tags.get("phase") == "4.2"

    with pytest.raises(TrackingValidationError):
        log_param(
            run_id, "alpha", "0.2", settings=mlflow_integration_settings
        )

    found = search_runs(
        [experiment_id],
        filter_string=f"tags.phase = '4.2'",
        max_results=20,
        settings=mlflow_integration_settings,
    )
    assert run_id in {item.info.run_id for item in found}

    end_run(run_id, status="FINISHED", settings=mlflow_integration_settings)
    finished = get_run(run_id, settings=mlflow_integration_settings)
    assert finished.info.status == "FINISHED"


@pytest.mark.parametrize("status", ["FAILED", "KILLED"])
def test_end_run_terminal_statuses(
    status,
    mlflow_integration_settings,
    cleanup_mlflow_experiment,
):
    """Terminaison réelle avec FAILED et KILLED."""
    name = _unique_name(f"end-{status.lower()}")
    try:
        experiment_id = ensure_experiment(
            name, settings=mlflow_integration_settings
        )
    except Exception as exc:
        _fail_if_unavailable(exc)

    cleanup_mlflow_experiment(experiment_id)

    run = start_run(
        experiment_id=experiment_id,
        run_name=f"terminal-{status.lower()}",
        settings=mlflow_integration_settings,
    )
    end_run(
        run.info.run_id,
        status=status,
        settings=mlflow_integration_settings,
    )
    loaded = get_run(
        run.info.run_id, settings=mlflow_integration_settings
    )
    assert loaded.info.status == status
