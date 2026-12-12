"""Client Python du Tracking Server MLflow (expériences et runs)."""

from tracking.client import get_tracking_client
from tracking.config import MlflowSettings, get_settings
from tracking.errors import (
    ExperimentNotFoundError,
    RunNotFoundError,
    TrackingConfigurationError,
    TrackingError,
    TrackingUnavailableError,
    TrackingValidationError,
)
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
    log_metrics,
    log_param,
    log_params,
    search_runs,
    set_tag,
    set_tags,
    start_run,
)

__all__ = [
    "ExperimentNotFoundError",
    "MlflowSettings",
    "RunNotFoundError",
    "TrackingConfigurationError",
    "TrackingError",
    "TrackingUnavailableError",
    "TrackingValidationError",
    "create_experiment",
    "end_run",
    "ensure_experiment",
    "get_experiment",
    "get_experiment_by_name",
    "get_run",
    "get_settings",
    "get_tracking_client",
    "log_metric",
    "log_metrics",
    "log_param",
    "log_params",
    "search_experiments",
    "search_runs",
    "set_tag",
    "set_tags",
    "start_run",
]
