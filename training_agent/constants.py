"""Training Agent constants and estimator allowlists."""

from __future__ import annotations

TRAINING_AGENT_VERSION = "1.0.0"

ARTIFACT_PATH = "model"
CANDIDATE_ALIAS = "candidate"
FORBIDDEN_ALIASES = frozenset({"champion", "production"})

DEFAULT_TEST_SIZE = 0.25

CLASSIFICATION_MODELS = frozenset(
    {"RandomForestClassifier", "LogisticRegression"}
)
REGRESSION_MODELS = frozenset(
    {"RandomForestRegressor", "LinearRegression"}
)

DEFAULT_MODEL_BY_TASK = {
    "classification": "RandomForestClassifier",
    "regression": "RandomForestRegressor",
}

# Safe defaults when hyperparams omit keys (stringified for MLflow params).
DEFAULT_HYPERPARAMS: dict[str, dict[str, object]] = {
    "RandomForestClassifier": {
        "n_estimators": 50,
        "max_depth": 5,
        "n_jobs": 1,
    },
    "RandomForestRegressor": {
        "n_estimators": 50,
        "max_depth": 5,
        "n_jobs": 1,
    },
    "LogisticRegression": {
        "max_iter": 500,
    },
    "LinearRegression": {},
}
