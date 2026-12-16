"""Build Scikit-learn estimators and compute task metrics.

On some Windows hosts Smart App Control blocks selected sklearn native
extensions. This module therefore:

- loads RandomForest from ``sklearn.ensemble._forest`` without executing
  ``sklearn.ensemble`` ``__init__`` (avoids hist-GB DLLs);
- loads Linear/LogisticRegression from ``_base`` / ``_logistic`` without
  executing ``sklearn.linear_model`` ``__init__`` (avoids SGD /
  ``_weight_vector`` DLLs).
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from training_agent.constants import (
    CLASSIFICATION_MODELS,
    DEFAULT_HYPERPARAMS,
    DEFAULT_MODEL_BY_TASK,
    REGRESSION_MODELS,
)
from training_agent.errors import TrainingValidationError


def resolve_model_type(task_type: str, model_type: str | None) -> str:
    """Resolve and validate the estimator name for a task."""
    if model_type is None or not str(model_type).strip():
        return DEFAULT_MODEL_BY_TASK[task_type]
    name = str(model_type).strip()
    allowed = (
        CLASSIFICATION_MODELS
        if task_type == "classification"
        else REGRESSION_MODELS
    )
    if name not in allowed:
        raise TrainingValidationError(
            f"model_type {name!r} is not supported for task_type "
            f"{task_type!r}. Allowed: {sorted(allowed)}."
        )
    return name


# Public names → submodule attribute. Omits Perceptron / SGD* (blocked DLLs).
_LINEAR_MODEL_EXPORTS: dict[str, tuple[str, str]] = {
    "ARDRegression": ("_bayes", "ARDRegression"),
    "BayesianRidge": ("_bayes", "BayesianRidge"),
    "ElasticNet": ("_coordinate_descent", "ElasticNet"),
    "ElasticNetCV": ("_coordinate_descent", "ElasticNetCV"),
    "GammaRegressor": ("_glm", "GammaRegressor"),
    "HuberRegressor": ("_huber", "HuberRegressor"),
    "Lars": ("_least_angle", "Lars"),
    "LarsCV": ("_least_angle", "LarsCV"),
    "Lasso": ("_coordinate_descent", "Lasso"),
    "LassoCV": ("_coordinate_descent", "LassoCV"),
    "LassoLars": ("_least_angle", "LassoLars"),
    "LassoLarsCV": ("_least_angle", "LassoLarsCV"),
    "LassoLarsIC": ("_least_angle", "LassoLarsIC"),
    "LinearRegression": ("_base", "LinearRegression"),
    "LogisticRegression": ("_logistic", "LogisticRegression"),
    "LogisticRegressionCV": ("_logistic", "LogisticRegressionCV"),
    "MultiTaskElasticNet": ("_coordinate_descent", "MultiTaskElasticNet"),
    "MultiTaskElasticNetCV": ("_coordinate_descent", "MultiTaskElasticNetCV"),
    "MultiTaskLasso": ("_coordinate_descent", "MultiTaskLasso"),
    "MultiTaskLassoCV": ("_coordinate_descent", "MultiTaskLassoCV"),
    "OrthogonalMatchingPursuit": ("_omp", "OrthogonalMatchingPursuit"),
    "OrthogonalMatchingPursuitCV": ("_omp", "OrthogonalMatchingPursuitCV"),
    "PoissonRegressor": ("_glm", "PoissonRegressor"),
    "QuantileRegressor": ("_quantile", "QuantileRegressor"),
    "RANSACRegressor": ("_ransac", "RANSACRegressor"),
    "Ridge": ("_ridge", "Ridge"),
    "RidgeCV": ("_ridge", "RidgeCV"),
    "RidgeClassifier": ("_ridge", "RidgeClassifier"),
    "RidgeClassifierCV": ("_ridge", "RidgeClassifierCV"),
    "TheilSenRegressor": ("_theil_sen", "TheilSenRegressor"),
    "TweedieRegressor": ("_glm", "TweedieRegressor"),
    "enet_path": ("_coordinate_descent", "enet_path"),
    "lars_path": ("_least_angle", "lars_path"),
    "lars_path_gram": ("_least_angle", "lars_path_gram"),
    "lasso_path": ("_coordinate_descent", "lasso_path"),
    "orthogonal_mp": ("_omp", "orthogonal_mp"),
    "orthogonal_mp_gram": ("_omp", "orthogonal_mp_gram"),
    "ridge_regression": ("_ridge", "ridge_regression"),
}


def ensure_safe_sklearn_linear_model() -> None:
    """Install a namespace ``sklearn.linear_model`` that skips SGD DLL imports.

    Stock ``sklearn.linear_model`` eagerly imports Perceptron / SGD, which
    pull ``_sgd_fast`` / ``_weight_vector``. Smart App Control may block
    those on Windows. A lazy ``__getattr__`` exposes the rest of the public
    API (needed by tree → neighbors → decomposition import chains).
    """
    import sklearn

    lm_name = "sklearn.linear_model"
    lm_path = Path(sklearn.__file__).resolve().parent / "linear_model"

    existing = sys.modules.get(lm_name)
    if existing is not None and getattr(existing, "_mlops_safe_linear", False):
        return

    pkg = types.ModuleType(lm_name)
    pkg.__path__ = [str(lm_path)]  # type: ignore[attr-defined]
    pkg.__file__ = str(lm_path / "__init__.py")
    pkg.__package__ = lm_name
    pkg._mlops_safe_linear = True  # type: ignore[attr-defined]
    pkg.__all__ = list(_LINEAR_MODEL_EXPORTS)

    def __getattr__(name: str) -> Any:
        if name not in _LINEAR_MODEL_EXPORTS:
            raise AttributeError(f"module {lm_name!r} has no attribute {name!r}")
        submodule, attr = _LINEAR_MODEL_EXPORTS[name]
        mod = importlib.import_module(f"{lm_name}.{submodule}")
        value = getattr(mod, attr)
        setattr(pkg, name, value)
        return value

    pkg.__getattr__ = __getattr__  # type: ignore[attr-defined]
    sys.modules[lm_name] = pkg


def _load_linear_model_classes() -> tuple[type, type]:
    """Import Linear/LogisticRegression without loading blocked SGD extensions."""
    ensure_safe_sklearn_linear_model()
    lm = sys.modules["sklearn.linear_model"]
    return lm.LinearRegression, lm.LogisticRegression


def ensure_safe_sklearn_ensemble() -> None:
    """Install a namespace ``sklearn.ensemble`` that skips hist-GB DLL imports.

    On some Windows hosts, Smart App Control blocks
    ``_hist_gradient_boosting`` native extensions. Importing
    ``sklearn.ensemble`` (or ``mlflow.sklearn.save_model``) then fails.
    Pre-registering a namespace package lets ``_forest`` load without
    executing the stock ``__init__``.

    Forest → tree → compose imports ``LinearRegression``, so the
    linear-model shim must be installed first.
    """
    ensure_safe_sklearn_linear_model()

    import sklearn

    ensemble_name = "sklearn.ensemble"
    forest_name = "sklearn.ensemble._forest"
    ensemble_path = Path(sklearn.__file__).resolve().parent / "ensemble"

    existing = sys.modules.get(ensemble_name)
    if (
        existing is not None
        and hasattr(existing, "RandomForestClassifier")
        and forest_name in sys.modules
    ):
        return

    pkg = types.ModuleType(ensemble_name)
    pkg.__path__ = [str(ensemble_path)]  # type: ignore[attr-defined]
    pkg.__file__ = str(ensemble_path / "__init__.py")
    pkg.__package__ = ensemble_name
    sys.modules[ensemble_name] = pkg

    # Eagerly bind common public names used by MLflow / callers without hist.
    importlib.import_module("sklearn.ensemble._base")
    forest = importlib.import_module(forest_name)
    pkg.RandomForestClassifier = forest.RandomForestClassifier
    pkg.RandomForestRegressor = forest.RandomForestRegressor
    pkg.ExtraTreesClassifier = forest.ExtraTreesClassifier
    pkg.ExtraTreesRegressor = forest.ExtraTreesRegressor
    pkg.__all__ = [
        "RandomForestClassifier",
        "RandomForestRegressor",
        "ExtraTreesClassifier",
        "ExtraTreesRegressor",
    ]

    # Neutralize hist-GB imports that App Control may block.
    hist_pkg = "sklearn.ensemble._hist_gradient_boosting"
    if hist_pkg not in sys.modules:
        hist = types.ModuleType(hist_pkg)
        hist.__path__ = [str(ensemble_path / "_hist_gradient_boosting")]
        hist.__package__ = hist_pkg
        sys.modules[hist_pkg] = hist
        gb = types.ModuleType(f"{hist_pkg}.gradient_boosting")

        class _BlockedHist:  # pragma: no cover - import shield only
            def __init__(self, *args: object, **kwargs: object) -> None:
                raise ImportError(
                    "HistGradientBoosting is unavailable in this environment."
                )

        gb.HistGradientBoostingClassifier = _BlockedHist
        gb.HistGradientBoostingRegressor = _BlockedHist
        sys.modules[f"{hist_pkg}.gradient_boosting"] = gb
        pkg.HistGradientBoostingClassifier = _BlockedHist
        pkg.HistGradientBoostingRegressor = _BlockedHist


def _load_random_forest_classes() -> tuple[type, type]:
    """Import RandomForest* without loading blocked hist-GB extensions."""
    ensure_safe_sklearn_ensemble()
    forest = sys.modules["sklearn.ensemble._forest"]
    return forest.RandomForestClassifier, forest.RandomForestRegressor


def build_estimator(
    model_type: str,
    *,
    random_seed: int,
    hyperparams: dict[str, Any],
) -> Any:
    """Instantiate a supported estimator with merged hyperparameters."""
    defaults = dict(DEFAULT_HYPERPARAMS.get(model_type, {}))
    merged = {**defaults, **dict(hyperparams or {})}

    if model_type in {"RandomForestClassifier", "RandomForestRegressor"}:
        rf_clf, rf_reg = _load_random_forest_classes()
        merged.setdefault("random_state", random_seed)
        cls = rf_clf if model_type == "RandomForestClassifier" else rf_reg
        try:
            return cls(**merged)
        except TypeError as exc:
            raise TrainingValidationError(
                f"Invalid hyperparams for {model_type}: {exc}"
            ) from exc

    if model_type == "LogisticRegression":
        _, logistic_cls = _load_linear_model_classes()
        merged.setdefault("random_state", random_seed)
        try:
            return logistic_cls(**merged)
        except TypeError as exc:
            raise TrainingValidationError(
                f"Invalid hyperparams for LogisticRegression: {exc}"
            ) from exc

    if model_type == "LinearRegression":
        linear_cls, _ = _load_linear_model_classes()
        try:
            return linear_cls(**merged)
        except TypeError as exc:
            raise TrainingValidationError(
                f"Invalid hyperparams for LinearRegression: {exc}"
            ) from exc

    raise TrainingValidationError(f"Unsupported model_type {model_type!r}.")


# Exact label tokens, after normalization. Single-letter ``m`` / ``b`` match
# the Breast Cancer malignant/benign convention; they are not prefixes.
_POSITIVE_LABEL_TOKENS = frozenset(
    {"1", "true", "yes", "y", "positive", "malignant", "m"}
)
_NEGATIVE_LABEL_TOKENS = frozenset(
    {"0", "false", "no", "n", "negative", "benign", "b"}
)


def _class_values(y_true: np.ndarray) -> list[Any]:
    """Distinct labels in first-seen order, as plain Python values."""
    values: list[Any] = []
    for item in np.asarray(y_true).reshape(-1).tolist():
        if item not in values:
            values.append(item)
    return values


def _label_token(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        number = float(value)
        if number.is_integer():
            return str(int(number))
    return str(value).strip().lower()


def _as_sort_number(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer, float, np.floating)):
        number = float(value)
        if np.isfinite(number):
            return number
    return None


def select_binary_pos_label(y_true: np.ndarray) -> Any:
    """Choose a reproducible positive label for binary classification metrics.

    Integer ``1``, boolean ``True``, and tokens such as ``yes`` or ``M`` are
    preferred. Other numeric pairs use the larger value. Remaining pairs use
    the lexicographically last label. The returned value is one of the
    original labels, not an encoded code.
    """
    values = _class_values(y_true)
    if len(values) != 2:
        raise TrainingValidationError(
            "Binary positive-label selection requires exactly two classes."
        )
    tokens = {value: _label_token(value) for value in values}
    positives = [
        value for value, token in tokens.items() if token in _POSITIVE_LABEL_TOKENS
    ]
    if len(positives) == 1:
        return positives[0]
    negatives = [
        value for value, token in tokens.items() if token in _NEGATIVE_LABEL_TOKENS
    ]
    if len(negatives) == 1:
        return next(value for value in values if value not in negatives)
    numbers = [_as_sort_number(value) for value in values]
    if all(number is not None for number in numbers):
        return values[int(np.argmax(np.asarray(numbers, dtype=float)))]
    return sorted(values, key=str)[-1]


def compute_metrics(
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute evaluation metrics for classification or regression.

    Binary metrics use :func:`select_binary_pos_label` instead of assuming
    that the positive class is the integer ``1``. Multiclass and single-class
    evaluation sets use a weighted average. Predictions are compared in their
    original label space.
    """
    if task_type == "classification":
        classes = _class_values(y_true)
        score_kwargs: dict[str, Any] = {"zero_division": 0}
        if len(classes) == 2:
            score_kwargs["average"] = "binary"
            score_kwargs["pos_label"] = select_binary_pos_label(y_true)
        else:
            score_kwargs["average"] = "weighted"
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, **score_kwargs)),
            "recall": float(recall_score(y_true, y_pred, **score_kwargs)),
            "f1": float(f1_score(y_true, y_pred, **score_kwargs)),
        }

    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mse": mse,
    }


def stringify_params(params: dict[str, Any]) -> dict[str, str]:
    """Convert parameter values to MLflow-compatible strings."""
    return {str(key): str(value) for key, value in params.items()}
