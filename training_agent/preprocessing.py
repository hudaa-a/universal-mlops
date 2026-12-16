"""Sklearn preprocessing fitted together with the training estimator.

Only stock sklearn transformers are placed in the pipeline. The model-server
image does not install this package, so a custom transformer would not
unpickle there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from training_agent.errors import TrainingValidationError
from training_agent.estimators import build_estimator, ensure_safe_sklearn_ensemble

# ColumnTransformer imports linear models; install the Windows-safe shim first.
ensure_safe_sklearn_ensemble()

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Trees do not need scaled inputs. Linear models do.
_SCALED_MODELS = frozenset({"LogisticRegression", "LinearRegression"})


def is_continuous_numeric(series: pd.Series) -> bool:
    """True for int/float features. Booleans are treated as categorical."""
    dtype = series.dtype
    return bool(
        pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
    )


def prepare_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` that the sklearn pipeline can fit.

    Continuous columns have ±inf replaced with missing values. Other columns
    use ``object`` dtype and ``np.nan`` for missing values, which
    ``SimpleImputer`` and ``OneHotEncoder`` accept. The target is not part of
    this frame.
    """
    result = pd.DataFrame(index=frame.index)
    for column in frame.columns:
        series = frame[column]
        if is_continuous_numeric(series):
            numeric = pd.to_numeric(series, errors="coerce")
            values = numeric.to_numpy(dtype=float, na_value=np.nan)
            result[column] = pd.Series(values, index=frame.index).mask(
                np.isinf(values), np.nan
            )
        elif pd.api.types.is_datetime64_any_dtype(series.dtype):
            raise TrainingValidationError(
                f"Feature column {column!r} has datetime dtype, which this "
                "training pipeline does not encode."
            )
        else:
            result[column] = series.astype("object").where(series.notna(), np.nan)
    result.columns = [str(column) for column in frame.columns]
    return result


def feature_roles(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split feature columns into continuous numeric and categorical names."""
    numeric: list[str] = []
    categorical: list[str] = []
    for name in frame.columns:
        series = frame[name]
        if is_continuous_numeric(series):
            numeric.append(str(name))
        elif pd.api.types.is_datetime64_any_dtype(series.dtype):
            raise TrainingValidationError(
                f"Feature column {name!r} has datetime dtype, which this "
                "training pipeline does not encode."
            )
        else:
            categorical.append(str(name))
    if not numeric and not categorical:
        raise TrainingValidationError("At least one feature column is required.")
    return numeric, categorical


@dataclass(frozen=True)
class TrainingPipelineSpec:
    """Unfitted pipeline plus the column roles used to build it."""

    pipeline: Any
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    scale_numeric: bool


def build_training_pipeline(
    model_type: str,
    *,
    random_seed: int,
    hyperparams: dict[str, Any],
    feature_frame: pd.DataFrame,
) -> TrainingPipelineSpec:
    """Build an unfitted preprocess + estimator pipeline.

    Column roles are taken from ``feature_frame`` dtypes. Imputers, the
    encoder and the scaler are fitted later, on training rows only, when
    ``pipeline.fit`` is called.
    """
    numeric, categorical = feature_roles(feature_frame)
    scale = model_type in _SCALED_MODELS and bool(numeric)
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        numeric_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if scale:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(numeric_steps), list(numeric)))
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                list(categorical),
            )
        )
    preprocess = ColumnTransformer(transformers=transformers, remainder="drop")
    estimator = build_estimator(
        model_type,
        random_seed=random_seed,
        hyperparams=hyperparams,
    )
    pipeline = Pipeline(
        [
            ("preprocess", preprocess),
            ("estimator", estimator),
        ]
    )
    return TrainingPipelineSpec(
        pipeline=pipeline,
        numeric_columns=tuple(numeric),
        categorical_columns=tuple(categorical),
        scale_numeric=scale,
    )
