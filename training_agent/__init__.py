"""Training Agent: reproducible sklearn training on processed datasets.

Public API
----------
``train_model(request: TrainingRequest, ...) -> TrainingResult``

Example::

    from contracts import TrainingRequest
    from training_agent import train_model

    result = train_model(training_request)
"""

from training_agent.errors import (
    TrainingAgentError,
    TrainingDatasetError,
    TrainingModelError,
    TrainingTrackingError,
    TrainingValidationError,
)
from training_agent.service import train_model

__all__ = [
    "TrainingAgentError",
    "TrainingDatasetError",
    "TrainingModelError",
    "TrainingTrackingError",
    "TrainingValidationError",
    "train_model",
]
