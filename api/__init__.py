"""Couche HTTP FastAPI : adaptateur vers les services existants.

Cette couche ne duplique pas la logique métier. Les routeurs appellent
``datasets.service``, ``tracking`` et ``model_artifacts``.
"""

from api.main import create_app

__all__ = ["create_app"]
