"""Exceptions métier du Dataset Service.

Ces erreurs encapsulent les échecs de coordination entre PostgreSQL et
MinIO. Elles ne reprennent jamais un secret MinIO ou PostgreSQL.
"""


class DatasetServiceError(Exception):
    """Échec générique du service datasets."""


class DatasetNotFoundError(DatasetServiceError):
    """Aucun dataset ne correspond à l'identifiant demandé."""


class DatasetRegistrationError(DatasetServiceError):
    """L'enregistrement (métadonnées + objet) n'a pas abouti à ready.

    Peut signaler une incohérence résiduelle PostgreSQL/MinIO lorsque la
    compensation a elle-même échoué. L'erreur d'origine reste dans
    ``__cause__`` lorsqu'elle existe.
    """


class DatasetIntegrityError(DatasetServiceError):
    """Métadonnées et objet MinIO sont incohérents (présence, taille, hash)."""
