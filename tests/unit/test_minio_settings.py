"""Tests unitaires de storage.config.get_settings().

Ils ne démarrent pas Docker et ne lisent pas le fichier .env.
L'environnement est vidé par isolated_minio_env, puis chaque test
pose uniquement les variables qu'il veut observer.
"""

import pytest

from storage.config import (
    StorageConfigurationError,
    get_settings,
    validate_bucket_name,
    validate_object_name,
)

SENTINEL_SECRET = "sentinel-secret-not-for-use"


def _set_required(monkeypatch, **overrides: str) -> None:
    values = {
        "MINIO_API_PORT": "9000",
        "MINIO_ROOT_USER": "mlops_minio",
        "MINIO_ROOT_PASSWORD": SENTINEL_SECRET,
    }
    values.update(overrides)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_get_settings_reads_environment(isolated_minio_env):
    """Les variables du processus deviennent les champs validés.

    L'hôte choisi n'est pas 127.0.0.1 : un succès prouve que la valeur
    a été lue. Les espaces du secret sont conservés.
    """
    secret = f"  {SENTINEL_SECRET}  "
    _set_required(
        isolated_minio_env,
        MINIO_HOST="10.1.2.3",
        MINIO_ROOT_PASSWORD=secret,
        MINIO_SECURE="true",
        MINIO_BUCKET="artefacts",
    )

    settings = get_settings()

    assert settings.endpoint == "10.1.2.3:9000"
    assert settings.access_key == "mlops_minio"
    assert settings.secret_key == secret
    assert settings.secure is True
    assert settings.bucket == "artefacts"


@pytest.mark.parametrize("blank", [None, ""])
def test_missing_password_raises_configuration_error(
    isolated_minio_env, blank
):
    """Un secret absent ou vide est une erreur de configuration."""
    _set_required(isolated_minio_env)
    if blank is None:
        isolated_minio_env.delenv("MINIO_ROOT_PASSWORD", raising=False)
    else:
        isolated_minio_env.setenv("MINIO_ROOT_PASSWORD", blank)

    with pytest.raises(StorageConfigurationError) as caught:
        get_settings()

    assert (
        str(caught.value)
        == "Variable d'environnement absente ou vide : MINIO_ROOT_PASSWORD."
    )


def test_short_password_is_rejected(isolated_minio_env, assert_secret_hidden):
    """MinIO exige au moins huit caractères pour le mot de passe root."""
    short = "short"
    _set_required(isolated_minio_env, MINIO_ROOT_PASSWORD=short)

    with pytest.raises(StorageConfigurationError) as caught:
        get_settings()

    assert "au moins 8 caractères" in str(caught.value)
    assert_secret_hidden(short, str(caught.value))


@pytest.mark.parametrize(
    ("raw_port", "expected"),
    [
        (
            "abc",
            "MINIO_API_PORT doit être un entier, valeur reçue : 'abc'.",
        ),
        (
            "0",
            "MINIO_API_PORT doit être compris entre 1 et 65535, "
            "valeur reçue : 0.",
        ),
        (
            "65536",
            "MINIO_API_PORT doit être compris entre 1 et 65535, "
            "valeur reçue : 65536.",
        ),
    ],
)
def test_invalid_port_raises_configuration_error(
    isolated_minio_env, assert_secret_hidden, raw_port, expected
):
    """Un port non entier ou hors de 1–65535 est refusé avant toute connexion."""
    _set_required(isolated_minio_env, MINIO_API_PORT=raw_port)

    with pytest.raises(StorageConfigurationError) as caught:
        get_settings()

    assert str(caught.value) == expected
    assert_secret_hidden(SENTINEL_SECRET, str(caught.value))


@pytest.mark.parametrize("raw_host", [None, "", "   "])
def test_host_defaults_to_localhost(isolated_minio_env, raw_host):
    """Sans hôte utile, l'endpoint retient 127.0.0.1 et le port API."""
    _set_required(isolated_minio_env)
    if raw_host is None:
        isolated_minio_env.delenv("MINIO_HOST", raising=False)
    else:
        isolated_minio_env.setenv("MINIO_HOST", raw_host)

    settings = get_settings()
    assert settings.endpoint == "127.0.0.1:9000"


def test_bucket_defaults_to_datasets(isolated_minio_env):
    """Sans MINIO_BUCKET, le bucket par défaut est datasets."""
    _set_required(isolated_minio_env)
    isolated_minio_env.delenv("MINIO_BUCKET", raising=False)

    assert get_settings().bucket == "datasets"


def test_secret_hidden_in_repr(isolated_minio_env, assert_secret_hidden):
    """repr() omet le champ secret_key déclaré avec repr=False."""
    _set_required(isolated_minio_env, MINIO_HOST="127.0.0.1")

    settings = get_settings()

    assert_secret_hidden(settings.secret_key, repr(settings))


def test_client_kwargs_map_to_minio_constructor(isolated_minio_env):
    """client_kwargs() expose exactement les arguments de minio.Minio."""
    _set_required(isolated_minio_env, MINIO_HOST="127.0.0.1")

    kwargs = get_settings().client_kwargs()

    assert kwargs == {
        "endpoint": "127.0.0.1:9000",
        "access_key": "mlops_minio",
        "secret_key": SENTINEL_SECRET,
        "secure": False,
    }


@pytest.mark.parametrize(
    "bucket",
    ["ab", "A-Bucket", "-bad", "bad-", "has..dots", ""],
)
def test_invalid_bucket_name_is_rejected(bucket):
    """validate_bucket_name refuse les noms hors règles S3."""
    with pytest.raises(StorageConfigurationError):
        validate_bucket_name(bucket)


def test_valid_bucket_name_is_accepted():
    """Un nom S3 valide est renvoyé tel quel."""
    assert validate_bucket_name("mlops-tests") == "mlops-tests"


@pytest.mark.parametrize(
    "object_name",
    [None, "", "a\x00b", "x" * 1025],
)
def test_invalid_object_name_is_rejected(object_name):
    """validate_object_name refuse vide, nul ou trop long."""
    with pytest.raises(StorageConfigurationError):
        validate_object_name(object_name)


def test_valid_object_name_is_accepted():
    """Un nom d'objet non vide et raisonnable est accepté."""
    assert validate_object_name("pytest/sample.csv") == "pytest/sample.csv"


@pytest.mark.parametrize(
    ("raw_secure", "expected"),
    [
        (None, False),
        ("", False),
        ("true", True),
        ("FALSE", False),
        ("1", True),
        ("off", False),
    ],
)
def test_secure_flag_parsing(isolated_minio_env, raw_secure, expected):
    """MINIO_SECURE accepte les booléens usuels, défaut false."""
    _set_required(isolated_minio_env)
    if raw_secure is None:
        isolated_minio_env.delenv("MINIO_SECURE", raising=False)
    else:
        isolated_minio_env.setenv("MINIO_SECURE", raw_secure)

    assert get_settings().secure is expected


def test_invalid_secure_flag_raises(isolated_minio_env):
    """Une valeur non booléenne pour MINIO_SECURE est refusée."""
    _set_required(isolated_minio_env, MINIO_SECURE="maybe")

    with pytest.raises(StorageConfigurationError) as caught:
        get_settings()

    assert "true ou false" in str(caught.value)
