"""Tests unitaires de get_settings().

Ils ne démarrent pas Docker et ne lisent pas le fichier .env.
L'environnement est vidé par isolated_postgres_env, puis chaque test
pose uniquement les variables qu'il veut observer.
"""

import pytest

from db.config import DatabaseConfigurationError, get_settings

SENTINEL_PASSWORD = "sentinel-password-not-for-use"


def _set_required(monkeypatch, **overrides: str) -> None:
    values = {
        "POSTGRES_PORT": "5432",
        "POSTGRES_USER": "mlops_admin",
        "POSTGRES_PASSWORD": SENTINEL_PASSWORD,
        "POSTGRES_DB": "mlops",
    }
    values.update(overrides)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_get_settings_reads_environment(isolated_postgres_env):
    """Les cinq variables du processus deviennent les champs validés.

    L'hôte choisi n'est pas 127.0.0.1 : un succès prouve que la valeur
    a été lue, et non remplacée par le défaut. Les espaces du mot de
    passe sont conservés, comme le fait _required_secret.
    """
    password = f"  {SENTINEL_PASSWORD}  "
    _set_required(
        isolated_postgres_env,
        POSTGRES_HOST="10.1.2.3",
        POSTGRES_PASSWORD=password,
    )

    settings = get_settings()

    assert settings.host == "10.1.2.3"
    assert settings.port == 5432
    assert settings.user == "mlops_admin"
    assert settings.dbname == "mlops"
    assert settings.password == password


@pytest.mark.parametrize("blank", [None, ""])
def test_missing_password_raises_configuration_error(
    isolated_postgres_env, blank
):
    """Un mot de passe absent ou vide est une erreur de configuration.

    Les deux cas passent par _required_secret. Le message cite le nom
    de la variable et ne contient pas sa valeur.
    """
    _set_required(isolated_postgres_env)
    if blank is None:
        isolated_postgres_env.delenv("POSTGRES_PASSWORD", raising=False)
    else:
        isolated_postgres_env.setenv("POSTGRES_PASSWORD", blank)

    with pytest.raises(DatabaseConfigurationError) as caught:
        get_settings()

    assert (
        str(caught.value)
        == "Variable d'environnement absente ou vide : POSTGRES_PASSWORD."
    )


@pytest.mark.parametrize(
    ("raw_port", "expected"),
    [
        (
            "abc",
            "POSTGRES_PORT doit être un entier, valeur reçue : 'abc'.",
        ),
        (
            "0",
            "POSTGRES_PORT doit être compris entre 1 et 65535, "
            "valeur reçue : 0.",
        ),
        (
            "65536",
            "POSTGRES_PORT doit être compris entre 1 et 65535, "
            "valeur reçue : 65536.",
        ),
    ],
)
def test_invalid_port_raises_configuration_error(
    isolated_postgres_env, assert_secret_hidden, raw_port, expected
):
    """Un port non entier ou hors de 1–65535 est refusé avant toute connexion."""
    _set_required(isolated_postgres_env, POSTGRES_PORT=raw_port)

    with pytest.raises(DatabaseConfigurationError) as caught:
        get_settings()

    assert str(caught.value) == expected
    assert_secret_hidden(SENTINEL_PASSWORD, str(caught.value))


@pytest.mark.parametrize("raw_host", [None, "", "   "])
def test_host_defaults_to_localhost(isolated_postgres_env, raw_host):
    """Sans hôte utile, get_settings() retient 127.0.0.1."""
    _set_required(isolated_postgres_env)
    if raw_host is None:
        isolated_postgres_env.delenv("POSTGRES_HOST", raising=False)
    else:
        isolated_postgres_env.setenv("POSTGRES_HOST", raw_host)

    assert get_settings().host == "127.0.0.1"


def test_password_hidden_in_repr(isolated_postgres_env, assert_secret_hidden):
    """repr() omet le champ password déclaré avec repr=False."""
    _set_required(isolated_postgres_env, POSTGRES_HOST="127.0.0.1")

    settings = get_settings()

    assert_secret_hidden(settings.password, repr(settings))
