# MLflow Tracking Server (Stage 3)

Serveur de suivi d'expériences : métadonnées dans PostgreSQL (rôle/base
`mlflow`), artefacts dans MinIO (bucket `mlflow-artifacts`), accès artefacts
proxifié par le Tracking Server.

## Versions

| Composant | Version |
|-----------|---------|
| Image de base | `python:3.12.10-slim-bookworm` |
| MLflow (serveur + client) | `3.18.1` |
| psycopg2-binary | `2.9.11` |
| boto3 | `1.38.46` |
| PostgreSQL (existant) | `16.16` |
| MinIO (existant) | `pgsty/minio:RELEASE.2026-08-04T00-00-00Z` |

Fichier de référence : `docker/mlflow/VERSIONS.txt`.

## Architecture

- **Backend store** : `postgresql+psycopg2://mlflow@postgres:5432/mlflow`
  (driver explicite `psycopg2` ; DNS Compose `postgres:5432`, jamais le port
  hôte mappé).
- **Artefacts** : `--artifacts-destination s3://mlflow-artifacts` +
  `--serve-artifacts`. Pas de `--default-artifact-root` contradictoire.
- **Workers** : `--workers 1` (évite le crash Uvicorn multi-workers sous Docker
  Desktop).
- **Sécurité Host** : `--allowed-hosts` inclut `127.0.0.1:*`, `localhost:*`,
  et `host.minikube.internal:*` (pods Minikube via le port hôte publié).
  Surcharge possible avec `MLFLOW_ALLOWED_HOSTS`.
  Après un pull qui modifie `entrypoint.sh`, reconstruire l'image :
  `docker compose up -d --build mlflow`.
- **DNS pods → Tracking** : préférer CoreDNS pour `host.minikube.internal`.
  Sinon, fallback optionnel Release Agent : `RELEASE_K8S_HOST_ALIAS_IP`
  (IPv4, sans défaut dans le code ; laisser vide hors besoin local).
- **Credentials MinIO** : uniquement dans le service `mlflow` (compte dédié,
  pas `MINIO_ROOT_*`).
- **Publication** : `127.0.0.1:${MLFLOW_PORT}:5000`.
- **Health** : `GET /health` (MLflow 3.18.1).

Les expériences créées **avant** le proxy peuvent pointer vers une ancienne
racine d'artefacts. Créer de **nouvelles** expériences après cette config.

## Variables d'environnement

| Variable | Rôle |
|----------|------|
| `MLFLOW_PORT` | Port hôte publié (conteneur écoute `5000`) |
| `MLFLOW_POSTGRES_USER` | Rôle LOGIN dédié (`mlflow`) |
| `MLFLOW_POSTGRES_PASSWORD` | Mot de passe du rôle (URL-encodé au démarrage) |
| `MLFLOW_POSTGRES_DB` | Base dédiée (`mlflow`) |
| `MLFLOW_ARTIFACT_BUCKET` | Bucket MinIO (`mlflow-artifacts`) |
| `MLFLOW_S3_ACCESS_KEY` | Access key du compte MinIO dédié |
| `MLFLOW_S3_SECRET_KEY` | Secret du compte MinIO dédié |
| `MLFLOW_TRACKING_URI` | URI client Windows (`http://127.0.0.1:5000`) |

`mlops_admin` / `MINIO_ROOT_*` servent uniquement au provisioning. Ne jamais
committer `.env` ni journaliser les mots de passe.

## Initialisation (PowerShell)

Le volume PostgreSQL est déjà initialisé : **ne pas** compter sur
`docker-entrypoint-initdb.d`. Ne jamais `docker compose down -v`.

```powershell
# 1. Services de base
docker compose up -d postgres minio

# 2. Rôle + base mlflow (idempotent, CREATE DATABASE hors multi-tx)
.\scripts\init_mlflow_postgres.ps1

# 3. Bucket + utilisateur MinIO dédié
#    (utilise `mc` déjà présent dans le conteneur minio / image pgsty)
.\scripts\init_mlflow_minio.ps1

# 4. Tracking Server (build image + readiness + db upgrade)
docker compose up -d --build mlflow
```

## Démarrage / arrêt

```powershell
docker compose up -d postgres minio mlflow
docker compose ps
docker compose stop mlflow          # arrêt serveur uniquement
docker compose stop                 # arrêt de tous les services
# Ne pas utiliser : docker compose down -v
```

L'entrypoint :

1. construit l'URI PostgreSQL avec `quote_plus` (caractères spéciaux) ;
2. attend la base `mlflow` (psycopg2, 120 s) ;
3. attend le bucket (boto3 `head_bucket`, 120 s) ;
4. exécute `mlflow db upgrade` ;
5. démarre `mlflow server` avec artefacts proxifiés ;
6. s'arrête avec un message clair si l'init échoue.

## Health checks

```powershell
docker compose ps
curl.exe -f http://127.0.0.1:5000/health
docker inspect --format "{{.State.Health.Status}}" universal-mlops-mlflow-1
```

Réponse attendue : corps `OK` / HTTP 200.

## Client Python (hôte) — package ``tracking/``

Le module applicatif utilise **uniquement** ``mlflow.tracking.MlflowClient``
via ``tracking.get_tracking_client()``. Pas d'API Fluent globale
(``mlflow.start_run``, ``mlflow.set_tracking_uri``, etc.).

```powershell
python -m pip install "mlflow==3.18.1"
# MLFLOW_TRACKING_URI déjà dans .env (voir .env.example)
```

```python
from tracking import (
    ensure_experiment,
    start_run,
    log_param,
    log_metric,
    set_tag,
    end_run,
    get_run,
    search_runs,
)
from tracking.config import get_settings

settings = get_settings()  # lit MLFLOW_TRACKING_URI du processus
experiment_id = ensure_experiment("demo-tracking", settings=settings)
run = start_run(experiment_id=experiment_id, settings=settings)
run_id = run.info.run_id
log_param(run_id, "alpha", "0.1", settings=settings)
log_metric(run_id, "acc", 0.95, settings=settings)
set_tag(run_id, "stage", "demo", settings=settings)
end_run(run_id, status="FINISHED", settings=settings)
loaded = get_run(run_id, settings=settings)
assert loaded.info.status == "FINISHED"
```

Couverture du package ``tracking/`` :

| Domaine | Fonctions |
|---------|-----------|
| Expériences | ``create_experiment``, ``get_experiment``, ``get_experiment_by_name``, ``ensure_experiment``, ``search_experiments`` |
| Runs | ``start_run``, ``get_run``, ``search_runs``, ``end_run`` |
| Métadonnées | ``log_param(s)``, ``log_metric(s)``, ``set_tag(s)`` |

Hors périmètre de ce module (autre tâche) : logging d'artefacts,
``log_model``, Model Registry. Les artefacts restent **proxifiés** par le
Tracking Server (`--serve-artifacts`) lorsque d'autres modules les utilisent.

## Tests

```powershell
# Unitaires (défaut) — régression
python -m pytest -v

# Unitaires Tracking (expériences + runs)
python -m pytest -o "addopts=" tests/unit/test_tracking_experiments.py tests/unit/test_tracking_runs.py -v

# Intégration MLflow (serveur up + healthy)
python -m pytest -o "addopts=" tests/integration/test_mlflow_tracking.py -v
```

## Dépannage

| Symptôme | Action |
|----------|--------|
| `base mlflow inaccessible` | Relancer `.\scripts\init_mlflow_postgres.ps1` |
| `bucket … inaccessible` | Relancer `.\scripts\init_mlflow_minio.ps1` |
| Artefacts 403 | Vérifier compte dédié et policy bucket-only |
| Expérience sans artefacts proxy | Créer une **nouvelle** expérience après config proxy |
| Connexion PG depuis Windows | Port hôte `POSTGRES_PORT` ; entre conteneurs : `postgres:5432` |
| Mot de passe PG avec `@`, `/`, etc. | Géré par `quote_plus` dans l'entrypoint |

## Sauvegarde (considérations)

- **Métadonnées** : dump de la base `mlflow` (`pg_dump -U mlflow mlflow`),
  sans toucher à la base `mlops`.
- **Artefacts** : contenu du bucket `mlflow-artifacts` (mc mirror / S3 sync).
- Ne pas supprimer les volumes `postgres_data` / `minio_data` pour une
  sauvegarde : copier ou dumper, jamais `down -v`.

## Fichiers concernés

- `docker/mlflow/Dockerfile`, `entrypoint.sh`, `VERSIONS.txt`
- `docker-compose.yml` (service `mlflow`)
- `scripts/init_mlflow_postgres.ps1`, `scripts/init_mlflow_minio.ps1`
- `tracking/` (client Python applicatif)
- `tests/unit/test_tracking_*.py`, `tests/integration/test_mlflow_tracking.py`
