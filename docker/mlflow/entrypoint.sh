#!/usr/bin/env bash
# Démarre MLflow après readiness réelle (base mlflow + bucket) et db upgrade.
set -euo pipefail

log() {
  printf '%s\n' "$*" >&2
}

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    log "ERROR: variable d'environnement absente : ${name}"
    exit 1
  fi
}

require_env MLFLOW_POSTGRES_USER
require_env MLFLOW_POSTGRES_PASSWORD
require_env MLFLOW_POSTGRES_DB
require_env MLFLOW_POSTGRES_HOST
require_env MLFLOW_POSTGRES_PORT
require_env MLFLOW_S3_ENDPOINT_URL
require_env MLFLOW_ARTIFACT_BUCKET
require_env AWS_ACCESS_KEY_ID
require_env AWS_SECRET_ACCESS_KEY

# Écoute interne du conteneur (le port hôte est MLFLOW_PORT via Compose).
MLFLOW_HOST="${MLFLOW_HOST:-0.0.0.0}"
MLFLOW_SERVER_PORT="${MLFLOW_SERVER_PORT:-5000}"

# URI PostgreSQL avec encodage URL du mot de passe (caractères spéciaux).
# Le mot de passe n'est jamais écrit dans les logs.
BACKEND_STORE_URI="$(
  python - <<'PY'
import os
from urllib.parse import quote_plus

user = os.environ["MLFLOW_POSTGRES_USER"]
password = quote_plus(os.environ["MLFLOW_POSTGRES_PASSWORD"])
host = os.environ["MLFLOW_POSTGRES_HOST"]
port = os.environ["MLFLOW_POSTGRES_PORT"]
db = os.environ["MLFLOW_POSTGRES_DB"]
# Driver explicite psycopg2 : SQLAlchemy 2 / MLflow 3.18 résolvent
# postgresql:// vers psycopg (v3) par défaut.
print(f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}")
PY
)"

ARTIFACTS_DESTINATION="s3://${MLFLOW_ARTIFACT_BUCKET}"
export MLFLOW_S3_ENDPOINT_URL
export AWS_ACCESS_KEY_ID
export AWS_SECRET_ACCESS_KEY
export MLFLOW_S3_IGNORE_TLS="${MLFLOW_S3_IGNORE_TLS:-true}"

log "Attente de la base PostgreSQL dédiée '${MLFLOW_POSTGRES_DB}' sur ${MLFLOW_POSTGRES_HOST}:${MLFLOW_POSTGRES_PORT}…"
python - <<'PY'
import os
import sys
import time
import psycopg2

host = os.environ["MLFLOW_POSTGRES_HOST"]
port = int(os.environ["MLFLOW_POSTGRES_PORT"])
user = os.environ["MLFLOW_POSTGRES_USER"]
password = os.environ["MLFLOW_POSTGRES_PASSWORD"]
dbname = os.environ["MLFLOW_POSTGRES_DB"]
deadline = time.time() + 120

while time.time() < deadline:
    try:
        conn = psycopg2.connect(
            host=host,
            port=port,
            user=user,
            password=password,
            dbname=dbname,
            connect_timeout=3,
        )
        conn.close()
        print("PostgreSQL mlflow: prêt", file=sys.stderr)
        sys.exit(0)
    except Exception as exc:
        print(f"PostgreSQL mlflow indisponible ({type(exc).__name__}), nouvelle tentative…", file=sys.stderr)
        time.sleep(2)

print("ERROR: base mlflow inaccessible après 120 s. Exécuter scripts/init_mlflow_postgres.ps1", file=sys.stderr)
sys.exit(1)
PY

log "Attente du bucket MinIO '${MLFLOW_ARTIFACT_BUCKET}'…"
python - <<'PY'
import os
import sys
import time
import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

endpoint = os.environ["MLFLOW_S3_ENDPOINT_URL"]
bucket = os.environ["MLFLOW_ARTIFACT_BUCKET"]
deadline = time.time() + 120
client = boto3.client(
    "s3",
    endpoint_url=endpoint,
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    config=Config(signature_version="s3v4"),
    region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
)

while time.time() < deadline:
    try:
        client.head_bucket(Bucket=bucket)
        print(f"Bucket {bucket}: prêt", file=sys.stderr)
        sys.exit(0)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        print(f"Bucket indisponible ({code or type(exc).__name__}), nouvelle tentative…", file=sys.stderr)
        time.sleep(2)
    except Exception as exc:
        print(f"MinIO indisponible ({type(exc).__name__}), nouvelle tentative…", file=sys.stderr)
        time.sleep(2)

print("ERROR: bucket mlflow-artifacts inaccessible après 120 s. Exécuter scripts/init_mlflow_minio.ps1", file=sys.stderr)
sys.exit(1)
PY

log "Migration du schéma MLflow (mlflow db upgrade)…"
mlflow db upgrade "${BACKEND_STORE_URI}"

log "Démarrage du Tracking Server MLflow 3.18.1 (artefacts proxifiés)…"
# Pas de --default-artifact-root : les nouvelles expériences utilisent mlflow-artifacts:/
# --workers 1 : évite le crash en boucle des workers Uvicorn dans Docker Desktop.
# --allowed-hosts : requis avec --host 0.0.0.0 (middleware sécurité MLflow 3.5+).
# host.minikube.internal : pods Minikube calling the host-published tracking port.
DEFAULT_ALLOWED_HOSTS="localhost,localhost:*,127.0.0.1,127.0.0.1:*,mlflow,mlflow:*,[::1],host.minikube.internal,host.minikube.internal:*"
MLFLOW_ALLOWED_HOSTS="${MLFLOW_ALLOWED_HOSTS:-${DEFAULT_ALLOWED_HOSTS}}"
exec mlflow server \
  --backend-store-uri "${BACKEND_STORE_URI}" \
  --artifacts-destination "${ARTIFACTS_DESTINATION}" \
  --serve-artifacts \
  --host "${MLFLOW_HOST}" \
  --port "${MLFLOW_SERVER_PORT}" \
  --workers 1 \
  --allowed-hosts "${MLFLOW_ALLOWED_HOSTS}"
