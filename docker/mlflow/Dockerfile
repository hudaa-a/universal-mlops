# Tracking Server MLflow figé pour Universal MLOps.
# Python 3.12 + dépendances PostgreSQL (psycopg2) et S3 (boto3).
FROM python:3.12.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# curl : healthcheck Compose vers /health
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Versions figées (alignées avec le client Python du dépôt).
RUN pip install --upgrade pip==25.0.1 \
    && pip install \
        "mlflow==3.18.1" \
        "psycopg2-binary==2.9.11" \
        "boto3==1.38.46"

WORKDIR /app
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

EXPOSE 5000

ENTRYPOINT ["/app/entrypoint.sh"]
