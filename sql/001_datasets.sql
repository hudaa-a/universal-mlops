-- Métadonnées des datasets tabulaires (CSV / Parquet).
-- Application manuelle : voir le docstring de datasets/repository.py
-- ou la procédure documentée dans la Pull Request.
--
-- PostgreSQL 16 fournit gen_random_uuid() sans extension.

CREATE TABLE IF NOT EXISTS datasets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    format TEXT NOT NULL,
    bucket TEXT NOT NULL,
    object_key TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    content_type TEXT NOT NULL,
    size_bytes BIGINT NOT NULL CHECK (size_bytes >= 0),
    checksum_sha256 CHAR(64) NOT NULL,
    status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT datasets_format_check
        CHECK (format IN ('csv', 'parquet')),
    CONSTRAINT datasets_status_check
        CHECK (status IN ('pending', 'ready', 'failed')),
    CONSTRAINT datasets_checksum_sha256_check
        CHECK (checksum_sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT datasets_bucket_object_key_key
        UNIQUE (bucket, object_key)
);
