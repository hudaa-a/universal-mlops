# Provisioning idempotent de la base et du rôle MLflow.
# Prérequis : docker compose up -d postgres (healthy).
# N'utilise PAS docker compose down -v. Ne touche pas à la base mlops.
# CREATE DATABASE est exécuté hors d'un bloc transactionnel multi-statements.
# Ne jamais journaliser le mot de passe.

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Read-DotEnvValue {
    param([string]$Name)
    $envFile = Join-Path $RepoRoot ".env"
    if (-not (Test-Path $envFile)) {
        throw "Fichier .env introuvable. Copier .env.example vers .env."
    }
    foreach ($line in Get-Content $envFile) {
        if ($line -match "^\s*#" -or $line -match "^\s*$") { continue }
        if ($line -match "^\s*$([regex]::Escape($Name))\s*=\s*(.*)$") {
            return $Matches[1].Trim().Trim('"').Trim("'")
        }
    }
    throw "Variable $Name absente du fichier .env."
}

function Assert-PgIdentifier {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$Value
    )
    # Identifiants non quotés uniquement : évite l'injection SQL via interpolation.
    if ($Value -notmatch '^[a-z_][a-z0-9_]*$') {
        throw "$Name invalide ('$Value'). Utiliser un identifiant PostgreSQL non quoté : [a-z_][a-z0-9_]*."
    }
    if ($Value.Length -gt 63) {
        throw "$Name trop long ($($Value.Length) > 63)."
    }
    $reserved = @(
        "postgres", "public", "pg_catalog", "information_schema",
        "mlops", "mlops_admin", "template0", "template1"
    )
    if ($reserved -contains $Value) {
        throw "$Name ne peut pas être '$Value' (nom réservé / base applicative protégée)."
    }
}

function Invoke-PsqlAdmin {
    param(
        [Parameter(Mandatory = $true)][string]$Database,
        [Parameter(Mandatory = $true)][string]$Sql,
        [switch]$Quiet
    )
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $output = docker compose exec -T postgres `
        psql -U $script:AdminUser -d $Database -v ON_ERROR_STOP=1 -c $Sql 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if (-not $Quiet -and $output) {
        Write-Host ($output | Out-String).TrimEnd()
    }
    if ($code -ne 0) {
        throw "Échec psql admin sur la base '$Database' (code $code)."
    }
    return ($output | Out-String)
}

function Invoke-PsqlAdminQuery {
    param(
        [Parameter(Mandatory = $true)][string]$Database,
        [Parameter(Mandatory = $true)][string]$Sql
    )
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $output = docker compose exec -T postgres `
        psql -U $script:AdminUser -d $Database -tAc $Sql 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) {
        throw "Échec requête psql admin (code $code)."
    }
    return (("$( $output )") -replace '\s', '')
}

$script:AdminUser = Read-DotEnvValue "POSTGRES_USER"
$MlflowUser = Read-DotEnvValue "MLFLOW_POSTGRES_USER"
$MlflowPassword = Read-DotEnvValue "MLFLOW_POSTGRES_PASSWORD"
$MlflowDb = Read-DotEnvValue "MLFLOW_POSTGRES_DB"

Assert-PgIdentifier -Name "MLFLOW_POSTGRES_USER" -Value $MlflowUser
Assert-PgIdentifier -Name "MLFLOW_POSTGRES_DB" -Value $MlflowDb

if ($MlflowUser -eq $script:AdminUser) {
    throw "MLFLOW_POSTGRES_USER doit être distinct de POSTGRES_USER (pas de superuser runtime)."
}
if ([string]::IsNullOrWhiteSpace($MlflowPassword) -or $MlflowPassword.Length -lt 8) {
    throw "MLFLOW_POSTGRES_PASSWORD doit contenir au moins 8 caractères."
}

Write-Host "Attente de PostgreSQL (service postgres)…"
$deadline = (Get-Date).AddMinutes(2)
do {
    docker compose exec -T postgres pg_isready -U $script:AdminUser | Out-Null
    if ($LASTEXITCODE -eq 0) { break }
    Start-Sleep -Seconds 2
    if ((Get-Date) -gt $deadline) { throw "PostgreSQL non prêt (pg_isready)." }
} while ($true)

# Protéger la base applicative existante.
$mlopsDb = Read-DotEnvValue "POSTGRES_DB"
$mlopsStillThere = Invoke-PsqlAdminQuery -Database "postgres" -Sql "SELECT 1 FROM pg_database WHERE datname = '$mlopsDb'"
if ($mlopsStillThere -ne "1") {
    throw "Base applicative '$mlopsDb' introuvable — abandon pour éviter toute altération accidentelle."
}

# Échapper le mot de passe pour littéral SQL simple-quoted (jamais affiché).
$sqlPassword = $MlflowPassword.Replace("'", "''")

$roleExists = Invoke-PsqlAdminQuery -Database "postgres" -Sql "SELECT 1 FROM pg_roles WHERE rolname = '$MlflowUser'"
if ($roleExists -ne "1") {
    Write-Host "Création du rôle LOGIN '$MlflowUser'…"
    Invoke-PsqlAdmin -Database "postgres" -Sql "CREATE ROLE $MlflowUser LOGIN PASSWORD '$sqlPassword';" -Quiet | Out-Null
} else {
    Write-Host "Rôle '$MlflowUser' déjà présent — mise à jour du mot de passe."
    Invoke-PsqlAdmin -Database "postgres" -Sql "ALTER ROLE $MlflowUser WITH LOGIN PASSWORD '$sqlPassword';" -Quiet | Out-Null
}

$dbExists = Invoke-PsqlAdminQuery -Database "postgres" -Sql "SELECT 1 FROM pg_database WHERE datname = '$MlflowDb'"
if ($dbExists -ne "1") {
    Write-Host "Création de la base '$MlflowDb' (hors transaction multi-statements)…"
    Invoke-PsqlAdmin -Database "postgres" -Sql "CREATE DATABASE $MlflowDb OWNER $MlflowUser;" | Out-Null
} else {
    Write-Host "Base '$MlflowDb' déjà présente — conservation des données."
    Invoke-PsqlAdmin -Database "postgres" -Sql "ALTER DATABASE $MlflowDb OWNER TO $MlflowUser;" -Quiet | Out-Null
}

# Confirmer que mlops n'a pas disparu après les opérations.
$mlopsStillThere = Invoke-PsqlAdminQuery -Database "postgres" -Sql "SELECT 1 FROM pg_database WHERE datname = '$mlopsDb'"
if ($mlopsStillThere -ne "1") {
    throw "La base '$mlopsDb' a disparu après provisioning — état incohérent."
}

Write-Host "Grants sur le schéma public de '$MlflowDb'…"
$grants = @"
GRANT CONNECT ON DATABASE $MlflowDb TO $MlflowUser;
GRANT ALL ON SCHEMA public TO $MlflowUser;
ALTER SCHEMA public OWNER TO $MlflowUser;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO $MlflowUser;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO $MlflowUser;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON TABLES TO $MlflowUser;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON SEQUENCES TO $MlflowUser;
"@
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$grantOut = $grants | docker compose exec -T postgres `
    psql -U $script:AdminUser -d $MlflowDb -v ON_ERROR_STOP=1 2>&1
$grantCode = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($grantCode -ne 0) {
    throw "Échec des grants MLflow sur '$MlflowDb' (code $grantCode)."
}

Write-Host "Vérification TCP du rôle dédié (authentification par mot de passe, sans affichage du secret)…"
# Connexion TCP locale dans le conteneur : force le chemin host (scram), pas le socket Unix trust.
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$tcpCheck = docker compose exec -T `
    -e "PGPASSWORD=$MlflowPassword" `
    postgres `
    psql -h 127.0.0.1 -p 5432 -U $MlflowUser -d $MlflowDb -v ON_ERROR_STOP=1 -tAc `
    "SELECT current_user || '|' || current_database();" 2>&1
$tcpCode = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($tcpCode -ne 0) {
    throw "Échec connexion TCP du rôle '$MlflowUser' à '$MlflowDb' (mot de passe / pg_hba). Code $tcpCode."
}
$tcpIdentity = (("$( $tcpCheck )") -replace '\s', '')
if ($tcpIdentity -ne "$MlflowUser|$MlflowDb") {
    throw "Identité TCP inattendue après connexion (attendu ${MlflowUser}|${MlflowDb})."
}

Write-Host "Vérification des privilèges nécessaires aux migrations MLflow…"
$privSql = @"
CREATE TABLE IF NOT EXISTS _mlflow_init_privcheck (id integer PRIMARY KEY);
INSERT INTO _mlflow_init_privcheck(id) VALUES (1) ON CONFLICT (id) DO NOTHING;
CREATE SEQUENCE IF NOT EXISTS _mlflow_init_privcheck_seq;
DROP TABLE IF EXISTS _mlflow_init_privcheck;
DROP SEQUENCE IF EXISTS _mlflow_init_privcheck_seq;
SELECT 'priv_ok';
"@
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$privOut = $privSql | docker compose exec -T `
    -e "PGPASSWORD=$MlflowPassword" `
    postgres `
    psql -h 127.0.0.1 -p 5432 -U $MlflowUser -d $MlflowDb -v ON_ERROR_STOP=1 -tA 2>&1
$privCode = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($privCode -ne 0) {
    throw "Le rôle '$MlflowUser' n'a pas les privilèges CREATE/DML requis pour les migrations MLflow (code $privCode)."
}
if ((( "$( $privOut )" ) -replace '\s', '') -notmatch 'priv_ok') {
    throw "Vérification des privilèges MLflow incomplète."
}

Write-Host "Initialisation PostgreSQL MLflow terminée."
