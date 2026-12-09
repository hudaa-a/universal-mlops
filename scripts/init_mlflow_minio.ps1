# Crée le bucket mlflow-artifacts et un utilisateur MinIO dédié (accès limité).
# Prérequis : docker compose up -d minio (healthy).
# Utilise le binaire `mc` déjà présent dans l'image pgsty/minio.
# Identifiants runtime : MLFLOW_S3_ACCESS_KEY / MLFLOW_S3_SECRET_KEY dans .env.
# Ne jamais journaliser les secrets. Ne pas utiliser docker compose down -v.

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

function Encode-UriComponent([string]$Value) {
    return [uri]::EscapeDataString($Value)
}

function Invoke-Mc {
    param(
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$McHostEnv,
        [switch]$Quiet,
        [string]$FailureMessage = "Échec commande mc."
    )
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $output = docker compose exec -T `
        -e $McHostEnv `
        minio mc @Arguments 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if (-not $Quiet -and $output) {
        $text = ($output | Out-String).TrimEnd()
        # Filet de sécurité : ne jamais réémettre un secret connu.
        if ($script:SvcSecret -and $text.Contains($script:SvcSecret)) {
            $text = "<sortie mc redactée : secret détecté>"
        }
        if ($script:RootPassword -and $text.Contains($script:RootPassword)) {
            $text = "<sortie mc redactée : secret détecté>"
        }
        Write-Host $text
    }
    return @{ Code = $code; Output = $output }
}

function Assert-McSuccess {
    param(
        [Parameter(Mandatory = $true)]$Result,
        [Parameter(Mandatory = $true)][string]$FailureMessage
    )
    if ($Result.Code -ne 0) {
        throw "$FailureMessage (code $($Result.Code))."
    }
}

$RootUser = Read-DotEnvValue "MINIO_ROOT_USER"
$script:RootPassword = Read-DotEnvValue "MINIO_ROOT_PASSWORD"
$Bucket = Read-DotEnvValue "MLFLOW_ARTIFACT_BUCKET"
$SvcUser = Read-DotEnvValue "MLFLOW_S3_ACCESS_KEY"
$script:SvcSecret = Read-DotEnvValue "MLFLOW_S3_SECRET_KEY"

if ($script:SvcSecret.Length -lt 8) {
    throw "MLFLOW_S3_SECRET_KEY doit contenir au moins 8 caractères."
}
if ($SvcUser -eq $RootUser) {
    throw "MLFLOW_S3_ACCESS_KEY doit être distinct de MINIO_ROOT_USER (compte dédié)."
}
if ($Bucket -notmatch '^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$') {
    throw "MLFLOW_ARTIFACT_BUCKET invalide ('$Bucket')."
}

$RootUserEnc = Encode-UriComponent $RootUser
$RootPasswordEnc = Encode-UriComponent $script:RootPassword
$SvcUserEnc = Encode-UriComponent $SvcUser
$SvcSecretEnc = Encode-UriComponent $script:SvcSecret
$AdminMcHost = "MC_HOST_mlops=http://${RootUserEnc}:${RootPasswordEnc}@127.0.0.1:9000"
$SvcMcHost = "MC_HOST_mlflow=http://${SvcUserEnc}:${SvcSecretEnc}@127.0.0.1:9000"

$PolicyName = "mlflow-artifacts-only"
$PolicyHost = Join-Path $env:TEMP "mlflow-artifacts-policy.json"
$PolicyContainer = "/tmp/mlflow-artifacts-policy.json"
$TestObject = "mlops-init-check/$(Get-Date -Format 'yyyyMMddHHmmss')-$([guid]::NewGuid().ToString('N').Substring(0,8)).txt"
$TestObjectCreated = $false

function Remove-MinioInitTemps {
    if ($TestObjectCreated) {
        $null = Invoke-Mc -Arguments @("rm", "--force", "mlflow/$Bucket/$TestObject") `
            -McHostEnv $SvcMcHost -Quiet
    }
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    docker compose exec -T minio rm -f $PolicyContainer 2>&1 | Out-Null
    $ErrorActionPreference = $prev
    if (Test-Path $PolicyHost) {
        Remove-Item -Force $PolicyHost -ErrorAction SilentlyContinue
    }
}

Write-Host "Attente de MinIO healthy…"
$deadline = (Get-Date).AddMinutes(2)
do {
    $status = docker inspect --format "{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}" universal-mlops-minio-1 2>$null
    if ($status -eq "healthy") { break }
    Start-Sleep -Seconds 2
    if ((Get-Date) -gt $deadline) { throw "MinIO non healthy." }
} while ($true)

Write-Host "Vérification de la présence de mc dans le conteneur minio…"
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$mcPath = docker compose exec -T minio sh -c "command -v mc" 2>&1
$mcPathCode = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($mcPathCode -ne 0 -or [string]::IsNullOrWhiteSpace("$mcPath")) {
    throw "Binaire 'mc' introuvable dans le conteneur minio. Image pgsty/minio attendue avec mc/mcli."
}
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$mcVer = docker compose exec -T minio mc --version 2>&1
$mcVerCode = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($mcVerCode -ne 0) {
    throw "mc présent mais inutilisable (mc --version a échoué, code $mcVerCode)."
}
Write-Host "mc disponible."

$PolicyJson = @"
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:*"],
      "Resource": [
        "arn:aws:s3:::$Bucket",
        "arn:aws:s3:::$Bucket/*"
      ]
    }
  ]
}
"@

try {
    [IO.File]::WriteAllText($PolicyHost, ($PolicyJson -replace "`r`n", "`n" -replace "`r", "`n"))

    docker compose cp $PolicyHost "minio:$PolicyContainer" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Échec docker compose cp de la policy MinIO."
    }

    Write-Host "Configuration bucket '$Bucket' et utilisateur dédié…"

    $r = Invoke-Mc -Arguments @("mb", "--ignore-existing", "mlops/$Bucket") -McHostEnv $AdminMcHost
    Assert-McSuccess $r "Échec mc mb pour le bucket '$Bucket'"

    $userInfo = Invoke-Mc -Arguments @("admin", "user", "info", "mlops", $SvcUser) `
        -McHostEnv $AdminMcHost -Quiet
    if ($userInfo.Code -ne 0) {
        $r = Invoke-Mc -Arguments @("admin", "user", "add", "mlops", $SvcUser, $script:SvcSecret) `
            -McHostEnv $AdminMcHost -Quiet
        Assert-McSuccess $r "Échec création de l'utilisateur MinIO dédié"
        Write-Host "Utilisateur MinIO dédié créé."
    } else {
        Write-Host "Utilisateur MinIO dédié déjà présent — synchronisation du secret…"
        $r = Invoke-Mc -Arguments @("admin", "user", "add", "mlops", $SvcUser, $script:SvcSecret) `
            -McHostEnv $AdminMcHost -Quiet
        Assert-McSuccess $r "Échec de synchronisation du secret de l'utilisateur MinIO dédié (rerun non sûr)"
        Write-Host "Secret de l'utilisateur dédié synchronisé."
    }

    $r = Invoke-Mc -Arguments @("admin", "user", "enable", "mlops", $SvcUser) `
        -McHostEnv $AdminMcHost -Quiet
    Assert-McSuccess $r "Échec mc admin user enable pour l'utilisateur dédié"

    $policyInfo = Invoke-Mc -Arguments @("admin", "policy", "info", "mlops", $PolicyName) `
        -McHostEnv $AdminMcHost -Quiet
    if ($policyInfo.Code -ne 0) {
        $r = Invoke-Mc -Arguments @("admin", "policy", "create", "mlops", $PolicyName, $PolicyContainer) `
            -McHostEnv $AdminMcHost
        Assert-McSuccess $r "Échec mc admin policy create"
        Write-Host "Policy '$PolicyName' créée."
    } else {
        # Met à jour le document de policy si mc le permet (idempotent).
        $r = Invoke-Mc -Arguments @("admin", "policy", "create", "mlops", $PolicyName, $PolicyContainer) `
            -McHostEnv $AdminMcHost -Quiet
        if ($r.Code -ne 0) {
            $r = Invoke-Mc -Arguments @("admin", "policy", "set", "mlops", $PolicyName, $PolicyContainer) `
                -McHostEnv $AdminMcHost -Quiet
            if ($r.Code -ne 0) {
                Write-Host "Policy '$PolicyName' déjà présente (mise à jour non supportée par cette version mc — conservation)."
            } else {
                Write-Host "Policy '$PolicyName' mise à jour."
            }
        } else {
            Write-Host "Policy '$PolicyName' déjà présente / acceptée."
        }
    }

    $r = Invoke-Mc -Arguments @("admin", "policy", "attach", "mlops", $PolicyName, "--user", $SvcUser) `
        -McHostEnv $AdminMcHost -Quiet
    if ($r.Code -ne 0) {
        # Certaines versions renvoient non-zéro si déjà attachée : vérifier via info user.
        $attached = Invoke-Mc -Arguments @("admin", "user", "info", "mlops", $SvcUser) `
            -McHostEnv $AdminMcHost -Quiet
        Assert-McSuccess $attached "Échec lecture user info après policy attach"
        $attachedText = ("$( $attached.Output )")
        if ($attachedText -notmatch [regex]::Escape($PolicyName)) {
            throw "Échec mc admin policy attach pour '$PolicyName' sur l'utilisateur dédié (code $($r.Code))."
        }
        Write-Host "Policy déjà attachée à l'utilisateur dédié."
    } else {
        Write-Host "Policy attachée à l'utilisateur dédié."
    }

    $r = Invoke-Mc -Arguments @("anonymous", "set", "none", "mlops/$Bucket") -McHostEnv $AdminMcHost -Quiet
    Assert-McSuccess $r "Échec mc anonymous set none sur '$Bucket'"

    Write-Host "Vérification avec le compte de service dédié (pas l'administrateur)…"
    $r = Invoke-Mc -Arguments @("ls", "mlflow/$Bucket") -McHostEnv $SvcMcHost -Quiet
    Assert-McSuccess $r "Le compte dédié ne peut pas lister le bucket '$Bucket'"

    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $probePayload = "mlflow-minio-init-ok"
    $putOut = docker compose exec -T `
        -e $SvcMcHost `
        minio sh -c "printf '%s' '$probePayload' | mc pipe mlflow/$Bucket/$TestObject" 2>&1
    $putCode = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($putCode -ne 0) {
        throw "Échec upload de test avec le compte dédié (code $putCode)."
    }
    $TestObjectCreated = $true

    $r = Invoke-Mc -Arguments @("cat", "mlflow/$Bucket/$TestObject") -McHostEnv $SvcMcHost -Quiet
    Assert-McSuccess $r "Échec download de test avec le compte dédié"
    $downloaded = ("$( $r.Output )").Trim()
    if ($downloaded -ne $probePayload) {
        throw "Contenu téléchargé inattendu lors du test compte dédié."
    }

    $r = Invoke-Mc -Arguments @("rm", "--force", "mlflow/$Bucket/$TestObject") -McHostEnv $SvcMcHost -Quiet
    Assert-McSuccess $r "Échec suppression de l'objet de test"
    $TestObjectCreated = $false

    Write-Host "Initialisation MinIO MLflow terminée (bucket + compte de service vérifié)."
}
finally {
    Remove-MinioInitTemps
}
