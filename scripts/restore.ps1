<#
.SYNOPSIS
    Restore SQLite databases, uploaded PDFs, and Qdrant storage from a backup directory.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$BackupDir
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path $BackupDir)) {
    throw "Backup directory '$BackupDir' does not exist."
}

$uploadsSrc = Join-Path $BackupDir "uploads"
$qdrantSrc = Join-Path $BackupDir "qdrant"

Write-Host "[1/3] Stopping API container before restoring SQLite & PDF state..."
docker compose stop api | Out-Null

if (Test-Path $uploadsSrc) {
    Write-Host "[2/3] Copying SQLite databases and PDFs into rag_api volume..."
    docker compose start api | Out-Null
    docker cp "$uploadsSrc\." rag_api:/app/data/uploads/
}

if (Test-Path $qdrantSrc) {
    Write-Host "[3/3] Restoring Qdrant storage volume and restarting stack..."
    docker compose stop qdrant | Out-Null
    New-Item -ItemType Directory -Force -Path "qdrant_storage" | Out-Null
    Copy-Item -Recurse -Force "$qdrantSrc\*" "qdrant_storage\"
}

docker compose restart qdrant api
Write-Host "Restore from '$BackupDir' completed."
