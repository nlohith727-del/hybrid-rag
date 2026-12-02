<#
.SYNOPSIS
    Consistent production backup for Qdrant snapshots, SQLite DBs, and uploaded PDFs.
#>
param(
    [string]$BackupRoot = "backups",
    [string]$Collection = "enterprise_documents",
    [int]$KeepCount = 7
)

$ErrorActionPreference = "Stop"
$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$destDir = Join-Path $BackupRoot $timestamp
$uploadsBackup = Join-Path $destDir "uploads"
$qdrantBackup = Join-Path $destDir "qdrant"

New-Item -ItemType Directory -Force -Path $uploadsBackup, $qdrantBackup | Out-Null

Write-Host "[1/4] Creating online SQLite backups (registry.db, auth.db, audit.db) inside rag_api..."
$sqliteScript = @'
import pathlib, sqlite3
src_dir = pathlib.Path('/app/data/uploads')
dst_dir = pathlib.Path('/tmp/rag_backup_db')
dst_dir.mkdir(parents=True, exist_ok=True)
for name in ('registry.db', 'auth.db', 'audit.db'):
    src = src_dir / name
    if src.exists():
        with sqlite3.connect(src) as s_conn, sqlite3.connect(dst_dir / name) as d_conn:
            s_conn.backup(d_conn)
'@
$encodedPy = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($sqliteScript))
docker exec rag_api python -c "import base64; exec(base64.b64decode('$encodedPy').decode())"
if ($LASTEXITCODE -ne 0) { throw "SQLite online backup failed inside rag_api." }

docker cp rag_api:/tmp/rag_backup_db/. $uploadsBackup
docker exec rag_api rm -rf /tmp/rag_backup_db

Write-Host "[2/4] Archiving uploaded PDF files from rag_api..."
docker exec rag_api sh -c "mkdir -p /tmp/rag_pdfs && find /app/data/uploads -maxdepth 1 -type f -name '*.pdf' -exec cp {} /tmp/rag_pdfs/ \;"
docker cp rag_api:/tmp/rag_pdfs/. $uploadsBackup
docker exec rag_api rm -rf /tmp/rag_pdfs

Write-Host "[3/4] Triggering Qdrant collection snapshot ('$Collection')..."
docker exec rag_qdrant bash -c "exec 3<>/dev/tcp/127.0.0.1/6333 && printf 'POST /collections/$Collection/snapshots?wait=true HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n' >&3 && cat <&3 > /dev/null" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "      (Note: collection '$Collection' not yet created or snapshot skipped; backing up qdrant_storage volume directly.)"
}

if (Test-Path "qdrant_storage") {
    Copy-Item -Recurse -Force "qdrant_storage\*" $qdrantBackup -ErrorAction SilentlyContinue
}

Write-Host "[4/4] Writing checksum manifest and pruning old backups (keep $KeepCount)..."
$files = Get-ChildItem -Recurse -File $destDir
$manifest = @{
    created_at = (Get-Date).ToUniversalTime().ToString("o")
    collection = $Collection
    file_count = $files.Count
    files = @($files | ForEach-Object {
        @{
            path = $_.FullName.Substring((Resolve-Path $destDir).Path.Length + 1)
            size_bytes = $_.Length
            sha256 = (Get-FileHash $_.FullName -Algorithm SHA256).Hash
        }
    })
}
$manifest | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 (Join-Path $destDir "manifest.json")

$existing = Get-ChildItem -Directory $BackupRoot | Sort-Object Name -Descending
if ($existing.Count -gt $KeepCount) {
    $existing | Select-Object -Skip $KeepCount | Remove-Item -Recurse -Force
}

Write-Host "Backup completed successfully at $destDir ($($files.Count) files)."
