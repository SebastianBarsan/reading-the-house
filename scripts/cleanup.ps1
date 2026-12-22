<#
Free disk space used by the project's data. Shows what will be deleted and
asks before deleting anything. Everything can be rebuilt from the scripts.

  .\scripts\cleanup.ps1 -Download   # delete the downloaded .bz2 dump (~1.5 GB)
  .\scripts\cleanup.ps1 -Database   # drop the openparliament database (~10-15 GB)
  .\scripts\cleanup.ps1 -All        # both, plus every file under DATA_DIR
#>
param([switch]$Download, [switch]$Database, [switch]$All)

$repo = Split-Path $PSScriptRoot -Parent
$cfg = @{}
Get-Content "$repo\.env" | Where-Object { $_ -match '^\s*[A-Z_]+=' } | ForEach-Object {
    $k, $v = $_.TrimStart([char]0xFEFF) -split '=', 2; $cfg[$k.Trim()] = $v.Trim() }
$dataDir = $cfg['DATA_DIR']
$psql = "C:\Program Files\PostgreSQL\17\bin\psql.exe"

function Confirm-Step($msg) { (Read-Host "$msg [y/N]") -match '^(y|yes)$' }
function Get-SizeGB($path) {
    if (-not (Test-Path $path)) { return 0 }
    [math]::Round(((Get-ChildItem $path -Recurse -File -Force | Measure-Object Length -Sum).Sum) / 1GB, 2) }

if (-not ($Download -or $Database -or $All)) { Get-Help $MyInvocation.MyCommand.Path; return }

if ($Download -or $All) {
    $dump = Join-Path $dataDir 'raw\openparliament.public.sql.bz2'
    if (Test-Path $dump) {
        if (Confirm-Step "Delete $dump ($(Get-SizeGB $dump) GB)?") { Remove-Item $dump -Confirm:$false; "Deleted." }
    } else { "No dump file at $dump." }
}

if ($Database -or $All) {
    $env:PGPASSWORD = $cfg['PG_SUPERPASSWORD']
    $db = $cfg['PGDATABASE']
    $size = & $psql -X -h localhost -U postgres -d postgres -tAc "select pg_size_pretty(pg_database_size('$db')) from pg_database where datname='$db'"
    if ($size) {
        if (Confirm-Step "Drop database '$db' ($size)?") {
            & $psql -X -h localhost -U postgres -d postgres -c "DROP DATABASE `"$db`" WITH (FORCE);"
        }
    } else { "No database named '$db'." }
}

if ($All) {
    $keep = Join-Path $dataDir 'pgdata'
    $items = Get-ChildItem $dataDir -Force | Where-Object { $_.FullName -ne $keep }
    if ($items) {
        $items | ForEach-Object { "  $($_.FullName)  ($(Get-SizeGB $_.FullName) GB)" }
        if (Confirm-Step "Delete all of the above (Parquet files, models, logs)?") {
            $items | Remove-Item -Recurse -Force -Confirm:$false; "Deleted." }
    }
    ""
    "PostgreSQL itself is still installed. To remove it and its data folder:"
    "  winget uninstall PostgreSQL.PostgreSQL.17"
    "  Remove-Item -Recurse -Force '$keep'"
}
