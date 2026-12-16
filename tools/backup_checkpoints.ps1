# S2-05: back up the PC's checkpoints and calibration files to a bucket.
# Run by hand on the PC, never from a workflow. See docs/BACKUP.md.
#
#   $env:GEAR_BACKUP_REMOTE = "r2:my-bucket/guitar-ear"   # your rclone remote
#   .\tools\backup_checkpoints.ps1                       # copy + write backups\checkpoints.sha256.txt
#   .\tools\backup_checkpoints.ps1 -Verify               # restore one file and check its hash
#   .\tools\backup_checkpoints.ps1 -DryRun               # list what would be copied
param(
  [string]$Remote = $env:GEAR_BACKUP_REMOTE,
  [switch]$Verify,
  [switch]$DryRun,
  [string]$File,
  [string]$Python
)
$ErrorActionPreference = "Stop"

if (-not $Remote) { throw "Set GEAR_BACKUP_REMOTE (for example r2:my-bucket/guitar-ear) or pass -Remote." }
if (-not (Get-Command rclone -ErrorAction SilentlyContinue)) { throw "rclone is not installed. See docs/BACKUP.md." }

if (-not $Python) {
  $venv = "C:\guitar-ear-data\venvs\youtube-music-notes-py311\Scripts\python.exe"
  $Python = if (Test-Path $venv) { $venv } else { "python" }
}

$repo = Split-Path -Parent $PSScriptRoot
Push-Location $repo
try {
  $cmd = if ($Verify) { "verify" } else { "backup" }
  $pyArgs = @("-m", "guitar_ear.backup_checkpoints", $cmd, "--remote", $Remote)
  if ($DryRun) { $pyArgs += "--dry-run" }
  if ($File) { $pyArgs += @("--file", $File) }
  & $Python @pyArgs
  if ($LASTEXITCODE -ne 0) { throw "backup_checkpoints.py exited with $LASTEXITCODE" }
} finally {
  Pop-Location
}
