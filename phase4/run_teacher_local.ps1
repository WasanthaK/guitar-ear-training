$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$python = 'C:\Users\User\youtube-music-notes\research\guitar_ear\.venv\Scripts\python.exe'
if (!(Test-Path $python)) {
    $python = (Get-Command python -ErrorAction Stop).Source
}

$ollamaHost = 'http://127.0.0.1:11434'
$model = 'qwen3.8:27b'
$outDir = 'C:\guitar-ear-data\phase4'
$outFile = Join-Path $outDir 'teacher-smoke.json'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

Write-Host '=== Phase 4 Guitar Teacher ==='
Write-Host "Repo: $repoRoot"
Write-Host "Python: $python"
Write-Host "Ollama: $ollamaHost"
Write-Host "Requested model: $model"
Write-Host ''

Write-Host 'GPU before teacher run:'
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader

Write-Host ''
Write-Host 'Available Ollama models:'
$tags = Invoke-RestMethod -Uri "$ollamaHost/api/tags" -Method Get -TimeoutSec 20
$tags.models | ForEach-Object { Write-Host (" - " + $_.name) }

Push-Location $repoRoot
try {
    & $python phase4\teacher_smoke_v2.py `
        --fixture phase4\fixtures\guitar_only_30_34.json `
        --output $outFile `
        --model $model `
        --host $ollamaHost
    if ($LASTEXITCODE -ne 0) { throw "Teacher script failed with exit code $LASTEXITCODE" }
}
finally {
    Pop-Location
}

$r = Get-Content $outFile -Raw | ConvertFrom-Json
Write-Host ''
Write-Host '=== Teacher summary ==='
Write-Host ("Model: " + $r.model)
Write-Host ("Controlled gesture: " + $r.controlled.output.gesture)
Write-Host ("Controlled checks: " + ($r.controlled.checks | ConvertTo-Json -Compress))
Write-Host ("Real gesture: " + $r.real_window.output.gesture)
Write-Host ("Real decisions: " + ($r.real_window.decision_counts | ConvertTo-Json -Compress))
Write-Host ("Real roles: " + ($r.real_window.role_counts | ConvertTo-Json -Compress))
Write-Host ("Real teacher confidence: " + $r.real_window.output.confidence)
Write-Host ("Teacher chunks: " + $r.real_window.metrics.chunk_count)
Write-Host ("Saved: " + $outFile)
Write-Host ''
Write-Host 'GPU after teacher run (model is requested to unload after the final call):'
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader