$ErrorActionPreference = "Stop"

$checkpoint = "C:\guitar-ear-data\checkpoints\guitar-ear-v0.2e-seed29.best.pt"
$sourceRoot = "C:\Users\User\youtube-music-notes\research\guitar_ear"
$python = "C:\Users\User\youtube-music-notes\research\guitar_ear\.venv\Scripts\python.exe"
$out = Join-Path $env:RUNNER_TEMP "phase2e-recovery"
$filesOut = Join-Path $out "recovered-files"
New-Item -ItemType Directory -Force -Path $out, $filesOut | Out-Null

$status = [ordered]@{
  recovery_schema = "phase2e-recovery-v1"
  collected_at_utc = [DateTime]::UtcNow.ToString("o")
  runner_name = $env:RUNNER_NAME
  repository = $env:GITHUB_REPOSITORY
  workflow_commit = $env:GITHUB_SHA
  checkpoint_expected_path = $checkpoint
  checkpoint_found = (Test-Path -LiteralPath $checkpoint)
  python_expected_path = $python
  python_found = (Test-Path -LiteralPath $python)
  source_root = $sourceRoot
  source_root_found = (Test-Path -LiteralPath $sourceRoot)
  raw_datasets_uploaded = $false
}

git log -n 30 --date=iso-strict --pretty=format:"%H|%ad|%s" |
  Out-File -Encoding utf8 (Join-Path $out "private-repo-git-log.txt")
git status --short |
  Out-File -Encoding utf8 (Join-Path $out "private-repo-git-status.txt")
git diff --binary |
  Out-File -Encoding utf8 (Join-Path $out "private-repo-working-tree.patch")
git diff --cached --binary |
  Out-File -Encoding utf8 (Join-Path $out "private-repo-index.patch")

if (Test-Path -LiteralPath $sourceRoot) {
  Push-Location $sourceRoot
  try {
    git rev-parse HEAD 2>&1 | Out-File -Encoding utf8 (Join-Path $out "product-source-head.txt")
    git status --short 2>&1 | Out-File -Encoding utf8 (Join-Path $out "product-source-status.txt")
    git log -n 30 --date=iso-strict --pretty=format:"%H|%ad|%s" 2>&1 |
      Out-File -Encoding utf8 (Join-Path $out "product-source-git-log.txt")
    git diff --binary 2>&1 | Out-File -Encoding utf8 (Join-Path $out "product-source-working-tree.patch")
    git diff --cached --binary 2>&1 | Out-File -Encoding utf8 (Join-Path $out "product-source-index.patch")
  } finally {
    Pop-Location
  }
}

$inventory = @()
if (Test-Path -LiteralPath $checkpoint) {
  Copy-Item -LiteralPath $checkpoint -Destination (Join-Path $filesOut (Split-Path $checkpoint -Leaf)) -Force
}

$scanRoots = @(
  "C:\guitar-ear-data\checkpoints",
  $sourceRoot,
  $env:GITHUB_WORKSPACE
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }

$allowedExtensions = @(
  ".pt", ".pth", ".ckpt", ".onnx", ".json", ".jsonl", ".csv",
  ".txt", ".log", ".md", ".py", ".ps1", ".yml", ".yaml", ".toml"
)

foreach ($root in $scanRoots) {
  Get-ChildItem -LiteralPath $root -File -Recurse -ErrorAction SilentlyContinue |
    Where-Object {
      $_.FullName -notmatch "\\.venv\\" -and
      $_.FullName -notmatch "\\cache16k\\" -and
      $_.Length -le 250MB -and
      $allowedExtensions -contains $_.Extension.ToLowerInvariant() -and
      ($_.FullName -match "(?i)phase.?2e|v0\.2e|seed.?29|rhythm")
    } |
    ForEach-Object {
      $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
      $inventory += [pscustomobject]@{
        path = $_.FullName
        bytes = $_.Length
        last_write_utc = $_.LastWriteTimeUtc.ToString("o")
        sha256 = $hash
        copied = $true
      }
      Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $filesOut ($hash.Substring(0, 12) + "-" + $_.Name)) -Force
    }
}

foreach ($root in @($sourceRoot, $env:GITHUB_WORKSPACE)) {
  if (-not $root -or -not (Test-Path -LiteralPath $root)) { continue }
  Get-ChildItem -LiteralPath $root -File -Recurse -ErrorAction SilentlyContinue |
    Where-Object {
      $_.FullName -notmatch "\\.venv\\" -and
      $_.Length -le 10MB -and
      @(".py", ".ps1", ".yml", ".yaml", ".json", ".md", ".txt") -contains $_.Extension.ToLowerInvariant()
    } |
    ForEach-Object {
      $hit = Select-String -LiteralPath $_.FullName -Pattern "phase.?2e|v0\.2e|seed.?29|rhythm_features|rhythm_encoder" -Quiet -ErrorAction SilentlyContinue
      if ($hit) {
        $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        if (-not ($inventory | Where-Object { $_.sha256 -eq $hash })) {
          $inventory += [pscustomobject]@{
            path = $_.FullName
            bytes = $_.Length
            last_write_utc = $_.LastWriteTimeUtc.ToString("o")
            sha256 = $hash
            copied = $true
          }
          Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $filesOut ($hash.Substring(0, 12) + "-" + $_.Name)) -Force
        }
      }
    }
}

$inventory | Sort-Object path |
  ConvertTo-Json -Depth 5 |
  Out-File -Encoding utf8 (Join-Path $out "recovered-file-inventory.json")

$manifestRecords = @()
foreach ($manifest in @(
  "C:\guitar-ear-data\guitarset.jsonl",
  "C:\guitar-ear-data\guitarset.cached.jsonl"
)) {
  if (Test-Path -LiteralPath $manifest) {
    $item = Get-Item -LiteralPath $manifest
    $manifestRecords += [pscustomobject]@{
      path = $manifest
      bytes = $item.Length
      last_write_utc = $item.LastWriteTimeUtc.ToString("o")
      sha256 = (Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash.ToLowerInvariant()
    }
  }
}
$manifestRecords | ConvertTo-Json -Depth 4 |
  Out-File -Encoding utf8 (Join-Path $out "dataset-manifest-hashes.json")

if (Test-Path -LiteralPath $python) {
  & $python --version 2>&1 | Out-File -Encoding utf8 (Join-Path $out "python-version.txt")
  & $python -m pip freeze 2>&1 | Out-File -Encoding utf8 (Join-Path $out "python-freeze.txt")
}

$status.recovered_file_count = @($inventory).Count
$status | ConvertTo-Json -Depth 5 |
  Out-File -Encoding utf8 (Join-Path $out "recovery-status.json")

"output_dir=$out" | Out-File -FilePath $env:GITHUB_OUTPUT -Encoding utf8 -Append
"checkpoint_found=$($status.checkpoint_found.ToString().ToLowerInvariant())" |
  Out-File -FilePath $env:GITHUB_OUTPUT -Encoding utf8 -Append
