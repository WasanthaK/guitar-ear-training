# Checkpoint backup (S2-05)

The trained checkpoints and calibration files exist only on the PC. This copies them to a storage bucket and keeps a list of their SHA-256 hashes in git, so a lost disk can be recovered and checked.

## What is copied

Every `.pt`, `.pth`, `.ckpt`, `.onnx`, `.safetensors` and `.json` file under:

| Label in the bucket | Folder on the PC |
|---|---|
| `guitar-ear-data/` | `C:\guitar-ear-data\checkpoints` (Guitar Ear checkpoints and calibration) |
| `guitar-ear-sep/` | `D:\guitar-ear-sep\checkpoints` (separator checkpoints) |

A missing folder is skipped. Datasets are not copied; they can be downloaded again.

`backups/checkpoints.sha256.txt` gets one line per file: its SHA-256 and its name in the bucket. It holds no bucket name, path on the PC or credential, so it is safe to commit.

## One-time setup (owner)

1. Choose a bucket. Any provider rclone supports works, for example Cloudflare R2, Backblaze B2, AWS S3, Google Cloud Storage or Google Drive.
2. Install rclone on the PC (`winget install Rclone.Rclone`), and run `rclone config` to add a remote for the bucket, for example one named `r2`.
   - Keep the keys in rclone's config file or in `RCLONE_CONFIG_<NAME>_*` environment variables, never in this repo.
3. Set the destination for this session: `$env:GEAR_BACKUP_REMOTE = "r2:my-bucket/guitar-ear"`.

## Run

From the repo root, in PowerShell on the PC:

```powershell
.\tools\backup_checkpoints.ps1 -DryRun   # list what would be copied
.\tools\backup_checkpoints.ps1           # copy, and write backups\checkpoints.sha256.txt
.\tools\backup_checkpoints.ps1 -Verify   # restore one file to a temp folder and check its hash
git add backups/checkpoints.sha256.txt; git commit -m "S2-05: checkpoint hash list"
```

`-Verify` restores a calibration file by default. Pass `-File "guitar-ear-data/<name>"` to check another one.

Done when the hash list is committed and `-Verify` prints `ok:`.

Run it by hand only. No workflow calls it, so a push can never start an upload from the PC's runner.
