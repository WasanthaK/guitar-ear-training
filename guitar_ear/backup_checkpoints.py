"""S2-05: back up checkpoints and calibration files off the PC.

Copies model files from the checkpoint folders to an rclone remote (any
bucket rclone supports: S3, R2, B2, GCS, Azure, Google Drive ...) and writes
a hash list (file names and SHA-256 only) for committing.

    python -m guitar_ear.backup_checkpoints backup  --remote r2:my-bucket/guitar-ear
    python -m guitar_ear.backup_checkpoints verify  --remote r2:my-bucket/guitar-ear \
        --file guitar-ear-data/guitar-ear-v0.2d-calibration.json

The remote can also come from GEAR_BACKUP_REMOTE. Bucket credentials are never
passed on the command line: rclone reads them from its own environment
variables (RCLONE_CONFIG_<NAME>_...) or its config file. Datasets are not
backed up; they can be downloaded again. A remote that is a plain local folder
is copied without rclone (used by the tests).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_SOURCES = {
    "guitar-ear-data": r"C:\guitar-ear-data\checkpoints",
    "guitar-ear-sep": r"D:\guitar-ear-sep\checkpoints",
}
MODEL_SUFFIXES = {".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".json"}
HASH_LIST = Path(__file__).resolve().parent.parent / "backups" / "checkpoints.sha256.txt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect(sources: dict[str, Path]) -> list[tuple[str, Path]]:
    """(label/relative/posix/path, absolute path) for every model file, sorted."""
    files = []
    for label, root in sources.items():
        if not root.is_dir():
            print(f"skip: {label} ({root}) not found")
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in MODEL_SUFFIXES:
                files.append((f"{label}/{p.relative_to(root).as_posix()}", p))
    return sorted(files)


def is_local(remote: str) -> bool:
    # "r2:bucket/x" is rclone; "C:\x" (drive letter) and plain paths are local.
    head = remote.split(":", 1)[0]
    return ":" not in remote or len(head) == 1


def copy_to_remote(path: Path, remote: str, name: str, dry_run: bool) -> None:
    if is_local(remote):
        dest = Path(remote) / name
        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
        return
    cmd = ["rclone", "copyto", "--checksum", str(path), f"{remote.rstrip('/')}/{name}"]
    if dry_run:
        cmd.insert(1, "--dry-run")
    subprocess.run(cmd, check=True)


def copy_from_remote(remote: str, name: str, dest: Path) -> None:
    if is_local(remote):
        shutil.copy2(Path(remote) / name, dest)
        return
    subprocess.run(["rclone", "copyto", f"{remote.rstrip('/')}/{name}", str(dest)], check=True)


def read_hash_list(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(None, 1)
            out[name.strip()] = digest
    return out


def backup(sources: dict[str, Path], remote: str, hash_list: Path, dry_run: bool = False) -> list[str]:
    files = collect(sources)
    if not files:
        raise SystemExit("no model files found in any source folder")
    lines = []
    for name, path in files:
        digest = sha256(path)
        print(f"{'would copy' if dry_run else 'copy'}: {name} ({path.stat().st_size} bytes)")
        copy_to_remote(path, remote, name, dry_run)
        lines.append(f"{digest}  {name}")
    if not dry_run:
        hash_list.parent.mkdir(parents=True, exist_ok=True)
        hash_list.write_text(
            "# S2-05 checkpoint backup: SHA-256 and name of each file copied off the PC.\n"
            "# Written by guitar_ear/backup_checkpoints.py. No bucket name or credentials here.\n"
            + "\n".join(lines) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {hash_list} ({len(lines)} files)")
    return lines


def verify(remote: str, name: str, hash_list: Path) -> bool:
    expected = read_hash_list(hash_list).get(name)
    if expected is None:
        raise SystemExit(f"{name} is not in {hash_list}")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / Path(name).name
        copy_from_remote(remote, name, dest)
        got = sha256(dest)
    ok = got == expected
    print(f"{'ok' if ok else 'MISMATCH'}: {name} restored, sha256 {got[:12]} (expected {expected[:12]})")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["backup", "verify"])
    ap.add_argument("--remote", default=os.environ.get("GEAR_BACKUP_REMOTE"),
                    help="rclone remote and path, e.g. r2:bucket/guitar-ear (or GEAR_BACKUP_REMOTE)")
    ap.add_argument("--source", action="append", default=[], metavar="LABEL=PATH",
                    help="folder to back up; repeatable (default: the PC's two checkpoint folders)")
    ap.add_argument("--hash-list", type=Path, default=HASH_LIST)
    ap.add_argument("--file", help="verify: the name of one file in the hash list to restore and check")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not a.remote:
        ap.error("set --remote or GEAR_BACKUP_REMOTE")
    if a.command == "backup":
        pairs = [s.split("=", 1) for s in a.source] or list(DEFAULT_SOURCES.items())
        backup({k: Path(v) for k, v in pairs}, a.remote, a.hash_list, a.dry_run)
        return 0
    if not a.file:
        names = list(read_hash_list(a.hash_list))
        a.file = min(names, key=lambda n: (not n.endswith(".json"), n))  # smallest likely: a calibration file
    return 0 if verify(a.remote, a.file, a.hash_list) else 1


if __name__ == "__main__":
    sys.exit(main())
