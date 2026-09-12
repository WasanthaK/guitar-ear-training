from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path


RECORD_ID = 4603844
EXPECTED_NAME = 'babyslakh_16k.zip'
EXPECTED_MD5 = 'ea1797fc57689a0e33c759c17a2292f5'


def md5_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open('rb') as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def discover_download_url() -> str:
    api_url = f'https://zenodo.org/api/records/{RECORD_ID}'
    with urllib.request.urlopen(api_url, timeout=60) as response:
        payload = json.load(response)
    for item in payload.get('files', []):
        if item.get('key') == EXPECTED_NAME:
            links = item.get('links') or {}
            url = links.get('content') or links.get('self')
            if url:
                return str(url)
    raise RuntimeError(f'Could not find {EXPECTED_NAME} in Zenodo record {RECORD_ID}')


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'guitar-ear-training/phase2d'})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open('wb') as output:
        total = response.headers.get('Content-Length')
        total_bytes = int(total) if total else None
        copied = 0
        while True:
            chunk = response.read(4 * 1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            copied += len(chunk)
            if copied and copied % (128 * 1024 * 1024) < len(chunk):
                if total_bytes:
                    print(f'downloaded={copied / 1024**2:.1f}MiB/{total_bytes / 1024**2:.1f}MiB', flush=True)
                else:
                    print(f'downloaded={copied / 1024**2:.1f}MiB', flush=True)
    tmp.replace(target)


def has_tracks(dest: Path) -> bool:
    return any(p.is_dir() and (p / 'metadata.yaml').exists() and (p / 'stems').is_dir() for p in dest.rglob('Track*'))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dest', required=True)
    parser.add_argument('--keep-zip', action='store_true')
    args = parser.parse_args()

    dest = Path(args.dest)
    if has_tracks(dest):
        print(f'BabySlakh already prepared at {dest}', flush=True)
        return

    dest.mkdir(parents=True, exist_ok=True)
    archive = dest.parent / EXPECTED_NAME
    if not archive.exists():
        url = discover_download_url()
        print(f'downloading={url}', flush=True)
        download(url, archive)
    else:
        print(f'using_existing_archive={archive}', flush=True)

    actual_md5 = md5_file(archive)
    print(f'md5={actual_md5}', flush=True)
    if actual_md5.lower() != EXPECTED_MD5:
        raise RuntimeError(f'MD5 mismatch for {archive}: expected {EXPECTED_MD5}, got {actual_md5}')

    print(f'extracting={archive} -> {dest}', flush=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(dest)

    if not has_tracks(dest):
        raise RuntimeError(f'No BabySlakh Track directories found after extracting {archive}')

    tracks = sorted({p.resolve() for p in dest.rglob('Track*') if p.is_dir() and (p / 'metadata.yaml').exists()})
    print(f'track_count={len(tracks)}', flush=True)
    if len(tracks) < 20:
        raise RuntimeError(f'Expected at least 20 BabySlakh tracks, found {len(tracks)}')

    if not args.keep_zip:
        archive.unlink(missing_ok=True)
        print(f'deleted_archive={archive}', flush=True)


if __name__ == '__main__':
    main()
