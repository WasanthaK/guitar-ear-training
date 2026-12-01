from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path


RECORD_ID = 3371780
ZENODO_API = f'https://zenodo.org/api/records/{RECORD_ID}'
WANTED = {'annotation.zip', 'audio_mono-mic.zip'}
USER_AGENT = 'guitar-ear-training/eval'
TIMEOUT_SECONDS = 120


def _request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={'User-Agent': USER_AGENT})


def _with_retries(action, what: str, retries: int):
    for attempt in range(1, retries + 1):
        try:
            return action()
        except Exception as exc:  # network errors, HTTP 429/5xx
            if attempt == retries:
                raise
            wait = min(300, 30 * attempt)
            print(f'{what} failed ({exc}); retry {attempt}/{retries - 1} in {wait} s', flush=True)
            time.sleep(wait)


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, retries: int = 1) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        print(f'using existing {target}')
        return
    print(f'downloading {target.name}...', flush=True)
    tmp = target.with_suffix(target.suffix + '.part')

    def fetch() -> None:
        with urllib.request.urlopen(_request(url), timeout=TIMEOUT_SECONDS) as response, tmp.open('wb') as handle:
            shutil.copyfileobj(response, handle, 4 * 1024 * 1024)

    _with_retries(fetch, f'download {target.name}', retries)
    tmp.replace(target)
    print(f'downloaded {target.name}: {target.stat().st_size / 1024**2:.1f} MiB', flush=True)


def already_extracted(dest: Path) -> bool:
    return any(dest.rglob('*.jams')) and any(dest.rglob('*_mic.wav'))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dest', default='data/GuitarSet')
    parser.add_argument('--keep-zips', action='store_true')
    parser.add_argument('--retries', type=int, default=1,
                        help='attempts per request (hosted CI uses 4; default 1 = previous behaviour)')
    parser.add_argument('--skip-if-present', action='store_true',
                        help='do nothing when .jams and *_mic.wav files already exist under --dest')
    args = parser.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    if args.skip_if_present and already_extracted(dest):
        print(f'GuitarSet already extracted under {dest.resolve()}')
        return

    def fetch_record() -> dict:
        with urllib.request.urlopen(_request(ZENODO_API), timeout=TIMEOUT_SECONDS) as response:
            return json.load(response)

    record = _with_retries(fetch_record, 'Zenodo record lookup', args.retries)

    files = {entry['key']: entry for entry in record.get('files', [])}
    missing = WANTED - files.keys()
    if missing:
        raise RuntimeError(f'Zenodo record missing expected files: {sorted(missing)}')

    for name in sorted(WANTED):
        entry = files[name]
        links = entry.get('links') or {}
        url = links.get('content') or links['self']
        zip_path = dest / name
        download(url, zip_path, args.retries)
        checksum = str(entry.get('checksum') or '')
        if checksum.startswith('md5:'):
            actual = md5_file(zip_path)
            if actual != checksum[4:].lower():
                zip_path.unlink(missing_ok=True)
                raise RuntimeError(f'MD5 mismatch for {name}: expected {checksum[4:]}, got {actual}')
            print(f'md5 ok {name} {actual}', flush=True)
        print(f'extracting {name}...')
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(dest)
        if not args.keep_zips:
            zip_path.unlink(missing_ok=True)

    print(f'GuitarSet training material ready under {dest.resolve()}')


if __name__ == '__main__':
    main()
