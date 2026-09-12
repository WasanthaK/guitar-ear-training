from __future__ import annotations

import argparse
import os
import tarfile
import urllib.request
from pathlib import Path


# Magenta's published NSynth download integrations use these HTTP endpoints.
# The legacy download.magenta.tensorflow.org HTTPS endpoint currently presents
# a hostname-mismatched certificate on the Windows runner, so do not disable
# certificate verification; use the official HTTP transport instead.
ARCHIVES = {
    'valid': 'http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-valid.jsonwav.tar.gz',
    'test': 'http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-test.jsonwav.tar.gz',
}


def download(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        print(f'reusing archive {destination} ({destination.stat().st_size} bytes)', flush=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + '.part')
    if tmp.exists():
        tmp.unlink()
    print(f'downloading {url} -> {destination}', flush=True)
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, destination)
    print(f'downloaded {destination} ({destination.stat().st_size} bytes)', flush=True)


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as handle:
        base = destination.resolve()
        members = handle.getmembers()
        for member in members:
            target = (destination / member.name).resolve()
            if base not in target.parents and target != base:
                raise RuntimeError(f'unsafe tar member: {member.name}')
        handle.extractall(destination)
    print(f'extracted {archive.name} -> {destination}', flush=True)


def split_ready(root: Path, split: str) -> bool:
    candidates = list(root.rglob(f'nsynth-{split}/examples.json'))
    return bool(candidates) and any((p.parent / 'audio').is_dir() for p in candidates)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dest', required=True)
    parser.add_argument('--keep-archives', action='store_true')
    args = parser.parse_args()

    root = Path(args.dest)
    downloads = root / 'downloads'
    root.mkdir(parents=True, exist_ok=True)

    for split, url in ARCHIVES.items():
        if split_ready(root, split):
            print(f'nsynth-{split} already extracted; skipping download', flush=True)
            continue
        archive = downloads / Path(url).name
        download(url, archive)
        safe_extract(archive, root)
        if not split_ready(root, split):
            raise RuntimeError(f'nsynth-{split} extraction did not produce examples.json + audio directory')
        if not args.keep_archives:
            archive.unlink(missing_ok=True)

    for split in ARCHIVES:
        examples = list(root.rglob(f'nsynth-{split}/examples.json'))
        if len(examples) != 1:
            raise RuntimeError(f'expected one examples.json for nsynth-{split}, found {len(examples)}')
        audio_dir = examples[0].parent / 'audio'
        wav_count = sum(1 for _ in audio_dir.glob('*.wav'))
        print(f'nsynth-{split}: examples={examples[0]} wav_files={wav_count}', flush=True)


if __name__ == '__main__':
    main()
