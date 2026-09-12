from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def cache_name(source: Path) -> str:
    digest = hashlib.sha1(str(source).encode('utf-8')).hexdigest()[:10]
    return f'{source.stem}-{digest}.wav'


def valid_cache(path: Path, sample_rate: int) -> bool:
    if not path.exists():
        return False
    try:
        with wave.open(str(path), 'rb') as handle:
            return (
                handle.getnchannels() == 1
                and handle.getsampwidth() == 2
                and handle.getframerate() == sample_rate
                and handle.getcomptype() == 'NONE'
                and handle.getnframes() > 0
            )
    except (wave.Error, EOFError, OSError):
        return False


def convert(source: Path, dest: Path, sample_rate: int) -> tuple[str, bool]:
    if valid_cache(dest, sample_rate):
        return str(dest), False

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.tmp.wav')
    if tmp.exists():
        tmp.unlink()

    cmd = [
        'ffmpeg', '-y', '-v', 'error', '-i', str(source),
        '-ac', '1', '-ar', str(sample_rate), '-c:a', 'pcm_s16le', str(tmp),
    ]
    subprocess.run(cmd, check=True)
    if not valid_cache(tmp, sample_rate):
        raise RuntimeError(f'Invalid cache output for {source}')
    os.replace(tmp, dest)
    return str(dest), True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--out-manifest', required=True)
    parser.add_argument('--sample-rate', type=int, default=16000)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    source_manifest = Path(args.manifest)
    cache_dir = Path(args.cache_dir)
    out_manifest = Path(args.out_manifest)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in source_manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
    jobs: dict = {}
    resolved: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for row in rows:
            source = Path(row['audio'])
            dest = cache_dir / cache_name(source)
            key = str(source)
            if key not in resolved and key not in jobs.values():
                future = pool.submit(convert, source, dest, args.sample_rate)
                jobs[future] = key

        converted = 0
        for future in as_completed(jobs):
            key = jobs[future]
            dest, did_convert = future.result()
            resolved[key] = dest
            converted += int(did_convert)
            if len(resolved) % 25 == 0 or len(resolved) == len(jobs):
                print(f'cached {len(resolved)}/{len(jobs)} files (new={converted})', flush=True)

    rewritten = []
    for row in rows:
        row = dict(row)
        row['audio'] = resolved[str(Path(row['audio']))]
        rewritten.append(row)

    tmp_manifest = out_manifest.with_suffix(out_manifest.suffix + '.tmp')
    with tmp_manifest.open('w', encoding='utf-8') as handle:
        for row in rewritten:
            handle.write(json.dumps(row) + '\n')
    os.replace(tmp_manifest, out_manifest)

    print(f'wrote {len(rewritten)} cached rows to {out_manifest}')
    print(f'cache directory: {cache_dir}')


if __name__ == '__main__':
    main()
