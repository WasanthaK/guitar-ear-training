"""Download Slakh2100-redux (Zenodo 4599666) for the separator (docs/SEPARATOR_PLAN.md 2.1, 2.3).

Resumable (HTTP Range), retried, md5-verified. The archive is NOT extracted:
`prepare_sep_cache.py` streams it. Same style as `download_babyslakh.py`.

Usage (PowerShell, PC runner; all paths are arguments, nothing is hardcoded):
    & $Py guitar_ear\\download_slakh.py --out D:\\guitar-ear-sep\\downloads --skip-if-present

Source (checked 2 Dec 2026): https://zenodo.org/record/4599666, one file
`slakh2100_flac_redux.tar.gz`, 104.3 GB, md5 f4b71b6c45ac9b506f59788456b3f0c4, CC BY 4.0.
The same URL and md5 are used by mirdata's slakh loader (remote `slakh2100-redux`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import threading
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

RECORD_ID = 4599666
EXPECTED_NAME = 'slakh2100_flac_redux.tar.gz'
EXPECTED_MD5 = 'f4b71b6c45ac9b506f59788456b3f0c4'
# Zenodo shows "104.3 GB" (decimal). Used only for a free-space check before downloading;
# the exact byte count comes from the Zenodo API / Content-Range at run time.
APPROX_BYTES = 104_300_000_000
FALLBACK_URL = f'https://zenodo.org/records/{RECORD_ID}/files/{EXPECTED_NAME}?download=1'
USER_AGENT = 'guitar-ear-training/separator-p0'
TIMEOUT_SECONDS = 120
CHUNK = 8 * 1024 * 1024
LOG_EVERY_BYTES = 1024 ** 3  # one progress line per GiB


def log(msg: str) -> None:
    print(msg, flush=True)


def md5_file(path: Path, chunk_size: int = CHUNK, progress: bool = False) -> str:
    digest = hashlib.md5()
    size = path.stat().st_size
    done = 0
    next_log = LOG_EVERY_BYTES * 10
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b''):
            digest.update(chunk)
            done += len(chunk)
            if progress and done >= next_log:
                log(f'md5 progress {done / 1024**3:.1f}/{size / 1024**3:.1f} GiB')
                next_log += LOG_EVERY_BYTES * 10
    return digest.hexdigest()


def with_retries(action: Callable[[], object], what: str, retries: int, base_wait: float = 30.0,
                 sleep: Callable[[float], None] = time.sleep):
    for attempt in range(1, retries + 1):
        try:
            return action()
        except Exception as exc:  # network errors, HTTP 429/5xx, truncated reads
            if attempt == retries:
                raise
            wait = min(600.0, base_wait * attempt)
            log(f'{what} failed ({type(exc).__name__}: {exc}); retry {attempt}/{retries - 1} in {wait:.0f} s')
            sleep(wait)


def zenodo_files(record_id: int, retries: int) -> dict[str, dict]:
    """{key: {'url', 'size', 'md5'}} from the Zenodo records API."""
    api_url = f'https://zenodo.org/api/records/{record_id}'

    def fetch() -> dict:
        req = urllib.request.Request(api_url, headers={'User-Agent': USER_AGENT})
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as response:
            return json.load(response)

    payload = with_retries(fetch, f'Zenodo record {record_id} lookup', retries)
    out: dict[str, dict] = {}
    for item in payload.get('files', []):
        links = item.get('links') or {}
        checksum = str(item.get('checksum') or '')
        out[str(item.get('key'))] = {
            'url': links.get('content') or links.get('self'),
            'size': int(item['size']) if item.get('size') is not None else None,
            'md5': checksum[4:].lower() if checksum.startswith('md5:') else None,
        }
    return out


def _sidecar(target: Path) -> Path:
    return target.with_name(target.name + '.verified.json')


def verified_marker_ok(target: Path, expected_md5: str) -> bool:
    """True when a previous run verified this exact file (same size and mtime) against expected_md5."""
    side = _sidecar(target)
    if not (target.exists() and side.exists()):
        return False
    try:
        info = json.loads(side.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    st = target.stat()
    return (info.get('md5') == expected_md5 and info.get('size') == st.st_size
            and abs(float(info.get('mtime', -1)) - st.st_mtime) < 2.0)


def write_verified_marker(target: Path, md5: str) -> None:
    st = target.stat()
    _sidecar(target).write_text(json.dumps({'md5': md5, 'size': st.st_size, 'mtime': st.st_mtime,
                                            'verified_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},
                                           indent=2) + '\n', encoding='utf-8')


def _fetch_range(url: str, part: Path, expected_size: int | None,
                 opener: Callable[[urllib.request.Request], object]) -> None:
    """One attempt: append to `part` from its current size. Raises on a short read."""
    have = part.stat().st_size if part.exists() else 0
    if expected_size is not None and have > expected_size:
        log(f'partial file larger than expected ({have} > {expected_size}); restarting')
        part.unlink()
        have = 0
    if expected_size is not None and have == expected_size:
        return
    headers = {'User-Agent': USER_AGENT}
    if have:
        headers['Range'] = f'bytes={have}-'
    req = urllib.request.Request(url, headers=headers)
    try:
        response_cm = opener(req)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and have:
            log('server says range not satisfiable: partial file is already complete')
            return
        raise
    with response_cm as response:  # type: ignore[attr-defined]
        status = getattr(response, 'status', None) or response.getcode()
        if have and status != 206:
            log(f'server ignored Range (HTTP {status}); restarting from byte 0')
            have = 0
            mode = 'wb'
        else:
            mode = 'ab' if have else 'wb'
        length = response.headers.get('Content-Length')
        total = expected_size
        if total is None and length is not None:
            total = have + int(length)
        if have:
            log(f'resuming at {have / 1024**3:.2f} GiB')
        copied = have
        next_log = (copied // LOG_EVERY_BYTES + 1) * LOG_EVERY_BYTES
        started = time.monotonic()
        with part.open(mode) as handle:
            while True:
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                handle.write(chunk)
                copied += len(chunk)
                if copied >= next_log:
                    rate = (copied - have) / max(1e-6, time.monotonic() - started) / 1024**2
                    tot = f'/{total / 1024**3:.1f}' if total else ''
                    log(f'downloaded {copied / 1024**3:.1f}{tot} GiB ({rate:.1f} MiB/s)')
                    next_log += LOG_EVERY_BYTES
    final = part.stat().st_size
    if total is not None and final != total:
        raise IOError(f'short read: have {final} of {total} bytes')


class RangeNotHonoured(IOError):
    """The server answered a bounded Range request with a full (HTTP 200) response."""


def retry_while_progressing(action: Callable[[], object], progress: Callable[[], int], what: str,
                            retries: int, sleep: Callable[[float], None] = time.sleep,
                            base_wait: float = 30.0, progress_wait: float = 10.0) -> object:
    """Call `action` until it succeeds. A failed attempt that still moved `progress()` forward
    does not count against the budget; only `retries` failures IN A ROW with no progress give up.
    (Zenodo drops long connections every few hundred MB; those are not real failures.)"""
    stalls = 0
    attempt = 0
    while True:
        attempt += 1
        before = progress()
        try:
            return action()
        except RangeNotHonoured:
            raise
        except Exception as exc:  # network errors, HTTP 429/5xx, truncated reads
            moved = progress() - before
            if moved > 0:
                stalls = 0
                wait = progress_wait
            else:
                stalls += 1
                if stalls >= retries:
                    raise
                wait = min(600.0, base_wait * stalls)
            log(f'{what} interrupted after {moved / 1024**2:.0f} MiB ({type(exc).__name__}: {exc}); '
                f'attempt {attempt}, stalls in a row {stalls}/{retries}; retrying in {wait:.0f} s')
            sleep(wait)


def _file_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


_log_lock = threading.Lock()


def _fetch_segment(url: str, path: Path, base: int, end_excl: int,
                   opener: Callable[[urllib.request.Request], object], label: str) -> None:
    """One attempt: `path` holds bytes [base, base + size) of the remote file; append up to end_excl."""
    have = _file_size(path)
    pos = base + have
    if pos > end_excl:
        raise IOError(f'{label}: {path.name} is larger than its range ({pos} > {end_excl}); delete it and rerun')
    if pos == end_excl:
        return
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Range': f'bytes={pos}-{end_excl - 1}'})
    with opener(req) as response:  # type: ignore[attr-defined]
        status = getattr(response, 'status', None) or response.getcode()
        if status != 206:
            raise RangeNotHonoured(f'{label}: server ignored a bounded Range (HTTP {status})')
        copied = pos
        next_log = (copied // LOG_EVERY_BYTES + 1) * LOG_EVERY_BYTES
        started = time.monotonic()
        with path.open('ab') as handle:
            while copied < end_excl:
                chunk = response.read(min(CHUNK, end_excl - copied))
                if not chunk:
                    break
                handle.write(chunk)
                copied += len(chunk)
                if copied >= next_log:
                    rate = (copied - pos) / max(1e-6, time.monotonic() - started) / 1024**2
                    with _log_lock:
                        log(f'{label}: {(copied - base) / 1024**3:.1f}/{(end_excl - base) / 1024**3:.1f} GiB '
                            f'({rate:.1f} MiB/s)')
                    next_log += LOG_EVERY_BYTES
    if base + _file_size(path) != end_excl:
        raise IOError(f'{label}: short read: have {base + _file_size(path)} of {end_excl} bytes')


def _plan_path(part: Path) -> Path:
    return part.with_name(part.name + '.plan.json')


def _seg_path(part: Path, index: int) -> Path:
    return part.with_name(f'{part.name}.seg{index}')


def _load_or_make_plan(part: Path, total: int, connections: int) -> list[list[int]]:
    """Contiguous [start, end) ranges; range 0 lives in `part` itself (from byte 0), range k>=1 in part.segK.
    The plan is saved so a restarted run reuses the same boundaries (and the bytes already fetched)."""
    plan_file = _plan_path(part)
    if plan_file.exists():
        try:
            plan = json.loads(plan_file.read_text(encoding='utf-8'))
            if plan.get('total') == total and plan.get('segments'):
                return plan['segments']
        except (OSError, ValueError):
            pass
        log('ignoring an unreadable or stale segment plan')
    have = _file_size(part)
    remaining = total - have
    n = max(1, min(connections, remaining // (256 * 1024**2) or 1))  # no segment smaller than 256 MiB
    step = remaining // n
    bounds = [have + i * step for i in range(n)] + [total]
    segments = [[0, bounds[1]]] + [[bounds[i], bounds[i + 1]] for i in range(1, n)]
    plan_file.write_text(json.dumps({'total': total, 'segments': segments}, indent=2) + '\n', encoding='utf-8')
    log(f'parallel plan: {n} connection(s) for the remaining {remaining / 1024**3:.1f} GiB '
        f'(already have {have / 1024**3:.1f} GiB)')
    return segments


def _parallel_fetch(url: str, part: Path, total: int, connections: int, retries: int,
                    opener: Callable, sleep: Callable[[float], None]) -> None:
    segments = _load_or_make_plan(part, total, connections)
    merged_upto = _file_size(part)  # bytes already contiguous in `part`

    def job(index: int) -> None:
        start, end = segments[index]
        if index > 0 and merged_upto >= end:
            return  # already merged into `part` by an earlier run
        path = part if index == 0 else _seg_path(part, index)
        base = 0 if index == 0 else start
        if index == 0 and _file_size(part) >= end:
            return
        label = f'segment {index + 1}/{len(segments)}'
        retry_while_progressing(lambda: _fetch_segment(url, path, base, end, opener, label),
                                lambda: _file_size(path), f'download {label}', retries, sleep=sleep)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(segments)) as pool:
        futures = [pool.submit(job, i) for i in range(len(segments))]
        errors = [f.exception() for f in futures]
    errors = [e for e in errors if e is not None]
    if errors:
        raise errors[0]

    # Join: append each finished segment to `part` in order. Safe to interrupt and rerun.
    for index in range(1, len(segments)):
        start, end = segments[index]
        seg = _seg_path(part, index)
        size = _file_size(part)
        if size >= end:
            seg.unlink(missing_ok=True)
            continue
        if size != start:
            if size < start:
                raise IOError(f'cannot join: {part.name} has {size} bytes, segment {index + 1} starts at {start}')
            with part.open('r+b') as handle:  # an earlier join was interrupted mid-copy
                handle.truncate(start)
        with part.open('ab') as out, seg.open('rb') as src:
            shutil.copyfileobj(src, out, CHUNK)
        seg.unlink()
        log(f'joined segment {index + 1}/{len(segments)}')
    if _file_size(part) != total:
        raise IOError(f'joined file has {_file_size(part)} bytes, expected {total}')
    _plan_path(part).unlink(missing_ok=True)


def resumable_download(url: str, target: Path, expected_md5: str | None, expected_size: int | None = None,
                       retries: int = 8, opener: Callable | None = None,
                       sleep: Callable[[float], None] = time.sleep, connections: int = 1) -> str:
    """Download `url` to `target` via `target.part`, resuming across attempts and runs.

    Returns the md5 of the finished file. On md5 mismatch the file is deleted and an error raised.
    """
    if opener is None:
        def opener(req):  # noqa: E306
            return urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')
    done = False
    if connections > 1 and expected_size:
        try:
            _parallel_fetch(url, part, expected_size, connections, retries, opener, sleep)
            done = True
        except RangeNotHonoured as exc:
            log(f'{exc}; falling back to a single connection')
            for leftover in part.parent.glob(part.name + '.seg*'):
                leftover.unlink()
            _plan_path(part).unlink(missing_ok=True)
    if not done:
        retry_while_progressing(lambda: _fetch_range(url, part, expected_size, opener),
                                lambda: _file_size(part), f'download {target.name}', retries, sleep=sleep)
    log(f'download complete: {part.stat().st_size} bytes; verifying md5')
    actual = md5_file(part, progress=True)
    if expected_md5 and actual != expected_md5.lower():
        part.unlink(missing_ok=True)
        raise RuntimeError(f'MD5 mismatch for {target.name}: expected {expected_md5}, got {actual} (partial deleted)')
    os.replace(part, target)
    write_verified_marker(target, actual)
    log(f'md5 ok {target.name} {actual}')
    return actual


def check_free_space(directory: Path, need_bytes: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free
    log(f'free space at {directory}: {free / 1e9:.1f} GB (need {need_bytes / 1e9:.1f} GB more)')
    if free < need_bytes:
        raise SystemExit(f'not enough free space at {directory}: {free / 1e9:.1f} GB < {need_bytes / 1e9:.1f} GB')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--out', required=True, help='directory for the tar.gz (e.g. <data_root>\\downloads)')
    p.add_argument('--skip-if-present', action='store_true',
                   help='do nothing if the archive exists and was md5-verified before (sidecar), '
                        'else verify it once')
    p.add_argument('--retries', type=int, default=8,
                   help='give up after this many failed attempts IN A ROW that made no progress '
                        '(attempts that downloaded something do not count)')
    p.add_argument('--connections', type=int, default=4,
                   help='parallel HTTP Range connections for the remaining bytes (Zenodo throttles each '
                        'connection to ~1 MiB/s); 1 = single stream')
    p.add_argument('--url', default=None, help='override the download URL (testing/mirrors); md5 still enforced')
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    target = out / EXPECTED_NAME
    if target.exists() and args.skip_if_present:
        if verified_marker_ok(target, EXPECTED_MD5):
            log(f'already present and verified: {target}')
            return 0
        log(f'{target} exists without a matching verification sidecar; checking md5 (takes a while)')
        actual = md5_file(target, progress=True)
        if actual == EXPECTED_MD5:
            write_verified_marker(target, actual)
            log(f'md5 ok {actual}')
            return 0
        raise SystemExit(f'existing {target} has md5 {actual}, expected {EXPECTED_MD5}; delete it and rerun')
    if target.exists():
        raise SystemExit(f'{target} already exists; pass --skip-if-present to reuse it')

    url, size, md5 = args.url, None, EXPECTED_MD5
    if url is None:
        try:
            files = zenodo_files(RECORD_ID, args.retries)
            entry = files.get(EXPECTED_NAME)
            if entry is None:
                raise RuntimeError(f'{EXPECTED_NAME} not in Zenodo record {RECORD_ID}: {sorted(files)}')
            if entry['md5'] and entry['md5'] != EXPECTED_MD5:
                raise RuntimeError(f'Zenodo now lists md5 {entry["md5"]} for {EXPECTED_NAME}, '
                                   f'expected {EXPECTED_MD5}; refusing (record changed?)')
            url, size = entry['url'], entry['size']
        except RuntimeError:
            raise
        except Exception as exc:  # API unreachable: the public file URL still works
            log(f'Zenodo API lookup failed ({exc}); using {FALLBACK_URL}')
            url = FALLBACK_URL
    part = target.with_name(target.name + '.part')
    have = part.stat().st_size if part.exists() else 0
    have += sum(p.stat().st_size for p in out.glob(part.name + '.seg*'))
    check_free_space(out, (size or APPROX_BYTES) - have + 2 * 1024**3)
    log(f'downloading {url} -> {target} (expected size {size}, md5 {md5})')
    resumable_download(url, target, md5, size, retries=args.retries, connections=max(1, args.connections))
    return 0


if __name__ == '__main__':
    sys.exit(main())
