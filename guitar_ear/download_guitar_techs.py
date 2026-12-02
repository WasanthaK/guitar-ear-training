"""Download Guitar-TECHS (Zenodo 14963133, CC BY 4.0) for the separator (docs/SEPARATOR_PLAN.md 2.1).

Downloads the nine zip archives, resumable and md5-verified. The zips are NOT extracted:
`prepare_sep_cache.py` reads WAV members one at a time.

Usage (PowerShell, PC runner):
    & $Py guitar_ear\\download_guitar_techs.py --out D:\\guitar-ear-sep\\downloads\\guitar-techs --skip-if-present

Source (checked 2 Dec 2026): https://zenodo.org/records/14963133 (v1, published 6 Apr 2025,
CC BY 4.0, "4.1 GB"; creators Pedroza Villalobos, Taheri, Abreu, Corey, Roman). Project page
https://guitar-techs.github.io: "All data is licensed under a Creative Commons Attribution 4.0
License (CC BY 4.0)", 05:12:02 in total. The md5s below are copied from the Zenodo record page;
the Zenodo API's own checksums are also checked at run time and must agree.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from download_slakh import (  # noqa: E402
    check_free_space,
    log,
    md5_file,
    resumable_download,
    verified_marker_ok,
    write_verified_marker,
    zenodo_files,
)

RECORD_ID = 14963133
LICENCE = 'CC-BY-4.0'
EXPECTED_FILES = {
    'P1_chords.zip': 'be9ef8bbdceb1912d565254e607a6d94',
    'P1_scales.zip': '9c0b98e8fb42a522df727ea8bf545e4f',
    'P1_singlenotes.zip': 'ca0c4674dde3805574685a313f7c39eb',
    'P1_techniques.zip': '18634a41a6db5a8de10d07eb3122a872',
    'P2_chords.zip': 'eb6f74dd19162237189281688ad7ad2e',
    'P2_scales.zip': '96664853872f51e5f8aa4447313b7cf5',
    'P2_singlenotes.zip': '40fbf03d8b04bb2cf42df20f36dc2254',
    'P2_techniques.zip': 'f4189251ce50be25f06a173b2c2bba00',
    'P3_music.zip': '071ba80aecf00f4a31fbd167b3f22198',
}
APPROX_TOTAL_BYTES = 4_200_000_000
FALLBACK_URL = 'https://zenodo.org/records/{record}/files/{name}?download=1'


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--out', required=True, help='directory for the zips (e.g. <data_root>\\downloads\\guitar-techs)')
    p.add_argument('--skip-if-present', action='store_true',
                   help='skip archives that already exist and verify (sidecar or md5)')
    p.add_argument('--retries', type=int, default=6)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    todo = []
    for name, md5 in sorted(EXPECTED_FILES.items()):
        target = out / name
        if target.exists():
            if verified_marker_ok(target, md5):
                log(f'already verified: {name}')
                continue
            actual = md5_file(target)
            if actual == md5:
                write_verified_marker(target, actual)
                log(f'md5 ok (existing) {name}')
                continue
            if args.skip_if_present:
                raise SystemExit(f'existing {target} has md5 {actual}, expected {md5}; delete it and rerun')
            target.unlink()
        todo.append(name)
    if not todo:
        log(f'Guitar-TECHS complete under {out.resolve()} ({len(EXPECTED_FILES)} archives)')
        return 0

    try:
        api = zenodo_files(RECORD_ID, args.retries)
    except Exception as exc:
        log(f'Zenodo API lookup failed ({exc}); using public file URLs')
        api = {}
    if api:
        missing = set(EXPECTED_FILES) - set(api)
        extra = set(api) - set(EXPECTED_FILES)
        if missing:
            raise SystemExit(f'Zenodo record {RECORD_ID} is missing expected files: {sorted(missing)}')
        if extra:
            log(f'note: record has files this script does not fetch: {sorted(extra)}')
        for name in EXPECTED_FILES:
            if api[name]['md5'] and api[name]['md5'] != EXPECTED_FILES[name]:
                raise SystemExit(f'Zenodo md5 for {name} is {api[name]["md5"]}, expected {EXPECTED_FILES[name]}')

    need = sum((api.get(n) or {}).get('size') or APPROX_TOTAL_BYTES // len(EXPECTED_FILES) for n in todo)
    check_free_space(out, need + 1024**3)
    for name in todo:
        entry = api.get(name) or {}
        url = entry.get('url') or FALLBACK_URL.format(record=RECORD_ID, name=name)
        log(f'downloading {name} from {url}')
        resumable_download(url, out / name, EXPECTED_FILES[name], entry.get('size'), retries=args.retries)
    log(f'Guitar-TECHS complete under {out.resolve()} ({len(EXPECTED_FILES)} archives, licence {LICENCE})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
