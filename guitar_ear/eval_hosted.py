"""Helpers for the hosted eval-v1 run (.github/workflows/eval-baseline.yml, EVALUATION.md 7.1).

Subcommands (all paths are plain folders; nothing here touches audio content):
  plan       choose the clips to run (sets, optional max_clips) and split them into shards
             balanced by clip duration; write plan.json, the scoring manifest and the shard list
  run-shard  run the product CLI over one shard's clips exactly as EVALUATION.md 7 step 2
             prescribes (pipeline with --dump-stages; solver-only with --notes-in on clean refs)
  merge      after all shards: check every shard ran in the same environment, write
             <runs>/wall.txt, install the scoring manifest, write hosted.json
  separate-shard   (research only, SEPARATION_OPTIONS.md 7-8) source-separate one shard's clips
             with Demucs into an alternative WAV root that run-shard reads via --wav-root
  compare-baseline side by side with a committed baseline SUMMARY.md + the 7 step 9 decision rule

Layout produced by run-shard (the one score_transcription.py `score` expects):
  <runs>/<set>/pipeline/<clip_id>.json + .stages.json
  <runs>/clean/solver/<clip_id>.json
  <runs>/<set>/cli-shard<k>.log                 (CLI stderr/stdout; not *.json, so not hashed)
  <hosted>/shard-<k>.json                       (exit codes, timings, environment)

A clip whose CLI exits non-zero (or times out) has its partial outputs deleted, so the scorer
lists it as invalid (EVALUATION.md 4.5) instead of scoring a half-written file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import score_transcription as st  # noqa: E402

SET_CHOICES = {'clean': ('clean',), 'clean+mixed': ('clean', 'mix-m06', 'mix-m12')}
MIX_SUFFIX = {'clean': '', 'mix-m06': '__m06', 'mix-m12': '__m12'}
MAX_SHARDS = 6
DEFAULT_CLIP_TIMEOUT = 1800
# Fields that must be identical in every shard and in the scoring job.
CONSISTENT_KEYS = ('product_commit', 'node', 'npm_packages', 'tfjs', 'guitar_ear_onnx_sha256',
                   'manifest_sha256', 'python')


def sha256_file(path: Path) -> str:
    return st.sha256_file(path)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=2, ensure_ascii=True) + '\n').encode('utf-8'))


def read_json(path: Path) -> Any:
    with open(path, 'r', encoding='utf-8-sig') as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def content_sha256(clips: list[dict]) -> str:
    """Environment-independent hash of a clip list: sorted 'set clip_id wav_sha256 ref_sha256' lines.

    The manifest sha (the eval-v1 set id) also covers builder_commit, python, numpy, scipy and
    ffmpeg versions, so it differs between machines even for identical audio and references.
    This hash shows whether two builds hold the same clips.
    """
    lines = sorted(f"{c['set']} {c['clip_id']} {c.get('wav_sha256')} {c.get('ref_sha256')}" for c in clips)
    return hashlib.sha256(('\n'.join(lines) + '\n').encode('utf-8')).hexdigest()


def parse_max_clips(value: str | int | None, n_available: int) -> int | None:
    if value is None or str(value).strip() == '':
        return None
    try:
        n = int(str(value).strip())
    except ValueError:
        raise ValueError(f'max_clips must be empty or an integer, got {value!r}')
    if not 1 <= n <= n_available:
        raise ValueError(f'max_clips must be in 1..{n_available}, got {n}')
    return None if n == n_available else n


def select_clips(manifest: dict, sets: str, max_clips: str | int | None) -> tuple[list[dict], bool]:
    """Clips to run, in manifest order, and whether this is a subset of the manifest.

    max_clips picks N clean stems spread evenly over the sorted stem list (so a smoke run
    covers several styles), and the same stems in every selected mix set.
    """
    if sets not in SET_CHOICES:
        raise ValueError(f'sets must be one of {sorted(SET_CHOICES)}, got {sets!r}')
    wanted_sets = SET_CHOICES[sets]
    all_clips = manifest['clips']
    stems = sorted(c['clip_id'] for c in all_clips if c['set'] == 'clean')
    if not stems:
        raise ValueError('manifest has no clean clips')
    n = parse_max_clips(max_clips, len(stems))
    chosen = set(stems) if n is None else {stems[(i * len(stems)) // n] for i in range(n)}
    wanted_ids = {(s, stem + MIX_SUFFIX[s]) for s in wanted_sets for stem in chosen}
    selected = [c for c in all_clips if (c['set'], c['clip_id']) in wanted_ids]
    missing = wanted_ids - {(c['set'], c['clip_id']) for c in selected}
    if missing:
        raise ValueError(f'manifest lacks clips: {sorted(missing)[:5]}')
    return selected, len(selected) != len(all_clips)


def balance_shards(clips: list[dict], max_shards: int = MAX_SHARDS) -> list[list[dict]]:
    """Longest-processing-time split by duration; deterministic (ties by set, clip_id)."""
    n_shards = max(1, min(max_shards, len(clips)))
    loads = [0.0] * n_shards
    shards: list[list[dict]] = [[] for _ in range(n_shards)]
    for clip in sorted(clips, key=lambda c: (-float(c.get('duration') or 0.0), c['set'], c['clip_id'])):
        k = min(range(n_shards), key=lambda i: (loads[i], i))
        shards[k].append(clip)
        loads[k] += float(clip.get('duration') or 0.0)
    order = {s: i for i, s in enumerate(st.SET_ORDER)}
    return [sorted(s, key=lambda c: (order.get(c['set'], 99), c['clip_id'])) for s in shards]


def make_plan(manifest_path: Path, sets: str, max_clips: str | int | None, out_dir: Path,
              max_shards: int = MAX_SHARDS) -> dict:
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode('utf-8'))
    if manifest.get('spec') != st.SPEC:
        raise ValueError(f'manifest spec {manifest.get("spec")!r} != {st.SPEC!r}')
    selected, subset = select_clips(manifest, sets, max_clips)
    full_sha = hashlib.sha256(manifest_bytes).hexdigest()
    out_dir.mkdir(parents=True, exist_ok=True)
    scoring_path = out_dir / 'scoring-manifest.json'
    if subset:
        scoring = dict(manifest, clips=selected, hosted_subset_of=full_sha,
                       hosted_selection={'sets': sets, 'max_clips': str(max_clips or '')})
        write_json(scoring_path, scoring)
    else:
        scoring_path.write_bytes(manifest_bytes)  # byte-identical: the set id stays the full manifest's
    shards = balance_shards(selected, max_shards)
    plan = {
        'spec': st.SPEC,
        'sets': sets,
        'max_clips': None if not str(max_clips or '').strip() else int(str(max_clips).strip()),
        'subset': subset,
        'n_clips': len(selected),
        'full_manifest_sha256': full_sha,
        'scoring_manifest_sha256': sha256_file(scoring_path),
        'content_sha256_full': content_sha256(manifest['clips']),
        'content_sha256_selected': content_sha256(selected),
        'audio_seconds': round(sum(float(c.get('duration') or 0.0) for c in selected), 3),
        'shards': [{
            'index': k,
            'audio_seconds': round(sum(float(c.get('duration') or 0.0) for c in clips), 3),
            'clips': [{'set': c['set'], 'clip_id': c['clip_id'], 'duration': c.get('duration')} for c in clips],
        } for k, clips in enumerate(shards)],
    }
    write_json(out_dir / 'plan.json', plan)
    return plan


# ---------------------------------------------------------------------------
# run-shard
# ---------------------------------------------------------------------------

def _find_version(tree: Any, name: str) -> str | None:
    """First version of package `name` anywhere in an `npm ls --json --all` tree."""
    if isinstance(tree, dict):
        deps = tree.get('dependencies') or {}
        if isinstance(deps, dict):
            if isinstance(deps.get(name), dict) and deps[name].get('version'):
                return deps[name]['version']
            for child in deps.values():
                found = _find_version(child, name)
                if found:
                    return found
    return None


def environment(product_repo: Path | None, manifest_path: Path | None) -> dict:
    """Provenance this run can see: the scorer's own product_provenance plus the transitive TF.js."""
    env = st.product_provenance(product_repo)
    env['tfjs'] = None
    if product_repo is not None:
        ext = product_repo / 'extension' if (product_repo / 'extension').is_dir() else product_repo
        npm = st._run(['npm', 'ls', '@tensorflow/tfjs', '--json', '--all'], cwd=ext)
        if npm:
            try:
                env['tfjs'] = _find_version(json.loads(npm), '@tensorflow/tfjs')
            except ValueError:
                pass
    env['python'] = platform.python_version()
    env['manifest_sha256'] = sha256_file(manifest_path) if manifest_path and manifest_path.is_file() else None
    env['os'] = platform.platform()
    env['cpu_count'] = os.cpu_count()
    env['runner'] = {k: os.environ.get(k) for k in ('RUNNER_OS', 'RUNNER_ARCH', 'RUNNER_ENVIRONMENT', 'ImageOS',
                                                     'ImageVersion')}
    return env


def run_cli(cmd: list[str], cwd: Path, log_path: Path, timeout: float, outputs: list[Path]) -> dict:
    """Run one CLI call, append its output to log_path, delete outputs on failure."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    timed_out = False
    with open(log_path, 'ab') as log:
        log.write(('$ ' + ' '.join(cmd) + '\n').encode('utf-8'))
        log.flush()
        try:
            code = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code, timed_out = 124, True
        except OSError as exc:
            log.write(f'failed to start: {exc}\n'.encode('utf-8'))
            code = 127
        log.write(f'exit={code}{" (timeout)" if timed_out else ""}\n'.encode('utf-8'))
    seconds = round(time.monotonic() - started, 3)
    if code != 0:
        for path in outputs:
            path.unlink(missing_ok=True)
    return {'exit': code, 'seconds': seconds, 'timed_out': timed_out}


def _shard_entry(plan: dict, shard: int) -> dict:
    entry = next((s for s in plan['shards'] if s['index'] == shard), None)
    if entry is None:
        raise ValueError(f'shard {shard} not in plan ({len(plan["shards"])} shards)')
    return entry


def run_shard(plan: dict, shard: int, sets_dir: Path, runs_dir: Path, hosted_dir: Path, extension_dir: Path,
              node: list[str] | None = None, timeout: float = DEFAULT_CLIP_TIMEOUT,
              product_repo: Path | None = None, wav_root: Path | None = None,
              cli_extra: list[str] | None = None) -> dict:
    """wav_root (optional): read <wav_root>/<set>/wav/<clip_id>.wav instead of the sets dir's WAV
    (e.g. separated stems); references, notes_in and the manifest still come from sets_dir.
    cli_extra (optional): extra arguments for the pipeline runs (not --notes-in), e.g. the product's
    own separator: ['--separate', '/abs/model.onnx']."""
    node = node or ['node']
    entry = _shard_entry(plan, shard)
    audio_root = sets_dir if wav_root is None else wav_root
    rows: list[dict] = []
    t0 = time.monotonic()
    for clip in entry['clips']:
        set_id, clip_id = clip['set'], clip['clip_id']
        wav = (audio_root / set_id / 'wav' / f'{clip_id}.wav').resolve()
        out = (runs_dir / set_id / 'pipeline' / f'{clip_id}.json').resolve()
        stages = out.with_name(f'{clip_id}.stages.json')
        out.parent.mkdir(parents=True, exist_ok=True)
        log = runs_dir / set_id / f'cli-shard{shard}.log'
        cmd = node + ['tools/transcribe.mjs', str(wav), str(out), '--instrument', 'guitar', '--dump-stages'] + list(cli_extra or [])
        res = run_cli(cmd, extension_dir, log, timeout, [out, stages])
        rows.append({'set': set_id, 'clip_id': clip_id, 'kind': 'pipeline', **res})
        print(f"shard={shard} pipeline {set_id}/{clip_id} exit={res['exit']} seconds={res['seconds']}", flush=True)
    for clip in entry['clips']:
        if clip['set'] != 'clean':
            continue
        clip_id = clip['clip_id']
        notes_in = (sets_dir / 'clean' / 'notes_in' / f'{clip_id}.json').resolve()
        out = (runs_dir / 'clean' / 'solver' / f'{clip_id}.json').resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = node + ['tools/transcribe.mjs', '--notes-in', str(notes_in), str(out)]
        res = run_cli(cmd, extension_dir, runs_dir / 'clean' / f'cli-shard{shard}.log', timeout, [out])
        rows.append({'set': 'clean', 'clip_id': clip_id, 'kind': 'solver', **res})
        print(f"shard={shard} solver clean/{clip_id} exit={res['exit']} seconds={res['seconds']}", flush=True)
    status = {
        'shard': shard,
        'planned_clips': len(entry['clips']),
        'audio_seconds': entry['audio_seconds'],
        'elapsed_seconds': round(time.monotonic() - t0, 3),
        'cli_seconds': round(sum(r['seconds'] for r in rows), 3),
        'failures': [r for r in rows if r['exit'] != 0],
        'runs': rows,
        'environment': environment(product_repo, sets_dir / 'manifest.json'),
    }
    if wav_root is not None:  # absent by default, so a normal run's shard file keeps its keys
        status['wav_root'] = str(wav_root)
    write_json(hosted_dir / f'shard-{shard}.json', status)
    return status


# ---------------------------------------------------------------------------
# separate-shard (docs/SEPARATION_OPTIONS.md 7; research only, must not ship: 8)
# ---------------------------------------------------------------------------

SEPARATION_MODELS = ('htdemucs_6s', 'guitar_sep_v1_int8', 'guitar_sep_v1_fp32')
# Our own separator (docs/SEPARATOR_PLAN.md, P3+): `--demucs` is then the separator command
# (python guitar_ear/separator/onnx_separate.py --model <onnx>), called as <cmd> <in.wav> <out.wav>;
# it reads the mono clip and writes the mono pcm_s16le guitar estimate at the same rate.
OWN_SEPARATORS = ('guitar_sep_v1_int8', 'guitar_sep_v1_fp32')
SEPARATION_STEM = 'guitar'
SEPARATION_SAMPLE_RATE = 44100
# Must be identical in every shard's separation status (else merge reports a problem).
SEPARATION_CONSISTENT_KEYS = ('separate', 'model', 'stem', 'demucs', 'torch', 'torchaudio', 'demucs_python',
                              'ffmpeg')


def separation_status_path(hosted_dir: Path, shard: int) -> Path:
    return hosted_dir / f'separation-shard-{shard}.json'


def find_stem(sep_dir: Path, model: str, track: str, stem: str = SEPARATION_STEM) -> tuple[Path | None, str]:
    """Demucs 4 writes <out>/<model>/<track>/<stem>.wav (its default --filename '{track}/{stem}.{ext}').
    If that file is absent, accept the only <stem>.wav under <out> (layout recorded per clip)."""
    expected = sep_dir / model / track / f'{stem}.wav'
    if expected.is_file():
        return expected, 'expected'
    found = sorted(sep_dir.rglob(f'{stem}.wav'))
    if len(found) == 1:
        return found[0], 'fallback:' + found[0].relative_to(sep_dir).as_posix()
    return None, f'missing ({len(found)} {stem}.wav found)'


def separate_shard(plan: dict, shard: int, sets_dir: Path, out_root: Path, work_dir: Path, hosted_dir: Path,
                   model: str, demucs: list[str], ffmpeg: str = 'ffmpeg', timeout: float = DEFAULT_CLIP_TIMEOUT,
                   env_info: dict | None = None) -> dict:
    """Separate this shard's planned clips: mono WAV -> stereo 44.1 kHz -> `demucs -n <model> -d cpu`
    -> <stem>.wav -> mono 44.1 kHz pcm_s16le at <out_root>/<set>/wav/<clip_id>.wav (the run-shard
    --wav-root layout). Every clip is separated, clean ones too (control). A clip that fails has
    no output WAV, so its CLI run fails and the scorer lists it as invalid. Stems and the stereo
    copy are deleted per clip; only <out_root> keeps audio, and it must stay off any artifact."""
    if model not in SEPARATION_MODELS:
        raise ValueError(f'model must be one of {SEPARATION_MODELS}, got {model!r}')
    entry = _shard_entry(plan, shard)
    log = hosted_dir / f'separate-shard{shard}.log'
    work_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    t0 = time.monotonic()
    rate = str(SEPARATION_SAMPLE_RATE)
    for clip in entry['clips']:
        set_id, clip_id = clip['set'], clip['clip_id']
        src = (sets_dir / set_id / 'wav' / f'{clip_id}.wav').resolve()
        dst = (out_root / set_id / 'wav' / f'{clip_id}.wav').resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.unlink(missing_ok=True)
        clip_work = (work_dir / set_id / clip_id).resolve()
        shutil.rmtree(clip_work, ignore_errors=True)
        stereo = clip_work / 'in' / f'{clip_id}.wav'
        stereo.parent.mkdir(parents=True, exist_ok=True)
        sep = clip_work / 'sep'
        steps: dict[str, dict] = {}
        error = None
        layout = None
        if model in OWN_SEPARATORS:
            steps['demucs'] = run_cli(demucs + [str(src), str(dst)], clip_work, log, timeout, [dst])
            layout = 'direct'
        else:
            steps['to_stereo'] = run_cli([ffmpeg, '-v', 'error', '-nostdin', '-y', '-i', str(src), '-ac', '2',
                                          '-ar', rate, str(stereo)], clip_work, log, timeout, [stereo])
        if model not in OWN_SEPARATORS and steps['to_stereo']['exit'] == 0:
            steps['demucs'] = run_cli(demucs + ['-n', model, '-d', 'cpu', '--shifts', '0', '-o', str(sep), str(stereo)],
                                      clip_work, log, timeout, [])
            if steps['demucs']['exit'] == 0:
                stem_path, layout = find_stem(sep, model, stereo.stem)
                if stem_path is None:
                    error = f'{SEPARATION_STEM}.wav {layout}'
                else:
                    steps['to_mono'] = run_cli([ffmpeg, '-v', 'error', '-nostdin', '-y', '-i', str(stem_path),
                                                '-ac', '1', '-ar', rate, '-c:a', 'pcm_s16le', str(dst)],
                                               clip_work, log, timeout, [dst])
        shutil.rmtree(clip_work, ignore_errors=True)
        failed = next((s for s in steps.values() if s['exit'] != 0), None)
        if failed is None and error is None and not dst.is_file():
            error = 'output WAV missing'
        code = failed['exit'] if failed else (2 if error else 0)
        row = {'set': set_id, 'clip_id': clip_id, 'exit': code,
               'timed_out': any(s['timed_out'] for s in steps.values()),
               'seconds': round(sum(s['seconds'] for s in steps.values()), 3),
               'demucs_seconds': steps.get('demucs', {}).get('seconds'),
               'stem_layout': layout, 'error': error,
               'wav_sha256': sha256_file(dst) if code == 0 else None,
               'steps': steps}
        if code != 0:
            dst.unlink(missing_ok=True)
        rows.append(row)
        print(f"shard={shard} separate {set_id}/{clip_id} exit={code} seconds={row['seconds']}"
              f"{' error=' + error if error else ''}", flush=True)
    ffmpeg_version = (st._run([ffmpeg, '-version']) or '').splitlines()
    env = dict(env_info or {})
    env['ffmpeg'] = ffmpeg_version[0] if ffmpeg_version else None
    status = {
        'shard': shard,
        'separate': model,
        'model': model,
        'stem': SEPARATION_STEM,
        'planned_clips': len(entry['clips']),
        'audio_seconds': entry['audio_seconds'],
        'elapsed_seconds': round(time.monotonic() - t0, 3),
        'separate_seconds': round(sum(r['seconds'] for r in rows), 3),
        'demucs_seconds': round(sum(r['demucs_seconds'] or 0.0 for r in rows), 3),
        'failures': [{k: r[k] for k in ('set', 'clip_id', 'exit', 'timed_out', 'error')} for r in rows if r['exit']],
        'clips': rows,
        'environment': env,
    }
    write_json(separation_status_path(hosted_dir, shard), status)
    return status


def _separation_value(status: dict, key: str):
    return status.get(key) if key in ('separate', 'model', 'stem') else status.get('environment', {}).get(key)


def merge_separation(plan: dict, hosted_dir: Path, shard_indices: set[int], expected: str | None,
                     problems: list[str]) -> dict | None:
    """Collect separation-shard-<k>.json (appends to problems). None when no separation was expected."""
    found = {e['index']: separation_status_path(hosted_dir, e['index']) for e in plan['shards']}
    present = {k: p for k, p in found.items() if p.is_file()}
    if expected is None:
        if present:
            problems.append(f'separation status files present but no separation expected: shards {sorted(present)}')
        return None
    statuses = []
    for k in sorted(shard_indices):
        if k not in present:
            problems.append(f'shard {k}: separation status missing (expected {expected})')
            continue
        statuses.append(read_json(present[k]))
    for key in SEPARATION_CONSISTENT_KEYS:
        values = {json.dumps(_separation_value(s, key), sort_keys=True) for s in statuses}
        if len(values) > 1:
            problems.append(f'separation {key} differs between shards: {sorted(values)}')
    for s in statuses:
        if s.get('model') != expected:
            problems.append(f"shard {s['shard']}: separated with {s.get('model')!r}, expected {expected!r}")
    first = statuses[0] if statuses else {}
    sha_lines = sorted(f"{r['set']} {r['clip_id']} {r['wav_sha256']}" for s in statuses for r in s['clips'])
    return {
        'separate': expected,
        'model': first.get('model'),
        'stem': first.get('stem'),
        'environment': first.get('environment'),
        'separate_seconds_total': round(sum(s['separate_seconds'] for s in statuses), 3),
        'demucs_seconds_total': round(sum(s['demucs_seconds'] for s in statuses), 3),
        'separated_wav_sha256': hashlib.sha256(('\n'.join(sha_lines) + '\n').encode('utf-8')).hexdigest(),
        'failures': [dict(f, shard=s['shard']) for s in statuses for f in s['failures']],
        'shards': [{'shard': s['shard'], 'planned_clips': s['planned_clips'], 'audio_seconds': s['audio_seconds'],
                    'separate_seconds': s['separate_seconds'], 'demucs_seconds': s['demucs_seconds'],
                    'elapsed_seconds': s['elapsed_seconds'], 'failures': len(s['failures'])} for s in statuses],
        'note': 'research only (docs/SEPARATION_OPTIONS.md 7-8): weights fetched from Meta at runtime, '
                'never committed, uploaded or shipped',
    }


# ---------------------------------------------------------------------------
# compare-baseline: side by side with a committed SUMMARY.md (SEPARATION_OPTIONS.md 7 steps 5, 6, 9)
# ---------------------------------------------------------------------------

DECISION_MIN_F1 = 0.30         # mix-m06 final F1 (pooled)
DECISION_MIN_PRECISION = 0.30  # mix-m06 final precision (pooled)
DECISION_MAX_CLEAN_DROP = 0.03  # clean final F1 (pooled), baseline minus new
COMPARE_STAGES = st.NOTE_STAGES + ('solver_only',)


def _first_float(cell: str) -> float | None:
    head = cell.strip().split(' ')[0]
    try:
        return float(head)
    except ValueError:
        return None


def parse_summary_md(text: str) -> dict[tuple[str, str], dict]:
    """Pooled F1/P/R and TAB accuracy per (set, stage) from a score_transcription.py SUMMARY.md table."""
    rows: dict[tuple[str, str], dict] = {}
    header = None
    for line in text.splitlines():
        if not line.startswith('|'):
            continue
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if cells and cells[0] == 'Set':
            header = cells
            continue
        if header is None or len(cells) != len(header) or set(cells[0]) <= {'-'}:
            continue
        get = dict(zip(header, cells))
        rows[(get['Set'], get['Stage'])] = {
            'f1': _first_float(get.get('F1 pooled', '')), 'precision': _first_float(get.get('P pooled', '')),
            'recall': _first_float(get.get('R pooled', '')),
            'tab_accuracy': _first_float(get.get('TAB acc pooled [95% CI]', ''))}
    if not rows:
        raise ValueError('no results table found in SUMMARY.md')
    return rows


def parse_run_info(text: str) -> dict:
    """`  key: <json>` lines of a committed RUN_INFO.txt (the baseline's printed run info)."""
    info: dict = {}
    for line in text.splitlines():
        if not line.startswith('  ') or ': ' not in line:
            continue
        key, _, value = line.strip().partition(': ')
        try:
            info[key] = json.loads(value)
        except ValueError:
            continue
    return info


def _new_metrics(res: dict, set_id: str, stage: str) -> dict:
    agg = res['sets'].get(set_id, {}).get('stages', {}).get(stage) or {}
    out = {}
    for m in ('f1', 'precision', 'recall', 'tab_accuracy'):
        v = st._m(agg, m, 'pooled')
        out[m] = None if v is None else st._num(v)
    return out


def _d(new, base) -> str:
    return '—' if new is None or base is None else f'{new - base:+.3f}'


def baseline_comparison(res: dict, base: dict[tuple[str, str], dict], base_info: dict | None = None,
                        base_name: str = 'baseline') -> tuple[dict, list[str]]:
    lines = [f"## Side by side with {base_name} (committed SUMMARY.md, pooled; baseline rounded to 3 decimals)", '',
             f"New: {res['date']}-{res['label']} · valid: {res['valid']} · matcher: {res['provenance'].get('matcher')}",
             '',
             '| Set | Stage | F1 base | F1 new | dF1 | P base | P new | dP | R base | R new | dR '
             '| TAB acc base | TAB acc new |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    table = []
    for set_id in res['sets']:
        for stage in COMPARE_STAGES:
            b = base.get((set_id, stage))
            n = _new_metrics(res, set_id, stage)
            if b is None and all(v is None for v in n.values()):
                continue
            b = b or {}
            table.append({'set': set_id, 'stage': stage, 'base': b, 'new': n})
            lines.append('| ' + ' | '.join([set_id, stage,
                                             st._fmt(b.get('f1')), st._fmt(n['f1']), _d(n['f1'], b.get('f1')),
                                             st._fmt(b.get('precision')), st._fmt(n['precision']),
                                             _d(n['precision'], b.get('precision')),
                                             st._fmt(b.get('recall')), st._fmt(n['recall']),
                                             _d(n['recall'], b.get('recall')),
                                             st._fmt(b.get('tab_accuracy')), st._fmt(n['tab_accuracy'])]) + ' |')
    # Preconditions: the new run must be decision-grade and on the baseline's clips and scorer.
    prov = res['provenance']
    checks = [('valid: true (no invalid clips, 4.5)', res.get('valid') is True),
              ('scored with mir_eval (8.3.7)', prov.get('matcher') == st.MATCHER_MIR_EVAL),
              ('sets clean, mix-m06, mix-m12 all present', all(s in res['sets'] for s in ('clean', 'mix-m06',
                                                                                           'mix-m12')))]
    if base_info:
        base_sets = base_info.get('set_manifest_sha256') or {}
        checks += [('set_manifest_sha256 equals the baseline per set (8.3.1)',
                    bool(base_sets) and all(prov.get('set_manifest_sha256', {}).get(s) == sha
                                            for s, sha in base_sets.items())),
                   ('scorer_sha256 equals the baseline (8.3.2)', prov.get('scorer_sha256') == base_info.get('scorer_sha256')),
                   ('product_commit equals the baseline (only separation differs, 8.3.6)',
                    prov.get('product_commit') == base_info.get('product_commit'))]
    lines += ['', '### Preconditions', '']
    lines += [f"- [{'x' if ok else ' '}] {name}" for name, ok in checks]
    if not base_info:
        lines.append('- [ ] baseline RUN_INFO.txt not given: manifest/scorer/product equality unchecked')
    m06 = _new_metrics(res, 'mix-m06', 'final')
    clean_new = _new_metrics(res, 'clean', 'final')['f1']
    clean_base = (base.get(('clean', 'final')) or {}).get('f1')
    drop = None if clean_new is None or clean_base is None else clean_base - clean_new
    rule = [(f"mix-m06 final F1 {st._fmt(m06['f1'])} >= {DECISION_MIN_F1:.2f}",
             m06['f1'] is not None and m06['f1'] >= DECISION_MIN_F1),
            (f"mix-m06 final precision {st._fmt(m06['precision'])} >= {DECISION_MIN_PRECISION:.2f}",
             m06['precision'] is not None and m06['precision'] >= DECISION_MIN_PRECISION),
            (f"clean final F1 drop {'—' if drop is None else format(drop, '+.3f')} (baseline {st._fmt(clean_base)}"
             f" - new {st._fmt(clean_new)}) <= {DECISION_MAX_CLEAN_DROP:.2f}",
             drop is not None and drop <= DECISION_MAX_CLEAN_DROP + 1e-9)]
    preconditions_ok = all(ok for _, ok in checks) and bool(base_info)
    rule_ok = all(ok for _, ok in rule)
    if not preconditions_ok:
        verdict = 'NOT DECIDABLE (a precondition above fails; the rule lines are informational only)'
    elif rule_ok:
        verdict = 'PURSUE: separation front end (option a) meets the proposed rule'
    else:
        verdict = 'DO NOT PURSUE on this evidence: the proposed rule is not met'
    lines += ['', '### Decision rule (SEPARATION_OPTIONS.md 7 step 9, proposed; pooled final metrics)', '']
    lines += [f"- [{'x' if ok else ' '}] {name}" for name, ok in rule]
    lines += ['', f'DECISION RULE: {verdict}', '']
    payload = {'table': table, 'checks': dict(checks), 'rule': dict(rule), 'preconditions_ok': preconditions_ok,
               'rule_met': rule_ok, 'verdict': verdict}
    return payload, lines


def compare_baseline(results_path: Path, summary_path: Path, run_info_path: Path | None = None,
                     baseline_results: Path | None = None) -> tuple[dict, str]:
    res = read_json(results_path)
    out: list[str] = ['# Comparison with the committed baseline', '']
    if baseline_results is not None and baseline_results.is_file():
        code, lines, _ = st.compare_results(read_json(baseline_results), res)
        out += [f'## score_transcription.py compare {baseline_results} <new> (exit {code})', '', *lines, '']
    else:
        out += [f"Baseline results.json {'not given' if baseline_results is None else 'not available: ' + str(baseline_results)}"
                ' (it lives in the baseline run artifact), so no paired bootstrap (8.4); side by side with the'
                ' committed SUMMARY.md instead.', '']
    base = parse_summary_md(summary_path.read_text(encoding='utf-8'))
    info = parse_run_info(run_info_path.read_text(encoding='utf-8')) if run_info_path and run_info_path.is_file() else None
    payload, lines = baseline_comparison(res, base, info, summary_path.parent.name)
    return payload, '\n'.join(out + lines)


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------

def merge(plan: dict, plan_dir: Path, sets_dir: Path, runs_dir: Path, hosted_dir: Path,
          product_repo: Path | None = None, extra: dict | None = None,
          separation: str | None = None) -> tuple[dict, list[str]]:
    """Returns (hosted.json content, problems). Any problem makes the run unusable.

    separation: the model every shard must have separated with (separation-shard-<k>.json);
    None (default) = no separation, and hosted.json has no `separation` key."""
    problems: list[str] = []
    shards = []
    for entry in plan['shards']:
        path = hosted_dir / f"shard-{entry['index']}.json"
        if not path.is_file():
            problems.append(f"shard {entry['index']}: status file missing (job failed or artifact missing)")
            continue
        shards.append(read_json(path))
    scorer_env = environment(product_repo, None)
    for key in CONSISTENT_KEYS:
        values = {json.dumps(s['environment'].get(key), sort_keys=True) for s in shards}
        if key != 'manifest_sha256' and product_repo is not None:
            values.add(json.dumps(scorer_env.get(key), sort_keys=True))
        if len(values) > 1:
            problems.append(f'{key} differs between shards/scoring job: {sorted(values)}')
    manifest_shas = {s['environment'].get('manifest_sha256') for s in shards}
    if manifest_shas and manifest_shas != {plan['full_manifest_sha256']}:
        problems.append(f"shard set manifests {sorted(map(str, manifest_shas))} != planned {plan['full_manifest_sha256']}")
    # Every planned run either has outputs or is a recorded failure (else outputs went missing).
    recorded = {(r['set'], r['clip_id'], r['kind']): r for s in shards for r in s['runs']}
    for entry in plan['shards']:
        for clip in entry['clips']:
            kinds = ['pipeline'] + (['solver'] if clip['set'] == 'clean' else [])
            for kind in kinds:
                key = (clip['set'], clip['clip_id'], kind)
                if key not in recorded:
                    continue  # shard missing: already a problem above
                if kind == 'pipeline':
                    base = runs_dir / clip['set'] / 'pipeline'
                    files = [base / f"{clip['clip_id']}.json", base / f"{clip['clip_id']}.stages.json"]
                else:
                    files = [runs_dir / 'clean' / 'solver' / f"{clip['clip_id']}.json"]
                if recorded[key]['exit'] == 0 and not all(f.is_file() for f in files):
                    problems.append(f'{key}: exit 0 but outputs missing after artifact merge')
    sep = merge_separation(plan, hosted_dir, {s['shard'] for s in shards}, separation, problems)
    cli_seconds = round(sum(s['cli_seconds'] for s in shards), 3)
    runs_dir.mkdir(parents=True, exist_ok=True)
    # Sequential CLI time, the closest equivalent of the PC's single-process wall clock (7 step 2).
    (runs_dir / 'wall.txt').write_text(f'wall_seconds={int(round(cli_seconds))}\n', encoding='utf-8')
    full = sets_dir / 'manifest.json'
    if plan['subset']:
        if full.is_file():
            shutil.copyfile(full, sets_dir / 'manifest.full.json')
        shutil.copyfile(plan_dir / 'scoring-manifest.json', full)
    if sha256_file(full) != plan['scoring_manifest_sha256']:
        problems.append('scoring manifest sha differs from plan')
    hosted = {
        'mode': 'github-hosted',
        'subset': plan['subset'],
        'sets': plan['sets'],
        'max_clips': plan['max_clips'],
        'n_clips': plan['n_clips'],
        'full_manifest_sha256': plan['full_manifest_sha256'],
        'scoring_manifest_sha256': plan['scoring_manifest_sha256'],
        'content_sha256_full': plan['content_sha256_full'],
        'content_sha256_selected': plan['content_sha256_selected'],
        'audio_seconds': plan['audio_seconds'],
        'cli_seconds_total': cli_seconds,
        'wall_seconds_note': 'results.json provenance.wall_seconds = summed sequential CLI seconds over shards',
        'shards': [{'shard': s['shard'], 'planned_clips': s['planned_clips'], 'audio_seconds': s['audio_seconds'],
                    'elapsed_seconds': s['elapsed_seconds'], 'cli_seconds': s['cli_seconds'],
                    'failures': s['failures'], 'cpu_count': s['environment'].get('cpu_count'),
                    'os': s['environment'].get('os')} for s in shards],
        'environment': {k: scorer_env.get(k) for k in CONSISTENT_KEYS if k != 'manifest_sha256'},
        'problems': problems,
    }
    if sep is not None:
        hosted['separation'] = sep
    if extra:
        hosted.update(extra)
    return hosted, problems


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Hosted eval-v1 run helpers (EVALUATION.md 7.1).')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--manifest', required=True)
    p.add_argument('--sets', required=True, choices=sorted(SET_CHOICES))
    p.add_argument('--max-clips', default='')
    p.add_argument('--max-shards', type=int, default=MAX_SHARDS)
    p.add_argument('--out', required=True)
    r = sub.add_parser('run-shard')
    r.add_argument('--plan', required=True)
    r.add_argument('--shard', type=int, required=True)
    r.add_argument('--sets-dir', required=True)
    r.add_argument('--runs', required=True)
    r.add_argument('--hosted', required=True)
    r.add_argument('--product-repo', required=True)
    r.add_argument('--timeout', type=float, default=DEFAULT_CLIP_TIMEOUT)
    r.add_argument('--node', default='node', help='node executable (tests pass a fake CLI)')
    r.add_argument('--cli-extra', default='', help='extra product CLI arguments for pipeline runs, one shell-style '
                   'string (e.g. "--separate /abs/model.onnx" for the extension\'s own separator)')
    r.add_argument('--wav-root', help='read <wav-root>/<set>/wav/<clip_id>.wav instead of the sets dir WAVs '
                   '(separated stems); refs, notes_in and manifest still come from --sets-dir')
    d = sub.add_parser('separate-shard', help='separate a shard\'s clips (SEPARATION_OPTIONS.md 7; research only)')
    d.add_argument('--plan', required=True)
    d.add_argument('--shard', type=int, required=True)
    d.add_argument('--sets-dir', required=True)
    d.add_argument('--out-root', required=True, help='alternative WAV root for run-shard --wav-root')
    d.add_argument('--work', required=True, help='scratch folder (stereo copies, stems; emptied per clip)')
    d.add_argument('--hosted', required=True, help='writes separation-shard-<k>.json and separate-shard<k>.log')
    d.add_argument('--model', required=True, choices=SEPARATION_MODELS)
    d.add_argument('--demucs', default='demucs', help='demucs executable, or for guitar_sep_v1_* the separator '
                   'command as one shell-style string (split with shlex)')
    d.add_argument('--ffmpeg', default='ffmpeg')
    d.add_argument('--timeout', type=float, default=DEFAULT_CLIP_TIMEOUT)
    d.add_argument('--env-json', help='JSON object of versions (demucs, torch, torchaudio, demucs_python)')
    m = sub.add_parser('merge')
    m.add_argument('--plan', required=True)
    m.add_argument('--sets-dir', required=True)
    m.add_argument('--runs', required=True)
    m.add_argument('--hosted', required=True)
    m.add_argument('--product-repo')
    m.add_argument('--extra', help='JSON object merged into hosted.json (workflow inputs, run id)')
    m.add_argument('--separation', choices=SEPARATION_MODELS,
                   help='require separation-shard-<k>.json from every shard with this model')
    c = sub.add_parser('compare-baseline', help='side by side with a committed SUMMARY.md + decision rule')
    c.add_argument('--results', required=True, help='new results.json')
    c.add_argument('--baseline-summary', required=True, help='committed SUMMARY.md of the baseline run')
    c.add_argument('--baseline-run-info', help='committed RUN_INFO.txt of the baseline run (comparability checks)')
    c.add_argument('--baseline-results', help='baseline results.json; if the file exists, also run `compare`')
    c.add_argument('--out', help='write the markdown here')
    m.add_argument('--out', required=True, help='path of hosted.json')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == 'plan':
        plan = make_plan(Path(args.manifest), args.sets, args.max_clips, Path(args.out), args.max_shards)
        print(f"clips={plan['n_clips']} subset={str(plan['subset']).lower()} shards={len(plan['shards'])} "
              f"audio_seconds={plan['audio_seconds']}")
        for s in plan['shards']:
            print(f"shard={s['index']} clips={len(s['clips'])} audio_seconds={s['audio_seconds']}")
        print('shard_indices=' + json.dumps([s['index'] for s in plan['shards']]))
        return 0
    if args.command == 'run-shard':
        product = Path(args.product_repo)
        ext = product / 'extension' if (product / 'extension').is_dir() else product
        status = run_shard(read_json(Path(args.plan)), args.shard, Path(args.sets_dir), Path(args.runs),
                           Path(args.hosted), ext, [args.node], args.timeout, product,
                           Path(args.wav_root) if args.wav_root else None, shlex.split(args.cli_extra))
        print(f"shard={args.shard} runs={len(status['runs'])} failures={len(status['failures'])} "
              f"cli_seconds={status['cli_seconds']} audio_seconds={status['audio_seconds']}")
        return 0  # failed clips are scored as invalid; the run is then marked valid: false
    if args.command == 'separate-shard':
        status = separate_shard(read_json(Path(args.plan)), args.shard, Path(args.sets_dir), Path(args.out_root),
                                Path(args.work), Path(args.hosted), args.model, shlex.split(args.demucs), args.ffmpeg,
                                args.timeout, read_json(Path(args.env_json)) if args.env_json else None)
        print(f"shard={args.shard} separated={status['planned_clips'] - len(status['failures'])}/"
              f"{status['planned_clips']} demucs_seconds={status['demucs_seconds']} "
              f"audio_seconds={status['audio_seconds']}")
        return 0  # a failed clip has no WAV: its CLI run fails and the scorer lists it as invalid
    if args.command == 'compare-baseline':
        _, text = compare_baseline(Path(args.results), Path(args.baseline_summary),
                                   Path(args.baseline_run_info) if args.baseline_run_info else None,
                                   Path(args.baseline_results) if args.baseline_results else None)
        print(text)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + '\n', encoding='utf-8')
        return 0
    if args.command == 'merge':
        plan_path = Path(args.plan)
        hosted, problems = merge(read_json(plan_path), plan_path.parent, Path(args.sets_dir), Path(args.runs),
                                 Path(args.hosted), Path(args.product_repo) if args.product_repo else None,
                                 json.loads(args.extra) if args.extra else None, args.separation)
        write_json(Path(args.out), hosted)
        for line in problems:
            print(f'::error::{line}')
        failures = [f for s in hosted['shards'] for f in s['failures']]
        print(f"shards={len(hosted['shards'])} cli_failures={len(failures)} problems={len(problems)}")
        # Scoring still runs so the partial results are visible; hosted.json `problems` makes the
        # workflow's last step fail, and such a run is not usable (EVALUATION.md 7.1).
        return 0
    return 2


if __name__ == '__main__':
    sys.exit(main())
