"""Helpers for the hosted eval-v1 run (.github/workflows/eval-baseline.yml, EVALUATION.md 7.1).

Subcommands (all paths are plain folders; nothing here touches audio content):
  plan       choose the clips to run (sets, optional max_clips) and split them into shards
             balanced by clip duration; write plan.json, the scoring manifest and the shard list
  run-shard  run the product CLI over one shard's clips exactly as EVALUATION.md 7 step 2
             prescribes (pipeline with --dump-stages; solver-only with --notes-in on clean refs)
  merge      after all shards: check every shard ran in the same environment, write
             <runs>/wall.txt, install the scoring manifest, write hosted.json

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


def run_shard(plan: dict, shard: int, sets_dir: Path, runs_dir: Path, hosted_dir: Path, extension_dir: Path,
              node: list[str] | None = None, timeout: float = DEFAULT_CLIP_TIMEOUT,
              product_repo: Path | None = None) -> dict:
    node = node or ['node']
    entry = next((s for s in plan['shards'] if s['index'] == shard), None)
    if entry is None:
        raise ValueError(f'shard {shard} not in plan ({len(plan["shards"])} shards)')
    rows: list[dict] = []
    t0 = time.monotonic()
    for clip in entry['clips']:
        set_id, clip_id = clip['set'], clip['clip_id']
        wav = (sets_dir / set_id / 'wav' / f'{clip_id}.wav').resolve()
        out = (runs_dir / set_id / 'pipeline' / f'{clip_id}.json').resolve()
        stages = out.with_name(f'{clip_id}.stages.json')
        out.parent.mkdir(parents=True, exist_ok=True)
        log = runs_dir / set_id / f'cli-shard{shard}.log'
        cmd = node + ['tools/transcribe.mjs', str(wav), str(out), '--instrument', 'guitar', '--dump-stages']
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
    write_json(hosted_dir / f'shard-{shard}.json', status)
    return status


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------

def merge(plan: dict, plan_dir: Path, sets_dir: Path, runs_dir: Path, hosted_dir: Path,
          product_repo: Path | None = None, extra: dict | None = None) -> tuple[dict, list[str]]:
    """Returns (hosted.json content, problems). Any problem makes the run unusable."""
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
    m = sub.add_parser('merge')
    m.add_argument('--plan', required=True)
    m.add_argument('--sets-dir', required=True)
    m.add_argument('--runs', required=True)
    m.add_argument('--hosted', required=True)
    m.add_argument('--product-repo')
    m.add_argument('--extra', help='JSON object merged into hosted.json (workflow inputs, run id)')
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
                           Path(args.hosted), ext, [args.node], args.timeout, product)
        print(f"shard={args.shard} runs={len(status['runs'])} failures={len(status['failures'])} "
              f"cli_seconds={status['cli_seconds']} audio_seconds={status['audio_seconds']}")
        return 0  # failed clips are scored as invalid; the run is then marked valid: false
    if args.command == 'merge':
        plan_path = Path(args.plan)
        hosted, problems = merge(read_json(plan_path), plan_path.parent, Path(args.sets_dir), Path(args.runs),
                                 Path(args.hosted), Path(args.product_repo) if args.product_repo else None,
                                 json.loads(args.extra) if args.extra else None)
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
