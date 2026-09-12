from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def cluster_count(times: list[float], tolerance_seconds: float) -> int:
    if not times:
        return 0
    ordered = sorted(float(x) for x in times)
    count = 1
    anchor = ordered[0]
    for value in ordered[1:]:
        if value - anchor > tolerance_seconds:
            count += 1
            anchor = value
    return count


def summarize(rows: list[dict], label: str) -> dict:
    gaps_ms: list[float] = []
    attacks = 0
    tracks = 0
    for row in rows:
        times = sorted(float(x) for x in row.get('attack_times') or [])
        if not times:
            continue
        tracks += 1
        attacks += len(times)
        gaps_ms.extend((np.diff(np.asarray(times)) * 1000.0).tolist())

    gaps = np.asarray(gaps_ms, dtype=np.float64)
    result = {
        'group': label,
        'tracks': tracks,
        'attack_annotations': attacks,
        'gap_percentiles_ms': {
            'p01': float(np.percentile(gaps, 1)) if gaps.size else None,
            'p05': float(np.percentile(gaps, 5)) if gaps.size else None,
            'p10': float(np.percentile(gaps, 10)) if gaps.size else None,
            'p25': float(np.percentile(gaps, 25)) if gaps.size else None,
            'p50': float(np.percentile(gaps, 50)) if gaps.size else None,
        },
        'gap_fraction': {},
        'clustered_counts': {},
    }
    for ms in (5, 10, 15, 20, 25, 30, 40, 50):
        result['gap_fraction'][f'le_{ms}ms'] = float(np.mean(gaps <= ms)) if gaps.size else 0.0
        clustered = sum(cluster_count(row.get('attack_times') or [], ms / 1000.0) for row in rows)
        result['clustered_counts'][f'{ms}ms'] = {
            'events': int(clustered),
            'reduction_fraction': float(1.0 - clustered / max(attacks, 1)),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.manifest).read_text(encoding='utf-8').splitlines() if line.strip()]
    comp = [r for r in rows if '_comp_' in Path(r['audio']).name]
    solo = [r for r in rows if '_solo_' in Path(r['audio']).name]

    print(json.dumps(summarize(rows, 'all'), indent=2))
    print(json.dumps(summarize(comp, 'comp'), indent=2))
    print(json.dumps(summarize(solo, 'solo'), indent=2))


if __name__ == '__main__':
    main()
