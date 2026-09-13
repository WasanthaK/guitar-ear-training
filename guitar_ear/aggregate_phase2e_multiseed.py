from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('files', nargs='+')
    args = parser.parse_args()

    rows = []
    for value in args.files:
        path = Path(value)
        report = json.loads(path.read_text(encoding='utf-8-sig'))
        test = report['test']
        rows.append({
            'file': path.name,
            'phase2d_f1': float(test['phase2d_audio_only']['f1']),
            'phase2e_f1': float(test['phase2e_rhythm']['f1']),
            'f1_gain': float(test['rhythm_f1_gain_vs_phase2d']),
            'precision_gain': float(test['rhythm_precision_gain_vs_phase2d']),
            'recall_gain': float(test['rhythm_recall_gain_vs_phase2d']),
            'zero_diff': float(test['max_zero_vs_phase2d_logit_diff']),
            'presence_diff': float(test['max_presence_logit_diff']),
        })

    gains = [row['f1_gain'] for row in rows]
    precision_gains = [row['precision_gain'] for row in rows]
    recall_gains = [row['recall_gain'] for row in rows]
    summary = {
        'runs': rows,
        'count': len(rows),
        'mean_f1_gain': statistics.mean(gains),
        'median_f1_gain': statistics.median(gains),
        'min_f1_gain': min(gains),
        'max_f1_gain': max(gains),
        'stdev_f1_gain': statistics.stdev(gains) if len(gains) > 1 else 0.0,
        'positive_gain_runs': sum(gain > 0 for gain in gains),
        'mean_precision_gain': statistics.mean(precision_gains),
        'mean_recall_gain': statistics.mean(recall_gains),
        'all_zero_rhythm_parity_exact': all(row['zero_diff'] == 0.0 for row in rows),
        'all_presence_parity_exact': all(row['presence_diff'] == 0.0 for row in rows),
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
