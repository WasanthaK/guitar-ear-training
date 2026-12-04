"""Export a trained guitar-sep-v1 checkpoint (EMA weights) to ONNX and check it (phase P3).

    python guitar_ear/separator/export_checkpoint.py --checkpoint D:/guitar-ear-sep/checkpoints/sep-v1-pilot/best.pt \
        --name guitar-sep-v1-pilot --out-dir D:/guitar-ear-sep/exports/sep-v1-pilot --cache D:/guitar-ear-sep/cache22k

Writes to --out-dir:
    <name>.fp32.onnx, <name>.int8.onnx   same graph contract as P1 (input spec[1,2,1024,259])
    SHA256SUMS                            for the release and the hosted eval's integrity check
    export_report.json                    sizes, hashes, parity, and the quality check below
    MODEL_CARD.md                         what it is, training data and licences (CC BY 4.0 credits)

Quality check: `--val-n` sep-val-slakh clips (the trainer's fixed set) separated three ways -
torch `separate()` (training code), ORT fp32 and ORT int8 through onnx_separate.Separator (the
eval/browser-style numpy pipeline) - reporting SDRi for each. The int8 drop tells us whether the
browser model can stay int8.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from guitar_ear.separator import model as sepm  # noqa: E402
from guitar_ear.separator.export_onnx import (INPUT_NAME, OUTPUT_NAMES, diff_stats, quantize_int8,  # noqa: E402
                                              run_ort, sha256_file)

LICENCE_CREDITS = [
    ('Slakh2100-redux', 'Manilow, Wichern, Seetharaman, Le Roux (2019)', 'CC BY 4.0', 'https://zenodo.org/records/4599666'),
    ('GuitarSet (players 00-04)', 'Xi, Bittner, Pauwels, Ye, Bello (2018)', 'CC BY 4.0', 'https://zenodo.org/records/3371780'),
    ('Guitar-TECHS', 'Guitar-TECHS authors (2025)', 'CC BY 4.0', 'https://zenodo.org/records/14963133'),
    ('NSynth', 'Engel et al. (2017)', 'CC BY 4.0', 'https://magenta.tensorflow.org/datasets/nsynth'),
]


def config_from_checkpoint(raw: dict) -> sepm.SeparatorConfig:
    fields = {f.name for f in dataclasses.fields(sepm.SeparatorConfig)}
    vals = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items() if k in fields}
    return sepm.SeparatorConfig(**vals)


def load_net(path: Path):
    import torch

    st = torch.load(path, map_location='cpu', weights_only=False)
    cfg = config_from_checkpoint(st['config'])
    net = sepm.build_model(cfg).eval()
    weights = st.get('ema') or st['model']
    sd = net.state_dict()
    net.load_state_dict({k: v.to(sd[k].dtype) for k, v in weights.items()})
    meta = {k: st.get(k) for k in ('step', 'examples') if k in st}
    if isinstance(st.get('val'), dict):
        meta['val'] = st['val']
    return net, cfg, meta


def export(net, cfg, out_path: Path, opset: int):
    import torch

    rng = np.random.default_rng(1)
    x = torch.from_numpy(rng.standard_normal((1, 2, cfg.n_bins, cfg.n_frames)).astype(np.float32))
    outputs = list(OUTPUT_NAMES if cfg.presence_tf_bins else OUTPUT_NAMES[:2])
    with torch.inference_mode():
        ref = [t.numpy() for t in net(x)]
    kwargs = dict(input_names=[INPUT_NAME], output_names=outputs, opset_version=opset, do_constant_folding=True)
    try:
        torch.onnx.export(net, (x,), str(out_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(net, (x,), str(out_path), **kwargs)
    return x.numpy(), ref, outputs


def quality_check(net, fp32: Path, int8: Path, cache: Path, n: int) -> dict:
    import torch

    from guitar_ear.separator import eval_sets
    from guitar_ear.separator.onnx_separate import Separator
    from guitar_ear.separator.sep_torch import separate

    es = eval_sets.build_val_slakh(cache, n)
    out = {'set': 'sep-val-slakh', 'clips': len(es)}
    with torch.inference_mode():
        est = np.concatenate([separate(net, torch.from_numpy(es.mix[i:i + 8]))[0].numpy()
                              for i in range(0, len(es), 8)])
    out['torch'] = eval_sets.sdr_report(es.mix, es.target, est)
    for name, path in (('ort_fp32', fp32), ('ort_int8', int8)):
        sep = Separator(path)
        t0 = time.perf_counter()
        est = np.stack([sep.chunk(es.mix[i].astype(np.float64)) for i in range(len(es))])
        out[name] = eval_sets.sdr_report(es.mix, es.target, est)
        out[name]['seconds_per_chunk'] = round((time.perf_counter() - t0) / max(1, len(es)), 4)
    out['int8_sdri_drop_db'] = out['ort_fp32']['sdri_db'] - out['ort_int8']['sdri_db']
    out['fp32_vs_torch_sdri_db'] = out['ort_fp32']['sdri_db'] - out['torch']['sdri_db']
    return out


def model_card(name: str, cfg, meta: dict, report: dict, licence: str = 'CC BY-NC 4.0') -> str:
    q = report.get('quality', {})
    lines = [
        f'# {name}', '',
        'Guitar separator for the free Guitar Ear browser extension: given a song, it estimates the guitar part, '
        'so the note transcriber hears the guitar instead of the whole band.', '',
        '**Status: pilot, research only.** Trained in phase P3 of docs/SEPARATOR_PLAN.md; not yet gated for shipping (G5).', '',
        '## Model', '',
        f'- Architecture: band-split U-Net with dual-path transformer bottleneck, preset `{cfg.name}`, '
        f'{report["params"]:,} parameters.',
        '- Input contract: 22.05 kHz mono, 5.99 s chunks; `spec[1,2,1024,259]` = (re, im) of the STFT '
        '(n_fft 2048, hop 512, periodic Hann, centre/reflect) divided by the chunk RMS. Output `mask[1,2,1024,259]` '
        '(complex mask, applied to the unscaled spectrum) and `presence_logits[1,259]`.',
        '- Reference pipeline: `guitar_ear/separator/onnx_separate.py` (numpy + onnxruntime).',
        f'- Trained {meta.get("examples", "?"):,} examples (step {meta.get("step", "?")}); exported weights are the EMA weights.',
        '', '## Files', '',
    ]
    for k in ('fp32', 'int8'):
        f = report[k]
        lines.append(f'- `{f["file"]}`  {f["bytes"]:,} bytes  sha256 `{f["sha256"]}`')
    if q:
        lines += ['', '## Quality (Slakh validation, 5.99 s excerpts)', '',
                  '| Pipeline | SDRi (dB) | uSDR (dB) |', '|---|---|---|']
        for k in ('torch', 'ort_fp32', 'ort_int8'):
            lines.append(f'| {k} | {q[k]["sdri_db"]:.2f} | {q[k]["usdr_db"]:.2f} |')
        lines.append(f'\n{q["clips"]} clips. These are separation scores only; the transcription accuracy '
                     'test (eval-v1) is reported separately.')
    lines += ['', '## Training data and credits', '',
              'Trained only on datasets licensed CC BY 4.0 (see LICENCES.md in WasanthaK/guitar-ear-training). '
              'No evaluation-set material (GuitarSet player 05, BabySlakh Track00018-20) was used.', '']
    for ds, who, lic, url in LICENCE_CREDITS:
        lines.append(f'- {ds}: {who}, {lic}, {url}')
    lines += ['', '## Licence', '',
              f'The model weights are licensed under **{licence}** '
              f'(https://creativecommons.org/licenses/by-nc/4.0/): free to use, share and adapt for '
              'non-commercial purposes, with credit to "Guitar Ear (WasanthaK)" and the datasets above. '
              'Commercial use needs the owner\'s permission.', '']
    return '\n'.join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True, type=Path)
    ap.add_argument('--name', required=True, help='file stem, e.g. guitar-sep-v1-pilot')
    ap.add_argument('--out-dir', required=True, type=Path)
    ap.add_argument('--cache', type=Path, help='cache22k for the quality check (skipped if omitted)')
    ap.add_argument('--val-n', type=int, default=100)
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--licence', default='CC BY-NC 4.0', help='licence of the weights (owner decision, 4 Dec 2026)')
    args = ap.parse_args(argv)

    import onnx
    import onnxruntime
    import torch

    torch.set_num_threads(4)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    net, cfg, meta = load_net(args.checkpoint)
    fp32 = args.out_dir / f'{args.name}.fp32.onnx'
    int8 = args.out_dir / f'{args.name}.int8.onnx'
    x, ref, outputs = export(net, cfg, fp32, args.opset)
    onnx.checker.check_model(onnx.load(str(fp32)))
    op_types = sorted({nd.op_type for nd in onnx.load(str(fp32)).graph.node})
    banned = sorted(set(op_types) & {'STFT', 'DFT', 'ConvTranspose', 'Resize', 'Loop', 'If', 'Scan'})
    if banned:
        raise SystemExit(f'graph contains ops outside the browser contract: {banned}')
    parity = diff_stats(ref, run_ort(fp32, x), outputs)
    ops8, got8, failures = quantize_int8(fp32, int8, x)
    report = {
        'name': args.name, 'checkpoint': str(args.checkpoint), 'checkpoint_meta': meta,
        'licence': args.licence, 'config': cfg.to_json(), 'params': sepm.count_parameters(net), 'opset': args.opset,
        'python': platform.python_version(), 'torch': torch.__version__, 'onnx': onnx.__version__,
        'onnxruntime': onnxruntime.__version__, 'numpy': np.__version__,
        'fp32': {'file': fp32.name, 'bytes': fp32.stat().st_size, 'sha256': sha256_file(fp32),
                 'op_types': op_types, 'parity_vs_torch': parity},
        'int8': {'file': int8.name, 'bytes': int8.stat().st_size, 'sha256': sha256_file(int8),
                 'quantized_op_types': ops8, 'failed_attempts': failures,
                 'error_vs_torch_fp32': diff_stats(ref, got8, outputs)},
    }
    print(f"SEP_EXPORT {args.name}: params={report['params']:,} fp32={report['fp32']['bytes']/1e6:.2f}MB "
          f"int8={report['int8']['bytes']/1e6:.2f}MB max_abs_fp32_vs_torch="
          f"{max(v['max_abs'] for v in parity.values()):.2e}", flush=True)
    if args.cache:
        report['quality'] = quality_check(net, fp32, int8, args.cache, args.val_n)
        q = report['quality']
        print(f"SEP_QUALITY clips={q['clips']} SDRi torch={q['torch']['sdri_db']:.2f} "
              f"ort_fp32={q['ort_fp32']['sdri_db']:.2f} ort_int8={q['ort_int8']['sdri_db']:.2f} dB "
              f"(int8 drop {q['int8_sdri_drop_db']:.2f} dB; {q['ort_int8']['seconds_per_chunk']:.3f} s/chunk int8)", flush=True)
    with open(args.out_dir / 'SHA256SUMS', 'w', encoding='utf-8', newline='\n') as fh:   # LF even on Windows
        fh.write(''.join(f"{report[k]['sha256']}  {report[k]['file']}\n" for k in ('fp32', 'int8')))
    (args.out_dir / 'export_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (args.out_dir / 'MODEL_CARD.md').write_text(model_card(args.name, cfg, meta, report, args.licence), encoding='utf-8')
    print(f'SEP_EXPORT_DIR {args.out_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
