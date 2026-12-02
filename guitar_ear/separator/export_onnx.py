"""Export random-weight `guitar-sep-v1` presets to ONNX (fp32 + int8 dynamic) for the P1 speed probe.

docs/SEPARATOR_PLAN.md section 6 P1 / gate G1. The weights are random (seeded); these files
only measure speed and size and must never be used for separation.

    python guitar_ear/separator/export_onnx.py --variant c --out-dir bench/separator/models

Writes, per variant:  sep-<variant>.fp32.onnx, sep-<variant>.int8.onnx  and one
export_report.json (params, MACs, sizes, sha256, torch-vs-ORT parity, int8 op list).

Fixed graph contract: input spec[1,2,1024,259] float32; outputs mask[1,2,1024,259],
presence_logits[1,259], presence_tf[1,128,259]. Opset 17. No STFT ops (JS does the STFT).
"""
from __future__ import annotations

import argparse
import hashlib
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

DEFAULT_SEED = 20261202
INPUT_NAME = 'spec'
OUTPUT_NAMES = ('mask', 'presence_logits', 'presence_tf')
# Tried in order; the first list whose quantised model loads and runs in onnxruntime CPU wins.
# ConvInteger on the CPU EP needs uint8 weights, hence QUInt8 throughout.
INT8_OP_CHOICES = (('Conv', 'MatMul', 'Gemm'), ('Conv',), ('MatMul', 'Gemm'))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def example_input(cfg: sepm.SeparatorConfig, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((1, 2, cfg.n_bins, cfg.n_frames)).astype(np.float32)


def export_fp32(name: str, out_path: Path, seed: int, opset: int):
    import torch

    net = sepm.build_model(name, seed=seed).eval()
    cfg = net.cfg
    x = torch.from_numpy(example_input(cfg, seed + 1))
    outputs = list(OUTPUT_NAMES if cfg.presence_tf_bins else OUTPUT_NAMES[:2])
    with torch.inference_mode():
        ref = [t.numpy() for t in net(x)]
    t0 = time.perf_counter()
    kwargs = dict(input_names=[INPUT_NAME], output_names=outputs, opset_version=opset,
                  do_constant_folding=True)
    try:
        torch.onnx.export(net, (x,), str(out_path), dynamo=False, **kwargs)
    except TypeError:  # torch without the dynamo keyword
        torch.onnx.export(net, (x,), str(out_path), **kwargs)
    return net, x.numpy(), ref, outputs, time.perf_counter() - t0


def run_ort(path: Path, x: np.ndarray):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1   # deterministic, and comparable across machines
    sess = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
    return sess.run(None, {INPUT_NAME: x})


def diff_stats(ref: list[np.ndarray], got: list[np.ndarray], names: list[str]) -> dict:
    out = {}
    for n, r, g in zip(names, ref, got):
        if r.shape != g.shape:
            raise AssertionError(f'{n}: shape {g.shape} != torch {r.shape}')
        err = np.abs(r.astype(np.float64) - g.astype(np.float64))
        rms = float(np.sqrt(np.mean(r.astype(np.float64) ** 2)) + 1e-12)
        out[n] = {'shape': list(r.shape), 'max_abs': float(err.max()),
                  'rel_rms': float(np.sqrt(np.mean(err ** 2)) / rms),
                  'finite': bool(np.isfinite(g).all())}
    return out


def quantize_int8(fp32_path: Path, int8_path: Path, x: np.ndarray):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    failures = []
    for ops in INT8_OP_CHOICES:
        try:
            quantize_dynamic(str(fp32_path), str(int8_path), op_types_to_quantize=list(ops),
                             weight_type=QuantType.QUInt8, per_channel=False)
            got = run_ort(int8_path, x)
            return list(ops), got, failures
        except Exception as exc:  # noqa: BLE001 - record and try the next op set
            failures.append({'ops': list(ops), 'error': f'{type(exc).__name__}: {exc}'[:500]})
    raise RuntimeError(f'int8 quantisation failed for every op set: {failures}')


def export_variant(name: str, out_dir: Path, seed: int, opset: int, atol: float, rtol: float,
                   int8: bool) -> dict:
    import onnx

    cfg = sepm.get_config(name)
    counts = sepm.analytic_counts(cfg)
    fp32_path = out_dir / f'sep-{name}.fp32.onnx'
    net, x, ref, outputs, export_s = export_fp32(name, fp32_path, seed, opset)
    params_torch = sepm.count_parameters(net)
    graph = onnx.load(str(fp32_path))
    onnx.checker.check_model(graph)
    op_types = sorted({n.op_type for n in graph.graph.node})
    banned = sorted(set(op_types) & {'STFT', 'DFT', 'ConvTranspose', 'Resize', 'Loop', 'If', 'Scan'})
    if banned:
        raise AssertionError(f'{name}: graph contains ops outside the browser contract: {banned}')
    got = run_ort(fp32_path, x)
    parity = diff_stats(ref, got, outputs)
    for n, r, g in zip(outputs, ref, got):
        np.testing.assert_allclose(g, r, atol=atol, rtol=rtol, err_msg=f'{name} fp32 {n}')
    row = {
        'variant': name,
        'seed': seed,
        'config': cfg.to_json(),
        'params_analytic': counts['params'],
        'params_torch': params_torch,
        'gmac_per_audio_second': counts['gmac_per_audio_second'],
        'macs_per_chunk': counts['macs_per_chunk'],
        'input': {INPUT_NAME: [1, 2, cfg.n_bins, cfg.n_frames]},
        'outputs': {n: list(r.shape) for n, r in zip(outputs, ref)},
        'opset': opset,
        'fp32': {'file': fp32_path.name, 'bytes': fp32_path.stat().st_size,
                 'mb': fp32_path.stat().st_size / 1e6, 'sha256': sha256_file(fp32_path),
                 'op_types': op_types, 'export_seconds': round(export_s, 2),
                 'parity_vs_torch': parity, 'atol': atol, 'rtol': rtol},
    }
    print(f"SEP_EXPORT variant={name} params={params_torch:,} (analytic {counts['params']:,}) "
          f"gmac_per_audio_s={counts['gmac_per_audio_second']:.3f} "
          f"fp32={row['fp32']['mb']:.2f}MB max_abs_vs_torch="
          f"{max(v['max_abs'] for v in parity.values()):.2e}")
    if params_torch != counts['params']:
        raise AssertionError(f'{name}: torch params {params_torch} != analytic {counts["params"]}')
    if int8:
        int8_path = out_dir / f'sep-{name}.int8.onnx'
        ops, got8, failures = quantize_int8(fp32_path, int8_path, x)
        stats8 = diff_stats(ref, got8, outputs)
        if not all(v['finite'] for v in stats8.values()):
            raise AssertionError(f'{name}: int8 outputs are not finite')
        q_ops = sorted({n.op_type for n in onnx.load(str(int8_path)).graph.node})
        row['int8'] = {'file': int8_path.name, 'bytes': int8_path.stat().st_size,
                       'mb': int8_path.stat().st_size / 1e6, 'sha256': sha256_file(int8_path),
                       'quantized_op_types': ops, 'op_types': q_ops, 'failed_attempts': failures,
                       'error_vs_torch_fp32': stats8}
        print(f"SEP_EXPORT variant={name} int8={row['int8']['mb']:.2f}MB ops={'+'.join(ops)} "
              f"mask_rel_rms_vs_fp32={stats8['mask']['rel_rms']:.3f}")
    return row


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description='Export random-weight separator presets to ONNX.')
    ap.add_argument('--variant', action='append',
                    help=f'preset name, repeatable or comma-separated; default c. Known: {sorted(sepm.PRESETS)}')
    ap.add_argument('--out-dir', default=str(REPO_ROOT / 'bench' / 'separator' / 'models'))
    ap.add_argument('--out', help='single-file shortcut: path of the int8 (or fp32) model for one variant')
    ap.add_argument('--seed', type=int, default=DEFAULT_SEED)
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--atol', type=float, default=2e-4)
    ap.add_argument('--rtol', type=float, default=1e-3)
    ap.add_argument('--no-int8', action='store_true')
    ap.add_argument('--report', help='export report JSON path (default <out-dir>/export_report.json)')
    args = ap.parse_args(argv)
    if args.opset < 17:
        ap.error('opset must be >= 17 (LayerNormalization)')

    import onnx
    import onnxruntime
    import torch

    variants: list[str] = []
    for v in args.variant or ['c']:
        variants.extend(s.strip() for s in v.split(',') if s.strip())
    for v in variants:
        sepm.get_config(v)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = [export_variant(v, out_dir, args.seed, args.opset, args.atol, args.rtol, not args.no_int8)
            for v in variants]
    if args.out:
        if len(rows) != 1:
            ap.error('--out works with exactly one variant')
        src = out_dir / rows[0]['int8' if 'int8' in rows[0] else 'fp32']['file']
        dst = Path(args.out)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve():
            dst.write_bytes(src.read_bytes())
        print(f'SEP_EXPORT copied {src.name} -> {dst}')
    report = {
        'what': 'random-weight separator exports for the P1 browser speed probe (not for separation)',
        'python': platform.python_version(),
        'torch': torch.__version__, 'onnx': onnx.__version__, 'onnxruntime': onnxruntime.__version__,
        'numpy': np.__version__,
        'contract': {'sample_rate': sepm.SAMPLE_RATE, 'n_fft': sepm.N_FFT, 'hop': sepm.HOP,
                     'n_bins': sepm.N_BINS, 'chunk_samples': sepm.CHUNK_SAMPLES,
                     'n_frames': sepm.N_FRAMES},
        'variants': rows,
    }
    report_path = Path(args.report) if args.report else out_dir / 'export_report.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for r in rows:
        size_line = f"fp32={r['fp32']['mb']:.2f}MB"
        if 'int8' in r:
            size_line += f" int8={r['int8']['mb']:.2f}MB"
        print(f"SEP_MODEL_SIZE variant={r['variant']} {size_line} (G1 limit 15 MB)")
    print(f'SEP_EXPORT_REPORT {report_path}')
    return report


if __name__ == '__main__':
    main()
