"""Train `guitar-sep-v1` (docs/SEPARATOR_PLAN.md section 4, phase P2).

Runs on the private Windows runner (RTX 4090 shared, 2-3 GB of VRAM) or on CPU for tests:

    python guitar_ear/separator/train.py --cache D:/guitar-ear-sep/cache22k \
        --out D:/guitar-ear-sep/checkpoints/sep-v1-pilot --run-dir D:/guitar-ear-sep/runs/sep-p2/<id> \
        --preset c_ftx --hours 6 --plan-examples 1500000

What it does:
- **VRAM cap** (plan 4): budget = min(free - 600, 2800) MiB on Ampere/Ada+, min(free - 500, 4000)
  on Pascal; refuses to start below 2200 MiB free; `set_per_process_memory_fraction`.
- **Batch probe**: 16, 12, 8, 6, 4, 2 for 3 fwd+bwd steps on worst-case 5.99 s chunks, keeps the
  largest that peaks <= 85 % of the budget; accum = ceil(32 / batch). Below 4 it turns on
  gradient checkpointing in the encoder/decoder and probes again.
- **Optimiser**: AdamW lr 5e-4, warmup (2k steps, or 10 % of a short run), cosine decay to
  `plan-examples`, weight decay 1e-2, clip 5.0, EMA 0.999 (EMA weights are validated/saved as
  `ema`). fp16 autocast + GradScaler on GPUs with fast fp16 (not Pascal).
- **Sessions**: stops after `--hours` or `--max-examples`; writes `latest.pt` every
  `--save-minutes` and at the end (also on Ctrl+C); the next run with the same `--out` resumes.
- **Validation** every `--val-every` examples on sep-val-slakh (SDR) and sep-leak (leakage),
  keeps `best.pt` by sep-val-slakh SDRi.
- Logs: `<run-dir>/train_log.jsonl`, `val_log.jsonl`, `run_summary.json` (with the gate G2 checks).
Nothing here writes audio.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from guitar_ear.separator import data as sepdata  # noqa: E402
from guitar_ear.separator import eval_sets  # noqa: E402
from guitar_ear.separator.model import SeparatorConfig, build_model, count_parameters, get_config  # noqa: E402
from guitar_ear.separator.sep_torch import separate, separation_loss  # noqa: E402

PROBE_BATCHES = (16, 12, 8, 6, 4, 2)
EFFECTIVE_BATCH = 32
MIN_FREE_MIB = 2200


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, sort_keys=True) + '\n')


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(tmp, path)


# ---------------------------------------------------------------- data
class MixStream(torch.utils.data.IterableDataset):
    """Endless stream of mixer examples; each worker has its own seed (run seed, session, worker)."""

    def __init__(self, mixer: sepdata.Mixer, seed: int, session: int) -> None:
        super().__init__()
        self.mixer, self.seed, self.session = mixer, seed, session

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker = info.id if info is not None else 0
        k = 0
        while True:
            ex = self.mixer.example(sepdata.example_rng(self.seed, self.session, worker, k))
            k += 1
            yield {'mix': torch.from_numpy(ex['mix']), 'target': torch.from_numpy(ex['target']),
                   'mode': ex['mode'], 'silent': ex['silent'], 'hard_neg': ex['hard_neg']}


# ---------------------------------------------------------------- device and memory
def gpu_budget_mib(device: torch.device, override: int | None) -> tuple[int | None, dict]:
    if device.type != 'cuda':
        return None, {}
    free, total = torch.cuda.mem_get_info(device)
    free_mib, total_mib = free // 2**20, total // 2**20
    major, _ = torch.cuda.get_device_capability(device)
    info = {'gpu': torch.cuda.get_device_name(device), 'free_mib': int(free_mib), 'total_mib': int(total_mib),
            'compute_capability_major': major}
    if free_mib < MIN_FREE_MIB:
        raise SystemExit(f'only {free_mib} MiB free on {info["gpu"]}; need >= {MIN_FREE_MIB} MiB (plan 4). '
                         'Free some GPU memory or try later.')
    budget = override or (min(free_mib - 600, 2800) if major >= 7 else min(free_mib - 500, 4000))
    torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total_mib), device)
    info['budget_mib'] = int(budget)
    return int(budget), info


def use_amp(device: torch.device, flag: str) -> bool:
    if flag != 'auto':
        return flag == 'on' and device.type == 'cuda'
    return device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 7


def enable_grad_checkpointing(model: torch.nn.Module) -> None:
    """Recompute encoder/decoder levels in backward (state_dict keys unchanged)."""
    for level in list(model.enc) + list(model.dec):
        fwd = level.forward
        level.forward = (lambda f: (lambda x: checkpoint(f, x, use_reentrant=False)))(fwd)


def _probe_one(cfg: SeparatorConfig, device: torch.device, b: int, ckpt: bool, amp: bool, steps: int) -> tuple[bool, int, int]:
    """(ok, peak allocated MiB, peak reserved MiB) for `steps` AMP fwd+bwd+step at batch b.
    Runs in its own frame so every tensor is freed when it returns (also after an OOM)."""
    model = build_model(cfg, seed=0).to(device)
    if ckpt:
        enable_grad_checkpointing(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    try:
        for _ in range(steps):
            mix = torch.randn(b, sepdata.CHUNK, device=device) * 0.1
            est, Y, X, pres = separate(model, mix, amp)
            loss, _ = separation_loss(est, Y, X, pres, mix, mix * 0.5,
                                      torch.zeros(b, device=device), torch.zeros(b, device=device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            del mix, est, Y, X, pres, loss
        torch.cuda.synchronize(device)
        return True, torch.cuda.max_memory_allocated(device) // 2**20, torch.cuda.max_memory_reserved(device) // 2**20
    except torch.cuda.OutOfMemoryError:
        return False, 0, 0


def probe_batch(cfg: SeparatorConfig, device: torch.device, budget_mib: int, amp: bool, steps: int = 3) -> dict:
    """Largest batch (ascending 2, 4, 6, ...) whose peak allocated memory is <= 85 % of the budget.
    If that is below 4, gradient checkpointing is tried too and kept when it allows a larger batch."""
    import gc
    results = []
    best: dict[bool, int] = {}
    for ckpt in (False, True):
        for b in sorted(PROBE_BATCHES):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            ok, alloc, reserved = _probe_one(cfg, device, b, ckpt, amp, steps)
            gc.collect()
            torch.cuda.empty_cache()
            fits = ok and alloc <= 0.85 * budget_mib
            results.append({'batch': b, 'grad_checkpointing': ckpt, 'ok': ok, 'peak_allocated_mib': int(alloc),
                            'peak_reserved_mib': int(reserved), 'fits': fits})
            log(f'probe batch={b} ckpt={ckpt}: ok={ok} allocated={alloc} reserved={reserved} MiB '
                f'(limit {0.85 * budget_mib:.0f}) fits={fits}')
            if not fits:
                break
            best[ckpt] = b
        if best.get(False, 0) >= 4:
            break
    plain, ck = best.get(False, 0), best.get(True, 0)
    if not plain and not ck:
        raise SystemExit(f'no batch size fits in {budget_mib} MiB even with gradient checkpointing: {results}')
    use_ckpt = ck > plain
    return {'batch': ck if use_ckpt else plain, 'grad_checkpointing': use_ckpt, 'probes': results}


# ---------------------------------------------------------------- EMA
class EMA:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int | None = None) -> None:
        # Warm-up (as in timm/TF): early on the average must not be dominated by the random init.
        d = self.decay if step is None else min(self.decay, (1.0 + step) / (10.0 + step))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point and k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                self.shadow[k] = v.detach().clone()

    def copy_to(self, model: torch.nn.Module) -> None:
        sd = model.state_dict()
        model.load_state_dict({k: v.to(sd[k].dtype) for k, v in self.shadow.items()})


# ---------------------------------------------------------------- validation
@torch.no_grad()
def run_eval(model: torch.nn.Module, sets: dict[str, eval_sets.EvalSet], device: torch.device,
             batch: int, amp: bool) -> dict:
    model.eval()
    out: dict[str, dict] = {}
    for name, es in sets.items():
        if len(es) == 0:
            continue
        ests = []
        for i in range(0, len(es), batch):
            mix = torch.from_numpy(es.mix[i:i + batch]).to(device)
            est, *_ = separate(model, mix, amp)
            ests.append(est.float().cpu().numpy())
        est = np.concatenate(ests)
        if name == 'sep-leak':
            out[name] = eval_sets.leak_report(es.mix, est, es.labels)
        else:
            out[name] = eval_sets.sdr_report(es.mix, es.target, est)
    model.train()
    return out


# ---------------------------------------------------------------- checkpoints
def save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)


def lr_at(step: int, base: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * 0.5 * (1.0 + math.cos(math.pi * p))


def g2_checks(train_rows: list[dict], batch: int, device: torch.device) -> dict:
    losses = [r['loss'] for r in train_rows]
    n = len(losses)
    k = max(1, n // 10)
    first = float(np.mean(losses[:k])) if n else float('nan')
    last = float(np.mean(losses[-k:])) if n else float('nan')
    rates = [r['examples_per_s'] for r in train_rows[1:]] or [0.0]
    eps = float(np.median(rates))
    checks = {
        'batch_ge_4': batch >= 4,
        'loss_falls': bool(n >= 20 and last < first),
        'examples_per_s_ge_25': bool(device.type == 'cuda' and eps >= 25.0),
    }
    return {'passed': all(checks.values()), 'checks': checks, 'loss_first_10pct': first,
            'loss_last_10pct': last, 'median_examples_per_s': eps, 'logged_steps': n}


# ---------------------------------------------------------------- main
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache', required=True, type=Path, help='cache22k folder from P0')
    p.add_argument('--out', required=True, type=Path, help='checkpoint folder (latest.pt, best.pt); resumes if present')
    p.add_argument('--run-dir', required=True, type=Path, help='logs for this session')
    p.add_argument('--preset', default='c_ftx')
    p.add_argument('--config-json', default='', help='JSON object overriding preset fields (tests)')
    p.add_argument('--hours', type=float, default=6.0)
    p.add_argument('--max-examples', type=int, default=0, help='stop after this many examples in total (0 = no limit)')
    p.add_argument('--plan-examples', type=int, default=1_500_000, help='length of the cosine schedule')
    p.add_argument('--batch', type=int, default=0, help='0 = probe on GPU (2 on CPU)')
    p.add_argument('--effective-batch', type=int, default=EFFECTIVE_BATCH)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--warmup', type=int, default=2000)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--clip', type=float, default=5.0)
    p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--val-every', type=int, default=10_000, help='examples between validations (0 = only at the end)')
    p.add_argument('--val-n', type=int, default=300)
    p.add_argument('--leak-n', type=int, default=200)
    p.add_argument('--save-minutes', type=float, default=30.0)
    p.add_argument('--log-every', type=int, default=25, help='optimizer steps between log rows')
    p.add_argument('--seed', type=int, default=20261204)
    p.add_argument('--device', default='auto')
    p.add_argument('--amp', choices=('auto', 'on', 'off'), default='auto')
    p.add_argument('--vram-budget-mib', type=int, default=0)
    p.add_argument('--no-aug', action='store_true', help='turn augmentation off (debugging)')
    p.add_argument('--probe-only', action='store_true', help='run the batch probe, write the summary, exit')
    return p.parse_args(argv)


def build_config(args) -> SeparatorConfig:
    cfg = get_config(args.preset)
    if args.config_json:
        over = json.loads(args.config_json)
        over = {k: tuple(v) if isinstance(v, list) else v for k, v in over.items()}
        cfg = dataclasses.replace(cfg, **over)
    return cfg


def main(argv=None) -> int:
    args = parse_args(argv)
    t_start = time.monotonic()
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())   # memory APIs need an explicit index
    cfg = build_config(args)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    summary: dict = {'args': {k: str(v) for k, v in vars(args).items()}, 'config': cfg.to_json(),
                     'torch': torch.__version__, 'device': str(device), 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}

    budget, gpu_info = gpu_budget_mib(device, args.vram_budget_mib or None)
    summary['gpu'] = gpu_info
    amp = use_amp(device, args.amp)
    summary['amp'] = amp
    if args.batch:
        batch, ckpt_flag, probes = args.batch, False, []
    elif device.type == 'cuda':
        pr = probe_batch(cfg, device, budget, amp)
        batch, ckpt_flag, probes = pr['batch'], pr['grad_checkpointing'], pr['probes']
    else:
        batch, ckpt_flag, probes = 2, False, []
    accum = max(1, math.ceil(args.effective_batch / batch))
    summary.update({'batch': batch, 'accum': accum, 'effective_batch': batch * accum,
                    'grad_checkpointing': ckpt_flag, 'probes': probes})
    log(f'device={device} amp={amp} budget={budget} MiB batch={batch} accum={accum} ckpt={ckpt_flag}')
    if args.probe_only:
        write_json(args.run_dir / 'run_summary.json', summary)
        return 0

    model = build_model(cfg, seed=args.seed).to(device)
    if ckpt_flag:
        enable_grad_checkpointing(model)
    summary['params'] = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    ema = EMA(model, args.ema)
    total_steps = max(1, math.ceil(args.plan_examples / (batch * accum)))
    warmup = max(1, min(args.warmup, total_steps // 10))
    step, examples, session, best = 0, 0, 0, -float('inf')

    latest = args.out / 'latest.pt'
    if latest.exists():
        st = torch.load(latest, map_location=device, weights_only=False)
        if st['config'] != cfg.to_json():
            raise SystemExit(f'{latest} was trained with a different config; use another --out')
        model.load_state_dict(st['model'])
        ema.shadow = {k: v.to(device) for k, v in st['ema'].items()}
        try:
            opt.load_state_dict(st['opt'])
        except ValueError:
            log('optimizer state not reusable; starting it fresh')
        if amp and st.get('scaler'):
            scaler.load_state_dict(st['scaler'])
        step, examples, session, best = st['step'], st['examples'], st['session'] + 1, st.get('best', best)
        log(f'resumed from {latest}: step {step}, {examples} examples, session {session}')
    summary.update({'resumed_from_step': step, 'session': session, 'total_steps': total_steps, 'warmup': warmup})

    sources = sepdata.SepSources.load(args.cache)
    summary['train_sources'] = sources.summary()
    mixer = sepdata.Mixer(sources, sepdata.AugConfig.none() if args.no_aug else sepdata.AugConfig())
    summary['mode_probabilities'] = dict(zip(sepdata.MODES, map(float, mixer.mode_p)))
    log(f'train sources: {sources.summary()}')
    val_src = sepdata.SepSources.load(args.cache, slakh_split='validation', file_split='val')
    sets = {'sep-val-slakh': eval_sets.build_val_slakh(args.cache, args.val_n, sources=val_src),
            'sep-leak': eval_sets.build_leak(args.cache, args.leak_n, sources=val_src)}
    summary['eval_sets'] = {k: len(v) for k, v in sets.items()}
    log(f'eval sets: {summary["eval_sets"]}')
    write_json(args.run_dir / 'run_summary.json', summary)

    loader = torch.utils.data.DataLoader(
        MixStream(mixer, args.seed, session), batch_size=batch, num_workers=args.workers,
        persistent_workers=args.workers > 0, pin_memory=device.type == 'cuda',
        prefetch_factor=4 if args.workers > 0 else None)

    deadline = t_start + args.hours * 3600.0
    last_save = time.monotonic()
    next_val = (examples // args.val_every + 1) * args.val_every if args.val_every else None
    train_rows: list[dict] = []
    acc_parts: dict[str, float] = {}
    acc_n = 0
    mode_counts = np.zeros(len(sepdata.MODES), dtype=np.int64)
    t_log, ex_log = time.monotonic(), examples
    eval_model = build_model(cfg).to(device)
    stop_reason = 'time'

    def checkpoint_state() -> dict:
        return {'model': model.state_dict(), 'ema': ema.shadow, 'opt': opt.state_dict(),
                'scaler': scaler.state_dict() if amp else None, 'step': step, 'examples': examples,
                'session': session, 'best': best, 'config': cfg.to_json(), 'batch': batch, 'accum': accum,
                'torch_rng': torch.get_rng_state(), 'saved_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}

    def validate() -> None:
        nonlocal best
        ema.copy_to(eval_model)
        t0 = time.monotonic()
        res = run_eval(eval_model, sets, device, max(1, batch), amp)
        row = {'step': step, 'examples': examples, 'seconds': round(time.monotonic() - t0, 1), **res}
        append_jsonl(args.run_dir / 'val_log.jsonl', row)
        sdri = res.get('sep-val-slakh', {}).get('sdri_db', -float('inf'))
        leak = res.get('sep-leak', {})
        log(f'val step {step}: sep-val-slakh SDRi {sdri:.2f} dB uSDR {res.get("sep-val-slakh", {}).get("usdr_db", float("nan")):.2f}; '
            'leak ' + ' '.join(f'{k}={v["leak_db"]:.1f}' for k, v in leak.items()))
        if sdri > best:
            best = sdri
            save_checkpoint(args.out / 'best.pt', {'ema': ema.shadow, 'config': cfg.to_json(), 'step': step,
                                                   'examples': examples, 'val': res})
            log(f'new best.pt (SDRi {sdri:.2f} dB)')

    model.train()
    it = iter(loader)
    try:
        while True:
            if time.monotonic() >= deadline:
                stop_reason = 'time'
                break
            if args.max_examples and examples >= args.max_examples:
                stop_reason = 'max_examples'
                break
            if examples >= args.plan_examples:      # the cosine schedule has reached lr 0
                stop_reason = 'plan_complete'
                break
            for g in opt.param_groups:
                g['lr'] = lr_at(step, args.lr, warmup, total_steps)
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                b = next(it)
                mix = b['mix'].to(device, non_blocking=True)
                tgt = b['target'].to(device, non_blocking=True)
                est, Y, X, pres = separate(model, mix, amp)
                loss, parts = separation_loss(est, Y, X, pres, mix, tgt, b['silent'].to(device), b['hard_neg'].to(device))
                scaler.scale(loss / accum).backward()
                for k, v in parts.items():
                    acc_parts[k] = acc_parts.get(k, 0.0) + v
                acc_n += 1
                mode_counts += np.bincount(b['mode'].numpy(), minlength=len(sepdata.MODES))
                examples += mix.shape[0]
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip))
            scaler.step(opt)
            scaler.update()
            ema.update(model, step)
            step += 1

            if step % args.log_every == 0:
                now = time.monotonic()
                row = {k: v / acc_n for k, v in acc_parts.items()}
                row.update({'step': step, 'examples': examples, 'lr': opt.param_groups[0]['lr'], 'grad_norm': gnorm,
                            'examples_per_s': (examples - ex_log) / max(1e-6, now - t_log),
                            'elapsed_s': round(now - t_start, 1)})
                if device.type == 'cuda':
                    row['peak_reserved_mib'] = int(torch.cuda.max_memory_reserved(device) // 2**20)
                train_rows.append(row)
                append_jsonl(args.run_dir / 'train_log.jsonl', row)
                log(f'step {step} ex {examples} loss {row["loss"]:.4f} rec {row["rec"]:.4f} energy {row["energy"]:.4f} '
                    f'bce {row["bce"]:.3f} lr {row["lr"]:.2e} {row["examples_per_s"]:.1f} ex/s')
                acc_parts, acc_n, t_log, ex_log = {}, 0, now, examples
            if next_val is not None and examples >= next_val:
                validate()
                next_val += args.val_every
            if time.monotonic() - last_save >= args.save_minutes * 60:
                save_checkpoint(latest, checkpoint_state())
                last_save = time.monotonic()
                log(f'saved {latest}')
    except KeyboardInterrupt:
        stop_reason = 'interrupted'
        log('interrupted; saving')
    save_checkpoint(latest, checkpoint_state())
    log(f'saved {latest} (stop: {stop_reason})')
    if stop_reason != 'interrupted':
        validate()

    summary.update({
        'stop_reason': stop_reason, 'final_step': step, 'final_examples': examples, 'best_sdri_db': best,
        'mode_counts_this_session': dict(zip(sepdata.MODES, map(int, mode_counts))),
        'elapsed_s': round(time.monotonic() - t_start, 1),
        'gate_g2': g2_checks(train_rows, batch, device),
        'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    })
    write_json(args.run_dir / 'run_summary.json', summary)
    log(f'G2: {json.dumps(summary["gate_g2"]["checks"])} median {summary["gate_g2"]["median_examples_per_s"]:.1f} ex/s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
