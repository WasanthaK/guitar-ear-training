"""`guitar-sep-v1`: band-split TFC-TDF U-Net with a small dual-path bottleneck.

Implements docs/SEPARATOR_PLAN.md section 3.2 (architecture C) for phase P1, the browser
speed probe on random weights. Nothing here trains; P2 adds the training code.

Browser contract (fixed shapes, no STFT ops in the graph; JS computes the STFT):
    input   spec            [1, 2, 1024, 259]  re/im of the 22.05 kHz STFT (n_fft 2048, hop 512,
                                               Hann, center), bins 0..1023, divided by the
                                               per-chunk RMS that JS computes
    output  mask            [1, 2, 1024, 259]  complex ratio mask, tanh(x) * 2
            presence_logits [1, 259]           guitar active per frame
            presence_tf     [1, 128, 259]      optional guitar-dominance map (plan section 6 P7b)

The config dataclass and the analytic parameter/MAC counts need no torch, so
`python guitar_ear/separator/model.py --count` works on a machine without torch (it then
prints only the analytic figures). With torch installed it also builds every preset and
checks that the module's real parameter count equals the analytic one.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from dataclasses import dataclass

try:  # torch is optional for the config and the analytic counts
    import torch
    from torch import nn
    import torch.nn.functional as F_nn
except ImportError:  # pragma: no cover - exercised on machines without torch
    torch = None
    nn = None
    F_nn = None


# ---------------------------------------------------------------- contract constants (plan 3.2)
SAMPLE_RATE = 22050
N_FFT = 2048
HOP = 512
N_BINS = 1024                 # bins 0..1023 kept, Nyquist (1024) zeroed
CHUNK_SAMPLES = 132096        # 258 hops, 5.99 s
N_FRAMES = CHUNK_SAMPLES // HOP + 1   # 259 (center=True)


@dataclass(frozen=True)
class SeparatorConfig:
    """Architecture knobs. Defaults = preset 'c' (plan 3.2 starting point)."""

    name: str = 'c'
    n_bins: int = N_BINS
    n_frames: int = N_FRAMES
    n_bands: int = 4                                  # 4 equal bands stacked as channels -> [8, 256, T]
    enc_channels: tuple[int, ...] = (24, 32, 48, 64)  # 4 encoder levels, frequency stride 2
    bottleneck_dim: int = 96                          # d of the dual-path blocks
    blocks_per_level: tuple[int, ...] = (1, 1, 2, 3)  # TFC-TDF blocks per level (encoder and decoder)
    tfc_layers: int = 2                               # 3x3 conv layers in each TFC half of a block
    tdf_bf: int = 8                                   # TDF bottleneck factor over frequency
    n_dual_path: int = 2                              # dual-path blocks in the bottleneck
    n_heads: int = 4
    ffn_mult: int = 4
    freq_module: str = 'gru'                          # 'gru' (bidirectional) or 'transformer'
    presence_tf_bins: int = 128                       # 0 disables the optional presence_tf output
    mask_bound: float = 2.0                           # mask = tanh(x) * mask_bound

    def __post_init__(self) -> None:
        if self.n_bins % self.n_bands:
            raise ValueError('n_bins must divide into n_bands')
        if len(self.blocks_per_level) != len(self.enc_channels):
            raise ValueError('blocks_per_level needs one entry per encoder level')
        if self.band_bins % (2 ** len(self.enc_channels)):
            raise ValueError('band bins must be divisible by 2**levels')
        if self.bottleneck_dim % self.n_heads or (self.bottleneck_dim // self.n_heads) % 2:
            raise ValueError('bottleneck_dim / n_heads must be an even integer (RoPE)')
        if self.freq_module not in ('gru', 'transformer'):
            raise ValueError("freq_module must be 'gru' or 'transformer'")
        for f in self.level_freqs:
            if f // self.tdf_bf < 1:
                raise ValueError('tdf_bf too large for the deepest level')

    @property
    def in_channels(self) -> int:
        return 2 * self.n_bands

    @property
    def band_bins(self) -> int:
        return self.n_bins // self.n_bands

    @property
    def level_freqs(self) -> tuple[int, ...]:
        return tuple(self.band_bins // (2 ** i) for i in range(len(self.enc_channels)))

    @property
    def bottleneck_freqs(self) -> int:
        return self.band_bins // (2 ** len(self.enc_channels))

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


PRESETS: dict[str, SeparatorConfig] = {
    # Plan 3.2 as written: channels 24-32-48-64, d 96, 4 heads, 2 dual-path blocks, GRU over
    # frequency. Blocks per level and conv layers per TFC are not fixed by the plan; these values
    # put the parameter count inside the plan's 2-3 M budget (see the P1 report for the MACs).
    'c': SeparatorConfig(),
    # Same, with a frequency transformer instead of the GRU (plan: "decided in P1").
    'c_ftx': SeparatorConfig(name='c_ftx', freq_module='transformer'),
    # C-small (plan section 6 P1): sized to the plan's <= 1.0 GMAC per audio-second budget.
    'c_small': SeparatorConfig(
        name='c_small', enc_channels=(16, 24, 32, 48), bottleneck_dim=64,
        blocks_per_level=(1, 1, 1, 1), tfc_layers=1,
    ),
}


def get_config(name: str) -> SeparatorConfig:
    try:
        return PRESETS[name]
    except KeyError as exc:
        raise ValueError(f'unknown preset {name!r}; choose from {sorted(PRESETS)}') from exc


# ---------------------------------------------------------------- analytic counts (no torch)
def analytic_counts(cfg: SeparatorConfig) -> dict:
    """Exact parameter count and multiply-accumulate count of one forward pass (one chunk).

    Mirrors the module construction below one-for-one; tests assert equality with torch.
    MACs count convolutions, linear layers, GRU matmuls and attention score/value products;
    norms, activations and softmax are ignored (they are element-wise).
    """
    T = cfg.n_frames
    p = 0
    m = 0

    def conv(ci: int, co: int, kh: int, kw: int, f_out: int, bias: bool) -> None:
        nonlocal p, m
        p += kh * kw * ci * co + (co if bias else 0)
        m += kh * kw * ci * co * f_out * T

    def bn(c: int) -> None:
        nonlocal p
        p += 2 * c

    def tfc_tdf(ci: int, c: int, f: int) -> None:
        nonlocal p, m
        x = ci
        for _ in range(cfg.tfc_layers):
            conv(x, c, 3, 3, f, False)
            bn(c)
            x = c
        fh = f // cfg.tdf_bf
        p += fh * f + fh
        m += fh * f * c * T
        bn(c)
        p += f * fh + f
        m += f * fh * c * T
        bn(c)
        for _ in range(cfg.tfc_layers):
            conv(c, c, 3, 3, f, False)
            bn(c)
        if ci != c:
            conv(ci, c, 1, 1, f, True)

    def level(ci: int, c: int, f: int, n: int) -> None:
        for b in range(n):
            tfc_tdf(ci if b == 0 else c, c, f)

    def transformer(d: int, seq: int, n_seq: int) -> None:
        nonlocal p, m
        p += 2 * d + 3 * d * d + 3 * d + d * d + d          # LN, qkv, out
        m += 4 * d * d * seq * n_seq + 2 * seq * seq * d * n_seq
        h = cfg.ffn_mult * d
        p += 2 * d + d * h + h + h * d + d                  # LN, FFN
        m += 2 * d * h * seq * n_seq

    enc = cfg.enc_channels
    chans = list(enc) + [cfg.bottleneck_dim]
    freqs = cfg.level_freqs
    conv(cfg.in_channels, enc[0], 1, 1, freqs[0], True)                      # stem
    for i, c in enumerate(enc):
        level(c, c, freqs[i], cfg.blocks_per_level[i])
        conv(c, chans[i + 1], 2, 1, freqs[i] // 2, False)                    # downsample
        bn(chans[i + 1])
    d = cfg.bottleneck_dim
    fb = cfg.bottleneck_freqs
    for _ in range(cfg.n_dual_path):
        transformer(d, T, fb)                                                # over time
        if cfg.freq_module == 'gru':
            p += 2 * d                                                       # LN
            p += 2 * (3 * d * (d + d) + 6 * d)                               # bi-GRU, hidden d
            m += 2 * 3 * d * (d + d) * fb * T
            p += 2 * d * d + d                                               # proj 2d -> d
            m += 2 * d * d * fb * T
        else:
            transformer(d, fb, T)                                            # over frequency
    for i in reversed(range(len(enc))):
        c = enc[i]
        conv(chans[i + 1], c, 1, 1, freqs[i] // 2, False)                    # 1x1 at low F, then
        bn(c)                                                                # nearest upsample x2
        level(2 * c, c, freqs[i], cfg.blocks_per_level[i])
    conv(enc[0], cfg.in_channels, 1, 1, freqs[0], True)                      # mask head
    p += d + 1                                                               # presence head
    m += d * T
    if cfg.presence_tf_bins:
        p += d * fb * cfg.presence_tf_bins + cfg.presence_tf_bins
        m += d * fb * cfg.presence_tf_bins * T
    chunk_seconds = (T - 1) * HOP / SAMPLE_RATE
    return {
        'params': p,
        'macs_per_chunk': m,
        'gmac_per_audio_second': m / chunk_seconds / 1e9,
        'fp32_mb_estimate': p * 4 / 1e6,
    }


# ---------------------------------------------------------------- torch modules
if torch is not None:

    def _act() -> nn.Module:
        return nn.GELU()

    class ConvBNAct(nn.Sequential):
        def __init__(self, ci: int, co: int, kernel, stride=1, padding=0) -> None:
            super().__init__(
                nn.Conv2d(ci, co, kernel, stride=stride, padding=padding, bias=False),
                nn.BatchNorm2d(co),
                _act(),
            )

    class TDF(nn.Module):
        """Linear over the frequency axis, shared across channels and frames: F -> F/bf -> F.

        Written as W @ x on [B, C, F, T] so the graph has a MatMul and no transposes.
        """

        def __init__(self, c: int, f: int, bf: int) -> None:
            super().__init__()
            fh = f // bf
            self.w1 = nn.Parameter(torch.empty(fh, f))
            self.b1 = nn.Parameter(torch.zeros(fh, 1))
            self.n1 = nn.BatchNorm2d(c)
            self.w2 = nn.Parameter(torch.empty(f, fh))
            self.b2 = nn.Parameter(torch.zeros(f, 1))
            self.n2 = nn.BatchNorm2d(c)
            self.act = _act()
            nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.act(self.n1(torch.matmul(self.w1, x) + self.b1))
            return self.act(self.n2(torch.matmul(self.w2, y) + self.b2))

    class TFCTDFBlock(nn.Module):
        """TFC (3x3 convs) -> residual TDF -> TFC, plus a 1x1 shortcut (MDX-Net v3 / DTTNet style)."""

        def __init__(self, ci: int, c: int, f: int, cfg: SeparatorConfig) -> None:
            super().__init__()
            self.tfc1 = nn.Sequential(*[
                ConvBNAct(ci if i == 0 else c, c, 3, padding=1) for i in range(cfg.tfc_layers)
            ])
            self.tdf = TDF(c, f, cfg.tdf_bf)
            self.tfc2 = nn.Sequential(*[ConvBNAct(c, c, 3, padding=1) for _ in range(cfg.tfc_layers)])
            self.shortcut = nn.Conv2d(ci, c, 1) if ci != c else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = self.shortcut(x)
            x = self.tfc1(x)
            x = x + self.tdf(x)
            return self.tfc2(x) + s

    def _level(ci: int, c: int, f: int, n: int, cfg: SeparatorConfig) -> nn.Sequential:
        return nn.Sequential(*[TFCTDFBlock(ci if b == 0 else c, c, f, cfg) for b in range(n)])

    class RoPETransformerLayer(nn.Module):
        """Pre-LN transformer layer with rotary position embedding over a fixed sequence length.

        Attention is written out (MatMul + Softmax) so the ONNX graph needs no attention op.
        """

        def __init__(self, d: int, heads: int, ffn_mult: int, seq_len: int) -> None:
            super().__init__()
            self.d, self.heads, self.dh = d, heads, d // heads
            self.norm1 = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.out = nn.Linear(d, d)
            self.norm2 = nn.LayerNorm(d)
            self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), _act(), nn.Linear(ffn_mult * d, d))
            half = self.dh // 2
            inv_freq = 1.0 / (10000.0 ** (torch.arange(half, dtype=torch.float32) / half))
            ang = torch.arange(seq_len, dtype=torch.float32)[:, None] * inv_freq[None, :]
            ang = torch.cat([ang, ang], dim=-1)                     # [L, dh]
            self.register_buffer('cos', ang.cos(), persistent=False)
            self.register_buffer('sin', ang.sin(), persistent=False)

        def _rope(self, x: torch.Tensor) -> torch.Tensor:
            half = self.dh // 2
            rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
            return x * self.cos + rot * self.sin

        def forward(self, x: torch.Tensor) -> torch.Tensor:     # x [N, L, d]
            n, length, d = x.shape
            h = self.qkv(self.norm1(x)).reshape(n, length, 3, self.heads, self.dh)
            h = h.permute(2, 0, 3, 1, 4)                            # [3, N, H, L, dh]
            q, k, v = self._rope(h[0]), self._rope(h[1]), h[2]
            att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * (self.dh ** -0.5), dim=-1)
            y = torch.matmul(att, v).transpose(1, 2).reshape(n, length, d)
            x = x + self.out(y)
            return x + self.ffn(self.norm2(x))

    class FreqGRU(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)
            self.gru = nn.GRU(d, d, batch_first=True, bidirectional=True)
            self.proj = nn.Linear(2 * d, d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:     # x [N, F, d]
            y, _ = self.gru(self.norm(x))
            return x + self.proj(y)

    class DualPathBlock(nn.Module):
        def __init__(self, cfg: SeparatorConfig) -> None:
            super().__init__()
            d = cfg.bottleneck_dim
            self.time = RoPETransformerLayer(d, cfg.n_heads, cfg.ffn_mult, cfg.n_frames)
            if cfg.freq_module == 'gru':
                self.freq = FreqGRU(d)
            else:
                self.freq = RoPETransformerLayer(d, cfg.n_heads, cfg.ffn_mult, cfg.bottleneck_freqs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:     # x [B, F, T, d]
            b, f, t, d = x.shape
            x = self.time(x.reshape(b * f, t, d)).reshape(b, f, t, d)
            x = x.permute(0, 2, 1, 3).reshape(b * t, f, d)
            x = self.freq(x).reshape(b, t, f, d)
            return x.permute(0, 2, 1, 3)

    class GuitarSeparator(nn.Module):
        def __init__(self, cfg: SeparatorConfig = SeparatorConfig()) -> None:
            super().__init__()
            self.cfg = cfg
            enc = cfg.enc_channels
            chans = list(enc) + [cfg.bottleneck_dim]
            freqs = cfg.level_freqs
            self.stem = nn.Conv2d(cfg.in_channels, enc[0], 1)
            self.enc = nn.ModuleList(
                _level(c, c, freqs[i], cfg.blocks_per_level[i], cfg) for i, c in enumerate(enc)
            )
            self.down = nn.ModuleList(
                ConvBNAct(c, chans[i + 1], (2, 1), stride=(2, 1)) for i, c in enumerate(enc)
            )
            self.bottleneck = nn.ModuleList(DualPathBlock(cfg) for _ in range(cfg.n_dual_path))
            self.up = nn.ModuleList(ConvBNAct(chans[i + 1], c, 1) for i, c in enumerate(enc))
            self.dec = nn.ModuleList(
                _level(2 * c, c, freqs[i], cfg.blocks_per_level[i], cfg) for i, c in enumerate(enc)
            )
            self.head = nn.Conv2d(enc[0], cfg.in_channels, 1)
            d, fb = cfg.bottleneck_dim, cfg.bottleneck_freqs
            self.presence = nn.Linear(d, 1)
            self.presence_tf = nn.Linear(d * fb, cfg.presence_tf_bins) if cfg.presence_tf_bins else None

        @staticmethod
        def _upsample_freq(x: torch.Tensor) -> torch.Tensor:
            # Nearest x2 along frequency via expand + reshape (no Resize / ConvTranspose in the graph).
            b, c, f, t = x.shape
            return x.unsqueeze(3).expand(b, c, f, 2, t).reshape(b, c, 2 * f, t)

        def forward(self, spec: torch.Tensor):
            cfg = self.cfg
            b, _, nbins, t = spec.shape
            x = spec.reshape(b, 2 * cfg.n_bands, cfg.band_bins, t)   # bands stacked as channels
            x = self.stem(x)
            skips = []
            for enc, down in zip(self.enc, self.down):
                x = enc(x)
                skips.append(x)
                x = down(x)
            z = x.permute(0, 2, 3, 1)                                 # [B, Fb, T, d]
            for blk in self.bottleneck:
                z = blk(z)
            x = z.permute(0, 3, 1, 2)                                 # [B, d, Fb, T]
            for i in reversed(range(len(self.enc))):
                x = self._upsample_freq(self.up[i](x))
                x = self.dec[i](torch.cat([x, skips[i]], dim=1))
            mask = torch.tanh(self.head(x)).reshape(b, 2, nbins, t) * cfg.mask_bound
            presence_logits = self.presence(z.mean(dim=1)).squeeze(-1)   # [B, T]
            if self.presence_tf is None:
                return mask, presence_logits
            ptf = self.presence_tf(z.permute(0, 2, 3, 1).reshape(b, t, -1))   # [B, T, bins]
            return mask, presence_logits, ptf.transpose(1, 2)

    def build_model(name_or_cfg='c', seed: int | None = None) -> 'GuitarSeparator':
        cfg = get_config(name_or_cfg) if isinstance(name_or_cfg, str) else name_or_cfg
        if seed is not None:
            torch.manual_seed(seed)
        return GuitarSeparator(cfg)

    def count_parameters(model: 'nn.Module') -> int:
        return sum(p.numel() for p in model.parameters())


def describe(cfg: SeparatorConfig) -> dict:
    counts = analytic_counts(cfg)
    row = {'preset': cfg.name, **counts, 'config': cfg.to_json()}
    if torch is not None:
        row['params_torch'] = count_parameters(GuitarSeparator(cfg))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--count', action='store_true', help='print parameter and MAC counts (default action)')
    ap.add_argument('--preset', action='append', help='preset(s) to describe; default: all')
    ap.add_argument('--json', help='also write the table as JSON to this path')
    args = ap.parse_args()
    names = args.preset or list(PRESETS)
    rows = [describe(get_config(n)) for n in names]
    print(f'torch available: {torch is not None}' + (f' ({torch.__version__})' if torch is not None else
                                                       ' (analytic counts only)'))
    for r in rows:
        line = (f"SEP_MODEL preset={r['preset']} params={r['params']:,} "
                f"({r['params'] / 1e6:.3f} M) gmac_per_audio_s={r['gmac_per_audio_second']:.3f} "
                f"macs_per_chunk={r['macs_per_chunk'] / 1e9:.2f}G fp32_mb~{r['fp32_mb_estimate']:.2f}")
        if 'params_torch' in r:
            line += f" params_torch={r['params_torch']:,}"
            if r['params_torch'] != r['params']:
                line += ' MISMATCH'
        print(line)
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as fh:
            json.dump(rows, fh, indent=2)
    if any('params_torch' in r and r['params_torch'] != r['params'] for r in rows):
        raise SystemExit('analytic and torch parameter counts differ')


if __name__ == '__main__':
    main()
