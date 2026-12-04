"""On-the-fly training mixtures for the guitar separator (docs/SEPARATOR_PLAN.md 2.4, phase P2).

numpy + scipy only (torch is not needed here), so it is testable anywhere and runs inside the
DataLoader worker processes. Reads the P0 cache written by ``guitar_ear/prepare_sep_cache.py``:

    <cache>/index/slakh_train.jsonl        rows: dir, groups, activity, samples, ...
    <cache>/index/guitarset_train.jsonl    rows: audio, rms, samples, player, ...
    <cache>/index/techs_train.jsonl        rows: audio, rms, samples, channel, ...
    <cache>/index/nsynth_valid.jsonl       rows: audio, family, samples, ...

Each example is ``CHUNK`` samples (5.99 s) of 22.05 kHz mono:

    mix     float32 [CHUNK]   what the model hears
    target  float32 [CHUNK]   the guitar inside ``mix`` (zeros for M5)
    mode    int               index into MODES
    silent  bool              target is silence (M5)
    hard_neg bool             M5/M6: confusable instruments, weighted x2 in the energy loss

Mixing modes (plan 2.4): M1 Slakh native, M2 Slakh remix, M3 GuitarSet over Slakh,
M4 Guitar-TECHS over Slakh, M5 backing only, M6 guitar + confusable groups + NSynth notes.
Not yet implemented (noted in the P2 PR): the offline +-2 semitone variants of GuitarSet/TECHS.

Leakage: only *_train indices are read for training (GuitarSet players 00-03, Slakh train, TECHS
train); the P0 G0 report already proved those indices free of eval-v1 material, and
``SepSources`` refuses an index whose rows say otherwise.
"""
from __future__ import annotations

import json
import math
import subprocess
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal as sps

try:  # fast partial FLAC reads on the runner; tests fall back to ffmpeg whole-file decode
    import soundfile as _sf  # type: ignore
except Exception:  # pragma: no cover - depends on the environment
    _sf = None

SR = 22050
CHUNK = 132096                      # = model.CHUNK_SAMPLES (258 hops of 512)
BLOCK = SR                          # activity / rms files hold RMS per 1 s block
WINDOW_BLOCKS = 6                   # blocks covered by one chunk (5.99 s)
ACTIVE_RMS = 10.0 ** (-40.0 / 20.0)  # -40 dBFS block RMS = "active"
GROUPS = ('guitar', 'bass', 'keys', 'drums', 'other', 'synth_lead')  # activity.npy row order
BACKING = ('bass', 'keys', 'drums', 'other', 'synth_lead')
CONFUSABLE = ('keys', 'bass', 'synth_lead')
PEAK = 0.98

MODES = ('m1_native', 'm2_remix', 'm3_guitarset', 'm4_techs', 'm5_backing_only', 'm6_confusable')
MODE_WEIGHTS = (0.30, 0.20, 0.20, 0.15, 0.10, 0.05)


@dataclass(frozen=True)
class AugConfig:
    """Augmentation probabilities and ranges (plan 2.4). `none()` turns everything off."""

    speed_range: tuple[float, float] = (0.94, 1.06)
    p_speed: float = 1.0
    group_gain_db: float = 6.0
    p_group_drop: float = 0.15
    p_eq: float = 1.0               # 0-2 biquads on the guitar (0 is one of the outcomes)
    eq_gain_db: float = 9.0
    p_drive: float = 0.25
    p_guitar_reverb: float = 0.5
    p_room_reverb: float = 0.3
    p_lowpass: float = 0.2
    p_compress: float = 0.15
    p_keep_backing_guitar: float = 0.2   # M3/M4: also keep the backing track's guitar in the target
    loudness_dbfs: tuple[float, float] = (-28.0, -16.0)

    @staticmethod
    def none() -> 'AugConfig':
        return AugConfig(p_speed=0.0, group_gain_db=0.0, p_group_drop=0.0, p_eq=0.0, p_drive=0.0,
                         p_guitar_reverb=0.0, p_room_reverb=0.0, p_lowpass=0.0, p_compress=0.0,
                         p_keep_backing_guitar=0.0, loudness_dbfs=(-20.0, -20.0))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def draw_ratio_db(rng: np.random.Generator) -> float:
    """Guitar-to-backing ratio (plan 2.4): 70 % U(-12,+6), 20 % U(-18,-12), 10 % U(+6,+12)."""
    u = rng.random()
    if u < 0.7:
        return float(rng.uniform(-12.0, 6.0))
    if u < 0.9:
        return float(rng.uniform(-18.0, -12.0))
    return float(rng.uniform(6.0, 12.0))


# ---------------------------------------------------------------- audio reading
class AudioReader:
    """Partial reads of cache FLACs (relative POSIX paths). soundfile seeks; the ffmpeg fallback
    decodes whole files into a small LRU (tests and machines without soundfile)."""

    def __init__(self, root: Path, lru: int = 64) -> None:
        self.root = Path(root)
        self._lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lru_size = lru

    def path(self, rel: str) -> Path:
        return self.root / Path(*rel.split('/'))

    def _whole(self, rel: str) -> np.ndarray:
        if rel in self._lru:
            self._lru.move_to_end(rel)
            return self._lru[rel]
        cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-i', str(self.path(rel)), '-f', 'f32le', '-ac', '1',
               '-ar', str(SR), 'pipe:1']
        x = np.frombuffer(subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout, dtype='<f4').copy()
        self._lru[rel] = x
        if len(self._lru) > self._lru_size:
            self._lru.popitem(last=False)
        return x

    def read(self, rel: str, start: int, n: int) -> np.ndarray:
        """`n` samples from `start`, zero-padded past either end."""
        out = np.zeros(n, dtype=np.float32)
        s0 = max(0, start)
        if _sf is not None:
            with _sf.SoundFile(str(self.path(rel))) as f:
                if s0 >= f.frames:
                    return out
                f.seek(s0)
                y = f.read(min(n - (s0 - start), f.frames - s0), dtype='float32', always_2d=False)
        else:
            x = self._whole(rel)
            y = x[s0:s0 + n - (s0 - start)]
        if y.ndim > 1:
            y = y.mean(axis=1)
        out[s0 - start:s0 - start + y.size] = y
        return out


def read_speed(reader: AudioReader, rel: str, start: int, n: int, speed: float) -> np.ndarray:
    """Read and resample by `speed` (Demucs-style repitch: pitch and tempo move together).
    speed > 1 plays faster: reads ~n*speed source samples and returns exactly n."""
    if abs(speed - 1.0) < 1e-6:
        return reader.read(rel, start, n)
    up = 100
    down = int(round(up * speed))
    need = int(math.ceil(n * down / up)) + 64
    x = reader.read(rel, start, need)
    y = sps.resample_poly(x, up, down).astype(np.float32)
    if y.size < n:
        y = np.pad(y, (0, n - y.size))
    return y[:n]


# ---------------------------------------------------------------- DSP augmentations
def _peaking(f0: float, gain_db: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    a = 10.0 ** (gain_db / 40.0)
    w = 2 * math.pi * f0 / SR
    alpha = math.sin(w) / (2 * q)
    b = np.array([1 + alpha * a, -2 * math.cos(w), 1 - alpha * a])
    den = np.array([1 + alpha / a, -2 * math.cos(w), 1 - alpha / a])
    return b / den[0], den / den[0]


def _shelf(f0: float, gain_db: float, high: bool) -> tuple[np.ndarray, np.ndarray]:
    a = 10.0 ** (gain_db / 40.0)
    w = 2 * math.pi * f0 / SR
    cw, sw = math.cos(w), math.sin(w)
    alpha = sw / 2 * math.sqrt(2.0)          # shelf slope S = 1
    k = 2 * math.sqrt(a) * alpha
    if high:
        b = np.array([a * ((a + 1) + (a - 1) * cw + k), -2 * a * ((a - 1) + (a + 1) * cw),
                      a * ((a + 1) + (a - 1) * cw - k)])
        den = np.array([(a + 1) - (a - 1) * cw + k, 2 * ((a - 1) - (a + 1) * cw), (a + 1) - (a - 1) * cw - k])
    else:
        b = np.array([a * ((a + 1) - (a - 1) * cw + k), 2 * a * ((a - 1) - (a + 1) * cw),
                      a * ((a + 1) - (a - 1) * cw - k)])
        den = np.array([(a + 1) + (a - 1) * cw + k, -2 * ((a - 1) + (a + 1) * cw), (a + 1) + (a - 1) * cw - k])
    return b / den[0], den / den[0]


def random_eq(x: np.ndarray, rng: np.random.Generator, max_db: float) -> np.ndarray:
    for _ in range(int(rng.integers(0, 3))):        # 0, 1 or 2 filters
        kind = rng.integers(0, 3)
        g = float(rng.uniform(-max_db, max_db))
        if kind == 0:
            b, a = _peaking(float(np.exp(rng.uniform(np.log(80), np.log(6000)))), g, float(rng.uniform(0.5, 2.0)))
        else:
            f = float(rng.uniform(80, 300)) if kind == 1 else float(rng.uniform(2000, 7000))
            b, a = _shelf(f, g, high=bool(kind == 2))
        x = sps.lfilter(b, a, x).astype(np.float32)
    return x


def drive(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    r = rms(x)
    if r < 1e-6:
        return x
    k = float(10.0 ** (rng.uniform(0.0, 18.0) / 20.0))   # 0-18 dB into tanh
    y = np.tanh(x / (3 * r) * k)
    return (y * (r / max(rms(y), 1e-9))).astype(np.float32)


def synth_rir(rng: np.random.Generator, rt60: float | None = None) -> np.ndarray:
    """Exponentially decaying noise, RT60 0.15-1.2 s, direct path 1.0 (our own generator)."""
    rt60 = float(rng.uniform(0.15, 1.2)) if rt60 is None else rt60
    n = int(min(1.5, rt60 * 1.2) * SR)
    t = np.arange(n) / SR
    tail = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60)     # -60 dB at rt60
    tail[: int(0.002 * SR)] = 0.0                                  # 2 ms pre-delay
    drr_db = float(rng.uniform(-3.0, 10.0))                        # direct-to-reverberant ratio
    tail *= 10.0 ** (-drr_db / 20.0) / max(np.sqrt(np.sum(tail ** 2)), 1e-9)
    tail[0] = 1.0
    return tail.astype(np.float32)


def convolve(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    return sps.fftconvolve(x, ir)[: x.size].astype(np.float32)


def lowpass_sos(rng: np.random.Generator) -> np.ndarray:
    return sps.butter(4, float(rng.uniform(7000, 10500)), btype='low', fs=SR, output='sos')


def compressor_gain(mix: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Per-sample gain from a simple feed-forward RMS compressor driven by the mix. Applying the
    same gain to every source keeps target + backing = mix (the gain is shared, so it stays linear)."""
    hop = 220                                                      # 10 ms
    n = mix.size
    frames = int(math.ceil(n / hop))
    pad = np.pad(mix, (0, frames * hop - n))
    env = np.sqrt(np.mean(pad.reshape(frames, hop) ** 2, axis=1) + 1e-12)
    env = sps.lfilter([0.3], [1, -0.7], env)                       # smoothing
    thr = rms(mix) * 10.0 ** (rng.uniform(-12.0, -3.0) / 20.0)
    ratio = float(rng.uniform(2.0, 4.0))
    g = np.minimum(1.0, (np.maximum(env, 1e-9) / max(thr, 1e-9)) ** (1.0 / ratio - 1.0))
    return np.interp(np.arange(n), np.arange(frames) * hop + hop / 2, g).astype(np.float32)


# ---------------------------------------------------------------- sources and windows
def _load_index(cache: Path, name: str) -> list[dict]:
    path = cache / 'index' / f'{name}.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def window_starts(active: np.ndarray, min_blocks: int = 3) -> np.ndarray:
    """Start blocks b where >= min_blocks of blocks b..b+5 are active (bool per block)."""
    n = active.size - WINDOW_BLOCKS + 1
    if n <= 0:
        return np.zeros(0, dtype=np.int32)
    c = np.convolve(active.astype(np.int32), np.ones(WINDOW_BLOCKS, dtype=np.int32), mode='valid')[:n]
    return np.nonzero(c >= min_blocks)[0].astype(np.int32)


@dataclass
class SlakhTrack:
    dir: str
    groups: tuple[str, ...]
    samples: int
    guitar_starts: np.ndarray          # windows with an active guitar and active backing
    backing_starts: np.ndarray         # windows with active backing (any guitar)
    confusable_starts: np.ndarray      # windows where keys/bass/synth_lead are active

    def group_path(self, g: str) -> str:
        return f'{self.dir}/{g}.flac'


@dataclass
class FileSource:
    audio: str
    samples: int
    starts: np.ndarray


@dataclass
class SepSources:
    """Everything the mixer samples from, loaded once (activity/rms arrays are small)."""

    cache: Path
    slakh: list[SlakhTrack] = field(default_factory=list)
    guitarset: list[FileSource] = field(default_factory=list)
    techs: list[FileSource] = field(default_factory=list)
    nsynth: list[str] = field(default_factory=list)

    @staticmethod
    def load(cache: Path, slakh_split: str = 'train', file_split: str = 'train',
             nsynth_split: str = 'valid') -> 'SepSources':
        cache = Path(cache)
        src = SepSources(cache=cache)
        for r in _load_index(cache, f'slakh_{slakh_split}'):
            if r.get('split') != slakh_split or '/omitted/' in f"/{r['dir']}/":
                raise ValueError(f'index slakh_{slakh_split} holds a row from split {r.get("split")}')
            act = np.load(cache / Path(*r['activity'].split('/')))
            a = act >= ACTIVE_RMS
            backing = (act[1:] >= ACTIVE_RMS).any(axis=0)
            conf = np.stack([a[GROUPS.index(g)] for g in CONFUSABLE]).any(axis=0)
            groups = tuple(r['groups'])
            src.slakh.append(SlakhTrack(
                dir=r['dir'], groups=groups, samples=int(r['samples']),
                guitar_starts=window_starts(a[0] & backing) if 'guitar' in groups else np.zeros(0, np.int32),
                backing_starts=window_starts(backing, 4),
                confusable_starts=window_starts(conf, 4),
            ))
        for name, dest in (('guitarset', src.guitarset), ('techs', src.techs)):
            for r in _load_index(cache, f'{name}_{file_split}'):
                if r.get('split') != file_split:
                    raise ValueError(f'index {name}_{file_split} holds a row from split {r.get("split")}')
                if r.get('source') == 'GuitarSet' and str(r.get('id', '')).startswith('05_'):
                    raise ValueError('GuitarSet player 05 (eval-v1 test) found in a training index')
                block = np.load(cache / Path(*r['rms'].split('/')))
                starts = window_starts(block >= ACTIVE_RMS, 3)
                if starts.size:
                    dest.append(FileSource(r['audio'], int(r['samples']), starts))
        src.nsynth = [r['audio'] for r in _load_index(cache, f'nsynth_{nsynth_split}')]
        return src

    def summary(self) -> dict:
        return {
            'slakh_tracks': len(self.slakh),
            'slakh_with_guitar_windows': sum(1 for t in self.slakh if t.guitar_starts.size),
            'guitarset_files': len(self.guitarset), 'techs_files': len(self.techs),
            'nsynth_notes': len(self.nsynth),
        }


def _start_sample(rng: np.random.Generator, starts: np.ndarray, samples: int, n: int) -> int:
    b = int(starts[rng.integers(0, starts.size)])
    s = b * BLOCK + int(rng.integers(0, BLOCK // 2))
    return int(max(0, min(s, samples - n)))


# ---------------------------------------------------------------- the mixer
class Mixer:
    """Draws one training example per call. Holds no open files, so it pickles for spawn workers."""

    def __init__(self, sources: SepSources, aug: AugConfig = AugConfig(),
                 mode_weights: tuple[float, ...] = MODE_WEIGHTS, chunk: int = CHUNK) -> None:
        self.src = sources
        self.aug = aug
        self.chunk = chunk
        w = np.asarray(mode_weights, dtype=np.float64)
        # Modes whose sources are missing are switched off (e.g. no TECHS in a test cache).
        avail = np.array([
            bool(self._guitar_tracks()), bool(self._guitar_tracks()) and len(self.src.slakh) > 1,
            bool(self.src.guitarset), bool(self.src.techs), bool(self._tracks('backing_starts')),
            bool(self._guitar_tracks()) and bool(self._tracks('confusable_starts')),
        ])
        w = np.where(avail, w, 0.0)
        if w.sum() <= 0:
            raise ValueError(f'no mixing mode has data: {sources.summary()}')
        self.mode_p = w / w.sum()
        self._reader: AudioReader | None = None

    # pickling for DataLoader workers: drop the reader (re-created lazily)
    def __getstate__(self):
        d = dict(self.__dict__)
        d['_reader'] = None
        return d

    @property
    def reader(self) -> AudioReader:
        if self._reader is None:
            self._reader = AudioReader(self.src.cache)
        return self._reader

    def _tracks(self, attr: str) -> list[int]:
        key = f'_cache_{attr}'
        if key not in self.__dict__:
            self.__dict__[key] = [i for i, t in enumerate(self.src.slakh) if getattr(t, attr).size]
        return self.__dict__[key]

    def _guitar_tracks(self) -> list[int]:
        return self._tracks('guitar_starts')

    def _speed(self, rng: np.random.Generator) -> float:
        lo, hi = self.aug.speed_range
        return float(rng.uniform(lo, hi)) if rng.random() < self.aug.p_speed else 1.0

    def _groups(self, t: SlakhTrack, start: int, names, speed: float) -> dict[str, np.ndarray]:
        return {g: read_speed(self.reader, t.group_path(g), start, self.chunk, speed) for g in names if g in t.groups}

    def _backing(self, rng, exclude: int | None = None, attr: str = 'backing_starts',
                 names=BACKING) -> tuple[dict[str, np.ndarray], SlakhTrack, int, float]:
        pool = self._tracks(attr)
        for _ in range(8):
            i = pool[int(rng.integers(0, len(pool)))]
            if i != exclude or len(pool) == 1:
                break
        t = self.src.slakh[i]
        start = _start_sample(rng, getattr(t, attr), t.samples, self.chunk)
        speed = self._speed(rng)
        return self._groups(t, start, names, speed), t, start, speed

    def _file_guitar(self, rng, files: list[FileSource]) -> np.ndarray:
        f = files[int(rng.integers(0, len(files)))]
        start = _start_sample(rng, f.starts, f.samples, self.chunk)
        return read_speed(self.reader, f.audio, start, self.chunk, self._speed(rng))

    def _augment_backing(self, groups: dict[str, np.ndarray], rng) -> np.ndarray:
        names = [g for g, x in groups.items() if rms(x) > 1e-5]
        if not names:
            return np.zeros(self.chunk, dtype=np.float32)
        keep = [g for g in names if rng.random() >= self.aug.p_group_drop] or [names[int(rng.integers(0, len(names)))]]
        out = np.zeros(self.chunk, dtype=np.float32)
        for g in keep:
            gain = 10.0 ** (rng.uniform(-self.aug.group_gain_db, self.aug.group_gain_db) / 20.0) if self.aug.group_gain_db else 1.0
            out += groups[g] * np.float32(gain)
        return out

    def _augment_guitar(self, g: np.ndarray, rng) -> np.ndarray:
        if rng.random() < self.aug.p_eq:
            g = random_eq(g, rng, self.aug.eq_gain_db)
        if rng.random() < self.aug.p_drive:
            g = drive(g, rng)
        if rng.random() < self.aug.p_guitar_reverb:
            g = convolve(g, synth_rir(rng))
        return g

    def _nsynth_notes(self, rng, k: int) -> np.ndarray:
        out = np.zeros(self.chunk, dtype=np.float32)
        for _ in range(k):
            rel = self.src.nsynth[int(rng.integers(0, len(self.src.nsynth)))]
            note = self.reader.read(rel, 0, min(self.chunk, 4 * SR))
            r = rms(note)
            if r < 1e-5:
                continue
            at = int(rng.integers(0, self.chunk - SR))
            seg = note[: self.chunk - at] * np.float32(10.0 ** (rng.uniform(-20.0, 0.0) / 20.0) * 0.1 / r)
            out[at:at + seg.size] += seg
        return out

    def example(self, rng: np.random.Generator, mode: int | None = None) -> dict:
        mode = int(rng.choice(len(MODES), p=self.mode_p)) if mode is None else mode
        name = MODES[mode]
        guitar: np.ndarray | None
        if name in ('m1_native', 'm2_remix', 'm6_confusable'):
            gt = self._guitar_tracks()
            ia = gt[int(rng.integers(0, len(gt)))]
            ta = self.src.slakh[ia]
            sa = _start_sample(rng, ta.guitar_starts, ta.samples, self.chunk)
            speed = self._speed(rng)
            guitar = read_speed(self.reader, ta.group_path('guitar'), sa, self.chunk, speed)
            if name == 'm1_native':
                backing_groups = self._groups(ta, sa, BACKING, speed)
            elif name == 'm2_remix':
                backing_groups, *_ = self._backing(rng, exclude=ia)
            else:
                backing_groups, *_ = self._backing(rng, exclude=ia, attr='confusable_starts', names=CONFUSABLE)
        elif name in ('m3_guitarset', 'm4_techs'):
            guitar = self._file_guitar(rng, self.src.guitarset if name == 'm3_guitarset' else self.src.techs)
            backing_groups, tb, sb, spb = self._backing(rng)
            if rng.random() < self.aug.p_keep_backing_guitar and 'guitar' in tb.groups:
                g2 = read_speed(self.reader, tb.group_path('guitar'), sb, self.chunk, spb)
                if rms(g2) > 1e-5 and rms(guitar) > 1e-5:
                    guitar = guitar * np.float32(rms(g2) / rms(guitar)) + g2
        else:  # m5: backing only, preferring windows where the confusable groups play
            guitar = None
            backing_groups, *_ = self._backing(rng, attr='confusable_starts' if self._tracks('confusable_starts') else 'backing_starts')

        backing = self._augment_backing(backing_groups, rng)
        if name == 'm6_confusable' and self.src.nsynth:
            backing = backing + self._nsynth_notes(rng, int(rng.integers(0, 7)))
        if guitar is not None:
            guitar = self._augment_guitar(guitar, rng)
            g_rms, b_rms = rms(guitar), rms(backing)
            if g_rms > 1e-6 and b_rms > 1e-6:
                guitar = guitar * np.float32(b_rms * 10.0 ** (draw_ratio_db(rng) / 20.0) / g_rms)
            target = guitar.astype(np.float32)
        else:
            target = np.zeros(self.chunk, dtype=np.float32)
        mix = target + backing

        if rng.random() < self.aug.p_room_reverb:                 # same room for every source
            ir = synth_rir(rng)
            target, mix = convolve(target, ir), convolve(mix, ir)
        if rng.random() < self.aug.p_lowpass:
            sos = lowpass_sos(rng)
            target = sps.sosfilt(sos, target).astype(np.float32)
            mix = sps.sosfilt(sos, mix).astype(np.float32)
        if rng.random() < self.aug.p_compress:
            gain = compressor_gain(mix, rng)
            target, mix = target * gain, mix * gain
        m_rms = rms(mix)
        if m_rms > 1e-8:
            lo, hi = self.aug.loudness_dbfs
            scale = 10.0 ** (rng.uniform(lo, hi) / 20.0) / m_rms
            peak = float(np.max(np.abs(mix))) * scale
            if peak > PEAK:
                scale *= PEAK / peak
            target, mix = target * np.float32(scale), mix * np.float32(scale)
        return {
            'mix': mix.astype(np.float32), 'target': target.astype(np.float32), 'mode': mode,
            'silent': guitar is None, 'hard_neg': name in ('m5_backing_only', 'm6_confusable'),
        }


def example_rng(seed: int, epoch: int, worker: int, k: int) -> np.random.Generator:
    """Plan 4: seed = (run seed, epoch, worker), plus the example counter."""
    return np.random.default_rng([seed, epoch, worker, k])
