from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data import decode_audio_ffmpeg, frame_labels, read_cached_pcm16_crop
from rhythm import make_rhythm_features


@dataclass
class RhythmManifestItem:
    audio: str
    split: str
    source: str = 'unknown'
    license: str = 'unknown'
    guitar_present: bool | None = None
    presence_intervals: list[list[float]] | None = None
    attack_times: list[float] | None = None
    attack_supervised: bool | None = None
    rhythm_available: bool = False
    rhythm_slot_seconds: float | None = None
    rhythm_phase_seconds: float | None = None
    rhythm_confidence: float | None = None
    rhythm_pulse_bpm: float | None = None
    rhythm_method: str | None = None


def load_rhythm_manifest(path: str | Path, split: str) -> list[RhythmManifestItem]:
    rows: list[RhythmManifestItem] = []
    allowed = set(RhythmManifestItem.__dataclass_fields__)
    with open(path, 'r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            if raw.get('split') != split:
                continue
            row = {key: value for key, value in raw.items() if key in allowed}
            rows.append(RhythmManifestItem(**row))
    if not rows:
        raise ValueError(f'No Phase-2e manifest rows for split={split!r}')
    return rows


class GuitarEarRhythmDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        sample_rate: int = 16000,
        crop_seconds: float = 3.0,
        hop_length: int = 160,
        training: bool = True,
        rhythm_dropout: float = 0.20,
    ) -> None:
        self.items = load_rhythm_manifest(manifest_path, split)
        self.sample_rate = sample_rate
        self.crop_seconds = crop_seconds
        self.crop_samples = int(round(sample_rate * crop_seconds))
        self.hop_length = hop_length
        self.hop_seconds = hop_length / sample_rate
        self.training = training
        self.rhythm_dropout = rhythm_dropout

    def __len__(self) -> int:
        return len(self.items)

    def _crop(self, audio: np.ndarray) -> tuple[np.ndarray, int]:
        if audio.size < self.crop_samples:
            return np.pad(audio, (0, self.crop_samples - audio.size)), 0
        max_start = audio.size - self.crop_samples
        start = random.randint(0, max_start) if self.training and max_start > 0 else max_start // 2
        return audio[start:start + self.crop_samples], start

    def _load_crop(self, path: str | Path) -> tuple[np.ndarray, int]:
        cached = read_cached_pcm16_crop(
            path,
            sample_rate=self.sample_rate,
            crop_samples=self.crop_samples,
            training=self.training,
        )
        if cached is not None:
            return cached
        return self._crop(decode_audio_ffmpeg(path, self.sample_rate))

    def _augment(self, audio: np.ndarray) -> np.ndarray:
        if not self.training:
            return audio
        gain_db = random.uniform(-8.0, 5.0)
        audio = audio * (10.0 ** (gain_db / 20.0))
        if random.random() < 0.45:
            noise_rms = random.uniform(0.0003, 0.006)
            audio = audio + np.random.normal(0.0, noise_rms, size=audio.shape).astype(np.float32)
        return np.clip(audio, -1.0, 1.0).astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.items[index]
        crop, start_sample = self._load_crop(item.audio)
        crop = self._augment(crop)
        start_seconds = start_sample / self.sample_rate
        n_frames = 1 + self.crop_samples // self.hop_length

        presence, attack = frame_labels(
            n_frames=n_frames,
            hop_seconds=self.hop_seconds,
            crop_start_seconds=start_seconds,
            presence_intervals=item.presence_intervals,
            attack_times=item.attack_times,
            weak_guitar_present=item.guitar_present,
        )
        rhythm = make_rhythm_features(
            n_frames=n_frames,
            hop_seconds=self.hop_seconds,
            crop_start_seconds=start_seconds,
            slot_seconds=item.rhythm_slot_seconds,
            phase_seconds=item.rhythm_phase_seconds,
            confidence=item.rhythm_confidence,
            available=bool(item.rhythm_available),
            training=self.training,
            dropout_probability=self.rhythm_dropout,
        )

        attack_supervised = True if item.attack_supervised is None else bool(item.attack_supervised)
        return {
            'waveform': torch.from_numpy(crop.copy()),
            'presence': torch.from_numpy(presence),
            'attack': torch.from_numpy(attack),
            'attack_supervised': torch.tensor(attack_supervised, dtype=torch.bool),
            'rhythm': torch.from_numpy(rhythm),
            'rhythm_available': torch.tensor(bool(item.rhythm_available), dtype=torch.bool),
            'rhythm_confidence': torch.tensor(float(item.rhythm_confidence or 0.0), dtype=torch.float32),
        }
