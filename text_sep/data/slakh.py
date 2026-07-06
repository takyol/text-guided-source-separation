"""Slakh2100 dataset loader.

Expected directory layout:
    <root>/
        train/
            Track00001/
                mix.flac
                stems/
                    S00.flac
                    S01.flac
                    ...
                metadata.yaml
        validation/
            ...
        test/
            ...

Each item is a (mix, stem, query) triplet where mix is mix.flac,
target is one randomly chosen rendered stem, and query is a short
CLAP-friendly description pulled from the track's metadata.yaml.
"""
from __future__ import annotations
import random
from pathlib import Path
from typing import Optional
import torch
import torchaudio
import yaml
from .dataset import SeparationDataset
import random

# Maps Slakh instrument_class strings to short CLAP-friendly phrases.
# Keeping them as phrases (3-6 words) works best with CLAP.
# Anything not in this dict falls back to the lowercased class name.
_CLASS_TO_QUERY: dict[str, str] = {
    "Piano": "acoustic piano keys",
    "Chromatic Percussion": "mallet percussion vibraphone",
    "Organ": "electric organ keyboard",
    "Guitar": "acoustic guitar strumming",
    "Electric Guitar": "electric guitar",
    "Bass": "bass guitar low frequency",
    "Electric Bass": "electric bass guitar",
    "Strings": "violin cello strings ensemble",
    "Ensemble": "orchestral strings ensemble",
    "Brass": "trumpet trombone brass",
    "Reed": "saxophone clarinet reed instrument",
    "Pipe": "flute pipe wind instrument",
    "Synth Lead": "synthesizer lead melody",
    "Synth Pad": "synthesizer pad ambient",
    "Synth Effects": "synthesizer sound effect",
    "Ethnic": "ethnic world music instrument",
    "Percussive": "percussion instrument",
    "Sound Effects": "sound effect",
    "Drums": "drum kit percussion",
}


def _query_for_stem(meta: dict) -> str:
    """Turn a stem's metadata dict into a CLAP-friendly query string."""
    if meta.get("is_drum", False):
        return "drum kit percussion"
    cls = meta.get("instrument_class", "")
    return _CLASS_TO_QUERY.get(cls, cls.lower() if cls else "musical instrument")


class Slakh2100Dataset(SeparationDataset):
    """Loads (mixture, stem, query) triplets from a Slakh2100 directory.

    The mixture is always mix.flac. The target is a randomly chosen
    rendered stem from the same track.

    Args:
        root:            Path to the Slakh2100 root directory.
        split:           "train", "validation", or "test".
        duration:        Clip length in seconds. Crops randomly; None means full track.
        samplerate:      Resample audio to this rate if needed.
        audio_channels:  1 for mono, 2 for stereo. Mono files are duplicated to fill stereo.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        duration: float = 4.0,
        samplerate: int = 44100,
        audio_channels: int = 2,
        seed: Optional[int] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.duration = duration
        self.samplerate = samplerate
        self.audio_channels = audio_channels
        self._rng = random.Random(seed)

        self._items: list[tuple[Path, str, str]] = []  # (track_dir, stem_key, query)
        self._build_index()

        if not self._items:
            raise RuntimeError(
                f"No rendered stems found under {self.root / split}. "
                "Double-check the Slakh2100 directory structure."
            )

    def _build_index(self) -> None:
        split_dir = self.root / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        for track_dir in sorted(split_dir.iterdir()):
            if not track_dir.is_dir():
                continue
            meta_path = track_dir / "metadata.yaml"
            mix_path = track_dir / "mix.flac"
            if not meta_path.exists() or not mix_path.exists():
                continue

            with open(meta_path) as f:
                meta = yaml.safe_load(f)

            stems_meta: dict = meta.get("stems", {})
            for stem_key, stem_info in stems_meta.items():
                if not stem_info.get("audio_rendered", False):
                    continue
                stem_path = track_dir / "stems" / f"{stem_key}.flac"
                if not stem_path.exists():
                    continue
                query = _query_for_stem(stem_info)
                self._items.append((track_dir, stem_key, query))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict:
        track_dir, stem_key, query = self._items[idx]

        mix = self._load(track_dir / "mix.flac")
        target = self._load(track_dir / "stems" / f"{stem_key}.flac")

        # stems and mix should be the same length, but clip just in case
        min_len = min(mix.shape[-1], target.shape[-1])
        mix = mix[..., :min_len]
        target = target[..., :min_len]

        if self.duration is not None:
            mix, target = self._random_crop(mix, target)

        return {"mixture": mix, "target": target, "query": query}

    def _load(self, path: Path) -> torch.Tensor:
        """Load a file, resample to self.samplerate, and fix channel count. Returns (C, T)."""
        waveform, sr = torchaudio.load(str(path))
        if sr != self.samplerate:
            waveform = torchaudio.functional.resample(waveform, sr, self.samplerate)
        if self.audio_channels == 2 and waveform.shape[0] == 1:
            waveform = waveform.expand(2, -1).clone()
        elif self.audio_channels == 1 and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        return waveform.float()

    def _random_crop(
        self, mix: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Crop both tensors to self.duration at the same random start offset."""
        crop_len = int(self.duration * self.samplerate)
        total = mix.shape[-1]
        if total <= crop_len:
            pad = crop_len - total
            mix = torch.nn.functional.pad(mix, (0, pad))
            target = torch.nn.functional.pad(target, (0, pad))
        else:
            max_start = max(0, total - crop_len)
            start = random.randint(0, max_start)
            mix = mix[..., start : start + crop_len]
            target = target[..., start : start + crop_len]
        return mix, target
