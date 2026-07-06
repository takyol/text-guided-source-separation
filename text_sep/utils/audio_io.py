from __future__ import annotations
from pathlib import Path
import torch
import torchaudio


def load_audio(
    path: str | Path,
    target_sr: int,
    mono: bool = False,
) -> tuple[torch.Tensor, int]:
    """Load an audio file and resample to target_sr.

    Returns:
        waveform: (channels, samples), a float32 tensor
        sample_rate: target_sr
    """
    waveform, sr = torchaudio.load(str(path))
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform, target_sr


def save_audio(waveform: torch.Tensor, path: str | Path, sr: int) -> None:
    """Save audio as a WAV file."""
    waveform = waveform.clamp(-1.0, 1.0)
    torchaudio.save(str(path), waveform.cpu(), sr)
