from __future__ import annotations
from pathlib import Path
import soundfile as sf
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
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T.copy())
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    elif waveform.shape[0] > 2:  # surround: the model takes stereo
        waveform = waveform.mean(dim=0, keepdim=True).repeat(2, 1)
    return waveform, target_sr


def save_audio(waveform: torch.Tensor, path: str | Path, sr: int) -> None:
    """Save audio as a 16-bit WAV file. Samples outside [-1, 1] are clipped."""
    waveform = waveform.detach().clamp(-1.0, 1.0).cpu()
    sf.write(str(path), waveform.T.numpy(), sr, subtype="PCM_16")
