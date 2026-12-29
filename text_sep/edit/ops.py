"""Audio operations for editing. Each takes and returns a float32
(channels, samples) tensor of the same shape."""
from __future__ import annotations
import pedalboard
import torch


def _board(x: torch.Tensor, sr: int, plugins: list) -> torch.Tensor:
    if not plugins:
        return x
    out = pedalboard.Pedalboard(plugins)(x.detach().cpu().numpy().astype("float32"), sr)
    return torch.from_numpy(out).to(x.device)


def gain(x: torch.Tensor, db: float) -> torch.Tensor:
    return x * 10 ** (db / 20)


def mute(x: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(x)


def eq(
    x: torch.Tensor,
    sr: int,
    low_shelf_db: float = 0.0,
    low_shelf_hz: float = 250.0,
    high_shelf_db: float = 0.0,
    high_shelf_hz: float = 6000.0,
    peak_db: float = 0.0,
    peak_hz: float = 1000.0,
    peak_q: float = 1.0,
) -> torch.Tensor:
    """Low shelf, high shelf and one peak band. Bands at 0 dB are skipped."""
    plugins = []
    if low_shelf_db:
        plugins.append(pedalboard.LowShelfFilter(low_shelf_hz, low_shelf_db, 0.707))
    if high_shelf_db:
        plugins.append(pedalboard.HighShelfFilter(high_shelf_hz, high_shelf_db, 0.707))
    if peak_db:
        plugins.append(pedalboard.PeakFilter(peak_hz, peak_db, peak_q))
    return _board(x, sr, plugins)


def reverb(x: torch.Tensor, sr: int, amount: float = 0.3, room_size: float = 0.5) -> torch.Tensor:
    """amount is the wet level; the dry signal is scaled by 1 - amount."""
    # pedalboard's reverb doubles the dry signal internally, hence the / 2
    return _board(x, sr, [pedalboard.Reverb(room_size=room_size, wet_level=amount, dry_level=(1 - amount) / 2)])


def compress(x: torch.Tensor, sr: int, threshold_db: float = -20.0, ratio: float = 4.0) -> torch.Tensor:
    return _board(x, sr, [pedalboard.Compressor(threshold_db=threshold_db, ratio=ratio)])


def pan(x: torch.Tensor, position: float) -> torch.Tensor:
    """Balance control: -1 is left only, +1 right only. Mono is unchanged."""
    if x.shape[0] != 2:
        return x
    scale = torch.tensor([min(1.0, 1 - position), min(1.0, 1 + position)], device=x.device)
    return x * scale[:, None]
