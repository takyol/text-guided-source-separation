"""Loss functions and scores for source separation."""
import torch
import torch.nn.functional as F


def si_sdr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """SI-SDR in dB for each item, shape (B,). Higher is better."""
    B = pred.shape[0]
    pred = pred.reshape(B, -1)
    target = target.reshape(B, -1)
    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    dot = (pred * target).sum(dim=-1, keepdim=True)
    proj = dot / ((target ** 2).sum(dim=-1, keepdim=True) + eps) * target
    noise = pred - proj
    return 10 * torch.log10((proj ** 2).sum(dim=-1) / ((noise ** 2).sum(dim=-1) + eps) + eps)


def sdr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Plain SDR in dB for each item, the measure Demucs reports. Shape (B,)."""
    B = pred.shape[0]
    pred = pred.reshape(B, -1)
    target = target.reshape(B, -1)
    num = (target ** 2).sum(dim=-1) + eps
    den = ((target - pred) ** 2).sum(dim=-1) + eps
    return 10 * torch.log10(num / den)


def combined_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor | None = None,
    l1_weight: float = 0.1,
) -> torch.Tensor:
    """Negative SI-SDR plus a small L1 term, averaged over valid items.

    valid: (B,) bool; items with a silent target are False and left out.
    Returns 0 (with a gradient path) when no item is valid.
    """
    per_item = -si_sdr(pred, target) + l1_weight * (pred - target).abs().flatten(1).mean(-1)
    if valid is None:
        return per_item.mean()
    valid = valid.to(per_item.device)
    if not valid.any():
        return per_item.sum() * 0.0
    return per_item[valid].mean()
