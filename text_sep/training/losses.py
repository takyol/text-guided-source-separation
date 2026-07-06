"""Loss functions for source separation."""
import torch
import torch.nn.functional as F


def l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred, target)


def si_sdr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative SI-SDR averaged over the batch (lower is better).
    """
    B = pred.shape[0]
    pred = pred.reshape(B, -1)
    target = target.reshape(B, -1)

    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)

    dot = (pred * target).sum(dim=-1, keepdim=True)
    target_energy = (target ** 2).sum(dim=-1, keepdim=True) + eps
    proj = dot / target_energy * target

    noise = pred - proj
    si_sdr = 10 * torch.log10(
        (proj ** 2).sum(dim=-1) / ((noise ** 2).sum(dim=-1) + eps) + eps
    )
    return -si_sdr.mean()


def combined_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    l1_weight: float = 0.1,
) -> torch.Tensor:
    """SI-SDR plus a small L1 term."""
    return si_sdr_loss(pred, target) + l1_weight * l1_loss(pred, target)
