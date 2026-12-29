"""Saving and loading FiLMHTDemucs checkpoints.

A checkpoint is a dict with "model_state" and "config"; the model is rebuilt
with FiLMHTDemucs(**config). Training checkpoints add optimizer state.
"""
from __future__ import annotations
from fractions import Fraction
from pathlib import Path
import torch
from .conditioned_htdemucs import FiLMHTDemucs


def model_config(model: FiLMHTDemucs) -> dict:
    # HTDemucs updates its segment to the training crop length while training
    return dict(model.config, segment=model.segment)


def load_checkpoint(path: str | Path, device: str = "cpu") -> FiLMHTDemucs:
    """Load a model for inference (eval mode)."""
    # weights_only=True refuses to unpickle arbitrary objects (a .pt file can
    # otherwise run code when loaded). HTDemucs stores its segment as a
    # Fraction, which isn't on PyTorch's default allowlist.
    torch.serialization.add_safe_globals([Fraction])
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = FiLMHTDemucs(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval()
