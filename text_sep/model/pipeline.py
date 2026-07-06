"""Wires together the text encoder, query normalizer, and FiLMHTDemucs"""
from __future__ import annotations
import torch
from torch import nn
from ..text.base import TextEncoder
from .conditioned_htdemucs import FiLMHTDemucs


class _ConditionedWrapper(nn.Module):
    """Text_emb baked into the model's forward call
    """

    def __init__(self, model: FiLMHTDemucs, text_emb: torch.Tensor):
        super().__init__()
        self.model = model
        self.text_emb = text_emb
        self.sources = model.sources
        self.samplerate = model.samplerate
        self.segment = model.segment
        self.audio_channels = model.audio_channels

    def forward(self, mix: torch.Tensor) -> torch.Tensor:
        return self.model(mix, text_emb=self.text_emb)


class SeparationPipeline:
    """Runs the full separation end to end.

    Args:
        model: FiLMHTDemucs instance (put in eval mode before passing in).
        text_encoder: any TextEncoder such as CLAPTextEncoder.
        query_normalizer: optional; if given, runs before text_encoder.encode().
        device: torch device string.
        overlap: overlap fraction for chunked inference (0 to 1).
    """

    def __init__(
        self,
        model: FiLMHTDemucs,
        text_encoder: TextEncoder,
        query_normalizer=None,
        device: str = "cpu",
        overlap: float = 0.25,
    ):
        self.model = model.to(device)
        self.text_encoder = text_encoder
        self.query_normalizer = query_normalizer
        self.device = device
        self.overlap = overlap

    @torch.no_grad()
    def separate(self, waveform: torch.Tensor, query: str) -> torch.Tensor:
        """Separate one source from a waveform given a text query.

        Args:
            waveform: (channels, samples) tensor at model.samplerate.
            query: plain-English description of the sound to extract.

        Returns:
            Separated waveform as (channels, samples).
        """
        if self.query_normalizer is not None:
            query = self.query_normalizer.normalize(query)

        z = self.text_encoder.encode([query]).to(self.device)  # (1, embed_dim)

        mix = waveform.unsqueeze(0).to(self.device)  # (1, C, T)

        from demucs.apply import apply_model
        wrapper = _ConditionedWrapper(self.model, z)
        out = apply_model(wrapper, mix, overlap=self.overlap)  # (1, S, C, T)

        return out[0, 0].cpu()  # (C, T)
