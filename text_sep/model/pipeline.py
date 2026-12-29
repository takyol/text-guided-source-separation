"""Wires together the text encoder and FiLMHTDemucs."""
from __future__ import annotations
import torch
from torch import nn
from demucs.apply import apply_model
from demucs.audio import convert_audio_channels
from ..text.base import TextEncoder
from .conditioned_htdemucs import FiLMHTDemucs


class _ConditionedWrapper(nn.Module):
    """FiLMHTDemucs with text_emb baked into forward(), so demucs.apply_model
    (which calls model(mix) with no other arguments) can run it in chunks.
    """

    def __init__(self, model: FiLMHTDemucs, text_emb: torch.Tensor):
        super().__init__()
        self.model = model
        # buffer, not plain attribute, so apply_model's .to(device) moves it too
        self.register_buffer("text_emb", text_emb, persistent=False)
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
        device: torch device string.
        overlap: overlap fraction for chunked inference (0 to 1).
        shifts: random time shifts averaged by demucs (0 makes output
            repeatable).
    """

    def __init__(
        self,
        model: FiLMHTDemucs,
        text_encoder: TextEncoder,
        device: str = "cpu",
        overlap: float = 0.25,
        shifts: int = 1,
    ):
        self.model = model.to(device)
        self.text_encoder = text_encoder
        self.device = device
        self.overlap = overlap
        self.shifts = shifts

    @torch.no_grad()
    def separate(
        self,
        waveform: torch.Tensor,
        query: str,
        remove: bool = False,
    ) -> torch.Tensor:
        """Extract or remove one sound from a waveform given a text query.

        Args:
            waveform: (channels, samples) tensor at model.samplerate. Any channel
                count; it is converted to the model's and back.
            query: description of the sound, best a label phrase.
            remove: True returns the mixture minus the sound, False the sound.

        Returns:
            Waveform as (channels, samples), same channel count as the input
            when the input is mono or matches the model.
        """
        z = self.text_encoder.encode([query]).to(self.device)  # (1, embed_dim)

        in_channels = waveform.shape[0]
        mix = convert_audio_channels(waveform, self.model.audio_channels)
        mix = mix.unsqueeze(0).to(self.device)  # (1, C, T)

        wrapper = _ConditionedWrapper(self.model, z)
        est = apply_model(wrapper, mix, overlap=self.overlap, shifts=self.shifts)[0, 0]  # (C, T)

        # CLAP can't express "everything but X", so removal is mixture minus X.
        out = mix[0] - est if remove else est

        if in_channels == 1 and out.shape[0] > 1:
            out = out.mean(dim=0, keepdim=True)
        return out.cpu()
