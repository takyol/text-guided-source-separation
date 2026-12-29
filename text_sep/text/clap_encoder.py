from __future__ import annotations
from pathlib import Path
import torch
from .base import TextEncoder

CLAP_SR = 48000
SAMPLES_10S = 480_000


class CLAPTextEncoder(TextEncoder):
    """Wraps LAION-CLAP to give 512-dim text embeddings.
    Weights stay frozen; only the FiLM projections downstream are trained.
    """

    def __init__(self, ckpt_path: str | Path | None = None, device: str | None = None):
        import laion_clap

        self._module = laion_clap.CLAP_Module(enable_fusion=False, device=device)
        if ckpt_path is not None:
            self._module.load_ckpt(ckpt=str(ckpt_path))
        else:
            # downloads 630k+audioset non-fusion checkpoint on first run
            self._module.load_ckpt(model_id=1)

        self._module.model.eval()
        self._module.model.requires_grad_(False)
        self._device = device

    @property
    def embed_dim(self) -> int:
        return 512

    def encode(self, texts: list[str]) -> torch.Tensor:
        """Returns (N, 512) float32, L2-normalized."""
        embeddings = self._module.get_text_embedding(texts, use_tensor=False)
        tensor = torch.tensor(embeddings, dtype=torch.float32)
        return torch.nn.functional.normalize(tensor, dim=-1)

    @torch.no_grad()
    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        """Audio embeddings in the same space as the text ones.

        audio: (N, T) mono at 48 kHz, all the same length, at most 10 s
            (480,000 samples; CLAP pads shorter clips by repeating them).
        Returns (N, 512) float32 on audio's device, L2-normalized.
        """
        if audio.shape[-1] > SAMPLES_10S:
            raise ValueError("CLAP audio input must be at most 10 s; cut it into windows")
        device = next(self._module.model.parameters()).device
        # the same 16-bit rounding laion_clap applies to numpy input
        audio = torch.trunc(audio.float().clamp(-1, 1) * 32767) / 32767
        emb = self._module.get_audio_embedding_from_data(x=audio.to(device), use_tensor=True)
        return torch.nn.functional.normalize(emb.float(), dim=-1).to(audio.device)
