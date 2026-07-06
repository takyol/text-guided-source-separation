from __future__ import annotations
from pathlib import Path
import torch
from .base import TextEncoder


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
