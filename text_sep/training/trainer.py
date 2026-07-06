"""Training loop for FiLMHTDemucs."""
from __future__ import annotations
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from ..model.conditioned_htdemucs import FiLMHTDemucs
from ..text.base import TextEncoder
from .losses import combined_loss


class Trainer:
    """Trains FiLMHTDemucs on (mixture, target, query) triplets.

    CLAP stays frozen throughout. By default only the FiLM layers are updated;
    pass train_demucs=True to also fine-tune the HTDemucs backbone.

    Args:
        model:          FiLMHTDemucs instance (moved to device on init).
        text_encoder:   Frozen TextEncoder, e.g. CLAPTextEncoder.
        loader:         DataLoader returning dicts with mixture, target, query.
        device:         Torch device string.
        lr:             Learning rate.
        train_demucs:   If True, optimize all model params, not just FiLM.
        l1_weight:      Weight of the L1 term in combined_loss.
    """

    def __init__(
        self,
        model: FiLMHTDemucs,
        text_encoder: TextEncoder,
        loader: DataLoader,
        device: str = "cpu",
        lr: float = 1e-4,
        train_demucs: bool = False,
        l1_weight: float = 0.1,
    ):
        self.model = model.to(device)
        self.text_encoder = text_encoder
        self.loader = loader
        self.device = device
        self.l1_weight = l1_weight

        params = (
            list(model.parameters())
            if train_demucs
            else list(model.film_blocks.parameters())
        )
        self.optimizer = torch.optim.Adam(params, lr=lr)

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in tqdm(self.loader, desc="train", leave=False):
            mixture = batch["mixture"].to(self.device)  # (B, C, T)
            target = batch["target"].to(self.device)    # (B, C, T)
            queries: list[str] = batch["query"]

            with torch.no_grad():
                z = self.text_encoder.encode(queries).to(self.device)  # (B, embed_dim)

            out = self.model(mixture, text_emb=z)  # (B, S, C, T)
            pred = out[:, 0]  # (B, C, T)

            loss = combined_loss(pred, target, l1_weight=self.l1_weight)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(self.loader)

    def train(self, epochs: int = 1) -> list[float]:
        epoch_losses = []
        for epoch in range(1, epochs + 1):
            loss = self.train_epoch()
            epoch_losses.append(loss)
            print(f"Epoch {epoch}/{epochs}  loss={loss:.4f}")
        return epoch_losses

    def save_checkpoint(self, path: str) -> None:
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "config": {
                    k: getattr(self.model, k)
                    for k in ("sources", "audio_channels", "channels", "depth",
                              "clap_dim", "samplerate", "segment")
                },
            },
            path
        )
