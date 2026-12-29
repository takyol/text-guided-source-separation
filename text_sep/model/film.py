import torch
import torch.nn as nn


class FiLMLayer(nn.Module):
    """FiLM: h' = gamma(z) * h + beta(z).

    Works on 4D frequency features (B, C, Fr, T) and 3D time features (B, C, T).

    gamma and beta come from a small MLP on z: a shared hidden layer
    (Linear -> ReLU) followed by two linear heads. With hidden_dim=None the
    hidden layer is skipped and each head is a single linear map from z.

    Initialized as identity (gamma=1, beta=0 for every z): the heads' weights
    are zero, so their output is just their bias. The hidden layer keeps its
    default random init, so the heads see non-zero inputs and start learning
    on the first step.
    """

    def __init__(self, clap_dim: int, feature_channels: int, hidden_dim: int | None = 256):
        super().__init__()
        if hidden_dim is None:
            self.hidden = nn.Identity()
            head_in = clap_dim
        else:
            self.hidden = nn.Sequential(nn.Linear(clap_dim, hidden_dim), nn.ReLU())
            head_in = hidden_dim

        self.gamma_proj = nn.Linear(head_in, feature_channels)
        self.beta_proj = nn.Linear(head_in, feature_channels)

        # start as identity: gamma=1, beta=0
        nn.init.zeros_(self.gamma_proj.weight)
        nn.init.ones_(self.gamma_proj.bias)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.zeros_(self.beta_proj.bias)

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        u = self.hidden(z)
        gamma = self.gamma_proj(u)
        beta = self.beta_proj(u)

        if h.dim() == 4:
            gamma = gamma[:, :, None, None]
            beta = beta[:, :, None, None]
        elif h.dim() == 3:
            gamma = gamma[:, :, None]
            beta = beta[:, :, None]
        else:
            raise ValueError(f"Expected 3D or 4D feature map, got {h.dim()}D")

        return gamma * h + beta


class FiLMBlock(nn.Module):
    """One FiLMLayer for the freq branch and optionally one for the time branch."""

    def __init__(
        self,
        clap_dim: int,
        freq_channels: int,
        time_channels: int | None,
        hidden_dim: int | None = 256,
    ):
        super().__init__()
        self.freq_film = FiLMLayer(clap_dim, freq_channels, hidden_dim)
        self.time_film = (
            FiLMLayer(clap_dim, time_channels, hidden_dim) if time_channels is not None else None
        )

    def apply_freq(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.freq_film(h, z)

    def apply_time(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if self.time_film is None:
            return h
        return self.time_film(h, z)
