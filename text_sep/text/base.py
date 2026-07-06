from abc import ABC, abstractmethod
import torch


class TextEncoder(ABC):
    @abstractmethod
    def encode(self, texts: list[str]) -> torch.Tensor:
        """Encode a list of text strings into embeddings.

        Returns:
            Tensor of shape (N, embed_dim).
        """
        ...

    @property
    @abstractmethod
    def embed_dim(self) -> int: ...
