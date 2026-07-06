"""Base dataset class"""
from __future__ import annotations
from abc import ABC, abstractmethod
import torch
from torch.utils.data import Dataset


class SeparationDataset(Dataset, ABC):
    """Base class for all separation datasets.

    Each item should be a dict with:
        mixture:  Tensor (audio_channels, samples), the input mix
        target:   Tensor (audio_channels, samples), the isolated source
        query:    str, a natural-language description of the target
    """

    @abstractmethod
    def __getitem__(self, idx: int) -> dict:
        ...

    @abstractmethod
    def __len__(self) -> int:
        ...
