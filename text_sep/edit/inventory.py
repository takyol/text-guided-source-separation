"""Instrument inventory: which sounds are likely in a mix, from CLAP.

Each phrase's score is its best cosine similarity, over 10 s windows of the
mix, between CLAP's audio embedding and the phrase's text embedding. The top
10 go to the planner as a hint.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
import torchaudio

CLAP_SR = 48000
WINDOW = 480_000  # 10 s
HOP = 240_000  # 5 s


def make_windows(mono: torch.Tensor) -> list[torch.Tensor]:
    """10 s windows every 5 s; stops after the first window that reaches the end."""
    windows = []
    for start in range(0, max(1, mono.numel()), HOP):
        windows.append(mono[start : start + WINDOW])
        if start + WINDOW >= mono.numel():
            break
    return windows


@dataclass
class Inventory:
    scores: dict[str, float]  # phrase -> score

    def top(self, n: int = 10) -> list[tuple[str, float]]:
        """The n best phrases with their scores, best first."""
        return sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)[:n]

    def to_dict(self) -> dict:
        return {"scores": dict(self.scores)}

    @classmethod
    def from_dict(cls, d: dict) -> "Inventory":
        return cls(dict(d["scores"]))  # older files also have a threshold; it is ignored


@torch.no_grad()
def compute_inventory(waveform: torch.Tensor, sr: int, encoder, phrases: list[str]) -> Inventory:
    """waveform: (channels, samples). encoder needs encode(texts) and encode_audio(audio)."""
    mono = waveform.mean(dim=0)
    if sr != CLAP_SR:
        mono = torchaudio.functional.resample(mono, sr, CLAP_SR)
    audio = torch.cat([encoder.encode_audio(w[None]) for w in make_windows(mono)])
    text = encoder.encode(list(phrases)).to(audio.device)
    best = (audio @ text.T).max(dim=0).values  # both are L2-normalized
    return Inventory({p: best[i].item() for i, p in enumerate(phrases)})


def recall_at(scores: list[dict[str, float]], truths: list[set[str]], n: int = 10) -> float:
    """Share of the true phrases that are in their song's top n."""
    found = total = 0
    for s, truth in zip(scores, truths):
        top = {p for p, _ in Inventory(s).top(n)}
        found += len(truth & top)
        total += len(truth)
    return found / total if total else 1.0
