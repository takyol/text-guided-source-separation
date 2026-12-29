"""Training loop for FiLMHTDemucs: step based, resumable, with validation."""
from __future__ import annotations
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
import torch
import torchaudio
from torch.utils.data import DataLoader
from ..model.checkpoint import model_config
from ..model.conditioned_htdemucs import FiLMHTDemucs
from ..text.base import TextEncoder
from .losses import combined_loss, si_sdr

CLAP_SR = 48000


@dataclass
class TrainConfig:
    steps: int = 200_000        # optimizer steps
    batch_size: int = 4
    accum: int = 4              # micro-batches per optimizer step
    lr: float = 5e-5            # pretrained layers
    film_lr: float = 5e-4       # FiLM layers
    warmup: int = 2000
    min_lr_ratio: float = 0.1   # cosine decays to lr * this
    weight_decay: float = 0.0
    l1_weight: float = 0.1
    clip: float = 5.0
    audio_prob: float = 0.0     # chance to condition on CLAP audio instead of text
    amp: bool = True            # bf16 autocast on CUDA
    log_every: int = 100
    val_every: int = 2000
    save_every: int = 2000


def lr_factor(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to min_lr_ratio."""
    if step < cfg.warmup:
        return (step + 1) / cfg.warmup
    progress = min(1.0, (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup))
    return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


class Trainer:
    """Trains FiLMHTDemucs on batches from MultitrackDataset.

    CLAP stays frozen. Writes last.pt, best.pt (by validation SI-SDR) and
    log.jsonl to out_dir. Call train(); with resume=True it continues from
    out_dir/last.pt.
    """

    def __init__(
        self,
        model: FiLMHTDemucs,
        text_encoder: TextEncoder,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        out_dir: str | Path,
        cfg: TrainConfig,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.text_encoder = text_encoder
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.device = device
        self.amp = cfg.amp and device.startswith("cuda")

        film = list(model.film_parameters())
        film_ids = {id(p) for p in film}
        rest = [p for p in model.parameters() if id(p) not in film_ids]
        self.optimizer = torch.optim.AdamW(
            [{"params": rest, "lr": cfg.lr}, {"params": film, "lr": cfg.film_lr}],
            weight_decay=cfg.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: lr_factor(step, cfg)
        )
        self.step = 0
        self.best = -float("inf")
        self._text_cache: dict[str, torch.Tensor] = {}

    # conditioning

    def _encode_text(self, queries: list[str]) -> torch.Tensor:
        """Text embeddings, cached since the same queries come back often."""
        new = sorted({q for q in queries if q not in self._text_cache})
        if new:
            for q, emb in zip(new, self.text_encoder.encode(new)):
                self._text_cache[q] = emb.to(self.device)
        return torch.stack([self._text_cache[q] for q in queries])

    def _condition(self, queries: list[str], target: torch.Tensor) -> torch.Tensor:
        """Text embeddings, with some swapped for CLAP audio embeddings of the target."""
        z = self._encode_text(queries)
        if self.cfg.audio_prob > 0:
            use_audio = (torch.rand(len(queries)) < self.cfg.audio_prob).to(self.device)
            if use_audio.any():
                mono = target[use_audio].mean(dim=1)
                audio = torchaudio.functional.resample(mono, self.model.samplerate, CLAP_SR)
                z[use_audio] = self.text_encoder.encode_audio(audio).to(self.device)
        return z

    def _forward(self, batch: dict, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
        mixture = batch["mixture"].to(self.device)
        target = batch["target"].to(self.device)
        with torch.no_grad():
            z = self._condition(batch["query"], target) if train else self._encode_text(batch["query"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            pred = self.model(mixture, text_emb=z)[:, 0]
        return pred.float(), target

    # loop

    def _batches(self):
        while True:
            for batch in self.train_loader:
                yield batch

    def train(self, resume: bool = False) -> None:
        if resume and (self.out_dir / "last.pt").exists():
            self.load(self.out_dir / "last.pt")
            print(f"Resumed at step {self.step}")
            # new random state, so the data does not repeat from step 0
            torch.manual_seed(torch.initial_seed() + self.step)
        self.model.train()
        batches = self._batches()
        running, count, t0 = 0.0, 0, time.time()
        while self.step < self.cfg.steps:
            for _ in range(self.cfg.accum):
                batch = next(batches)
                pred, target = self._forward(batch, train=True)
                loss = combined_loss(pred, target, batch["valid"], self.cfg.l1_weight)
                (loss / self.cfg.accum).backward()
                running += loss.item()
                count += 1
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.step += 1

            if self.step % self.cfg.log_every == 0:
                self._log({"step": self.step, "loss": running / count,
                           "lr": self.scheduler.get_last_lr()[0],
                           "sec_per_step": (time.time() - t0) / self.cfg.log_every})
                running, count, t0 = 0.0, 0, time.time()
            if self.val_loader is not None and self.step % self.cfg.val_every == 0:
                scores = self.validate()
                self._log({"step": self.step, "val": scores})
                if scores["mean"] > self.best:
                    self.best = scores["mean"]
                    self.save(self.out_dir / "best.pt")
            if self.step % self.cfg.save_every == 0 or self.step == self.cfg.steps:
                self.save(self.out_dir / "last.pt")

    @torch.no_grad()
    def validate(self) -> dict:
        """Mean SI-SDR per label over valid items, and the mean over labels."""
        self.model.eval()
        per_label: dict[str, list[float]] = {}
        for batch in self.val_loader:
            pred, target = self._forward(batch, train=False)
            scores = si_sdr(pred, target).cpu()
            for label, score, valid in zip(batch["label"], scores, batch["valid"]):
                if valid:
                    per_label.setdefault(label, []).append(score.item())
        self.model.train()
        result = {label: sum(v) / len(v) for label, v in per_label.items()}
        result["mean"] = sum(result.values()) / max(1, len(result))
        return result

    def _log(self, entry: dict) -> None:
        print(json.dumps(entry))
        with open(self.out_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")

    # checkpoints

    def save(self, path: Path) -> None:
        tmp = Path(f"{path}.tmp")  # write fully first, so a crash can't break the old file
        torch.save({
            "model_state": self.model.state_dict(),
            "config": model_config(self.model),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "step": self.step,
            "best": self.best,
            "train_config": asdict(self.cfg),
        }, tmp)
        os.replace(tmp, path)

    def load(self, path: Path) -> None:
        torch.serialization.add_safe_globals([Fraction])
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.step = ckpt["step"]
        self.best = ckpt["best"]
