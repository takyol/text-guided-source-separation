"""Edit sessions: versions, undo, and session.json for replay and research logs."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import torch
from ..utils.audio_io import save_audio
from .executor import run_plan
from .inventory import Inventory
from .plan import Plan, check_plan


class ReplayError(Exception):
    pass


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Version:
    request: str
    plan: Plan
    output: str
    notes: list[str] = field(default_factory=list)


class Session:
    """One input file being edited. Versions are numbered from 1.

    separate(text, audio) returns the sound described by text; stems are
    cached for the whole session, so revisions that only change effects are fast.
    """

    def __init__(
        self,
        audio_path: str | Path,
        checkpoint_path: str | Path,
        out_dir: str | Path,
        mix: torch.Tensor,
        sr: int,
        separate: Callable[[str, torch.Tensor], torch.Tensor],
        inventory: Inventory | None = None,
    ):
        self.audio_path = Path(audio_path).resolve()  # so replay works from any folder
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.mix = mix
        self.sr = sr
        self.separate = separate
        self.inventory = inventory
        self.cache: dict[tuple[str, ...], torch.Tensor] = {}
        self.versions: list[Version] = []
        self.current: int | None = None
        self.outcome: str | None = None
        self.input_hash = file_sha256(self.audio_path)
        self.checkpoint_hash = file_sha256(self.checkpoint_path)

    def history(self) -> list[tuple[str, Plan]]:
        """Requests and plans up to the current version."""
        return [(v.request, v.plan) for v in self.versions[: self.current or 0]]

    def add(self, request: str, plan: Plan) -> Version:
        """Check and run a plan, write out_vN.wav, make it current."""
        plan, notes = check_plan(plan)
        out, run_notes = run_plan(self.mix, self.sr, plan, self.separate, self.cache)
        n = len(self.versions) + 1
        path = self.out_dir / f"out_v{n}.wav"
        save_audio(out, path, self.sr)
        version = Version(request, plan, str(path), notes + run_notes)
        self.versions.append(version)
        self.current = n
        self.save()
        return version

    def undo(self) -> bool:
        if not self.current or self.current <= 1:
            return False
        self.current -= 1
        self.save()
        return True

    def set_version(self, n: int) -> bool:
        if not 1 <= n <= len(self.versions):
            return False
        self.current = n
        self.save()
        return True

    def accept(self) -> None:
        self.outcome = "accepted"
        self.save()

    def quit(self) -> None:
        self.outcome = "quit"
        self.save()

    def save(self) -> None:
        data = {
            "input": {"path": str(self.audio_path), "sha256": self.input_hash},
            "checkpoint": {"path": str(self.checkpoint_path), "sha256": self.checkpoint_hash},
            "samplerate": self.sr,
            "inventory": self.inventory.to_dict() if self.inventory else None,
            "versions": [
                {"request": v.request, "plan": v.plan.model_dump(exclude_none=True),
                 "output": v.output, "notes": v.notes}
                for v in self.versions
            ],
            "current": self.current,
            "outcome": {"status": self.outcome, "version": self.current if self.outcome else None},
        }
        (self.out_dir / "session.json").write_text(json.dumps(data, indent=1))


def replay_plan(data: dict, version: int | None = None) -> tuple[int, Plan]:
    """The plan of a saved version: the given one, else the accepted one, else the last."""
    if not data["versions"]:
        raise ReplayError("the session has no versions")
    if version is None:
        outcome = data.get("outcome") or {}
        version = outcome.get("version") if outcome.get("status") == "accepted" else len(data["versions"])
    if not 1 <= version <= len(data["versions"]):
        raise ReplayError(f"no version {version}; the session has {len(data['versions'])}")
    plan = Plan.model_validate(data["versions"][version - 1]["plan"])
    plan, _ = check_plan(plan)
    return version, plan


def check_hashes(data: dict) -> None:
    """Make sure the input audio and checkpoint are the files the session used."""
    for key in ("input", "checkpoint"):
        path = Path(data[key]["path"])
        if not path.exists():
            raise ReplayError(f"{path} is missing")
        if file_sha256(path) != data[key]["sha256"]:
            raise ReplayError(f"{path} has changed since the session was recorded")
