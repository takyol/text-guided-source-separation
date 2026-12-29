"""Scoring separation on full test songs.

A target is (name, stem files, query parts). The estimate is the sum of the
separator's outputs for the query parts, so MUSDB "vocals" can be scored as
lead plus backing vocals.
"""
from __future__ import annotations
import statistics
from pathlib import Path
from typing import Callable
import torch
from .data.multitrack import SILENCE_DB, _rms_db, read_sum
from .data.songs import Song
from .labels import LABELS
from .training.losses import sdr, si_sdr

Target = tuple[str, list[Path], list[str]]


def song_targets(
    song: Song,
    labels: list[str],
    queries: dict[str, list[str]] | None = None,
    musdb_vocals: bool = False,
    group_names: dict[str, str] | None = None,
) -> list[Target]:
    """Targets to score in one song.

    labels:   label names to score with their own phrase.
    queries:  label -> other queries to score against that label's stems
              (zero-shot test); each gives a target named "label: query".
    musdb_vocals: also score MUSDB vocals.wav as lead plus backing vocals.
    group_names: group key -> name; each group in the song is scored with
              its name as the query, as "group: name".
    """
    targets = []
    for label in labels:
        if song.stems.get(label):
            targets.append((label, song.stems[label], [LABELS[label]]))
    for label, texts in (queries or {}).items():
        if song.stems.get(label):
            targets += [(f"{label}: {q}", song.stems[label], [q]) for q in texts]
    by_name: dict[str, list[Path]] = {}  # groups with one name are one target
    for key, paths in song.groups().items():
        if group_names and key in group_names:
            by_name.setdefault(group_names[key], []).extend(paths)
    targets += [(f"group: {name}", paths, [name]) for name, paths in by_name.items()]
    if musdb_vocals:
        vocals = [p for p in song.stems.get(None, []) if p.name == "vocals.wav"]
        if vocals:
            targets.append(("vocals", vocals, [LABELS["lead vocals"], LABELS["backing vocals"]]))
    return targets


def evaluate_song(
    separate: Callable[[torch.Tensor, str], torch.Tensor],
    song: Song,
    targets: list[Target],
    samplerate: int,
) -> list[dict]:
    """Score each target; silent targets are skipped."""
    all_paths = [p for paths in song.stems.values() for p in paths]
    mix = read_sum(all_paths, samplerate)
    rows = []
    for name, paths, parts in targets:
        target = read_sum(paths, samplerate)
        target = torch.nn.functional.pad(target, (0, mix.shape[-1] - target.shape[-1]))
        if _rms_db(target) < SILENCE_DB:
            continue
        est = sum(separate(mix, q) for q in parts)
        rows.append({
            "song": song.name, "target": name,
            "sdr": sdr(est[None], target[None]).item(),
            "si_sdr": si_sdr(est[None], target[None]).item(),
        })
    return rows


def summarize(rows: list[dict]) -> dict[str, dict]:
    """Median SDR and SI-SDR per target name, over songs."""
    by_name: dict[str, list[dict]] = {}
    for row in rows:
        by_name.setdefault(row["target"], []).append(row)
    return {
        name: {
            "median_sdr": statistics.median(r["sdr"] for r in rs),
            "median_si_sdr": statistics.median(r["si_sdr"] for r in rs),
            "songs": len(rs),
        }
        for name, rs in by_name.items()
    }
