"""Held-out sets for the zero-shot test: sounds never used as targets."""
from __future__ import annotations
from dataclasses import dataclass, field
from ..labels import LABELS


@dataclass
class HoldoutSet:
    name: str
    families: list[str] = field(default_factory=list)  # labels never used as targets
    groups: list[str] = field(default_factory=list)  # group keys never used as targets
    words: list[str] = field(default_factory=list)  # never in a training query


def parse_holdout(entries: list) -> list[HoldoutSet]:
    """Held-out sets from a config's holdout list. Raises ValueError on a bad entry."""
    sets = []
    for entry in entries or []:
        if not isinstance(entry, dict) or "name" not in entry:
            raise ValueError(f"holdout entry {entry!r} must be a set with a name, families, groups and words")
        unknown = [f for f in entry.get("families", []) if f not in LABELS]
        if unknown:
            raise ValueError(f"unknown holdout families {unknown}; use names from text_sep/labels.py")
        sets.append(HoldoutSet(entry["name"], list(entry.get("families", [])),
                               list(entry.get("groups", [])), list(entry.get("words", []))))
    return sets
