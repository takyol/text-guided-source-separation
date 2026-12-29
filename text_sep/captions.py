"""captions.json: a canonical name and descriptions for each instrument group,
and general phrases for each label family. Written by scripts/make_captions.py."""
from __future__ import annotations
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from .labels import LABELS


@dataclass
class GroupText:
    name: str
    descriptions: list[str]


@dataclass
class Captions:
    groups: dict[str, GroupText]  # group key -> texts
    families: dict[str, list[str]]  # label -> general phrases


def load_captions(path: str | Path) -> Captions:
    data = json.loads(Path(path).read_text())
    groups = {k: GroupText(v["name"], list(v["descriptions"])) for k, v in data.get("groups", {}).items()}
    return Captions(groups, {k: list(v) for k, v in data.get("families", {}).items()})


def save_captions(captions: Captions, path: str | Path) -> None:
    data = {"groups": {k: asdict(v) for k, v in sorted(captions.groups.items())},
            "families": dict(sorted(captions.families.items()))}
    Path(path).write_text(json.dumps(data, indent=1))


def vocabulary(captions: Captions) -> list[str]:
    """Phrases the inventory scores: every group name, then the label phrases."""
    names = sorted({g.name for g in captions.groups.values()})
    return names + [p for p in LABELS.values() if p not in names]


def _pattern(words: list[str]) -> re.Pattern | None:
    if not words:
        return None
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)


def drop_words(texts: list[str], words: list[str]) -> list[str]:
    """Texts that contain none of the words (whole words, any case)."""
    pattern = _pattern(words)
    return [t for t in texts if not (pattern and pattern.search(t))]


def strip_words(phrase: str, words: list[str]) -> str:
    """The phrase with the words taken out."""
    pattern = _pattern(words)
    if pattern:
        phrase = pattern.sub(" ", phrase)
    return " ".join(phrase.split())
