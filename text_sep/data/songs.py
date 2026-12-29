"""Turn each dataset into a list of songs with stems grouped by label.

Slakh2100 layout:   <root>/<split>/TrackXXXXX/{metadata.yaml, stems/SXX.flac}
MoisesDB layout:    <root>/.../<song id>/{data.json, <stemName>/<track id>.<ext>}
MUSDB18-HQ layout:  <root>/{train,test}/<song>/{drums,bass,vocals,other}.wav

Splits are "train", "validation" and "test" for all three.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
import soundfile as sf
import yaml
from ..labels import label_for_program


@dataclass
class Song:
    name: str
    stems: dict[str | None, list[Path]]  # label -> stem files; None = no label
    frames: int  # length in samples at the files' rate
    samplerate: int
    instruments: dict[Path, str] = field(default_factory=dict)  # stem -> group key
    details: dict[Path, str] = field(default_factory=dict)  # stem -> metadata text, for captions

    def groups(self) -> dict[str, list[Path]]:
        """Group key -> stem files."""
        out: dict[str, list[Path]] = {}
        for path, key in self.instruments.items():
            out.setdefault(key, []).append(path)
        return out

    def family(self, key: str) -> str:
        """The label of a group's stems, or the key itself when they have none."""
        first = self.groups()[key][0]
        for label, paths in self.stems.items():
            if label and first in paths:
                return label
        return key


def _make_song(name, stems, instruments, details=None) -> Song | None:
    labelled = [p for label, paths in stems.items() if label for p in paths]
    if not labelled:
        return None
    info = sf.info(str(labelled[0]))
    return Song(name, stems, info.frames, info.samplerate, instruments, details or {})


def slakh_songs(root: str | Path, split: str) -> list[Song]:
    split_dir = Path(root) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    songs = []
    for track in sorted(split_dir.iterdir()):
        meta_path = track / "metadata.yaml"
        if not meta_path.exists():
            continue
        with open(meta_path) as f:
            meta = yaml.safe_load(f)
        stems: dict[str | None, list[Path]] = {}
        instruments, details = {}, {}
        for key, info in (meta.get("stems") or {}).items():
            path = track / "stems" / f"{key}.flac"
            if not info.get("audio_rendered", False) or not path.exists():
                continue
            label = label_for_program(info.get("program_num", -1), info.get("is_drum", False))
            stems.setdefault(label, []).append(path)
            name = "Drums" if info.get("is_drum") else info.get("midi_program_name")
            if name:
                instruments[path] = f"slakh:{name}"
                plugin = info.get("plugin_name")
                details[path] = f"class {info.get('inst_class')}" + (f", plugin {plugin}" if plugin else "")
        song = _make_song(track.name, stems, instruments, details)
        if song:
            songs.append(song)
    return songs


# MoisesDB track types (lowercase) to labels; anything else has no label.
_MOISES_TRACKS = {
    "lead male singer": "lead vocals",
    "lead female singer": "lead vocals",
    "background vocals": "backing vocals",
    "human choir": "backing vocals",
    "a-tonal percussion (claps, shakers, congas, cowbell etc)": "percussion",
    "acoustic guitar": "acoustic guitar",
    "clean electric guitar": "electric guitar",
    "distorted electric guitar": "electric guitar",
    "lap steel guitar or slide guitar": "electric guitar",
    "grand piano": "piano",
    "electric piano (rhodes, wurlitzer, piano sound alike)": "organ and keys",
    "organ, electric organ": "organ and keys",
    "synth pad": "synth",
    "synth lead": "synth",
    "brass (trumpet, trombone, french horn, brass etc)": "brass",
    "flutes (piccolo, bamboo flute, panpipes, flutes etc)": "woodwinds",
    "reeds (saxophone, clarinets, oboe, english horn, bagpipe)": "woodwinds",
}
# whole stems that map to one label whatever the track type
_MOISES_STEMS = {"bass": "bass", "drums": "drums", "bowed_strings": "strings"}


def moisesdb_label(stem_name: str, track_type: str) -> str | None:
    stem = stem_name.lower().replace(" ", "_")
    if stem in _MOISES_STEMS:
        return _MOISES_STEMS[stem]
    return _MOISES_TRACKS.get(track_type.lower().replace("_", " "))  # files use underscores


def _split_slice(n: int, split: str) -> slice:
    """80/10/10 split by position in a sorted list."""
    a, b = int(n * 0.8), int(n * 0.9)
    return {"train": slice(0, a), "validation": slice(a, b), "test": slice(b, n)}[split]


def moisesdb_songs(root: str | Path, split: str) -> list[Song]:
    song_dirs = sorted((p.parent for p in Path(root).rglob("data.json")), key=lambda p: p.name)
    songs = []
    for song_dir in song_dirs[_split_slice(len(song_dirs), split)]:
        with open(song_dir / "data.json") as f:
            data = json.load(f)
        stems: dict[str | None, list[Path]] = {}
        instruments, details = {}, {}
        for stem in data.get("stems", []):
            for track in stem.get("tracks", []):
                path = song_dir / stem["stemName"] / f"{track['id']}.{track['extension']}"
                if not path.exists():
                    continue
                stems.setdefault(moisesdb_label(stem["stemName"], track["trackType"]), []).append(path)
                # a drum kit's tracks are microphones on one kit, so they are one group
                drums = stem["stemName"].lower() == "drums"
                instruments[path] = "moisesdb:drums" if drums else f"moisesdb:{stem['stemName']}/{track['trackType']}"
                details[path] = f"stem {stem['stemName']}, track {track['trackType']}"
        song = _make_song(song_dir.name, stems, instruments, details)
        if song:
            songs.append(song)
    return songs


def moisesdb_track_types(root: str | Path) -> dict[tuple[str, str], int]:
    """Count every (stemName, trackType) pair, to check the label mapping."""
    counts: dict[tuple[str, str], int] = {}
    for path in Path(root).rglob("data.json"):
        with open(path) as f:
            for stem in json.load(f).get("stems", []):
                for track in stem.get("tracks", []):
                    key = (stem["stemName"], track["trackType"])
                    counts[key] = counts.get(key, 0) + 1
    return counts


# MUSDB vocals mix lead and backing, so they get no label for training
_MUSDB_STEMS = {"drums": "drums", "bass": "bass", "vocals": None, "other": None}


def musdb_songs(root: str | Path, split: str) -> list[Song]:
    """Validation is every 10th song of the official train split."""
    folder = "test" if split == "test" else "train"
    dirs = sorted(p for p in (Path(root) / folder).iterdir() if p.is_dir())
    if split == "train":
        dirs = [d for i, d in enumerate(dirs) if i % 10 != 9]
    elif split == "validation":
        dirs = [d for i, d in enumerate(dirs) if i % 10 == 9]
    songs = []
    for d in dirs:
        stems: dict[str | None, list[Path]] = {}
        for name, label in _MUSDB_STEMS.items():
            path = d / f"{name}.wav"
            if path.exists():
                stems.setdefault(label, []).append(path)
        song = _make_song(d.name, stems, {})
        if song:
            songs.append(song)
    return songs


LOADERS = {"slakh": slakh_songs, "moisesdb": moisesdb_songs, "musdb": musdb_songs}
