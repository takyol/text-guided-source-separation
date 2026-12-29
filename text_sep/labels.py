"""The sound labels the separator is trained on, shared by training,
the edit planner and the instrument inventory."""
from __future__ import annotations

# label name -> phrase given to CLAP
LABELS: dict[str, str] = {
    "lead vocals": "lead vocals singing",
    "backing vocals": "backing vocals harmonies",
    "drums": "drum kit",
    "percussion": "percussion instruments",
    "bass": "bass guitar",
    "acoustic guitar": "acoustic guitar",
    "electric guitar": "electric guitar",
    "piano": "acoustic piano",
    "organ and keys": "organ and electric piano keys",
    "synth": "synthesizer",
    "strings": "string section violin cello",
    "brass": "brass section trumpet trombone",
    "woodwinds": "woodwinds saxophone flute clarinet",
}

VOCAL_LABELS = ("lead vocals", "backing vocals")

# Slakh has no vocals
SLAKH_LABELS = [name for name in LABELS if name not in VOCAL_LABELS]

# General MIDI program ranges (0-indexed, as in Slakh's program_num)
_PROGRAM_RANGES = [
    (0, 3, "piano"),
    (4, 7, "organ and keys"),  # electric pianos, harpsichord, clavinet
    (16, 23, "organ and keys"),
    (24, 25, "acoustic guitar"),
    (26, 31, "electric guitar"),
    (32, 39, "bass"),
    (40, 45, "strings"),
    (48, 51, "strings"),  # string ensembles
    (56, 63, "brass"),
    (64, 79, "woodwinds"),  # reeds and pipes
    (80, 95, "synth"),  # leads and pads
    (112, 119, "percussion"),
]


def label_for_program(program_num: int, is_drum: bool) -> str | None:
    """Label for a General MIDI program, or None if it has no label."""
    if is_drum:
        return "drums"
    for first, last, label in _PROGRAM_RANGES:
        if first <= program_num <= last:
            return label
    return None


def labels_in_order(names) -> list[str]:
    """The given label names, sorted in LABELS order."""
    names = set(names)
    return [name for name in LABELS if name in names]
