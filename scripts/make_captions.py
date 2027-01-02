#!/usr/bin/env python3
"""Write captions.json: a canonical name and descriptions for each instrument
group, and general phrases for each label family.

Claude sees only the dataset metadata (Slakh instrument class, program name
and plugin names; MoisesDB stem name and track type), so the descriptions
say only what that metadata supports.

Usage:
    python scripts/make_captions.py --slakh /data/slakh2100 --moisesdb /data/moisesdb --out captions.json
    (add --model gemini-4-carbon to use Gemini)

Run it again to fill in groups that are missing (it keeps what is done).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from pydantic import BaseModel
from text_sep.captions import Captions, GroupText, load_captions, save_captions
from text_sep.labels import LABELS
from text_sep.llm import ask, make_client

MODEL = "claude-opus-5-5"
BATCH = 25

GROUP_SYSTEM = """You write text queries for an audio separation model. Each query must describe a sound truthfully.

You get instrument groups from music datasets as JSON: a key (which includes the dataset's instrument or track name) and the metadata the dataset has for it (instrument class, program or track name, plugin or patch names). For each group return:
- name: one short canonical phrase for the sound, for example "distorted electric guitar".
- descriptions: about 10 short phrases for the same sound.

Rules:
- The name must contain the instrument named in the key or metadata (harmonica, harpsichord, shakuhachi, slap bass), never a different instrument. A harmonica is not an organ; a shakuhachi is not a concert flute; a soprano sax is not an alto sax.
- Every phrase must be true of every recording in the group. Use only what the metadata says, and true synonyms (other common names for the same instrument).
- Do not add genres, eras, settings, moods, playing styles or sound qualities the metadata does not support: no "rock", "vintage", "orchestral", "concert", "warm" or "soft" unless the metadata says so. "Distorted" is fine for a distortion guitar.
- Make phrases specific enough to tell the group apart from similar instruments ("distorted electric guitar", not just "electric guitar").
- Use plugin or patch names only when their meaning is clear.
- Give two groups the same name only when they are the same instrument (for example two patches of one piano). Different instruments get different names.
- 2 to 6 words, lowercase, no punctuation at the end, no negations.
Return one entry per group, with its key exactly as given."""

FAMILY_SYSTEM = """You write text queries for an audio separation model. For each instrument family you get (a name and its current phrase), return about 10 short general phrases that describe the whole family, using the name, the phrase and true synonyms only. 2 to 6 words, lowercase, no punctuation at the end, no negations. Return one entry per family, with its name exactly as given."""


class GroupEntry(BaseModel):
    key: str
    name: str
    descriptions: list[str]


class GroupBatch(BaseModel):
    entries: list[GroupEntry]


class FamilyEntry(BaseModel):
    family: str
    phrases: list[str]


class FamilyBatch(BaseModel):
    entries: list[FamilyEntry]


def clean_texts(texts: list[str]) -> list[str]:
    """Trim, lowercase, drop empties and repeats."""
    out = []
    for t in texts:
        t = t.strip().strip(".").lower()
        if t and t not in out:
            out.append(t)
    return out


def group_requests(songs) -> list[dict]:
    """One request per group key, with all metadata seen for it."""
    reqs: dict[str, dict] = {}
    for song in songs:
        for key, paths in song.groups().items():
            r = reqs.setdefault(key, {"key": key, "details": set()})
            r["details"].update(song.details.get(p, "") for p in paths)
    return [{**r, "details": sorted(d for d in r["details"] if d)} for _, r in sorted(reqs.items())]


def describe_groups(client, requests: list[dict], model: str = MODEL) -> dict[str, GroupText]:
    parsed = ask(client, model, GROUP_SYSTEM, json.dumps(requests, indent=1), GroupBatch)
    if parsed is None:
        return {}
    wanted = {r["key"] for r in requests}
    out = {}
    for e in parsed.entries:
        name = (clean_texts([e.name]) or [""])[0]
        if e.key in wanted and name:
            out[e.key] = GroupText(name, clean_texts(e.descriptions))
    return out


def describe_families(client, model: str = MODEL) -> dict[str, list[str]]:
    content = "\n".join(f"{name}: {phrase}" for name, phrase in LABELS.items())
    parsed = ask(client, model, FAMILY_SYSTEM, content, FamilyBatch)
    if parsed is None:
        return {}
    return {e.family: clean_texts(e.phrases) for e in parsed.entries if e.family in LABELS}


def main():
    parser = argparse.ArgumentParser(description="Make captions.json with Claude")
    parser.add_argument("--slakh", type=Path)
    parser.add_argument("--moisesdb", type=Path)
    parser.add_argument("--out", type=Path, default=Path("captions.json"))
    parser.add_argument("--model", default=MODEL, help="Claude or Gemini model, e.g. gemini-4-carbon")
    args = parser.parse_args()

    from text_sep.data.songs import moisesdb_songs, slakh_songs

    client = make_client(args.model)
    captions = load_captions(args.out) if args.out.exists() else Captions({}, {})
    songs = []
    for root, load in ((args.slakh, slakh_songs), (args.moisesdb, moisesdb_songs)):
        if root:
            for split in ("train", "validation", "test"):
                songs += load(root, split)
    todo = [r for r in group_requests(songs) if r["key"] not in captions.groups]
    print(f"{len(todo)} groups to describe ({len(captions.groups)} already done)")
    for i in range(0, len(todo), BATCH):
        captions.groups.update(describe_groups(client, todo[i : i + BATCH], args.model))
        save_captions(captions, args.out)  # save as we go
    if not captions.families:
        captions.families = describe_families(client, args.model)
        save_captions(captions, args.out)
    missing = [r["key"] for r in todo if r["key"] not in captions.groups]
    if missing:
        print(f"missing (run again to retry): {missing}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
