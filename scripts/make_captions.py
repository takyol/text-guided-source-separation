#!/usr/bin/env python3
"""Write captions.json: a canonical name and descriptions for each instrument
group, and general phrases for each label family.

Claude sees only the dataset metadata (Slakh instrument class, program name
and plugin names; MoisesDB stem name and track type), so the descriptions
say only what that metadata supports.

Usage:
    python scripts/make_captions.py --slakh /data/slakh2100 --moisesdb /data/moisesdb --out captions.json

Run it again to fill in groups that are missing (it keeps what is done).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from pydantic import BaseModel
from text_sep.captions import Captions, GroupText, load_captions, save_captions
from text_sep.labels import LABELS

MODEL = "claude-opus-5-5"
BATCH = 25

GROUP_SYSTEM = """You write text queries for an audio separation model. Each query must describe a sound truthfully.

You get instrument groups from music datasets as JSON: a key, the family it belongs to, and the metadata the dataset has for it (instrument class, program or track name, plugin or patch names). For each group return:
- name: one short canonical phrase for the sound, for example "distorted electric guitar".
- descriptions: about 10 short phrases for the same sound.

Rules:
- Every phrase must be true of every recording in the group. Use only what the metadata says, and true synonyms (other common names for the instrument).
- Do not add moods, playing styles or sound qualities the metadata does not support. "Distorted" is fine for a distortion guitar; "warm", "aggressive" or "soft" are not, unless the metadata says so.
- Make phrases specific enough to tell the group apart from other members of its family ("distorted electric guitar", not just "electric guitar").
- Use plugin or patch names only when their meaning is clear.
- Give groups that are the same sound the same name.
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


def _ask(client, system: str, content: str, output_format):
    """The parsed reply, or None (with a warning) when none came back."""
    try:
        response = client.beta.messages.parse(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "medium"},
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=output_format,
        )
    except Exception as e:  # API errors, and replies the SDK can't parse
        print(f"warning: no reply: {e}")
        return None
    if response.stop_reason == "refusal" or response.parsed_output is None:
        print("warning: no reply")
        return None
    return response.parsed_output


def group_requests(songs) -> list[dict]:
    """One request per group key: its family and all metadata seen for it."""
    reqs: dict[str, dict] = {}
    for song in songs:
        for key, paths in song.groups().items():
            r = reqs.setdefault(key, {"key": key, "family": song.family(key), "details": set()})
            r["details"].update(song.details.get(p, "") for p in paths)
    return [{**r, "details": sorted(d for d in r["details"] if d)} for _, r in sorted(reqs.items())]


def describe_groups(client, requests: list[dict]) -> dict[str, GroupText]:
    parsed = _ask(client, GROUP_SYSTEM, json.dumps(requests, indent=1), GroupBatch)
    if parsed is None:
        return {}
    wanted = {r["key"] for r in requests}
    out = {}
    for e in parsed.entries:
        name = (clean_texts([e.name]) or [""])[0]
        if e.key in wanted and name:
            out[e.key] = GroupText(name, clean_texts(e.descriptions))
    return out


def describe_families(client) -> dict[str, list[str]]:
    content = "\n".join(f"{name}: {phrase}" for name, phrase in LABELS.items())
    parsed = _ask(client, FAMILY_SYSTEM, content, FamilyBatch)
    if parsed is None:
        return {}
    return {e.family: clean_texts(e.phrases) for e in parsed.entries if e.family in LABELS}


def main():
    parser = argparse.ArgumentParser(description="Make captions.json with Claude")
    parser.add_argument("--slakh", type=Path)
    parser.add_argument("--moisesdb", type=Path)
    parser.add_argument("--out", type=Path, default=Path("captions.json"))
    args = parser.parse_args()

    import anthropic
    from text_sep.data.songs import moisesdb_songs, slakh_songs

    client = anthropic.Anthropic()
    captions = load_captions(args.out) if args.out.exists() else Captions({}, {})
    songs = []
    for root, load in ((args.slakh, slakh_songs), (args.moisesdb, moisesdb_songs)):
        if root:
            for split in ("train", "validation", "test"):
                songs += load(root, split)
    todo = [r for r in group_requests(songs) if r["key"] not in captions.groups]
    print(f"{len(todo)} groups to describe ({len(captions.groups)} already done)")
    for i in range(0, len(todo), BATCH):
        captions.groups.update(describe_groups(client, todo[i : i + BATCH]))
        save_captions(captions, args.out)  # save as we go
    if not captions.families:
        captions.families = describe_families(client)
        save_captions(captions, args.out)
    missing = [r["key"] for r in todo if r["key"] not in captions.groups]
    if missing:
        print(f"missing (run again to retry): {missing}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
