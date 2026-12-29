#!/usr/bin/env python3
"""Measure the instrument inventory on songs whose instruments are known.

Scores each test song against the vocabulary (every group name in
captions.json plus the label phrases) and reports how often an instrument
that is in the song appears in its top 10. No trained separator needed.

Usage:
    python scripts/eval_inventory.py --dataset slakh --root /data/slakh2100 --captions captions.json
    python scripts/eval_inventory.py --dataset moisesdb --root /data/moisesdb --captions captions.json
    python scripts/eval_inventory.py --dataset moisesdb --root /data/moisesdb --list-types
"""
from __future__ import annotations
import argparse
from pathlib import Path
from tqdm import tqdm
from text_sep.captions import Captions, load_captions, vocabulary
from text_sep.data.multitrack import read_sum
from text_sep.data.songs import LOADERS, Song, moisesdb_label, moisesdb_track_types
from text_sep.edit.inventory import compute_inventory, recall_at

SAMPLERATE = 44100


def truth(song: Song, captions: Captions) -> set[str]:
    """Names of the instrument groups in the song."""
    return {captions.groups[k].name for k in song.groups() if k in captions.groups}


def score_songs(songs: list[Song], phrases: list[str], encoder, samplerate: int = SAMPLERATE) -> list[dict]:
    scores = []
    for song in tqdm(songs, desc="songs"):
        mix = read_sum([p for paths in song.stems.values() for p in paths], samplerate)
        scores.append(compute_inventory(mix, samplerate, encoder, phrases).scores)
    return scores


def main():
    parser = argparse.ArgumentParser(description="Evaluate the instrument inventory")
    parser.add_argument("--dataset", required=True, choices=["slakh", "moisesdb"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--captions", type=Path, help="captions.json (needed unless --list-types)")
    parser.add_argument("--limit", type=int, default=None, help="number of test songs")
    parser.add_argument("--list-types", action="store_true",
                        help="print MoisesDB (stem, track type) pairs and their labels, then exit")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.list_types:
        for (stem, track), n in sorted(moisesdb_track_types(args.root).items()):
            print(f"{n:5d}  {stem:15s} {track:60s} -> {moisesdb_label(stem, track)}")
        return

    if not args.captions:
        parser.error("--captions is required")
    from text_sep.text.clap_encoder import CLAPTextEncoder
    captions = load_captions(args.captions)
    phrases = vocabulary(captions)
    songs = LOADERS[args.dataset](args.root, "test")[: args.limit]
    scores = score_songs(songs, phrases, CLAPTextEncoder(device=args.device))
    recall = recall_at(scores, [truth(s, captions) for s in songs], n=10)
    print(f"recall at 10: {recall:.3f}  ({len(songs)} test songs, {len(phrases)} phrases)")


if __name__ == "__main__":
    main()
