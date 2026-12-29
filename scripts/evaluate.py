#!/usr/bin/env python3
"""Score a checkpoint (or plain pretrained HTDemucs) on full test songs.

Usage:
    python scripts/evaluate.py --checkpoint runs/baseline/best.pt --dataset musdb --root /data/musdb18hq
    python scripts/evaluate.py --pretrained-htdemucs --dataset musdb --root /data/musdb18hq
    # per-instrument scores, including the held-out ones (zero-shot test):
    python scripts/evaluate.py --checkpoint runs/baseline_holdout/best.pt --dataset slakh \\
        --root /data/slakh2100 --captions captions.json   # held-out groups appear as "group: <name>"

Prints median SDR and SI-SDR per target and writes all scores as JSON.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from tqdm import tqdm
from text_sep.data.songs import LOADERS
from text_sep.evaluation import evaluate_song, song_targets, summarize
from text_sep.labels import LABELS

HTDEMUCS_SOURCES = {"drums": "drums", "bass": "bass", "vocals": "vocals"}


def htdemucs_separator(device: str):
    """separate(mix, name) for plain HTDemucs; one run per song, cached."""
    from demucs.apply import apply_model
    from demucs.states import load_model
    from text_sep.model.conditioned_htdemucs import download_pretrained

    model = load_model(download_pretrained("htdemucs")).to(device).eval()
    cache = {}

    def separate(mix: torch.Tensor, name: str) -> torch.Tensor:
        if cache.get("mix") is not mix:
            with torch.no_grad():
                out = apply_model(model, mix[None].to(device), shifts=0, overlap=0.25)[0].cpu()
            cache.update(mix=mix, out=out)
        return cache["out"][model.sources.index(name)]

    return separate, model.samplerate


def main():
    parser = argparse.ArgumentParser(description="Evaluate separation on test songs")
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--checkpoint", type=Path)
    who.add_argument("--pretrained-htdemucs", action="store_true",
                     help="score plain HTDemucs (drums, bass, vocals) as a reference")
    parser.add_argument("--dataset", required=True, choices=sorted(LOADERS))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None, help="only the first N songs")
    parser.add_argument("--query", action="append", default=[],
                        help='extra query for a label, as "label=text" (repeatable)')
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clap-ckpt", type=Path, default=None)
    parser.add_argument("--captions", type=Path, default=None,
                        help="captions.json; also score each instrument group by its name")
    parser.add_argument("--out", type=Path, default=Path("eval_results.json"))
    args = parser.parse_args()

    songs = LOADERS[args.dataset](args.root, args.split)[: args.limit]
    queries: dict[str, list[str]] = {}
    for q in args.query:
        label, text = q.split("=", 1)
        queries.setdefault(label.strip(), []).append(text.strip())

    if args.pretrained_htdemucs:
        separate, samplerate = htdemucs_separator(args.device)
        targets_for = lambda song: [
            (name, song.stems.get(name) or [p for p in song.stems.get(None, []) if p.stem == name], [name])
            for name in HTDEMUCS_SOURCES
        ]
    else:
        from text_sep.model.checkpoint import load_checkpoint
        from text_sep.model.pipeline import SeparationPipeline
        from text_sep.text.clap_encoder import CLAPTextEncoder

        model = load_checkpoint(args.checkpoint, args.device)
        pipeline = SeparationPipeline(model, CLAPTextEncoder(args.clap_ckpt, args.device),
                                      device=args.device, shifts=0)
        separate = lambda mix, q: pipeline.separate(mix, q)
        samplerate = model.samplerate
        vocals = args.dataset == "musdb" and {"lead vocals", "backing vocals"} <= set(model.labels)
        names = {}
        if args.captions:
            from text_sep.captions import load_captions
            names = {k: g.name for k, g in load_captions(args.captions).groups.items()}
        # every label, also families a holdout run never trained on
        targets_for = lambda song: song_targets(song, list(LABELS), queries, musdb_vocals=vocals,
                                                group_names=names)

    rows = []
    for song in tqdm(songs, desc="songs"):
        targets = [t for t in targets_for(song) if t[1]]
        rows += evaluate_song(separate, song, targets, samplerate)

    summary = summarize(rows)
    print(f"{'target':40s} {'SDR':>7s} {'SI-SDR':>7s} {'songs':>6s}")
    for name, s in sorted(summary.items()):
        print(f"{name:40s} {s['median_sdr']:7.2f} {s['median_si_sdr']:7.2f} {s['songs']:6d}")
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
