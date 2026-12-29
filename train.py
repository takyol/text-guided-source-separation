#!/usr/bin/env python3
"""Train the text-conditioned separator.

Usage:
    python train.py --config configs/baseline.yaml
    python train.py --config configs/baseline.yaml --resume

A config may name another one under "base"; its values are used unless the
config sets them (nested sections are merged).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader, Subset
from text_sep.captions import drop_words, load_captions, strip_words, vocabulary
from text_sep.data.holdout import parse_holdout
from text_sep.data.multitrack import MultitrackDataset, mixed_sampler
from text_sep.data.songs import LOADERS
from text_sep.labels import LABELS, labels_in_order
from text_sep.model.conditioned_htdemucs import FiLMHTDemucs
from text_sep.training.trainer import TrainConfig, Trainer

REAL = {"moisesdb", "musdb"}  # real recordings get remixing


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        bases = cfg.pop("base")
        merged = {}
        for b in [bases] if isinstance(bases, str) else bases:
            merged = _merge(merged, load_config(path.parent / b))
        cfg = _merge(merged, cfg)
    return cfg


def build_datasets(cfg: dict, split: str, segment: float, samplerate: int, captions, holdout=()):
    """One MultitrackDataset per dataset given in cfg["data"], and their weights."""
    datasets, weights = [], []
    for name, root in cfg["data"].items():
        if not root:
            continue
        songs = LOADERS[name](root, split)
        if not songs:
            print(f"warning: no {split} songs in {name} at {root}")
            continue
        try:
            datasets.append(MultitrackDataset(
                songs, segment, samplerate,
                remix_prob=cfg["remix_prob"] if name in REAL else 0.0,
                captions=captions,
                specific=cfg.get("specific", False) and split == "train",
                specific_prob=cfg.get("specific_prob", 0.5),
                holdout=holdout,
                fixed=split != "train",
                seed=cfg["seed"] if split != "train" else None,
            ))
        except RuntimeError as e:
            raise SystemExit(f"{name} {split}: {e}")
        weights.append(cfg["weights"].get(name, 1.0))
    if not datasets:
        raise SystemExit(f"No {split} data found; set paths under 'data' in the config.")
    return datasets, weights


def check_holdout(holdout, datasets, captions, loaded: set[str], labels: list[str]) -> None:
    """Stop before training if the held-out sets can't give a clean zero-shot test."""
    families = {k: song.family(k) for ds in datasets for song in ds.songs for k in song.groups()}
    seen = set(families)
    held = {k for h in holdout for k in h.groups}
    held_families = {f for h in holdout for f in h.families}
    for key in sorted(held):
        if key.split(":")[0] in loaded and key not in seen:
            raise SystemExit(f"Held-out group {key} is in no loaded song; check the key.")
    held_names = {captions.groups[k].name: k for k in held if k in captions.groups}
    for key in sorted(seen - held):
        name = captions.groups[key].name if key in captions.groups else None
        if name in held_names:
            raise SystemExit(f"Trained group {key} has the same name '{name}' as held-out "
                             f"{held_names[name]}; hold it out too or rename it in the captions.")
    words = [w for h in holdout for w in h.words]
    for key in sorted(seen - held):
        name = captions.groups[key].name if key in captions.groups else None
        if name and families[key] not in held_families and not drop_words([name], words):
            raise SystemExit(f"Trained group {key} is named '{name}', which has a held-out word; "
                             f"hold it out too or change the words.")
    for label in labels:
        if not strip_words(LABELS[label], words):
            raise SystemExit(f"Held-out words leave no phrase for {label}; change the words.")


def main():
    parser = argparse.ArgumentParser(description="Train the text-conditioned separator")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="continue from out_dir/last.pt")
    args = parser.parse_args()
    cfg = load_config(args.config)
    try:
        holdout = parse_holdout(cfg.get("holdout", []))
    except ValueError as e:
        raise SystemExit(f"Bad holdout: {e}")
    torch.manual_seed(cfg["seed"])
    if cfg["device"].startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if not cfg.get("captions") or not Path(cfg["captions"]).exists():
        raise SystemExit(f"No captions file at {cfg.get('captions')}; run scripts/make_captions.py first.")
    captions = load_captions(cfg["captions"])

    m = cfg["model"]
    # the labels are known only after the data is loaded; they are set below
    model = FiLMHTDemucs.from_pretrained(m["pretrained"], m["source"],
                                         film_hidden_dim=m["film_hidden_dim"],
                                         film_decoder=m["film_decoder"])
    segment = float(cfg.get("segment") or model.segment)
    if cfg.get("train", {}).get("audio_prob", 0) > 0 and segment > 10:
        raise SystemExit(f"segment is {segment} s; CLAP audio conditioning takes at most 10 s.")
    train_sets, weights = build_datasets(cfg, "train", segment, model.samplerate, captions, holdout)
    val_sets, _ = build_datasets(cfg, "validation", segment, model.samplerate, captions, holdout)
    labels = labels_in_order(l for ds in train_sets for l in ds.labels)
    check_holdout(holdout, train_sets + val_sets, captions, {n for n, r in cfg["data"].items() if r}, labels)
    model.labels = labels
    model.config["labels"] = labels
    model.vocabulary = model.config["vocabulary"] = vocabulary(captions)
    print(f"Labels: {labels}")
    print("Train items: " + ", ".join(f"{len(ds)}" for ds in train_sets) + f" (weights {weights})")

    train_cfg = TrainConfig(**cfg.get("train", {}))
    train_data = ConcatDataset(train_sets)
    train_loader = DataLoader(
        train_data, batch_size=train_cfg.batch_size,
        sampler=mixed_sampler(train_sets, weights, len(train_data)),  # one pass; new draws each pass
        num_workers=cfg["num_workers"], persistent_workers=cfg["num_workers"] > 0,
        pin_memory=True, drop_last=True,
    )
    val_data = ConcatDataset(val_sets)
    n = min(cfg["val_items"], len(val_data))
    val_data = Subset(val_data, [round(i * len(val_data) / n) for i in range(n)])
    val_loader = DataLoader(val_data, batch_size=train_cfg.batch_size, num_workers=cfg["num_workers"])

    from text_sep.text.clap_encoder import CLAPTextEncoder
    encoder = CLAPTextEncoder(device=cfg["device"])

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f)
    Trainer(model, encoder, train_loader, val_loader, out_dir, train_cfg, cfg["device"]).train(args.resume)


if __name__ == "__main__":
    main()
