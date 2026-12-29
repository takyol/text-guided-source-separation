#!/usr/bin/env python3
"""Create a randomly initialized FiLMHTDemucs checkpoint for smoke-testing edit.py."""
import argparse
from pathlib import Path
import torch
from text_sep.labels import SLAKH_LABELS
from text_sep.model.conditioned_htdemucs import FiLMHTDemucs

DEFAULT_CONFIG = dict(
    sources=["target"],
    audio_channels=2,
    channels=48,
    depth=4,
    clap_dim=512,
    film_hidden_dim=256,
    film_decoder=True,
    samplerate=44100,
    segment=4,
    t_layers=5,
    labels=SLAKH_LABELS,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/tmp/random_init.pt", type=Path)
    args = parser.parse_args()

    print("Building random FiLMHTDemucs ...")
    model = FiLMHTDemucs(**DEFAULT_CONFIG)
    torch.save({"model_state": model.state_dict(), "config": DEFAULT_CONFIG}, args.output)
    print(f"Saved to {args.output}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    main()
