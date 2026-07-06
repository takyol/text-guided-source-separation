#!/usr/bin/env python3
"""Command-line interface for text-guided source separation.

Usage:
    python3 separate.py --audio mix.wav --query "isolate the lead guitar" \\
        --output out.wav --checkpoint model.pt

    # skip the LLM step and send the query straight to CLAP:
    python3 separate.py --audio mix.wav --query "lead vocal singing" \\
        --output out.wav --checkpoint model.pt --no-normalize
"""

import argparse
from pathlib import Path
import torch
from text_sep.model.conditioned_htdemucs import FiLMHTDemucs
from text_sep.model.pipeline import SeparationPipeline
from text_sep.text.clap_encoder import CLAPTextEncoder
from text_sep.utils.audio_io import load_audio, save_audio


def main():
    parser = argparse.ArgumentParser(description="Text-guided audio source separation")
    parser.add_argument("--audio", required=True, type=Path, help="Input mixture audio file")
    parser.add_argument("--query", required=True, type=str, help="Natural-language description of target sound")
    parser.add_argument("--output", default="separated.wav", type=Path, help="Output file path")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Model checkpoint (.pt)")
    parser.add_argument("--clap-ckpt", default=None, type=Path, help="Custom CLAP checkpoint path")
    parser.add_argument("--no-normalize", action="store_true", help="Skip LLM query normalization")
    parser.add_argument("--device", default="cpu", help="Torch device (cpu, cuda, mps)")
    args = parser.parse_args()

    print(f"Loading model from {args.checkpoint} ...")
    ckpt = torch.load(args.checkpoint, map_location=args.device)
    model = FiLMHTDemucs(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print("Loading CLAP text encoder ...")
    text_encoder = CLAPTextEncoder(ckpt_path=args.clap_ckpt, device=args.device)

    normalizer = None
    if not args.no_normalize:
        from text_sep.text.query_normalizer import ClaudeQueryNormalizer
        normalizer = ClaudeQueryNormalizer()

    pipeline = SeparationPipeline(model, text_encoder, normalizer, device=args.device)

    print(f"Loading audio from {args.audio} ...")
    waveform, sr = load_audio(args.audio, target_sr=model.samplerate)

    print(f"Separating: '{args.query}' ...")
    out = pipeline.separate(waveform, args.query)

    save_audio(out, args.output, sr=model.samplerate)
    print(f"Saved to {args.output}")
    

if __name__ == "__main__":
    main()
