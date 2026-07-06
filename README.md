# text-sep: Text-Guided Audio Source Separation

Pull any sound out of a mix using plain English.

```
"isolate the lead guitar"          ->  guitar stem
"remove everything except the bass"  ->  bass stem
```

## How it works

```
natural language query
  -> ClaudeQueryNormalizer   (rewrites the query into a short literal description)
  -> CLAPTextEncoder         (LAION-CLAP, 512-dim embedding, always frozen)
  -> FiLMHTDemucs            (HTDemucs with FiLM conditioning on each encoder layer)
  -> separated waveform
```

The conditioning uses FiLM: `h' = gamma(z) * h + beta(z)`, injected after each encoder block. The FiLM layers start as identity transforms (gamma=1, beta=0), so at initialization the model behaves exactly like a vanilla HTDemucs. CLAP weights stay frozen throughout. Only the FiLM layers (and optionally the HTDemucs backbone) are trained.

## Installation

```bash
conda create -n clap-separation python=3.10
conda activate clap-separation
pip install -e .
# the CLAP checkpoint (~1 GB) downloads automatically on first use
```

You need `ANTHROPIC_API_KEY` set if you want the query normalizer to run.

## Running inference

```bash
python separate.py \
    --audio mix.wav \
    --query "isolate the lead vocal" \
    --output vocal.wav \
    --checkpoint model.pt

# bypass the LLM step and send the query straight to CLAP:
python separate.py --no-normalize ...
```

## Training on Slakh2100

[Slakh2100](http://www.slakh.com) is a synthesized multi-track dataset with clean per-instrument stems. The `instrument_class` field from each track's `metadata.yaml` is mapped to a short CLAP-friendly phrase (e.g. `"Piano"` becomes `"acoustic piano keys"`). If you want to change the phrasing, edit `_CLASS_TO_QUERY` in `text_sep/data/slakh.py`.

## References

- [Slakh2100](http://www.slakh.com): Synthesized Lakh MIDI Dataset 2100
- [AudioSep](https://github.com/Audio-AGI/AudioSep): CLAP-conditioned ResUNet separator
- [LAION-CLAP](https://github.com/LAION-AI/CLAP): Contrastive Language-Audio Pretraining
- [Demucs](https://github.com/facebookresearch/demucs): HTDemucs source separator
