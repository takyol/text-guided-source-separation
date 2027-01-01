# text-sep: Text-Guided Audio Source Separation

Edit a song, or pull sounds out of it, by describing what you want in everyday words.

```
> make the guitar warmer and the drums quieter
  v1: Lowered the drums by 4 dB and boosted the guitar's low end.  -> runs/song1/out_v1.wav
> the drums are still too loud
  v2: Lowered the drums by 8 dB in total.  -> runs/song1/out_v2.wav
> just the vocals
  v3: Kept only the lead vocal.  -> runs/song1/out_v3.wav
```

## How it works

```
request ──┐
inventory ┼──► planner (Claude) ──► plan (JSON) ──► check ──► executor ──► out_vN.wav
history ──┘                                                     │
                                    separator (stems, cached) ──┘
```

- **Separator**: FiLMHTDemucs, conditioned on a frozen CLAP text embedding of a short phrase ("distorted electric guitar"). It extracts the sound the phrase describes.
- **Inventory**: CLAP's audio encoder scores the mix (10 s windows) against a vocabulary of instrument phrases; the top 10 go to the planner as a hint.
- **Planner**: one Claude call turns the request into a plan: steps of gain, mute, solo, EQ, reverb, compression and pan, each on a sound (written as a free-text phrase) or on the whole mix. `solo` keeps only some sounds ("just the vocals"), `mute` removes one.
- **Executor**: separates the targets one after another, each from what the earlier ones left (so overlapping targets never share sound), applies the steps, and remixes as `sum(edited stems) + what is left`. It never calls the API.
- **Sessions**: every version, plan and the outcome go into `session.json`, which can be replayed without the API.

The conditioning uses FiLM: `h' = gamma(z) * h + beta(z)`, injected after each encoder and decoder block. The FiLM layers start as identity transforms (gamma=1, beta=0), and training starts from pretrained HTDemucs weights, so at the start the model behaves exactly like HTDemucs's "other" source. CLAP weights stay frozen. The whole separator is fine-tuned, with a higher learning rate for the FiLM layers.

Training uses two levels of targets: 13 label families (`text_sep/labels.py`: lead vocals, backing vocals, drums, percussion, bass, acoustic guitar, electric guitar, piano, organ and keys, synth, strings, brass, woodwinds) and specific instrument groups from the dataset metadata ("distorted electric guitar" means only the distorted guitars). The labels are a training baseline and grouping, not part of the tool: plans use any phrase. Whether the model follows phrases it never trained on (zero-shot) is what the experiments measure.

## Installation

```bash
conda create -n clap-separation python=3.10
conda activate clap-separation
pip install -e .
# the CLAP checkpoint (~1 GB) downloads automatically on first use
```

The planner and `scripts/make_captions.py` need Claude (`ANTHROPIC_API_KEY`) or Gemini (`GEMINI_API_KEY`). They use Claude by default; pass `--model gemini-4-carbon` (or another Gemini model) to use Gemini. Replay, training and evaluation need neither.

## Editing

```bash
python edit.py --audio mix.wav --checkpoint model.pt --out-dir runs/song1                  # interactive
python edit.py --audio mix.wav --checkpoint model.pt --out-dir runs/song1 --request "less bass"
python edit.py --replay runs/song1/session.json [--version N]                              # no API
```

Interactive commands: `:accept` (mark the current version as final and exit), `:undo`, `:version N`, `:show` (current plan), `:inventory` (top 10 likely sounds), `:stems` (write the current version's separated sounds to files), `:quit`. Anything else is a request or a correction of the current version: edits ("light reverb on the vocals", "brighter mix") or getting sounds out ("just the bass", "remove the drums").

## Training

Datasets (any combination; set their paths under `data` in the config):

- [Slakh2100](http://www.slakh.com): synthesized multitracks. Labels come from each stem's General MIDI `program_num` (and `is_drum`); groups from `midi_program_name` (`slakh:Distortion Guitar`).
- [MoisesDB](https://github.com/moises-ai/moises-db): real multitracks. Labels and groups come from each track's stem name and `trackType` (`moisesdb:guitar/clean_electric_guitar`; a whole drums stem is one group). Songs are split 80/10/10 by id. Check the mapping on your copy with `python scripts/eval_inventory.py --dataset moisesdb --root /data/moisesdb --list-types`.
- [MUSDB18-HQ](https://zenodo.org/records/3338373): real songs, used for drums and bass in training, and as the test set compared with plain HTDemucs.

Every run needs `captions.json` first (Claude writes a name and descriptions per instrument group from the metadata only, and phrases per label; validation uses the names):

```bash
python scripts/make_captions.py --slakh /data/slakh2100 --moisesdb /data/moisesdb --out captions.json
```

An item is one family (e.g. electric guitar) of one song. At the general level the target is all stems of the family and the query its phrase; at the specific level (`specific: true`) the target is all stems of one group (e.g. distortion guitar, which is a subgroup of electric guitar) and the query its name or a description. The mixture is always the sum of all stems. Real songs are also remixed (target from one song, the rest from another).

```bash
python train.py --config configs/baseline.yaml           # writes runs/baseline/
python train.py --config configs/baseline.yaml --resume  # continue after a stop
```

The pretrained HTDemucs weights download on first use. `runs/<name>/` holds `last.pt`, `best.pt` (best validation SI-SDR) and `log.jsonl`.

### Experiments

| config | what changes |
|---|---|
| `baseline.yaml` | general targets, the 13 label phrases |
| `captions.yaml` | general and specific targets, with the metadata descriptions |
| `audio.yaml` | general targets; half the items conditioned on the CLAP audio embedding of the target |
| `both.yaml` | captions and audio |
| `*_holdout.yaml` | the same, with the sets in `holdout_sets.yaml` (brass, flutes, electric piano) never targets and their words never in a training query, for the zero-shot test |

Training stops at startup if a held-out key is in no song, or if a trained group has the same name as a held-out one.

### Evaluation

Instrument inventory (no trained separator needed; how often an instrument in the song is in the top 10):

```bash
python scripts/eval_inventory.py --dataset slakh --root /data/slakh2100 --captions captions.json
python scripts/eval_inventory.py --dataset moisesdb --root /data/moisesdb --list-types
```

Separation:

```bash
python scripts/evaluate.py --checkpoint runs/baseline/best.pt --dataset musdb --root /data/musdb18hq
python scripts/evaluate.py --pretrained-htdemucs --dataset musdb --root /data/musdb18hq 
python scripts/evaluate.py --checkpoint runs/baseline_holdout/best.pt --dataset slakh --root /data/slakh2100 \
    --captions captions.json   # also scores each instrument group by its name
```

## References

- [Slakh2100](http://www.slakh.com): Synthesized Lakh MIDI Dataset 2100
- [AudioSep](https://github.com/Audio-AGI/AudioSep): CLAP-conditioned ResUNet separator
- [LAION-CLAP](https://github.com/LAION-AI/CLAP): Contrastive Language-Audio Pretraining
- [Demucs](https://github.com/facebookresearch/demucs): HTDemucs source separator
