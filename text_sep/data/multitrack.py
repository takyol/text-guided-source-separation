"""One training dataset for every multitrack source (see songs.py)."""
from __future__ import annotations
import random
from pathlib import Path
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset, WeightedRandomSampler
from ..captions import Captions, drop_words, strip_words
from ..labels import LABELS, labels_in_order
from .holdout import HoldoutSet
from .songs import Song

SILENCE_DB = -50.0  # target RMS below this counts as silent
MAX_TRIES = 10


def _rms_db(x: torch.Tensor) -> float:
    return 20 * torch.log10(x.pow(2).mean().sqrt() + 1e-10).item()


class MultitrackDataset(Dataset):
    """Training examples: a mixture, a text query, and the sound to pull out.

    Words used here:
        group:  one exact instrument, from the dataset's metadata, for
                example "slakh:Distortion Guitar" or "moisesdb:drums".
        family: the broad label a group belongs to, for example
                "electric guitar" (one of the 13 in labels.py). A group with
                no label (say a sitar) is its own family.

    Each example asks for one of two things:
        general:  all stems of a family ("electric guitar" gets the clean
                  and the distorted guitars). Query: the label phrase or
                  another phrase for the family.
        specific: the stems of one group ("distorted electric guitar" gets
                  only that guitar). Query: the group's name or one of its
                  descriptions from captions.json. Only with specific=True.
    The mixture is always the whole song.

    Each item is a dict: mixture and target (channels, samples), query
    (text), label (the family, or the group key for a specific example),
    and valid (False when only silent crops were found; left out of the
    loss).

    Training picks general or specific at random each time. Validation
    (fixed=True) lists both kinds so the score is the same every time.

    Args:
        songs:         from one loader in songs.py.
        segment:       crop length in seconds.
        remix_prob:    chance to take the rest of the mixture from another
                       song (use for real recordings only).
        captions:      group names, descriptions and family phrases.
        specific:      train on the specific level too (needs captions).
        specific_prob: chance of the specific level when both are possible.
        holdout:       held-out sets (never targets, words never in queries).
        fixed:         same crop for an item every time and no remix.
        seed:          seed for the random choices (None in training, where
                       each DataLoader worker seeds Python's random itself).
    """

    def __init__(
        self,
        songs: list[Song],
        segment: float,
        samplerate: int = 44100,
        channels: int = 2,
        remix_prob: float = 0.0,
        captions: Captions | None = None,
        specific: bool = False,
        specific_prob: float = 0.5,
        holdout: list[HoldoutSet] | tuple = (),
        fixed: bool = False,
        seed: int | None = None,
    ):
        self.songs = songs
        self.segment = segment
        self.samplerate = samplerate
        self.channels = channels
        self.remix_prob = 0.0 if fixed else remix_prob
        self.captions = captions
        self.specific = specific and captions is not None
        self.specific_prob = specific_prob
        self.fixed = fixed
        self.seed = seed
        self._rng = random.Random(seed) if seed is not None else None
        self.held_families = {f for h in holdout for f in h.families}
        self.held_groups = {g for h in holdout for g in h.groups}
        self.words = [w for h in holdout for w in h.words]

        self.items = []
        self._options = {}  # (song, family) -> (general allowed, specific groups)
        missing = set()
        for i, song in enumerate(songs):
            groups = song.groups()
            families = [l for l in song.stems if l in LABELS]
            families += [k for k in groups if song.family(k) == k]
            for family in families:
                options = (self._general_ok(song, family, groups), self._groups_ok(song, family, groups, missing))
                self._options[(i, family)] = options
                if fixed:
                    if options[0]:
                        self.items.append((i, family, None))
                    names = {}  # groups with one name are one target, so one item
                    for g in options[1]:
                        names.setdefault(self.captions.groups[g].name, g)
                    self.items += [(i, family, g) for g in names.values()]
                elif options[0] or (self.specific and options[1]):
                    self.items.append((i, family, None))
        if missing:
            print(f"warning: no captions for {len(missing)} groups, skipped: {sorted(missing)}")
        if not self.items:
            raise RuntimeError("No training items: every sound is held out or has no captions.")
        self.labels = labels_in_order(f for _, f, _ in self.items if f in LABELS)

    def _general_ok(self, song: Song, family: str, groups: dict) -> bool:
        if family not in LABELS or family in self.held_families:
            return False
        # a held-out group in the song would be left out of the family target
        return not any(k in self.held_groups and song.family(k) == family for k in groups)

    def _groups_ok(self, song: Song, family: str, groups: dict, missing: set) -> list[str]:
        """Groups of the family usable as specific targets."""
        if self.captions is None or family in self.held_families:
            return []
        out = []
        for key in groups:
            if key in self.held_groups or song.family(key) != family:
                continue
            if key not in self.captions.groups:
                missing.add(key)
            elif self._group_texts(key):
                out.append(key)
        return out

    def _same_name(self, song: Song, key: str) -> list[Path]:
        """Stems of every group in the song with the same name as key, since
        a description of one fits them all."""
        name = self.captions.groups[key].name
        return [p for k, paths in song.groups().items()
                if k in self.captions.groups and self.captions.groups[k].name == name for p in paths]

    def _group_texts(self, key: str) -> list[str]:
        g = self.captions.groups[key]
        return drop_words([g.name] + g.descriptions, self.words)

    def _family_texts(self, family: str) -> list[str]:
        texts = [strip_words(LABELS[family], self.words)]
        if self.specific:
            texts += drop_words(self.captions.families.get(family, []), self.words)
        return texts

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        song_idx, family, group = self.items[idx]
        song = self.songs[song_idx]
        rng = random.Random(f"{self.seed}-{idx}") if self.fixed else (self._rng or random)

        if group is None and not self.fixed:
            general, groups = self._options[(song_idx, family)]
            if self.specific and groups and (not general or rng.random() < self.specific_prob):
                group = rng.choice(groups)
        target_paths = self._same_name(song, group) if group else song.stems[family]

        other = song
        if len(self.songs) > 1 and rng.random() < self.remix_prob:
            other = self.songs[rng.choice([i for i in range(len(self.songs)) if i != song_idx])]

        target, valid = None, False
        for _ in range(MAX_TRIES):
            start = self._start(song, rng)
            target = self._read_sum(target_paths, song, start)
            if _rms_db(target) > SILENCE_DB:
                valid = True
                break

        # the rest leaves out the target's family (or group), also in another song
        left_out = set(self._same_name(other, group) if group else other.stems.get(family, []))
        rest_paths = [p for paths in other.stems.values() for p in paths if p not in left_out]
        rest = self._read_sum(rest_paths, other, start if other is song else self._start(other, rng))
        if other is not song:
            target = target * 10 ** (rng.uniform(-3, 3) / 20)
            rest = rest * 10 ** (rng.uniform(-3, 3) / 20)

        if self.fixed:
            query = self._group_texts(group)[0] if group else self._family_texts(family)[0]
        else:
            query = rng.choice(self._group_texts(group) if group else self._family_texts(family))
        return {
            "mixture": target + rest,
            "target": target,
            "query": query,
            "label": group or family,
            "valid": valid,
        }

    def _start(self, song: Song, rng) -> int:
        """Start frame (in the song's own rate) of a random crop."""
        length = round(self.segment * song.samplerate)
        return rng.randint(0, max(0, song.frames - length))

    def _read_sum(self, paths: list[Path], song: Song, start: int) -> torch.Tensor:
        """Crop of the summed files, exactly segment long at self.samplerate."""
        n = round(self.segment * self.samplerate)
        if not paths:
            return torch.zeros(self.channels, n)
        x = read_sum(paths, self.samplerate, self.channels, start, round(self.segment * song.samplerate))
        return torch.nn.functional.pad(x, (0, max(0, n - x.shape[-1])))[:, :n]


def read_sum(
    paths: list[Path], samplerate: int, channels: int = 2, start: int = 0, frames: int = -1,
) -> torch.Tensor:
    """Sum of several audio files (or of the same crop of each), resampled to
    samplerate, as (channels, samples). start and frames are in the files'
    own rate; frames=-1 reads to the end. Shorter files are zero-padded."""
    parts = []
    for path in paths:
        data, sr = sf.read(str(path), start=start, frames=frames, dtype="float32", always_2d=True)
        x = torch.from_numpy(data.T)
        if frames > 0 and x.shape[-1] < frames:
            x = torch.nn.functional.pad(x, (0, frames - x.shape[-1]))
        if sr != samplerate:
            x = torchaudio.functional.resample(x, sr, samplerate)
        x = x.mean(0, keepdim=True) if channels == 1 else x.expand(channels, -1) if x.shape[0] == 1 else x[:channels]
        parts.append(x)
    if not parts:
        raise ValueError("read_sum needs at least one file")
    n = max(x.shape[-1] for x in parts)
    total = torch.zeros(channels, n)
    for x in parts:
        total[:, : x.shape[-1]] += x
    return total


def mixed_sampler(datasets: list[Dataset], weights: list[float], num_samples: int) -> WeightedRandomSampler:
    """Sampler for ConcatDataset(datasets) where dataset i makes up about
    weights[i] / sum(weights) of the draws, whatever its size."""
    per_item = []
    for ds, w in zip(datasets, weights):
        per_item += [w / len(ds)] * len(ds)
    return WeightedRandomSampler(per_item, num_samples, replacement=True)
