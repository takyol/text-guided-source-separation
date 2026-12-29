"""HTDemucs with FiLM conditioning on its encoder and decoder layers.

Subclasses HTDemucs and injects h' = gamma(z)*h + beta(z) after each
encode/tencoder call and, with film_decoder=True, after each decode/tdecoder
call except the last. The cross-transformer is untouched; it sees the text
through its conditioned inputs.
"""
from __future__ import annotations
import math
from fractions import Fraction
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from demucs.hdemucs import MultiWrap
from demucs.htdemucs import HTDemucs
from .film import FiLMBlock


def _enc_out_channels(layer) -> int:
    if isinstance(layer, MultiWrap):
        return layer.layers[0].conv.out_channels
    return layer.conv.out_channels


def _dec_out_channels(layer) -> int:
    if isinstance(layer, MultiWrap):
        return layer.layers[0].conv_tr.out_channels
    return layer.conv_tr.out_channels


class FiLMHTDemucs(HTDemucs):
    """HTDemucs with a FiLMBlock after each encoder layer.

    All HTDemucs args pass straight through (keywords only). The new
    arguments are clap_dim (default 512, matching the LAION-CLAP checkpoint),
    film_hidden_dim (hidden size of each FiLM MLP; None for a single linear
    map from the text embedding), film_decoder (also condition every decoder
    layer except the last), labels (the label names it is trained on) and
    vocabulary (phrases the edit tool's inventory scores).
    """

    def __init__(
        self,
        *,
        clap_dim: int = 512,
        film_hidden_dim: int | None = 256,
        film_decoder: bool = True,
        labels: list[str] | None = None,
        vocabulary: list[str] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.clap_dim = clap_dim
        self.film_hidden_dim = film_hidden_dim
        self.labels = list(labels or [])
        self.vocabulary = list(vocabulary or [])
        # everything needed to rebuild the model: FiLMHTDemucs(**config)
        self.config = dict(
            kwargs, clap_dim=clap_dim, film_hidden_dim=film_hidden_dim,
            film_decoder=film_decoder, labels=self.labels,
            vocabulary=self.vocabulary,
        )

        # read channel counts from the already-built layers 
        freq_channels = [_enc_out_channels(enc) for enc in self.encoder]

        # tencoder can be shorter than encoder when freq=False layers exist.
        tenc_channels: list[int | None] = []
        for tenc in self.tencoder:
            tenc_channels.append(None if tenc.empty else _enc_out_channels(tenc))
        while len(tenc_channels) < len(self.encoder):
            tenc_channels.append(None)

        self.film_blocks = nn.ModuleList([
            FiLMBlock(clap_dim, freq_channels[i], tenc_channels[i], film_hidden_dim)
            for i in range(len(self.encoder))
        ])

        # Decoder FiLM: after every decoder layer except the last, whose output
        # is the final spectrogram / waveform rather than a feature map.
        # tdecoder can be shorter than decoder; it lines up with its tail.
        self.film_decoder = film_decoder
        self.dec_film_blocks = nn.ModuleList()
        if film_decoder:
            offset = len(self.decoder) - len(self.tdecoder)
            for i in range(len(self.decoder) - 1):
                time_ch = None
                if i >= offset and not self.tdecoder[i - offset].empty:
                    time_ch = _dec_out_channels(self.tdecoder[i - offset])
                self.dec_film_blocks.append(
                    FiLMBlock(clap_dim, _dec_out_channels(self.decoder[i]), time_ch, film_hidden_dim)
                )

    def film_parameters(self):
        """Parameters of all FiLM layers (encoder and decoder)."""
        yield from self.film_blocks.parameters()
        yield from self.dec_film_blocks.parameters()

    @classmethod
    def from_pretrained(cls, name: str = "htdemucs", source: str = "other", **film_kwargs):
        """Build from an official pretrained Demucs model (downloads it once)."""
        return cls.from_package(download_pretrained(name), source, **film_kwargs)

    @classmethod
    def from_package(cls, package: dict, source: str = "other", **film_kwargs):
        """Build from a Demucs model package (klass, kwargs, state).

        Uses the package's exact settings with a single "target" source, and
        copies its weights. The last decoder layers hold all of its sources;
        only the slice for `source` is copied.
        """
        kwargs = dict(package["kwargs"], sources=["target"])
        model = cls(**kwargs, **film_kwargs)
        copy_weights(model, package["state"], package["kwargs"]["sources"], source)
        return model


    # forward is identical to HTDemucs.forward with FiLM injections added.
    # Lines that differ from the original are marked with "# FiLM"
    def forward(self, mix: torch.Tensor, text_emb: torch.Tensor | None = None):
        length = mix.shape[-1]
        length_pre_pad = None
        if self.use_train_segment:
            if self.training:
                self.segment = Fraction(mix.shape[-1], self.samplerate)
            else:
                training_length = int(self.segment * self.samplerate)
                if mix.shape[-1] < training_length:
                    length_pre_pad = mix.shape[-1]
                    mix = F.pad(mix, (0, training_length - length_pre_pad))
        z = self._spec(mix)
        mag = self._magnitude(z).to(mix.device)
        x = mag

        B, C, Fq, T = x.shape

        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)

        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)

        saved = []
        saved_t = []
        lengths = []
        lengths_t = []

        for idx, encode in enumerate(self.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(self.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = self.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    if text_emb is not None:  # FiLM: condition time features
                        xt = self.film_blocks[idx].apply_time(xt, text_emb)
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and self.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = self.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + self.freq_emb_scale * emb
            if text_emb is not None:  # FiLM: condition frequency features
                x = self.film_blocks[idx].apply_freq(x, text_emb)
            saved.append(x)

        if self.crosstransformer:
            if self.bottom_channels:
                b, c, f, t = x.shape
                x = rearrange(x, "b c f t-> b c (f t)")
                x = self.channel_upsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = self.channel_upsampler_t(xt)

            x, xt = self.crosstransformer(x, xt)

            if self.bottom_channels:
                x = rearrange(x, "b c f t-> b c (f t)")
                x = self.channel_downsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = self.channel_downsampler_t(xt)

        for idx, decode in enumerate(self.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            dec_film = (  # FiLM: decoder block for this layer, if any
                self.dec_film_blocks[idx]
                if text_emb is not None and idx < len(self.dec_film_blocks)
                else None
            )
            if dec_film is not None:  # FiLM: condition decoder frequency features
                x = dec_film.apply_freq(x, text_emb)

            offset = self.depth - len(self.tdecoder)
            if idx >= offset:
                tdec = self.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    assert pre.shape[2] == 1, pre.shape
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)
                    if dec_film is not None:  # FiLM: condition decoder time features
                        xt = dec_film.apply_time(xt, text_emb)

        assert len(saved) == 0
        assert len(lengths_t) == 0
        assert len(saved_t) == 0

        S = len(self.sources)
        x = x.float().view(B, S, -1, Fq, T)  # float: istft needs fp32 under autocast
        x = x * std[:, None] + mean[:, None]

        x_is_mps = x.device.type == "mps"
        if x_is_mps:
            x = x.cpu()

        zout = self._mask(z, x)
        if self.use_train_segment:
            if self.training:
                x = self._ispec(zout, length)
            else:
                x = self._ispec(zout, training_length)
        else:
            x = self._ispec(zout, length)

        if x_is_mps:
            x = x.to("mps")

        if self.use_train_segment:
            if self.training:
                xt = xt.view(B, S, -1, length)
            else:
                xt = xt.view(B, S, -1, training_length)
        else:
            xt = xt.view(B, S, -1, length)
        xt = xt.float() * stdt[:, None] + meant[:, None]  # float: as above
        x = xt + x
        if length_pre_pad:
            x = x[..., :length_pre_pad]
        return x


def download_pretrained(name: str) -> dict:
    """Download an official single-model Demucs package and load it."""
    import yaml
    from demucs.pretrained import REMOTE_ROOT, _parse_remote_files

    with open(REMOTE_ROOT / f"{name}.yaml") as f:
        sigs = yaml.safe_load(f)["models"]
    if len(sigs) != 1:
        raise ValueError(f"{name} is a bag of {len(sigs)} models; pick a single model")
    url = _parse_remote_files(REMOTE_ROOT / "files.txt")[sigs[0]]
    # The package stores a Python class, so weights_only must be off.
    # It comes from the official Demucs URL, with its hash checked.
    return torch.hub.load_state_dict_from_url(
        url, map_location="cpu", check_hash=True, weights_only=False
    )


def copy_weights(model: nn.Module, state: dict, sources: list[str], source: str) -> None:
    """Copy pretrained weights into model. FiLM layers keep their init.

    Tensors that are len(sources) times larger in one dimension (the last
    decoder layers) are sliced to the chosen source.
    """
    idx = sources.index(source)
    n = len(sources)
    own = model.state_dict()
    for key, value in state.items():
        if key not in own:
            raise KeyError(f"unexpected pretrained weight {key}")
        target = own[key]
        if value.shape != target.shape:
            dims = [d for d in range(value.dim()) if value.shape[d] != target.shape[d]]
            d = dims[0]
            if len(dims) != 1 or value.shape[d] != n * target.shape[d]:
                raise ValueError(f"cannot fit {key}: {tuple(value.shape)} vs {tuple(target.shape)}")
            size = target.shape[d]
            value = value.narrow(d, idx * size, size)
        own[key] = value
    missing = [k for k in own if k not in state and "film_blocks" not in k]
    if missing:
        raise KeyError(f"pretrained state is missing {missing[:5]}")
    model.load_state_dict(own)
