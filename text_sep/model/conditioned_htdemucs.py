"""HTDemucs with FiLM conditioning on each encoder layer.

Subclasses HTDemucs and injects h' = gamma(z)*h + beta(z) after each
encode/tencoder call. The decoder and transformer are untouched; the
conditioning flows through via the skip connections.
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


class FiLMHTDemucs(HTDemucs):
    """HTDemucs with a FiLMBlock after each encoder layer.

    All HTDemucs args pass straight through. The only new argument is
    clap_dim (default 512, matching the LAION-CLAP checkpoint).
    """

    def __init__(self, *args, clap_dim: int = 512, **kwargs):
        super().__init__(*args, **kwargs)
        self.clap_dim = clap_dim

        # read channel counts from the already-built layers 
        freq_channels = [_enc_out_channels(enc) for enc in self.encoder]

        # tencoder can be shorter than encoder when freq=False layers exist.
        tenc_channels: list[int | None] = []
        for tenc in self.tencoder:
            tenc_channels.append(None if tenc.empty else _enc_out_channels(tenc))
        while len(tenc_channels) < len(self.encoder):
            tenc_channels.append(None)

        self.film_blocks = nn.ModuleList([
            FiLMBlock(clap_dim, freq_channels[i], tenc_channels[i])
            for i in range(len(self.encoder))
        ])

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

        assert len(saved) == 0
        assert len(lengths_t) == 0
        assert len(saved_t) == 0

        S = len(self.sources)
        x = x.view(B, S, -1, Fq, T)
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
        xt = xt * stdt[:, None] + meant[:, None]
        x = xt + x
        if length_pre_pad:
            x = x[..., :length_pre_pad]
        return x
