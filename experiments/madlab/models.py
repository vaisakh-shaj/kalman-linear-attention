"""Models for the MAD tasks, built from the installed ``kla`` package.

Five tasks are causal language modelling: :class:`kla.models.SequenceModel`
(embedding, one block, LM head). Compression is an autoencoder task and uses
:class:`CompressionModel`, a port of mad-lab's ``autoencoder`` backbone
(``mad/model/auto_encoder.py``, last-token pooling). Every task uses the same
block, so the KLA layer under test is exercised identically.

The model settings come from the ``model`` block of ``protocol.yml``.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

from experiments.madlab.tasks import load_protocol
from kla.configs import KLAConfig, ModelConfig
from kla.layers.common import RMSNorm
from kla.models import SequenceModel
from kla.models.sequence_model import Block

ChannelMixer = Literal["swiglu", "none"]


def build_model(
    task: str,
    settings: dict,
    protocol: dict | None = None,
    channel_mixer: ChannelMixer | None = None,
) -> nn.Module:
    """The model for ``task``. ``channel_mixer`` overrides the protocol's choice."""
    m = (load_protocol() if protocol is None else protocol)["model"]
    channel_mixer = m["channel_mixer"] if channel_mixer is None else channel_mixer
    if channel_mixer not in ("swiglu", "none"):
        raise ValueError(
            f"channel_mixer must be 'swiglu' or 'none', not {channel_mixer!r}"
        )
    config = ModelConfig(
        vocab_size=settings["vocab_size"],
        d_model=m["d_model"],
        n_layers=m["n_blocks"],
        mlp=channel_mixer,
        mlp_ratio=m["mlp_ratio"],
    )
    mixer = KLAConfig(**m["kla"])
    if task == "compression":
        return CompressionModel(config, mixer)
    return SequenceModel(config, mixer)


def posemb_sincos_1d(length: int, dim: int, device=None, dtype=torch.float32):
    """Sinusoidal position encoding ``[1, length, dim]``, as in mad-lab."""
    pe = torch.zeros(length, dim, device=device, dtype=dtype)
    position = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim)
    )
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div[: dim // 2])
    return pe.unsqueeze(0)


class CompressionModel(nn.Module):
    """Encoder, last-token bottleneck, positional expansion, small MLP decoder.

    The target is the whole input again, so a causal LM could simply copy; the
    bottleneck forces the sequence through one vector. Mirrors mad-lab's
    ``AutoEncoder`` with ``global_pool='last'``: a non-expanding two-layer GELU
    decoder (d -> d -> d) and a normalised unembedding.
    """

    def __init__(self, config: ModelConfig, mixer: KLAConfig):
        super().__init__()
        self.config = config
        d = config.d_model
        self.embedding = nn.Embedding(config.vocab_size, d)
        self.blocks = nn.ModuleList(
            Block(d, mixer, config) for _ in range(config.n_layers)
        )
        self.norm_f = RMSNorm(d, config.norm_eps)
        self.decoder = nn.Sequential(
            RMSNorm(d, config.norm_eps),
            nn.Linear(d, d),
            nn.GELU(),
            RMSNorm(d, config.norm_eps),
            nn.Linear(d, d),
            nn.GELU(),
        )
        self.unembed = nn.Sequential(
            RMSNorm(d, config.norm_eps), nn.Linear(d, config.vocab_size)
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """``input_ids [B, L]`` to reconstruction logits ``[B, L, vocab]``."""
        length = input_ids.shape[1]
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        z = self.norm_f(x)[:, -1]  # the compression token, last position
        h = z.unsqueeze(1).expand(-1, length, -1)
        h = h + posemb_sincos_1d(length, h.shape[-1], device=h.device, dtype=h.dtype)
        return self.unembed(self.decoder(h))
