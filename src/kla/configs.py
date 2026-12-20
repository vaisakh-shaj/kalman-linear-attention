"""Configuration dataclasses for the KLA layer and sequence model.

These dataclasses are plain (no CLI-framework dependency) so the package stays
lightweight, but every field is annotated, so a generator such as tyro can
expose the full ablation space on the command line without any changes here.
"""

from __future__ import annotations

import dataclasses
from typing import Literal, Optional, Union

# Every value except "auto" names one implementation and runs exactly it. Where
# a device has more than one, the bare device name is the sensible default over
# them and "<backend>_<fusion>_<implementation>" names pin a specific kernel --
# see KLAConfig.backend and docs/implementations.md.
Backend = Literal[
    "auto",
    "torch",
    "torch_unfused_pscan",
    "triton",
    "triton_fused_chunk",
    "triton_unfused_chunk",
    "cuda",
    "cuda_fused_chunk",
    "cuda_v2_2",
    "cuda_v2_1",
    "mps",
    "mps_fused_recurrent",
    "mps_fused_chunk",
    "mps_unfused_recurrent",
]
ScanImpl = Literal["auto", "associative", "doubling", "sequential"]
MobiusImpl = Literal["linear", "log"]

# How a d_inner-wide sensor signal is produced from the post-conv stream z.
#   "full"  one Linear(M, M): no bottleneck. Used for the MAD experiments.
#   "auto"  low rank M -> r -> M, with r = ceil(d_model/8).
#   int     that rank explicitly. Only *saves* when 2*rank < d_inner.
#   "conv"  (value only) v = z, no projection at all. Mamba's move.
Rank = Union[int, Literal["full", "auto"]]
ValueRank = Union[int, Literal["full", "auto", "conv"]]


@dataclasses.dataclass
class KLAConfig:
    """Unified configuration for the Kalman Linear Attention (KLA) layer.

    A single :class:`~kla.layers.KLALayer` driven by this config covers the whole
    ablation space, rather than one layer class per variant. Algorithmic
    ablations and hardware/speed tricks are all toggled from here.
    """

    # --- dimensions -------------------------------------------------------
    d_state: int = 16
    """State dimension S per channel (the qk dim of the outer-product expansion)."""

    expand: float = 2.0
    """Channel expansion factor (Mamba-style). d_inner = expand * d_model."""

    # --- discretization ---------------------------------------------------
    # Following the KLA paper, the continuous transition ``a`` and process noise
    # ``p`` are learnable but time-invariant; the discretization step Δ is a
    # static learned parameter of shape [d_inner, d_state] (not input-dependent).
    dt_min: float = 0.001
    """Lower bound of the Δ initialization range."""

    dt_max: float = 0.1
    """Upper bound of the Δ initialization range."""

    dt_init_floor: float = 1e-4
    """Floor applied to the sampled Δ initialization."""

    discretization: Literal["ou", "zoh"] = "ou"
    """Continuous→discrete conversion. "ou" (Ornstein-Uhlenbeck) keeps the discrete
    decay positive and is critical for stacking layers; "zoh" uses q_d = Δ·q_c."""

    # --- process / observation noise --------------------------------------
    process_noise_param: Literal["raw", "log"] = "log"
    """Learn positive noise via exp(p_log); raw preserves legacy checkpoints."""

    process_noise_init: Union[float, Literal["heuristic"]] = "heuristic"
    """Initial continuous noise: 3*abs(a)*delta, or a finite positive constant.
    Initialization only; noise and delta subsequently learn independently."""

    obs_noise_init: Optional[Union[float, Literal["auto"]]] = "auto"
    """Constant initial observation variance; auto = 1/d_state, None = legacy."""

    process_noise_mode: Literal["learned", "fixed", "zero"] = "learned"
    """Learn noise, keep its initialized value fixed, or force (near-)zero noise.
    Fixed and zero modes use buffers; zero bypasses process_noise_init."""

    obs_var_min: float = 1e-4
    """Floor added to the predicted observation variance (softplus(log_var) + floor)."""

    obs_var_max: Optional[float] = None
    """Optional clamp on the predicted observation variance."""

    # --- sensor path shape: the "plain" and "mamba" blocks -----------------
    # The default uses the parameter-efficient pretraining configuration.
    # The two named blocks are presets over the same layer:
    #
    #   plain block   value_rank="full", var_rank="full"   (MAD)
    #   mamba block   value_rank="conv", var_rank="auto"   (default, pretraining)
    #
    # Neither touches the scan: both emit v [B,L,M], Lambda^v [B,L,M],
    # k/q [B,L,S], so kla_scan cannot tell them apart and no backend, kernel or
    # backward changes.
    value_rank: ValueRank = "conv"
    """How the value ``v`` is produced from the post-conv stream ``z``.

    ``v`` is d_inner wide, so this is the single most expensive projection in
    the layer: "full" costs M^2 per block. "conv" (v = z) is Mamba's move and
    costs nothing at all.

    CAUTION on an integer / "auto" here: unlike the variance, ``v`` is the signal
    being *filtered*, and a low-rank map confines it to a fixed r-dimensional
    subspace of the channel space for every token. The read-out is not hard
    capped at rank r (the ``eta * 1/lambda`` gain is elementwise and nonlinear,
    as is softplus on the variance), but it is a real restriction on what the
    filter can observe. Untested; "full" and "conv" are the two published
    choices."""

    var_rank: Rank = "auto"
    """How the observation noise ``log sigma^2_v`` is produced from ``z``.

    Low-ranking this is the safe one: it is a per-channel noise *level*, smooth
    and genuinely low-dimensional, and it is exactly what Mamba does to Delta.

    NOTE a rank only *saves* when 2*rank < d_inner, because the bottleneck costs
    two projections where the full map costs one. At d_inner=256 a rank of 256
    therefore costs *twice* the full projection rather than less, which is how
    the two static variants come out the same size at the MAD setting. Solve for
    the rank against a parameter budget rather than picking one by eye."""

    # --- projections / normalization --------------------------------------
    qk_norm: bool = True
    """L2-normalize the observation map k (key) and readout q (query) per token.
    Used in the paper architecture (Figure 7); helps when stacking many layers."""

    bias: bool = False
    """Use bias terms in the linear projections."""

    # --- short conv -------------------------------------------------------
    use_conv: bool = True
    """Apply a depthwise causal conv1d after the input projection (Mamba-style)."""

    conv_kernel_size: int = 4
    """Kernel size of the causal conv."""

    conv_activation: Literal["silu", "relu", "gelu"] = "silu"
    """Activation applied after the causal conv."""

    # --- gating / skip -----------------------------------------------------
    use_gating: bool = True
    """Project a parallel gate branch in in_proj and multiply it into the SSM output
    (element-wise multiplicative gating, as in the paper architecture / Figure 7)."""

    gating_activation: Literal["silu", "gelu", "relu"] = "silu"
    """Gate activation."""

    use_lambda_skip: bool = True
    """Add a learned λ-weighted skip connection from the post-conv activations."""

    lambda_skip_mode: Literal["scalar", "vector"] = "scalar"
    """Whether the λ skip weight is a scalar or per-channel vector."""

    lambda_skip_init: float = -1.0
    """Initial value of the λ skip weight."""

    # --- probabilistic outputs --------------------------------------------
    return_variance: bool = False
    """Also return the propagated output variance (needed for the reparametrisation
    trick / multi-sample losses)."""

    decode_from_prior: bool = False
    """Output the one-step-ahead prior prediction instead of the filtered posterior."""

    # --- numerics ----------------------------------------------------------
    clip_value: Optional[float] = None
    """Optional symmetric clamp on h/w projections (and max clamp on process noise)."""

    # --- hardware / speed tricks -------------------------------------------
    backend: Backend = "auto"
    """Kernel backend for the core scan.

    "auto" reads the device and nothing else: triton on CUDA, Metal on Apple
    silicon, torch otherwise. CUDA JIT kernels remain opt-in; "cuda" selects
    v3 (cuda_fused_chunk) with fast math and corrected backward gradients.

    Every other value pins a code path. "torch", "triton", "cuda" and "mps" are
    the default implementation of their family; a
    "<backend>_<fusion>_<implementation>" name such as "mps_fused_recurrent" pins
    an exact one -- see docs/implementations.md and :func:`kla.ops.kla_scan`.
    The pre-0.2.0 names ("triton_fused", "cuda_v3_fast", "mps_tiled", ...) were
    renamed; an old one raises an error naming its replacement."""

    scan_impl: ScanImpl = "auto"
    """Parallel-scan implementation used by the torch backend.
    "associative" = torch._higher_order_ops.associative_scan,
    "doubling" = vectorized Hillis-Steele doubling, "sequential" = reference loop."""

    mobius_impl: MobiusImpl = "linear"
    """How the precision Möbius map is represented while it is composed. Torch
    backend only -- the triton and CUDA kernels are hard-wired to "linear".
    Orthogonal to ``scan_impl``, which picks how the scan is parallelized.

    "linear"  (default) compose the 2x2 maps as plain matmuls normalized by the
              trace. No transcendentals in the combine, and the same scheme both
              GPU backends use -- so torch is a faithful reference for them.
    "log"     keep the entries as logs and combine with logaddexp. Slower, but
              strictly more exponent headroom: after trace-normalization
              D ~ a²/(1+pφ), which underflows float32 once ā drops below ~1e-19.

    Trace normalization is stable on its own -- the defaults init |a| = 1, and
    reaching that underflow would take |a| ≳ 440 at Δ=0.1 -- so "linear" is the
    one to use. "log" is kept as a reference implementation of the same map, to
    show how else the Möbius scan can be composed.
    See :func:`kla.ops.kla_scan_torch`."""

    checkpoint_ssm: bool = False
    """Recompute the SSM scan in backward (activation checkpointing) to save memory."""

    def d_inner(self, d_model: int) -> int:
        return int(self.expand * d_model)


@dataclasses.dataclass
class ModelConfig:
    """High-level sequence model: embedding + N blocks (mixer [+ MLP]) + LM head."""

    vocab_size: int = 50304
    d_model: int = 512
    n_layers: int = 6

    mlp: Literal["none", "swiglu", "gelu"] = "swiglu"
    """Channel mixer interleaved after each sequence mixer. "none" = mixer-only stack
    (the original MAD setups alternate mixer/swiglu)."""

    mlp_ratio: float = 4.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = False
    logit_softcap: Optional[float] = None
    """Optional tanh soft-capping of the output logits (as used in nanochat)."""
