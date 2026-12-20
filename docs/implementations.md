# Implementations

One algorithm, several implementations of its core scan. Every backend name
except `auto` says which kernels run:

```
<backend>_<fusion>_<implementation>
```

A bare backend name (`torch`, `triton`, `cuda`, `mps`) is that backend's
default. Setup, checking and accuracy are in [backends.md](backends.md).

## Fusion

How much of the scan happens inside one kernel.

- **`fused`**: the whole scan in one kernel each way. The big `[B, L, M, S]`
  intermediates never reach memory.
- **`unfused`**: standalone scan kernels with ordinary torch code between them.
  Slower, because those intermediates do reach memory, but easier to read and
  to change.

## Implementation

The scan is a recurrence: step `t` needs step `t-1`. The implementations are
different answers to "how much of the sequence can run at once?"

### recurrent

Walk the sequence one step at a time, with one thread per
(batch, channel, state).

```
t:  0 → 1 → 2 → 3 → 4 → 5 → 6 → 7
```

Parallelism comes from everything except time. Good when there are many
sequences or channels to fill the GPU with, bad when there are not. It is also
the cheapest per step: a serial walk *applies* the update to a running value
instead of composing two maps, which is about a quarter of the arithmetic.

### chunk

Cut the sequence into chunks. Work inside a chunk in parallel, then hand the
result to the next chunk.

```
t:  [0 1 2 3] → [4 5 6 7]
     parallel     parallel
```

The chunks are still serial, but there are far fewer of them than there are
timesteps.

### pscan

A parallel scan over the whole sequence: nothing is serial, at the cost of more
total work. Only the torch reference uses it
(`torch._higher_order_ops.associative_scan`, or Hillis–Steele doubling under
`no_grad`).

## The implementations

| name | default of | fusion | implementation | backward | notes |
|---|---|---|---|---|---|
| `torch_unfused_pscan` | `torch` | unfused | pscan | autograd | the reference; the only one that runs in float64 |
| `triton_fused_chunk` | — | fused | chunk | none | forward only; no `decode_from_prior` |
| `triton_unfused_chunk` | — | unfused | chunk | exact | tiled Möbius and affine scans with torch glue |
| `cuda_fused_chunk` | `cuda` | fused | chunk | exact | v3 kernels, built with `--use_fast_math` |
| `mps_fused_recurrent` | `mps` | fused | recurrent | exact | `d_state <= 128` |
| `mps_fused_chunk` | — | fused | chunk | none | forward only; wins at batch-1 prefill on a narrow model |
| `mps_unfused_recurrent` | — | unfused | recurrent | exact | no `d_state` cap |

`triton` is not a fixed kernel: it takes `triton_fused_chunk` when nothing needs
a gradient and `triton_unfused_chunk` otherwise. Name one of the two to pin the
kernels.

The CUDA kernels take only the default (unit precision, zero mean) initial
state and do not return the final state, and support `d_state <= 64`. Every
other implementation carries the filter state in and out.

### Removed in 0.2.0

`cuda_v2_2` and `cuda_v2_1` were earlier CUDA kernels with known gradient
errors (`v2_1` also capped the observation information). They were removed;
naming one raises an error that points at `cuda_fused_chunk`. kla 0.1.0
(tag `v0.1.0`) still has them for reproducing earlier runs.

## Names before 0.2.0

The old names are no longer accepted: each raises an error that names its
replacement. `cuda_v3` was a second build of the v3 sources without fast math;
that build was removed, and its replacement is the fast-math build.

kla 0.1.0 (git tag `v0.1.0`) has the old names and builds:
`pip install "git+https://github.com/vaisakh-shaj/kalman-linear-attention@v0.1.0"`.

| before 0.2.0 | now |
|---|---|
| `triton_fused` | `triton_fused_chunk` |
| `triton_composed` | `triton_unfused_chunk` |
| `cuda_v3` | `cuda_fused_chunk` |
| `cuda_v3_fast` | `cuda_fused_chunk` |
| `mps_fused` | `mps_fused_recurrent` |
| `mps_tiled` | `mps_fused_chunk` |
| `mps_composed` | `mps_unfused_recurrent` |

`torch`, `triton`, `cuda`, `mps` and `auto` are unchanged.

The scheme and much of this page's wording come from Cameron Barker's
`restructure` branch (tag `archive/restructure-2026-08-25`), which also adds
kernels not merged here.
