# Third-party code

Code from other projects is pinned, never copied into this repository. Each
entry says what it is, which commit, where it lives, and what we use from it.

## mad-lab

| | |
|---|---|
| what | Mechanistic Architecture Design benchmark: synthetic token-manipulation tasks |
| source | https://github.com/athms/mad-lab |
| pinned commit | `0f49a452b84ca0d13f8eb9c1ffa649032376fb1b` (2024-12-17) |
| location | `third_party/mad-lab` (git submodule) |
| licence | MIT, Copyright (c) 2024 Armin W. Thomas |
| used by | `experiments/madlab` only; the `kla` package never imports it |
| what we use | `mad.data` (the data generators) and `configs/tasks/*.yml` (the task baselines) |
| what we do not use | mad-lab's models, training loop, registry and benchmark scripts |

All access goes through `experiments/madlab/_madlab.py`.
`tests/experiments/madlab/test_madlab_boundary.py` checks that the pinned commit
in git matches `MADLAB_COMMIT` there, and that nothing outside `mad.data` is
imported. If a different mad-lab commit is checked out, `mad_data()` warns
that the reported results were produced with the pinned one and may differ.

### Getting it

```bash
git clone --recurse-submodules https://github.com/vaisakh-shaj/kalman-linear-attention
# or, in an existing clone:
git submodule update --init third_party/mad-lab
uv sync --group mad
```

### Changing the pin

```bash
git -C third_party/mad-lab fetch
git -C third_party/mad-lab checkout <new-commit>
# update MADLAB_COMMIT in experiments/madlab/_madlab.py and the commit above
git add third_party/mad-lab experiments/madlab/_madlab.py docs/third_party.md
```

A new pin can change the generated data, so rerun the experiments whose
numbers are reported before changing it.
