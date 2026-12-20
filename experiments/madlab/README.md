# MAD experiments

Training and evaluation of KLA on the six base tasks of the MAD benchmark
([mad-lab](https://github.com/athms/mad-lab)): in-context recall, fuzzy
in-context recall, noisy in-context recall, selective copying, compression and
memorization.

**Status:** skeleton. mad-lab is pinned as a submodule and the boundary to it
is tested; the task registry, data, models and training script arrive in the
next pull requests.

## Setup

```bash
git submodule update --init third_party/mad-lab
uv sync --group mad
pytest tests/experiments            # boundary tests
```

## Layout

```
experiments/madlab/
  _madlab.py     the only module that touches mad-lab (third_party/mad-lab)
  data/          generated datasets (gitignored)
  results/       run outputs (gitignored)
```

What mad-lab is, which commit is pinned and how to change it:
[docs/third_party.md](../../docs/third_party.md).
