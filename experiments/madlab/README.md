# MAD experiments

Training and evaluation of KLA on the six base tasks of the MAD benchmark
([mad-lab](https://github.com/athms/mad-lab)): in-context recall, fuzzy
in-context recall, noisy in-context recall, selective copying, compression and
memorization.

**Status:** mad-lab is pinned as a submodule, and the six tasks and the
training protocol are registered and checked against the paper. Data, models
and the training script arrive in the next pull requests.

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
  tasks.py       the six tasks: mad-lab defaults < configs/tasks/*.yml < overrides
  protocol.yml   seeds, batch size, optimiser, epochs; deliberate overrides
  data/          generated datasets (gitignored)
  results/       run outputs (gitignored)
```

What mad-lab is, which commit is pinned and how to change it:
[docs/third_party.md](../../docs/third_party.md).
