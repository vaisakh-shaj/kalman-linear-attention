"""MAD data: tiny datasets for every task, reproducibility, and the cache key."""

import numpy as np
import pytest

from experiments.madlab._madlab import MADLAB_TASK_CONFIGS

for dependency in ("yaml", "pandas", "tqdm"):
    pytest.importorskip(dependency, reason="install the `mad` group")
if not MADLAB_TASK_CONFIGS.is_dir():
    pytest.skip("mad-lab submodule not checked out", allow_module_level=True)

from experiments.madlab.data import cache_key, load_task_data  # noqa: E402
from experiments.madlab.tasks import TASKS, task_settings  # noqa: E402


def tiny(task):
    return dict(task_settings(task), num_train_examples=16, num_test_examples=8)


@pytest.mark.parametrize("task", TASKS)
def test_tiny_dataset_has_the_declared_shape(task, tmp_path):
    s = tiny(task)
    data = load_task_data(task, seed=42, settings=s, data_dir=tmp_path)
    for split, n in (("train", 16), ("test", 8)):
        inputs, targets = data[split].inputs, data[split].targets
        assert inputs.shape[0] == targets.shape[0] == n
        assert inputs.shape[1] in (s["seq_len"], s["seq_len"] - 1)  # recall shifts by 1
        assert 0 <= inputs.min() and inputs.max() < s["vocab_size"]
        assert targets.max() < s["vocab_size"]


def test_same_seed_gives_the_same_data(tmp_path):
    """Selective copying draws from numpy's global state; it must still repeat."""
    task = "selective-copying"
    a = load_task_data(task, seed=7, settings=tiny(task), data_dir=tmp_path / "a")
    np.random.rand(100)  # disturb the global state in between
    b = load_task_data(task, seed=7, settings=tiny(task), data_dir=tmp_path / "b")
    c = load_task_data(task, seed=8, settings=tiny(task), data_dir=tmp_path / "c")
    assert np.array_equal(a["train"].inputs, b["train"].inputs)
    assert not np.array_equal(a["train"].inputs, c["train"].inputs)


def test_cache_key_changes_with_every_input():
    task = "noisy-in-context-recall"
    s = task_settings(task)
    base = cache_key(task, s, 42, "abc")
    for field, value in s.items():
        changed = not value if isinstance(value, bool) else value + 1
        assert cache_key(task, {**s, field: changed}, 42, "abc") != base, field
    assert cache_key(task, s, 43, "abc") != base
    assert cache_key(task, s, 42, "abd") != base


def test_second_call_loads_the_cache(tmp_path):
    task = "compression"
    first = load_task_data(task, seed=1, settings=tiny(task), data_dir=tmp_path)
    (folder,) = tmp_path.iterdir()
    marker = np.zeros_like(first["train"].inputs)
    np.save(folder / "train" / "inputs.npy", marker)
    again = load_task_data(task, seed=1, settings=tiny(task), data_dir=tmp_path)
    assert np.array_equal(again["train"].inputs, marker)
