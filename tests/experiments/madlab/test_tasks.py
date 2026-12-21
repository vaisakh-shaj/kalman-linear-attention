"""The task registry and protocol, checked against the ICML 2026 paper's appendix.

The paper's tables are an independent source: if mad-lab's configs, its
defaults or our overrides changed, these fail before any GPU time is spent.
"""

import pytest

from experiments.madlab._madlab import MADLAB_TASK_CONFIGS

pytest.importorskip("yaml", reason="install the `mad` group")
if not MADLAB_TASK_CONFIGS.is_dir():
    pytest.skip("mad-lab submodule not checked out", allow_module_level=True)

from experiments.madlab.tasks import TASKS, load_protocol, task_settings  # noqa: E402

# Paper, "Task Data Parameters": vocab size, sequence length, train, test.
# Memorization's test count is mad-lab's default; the table lists 256.
PAPER_TABLE = {
    "selective-copying": (16, 256, 12_800, 1_280),
    "in-context-recall": (16, 128, 12_800, 1_280),
    "fuzzy-in-context-recall": (16, 128, 12_800, 1_280),
    "compression": (16, 32, 12_800, 1_280),
    "memorization": (256, 32, 256, 1_280),
    "noisy-in-context-recall": (32, 128, 12_800, 1_280),
}


def test_every_madlab_task_is_registered():
    assert set(TASKS) == {path.stem for path in MADLAB_TASK_CONFIGS.glob("*.yml")}


@pytest.mark.parametrize("task", TASKS)
def test_task_matches_the_paper_table(task):
    s = task_settings(task)
    fields = ("vocab_size", "seq_len", "num_train_examples", "num_test_examples")
    got = tuple(s[f] for f in fields)
    assert got == PAPER_TABLE[task]


def test_noisy_recall_has_noise():
    """The HiLD workshop runs left frac_noise at its default of 0."""
    s = task_settings("noisy-in-context-recall")
    assert (s["frac_noise"], s["noise_vocab_size"]) == (0.2, 16)


def test_protocol_matches_the_paper():
    p = load_protocol()
    assert p["seeds"] == [42, 123, 7, 0, 1]
    assert (p["batch_size"], p["lr"], p["epochs"]) == (172, 1e-3, 750)
    assert (p["early_stop_patience"], p["grad_clip"]) == (70, 5.0)


def test_misspelt_override_is_an_error():
    """A typo in protocol.yml must not be silently ignored."""
    bad = {"task_overrides": {"memorization": {"num_test_example": 256}}}
    with pytest.raises(ValueError, match="unknown fields"):
        task_settings("memorization", protocol=bad)
