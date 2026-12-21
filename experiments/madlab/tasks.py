"""The six MAD base tasks and the training protocol.

Task settings are never retyped. Each task is built from three layers:

1. mad-lab's defaults, read from the ``MADConfig`` dataclass in
   ``mad/configs.py`` (parsed, not imported: importing it pulls in mad-lab's
   model code);
2. the task's ``baseline`` block in ``configs/tasks/<task>.yml``;
3. the deliberate overrides in ``protocol.yml``, each with a reason there.
"""

from __future__ import annotations

import ast
import warnings
from functools import cache
from pathlib import Path

import yaml

from experiments.madlab._madlab import MADLAB_DIR, MADLAB_TASK_CONFIGS

PROTOCOL = Path(__file__).with_name("protocol.yml")

TASKS = (
    "in-context-recall",
    "fuzzy-in-context-recall",
    "noisy-in-context-recall",
    "selective-copying",
    "compression",
    "memorization",
)

# The MADConfig fields that describe a task (the rest are training settings).
TASK_FIELDS = (
    "vocab_size",
    "seq_len",
    "frac_noise",
    "noise_vocab_size",
    "num_tokens_to_copy",
    "k_motif_size",
    "v_motif_size",
    "multi_query",
    "num_train_examples",
    "num_test_examples",
)


@cache
def madlab_defaults() -> dict:
    """Defaults of the task fields of mad-lab's ``MADConfig``, read from source."""
    with warnings.catch_warnings():  # mad-lab's file has an invalid escape
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse((MADLAB_DIR / "mad" / "configs.py").read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MADConfig"
    )
    defaults = {
        node.target.id: ast.literal_eval(node.value)
        for node in cls.body
        if isinstance(node, ast.AnnAssign) and node.target.id in TASK_FIELDS
    }
    missing = set(TASK_FIELDS) - set(defaults)
    if missing:
        raise RuntimeError(f"MADConfig no longer defines {sorted(missing)}")
    return defaults


@cache
def load_protocol(path: Path = PROTOCOL) -> dict:
    return yaml.safe_load(path.read_text())


def task_settings(task: str, protocol: dict | None = None) -> dict:
    """The settings of one task: mad-lab defaults < YAML baseline < overrides."""
    if task not in TASKS:
        raise KeyError(f"unknown MAD task {task!r}; expected one of {TASKS}")
    protocol = load_protocol() if protocol is None else protocol
    baseline = yaml.safe_load((MADLAB_TASK_CONFIGS / f"{task}.yml").read_text())
    overrides = protocol.get("task_overrides", {}).get(task, {})
    for source, values in (("baseline", baseline["baseline"]), ("override", overrides)):
        unknown = set(values) - set(TASK_FIELDS)
        if unknown:
            raise ValueError(f"{task}: {source} sets unknown fields {sorted(unknown)}")
    return {**madlab_defaults(), **baseline["baseline"], **overrides}
