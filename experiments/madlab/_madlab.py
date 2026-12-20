"""The one place the experiments reach into mad-lab.

mad-lab (https://github.com/athms/mad-lab) is not an installable package, so it
lives here as a git submodule pinned at :data:`MADLAB_COMMIT`, and only two parts
of it are used: the data generators in ``mad.data`` and the task baselines in
``configs/tasks/*.yml``. Everything else under ``experiments/madlab`` reaches
mad-lab through this module; ``tests/experiments/madlab`` checks that.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import warnings
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
MADLAB_DIR = REPO_ROOT / "third_party" / "mad-lab"
MADLAB_COMMIT = "0f49a452b84ca0d13f8eb9c1ffa649032376fb1b"  # 2024-12-17
MADLAB_TASK_CONFIGS = MADLAB_DIR / "configs" / "tasks"


def checked_out_commit() -> str | None:
    """The mad-lab commit checked out in the submodule, or None if git cannot tell."""
    result = subprocess.run(
        ["git", "-C", str(MADLAB_DIR), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def warn_if_not_pinned(commit: str | None) -> None:
    """Warn when mad-lab is not the commit the reported results were produced with."""
    if commit is not None and commit != MADLAB_COMMIT:
        warnings.warn(
            f"third_party/mad-lab is at {commit[:7]}, but the reported MAD results "
            f"were produced with mad-lab {MADLAB_COMMIT[:7]}. The generated data, "
            "and so the results, may differ. Run `git submodule update "
            "third_party/mad-lab` to use the pinned version.",
            stacklevel=3,
        )


def mad_data() -> ModuleType:
    """Import and return mad-lab's ``mad.data``.

    ``mad`` is a namespace package without an ``__init__.py``, so importing
    ``mad.data`` loads the data generators and none of mad-lab's model code. The
    submodule is appended to ``sys.path``, never prepended, so its top-level
    scripts (``train.py``, ``benchmark.py``) cannot shadow anything. Warns if
    the checkout is not :data:`MADLAB_COMMIT`.
    """
    if not (MADLAB_DIR / "mad" / "data").is_dir():
        raise ModuleNotFoundError(
            f"mad-lab is not checked out at {MADLAB_DIR}; run "
            "`git submodule update --init third_party/mad-lab`"
        )
    warn_if_not_pinned(checked_out_commit())
    path = str(MADLAB_DIR)
    if path not in sys.path:
        sys.path.append(path)
    return importlib.import_module("mad.data")
