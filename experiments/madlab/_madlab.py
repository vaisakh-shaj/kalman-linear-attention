"""The one place the experiments reach into mad-lab.

mad-lab (https://github.com/athms/mad-lab) is not an installable package, so it
lives here as a git submodule pinned at :data:`MADLAB_COMMIT`, and only two parts
of it are used: the data generators in ``mad.data`` and the task baselines in
``configs/tasks/*.yml``. Everything else under ``experiments/madlab`` reaches
mad-lab through this module; ``tests/experiments/madlab`` checks that.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
MADLAB_DIR = REPO_ROOT / "third_party" / "mad-lab"
MADLAB_COMMIT = "0f49a452b84ca0d13f8eb9c1ffa649032376fb1b"  # 2024-12-17
MADLAB_TASK_CONFIGS = MADLAB_DIR / "configs" / "tasks"


def mad_data() -> ModuleType:
    """Import and return mad-lab's ``mad.data``.

    ``mad`` is a namespace package without an ``__init__.py``, so importing
    ``mad.data`` loads the data generators and none of mad-lab's model code. The
    submodule is appended to ``sys.path``, never prepended, so its top-level
    scripts (``train.py``, ``benchmark.py``) cannot shadow anything.
    """
    if not (MADLAB_DIR / "mad" / "data").is_dir():
        raise ModuleNotFoundError(
            f"mad-lab is not checked out at {MADLAB_DIR}; run "
            "`git submodule update --init third_party/mad-lab`"
        )
    path = str(MADLAB_DIR)
    if path not in sys.path:
        sys.path.append(path)
    return importlib.import_module("mad.data")
