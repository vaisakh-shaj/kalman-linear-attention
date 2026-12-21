"""The boundary between this repository and mad-lab (see docs/third_party.md).

The library never imports the experiments or mad-lab, mad-lab loads from the
pinned commit, and any other commit triggers a warning.
"""

import ast
import subprocess

import pytest

from experiments.madlab._madlab import (
    MADLAB_COMMIT,
    MADLAB_DIR,
    REPO_ROOT,
    mad_data,
    warn_if_not_pinned,
)


def _imported_modules(path):
    """Every absolute module name a file imports."""
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module


def test_library_imports_neither_experiments_nor_madlab():
    """``src/kla`` is the pip package; nothing in it may depend on the experiments."""
    offending = [
        f"{path.relative_to(REPO_ROOT)}: {name}"
        for path in (REPO_ROOT / "src" / "kla").rglob("*.py")
        for name in _imported_modules(path)
        if name.split(".")[0] in {"experiments", "mad"}
    ]
    assert not offending, offending


@pytest.mark.mad
def test_mad_data_imports_from_the_pinned_checkout():
    """With the submodule checked out, ``mad.data`` imports from that commit."""
    if not (MADLAB_DIR / "mad").is_dir():
        pytest.skip("submodule not checked out: git submodule update --init")
    for dependency in ("pandas", "tqdm"):
        pytest.importorskip(dependency, reason="install the `mad` group")
    head = subprocess.run(
        ["git", "-C", str(MADLAB_DIR), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert head == MADLAB_COMMIT, f"checked out {head}, pinned {MADLAB_COMMIT}"
    assert callable(mad_data().generate_data)


def test_a_different_madlab_commit_warns():
    """Results from another mad-lab version may differ; the user is told so."""
    with pytest.warns(UserWarning, match="may differ"):
        warn_if_not_pinned("1234567" + "0" * 33)


def test_the_pinned_commit_does_not_warn(recwarn):
    warn_if_not_pinned(MADLAB_COMMIT)
    warn_if_not_pinned(None)  # git unavailable, e.g. code downloaded as a zip
    assert not recwarn.list
