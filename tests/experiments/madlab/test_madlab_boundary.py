"""The boundary between this repository and mad-lab (see docs/third_party.md).

The library never imports the experiments or mad-lab; the experiments use only
mad-lab's ``mad.data``; and mad-lab is the commit we pinned. The first two read
source files and need nothing installed.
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


def test_experiments_use_only_mad_data():
    """mad-lab's models, training loop and registry stay out; only its data."""
    offending = [
        f"{path.relative_to(REPO_ROOT)}: {name}"
        for path in (REPO_ROOT / "experiments").rglob("*.py")
        for name in _imported_modules(path)
        if (name == "mad" or name.startswith("mad."))
        and not (name == "mad.data" or name.startswith("mad.data."))
    ]
    assert not offending, offending


def test_madlab_submodule_is_pinned():
    """The commit git records for the submodule is the one the code declares."""
    entry = subprocess.run(
        ["git", "ls-files", "--stage", "third_party/mad-lab"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert entry, "third_party/mad-lab is not a submodule of this repository"
    mode, commit = entry[0], entry[1]
    assert mode == "160000", "third_party/mad-lab must be a submodule, not a copy"
    assert commit == MADLAB_COMMIT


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
